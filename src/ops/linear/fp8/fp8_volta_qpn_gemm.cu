#include "core/device.h"
#include "ops/common/argmax.cuh"
#include "ops/kernel/tp4_argmax_packet.cuh"
#include "ops/launcher/dflash_selector.h"
#include "ops/linear/fp8/fp8_launch.h"
#include "ops/linear/fp8/fp8_volta_qpn_gemm.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

namespace ninfer::ops::detail {

#ifdef NINFER_VOLTA_BUILD

namespace {
using S = Fp8VoltaQpnSchedule;
static_assert(kFp8VoltaQpnRowsPerTile == S::kRowsPerTile,
              "dispatch mirrors the tile height for host code");

__global__ void fp8_input_fp16_kernel(const __nv_bfloat16* __restrict__ input,
                                      half* __restrict__ output, int elements) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) { output[i] = __float2half(__bfloat162float(input[i])); }
}

__global__ void fp8_input_fp16_vec8_kernel(const uint4* __restrict__ input,
                                           uint4* __restrict__ output, int packs) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= packs) { return; }
    const uint4 raw = input[i];
    const auto* src = reinterpret_cast<const __nv_bfloat162*>(&raw);
    alignas(16) half2 dst[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(src[j]);
        dst[j] = __floats2half2_rn(f.x, f.y);
    }
    output[i] = *reinterpret_cast<const uint4*>(dst);
}

inline void launch_fp8_input_fp16(const __nv_bfloat16* input, half* output, int elements,
                                  cudaStream_t stream) {
    const auto align = reinterpret_cast<std::uintptr_t>(input) |
                       reinterpret_cast<std::uintptr_t>(output);
    if ((elements & 7) == 0 && (align & 15U) == 0) {
        const int packs = elements / 8;
        fp8_input_fp16_vec8_kernel<<<(packs + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(input), reinterpret_cast<uint4*>(output), packs);
    } else {
        fp8_input_fp16_kernel<<<(elements + 255) / 256, 256, 0, stream>>>(input, output, elements);
    }
}

__device__ __forceinline__ std::uint64_t fp8_dflash_logit_key(float value, int id) {
    const std::uint32_t raw = __float_as_uint(value);
    const std::uint32_t ordered = (raw & 0x80000000u) ? ~raw : raw ^ 0x80000000u;
    return (static_cast<std::uint64_t>(ordered) << 32) | static_cast<std::uint32_t>(~id);
}

__device__ __forceinline__ std::uint64_t warp_bitonic_sort32_desc(std::uint64_t val, int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir = ((lane & k) == 0);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const std::uint64_t other = __shfl_xor_sync(0xffffffffU, val, j);
            const bool keep_max = ((lane & j) == 0) ? dir : !dir;
            val = keep_max ? (val > other ? val : other) : (val < other ? val : other);
        }
    }
    return val;
}

__device__ __forceinline__ std::uint64_t warp_bitonic_merge_top16_desc(
    std::uint64_t cur_top16, std::uint64_t new_sorted32, int lane) {
    const std::uint64_t rev_cur = __shfl_sync(0xffffffffU, cur_top16, 31 - lane);
    std::uint64_t merged = (lane < 16) ? new_sorted32 : rev_cur;
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const std::uint64_t other = __shfl_xor_sync(0xffffffffU, merged, j);
        merged = ((lane & j) == 0) ? (merged > other ? merged : other)
                                   : (merged < other ? merged : other);
    }
    return merged;
}

template <int SPLITK, int TilesPerCta>
__global__ __launch_bounds__(SPLITK * 32, 32 / SPLITK) void fp8_qpn_prepacked_vocab_top16_kernel(
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    const half* __restrict__ x, int vocab_rows, int k, int t, int global_id_offset,
    std::uint64_t* __restrict__ partial_keys) {
    __shared__ float cs[SPLITK][8 * 32];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + ((lane & 16) != 0 ? 4 : 0);
    const int blocks = k / 128;
    const int bq = blocks / SPLITK;
    const int extra = blocks % SPLITK;
    const int b0 = warp * bq + min(warp, extra);
    const int bend = b0 + bq + (warp < extra);
    const int total_tiles = (vocab_rows + 31) / 32;
    const int first_tile = static_cast<int>(blockIdx.x) * TilesPerCta;
    const int tile_count = min(TilesPerCta, total_tiles - first_tile);

    std::uint64_t top16[2] = {0ULL, 0ULL};
    for (int step = 0; step < tile_count; ++step) {
        const int tile_idx = first_tile + step;
        float c[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        for (int b = b0; b < bend; ++b) {
            uint4 cw[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const std::int64_t index =
                    (((static_cast<std::int64_t>(tile_idx) * blocks + b) * 8 + e) * 32) + lane;
                cw[e] = __ldcs(reinterpret_cast<const uint4*>(codes) + index);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const std::uint32_t words[4] = {cw[e].x, cw[e].y, cw[e].z, cw[e].w};
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    half2 b4[4];
                    fp8_decode_quad(words[2 * u], b4[0], b4[1]);
                    fp8_decode_quad(words[2 * u + 1], b4[2], b4[3]);
                    const unsigned* B = reinterpret_cast<const unsigned*>(b4);
                    const int kbase = b * 128 + e * 16 + u * 8;
                    uint4 a_raw{0U, 0U, 0U, 0U};
                    if (r < t) {
                        a_raw = __ldg(reinterpret_cast<const uint4*>(
                            x + static_cast<std::int64_t>(r) * k + kbase));
                    }
                    volta_mma_qp_n(c, a_raw.x, a_raw.y, B[0], B[1]);
                    volta_mma_qp_n(c, a_raw.z, a_raw.w, B[2], B[3]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = (i & 2) | ((lane & 16) != 0 ? 4 : 0) | (lane & 1);
            const int cl = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            cs[warp][row * 32 + qp * 8 + cl] = c[i];
        }
        __syncthreads();

        const int ocol = tile_idx * 32 + lane;
        const float row_scale = ocol < vocab_rows ? (__bfloat162float(scales[ocol]) * 256.0F) : 0.0F;
#pragma unroll
        for (int slot = 0; slot < 2; ++slot) {
            const int tok = warp + slot * SPLITK;
            if (tok < t) {
                std::uint64_t key = 0ULL;
                if (ocol < vocab_rows) {
                    float v = 0.0F;
#pragma unroll
                    for (int w = 0; w < SPLITK; ++w) { v += cs[w][tok * 32 + lane]; }
                    const float val = __bfloat162float(__float2bfloat16_rn(v * row_scale));
                    key = fp8_dflash_logit_key(val, global_id_offset + ocol);
                }
                const std::uint64_t sorted = warp_bitonic_sort32_desc(key, lane);
                top16[slot] = (step == 0) ? sorted : warp_bitonic_merge_top16_desc(top16[slot], sorted, lane);
            }
        }
        if (step + 1 < tile_count) { __syncthreads(); }
    }

    if (lane < 16) {
        const int parts = static_cast<int>(gridDim.x);
#pragma unroll
        for (int slot = 0; slot < 2; ++slot) {
            const int tok = warp + slot * SPLITK;
            if (tok < t) {
                partial_keys[(static_cast<std::size_t>(tok) * parts + blockIdx.x) * 16 + lane] =
                    top16[slot];
            }
        }
    }
}

template <int SPLITK>
__global__ __launch_bounds__(SPLITK * 32, 32 / SPLITK) void fp8_qpn_prepacked_vocab_argmax_kernel(
    const std::uint8_t* __restrict__ codes, const __nv_bfloat16* __restrict__ scales,
    const half* __restrict__ x, int k, int t, int valid_rows,
    float* __restrict__ tile_values, std::int32_t* __restrict__ tile_indices) {
    __shared__ float cs[SPLITK][8 * 32];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + ((lane & 16) != 0 ? 4 : 0);
    const int blocks = k / 128;
    const int bq = blocks / SPLITK;
    const int extra = blocks % SPLITK;
    const int b0 = warp * bq + min(warp, extra);
    const int bend = b0 + bq + (warp < extra);

    float c[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    for (int b = b0; b < bend; ++b) {
        uint4 cw[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const std::int64_t index =
                (((static_cast<std::int64_t>(blockIdx.x) * blocks + b) * 8 + e) * 32) + lane;
            cw[e] = __ldcs(reinterpret_cast<const uint4*>(codes) + index);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const std::uint32_t words[4] = {cw[e].x, cw[e].y, cw[e].z, cw[e].w};
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                half2 b4[4];
                fp8_decode_quad(words[2 * u], b4[0], b4[1]);
                fp8_decode_quad(words[2 * u + 1], b4[2], b4[3]);
                const unsigned* B = reinterpret_cast<const unsigned*>(b4);
                const int kbase = b * 128 + e * 16 + u * 8;
                uint4 a_raw{0U, 0U, 0U, 0U};
                if (r < t) {
                    a_raw = __ldg(reinterpret_cast<const uint4*>(
                        x + static_cast<std::int64_t>(r) * k + kbase));
                }
                volta_mma_qp_n(c, a_raw.x, a_raw.y, B[0], B[1]);
                volta_mma_qp_n(c, a_raw.z, a_raw.w, B[2], B[3]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = (i & 2) | ((lane & 16) != 0 ? 4 : 0) | (lane & 1);
        const int cl = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
        cs[warp][row * 32 + qp * 8 + cl] = c[i];
    }
    __syncthreads();

    const int ocol = static_cast<int>(blockIdx.x) * 32 + lane;
    const float row_scale = ocol < valid_rows ? (__bfloat162float(scales[ocol]) * 256.0F) : 0.0F;
    for (int tok = warp; tok < t; tok += SPLITK) {
        float best = -CUDART_INF_F;
        std::int32_t idx = INT32_MAX;
        if (ocol < valid_rows) {
            float v = 0.0F;
#pragma unroll
            for (int w = 0; w < SPLITK; ++w) v += cs[w][tok * 32 + lane];
            best = __bfloat162float(__float2bfloat16_rn(v * row_scale));
            idx = ocol;
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float pv = __shfl_down_sync(0xffffffffU, best, d);
            const std::int32_t pi = __shfl_down_sync(0xffffffffU, idx, d);
            if (argmax_better(pv, pi, best, idx)) { best = pv; idx = pi; }
        }
        if (lane == 0) {
            tile_values[tok * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x)] = best;
            tile_indices[tok * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x)] = idx;
        }
    }
}

template <class Publish>
__global__ void fp8_reduce_tile_winners(const float* tile_values,
    const std::int32_t* tile_indices, int tiles, Publish publish) {
    const int base = static_cast<int>(blockIdx.x) * tiles;
    float best = -CUDART_INF_F;
    std::int32_t index = INT32_MAX;
    for (int tile = static_cast<int>(threadIdx.x); tile < tiles; tile += static_cast<int>(blockDim.x)) {
        const float candidate = tile_values[base + tile];
        const auto row = tile_indices[base + tile];
        if (argmax_better(candidate, row, best, index)) {
            best = candidate;
            index = row;
        }
    }
    argmax_block_reduce(best, index);
    if (static_cast<int>(threadIdx.x) < Publish::kLanes) publish(best, index);
}

template <class Publish>
void launch_fp8_vocab_winner(const Tensor& x, const Weight& weight, const Tensor& scratch,
    int valid_rows, WorkspaceArena& workspace, cudaStream_t stream, Publish publish) {
    const int columns = x.ne[1];
    const int tiles = weight.n / 32;
    auto* tile_values = static_cast<float*>(scratch.data);
    auto* tile_indices = reinterpret_cast<std::int32_t*>(tile_values + tiles * columns);
    auto scope = workspace.scope();
    const auto activation = workspace.alloc(DType::FP16, {weight.k, columns});
    auto* image = static_cast<half*>(activation.data);
    const int count = weight.k * columns;
    launch_fp8_input_fp16(static_cast<const __nv_bfloat16*>(x.data), image, count, stream);
    fp8_qpn_prepacked_vocab_argmax_kernel<4><<<tiles, 128, 0, stream>>>(
        static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const __nv_bfloat16*>(weight.scales),
        image, weight.k, columns, valid_rows, tile_values, tile_indices);
    CUDA_CHECK(cudaGetLastError());
    fp8_reduce_tile_winners<<<columns, 256, 0, stream>>>(
        tile_values, tile_indices, tiles, publish);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

bool fp8_volta_qpn_supported(std::int32_t n, std::int32_t k, std::int32_t t) noexcept {
    if (n <= 0 || t <= 0) { return false; }
    // A lane consumes whole 128-byte lines, and the CTA's SPLITK warps split K by whole lines.
    // 8 is the floor every shipped SPLITK choice (8 or 16) divides down to (see the launcher).
    if (k % S::kKPerBlock != 0) { return false; }
    if (k / S::kKPerBlock < 8) { return false; }
    // Two 8-row A tiles cover T=9..16 in one pass over the weights. The W8 sibling rejected its
    // two-tile form because the 32x8 fused route already absorbed those rows for free; FP8 has no
    // 32x8 route, so here the alternative is chunking -- reading the whole weight twice -- and the
    // second tile wins easily.
    //
    // T=1 is excluded: the SIMT decode kernel reads 446.7 GB/s there against this kernel's 434.5,
    // because a single row leaves seven of the tile's eight A rows padded with zeros.
    return t >= 2 && t <= 4 * S::kRowsPerTile;
}

void launch_fp8_volta_qpn(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const std::int32_t n = out.ne[0];
    launch_fp8_volta_qpn_with_output(x, w, Fp8ContiguousOutput{static_cast<__nv_bfloat16*>(out.data),
                                                               n},
                                     n, stream);
}

void launch_fp8_prepacked_vocab_argmax_tp2(const Tensor& x, const Weight& weight,
    const Tensor& scratch, const Tensor& tokens, int valid_rows, WorkspaceArena& workspace,
    const std::array<void*, 2>& vote_storage, int rank, cudaStream_t stream) {
    const auto launch = [&]<int Rank>() {
        const Tp2ExchangeWinner<Rank, false> publish{
            {static_cast<Tp4WinnerMailboxes*>(vote_storage[0]),
             static_cast<Tp4WinnerMailboxes*>(vote_storage[1])},
            nullptr, static_cast<std::int32_t*>(tokens.data), weight.n};
        launch_fp8_vocab_winner(x, weight, scratch, valid_rows, workspace, stream, publish);
    };
    switch (rank) {
    case 0: launch.template operator()<0>(); break;
    case 1: launch.template operator()<1>(); break;
    }
}

void launch_fp8_prepacked_vocab_argmax_tp4(const Tensor& x, const Weight& weight,
    const Tensor& scratch, const Tensor& tokens, int valid_rows, WorkspaceArena& workspace,
    const std::array<void*, 4>& vote_storage, int rank, cudaStream_t stream) {
    const auto launch = [&]<int Rank>() {
        const Tp4ExchangeWinner<Rank, false> publish{
            {static_cast<Tp4WinnerMailboxes*>(vote_storage[0]),
             static_cast<Tp4WinnerMailboxes*>(vote_storage[1]),
             static_cast<Tp4WinnerMailboxes*>(vote_storage[2]),
             static_cast<Tp4WinnerMailboxes*>(vote_storage[3])},
            nullptr, static_cast<std::int32_t*>(tokens.data)};
        launch_fp8_vocab_winner(x, weight, scratch, valid_rows, workspace, stream, publish);
    };
    switch (rank) {
    case 0: launch.template operator()<0>(); break;
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    }
}

void launch_fp8_prepacked_vocab_top16_sm70(const Tensor& x, const Weight& weight,
    Tensor& keys, int global_id_offset, WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr int kSplitK = 4;
    constexpr int kTilesPerCta = 10;
    const int columns = x.ne[1];
    const int total_tiles = (weight.n + 31) / 32;
    const int parts = (total_tiles + kTilesPerCta - 1) / kTilesPerCta;
    auto scope = workspace.scope();
    const auto activation = workspace.alloc(DType::FP16, {weight.k, columns});
    auto* image = static_cast<half*>(activation.data);
    launch_fp8_input_fp16(static_cast<const __nv_bfloat16*>(x.data), image,
                          weight.k * columns, stream);
    Tensor partial = workspace.alloc(DType::I64, {16, parts, columns});
    fp8_qpn_prepacked_vocab_top16_kernel<kSplitK, kTilesPerCta>
        <<<parts, kSplitK * 32, 0, stream>>>(
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const __nv_bfloat16*>(weight.scales),
            image, weight.n, weight.k, columns, global_id_offset,
            static_cast<std::uint64_t*>(partial.data));
    CUDA_CHECK(cudaGetLastError());
    dflash2_finish_topk_keys_launch(partial, keys, parts, stream);
}

#endif // NINFER_VOLTA_BUILD

} // namespace ninfer::ops::detail
