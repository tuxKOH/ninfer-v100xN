#include "ops/linear/w8/w8_rowsplit_gemm_simt.cuh"

#include "ops/common/math.h"
#include "core/device.h"
#include "ops/common/token_slices.h"
#include "ops/linear/w8/w8_launch.h"

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kRowsPerBlockDefault = 8;
constexpr int kStages              = 2;

#ifdef NINFER_VOLTA_BUILD
// Same "request the max shared-memory carveout once" pattern as q5_rowsplit_gemv's occupancy
// fix -- ncu showed shared memory co-limiting at the same block count as registers once the
// launch_bounds fix above landed, so raising the carveout gives the higher minBlocks target
// room to actually take effect instead of shared memory silently capping it back down.
template <typename KernelPtr>
inline void w8_simt_request_max_shared_carveout(KernelPtr kernel) {
    static bool done = [&] {
        cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)done;
}
#endif

template <int ColsPerWarp, int ColWarpsPerRow, bool Full>
void launch_tt(const __nv_bfloat16* xp, const std::uint8_t* codes, const std::uint8_t* scales,
               __nv_bfloat16* outp, std::int32_t n, std::int32_t k, std::int32_t t,
               std::int32_t padded_k, std::int32_t full_slabs, cudaStream_t stream) {
    constexpr int kBlockThreads = kRowsPerBlockDefault * 32;
    constexpr int kRowsPerCta = kRowsPerBlockDefault / ColWarpsPerRow;
    constexpr int kColsPerCta = ColsPerWarp * ColWarpsPerRow;
    const dim3 grid(static_cast<unsigned>(div_up(n, kRowsPerCta)),
                    static_cast<unsigned>(div_up(t, kColsPerCta)), 1u);
    const W8ContiguousOutput output{outp, n};
#ifdef NINFER_VOLTA_BUILD
    w8_simt_request_max_shared_carveout(
        w8_rowsplit_gemm_simt_kernel<W8RowSplitSimtSchedule, ColsPerWarp, kRowsPerBlockDefault,
                                     kStages, Full, W8Epilogue::Store, W8ContiguousOutput,
                                     ColWarpsPerRow>);
#endif
    w8_rowsplit_gemm_simt_kernel<W8RowSplitSimtSchedule, ColsPerWarp, kRowsPerBlockDefault, kStages,
                                 Full, W8Epilogue::Store, W8ContiguousOutput,
                                 ColWarpsPerRow><<<grid, kBlockThreads, 0, stream>>>(
        xp, codes, scales, output, n, k, t, padded_k, full_slabs);
}

template <int ColsPerWarp, int ColWarpsPerRow, bool Full>
void launch_slice(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const auto* xp       = static_cast<const __nv_bfloat16*>(x.data);
    const bool aligned_x = (x.ne[0] % 8) == 0 && (reinterpret_cast<std::uintptr_t>(xp) & 0xfu) == 0;
    const std::int32_t full_slabs = aligned_x ? x.ne[0] / 1024 : 0;

    launch_tt<ColsPerWarp, ColWarpsPerRow, Full>(xp, static_cast<const std::uint8_t*>(w.qdata),
                                 static_cast<const std::uint8_t*>(w.scales),
                                 static_cast<__nv_bfloat16*>(out.data), out.ne[0], x.ne[0], x.ne[1],
                                 w.padded_shape[1], full_slabs, stream);
    CUDA_CHECK(cudaGetLastError());
}

template <int ColsPerWarp, int ColWarpsPerRow = 1>
void launch_route(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    constexpr int kRowsPerCta = kRowsPerBlockDefault / ColWarpsPerRow;
    constexpr int kColsPerCta = ColsPerWarp * ColWarpsPerRow;
    // The exact/full specialization makes nvcc fully unroll the column loop on sm_70 and spills
    // badly. First measured on the paired-warp C16 route (T=16: 53.0 ms versus 19.0 ms for the
    // otherwise identical predicated body), which was excluded via ColWarpsPerRow == 1 -- but
    // that exclusion *kept* the full body for the one-warp schedules, where the identical spill
    // fires whenever T % kColsPerCta == 0. For r8_c8 that was T=8: the only such T reaching this
    // route at the time, since T<8 fails the modulo and T>8 was then intercepted by r4_c16 (that
    // interception has since been removed, so T=16/24/32 reach it too, and would spill likewise
    // were the full body still enabled). Measured across the whole W8 inventory at the time of
    // the fix, T=7 -> T=8: lm_head 6.41 -> 27.36 ms, mtp_mlp_gate_up 0.91 -> 3.81 ms,
    // mtp_attn_qkv_gv 0.41 -> 1.56 ms -- 3.3-4.3x, and T=8 is slower than T=16 in every shape.
    // With MTP3 that lands exactly on C2, which is where measured concurrency regresses.
    // No Volta route wants the full body; keep it for sm_120a, where it is a win.
#ifdef NINFER_VOLTA_BUILD
    constexpr bool kAllowFullSpecialization = false;
#else
    constexpr bool kAllowFullSpecialization = true;
#endif
    const bool full = kAllowFullSpecialization && ColWarpsPerRow == 1 &&
                      (out.ne[0] % kRowsPerCta) == 0 && (x.ne[1] % kColsPerCta) == 0;
    for_each_token_slice(x.ne[1], kColsPerCta, [&](std::int32_t offset, std::int32_t count) {
        const Tensor x_slice = x.slice(1, offset, count);
        Tensor out_slice     = out.slice(1, offset, count);
        if (full) {
            launch_slice<ColsPerWarp, ColWarpsPerRow, true>(x_slice, w, out_slice, stream);
        } else {
            launch_slice<ColsPerWarp, ColWarpsPerRow, false>(x_slice, w, out_slice, stream);
        }
    });
}

#ifdef NINFER_VOLTA_BUILD
template <int Columns>
__global__ __launch_bounds__(128, 8) void w8_volta_draft_kv_kernel(
    const __nv_bfloat16* input, const std::int8_t* weight, const half* scales,
    __nv_bfloat16* output, int columns) {
    constexpr int K = 5120, N = 1024;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const auto* code_row = weight + row * K;
    const auto* scale_row = scales + row * (K / 32);
    float sum[Columns]{};

    // The row-split projection assigns eight consecutive K values to
    // each lane. Keep every lane's FMA order and the final warp tree.
#pragma unroll 2
    for (int phase = 0; phase < K / 256; ++phase) {
        const int channel = phase * 256 + lane * 8;
        const auto code = __ldg(reinterpret_cast<const uint2*>(code_row + channel));
        const float scale = __half2float(__ldg(scale_row + channel / 32));
        float w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned bits = i < 4 ? code.x : code.y;
            w[i] = float(static_cast<std::int8_t>(bits >> ((i % 4) * 8))) * scale;
        }
#pragma unroll
        for (int token = 0; token < Columns; ++token) {
            if (token < columns) {
                const auto x = __ldg(reinterpret_cast<const uint4*>(input + token * K + channel));
                const float2 pairs[]{bf16x2_bits_to_float2(x.x), bf16x2_bits_to_float2(x.y),
                                     bf16x2_bits_to_float2(x.z), bf16x2_bits_to_float2(x.w)};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum[token] = fmaf(w[i * 2], pairs[i].x, sum[token]);
                    sum[token] = fmaf(w[i * 2 + 1], pairs[i].y, sum[token]);
                }
            }
        }
    }
#pragma unroll
    for (int token = 0; token < Columns; ++token) {
        if (token < columns) {
            const float result = warp_reduce_sum(sum[token]);
            if (lane == 0) output[token * N + row] = __float2bfloat16_rn(result);
        }
    }
}
#endif
} // namespace

#ifdef NINFER_VOLTA_BUILD
void launch_w8_volta_draft_kv(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const auto input = static_cast<const __nv_bfloat16*>(x.data);
    const auto codes = static_cast<const std::int8_t*>(w.qdata);
    const auto scales = static_cast<const half*>(w.scales);
    auto output = static_cast<__nv_bfloat16*>(out.data);
    const int columns = x.ne[1];
    if (columns <= 4) {
        w8_volta_draft_kv_kernel<4><<<256, 128, 0, stream>>>(input, codes, scales, output, columns);
    } else {
        w8_volta_draft_kv_kernel<8><<<256, 128, 0, stream>>>(input, codes, scales, output, columns);
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif

void launch_w8_simt_r8_c4(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_route<4>(x, w, out, stream);
}

void launch_w8_simt_r8_c8(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_route<8>(x, w, out, stream);
}

void launch_w8_simt_r4_c16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_route<8, 2>(x, w, out, stream);
}

} // namespace ninfer::ops::detail
