#include "core/device.h"
#include "core/tensor.h"
#include "ops/linear/nvfp4/nvfp4_launch.h"
#include "ops/linear/nvfp4/nvfp4_volta_batch.cuh"
#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_qpn_split.cuh"

#include "ops/kernel/tp4_packet_row_norm.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {

#ifdef NINFER_VOLTA_BUILD

namespace {
__global__ void bf16_to_fp16_kernel(const __nv_bfloat16* __restrict__ input,
                                    half* __restrict__ output, std::int64_t count) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) { output[i] = __float2half(__bfloat162float(input[i])); }
}
template <int Rank, bool Fp16Output, int Width>
__global__ __launch_bounds__(512, 2) void nvfp4_swiglu_tp4_published_norm(
    const std::uint8_t* codes, const std::uint8_t* scales, float inverse_divisor,
    Bf16x8Pack* residual, const Bf16x8Pack* gain, Bf16x8Pack* image,
    Bf16x8Pack* inbox, unsigned* epochs, Tp4PacketRowNormScratch* scratch,
    int channel_packs, float eps, Nvfp4PairedSwiGluOutput<Fp16Output> output) {
    constexpr int K = 5120, N = 4352, Tile = 32, SplitK = 8;
    constexpr int NormParts = Tp4PacketRowNormScratch::kParts;
    constexpr int NormBlocks = NormParts * Width;
    const int tile = blockIdx.x;
    if (tile < NormBlocks) {
        tp4_packet_row_norm_part<Rank, RmsEpilogue::Offset, true, false, true>(
            residual, gain, image, nullptr, inbox, epochs, scratch, channel_packs, eps,
            tile % NormParts, tile / NormParts);
    } else {
        const int lane = threadIdx.x % Tile;
        if (lane % 16 == 0) {
            const int warp = threadIdx.x / Tile;
            const int partition = warp % SplitK;
            const int projection = warp / SplitK;
            const int first_group = partition * (K / 16 / SplitK);
            const int index = ((tile + projection * (N / Tile)) * (K / 16)
                               + first_group) * Tile + lane;
            asm volatile("prefetch.global.L2 [%0];" : : "l"(codes + index * 8));
            asm volatile("prefetch.global.L2 [%0];" : : "l"(scales + index));
        }
    }
    cooperative_groups::this_grid().sync();
    nvfp4_volta_qpn_prepacked_tile<1, SplitK, 2, Nvfp4PairedSwiGluOutput<Fp16Output>, half,
        true, true, false, true, 4>(
            codes, scales, reinterpret_cast<const half*>(image), N, K, Width,
            inverse_divisor, output, tile);
}

// Persistent cooperative TP2 kernel: overlaps single-peer 128-bit AllReduce + RMSNorm
// with L2 weight prefetches for SwiGLU, then executes all 272 paired tiles across the
// resident cooperative grid with zero inter-kernel launch or barrier overhead.
template <bool Fp16Output, int Width>
__global__ __launch_bounds__(512, 2) void nvfp4_swiglu_tp2_published_norm(
    const std::uint8_t* codes, const std::uint8_t* scales, float inverse_divisor,
    Bf16x8Pack* residual, const Bf16x8Pack* gain, Bf16x8Pack* image,
    Bf16x8Pack* inbox, unsigned* epochs, Tp4PacketRowNormScratch* scratch,
    int channel_packs, float eps, Nvfp4PairedSwiGluOutput<Fp16Output> output) {
    constexpr int K = 5120, N = 8704, Tile = 32, SplitK = 8, TotalTiles = N / Tile;
    constexpr int NormParts = Tp4PacketRowNormScratch::kParts;
    constexpr int NormBlocks = NormParts * Width;
    const int block = static_cast<int>(blockIdx.x);
    if (block < NormBlocks) {
        tp2_packet_row_norm_part<RmsEpilogue::Offset, true, false, true>(
            residual, gain, image, nullptr, inbox, epochs, scratch, channel_packs, eps,
            block % NormParts, block / NormParts);
    } else {
        const int lane = static_cast<int>(threadIdx.x) % Tile;
        if (lane % 16 == 0) {
            const int warp = static_cast<int>(threadIdx.x) / Tile;
            const int partition = warp % SplitK;
            const int projection = warp / SplitK;
            const int first_group = partition * (K / 16 / SplitK);
            const int index = ((block + projection * TotalTiles) * (K / 16)
                               + first_group) * Tile + lane;
            asm volatile("prefetch.global.L2 [%0];" : : "l"(codes + index * 8));
            asm volatile("prefetch.global.L2 [%0];" : : "l"(scales + index));
        }
    }
    cooperative_groups::this_grid().sync();
    for (int tile = block; tile < TotalTiles; tile += static_cast<int>(gridDim.x)) {
        nvfp4_volta_qpn_prepacked_tile<1, SplitK, 2, Nvfp4PairedSwiGluOutput<Fp16Output>, half,
            true, false, false, true, 8>(
                codes, scales, reinterpret_cast<const half*>(image), N, K, Width,
                inverse_divisor, output, tile);
        if (tile + static_cast<int>(gridDim.x) < TotalTiles) {
            __syncthreads();
        }
    }
}
} // namespace

void nvfp4_swiglu_tp4_published_norm_launch(
    const Tensor& residual, const Tensor& gain, const Tensor& input_image,
    const Weight& gate_up, const Tensor& output, void* mailbox,
    std::size_t channel_bytes, float eps, int rank, cudaStream_t stream) {
    const int channel_packs = static_cast<int>(channel_bytes / sizeof(Bf16x8Pack));
    auto* epochs = reinterpret_cast<unsigned*>(static_cast<std::uint8_t*>(mailbox) + 8 * channel_bytes);
    auto* scratch = reinterpret_cast<Tp4PacketRowNormScratch*>(epochs + channel_packs / 64);
    cudaLaunchAttribute cooperative{};
    cooperative.id = cudaLaunchAttributeCooperative;
    cooperative.val.cooperative = 1;
    cudaLaunchConfig_t config{};
    constexpr int Intermediate = 4352;
    config.gridDim = dim3(Intermediate / 32);
    config.blockDim = dim3(512);
    config.stream = stream;
    config.attrs = &cooperative;
    config.numAttrs = 1;
    const auto launch = [&]<int Rank, bool Fp16, int Width>() {
        CUDA_CHECK(cudaLaunchKernelEx(&config, nvfp4_swiglu_tp4_published_norm<Rank, Fp16, Width>,
            static_cast<const std::uint8_t*>(gate_up.qdata),
            static_cast<const std::uint8_t*>(gate_up.scales), 1.0F / gate_up.weight_scale_divisor,
            static_cast<Bf16x8Pack*>(residual.data), static_cast<const Bf16x8Pack*>(gain.data),
            static_cast<Bf16x8Pack*>(input_image.data), static_cast<Bf16x8Pack*>(mailbox),
            epochs, scratch, channel_packs, eps, Nvfp4PairedSwiGluOutput<Fp16>{output.data, Intermediate}));
    };
    const auto issue = [&]<int Rank>() {
        const auto width = [&]<int Width>() {
            if (output.dtype == DType::FP16) launch.template operator()<Rank, true, Width>();
            else launch.template operator()<Rank, false, Width>();
        };
        if (output.ne[1] == 8) width.template operator()<8>();
        else if (output.ne[1] == 6) width.template operator()<6>();
        else width.template operator()<5>();
    };
    switch (rank) {
    case 0: issue.template operator()<0>(); break;
    case 1: issue.template operator()<1>(); break;
    case 2: issue.template operator()<2>(); break;
    case 3: issue.template operator()<3>(); break;
    default: throw std::invalid_argument("TP4 published norm SwiGLU requires rank in [0, 3]");
    }
}

void nvfp4_swiglu_tp2_published_norm_launch(
    const Tensor& residual, const Tensor& gain, const Tensor& input_image,
    const Weight& gate_up, const Tensor& output, void* mailbox,
    std::size_t channel_bytes, float eps, cudaStream_t stream) {
    const int channel_packs = static_cast<int>(channel_bytes / sizeof(Bf16x8Pack));
    auto* epochs = reinterpret_cast<unsigned*>(static_cast<std::uint8_t*>(mailbox) + 2 * channel_bytes);
    auto* scratch = reinterpret_cast<Tp4PacketRowNormScratch*>(epochs + channel_packs / 64);
    cudaLaunchAttribute cooperative{};
    cooperative.id = cudaLaunchAttributeCooperative;
    cooperative.val.cooperative = 1;
    cudaLaunchConfig_t config{};
    constexpr int Intermediate = 8704;
    constexpr int TotalTiles = Intermediate / 32;
    config.blockDim = dim3(512);
    config.stream = stream;
    config.attrs = &cooperative;
    config.numAttrs = 1;
    const auto launch = [&]<bool Fp16, int Width>() {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        int sm_count = 80;
        CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
        int blocks_per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, nvfp4_swiglu_tp2_published_norm<Fp16, Width>, 512, 0));
        const int resident_grid = std::min(TotalTiles, std::max(1, blocks_per_sm * sm_count));
        config.gridDim = dim3(static_cast<unsigned>(resident_grid));
        CUDA_CHECK(cudaLaunchKernelEx(&config, nvfp4_swiglu_tp2_published_norm<Fp16, Width>,
            static_cast<const std::uint8_t*>(gate_up.qdata),
            static_cast<const std::uint8_t*>(gate_up.scales), 1.0F / gate_up.weight_scale_divisor,
            static_cast<Bf16x8Pack*>(residual.data), static_cast<const Bf16x8Pack*>(gain.data),
            static_cast<Bf16x8Pack*>(input_image.data), static_cast<Bf16x8Pack*>(mailbox),
            epochs, scratch, channel_packs, eps, Nvfp4PairedSwiGluOutput<Fp16>{output.data, Intermediate}));
    };
    const auto width = [&]<int Width>() {
        if (output.dtype == DType::FP16) launch.template operator()<true, Width>();
        else launch.template operator()<false, Width>();
    };
    if (output.ne[1] == 8) width.template operator()<8>();
    else if (output.ne[1] == 6) width.template operator()<6>();
    else width.template operator()<5>();
}

bool nvfp4_linear_swiglu_qpn_split_supported(std::int32_t n, std::int32_t k,
                                              std::int32_t t) noexcept {
    return n > 0 && (n % 256) == 0 && nvfp4_volta_qpn_supported(n / 2, k, t);
}

void nvfp4_linear_swiglu_batch_launch(const Tensor& x, const Weight& weight, Tensor& out,
                                      WorkspaceArena& workspace, cudaStream_t stream) {
    const int intermediate = weight.n / 2;
    if (out.dtype == DType::FP16) {
        launch_nvfp4_volta_batch_output<true>(
            x, weight, Nvfp4PairedSwiGluOutput<true>{out.data, intermediate},
            intermediate, workspace, stream);
    } else {
        launch_nvfp4_volta_batch_output<true>(
            x, weight, Nvfp4PairedSwiGluOutput<false>{out.data, intermediate},
            intermediate, workspace, stream);
    }
}

void nvfp4_linear_swiglu_qpn_split_launch(const Tensor& x, const Weight& weight, Tensor& out,
                                          float* gate_scratch, void* activation_scratch,
                                          cudaStream_t stream) {
    const std::int32_t k = x.ne[0];
    const std::int32_t t = x.ne[1];
    const std::int32_t kIntermediate = weight.n / 2;
    const std::int32_t kMTileOffset  = kIntermediate / 128;
    const float inverse_weight_divisor = 1.0F / weight.weight_scale_divisor;
    const auto* x_fp16 = x.dtype == DType::FP16 ? static_cast<const half*>(x.data)
                                               : static_cast<const half*>(activation_scratch);
    const std::int64_t activation_count = static_cast<std::int64_t>(k) * t;
    if (x.dtype == DType::BF16) {
        bf16_to_fp16_kernel<<<static_cast<int>((activation_count + 255) / 256), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<half*>(activation_scratch),
            activation_count);
    }

    auto launch_output = [&]<bool Fp16Image>() {
        if (weight.layout == QuantLayout::VoltaQpnPrepacked &&
            (kIntermediate == 8704 || kIntermediate == 4352 ||
             (kIntermediate == 17408 && weight.volta_fp32_scale)) &&
            k == 5120 && t >= 4 && (t <= 6 ||
                (t == 8 && kIntermediate == 4352 && weight.volta_fp32_scale))) {
            if (t == 8) {
                nvfp4_volta_qpn_prepacked_kernel<1, 8, 2, Nvfp4PairedSwiGluOutput<Fp16Image>,
                                                half, true, true, false, true, 4, 16>
                    <<<kIntermediate / 16, 256, 0, stream>>>(
                        static_cast<const std::uint8_t*>(weight.qdata),
                        static_cast<const std::uint8_t*>(weight.scales), x_fp16,
                        kIntermediate, k, t, inverse_weight_divisor,
                        Nvfp4PairedSwiGluOutput<Fp16Image>{out.data, kIntermediate});
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            auto launch = [&]<bool Fp32Scale, bool Streaming, int GroupUnroll>() {
                nvfp4_volta_qpn_prepacked_kernel<1, 8, 2, Nvfp4PairedSwiGluOutput<Fp16Image>, half,
                                                true, Streaming, false, Fp32Scale, GroupUnroll>
                    <<<kIntermediate / 32, 512, 0, stream>>>(
                        static_cast<const std::uint8_t*>(weight.qdata),
                        static_cast<const std::uint8_t*>(weight.scales), x_fp16,
                        kIntermediate, k, t, inverse_weight_divisor,
                        Nvfp4PairedSwiGluOutput<Fp16Image>{out.data, kIntermediate});
            };
            // The TP4 shard uses streaming loads. The TP1 and TP2 shapes
            // sustain higher cold-weight bandwidth with cached loads.
            if (kIntermediate == 4352) {
                if (weight.volta_fp32_scale) { launch.template operator()<true, true, 4>(); }
                else { launch.template operator()<false, true, 4>(); }
            } else {
                if (weight.volta_fp32_scale) { launch.template operator()<true, false, 8>(); }
                else { launch.template operator()<false, false, 8>(); }
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }

        Weight gate_weight = weight;
        gate_weight.n      = kIntermediate;

        Weight up_weight = weight;
        up_weight.n       = kIntermediate;
        up_weight.qdata   = static_cast<const std::uint8_t*>(weight.qdata) +
                           static_cast<std::int64_t>(kIntermediate) * (k / 2);
        up_weight.scales = static_cast<const std::uint8_t*>(weight.scales) +
            (weight.layout == QuantLayout::VoltaQpnPrepacked
                 ? static_cast<std::int64_t>(kIntermediate) * (k / 16)
                 : static_cast<std::int64_t>(kMTileOffset) * (k / 64) * 512);

        launch_nvfp4_volta_qpn_with_fp16_activation(
            x, gate_weight, x_fp16, Nvfp4Fp32ContiguousOutput{gate_scratch, kIntermediate},
            kIntermediate, inverse_weight_divisor, stream);
        launch_nvfp4_volta_qpn_with_fp16_activation(
            x, up_weight, x_fp16,
            Nvfp4SwiGluFromGateOutput<Fp16Image>{gate_scratch, out.data,
                                      kIntermediate},
            kIntermediate, inverse_weight_divisor, stream);
    };
    if (out.dtype == DType::FP16) { launch_output.template operator()<true>(); }
    else { launch_output.template operator()<false>(); }
    CUDA_CHECK(cudaGetLastError());
}

#endif // NINFER_VOLTA_BUILD

} // namespace ninfer::ops::detail
