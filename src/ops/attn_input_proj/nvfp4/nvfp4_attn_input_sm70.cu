#include "ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.h"

#include "core/device.h"
#include "core/layout.h"
#include "ops/kernel/tp4_packet_row_norm.cuh"
#include "ops/linear/nvfp4/nvfp4_cutlass_sm70.h"
#include "ops/linear/nvfp4/nvfp4_launch.h"
#include "ops/linear/nvfp4/nvfp4_volta_batch.cuh"
#include "ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh"

#include <cooperative_groups.h>

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

template <class Geometry>
struct AttentionOutput {
    using Sections = Nvfp4AttnInputSections<Geometry>;
    static constexpr int Q = Sections::kQueryRows;
    static constexpr int K = Sections::kKeyRows;
    __nv_bfloat16* query;
    __nv_bfloat16* key;
    __nv_bfloat16* gate;
    __nv_bfloat16* value;

    __device__ __forceinline__ void store(int row, int token, float result) const {
        const auto offset = static_cast<std::int64_t>(token);
        const auto rounded = __float2bfloat16_rn(result);
        if (row < Q) { query[offset * Q + row] = rounded; }
        else if (row < Q + K) { key[offset * K + row - Q] = rounded; }
        else if (row < 2 * Q + K) { gate[offset * Q + row - Q - K] = rounded; }
        else { value[offset * K + row - 2 * Q - K] = rounded; }
    }
};

template <class Geometry>
__global__ void split_attention_output(const __nv_bfloat16* projected,
                                       AttentionOutput<Geometry> output, std::int64_t count) {
    // Copy already-rounded BF16 values, rather than creating a second precision boundary.
    const auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    using O = AttentionOutput<Geometry>;
    const int row = static_cast<int>(i % Geometry::kOutputRows);
    const auto token = i / Geometry::kOutputRows;
    if (row < O::Q) { output.query[token * O::Q + row] = projected[i]; }
    else if (row < O::Q + O::K) { output.key[token * O::K + row - O::Q] = projected[i]; }
    else if (row < 2 * O::Q + O::K) {
        output.gate[token * O::Q + row - O::Q - O::K] = projected[i];
    } else { output.value[token * O::K + row - 2 * O::Q - O::K] = projected[i]; }
}

template <class Geometry>
void launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate, Tensor& k,
            Tensor& v, WorkspaceArena* workspace, cudaStream_t stream) {
    AttentionOutput<Geometry> output{static_cast<__nv_bfloat16*>(q.data),
                                      static_cast<__nv_bfloat16*>(k.data),
                                      static_cast<__nv_bfloat16*>(gate.data),
                                      static_cast<__nv_bfloat16*>(v.data)};
    if (workspace != nullptr && weight.layout == QuantLayout::VoltaQpnPrepacked &&
        nvfp4_volta_batch_supported(weight.n, weight.k, x.ne[1])) {
        launch_nvfp4_volta_batch_output(x, weight, output, weight.n, *workspace, stream);
        return;
    }
    if (workspace != nullptr &&
        nvfp4_volta_qpn_precast_supported(weight.n, weight.k, x.ne[1])) {
        launch_nvfp4_volta_qpn_with_precast_output(x, weight, output, weight.n, *workspace, stream);
        return;
    }
    if (x.ne[1] >= 128 && workspace != nullptr) {
        auto scope = workspace->scope();
        auto projected = workspace->alloc(DType::BF16, {weight.n, x.ne[1]});
        nvfp4_cutlass_sm70_launch(x, weight, projected, *workspace, stream);
        const auto count = static_cast<std::int64_t>(weight.n) * x.ne[1];
        split_attention_output<Geometry><<<static_cast<unsigned>((count + 255) / 256), 256,
                                           0, stream>>>(
            static_cast<const __nv_bfloat16*>(projected.data), output, count);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // QPN writes directly to the four final planes, including all MTP verifier widths.
    for (int begin = 0; begin < x.ne[1]; begin += kNvfp4VoltaQpnMaxTokens) {
        const int active = std::min(kNvfp4VoltaQpnMaxTokens, x.ne[1] - begin);
        auto chunk = x.slice(1, begin, active);
        AttentionOutput<Geometry> chunk_output{
            output.query + static_cast<std::int64_t>(begin) * output.Q,
            output.key + static_cast<std::int64_t>(begin) * output.K,
            output.gate + static_cast<std::int64_t>(begin) * output.Q,
            output.value + static_cast<std::int64_t>(begin) * output.K};
        launch_nvfp4_volta_qpn_with_output(chunk, weight, chunk_output, weight.n,
                                           1.0F / weight.weight_scale_divisor, stream);
    }
}

template <int Width>
__global__ __launch_bounds__(256, 4) void tp2_published_norm_attn_input(
    const std::uint8_t* codes, const std::uint8_t* scales, float inverse_divisor,
    Bf16x8Pack* residual, const Bf16x8Pack* gamma, Bf16x8Pack* image,
    Bf16x8Pack* inbox, unsigned* epochs, Tp4PacketRowNormScratch* scratch,
    int channel_packs, float eps,
    AttentionOutput<Nvfp4AttnInputTp2ColumnGeometry> output) {
    constexpr int Parts = Tp4PacketRowNormScratch::kParts;
    constexpr int NormBlocks = Parts * Width;
    constexpr int N = 7168, K = 5120, SplitK = 8, Tile = 32, TotalTiles = N / Tile;
    const int block = static_cast<int>(blockIdx.x);
    const int grid = static_cast<int>(gridDim.x);
    if (block < NormBlocks) {
        tp2_packet_row_norm_part<RmsEpilogue::Offset, true, false, true>(
            residual, gamma, image, nullptr, inbox, epochs, scratch, channel_packs, eps,
            block % Parts, block / Parts);
    } else if (block < TotalTiles) {
        const int lane = static_cast<int>(threadIdx.x) % Tile;
        if (lane % 16 == 0) {
            const int group = (static_cast<int>(threadIdx.x) / Tile) * (K / 16 / SplitK);
            const int index = (block * (K / 16) + group) * Tile + lane;
            asm volatile("prefetch.global.L2 [%0];" : : "l"(codes + index * 8));
            asm volatile("prefetch.global.L2 [%0];" : : "l"(scales + index));
        }
    }
    cooperative_groups::this_grid().sync();
    for (int tile = block; tile < TotalTiles; tile += grid) {
        nvfp4_volta_qpn_prepacked_tile<1, SplitK, 2,
            AttentionOutput<Nvfp4AttnInputTp2ColumnGeometry>, half,
            false, true, false, true, 4>(
                codes, scales, reinterpret_cast<const half*>(image), N, K, Width,
                inverse_divisor, output, tile);
        if (tile + grid < TotalTiles) {
            __syncthreads();
        }
    }
}

} // namespace

std::size_t nvfp4_attn_input_sm70_workspace_bytes(int rows, int tokens) {
    if (tokens < 128) {
        return std::max(nvfp4_volta_qpn_precast_workspace_bytes(rows, 5120, tokens),
                        nvfp4_volta_batch_workspace_bytes(rows, 5120, tokens));
    }
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {rows, tokens});
    (void)layout.alloc_bytes(nvfp4_cutlass_sm70_workspace_bytes(rows, 5120, tokens));
    return layout.peak_bytes(1);
}

void nvfp4_attn_input_sm70_launch(const Tensor& x, const Weight& weight, Tensor& q,
                                 Tensor& gate, Tensor& k, Tensor& v,
                                 WorkspaceArena* workspace, cudaStream_t stream) {
    if (weight.n == Nvfp4AttnInputGeometry::kOutputRows) {
        launch<Nvfp4AttnInputGeometry>(x, weight, q, gate, k, v, workspace, stream);
    } else {
        launch<Nvfp4AttnInputTp2ColumnGeometry>(x, weight, q, gate, k, v, workspace, stream);
    }
}

void nvfp4_attn_input_sm70_published_tp2_launch(const Tensor& image, const Weight& weight,
                                                Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                                                const Tensor& residual, const Tensor& norm_weight,
                                                void* mailbox, std::size_t channel_bytes,
                                                float eps, cudaStream_t stream) {
    const AttentionOutput<Nvfp4AttnInputTp2ColumnGeometry> output{
        static_cast<__nv_bfloat16*>(q.data),
        static_cast<__nv_bfloat16*>(k.data),
        static_cast<__nv_bfloat16*>(gate.data),
        static_cast<__nv_bfloat16*>(v.data)};
    const int channel_packs = static_cast<int>(channel_bytes / sizeof(Bf16x8Pack));
    auto* epochs = reinterpret_cast<unsigned*>(static_cast<std::uint8_t*>(mailbox) + 2 * channel_bytes);
    auto* scratch = reinterpret_cast<Tp4PacketRowNormScratch*>(epochs + channel_packs / 64);
    cudaLaunchAttribute cooperative{};
    cooperative.id = cudaLaunchAttributeCooperative;
    cooperative.val.cooperative = 1;
    cudaLaunchConfig_t config{};
    config.blockDim = dim3(256);
    config.stream = stream;
    config.attrs = &cooperative;
    config.numAttrs = 1;
    const auto launch_width = [&]<int Width>() {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        int sm_count = 80;
        CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
        int blocks_per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, tp2_published_norm_attn_input<Width>, 256, 0));
        const int resident_grid = std::min(224, std::max(1, blocks_per_sm * sm_count));
        config.gridDim = dim3(static_cast<unsigned>(resident_grid));
        CUDA_CHECK(cudaLaunchKernelEx(&config, tp2_published_norm_attn_input<Width>,
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), 1.0F / weight.weight_scale_divisor,
            static_cast<Bf16x8Pack*>(residual.data), static_cast<const Bf16x8Pack*>(norm_weight.data),
            static_cast<Bf16x8Pack*>(image.data), static_cast<Bf16x8Pack*>(mailbox),
            epochs, scratch, channel_packs, eps, output));
    };
    if (image.ne[1] == 8) launch_width.template operator()<8>();
    else if (image.ne[1] == 6) launch_width.template operator()<6>();
    else if (image.ne[1] == 5) launch_width.template operator()<5>();
    else throw std::invalid_argument("TP2 published attention projection requires width 5, 6, or 8");
}

} // namespace ninfer::ops::detail
