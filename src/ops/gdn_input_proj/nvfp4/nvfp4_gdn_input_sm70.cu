#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.h"

#include "core/device.h"
#include "core/layout.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_output.cuh"
#include "ops/gdn_input_proj/gdn_conv.cuh"
#include "ops/gdn_gating_proj/bf16/bf16_gdn_control_exact.cuh"
#include "ops/linear/nvfp4/nvfp4_cutlass_sm70.h"
#include "ops/linear/nvfp4/nvfp4_launch.h"
#include "ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh"
#include "ops/linear/nvfp4/nvfp4_volta_batch.cuh"

#include "ops/kernel/tp4_packet_row_norm.cuh"

#include <algorithm>
#include <cooperative_groups.h>

namespace ninfer::ops::detail {
namespace {

// Narrow column-shard record route. Projection still materializes the same BF16
// values, but its shared column tile also supplies the chronological convolution.
template <class Geometry>
struct Nvfp4GdnConvRecordOutput {
    __nv_bfloat16* record;
    __nv_bfloat16* z;
    const __nv_bfloat16* conv_weight;
    const __nv_bfloat16* state;
    const std::int32_t* initial_slots;
    const std::int32_t* valid_columns;
    __nv_bfloat16* query;
    __nv_bfloat16* key;
    __nv_bfloat16* value;
    int width;

    template <int Tokens>
    __device__ __forceinline__ void store(int row, const float (&projected)[Tokens]) const {
        using Sections = Nvfp4GdnInputSections<Geometry>;
        constexpr int QueryRows = Sections::kKeyRows, ValueRows = Sections::kValueRows;
        constexpr int Channels = 2 * QueryRows + ValueRows;
        if (row >= Channels) {
#pragma unroll
            for (int token = 0; token < Tokens; ++token) {
                if (token < width) {
                    z[token * ValueRows + row - Channels] = __float2bfloat16_rn(projected[token]);
                }
            }
            return;
        }
        const auto base = static_cast<std::int64_t>(initial_slots[0]) * Channels * 3;
        float s0 = __bfloat162float(state[base + row]);
        float s1 = __bfloat162float(state[base + Channels + row]);
        float s2 = __bfloat162float(state[base + 2 * Channels + row]);
        const float w0 = __bfloat162float(conv_weight[row]);
        const float w1 = __bfloat162float(conv_weight[Channels + row]);
        const float w2 = __bfloat162float(conv_weight[2 * Channels + row]);
        const float w3 = __bfloat162float(conv_weight[3 * Channels + row]);
        const int valid = valid_columns == nullptr ? width : min(width, max(0, valid_columns[0]));
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            if (token >= width) { break; }
            const auto represented = __float2bfloat16_rn(projected[token]);
            record[token * Channels + row] = represented;
            __nv_bfloat16 output = __float2bfloat16_rn(0.0F);
            if (token < valid) {
                const float p = __bfloat162float(represented);
                float conv = fmaf(w0, s0, 0.0F);
                conv = fmaf(w1, s1, conv);
                conv = fmaf(w2, s2, conv);
                conv = fmaf(w3, p, conv);
                output = __float2bfloat16_rn(silu(conv));
                s0 = s1;
                s1 = s2;
                s2 = p;
            }
            if (row < QueryRows) { query[token * QueryRows + row] = output; }
            else if (row < 2 * QueryRows) {
                key[token * QueryRows + row - QueryRows] = output;
            } else { value[token * ValueRows + row - 2 * QueryRows] = output; }
        }
    }
};

// Assign one lane to each token/channel pair after the rounded projection tile.
// A lane reads the preceding projected tokens directly from this CTA's tile.
template <class Geometry>
struct Nvfp4GdnParallelRecord {
    Nvfp4GdnConvRecordOutput<Geometry> output;

    __device__ __forceinline__ void store_tile(int channel, int token,
                                               const __nv_bfloat16* tile) const {
        using Sections = Nvfp4GdnInputSections<Geometry>;
        constexpr int QueryRows = Sections::kKeyRows, ValueRows = Sections::kValueRows;
        constexpr int Channels = 2 * QueryRows + ValueRows, TileWidth = 32;
        const int lane = channel % TileWidth;
        const auto projected = tile[token * TileWidth + lane];
        if (channel >= Channels) {
            output.z[token * ValueRows + channel - Channels] = projected;
            return;
        }
        output.record[token * Channels + channel] = projected;
        auto convolved = __float2bfloat16_rn(0.0F);
        const int valid = output.valid_columns == nullptr ? output.width : output.valid_columns[0];
        if (token < valid) {
            const auto state_base = static_cast<std::int64_t>(output.initial_slots[0]) * 3 * Channels + channel;
            float sum = 0.0F;
#pragma unroll
            for (int tap = 0; tap < 4; ++tap) {
                const int position = token + tap - 3;
                const auto input = position < 0 ? output.state[state_base + (position + 3) * Channels]
                                                : tile[position * TileWidth + lane];
                sum = fmaf(__bfloat162float(output.conv_weight[tap * Channels + channel]),
                           __bfloat162float(input), sum);
            }
            convolved = __float2bfloat16_rn(silu(sum));
        }
        if (channel < QueryRows) output.query[token * QueryRows + channel] = convolved;
        else if (channel < 2 * QueryRows) output.key[token * QueryRows + channel - QueryRows] = convolved;
        else output.value[token * ValueRows + channel - 2 * QueryRows] = convolved;
    }
};

struct GdnControlPointers {
    const __nv_bfloat16* projection;
    const float* a_log;
    const float* dt_bias;
    float* g;
    float* beta;
};

template <int Rank, int Width, bool ComputeControl = false>
__global__ __launch_bounds__(256, 2) void tp4_published_norm_gdn_record(
    const std::uint8_t* codes, const std::uint8_t* scales, float inverse_divisor,
    Bf16x8Pack* residual, const Bf16x8Pack* gamma, Bf16x8Pack* normalized,
    Bf16x8Pack* image, Bf16x8Pack* inbox, unsigned* epochs,
    Tp4PacketRowNormScratch* scratch, int channel_packs, float eps,
    Nvfp4GdnParallelRecord<Nvfp4GdnInputTp4ColumnGeometry> record, GdnControlPointers control) {
    constexpr int Parts = Tp4PacketRowNormScratch::kParts;
    constexpr int NormBlocks = Parts * Width;
    constexpr int N = 4096, K = 5120, SplitK = 8, Tile = 32;
    const int block = blockIdx.x;
    const int tile = block - NormBlocks;
    if (block < NormBlocks) {
        tp4_packet_row_norm_part<Rank, RmsEpilogue::Offset, false, true, true>(
            residual, gamma, normalized, image, inbox, epochs, scratch, channel_packs, eps,
            block % Parts, block / Parts);
    } else {
        // Prime the first packed group while the previous projection's
        // four contributions are reduced and normalized.
        const int lane = threadIdx.x % Tile;
        if (lane % 16 == 0) {
            const int group = (threadIdx.x / Tile) * (K / 16 / SplitK);
            const int index = (tile * (K / 16) + group) * Tile + lane;
            asm volatile("prefetch.global.L2 [%0];" : : "l"(codes + index * 8));
            asm volatile("prefetch.global.L2 [%0];" : : "l"(scales + index));
        }
    }
    cooperative_groups::this_grid().sync();
    if (block >= NormBlocks) {
        nvfp4_volta_qpn_prepacked_tile<1, SplitK, 2,
            Nvfp4GdnParallelRecord<Nvfp4GdnInputTp4ColumnGeometry>, half,
            false, true, true, true, 4>(
                codes, scales, reinterpret_cast<const half*>(image), N, K, Width,
                inverse_divisor, record, tile);
    } else if constexpr (ComputeControl) {
        static_assert(Width == 5);
        constexpr int Heads = 12;
        // Once the norm is visible, reuse its blocks for the independent controls.
        if (block < Heads) {
            bf16_gdn_control_exact<Heads, Width, 8>(block, 0,
                reinterpret_cast<const __nv_bfloat16*>(normalized),
                control.projection, control.projection + Heads * K,
                control.a_log, control.dt_bias, control.g, control.beta);
        }
    }
}

template <int Width, bool ComputeControl = false>
__global__ __launch_bounds__(256, 4) void tp2_published_norm_gdn_record(
    const std::uint8_t* codes, const std::uint8_t* scales, float inverse_divisor,
    Bf16x8Pack* residual, const Bf16x8Pack* gamma, Bf16x8Pack* normalized,
    Bf16x8Pack* image, Bf16x8Pack* inbox, unsigned* epochs,
    Tp4PacketRowNormScratch* scratch, int channel_packs, float eps,
    Nvfp4GdnParallelRecord<Nvfp4GdnInputTp2ColumnGeometry> record, GdnControlPointers control) {
    constexpr int Parts = Tp4PacketRowNormScratch::kParts;
    constexpr int NormBlocks = Parts * Width;
    constexpr int N = 8192, K = 5120, SplitK = 8, Tile = 32, TotalTiles = N / Tile;
    constexpr int Heads = 24;
    const int block = static_cast<int>(blockIdx.x);
    const int grid = static_cast<int>(gridDim.x);
    const bool dedicated_control = ComputeControl && grid >= TotalTiles + Heads;
    if (block < NormBlocks) {
        tp2_packet_row_norm_part<RmsEpilogue::Offset, false, true, true>(
            residual, gamma, normalized, image, inbox, epochs, scratch, channel_packs, eps,
            block % Parts, block / Parts);
    } else {
        const int prefetch_tile = dedicated_control ? (block - Heads) : block;
        if (prefetch_tile >= 0 && prefetch_tile < TotalTiles) {
            const int lane = static_cast<int>(threadIdx.x) % Tile;
            if (lane % 16 == 0) {
                const int group = (static_cast<int>(threadIdx.x) / Tile) * (K / 16 / SplitK);
                const int index = (prefetch_tile * (K / 16) + group) * Tile + lane;
                asm volatile("prefetch.global.L2 [%0];" : : "l"(codes + index * 8));
                asm volatile("prefetch.global.L2 [%0];" : : "l"(scales + index));
            }
        }
    }
    cooperative_groups::this_grid().sync();
    if (dedicated_control) {
        if (block < Heads) {
            bf16_gdn_control_exact<Heads, Width, 8>(block, 0,
                reinterpret_cast<const __nv_bfloat16*>(normalized),
                control.projection, control.projection + Heads * K,
                control.a_log, control.dt_bias, control.g, control.beta);
            return;
        }
        const int tile = block - Heads;
        if (tile < TotalTiles) {
            nvfp4_volta_qpn_prepacked_tile<1, SplitK, 2,
                Nvfp4GdnParallelRecord<Nvfp4GdnInputTp2ColumnGeometry>, half,
                false, true, true, true, 4>(
                    codes, scales, reinterpret_cast<const half*>(image), N, K, Width,
                    inverse_divisor, record, tile);
        }
        return;
    }
    if constexpr (ComputeControl) {
        static_assert(Width == 5);
        if (block < Heads) {
            bf16_gdn_control_exact<Heads, Width, 8>(block, 0,
                reinterpret_cast<const __nv_bfloat16*>(normalized),
                control.projection, control.projection + Heads * K,
                control.a_log, control.dt_bias, control.g, control.beta);
            __syncthreads();
        }
    }
    for (int tile = block; tile < TotalTiles; tile += grid) {
        nvfp4_volta_qpn_prepacked_tile<1, SplitK, 2,
            Nvfp4GdnParallelRecord<Nvfp4GdnInputTp2ColumnGeometry>, half,
            false, true, true, true, 4>(
                codes, scales, reinterpret_cast<const half*>(image), N, K, Width,
                inverse_divisor, record, tile);
        if (tile + grid < TotalTiles) {
            __syncthreads();
        }
    }
}

// One projection CTA owns all forty represented tokens of its 32 channels.
struct Nvfp4GdnVerifyTile {
    Nvfp4GdnConvRecordOutput<Nvfp4GdnInputTp4ColumnGeometry> output;

    __device__ __forceinline__ void finish(int channel_base,
                                           const __nv_bfloat16* tile) const {
        constexpr int QueryRows = 512, ValueRows = 1536;
        constexpr int Channels = 2 * QueryRows + ValueRows;
        constexpr int Width = 5, Columns = 40;
        for (int i = threadIdx.x; i < Columns * 32; i += blockDim.x) {
            const int channel = channel_base + i % 32;
            const int column = i / 32;
            if (channel >= Channels) {
                output.z[column * ValueRows + channel - Channels] = tile[i];
                continue;
            }
            output.record[column * Channels + channel] = tile[i];
            const int batch = column / Width, token = column % Width;
            const int valid = output.valid_columns == nullptr ? Width : output.valid_columns[batch];
            auto result = __float2bfloat16_rn(0.0F);
            if (token < valid) {
                const auto base = static_cast<std::int64_t>(output.initial_slots[batch]) * 3 * Channels;
                float sum = 0.0F;
#pragma unroll
                for (int tap = 0; tap < 4; ++tap) {
                    const int source = token + tap - 3;
                    const auto x = source < 0
                        ? output.state[base + (source + 3) * Channels + channel]
                        : tile[(batch * Width + source) * 32 + i % 32];
                    sum = fmaf(__bfloat162float(output.conv_weight[tap * Channels + channel]),
                               __bfloat162float(x), sum);
                }
                result = __float2bfloat16_rn(silu(sum));
            }
            if (channel < QueryRows) {
                output.query[column * QueryRows + channel] = result;
            } else if (channel < 2 * QueryRows) {
                output.key[column * QueryRows + channel - QueryRows] = result;
            } else {
                output.value[column * ValueRows + channel - 2 * QueryRows] = result;
            }
        }
    }
};

template <class Geometry>
__global__ void split_gdn_output(const __nv_bfloat16* projected,
                                 Nvfp4GdnInputShardOutput<Geometry> output,
                                 std::int64_t count) {
    const auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const int row = static_cast<int>(i % Geometry::kOutputRows);
    const int token = static_cast<int>(i / Geometry::kOutputRows);
    *output.destination(row, token) = projected[i];
}

template <class Geometry>
void launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
            WorkspaceArena* workspace, cudaStream_t stream) {
    Nvfp4GdnInputShardOutput<Geometry> output{static_cast<__nv_bfloat16*>(qkv.data),
                                              static_cast<__nv_bfloat16*>(z.data)};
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
        split_gdn_output<Geometry><<<static_cast<unsigned>((count + 255) / 256), 256,
                                     0, stream>>>(
            static_cast<const __nv_bfloat16*>(projected.data), output, count);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    for (int begin = 0; begin < x.ne[1]; begin += kNvfp4VoltaQpnMaxTokens) {
        const int active = std::min(kNvfp4VoltaQpnMaxTokens, x.ne[1] - begin);
        auto chunk = x.slice(1, begin, active);
        Nvfp4GdnInputShardOutput<Geometry> chunk_output{
            output.qkv + static_cast<std::int64_t>(begin) * output.kQkvRows,
            output.z + static_cast<std::int64_t>(begin) * output.kZRows};
        launch_nvfp4_volta_qpn_with_output(chunk, weight, chunk_output, weight.n,
                                           1.0F / weight.weight_scale_divisor, stream);
    }
}

template <class Geometry>
void launch_record(
    const Tensor& x, const Weight& weight, const Tensor& conv_weight, const Tensor& state,
    const Tensor& valid_columns, const Tensor& initial_slots, Tensor& record, Tensor& query,
    Tensor& key, Tensor& value, Tensor& z, WorkspaceArena& workspace, cudaStream_t stream) {
    auto scope = workspace.scope();
    using Output = Nvfp4GdnConvRecordOutput<Geometry>;
    const Output output{
        static_cast<__nv_bfloat16*>(record.data), static_cast<__nv_bfloat16*>(z.data),
        static_cast<const __nv_bfloat16*>(conv_weight.data),
        static_cast<const __nv_bfloat16*>(state.data),
        static_cast<const std::int32_t*>(initial_slots.data),
        static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<__nv_bfloat16*>(query.data), static_cast<__nv_bfloat16*>(key.data),
        static_cast<__nv_bfloat16*>(value.data), x.ne[1]};
    if constexpr (Geometry::kOutputRows == 4096) {
        if (x.ne[1] == 40) {
            const Tensor packed = nvfp4_volta_batch_pack(x, workspace, stream);
            const auto issue = [&]<bool Fp32Scale>() {
                nvfp4_volta_batch_kernel<5, 8, false, Fp32Scale, 5120>
                    <<<128, 256, 0, stream>>>(
                        static_cast<const std::uint8_t*>(weight.qdata),
                        static_cast<const std::uint8_t*>(weight.scales),
                        static_cast<const half*>(packed.data), weight.n, weight.k,
                        40, 40, 1.0F / weight.weight_scale_divisor, Nvfp4GdnVerifyTile{output});
            };
            if (weight.volta_fp32_scale) issue.template operator()<true>();
            else issue.template operator()<false>();
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    auto launch_profile = [&]<class Activation, bool Fp32Scale>(const Activation* input) {
        if constexpr ((Geometry::kOutputRows == 4096 || Geometry::kOutputRows == 8192) &&
                      Fp32Scale && std::is_same_v<Activation, half>) {
            if (x.ne[1] == 5 || x.ne[1] == 6 || x.ne[1] == 8) {
                nvfp4_volta_qpn_prepacked_kernel<1, 8, 2, Nvfp4GdnParallelRecord<Geometry>,
                                                half, false, true, true, true, 4>
                    <<<Geometry::kOutputRows / 32, 256, 0, stream>>>(
                        static_cast<const std::uint8_t*>(weight.qdata),
                        static_cast<const std::uint8_t*>(weight.scales), input,
                        weight.n, weight.k, x.ne[1], 1.0F / weight.weight_scale_divisor,
                        Nvfp4GdnParallelRecord<Geometry>{output});
                return;
            }
        }
        constexpr int GroupUnroll = (Geometry::kOutputRows == 4096 || Geometry::kOutputRows == 8192) ? 4 : 2;
        nvfp4_volta_qpn_prepacked_kernel<1, 8, 2, Output,
                                        Activation, false, true, true, Fp32Scale, GroupUnroll>
            <<<Geometry::kOutputRows / 32, 256, 0, stream>>>(
                static_cast<const std::uint8_t*>(weight.qdata),
                static_cast<const std::uint8_t*>(weight.scales), input, weight.n, weight.k,
                x.ne[1], 1.0F / weight.weight_scale_divisor, output);
    };
    auto launch_record = [&]<class Activation>(const Activation* input) {
        if (weight.volta_fp32_scale) {
            launch_profile.template operator()<Activation, true>(input);
        } else {
            launch_profile.template operator()<Activation, false>(input);
        }
    };
    if (x.dtype == DType::FP16) {
        launch_record(static_cast<const half*>(x.data));
    } else if (nvfp4_volta_qpn_precast_supported(weight.n, weight.k, x.ne[1])) {
        auto activation = workspace.alloc(DType::FP16, {x.ne[0], x.ne[1]});
        nvfp4_volta_qpn_cast_activation(x, activation, stream);
        launch_record(static_cast<const half*>(activation.data));
    } else {
        launch_record(static_cast<const __nv_bfloat16*>(x.data));
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void nvfp4_gdn_input_sm70_record_launch(
    const Tensor& x, const Weight& weight, const Tensor& conv_weight, const Tensor& state,
    const Tensor& valid_columns, const Tensor& initial_slots, Tensor& record, Tensor& query,
    Tensor& key, Tensor& value, Tensor& z, WorkspaceArena& workspace, cudaStream_t stream) {
    if (weight.n == Nvfp4GdnInputTp4ColumnGeometry::kOutputRows) {
        launch_record<Nvfp4GdnInputTp4ColumnGeometry>(x, weight, conv_weight, state,
            valid_columns, initial_slots, record, query, key, value, z, workspace, stream);
    } else {
        launch_record<Nvfp4GdnInputTp2ColumnGeometry>(x, weight, conv_weight, state,
            valid_columns, initial_slots, record, query, key, value, z, workspace, stream);
    }
}

std::size_t nvfp4_gdn_input_sm70_workspace_bytes(int rows, int tokens) {
    if (tokens < 128) {
        return std::max(nvfp4_volta_qpn_precast_workspace_bytes(rows, 5120, tokens),
                        nvfp4_volta_batch_workspace_bytes(rows, 5120, tokens));
    }
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {rows, tokens});
    (void)layout.alloc_bytes(nvfp4_cutlass_sm70_workspace_bytes(rows, 5120, tokens));
    return layout.peak_bytes(1);
}

void nvfp4_gdn_input_sm70_launch(const Tensor& x, const Weight& weight, Tensor& qkv,
                                Tensor& z, WorkspaceArena* workspace, cudaStream_t stream) {
    if (weight.n == Nvfp4GdnInputGeometry::kOutputRows) {
        launch<Nvfp4GdnInputGeometry>(x, weight, qkv, z, workspace, stream);
    } else if (weight.n == Nvfp4GdnInputTp4ColumnGeometry::kOutputRows) {
        launch<Nvfp4GdnInputTp4ColumnGeometry>(x, weight, qkv, z, workspace, stream);
    } else {
        launch<Nvfp4GdnInputTp2ColumnGeometry>(x, weight, qkv, z, workspace, stream);
    }
}

void nvfp4_gdn_input_sm70_published_record_launch(
    const Tensor& x, const Weight& weight, const Tensor& conv_weight, const Tensor& state,
    const Tensor& valid_columns, const Tensor& initial_slots, const Tensor& record,
    const Tensor& query, const Tensor& key, const Tensor& value, const Tensor& z,
    const Tensor& residual, const Tensor& norm_weight, const Tensor& normalized,
    void* mailbox, std::size_t channel_bytes, float eps, int rank, cudaStream_t stream,
    const GdnRecordControl* control) {
    using Output = Nvfp4GdnParallelRecord<Nvfp4GdnInputTp4ColumnGeometry>;
    const Output output{{
        static_cast<__nv_bfloat16*>(record.data), static_cast<__nv_bfloat16*>(z.data),
        static_cast<const __nv_bfloat16*>(conv_weight.data), static_cast<const __nv_bfloat16*>(state.data),
        static_cast<const int*>(initial_slots.data), static_cast<const int*>(valid_columns.data),
        static_cast<__nv_bfloat16*>(query.data), static_cast<__nv_bfloat16*>(key.data),
        static_cast<__nv_bfloat16*>(value.data), x.ne[1]}};
    const int channel_packs = static_cast<int>(channel_bytes / sizeof(Bf16x8Pack));
    auto* epochs = reinterpret_cast<unsigned*>(static_cast<std::uint8_t*>(mailbox) + 8 * channel_bytes);
    auto* scratch = reinterpret_cast<Tp4PacketRowNormScratch*>(epochs + channel_packs / 64);
    cudaLaunchAttribute cooperative{};
    cooperative.id = cudaLaunchAttributeCooperative;
    cooperative.val.cooperative = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(Tp4PacketRowNormScratch::kParts * x.ne[1] + 128);
    config.blockDim = dim3(256);
    config.stream = stream;
    config.attrs = &cooperative;
    config.numAttrs = 1;
    const GdnControlPointers pointers = control == nullptr ? GdnControlPointers{} : GdnControlPointers{
        static_cast<const __nv_bfloat16*>(control->projection.qdata),
        static_cast<const float*>(control->a_log.data), static_cast<const float*>(control->dt_bias.data),
        static_cast<float*>(control->g.data), static_cast<float*>(control->beta.data)};
    const auto launch = [&]<int Rank, int Width, bool ComputeControl = false>() {
        CUDA_CHECK(cudaLaunchKernelEx(&config, tp4_published_norm_gdn_record<Rank, Width, ComputeControl>,
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), 1.0F / weight.weight_scale_divisor,
            static_cast<Bf16x8Pack*>(residual.data), static_cast<const Bf16x8Pack*>(norm_weight.data),
            static_cast<Bf16x8Pack*>(normalized.data), static_cast<Bf16x8Pack*>(x.data),
            static_cast<Bf16x8Pack*>(mailbox), epochs, scratch, channel_packs, eps, output, pointers));
    };
    const auto issue = [&]<int Rank>() {
        if (x.ne[1] == 8) launch.template operator()<Rank, 8>();
        else if (x.ne[1] == 6) launch.template operator()<Rank, 6>();
        else if (control != nullptr) launch.template operator()<Rank, 5, true>();
        else launch.template operator()<Rank, 5>();
    };
    switch (rank) {
    case 0: issue.template operator()<0>(); break;
    case 1: issue.template operator()<1>(); break;
    case 2: issue.template operator()<2>(); break;
    case 3: issue.template operator()<3>(); break;
    default: throw std::invalid_argument("TP4 GDN packet projection rank must be in [0, 3]");
    }
}

void nvfp4_gdn_input_sm70_published_record_tp2_launch(
    const Tensor& x, const Weight& weight, const Tensor& conv_weight, const Tensor& state,
    const Tensor& valid_columns, const Tensor& initial_slots, const Tensor& record,
    const Tensor& query, const Tensor& key, const Tensor& value, const Tensor& z,
    const Tensor& residual, const Tensor& norm_weight, const Tensor& normalized,
    void* mailbox, std::size_t channel_bytes, float eps, cudaStream_t stream,
    const GdnRecordControl* control) {
    using Output = Nvfp4GdnParallelRecord<Nvfp4GdnInputTp2ColumnGeometry>;
    const Output output{{
        static_cast<__nv_bfloat16*>(record.data), static_cast<__nv_bfloat16*>(z.data),
        static_cast<const __nv_bfloat16*>(conv_weight.data), static_cast<const __nv_bfloat16*>(state.data),
        static_cast<const int*>(initial_slots.data), static_cast<const int*>(valid_columns.data),
        static_cast<__nv_bfloat16*>(query.data), static_cast<__nv_bfloat16*>(key.data),
        static_cast<__nv_bfloat16*>(value.data), x.ne[1]}};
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
    const GdnControlPointers pointers = control == nullptr ? GdnControlPointers{} : GdnControlPointers{
        static_cast<const __nv_bfloat16*>(control->projection.qdata),
        static_cast<const float*>(control->a_log.data), static_cast<const float*>(control->dt_bias.data),
        static_cast<float*>(control->g.data), static_cast<float*>(control->beta.data)};
    const auto launch = [&]<int Width, bool ComputeControl = false>() {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        int sm_count = 80;
        CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
        int blocks_per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_per_sm, tp2_published_norm_gdn_record<Width, ComputeControl>, 256, 0));
        const int target_grid = ComputeControl ? (256 + 24) : 256;
        const int resident_grid = std::min(target_grid, std::max(1, blocks_per_sm * sm_count));
        config.gridDim = dim3(static_cast<unsigned>(resident_grid));
        CUDA_CHECK(cudaLaunchKernelEx(&config, tp2_published_norm_gdn_record<Width, ComputeControl>,
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), 1.0F / weight.weight_scale_divisor,
            static_cast<Bf16x8Pack*>(residual.data), static_cast<const Bf16x8Pack*>(norm_weight.data),
            static_cast<Bf16x8Pack*>(normalized.data), static_cast<Bf16x8Pack*>(x.data),
            static_cast<Bf16x8Pack*>(mailbox), epochs, scratch, channel_packs, eps, output, pointers));
    };
    if (x.ne[1] == 8) launch.template operator()<8>();
    else if (x.ne[1] == 6) launch.template operator()<6>();
    else if (control != nullptr) launch.template operator()<5, true>();
    else launch.template operator()<5>();
}

} // namespace ninfer::ops::detail
