#pragma once

#include "core/arena.h"
#include "ninfer/ops/host_vision.h"
#include <ninfer/types.h>

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <span>
#include <memory>
#include <vector>

namespace ninfer::targets::qwen4_35b_a3b {

struct VisionConfig {
    static constexpr int layers = 27;
    static constexpr int hidden = 1152;
    static constexpr int intermediate = 4304;
    static constexpr int heads = 16;
    static constexpr int head_dim = hidden / heads;
    static constexpr int patch = 16;
    static constexpr int temporal_patch = 2;
    static constexpr int patch_features = 3 * temporal_patch * patch * patch;
    static constexpr int merge = 2;
    static constexpr int merge_area = merge * merge;
    static constexpr int merged_hidden = hidden * merge_area;
    static constexpr int position_side = 48;
    static constexpr int position_rows = position_side * position_side;
    static constexpr int output_hidden = 2048;
    static constexpr int maximum_merged_tokens = 32768;
    static constexpr float norm_epsilon = 1.0e-6F;
    static constexpr float rope_theta = 10'000.0F;
};

struct VisionBlockWeights {
    Tensor norm1_weight, norm1_bias, norm2_weight, norm2_bias;
    Weight qkv, projection, fc1, fc2;
    Tensor qkv_bias, projection_bias, fc1_bias, fc2_bias;
};

struct VisionWeights {
    Weight patch_embedding, merger_fc1, merger_fc2;
    Tensor patch_bias, position_embedding, merger_norm_weight, merger_norm_bias;
    Tensor merger_fc1_bias, merger_fc2_bias;
    std::array<VisionBlockWeights, VisionConfig::layers> blocks;
};

struct VisionPositionControls {
    std::vector<std::int32_t> axes, corners;
    std::vector<float> weights;
};
VisionPositionControls vision_position_controls(std::array<int,3> grid);
struct HostVisionBlockWeights {
    ops::HostLinearWeight qkv, projection, fc1, fc2;
    std::vector<float> norm1_weight,norm1_bias,norm2_weight,norm2_bias;
    std::vector<float> qkv_bias,projection_bias,fc1_bias,fc2_bias;
};
struct HostVisionWeights {
    ops::HostLinearWeight patch_embedding,merger_fc1,merger_fc2;
    std::vector<float> patch_bias,position_embedding,merger_norm_weight,merger_norm_bias;
    std::vector<float> merger_fc1_bias,merger_fc2_bias;
    std::array<HostVisionBlockWeights,VisionConfig::layers> blocks;
};
struct VisionBindings;
} // namespace ninfer::targets::qwen4_35b_a3b
namespace ninfer::artifact { class MaterializedArtifact; }
namespace ninfer::targets::qwen4_35b_a3b {
std::shared_ptr<const HostVisionWeights> materialize_host_vision(
    artifact::MaterializedArtifact& image,const VisionBindings& bindings);
std::vector<std::uint16_t> encode_host_vision(const HostVisionWeights& weights,
    std::span<const std::uint16_t> patches,std::array<int,3> grid,
    const PreparationControl& preparation={});
[[nodiscard]] std::size_t vision_workspace_bytes(int max_merged_tokens);

// Patches are BF16 [t*h*w,1536] in merge-block order, with [C,T,H,W]
// features inside each patch. Temporal groups are independent in each
// Vision attention block. Output is device BF16 [2048,t*h*w/4].
void encode_vision(const VisionWeights& weights, std::span<const std::uint16_t> patches,
                   std::array<int,3> grid, WorkspaceArena& workspace, Tensor& output,
                   cudaStream_t stream);

} // namespace ninfer::targets::qwen4_35b_a3b
