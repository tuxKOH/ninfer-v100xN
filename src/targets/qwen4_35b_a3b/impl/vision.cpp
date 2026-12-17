#include "targets/qwen4_35b_a3b/impl/vision.h"

#include "core/device.h"
#include "core/layout.h"
#include "ninfer/ops/add_bias.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/vision_attention.h"
#include "ninfer/ops/vision_pos_embed.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace ninfer::targets::qwen4_35b_a3b {
namespace {

using V = VisionConfig;

struct VisionWorkspace {
    Tensor position_ids, interpolation_indices, interpolation_weights;
    Tensor residual, patches, attended, qkv, normalized, projected, up, merger_input, merger_hidden;
    DeviceSpan attention;
};

// All phases reuse one projection buffer and one normalized input. Attention
// scratch is disjoint from the live Q/K/V and result.
template<class Arena>
VisionWorkspace allocate_workspace(Arena& arena, int patches, int tokens) {
    VisionWorkspace result;
    result.position_ids = arena.alloc(DType::I32, {patches, 2});
    result.interpolation_indices = arena.alloc(DType::I32, {4, patches});
    result.interpolation_weights = arena.alloc(DType::FP32, {4, patches});
    result.residual = arena.alloc(DType::BF16, {V::hidden, patches});
    result.merger_input = arena.alloc(DType::BF16, {V::hidden, patches});
    {
        auto phase = arena.scope();
        result.patches = arena.alloc(DType::BF16, {V::patch_features, patches});
    }
    {
        auto phase = arena.scope();
        result.attended = arena.alloc(DType::BF16, {V::hidden, patches});
        {
            auto qkv = arena.scope();
            result.qkv = arena.alloc(DType::BF16, {V::hidden * 3, patches});
            {
                auto norm = arena.scope();
                result.normalized = arena.alloc(DType::BF16, {V::hidden, patches});
            }
            const auto attention_bytes = ops::vision_attention_workspace_capacity_bytes(
                patches, patches, 1, tokens);
            if (attention_bytes != 0) {
                result.attention = arena.alloc_bytes(attention_bytes);
            }
        }
        result.projected = arena.alloc(DType::BF16, {V::hidden, patches});
    }
    {
        auto phase = arena.scope();
        result.up = arena.alloc(DType::BF16, {V::intermediate, patches});
    }
    {
        auto phase = arena.scope();
        result.merger_hidden = arena.alloc(DType::BF16, {V::merged_hidden, tokens});
    }
    return result;
}

float interpolated_coordinate(int coordinate, int extent) {
    return static_cast<float>(coordinate * (V::position_side - 1)) / static_cast<float>(extent - 1);
}

VisionPositionControls build_positions(int temporal, int height, int width) {
    const int patches = temporal * height * width;
    VisionPositionControls controls;
    controls.axes.resize(static_cast<std::size_t>(patches) * 2);
    controls.corners.reserve(static_cast<std::size_t>(patches) * 4);
    controls.weights.reserve(static_cast<std::size_t>(patches) * 4);
    int row = 0;
    for (int frame = 0; frame < temporal; ++frame) {
        for (int block_y = 0; block_y < height; block_y += V::merge) {
            for (int block_x = 0; block_x < width; block_x += V::merge) {
                for (int patch_y = block_y; patch_y < block_y + V::merge; ++patch_y) {
                    for (int patch_x = block_x; patch_x < block_x + V::merge; ++patch_x) {
                        controls.axes[row] = patch_y;
                        controls.axes[patches + row] = patch_x;
                        ++row;
                        const float yf = interpolated_coordinate(patch_y, height);
                        const float xf = interpolated_coordinate(patch_x, width);
                        const int y0 = static_cast<int>(yf);
                        const int x0 = static_cast<int>(xf);
                        const int y1 = std::min(y0 + 1, V::position_side - 1);
                        const int x1 = std::min(x0 + 1, V::position_side - 1);
                        const float wy = yf - static_cast<float>(y0);
                        const float wx = xf - static_cast<float>(x0);
                        controls.corners.insert(controls.corners.end(),
                            {y0 * V::position_side + x0, y0 * V::position_side + x1,
                             y1 * V::position_side + x0, y1 * V::position_side + x1});
                        controls.weights.insert(controls.weights.end(),
                            {(1.0F - wy) * (1.0F - wx), (1.0F - wy) * wx,
                             wy * (1.0F - wx), wy * wx});
                    }
                }
            }
        }
    }
    return controls;
}

Tensor qkv_plane(const Tensor& qkv, int plane) {
    auto* data = static_cast<std::byte*>(qkv.data) + plane * V::hidden * sizeof(std::uint16_t);
    Tensor view(data, DType::BF16, {V::head_dim, V::heads, qkv.ne[1]});
    view.nb[2] = qkv.nb[1];
    return view;
}

} // namespace

VisionPositionControls vision_position_controls(std::array<int,3> grid) {
    return build_positions(grid[0],grid[1],grid[2]);
}
std::size_t vision_workspace_bytes(int max_merged_tokens) {
    if (max_merged_tokens <= 0 || max_merged_tokens > V::maximum_merged_tokens) {
        throw std::invalid_argument("Qwen4 Vision requires 1..32768 merged tokens");
    }
    WorkspaceLayoutBuilder layout;
    (void)allocate_workspace(layout, max_merged_tokens * V::merge_area, max_merged_tokens);
    return layout.peak_bytes();
}

void encode_vision(const VisionWeights& weights, std::span<const std::uint16_t> patches,
                   std::array<int,3> grid, WorkspaceArena& workspace, Tensor& output,
                   cudaStream_t stream) {
    const auto [temporal, height, width] = grid;
    constexpr int max_patches = V::maximum_merged_tokens * V::merge_area;
    if (temporal <= 0 || height <= 0 || width <= 0 || height % V::merge != 0 ||
        width % V::merge != 0 || height > max_patches / width ||
        temporal > max_patches / (height * width)) {
        throw std::invalid_argument("Qwen4 Vision requires a bounded, merge-aligned patch grid");
    }
    const int count = temporal * height * width;
    const int merged = count / V::merge_area;
    if (patches.size() != static_cast<std::size_t>(count) * V::patch_features ||
        !output.data || output.dtype != DType::BF16 || !output.is_contiguous() ||
        output.ne[0] != V::output_hidden || output.ne[1] != merged ||
        output.ne[2] != 1 || output.ne[3] != 1) {
        throw std::invalid_argument("Qwen4 Vision patch or output extent differs from its grid");
    }

    const auto controls = build_positions(temporal, height, width);
    auto scope = workspace.scope();
    auto scratch = allocate_workspace(workspace, count, merged);
    const auto upload = [stream](const void* source, const Tensor& destination) {
        CUDA_CHECK(cudaMemcpyAsync(destination.data, source, destination.bytes(),
                                  cudaMemcpyHostToDevice, stream));
    };
    upload(controls.axes.data(), scratch.position_ids);
    upload(controls.corners.data(), scratch.interpolation_indices);
    upload(controls.weights.data(), scratch.interpolation_weights);
    upload(patches.data(), scratch.patches);

    auto& x = scratch.residual;
    ops::linear(scratch.patches, weights.patch_embedding, x, stream);
    ops::add_bias(weights.patch_bias, x, stream);
    ops::vision_pos_embed_add(weights.position_embedding, scratch.interpolation_indices,
                              scratch.interpolation_weights, x, stream);
    for (const auto& block : weights.blocks) {
        auto& norm = scratch.normalized;
        auto& qkv = scratch.qkv;
        auto& projected = scratch.projected;
        ops::layer_norm(x, block.norm1_weight, block.norm1_bias, V::norm_epsilon, norm, stream);
        ops::linear(norm, block.qkv, qkv, stream);
        ops::add_bias(block.qkv_bias, qkv, stream);
        auto q = qkv_plane(qkv, 0);
        auto k = qkv_plane(qkv, 1);
        auto v = qkv_plane(qkv, 2);
        ops::rope(scratch.position_ids, V::head_dim, V::rope_theta, q, k, stream);
        auto attended = scratch.attended.view({V::head_dim, V::heads, count});
        WorkspaceArena attention(scratch.attention);
        ops::vision_attention(q, k, v, height * width, attention, attended, stream);
        ops::linear(scratch.attended, block.projection, projected, stream);
        ops::add_bias(block.projection_bias, projected, stream);
        ops::residual_add(projected, x, stream);

        ops::layer_norm(x, block.norm2_weight, block.norm2_bias,
                        V::norm_epsilon, scratch.merger_input, stream);
        ops::linear(scratch.merger_input, block.fc1, scratch.up, stream);
        ops::add_bias(block.fc1_bias, scratch.up, stream);
        ops::gelu(scratch.up, ops::GeluMode::Tanh, stream);
        ops::linear(scratch.up, block.fc2, scratch.merger_input, stream);
        ops::add_bias(block.fc2_bias, scratch.merger_input, stream);
        ops::residual_add(scratch.merger_input, x, stream);
    }

    ops::layer_norm(x, weights.merger_norm_weight, weights.merger_norm_bias,
                    V::norm_epsilon, scratch.merger_input, stream);
    auto joined = scratch.merger_input.view({V::merged_hidden, merged});
    ops::linear(joined, weights.merger_fc1, scratch.merger_hidden, stream);
    ops::add_bias(weights.merger_fc1_bias, scratch.merger_hidden, stream);
    ops::gelu(scratch.merger_hidden, ops::GeluMode::Exact, stream);
    ops::linear(scratch.merger_hidden, weights.merger_fc2, output, stream);
    ops::add_bias(weights.merger_fc2_bias, output, stream);

    // The caller may release pageable patches and per-item metadata as soon
    // as this function returns.
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

} // namespace ninfer::targets::qwen4_35b_a3b
