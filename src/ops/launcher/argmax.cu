// Implements: include/ninfer/ops/argmax.h
// Match: validated contiguous BF16 logits and I32 output.
// Algorithm assumptions: one tile uses a direct reduction; larger domains use
// zero-initialized atomic winners across route-selected row tiles.
#include "ops/launcher/argmax.h"

#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/kernel/argmax.cuh"
#include "core/device.h" // CUDA_CHECK

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr std::int32_t kFullPhysicalRows      = 248320;
constexpr std::int32_t kFullValidRows         = 248077;
constexpr std::int32_t kShortlistRows         = 131072;
constexpr std::int32_t kSmallAggregateColumns = 8;
constexpr int kFullAggregateBlock             = 128;
constexpr int kShortlistAggregateBlock        = 256;

int tiled_block_for(std::int32_t physical_rows, std::int32_t valid_rows, std::int32_t t_count) {
    if (t_count <= kSmallAggregateColumns) { return kArgmaxBlock; }
    if (physical_rows == kFullPhysicalRows && valid_rows == kFullValidRows) {
        return kFullAggregateBlock;
    }
    if (physical_rows == kShortlistRows && valid_rows == kShortlistRows) {
        return kShortlistAggregateBlock;
    }
    return kArgmaxBlock;
}

void argmax_tiled_atomic_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                                int block, cudaStream_t stream);

#ifdef NINFER_VOLTA_BUILD
void argmax_volta_shard_launch(const Tensor& logits, Tensor& values, Tensor& indices,
                               int valid_rows, cudaStream_t stream) {
    const int columns = logits.ne[1], physical_rows = logits.ne[0];
    const auto* input = static_cast<const __nv_bfloat16*>(logits.data);
    auto* winners = static_cast<std::int32_t*>(indices.data);
    CUDA_CHECK(cudaMemsetAsync(winners, 0xff, columns * sizeof(std::int32_t), stream));
    const auto launch_tiles = [&]<int Threads, int Packs>() {
        const dim3 grid(div_up(valid_rows, Threads * Packs * 8), columns);
        argmax_volta_shard_tiles_kernel<Threads, Packs><<<grid, Threads, 0, stream>>>(
            input, winners, valid_rows, physical_rows);
    };
    if (columns == 1) { launch_tiles.template operator()<128, 1>(); }
    else if (columns <= 8) { launch_tiles.template operator()<256, 1>(); }
    else { launch_tiles.template operator()<256, 2>(); }
    argmax_volta_shard_values_kernel<<<1, 64, 0, stream>>>(
        input, static_cast<float*>(values.data), winners, physical_rows, columns);
    CUDA_CHECK(cudaGetLastError());
}
#endif

} // namespace

void argmax_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                   cudaStream_t stream) {
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t t_count       = logits.ne[1];
    if (t_count == 0) { return; }

    constexpr int kTileElems = kArgmaxBlock * kArgmaxItemsPerThread;
    const int tiled_blocks   = div_up(valid_rows, kTileElems);
    if (tiled_blocks < 2) {
        argmax_kernel<<<static_cast<unsigned int>(t_count), kArgmaxBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data), static_cast<std::int32_t*>(out.data),
            valid_rows, physical_rows);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    argmax_tiled_atomic_launch(logits, out, valid_rows,
                               tiled_block_for(physical_rows, valid_rows, t_count), stream);
}

void argmax_with_value_launch(const Tensor& logits, Tensor& values, Tensor& indices,
                              std::int32_t valid_rows, cudaStream_t stream) {
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t t_count       = logits.ne[1];
    if (t_count == 0) { return; }
#ifdef NINFER_VOLTA_BUILD
    const bool quarter_target = physical_rows == kFullPhysicalRows / 4 &&
        (valid_rows == physical_rows || valid_rows == kFullValidRows - 3 * physical_rows);
    const bool quarter_proposal = physical_rows == kShortlistRows / 4 && valid_rows == physical_rows;
    if ((quarter_target || quarter_proposal) && t_count <= 40 &&
        (reinterpret_cast<std::uintptr_t>(logits.data) & 15U) == 0) {
        argmax_volta_shard_launch(logits, values, indices, valid_rows, stream);
        return;
    }
    // TP2 target and optimized MTP vocabulary shards. At 1..64 columns, parallel row tiles plus
    // exact winner extraction beat a single CTA scanning the whole shard. At the sparse
    // 128-column anchor the direct route wins; other geometries retain the direct reduction.
    const bool target_shard = physical_rows == kFullPhysicalRows / 2 &&
        (valid_rows == kFullPhysicalRows / 2 || valid_rows == kFullValidRows - kFullPhysicalRows / 2);
    const bool proposal_shard = physical_rows == kShortlistRows / 2 && valid_rows == kShortlistRows / 2;
    if ((target_shard || proposal_shard) && t_count <= 64) {
        argmax_launch(logits, indices, valid_rows, stream);
        constexpr int kBlock = 128;
        argmax_selected_values_kernel<<<div_up(t_count, kBlock), kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data),
            static_cast<const std::int32_t*>(indices.data), static_cast<float*>(values.data),
            physical_rows, t_count);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    argmax_with_value_kernel<<<static_cast<unsigned int>(t_count), kArgmaxBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), static_cast<float*>(values.data),
        static_cast<std::int32_t*>(indices.data), valid_rows, physical_rows);
    CUDA_CHECK(cudaGetLastError());
}

void merge_argmax_shards_launch(const Tensor& values, const Tensor& indices, Tensor& out,
                                std::int32_t first_shard_rows, cudaStream_t stream) {
    constexpr int kBlock = 128;
    const int columns    = values.ne[1];
    const int grid       = div_up(columns, kBlock);
    merge_argmax_shards_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const float*>(values.data), static_cast<const std::int32_t*>(indices.data),
        static_cast<std::int32_t*>(out.data), first_shard_rows, columns, values.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

void argmax_tiled_atomic_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                                int block, cudaStream_t stream) {
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t t_count       = logits.ne[1];
    const int tiled_blocks           = div_up(valid_rows, block * kArgmaxItemsPerThread);
    for_each_token_slice(t_count, 1, [&](int token_offset, int token_count) {
        const Tensor logits_slice = logits.slice(1, token_offset, token_count);
        Tensor out_slice          = out.slice(0, token_offset, token_count);
        CUDA_CHECK(cudaMemsetAsync(out_slice.data, 0,
                                   static_cast<std::size_t>(token_count) * sizeof(std::int32_t),
                                   stream));
        const dim3 grid(static_cast<unsigned int>(tiled_blocks),
                        static_cast<unsigned int>(token_count));
        argmax_tiled_atomic_kernel<<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits_slice.data),
            static_cast<std::int32_t*>(out_slice.data), valid_rows, physical_rows);
        CUDA_CHECK(cudaGetLastError());
    });
}

} // namespace
} // namespace ninfer::ops::detail
