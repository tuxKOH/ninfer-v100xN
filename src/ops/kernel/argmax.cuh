#pragma once

// Implements: include/ninfer/ops/argmax.h
// Match: contiguous BF16 [physical_rows,C], valid_rows <= physical_rows, with
// tuned routes qualified for the 248077-row and 131072-row vocabularies.
// Algorithm assumptions: one CTA reduces each blockDim.x-row tile and an atomic
// winner selects the exact value/lower-id maximum per column.

#include "ops/common/argmax.cuh"

#include <cuda_bf16.h>
#include <cstdint>
#include <climits>
#include <math_constants.h>

#ifdef NINFER_VOLTA_BUILD
#include <cuda/atomic>
#endif

namespace ninfer::ops {

// Small-column execution uses 512 threads to reduce atomic contenders. Aggregate
// execution dispatches registered vocab profiles to a smaller block so the much
// larger 2-D grid exposes enough resident CTAs without oversized reductions.
inline constexpr int kArgmaxBlock          = 512;
inline constexpr int kArgmaxItemsPerThread = 1;

__launch_bounds__(kArgmaxBlock) __global__
    void argmax_kernel(const __nv_bfloat16* logits, std::int32_t* out, std::int32_t valid_rows,
                       std::int32_t physical_rows) {
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int64_t base = static_cast<std::int64_t>(t) * physical_rows;

    float best_value        = __bfloat162float(logits[base]);
    std::int32_t best_index = 0;
    for (std::int32_t v = static_cast<std::int32_t>(threadIdx.x); v < valid_rows; v += blockDim.x) {
        const float value = __bfloat162float(logits[base + v]);
        if (argmax_better(value, v, best_value, best_index)) {
            best_value = value;
            best_index = v;
        }
    }

    __shared__ float values[kArgmaxBlock];
    __shared__ std::int32_t indices[kArgmaxBlock];
    values[threadIdx.x]  = best_value;
    indices[threadIdx.x] = best_index;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float other_value        = values[threadIdx.x + stride];
            const std::int32_t other_index = indices[threadIdx.x + stride];
            if (argmax_better(other_value, other_index, values[threadIdx.x],
                              indices[threadIdx.x])) {
                values[threadIdx.x]  = other_value;
                indices[threadIdx.x] = other_index;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) { out[t] = indices[0]; }
}

// Greedy tensor-parallel verification only needs the winning value and local row.  This direct
// one-CTA route deliberately keeps the exact BF16->FP32 comparison and lowest-index tie policy;
// its output is merged after the two small [1,T] shards are exchanged.
__launch_bounds__(kArgmaxBlock) __global__ void argmax_with_value_kernel(
    const __nv_bfloat16* logits, float* values_out, std::int32_t* indices_out,
    std::int32_t valid_rows, std::int32_t physical_rows) {
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int64_t base = static_cast<std::int64_t>(t) * physical_rows;

    float best_value        = -CUDART_INF_F;
    std::int32_t best_index = INT32_MAX;
    for (std::int32_t v = static_cast<std::int32_t>(threadIdx.x); v < valid_rows;
         v += blockDim.x) {
        const float value = __bfloat162float(logits[base + v]);
        if (argmax_better(value, v, best_value, best_index)) {
            best_value = value;
            best_index = v;
        }
    }

    __shared__ float values[kArgmaxBlock];
    __shared__ std::int32_t indices[kArgmaxBlock];
    values[threadIdx.x]  = best_value;
    indices[threadIdx.x] = best_index;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float other_value        = values[threadIdx.x + stride];
            const std::int32_t other_index = indices[threadIdx.x + stride];
            if (argmax_better(other_value, other_index, values[threadIdx.x],
                              indices[threadIdx.x])) {
                values[threadIdx.x]  = other_value;
                indices[threadIdx.x] = other_index;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        values_out[t]  = values[0];
        indices_out[t] = indices[0];
    }
}

#ifdef NINFER_VOLTA_BUILD
// TP4 vocabulary columns are aligned and small enough to use the output index
// as the only shared winner. Row tiles compete using the represented BF16 logit
// at that index, including the exact lower-index tie rule of the direct route.
template <int Threads, int Packs>
__global__ __launch_bounds__(Threads) void argmax_volta_shard_tiles_kernel(
    const __nv_bfloat16* logits, std::int32_t* indices, int valid_rows, int physical_rows) {
    const int column = blockIdx.y;
    const auto* logits_column = logits + static_cast<std::int64_t>(column) * physical_rows;
    float best_value = -CUDART_INF_F;
    std::int32_t best_index = INT32_MAX;
    const auto consider = [&](float value, std::int32_t index) {
        if (argmax_better(value, index, best_value, best_index)) {
            best_value = value;
            best_index = index;
        }
    };
#pragma unroll
    for (int pack = 0; pack < Packs; ++pack) {
        const int first = ((blockIdx.x * Packs + pack) * Threads + threadIdx.x) * 8;
        if (first + 7 < valid_rows) {
            const auto raw = *reinterpret_cast<const uint4*>(logits_column + first);
            const auto* values = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                consider(__bfloat162float(values[j]), first + j);
            }
        } else {
            for (int row = first; row < valid_rows; ++row) {
                consider(__bfloat162float(logits_column[row]), row);
            }
        }
    }
    argmax_block_reduce(best_value, best_index);
    if (threadIdx.x != 0 || best_index == INT32_MAX) { return; }

    cuda::atomic_ref<std::int32_t, cuda::thread_scope_device> winner(indices[column]);
    std::int32_t current = winner.load(cuda::memory_order_relaxed);
    while (current < 0 || argmax_better(
               best_value, best_index, __bfloat162float(logits_column[current]), current)) {
        if (winner.compare_exchange_weak(current, best_index, cuda::memory_order_relaxed)) {
            return;
        }
    }
}

__global__ void argmax_volta_shard_values_kernel(
    const __nv_bfloat16* logits, float* values, std::int32_t* indices,
    int physical_rows, int columns) {
    const int column = threadIdx.x;
    if (column >= columns) { return; }
    const int index = indices[column];
    if (index < 0) {
        values[column] = -CUDART_INF_F;
        indices[column] = INT32_MAX;
    } else {
        values[column] = __bfloat162float(logits[column * physical_rows + index]);
    }
}
#endif

__global__ void merge_argmax_shards_kernel(const float* values, const std::int32_t* indices,
                                           std::int32_t* out, std::int32_t first_shard_rows,
                                           std::int32_t columns, std::int32_t ranks) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= columns) { return; }
    float best = values[t * ranks];
    std::int32_t index = indices[t * ranks];
    for (std::int32_t rank = 1; rank < ranks; ++rank) {
        const float value = values[t * ranks + rank];
        const std::int32_t candidate = indices[t * ranks + rank] + rank * first_shard_rows;
        if (argmax_better(value, candidate, best, index)) {
            best = value;
            index = candidate;
        }
    }
    out[t] = index;
}

__global__ void argmax_selected_values_kernel(const __nv_bfloat16* logits,
                                              const std::int32_t* indices, float* values,
                                              std::int32_t physical_rows,
                                              std::int32_t columns) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t < columns) {
        values[t] = __bfloat162float(logits[static_cast<std::int64_t>(t) * physical_rows + indices[t]]);
    }
}

__launch_bounds__(kArgmaxBlock) __global__
    void argmax_tiled_atomic_kernel(const __nv_bfloat16* logits, std::int32_t* out,
                                    std::int32_t valid_rows, std::int32_t physical_rows) {
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t base = static_cast<std::int64_t>(t) * physical_rows;
    const std::int32_t tile_start =
        static_cast<std::int32_t>(blockIdx.x) * blockDim.x * kArgmaxItemsPerThread;

    float best_value        = -CUDART_INF_F;
    std::int32_t best_index = INT32_MAX;
#pragma unroll
    for (int item = 0; item < kArgmaxItemsPerThread; ++item) {
        const std::int32_t v = tile_start + threadIdx.x + item * blockDim.x;
        if (v < valid_rows) {
            const float value = __bfloat162float(logits[base + v]);
            if (argmax_better(value, v, best_value, best_index)) {
                best_value = value;
                best_index = v;
            }
        }
    }

    argmax_block_reduce(best_value, best_index);
    if (threadIdx.x != 0 || best_index == INT32_MAX) { return; }

    int current = out[t];
    while (true) {
        const float current_value = __bfloat162float(logits[base + current]);
        if (!argmax_better(best_value, best_index, current_value, current)) { break; }
        const int observed = atomicCAS(reinterpret_cast<int*>(out + t), current, best_index);
        if (observed == current) { break; }
        current = observed;
    }
}

} // namespace ninfer::ops
