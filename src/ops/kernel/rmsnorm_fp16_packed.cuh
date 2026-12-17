#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// Keep the scalar kernel's 128-lane FP64 normalization order. A larger
// CTA shares the input image and handles aligned output packs in parallel.
template<int Dimension, int Threads, bool GatherEmbedding = false>
__device__ __forceinline__ void rmsnorm_fp16_offset_packed_row(
    const __half* input, const __nv_bfloat16* weight, __half* output, float eps, int row,
    const __nv_bfloat16* embedding = nullptr) {
    constexpr int packed_columns = Dimension / 8;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int row_offset = row * packed_columns;
    const auto* weight_packs = reinterpret_cast<const uint4*>(weight);
    auto* output_packs = reinterpret_cast<uint4*>(output) + row_offset;
    __shared__ uint4 values[packed_columns];
    __shared__ double warp_sums[4];
    __shared__ double inverse;

#pragma unroll
    for (int pack = tid; pack < packed_columns; pack += Threads) {
        if constexpr (GatherEmbedding) {
            const uint4 raw = reinterpret_cast<const uint4*>(embedding)[pack];
            const auto* bf16 = reinterpret_cast<const __nv_bfloat16*>(&raw);
            uint4 represented;
            auto* fp16 = reinterpret_cast<__half*>(&represented);
#pragma unroll
            for (int column = 0; column < 8; ++column)
                fp16[column] = __float2half_rn(__bfloat162float(bf16[column]));
            values[pack] = represented;
        } else {
            values[pack] = reinterpret_cast<const uint4*>(input)[row_offset + pack];
        }
    }
    __syncthreads();

    if (tid < 128) {
        const auto* source = reinterpret_cast<const __half*>(values);
        double sum = 0.;
#pragma unroll 8
        for (int column = tid; column < Dimension; column += 128) {
            const double value = __half2float(source[column]);
            sum += value * value;
        }
        for (int step = 16; step; step >>= 1) {
            sum += __shfl_down_sync(0xffffffffU, sum, step);
        }
        if (lane == 0) warp_sums[tid / 32] = sum;
    }
    __syncthreads();

    if (tid < 32) {
        double sum = lane < 4 ? warp_sums[lane] : 0.;
        for (int step = 16; step; step >>= 1) {
            sum += __shfl_down_sync(0xffffffffU, sum, step);
        }
        if (tid == 0) inverse = 1. / sqrt(sum / Dimension + static_cast<double>(eps));
    }
    __syncthreads();

#pragma unroll
    for (int pack = tid; pack < packed_columns; pack += Threads) {
        const uint4 raw_input = values[pack];
        const uint4 raw_weight = weight_packs[pack];
        const auto* x = reinterpret_cast<const __half*>(&raw_input);
        const auto* gains = reinterpret_cast<const __nv_bfloat16*>(&raw_weight);
        uint4 raw_output;
        auto* normalized = reinterpret_cast<__half*>(&raw_output);
#pragma unroll
        for (int column = 0; column < 8; ++column) {
            const double gain = 1. + static_cast<double>(__bfloat162float(gains[column]));
            normalized[column] = __double2half(static_cast<double>(__half2float(x[column])) * inverse * gain);
        }
        output_packs[pack] = raw_output;
    }
}

template<int Threads>
__global__ __launch_bounds__(Threads) void rmsnorm_fp16_offset_packed_pair(
    const __half* embedding, const __nv_bfloat16* embedding_weight, __half* embedding_output,
    const __half* hidden, const __nv_bfloat16* hidden_weight, __half* hidden_output, float eps) {
    const int row = blockIdx.x / 2;
    if ((blockIdx.x & 1) == 0) {
        rmsnorm_fp16_offset_packed_row<2048, Threads>(embedding, embedding_weight, embedding_output, eps, row);
    } else {
        rmsnorm_fp16_offset_packed_row<8192, Threads>(hidden, hidden_weight, hidden_output, eps, row);
    }
}

} // namespace ninfer::ops::detail
