#pragma once

#include "ops/kernel/gqa_attention_decode.cuh"

namespace ninfer::ops {

// TP4 single-request attention merge. A thread owns one output dimension, and
// the CTA shares the softmax merge across 128 neighboring dimensions.
// The short launch caps the split grid at one split per thread.
template <bool Masked, int Tokens, bool Short = false>
__global__ __launch_bounds__(128) void gqa_attention_tp4_long_verify_reduce_kernel(
    const __nv_bfloat16* partial, const float* maximum, const float* length,
    const int* positions, const int* valid, int split_capacity,
    __nv_bfloat16* output, const __nv_bfloat16* gate) {
    using G = Gqa27Tp4Geometry;
    static_assert(Tokens == 1 || Tokens == 5);
    constexpr int Dimensions = 128, Threads = Dimensions;
    constexpr unsigned Mask = 0xffffffffu;
    const int head = blockIdx.x, token = blockIdx.z;
    const int dim = static_cast<int>(blockIdx.y) * Dimensions + threadIdx.x;
    const auto out = gqa_q_index<G>(head, dim, token);
    if constexpr (Masked) {
        if (token >= valid[0]) {
            output[out] = __float2bfloat16(0.0F);
            return;
        }
    }
    const int window = positions[Tokens - 1] + 1;
    int splits = gqa_small_t_active_splits<G, true>(window, split_capacity, Tokens, true, 1);
    if constexpr (Short) {
        // Match the producer's partition size and read only splits containing keys.
        const int tiles = div_up(window, kGqaVoltaVerifyKeysPerTile);
        if (tiles > 0) splits = div_up(tiles, div_up(tiles, splits));
    }
    constexpr int MaxSplits = Short ? Threads : G::DecodeSplits;
    __shared__ float weights[MaxSplits], denominator;
    __shared__ float warp_values[Threads / 32];
    constexpr int LogicalThreads = Short ? Threads : 256;
    __shared__ float partial_length[LogicalThreads];
    float part_maximum = -CUDART_INF_F;
    float tile_maximum = -CUDART_INF_F;
    if constexpr (Short) {
        if (threadIdx.x < splits) {
            tile_maximum = maximum[gqa_partial_stat_index<G>(head, token, threadIdx.x, Tokens)];
        }
        part_maximum = tile_maximum;
    } else {
        for (int i = threadIdx.x; i < splits; i += Threads) {
            const auto at = gqa_partial_stat_index<G>(head, token, i, Tokens);
            part_maximum = fmaxf(part_maximum, maximum[at]);
        }
    }
    for (int delta = 16; delta != 0; delta /= 2) {
        part_maximum = fmaxf(part_maximum, __shfl_xor_sync(Mask, part_maximum, delta));
    }
    if ((threadIdx.x % 32) == 0) warp_values[threadIdx.x / 32] = part_maximum;
    __syncthreads();
    float global_maximum = -CUDART_INF_F;
#pragma unroll
    for (int w = 0; w < Threads / 32; ++w) {
        global_maximum = fmaxf(global_maximum, warp_values[w]);
    }
    if (global_maximum == -CUDART_INF_F) {
        output[out] = __float2bfloat16(0.0F);
        return;
    }
    // The short case can omit the upper 128 zero lanes of the original denominator tree.
    for (int lane = threadIdx.x; lane < LogicalThreads; lane += Threads) {
        float sum = 0.0F;
        for (int i = lane; i < splits; i += LogicalThreads) {
            const auto at = gqa_partial_stat_index<G>(head, token, i, Tokens);
            const float l = length[at];
            const float m = Short ? tile_maximum : maximum[at];
            const float w = l > 0.0F ? expf(m - global_maximum) : -1.0F;
            if (l > 0.0F) sum += l * w;
            weights[i] = w;
        }
        partial_length[lane] = sum;
    }
    __syncthreads();
    const int lane = static_cast<int>(threadIdx.x);
    if (lane < 32) {
        float a, b;
        if constexpr (Short) {
            a = partial_length[lane] + partial_length[lane + 64];
            b = partial_length[lane + 32] + partial_length[lane + 96];
        } else {
            a = (partial_length[lane] + partial_length[lane + 128])
                + (partial_length[lane + 64] + partial_length[lane + 192]);
            b = (partial_length[lane + 32] + partial_length[lane + 160])
                + (partial_length[lane + 96] + partial_length[lane + 224]);
        }
        float value = a + b;
#pragma unroll
        for (int delta = 16; delta != 0; delta /= 2) {
            const float peer = __shfl_down_sync(Mask, value, delta);
            if (lane < delta) value += peer;
        }
        if (lane == 0) denominator = value;
    }
    __syncthreads();
    float numerator = 0.0F;
    if (denominator > 0.0F) {
        constexpr int Ahead = 8;
        for (int base = 0; base < splits; base += Ahead) {
            float p[Ahead], w[Ahead];
#pragma unroll
            for (int step = 0; step < Ahead; ++step) {
                const int i = base + step;
                const auto at = gqa_partial_acc_index<G>(head, dim, token, i, Tokens);
                w[step] = i < splits ? weights[i] : -1.0F;
                p[step] = w[step] >= 0.0F ? __bfloat162float(partial[at]) : 0.0F;
            }
#pragma unroll
            for (int step = 0; step < Ahead; ++step) {
                if (w[step] >= 0.0F) numerator += p[step] * w[step];
            }
        }
    }
    const auto represented = __float2bfloat16_rn(denominator > 0.0F ? numerator / denominator : 0.0F);
    output[out] = gate == nullptr ? represented : __float2bfloat16_rn(
        __bfloat162float(represented) * sigmoid(__bfloat162float(gate[out])));
}

} // namespace ninfer::ops
