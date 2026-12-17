#pragma once

#include "ops/common/a16_instruction.cuh"
#include "ops/common/volta_mma.cuh"
#include "ops/linear/w8/volta_w8_row_k8.cuh"

namespace ninfer::ops::detail {

inline constexpr int kW8PairWidth = 16;
inline constexpr int kW8PairPitch = 17;

void prepare_volta_w8_activation(const Tensor& input, Tensor& instruction_image, cudaStream_t stream);

template<int K, int Tokens, bool DirectInput = false, bool StreamingWeights = false>
__device__ __forceinline__ void w8_n8k16_pair(const __half* image, VoltaW8RowBank bank,
                                            int first_row, float* partial) {
    constexpr int groups = K / 128;
    const int lane = threadIdx.x & 31;
    const int group = threadIdx.x / 32 * 4 + ((lane >> 2) & 3);
    const int operand_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    float left[8]{}, right[8]{};
    unsigned prefetched[8]{};
    if constexpr (DirectInput) {
        if (operand_row < Tokens)
            volta_scaled_fp16_load16(image + operand_row * K + group * 128, prefetched);
    }
#pragma unroll 1
    for (int part = 0; part < 8; ++part) {
        const int k = group * 128 + part * 16;
        unsigned activation[8]{};
        if (operand_row < Tokens) {
            if constexpr (DirectInput) {
#pragma unroll
                for (int i = 0; i < 8; ++i) activation[i] = prefetched[i];
                if (part + 1 < 8)
                    volta_scaled_fp16_load16(image + operand_row * K + k + 16, prefetched);
            } else {
                volta_instruction_load16(image + operand_row * K + k, activation);
            }
        }
        unsigned weight[8];
        w8_codes16<K,true,StreamingWeights>(bank, first_row + operand_row, k, weight);
#pragma unroll
        for (int step = 0; step < 4; ++step)
            volta_mma_qp_n(left, activation[step * 2], activation[step * 2 + 1],
                           weight[step * 2], weight[step * 2 + 1]);
        w8_codes16<K,true,StreamingWeights>(bank, first_row + operand_row + 8, k, weight);
#pragma unroll
        for (int step = 0; step < 4; ++step)
            volta_mma_qp_n(right, activation[step * 2], activation[step * 2 + 1],
                           weight[step * 2], weight[step * 2 + 1]);
    }
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int token = (item & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col = (item & 1) + (((lane >> 1) & 1) << 1) + ((item >> 2) << 2);
        if (token < Tokens) {
            const float s0 = __half2float(bank.scales[(first_row + col) * groups + group]) * 0x1p-8F;
            const float s1 = __half2float(bank.scales[(first_row + col + 8) * groups + group]) * 0x1p-8F;
            const int at = (group * Tokens + token) * kW8PairPitch + col;
            partial[at] = __fmul_rn(left[item], s0);
            partial[at + 8] = __fmul_rn(right[item], s1);
        }
    }
    __syncthreads();
}

template<int K, int Tokens>
__device__ __forceinline__ __half w8_n8k16_join(const __half* input, VoltaW8RowBank bank,
                                               const float* partial, int first_row,
                                               int token, int col) {
    if (token >= Tokens) return __float2half_rn(0.F);
    float sum = 0.F;
#pragma unroll
    for (int group = 0; group < K / 128; ++group)
        sum = __fadd_rn(sum, partial[(group * Tokens + token) * kW8PairPitch + col]);
    if (isfinite(sum)) return __float2half_rn(sum);

    double exact = 0.;
    for (int k = 0; k < K; ++k)
        exact += double(__half2float(input[token * K + k])) * w8_value<K,true>(bank, first_row + col, k);
    return __double2half(exact);
}

// Eight warps cover two K128 groups per warp and two N8 halves per group.
// Join the same FP32 K128 products in the original group order.
template<int T,bool Prepared=false>
__device__ __forceinline__ void w8_n8k16_grouped_pair(const __half* input,
        VoltaW8RowBank bank, int first_row, float* partial, float* scales) {
    constexpr int groups = 16;
    constexpr int pitch = kW8PairPitch;
    const int lane = threadIdx.x & 31;
    const int quad = (lane >> 2) & 3;
    const int group = (threadIdx.x / 32) * 2 + quad / 2;
    const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int output_offset = (quad & 1) * 8;
    const int weight_row = first_row + output_offset + row;
    const auto* weights = bank.codes + w8_code_offset<2048,true>(weight_row,group * 128);
    const auto* weight_image = reinterpret_cast<const uint4*>(weights);
    scales[group * 16 + output_offset + row] =
            __half2float(__ldg(bank.scales + weight_row * groups + group)) * 0x1p-8F;
    float product[8]{};
#pragma unroll 2
    for (int step = 0; step < 8; ++step) {
        const auto raw = __ldcs(weight_image + step * 8);
        const unsigned encoded[4]{raw.x, raw.y, raw.z, raw.w};
        unsigned activation[8]{};
        if (row < T) {
            const auto* fragment = input + row * 2048 + group * 128 + step * 16;
            if constexpr (Prepared)
                volta_instruction_load16(fragment, activation);
            else
                volta_scaled_fp16_load16(fragment, activation);
        }
        const __half2 bias = __half2half2(__ushort_as_half(0x6480));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned lo = __byte_perm(encoded[k],0x64646464U,0x4140U);
            const unsigned hi = __byte_perm(encoded[k],0x64646464U,0x4342U);
            const auto w0 = __hsub2(*reinterpret_cast<const __half2*>(&lo),bias);
            const auto w1 = __hsub2(*reinterpret_cast<const __half2*>(&hi),bias);
            volta_mma_qp_n(product,activation[k*2],activation[k*2+1],
                *reinterpret_cast<const unsigned*>(&w0),*reinterpret_cast<const unsigned*>(&w1));
        }
    }
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int token = (item & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col = output_offset + (item & 1) + (((lane >> 1) & 1) << 1) + ((item >> 2) << 2);
        if (token < T) partial[(group * T + token) * pitch + col] = product[item];
    }
    __syncthreads();
}

template<int T>
__device__ __forceinline__ __half w8_n8k16_grouped_join(const __half* input,
        VoltaW8RowBank bank, int first_row, const float* partial, const float* scales, int token, int col) {
    constexpr int pitch = kW8PairPitch;
    if (token >= T) return __float2half_rn(0.F);
    float sum = 0.F;
#pragma unroll
    for (int group = 0; group < 16; ++group) {
        const float value = __fmul_rn(partial[(group * T + token) * pitch + col],scales[group * 16 + col]);
        sum = __fadd_rn(sum,value);
    }
    if (isfinite(sum)) return __float2half_rn(sum);

    double exact = 0.;
    for (int k = 0; k < 2048; ++k)
        exact += double(__half2float(input[token * 2048 + k])) * w8_value<2048,true>(bank,first_row + col,k);
    return __double2half(exact);
}

} // namespace ninfer::ops::detail
