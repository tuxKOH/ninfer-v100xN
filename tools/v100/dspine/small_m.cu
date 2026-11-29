// SPDX-License-Identifier: Apache-2.0
// The SM70 lane mapping follows 1Cat-vLLM's dflash2_fp16_m8_sm70.cu
// (Copyright contributors to the vLLM project), derived from
// dnv2003/v100-skinny (MIT). This variant shares each weight load across two
// query tiles when M=16 and writes the FP32 result before BF16 rounding.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

__device__ __forceinline__ void mma(float (&sum)[8], unsigned a0, unsigned a1,
                                    unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3]),
          "+f"(sum[4]), "+f"(sum[5]), "+f"(sum[6]), "+f"(sum[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned decode_pair(unsigned biased, unsigned selector) {
    const unsigned packed = __byte_perm(biased, 0x64646464U, selector);
    const half2 offset = __float2half2_rn(1152.0F);
    const half2 value = __hsub2(*reinterpret_cast<const half2*>(&packed), offset);
    return *reinterpret_cast<const unsigned*>(&value);
}

__device__ __forceinline__ uint2 decode_four(unsigned codes) {
    const unsigned biased = codes ^ 0x80808080U;
    return make_uint2(decode_pair(biased, 0x4140), decode_pair(biased, 0x4342));
}

template <int QueryTiles, bool Quantized>
__global__ void project(float* __restrict__ output, const half* __restrict__ input,
                        const void* __restrict__ weights, const float* __restrict__ scales,
                        int n, int k) {
    constexpr int tile_rows = 16;
    constexpr int columns = QueryTiles * 8;
    constexpr int splits = 8;
    __shared__ float partial[splits][columns][tile_rows];

    const int lane = threadIdx.x % 32;
    const int quad = (lane >> 2) & 3;
    const int split = 2 * (threadIdx.x / 32) + quad / 2;
    const int slot = (lane & 7) | ((lane & 16) >> 1);
    const int row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int groups = k / 16;
    const int length = groups / splits;
    const int first = split * length;
    const std::size_t packed_offset = static_cast<std::size_t>(blockIdx.x) * groups;

    float accum[QueryTiles][2][8]{};
#pragma unroll 2
    for (int group = first; group < first + length; ++group) {
        const auto position = ((packed_offset + group) * tile_rows + slot) * 16;
        uint4 w0, w1;
        if constexpr (Quantized) {
            const auto codes = __ldcs(reinterpret_cast<const uint4*>(
                static_cast<const signed char*>(weights) + position));
            const auto low0 = decode_four(codes.x);
            const auto low1 = decode_four(codes.y);
            const auto high0 = decode_four(codes.z);
            const auto high1 = decode_four(codes.w);
            w0 = make_uint4(low0.x, low0.y, low1.x, low1.y);
            w1 = make_uint4(high0.x, high0.y, high1.x, high1.y);
        } else {
            const auto* weight = static_cast<const half*>(weights) + position;
            w0 = __ldcs(reinterpret_cast<const uint4*>(weight));
            w1 = __ldcs(reinterpret_cast<const uint4*>(weight + 8));
        }
#pragma unroll
        for (int query = 0; query < QueryTiles; ++query) {
            const half* x = input + (query * 8 + row) * k + group * 16;
            const auto a0 = *reinterpret_cast<const uint4*>(x);
            const auto a1 = *reinterpret_cast<const uint4*>(x + 8);
            mma(accum[query][0], a0.x, a0.y, w0.x, w0.y);
            mma(accum[query][1], a0.z, a0.w, w0.z, w0.w);
            mma(accum[query][0], a1.x, a1.y, w1.x, w1.y);
            mma(accum[query][1], a1.z, a1.w, w1.z, w1.w);
        }
    }
#pragma unroll
    for (int query = 0; query < QueryTiles; ++query) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int output_row = query * 8 + (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
            const int output_col = (quad & 1) * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
            partial[split][output_row][output_col] = accum[query][0][i] + accum[query][1][i];
        }
    }
    __syncthreads();
    for (int index = threadIdx.x; index < columns * tile_rows; index += blockDim.x) {
        const int output_row = index / tile_rows;
        const int output_col = index % tile_rows;
        float sum = 0.0F;
#pragma unroll
        for (int i = 0; i < splits; ++i) { sum += partial[i][output_row][output_col]; }
        const int row_in_weight = blockIdx.x * tile_rows + output_col;
        if constexpr (Quantized) { sum *= scales[row_in_weight]; }
        output[static_cast<std::size_t>(output_row) * n + row_in_weight] = sum;
    }
}

} // namespace

extern "C" int dspine_project_fp16(float* output, const half* input, const half* weights,
                                    int n, int k, int m, cudaStream_t stream) {
    if (n <= 0 || n % 16 || k <= 0 || k % 128 || (m != 8 && m != 16)) {
        return cudaErrorInvalidValue;
    }
    if (m == 8) {
        project<1, false><<<n / 16, 128, 0, stream>>>(output, input, weights, nullptr, n, k);
    } else {
        project<2, false><<<n / 16, 128, 0, stream>>>(output, input, weights, nullptr, n, k);
    }
    return cudaGetLastError();
}


extern "C" int dspine_project_w8(float* output, const half* input, const signed char* weights,
                                  const float* scales, int n, int k, int m, cudaStream_t stream) {
    if (n <= 0 || n % 16 || k <= 0 || k % 128 || (m != 8 && m != 16)) {
        return cudaErrorInvalidValue;
    }
    if (m == 8) {
        project<1, true><<<n / 16, 128, 0, stream>>>(output, input, weights, scales, n, k);
    } else {
        project<2, true><<<n / 16, 128, 0, stream>>>(output, input, weights, scales, n, k);
    }
    return cudaGetLastError();
}


namespace {

__global__ void serial_refinement(std::int32_t* output, const std::int64_t* ids,
                                  const std::int64_t* choices, int count) {
    int selected = 0;
    for (int row = 0; row < count; ++row) {
        selected = static_cast<int>(choices[row * 16 + selected]);
        output[row] = static_cast<std::int32_t>(ids[row * 16 + selected]);
    }
}

} // namespace

extern "C" int dspine_refine_chain(std::int32_t* output, const std::int64_t* ids,
                                   const std::int64_t* choices, int count,
                                   cudaStream_t stream) {
    if (count <= 0 || count > 15) { return cudaErrorInvalidValue; }
    serial_refinement<<<1, 1, 0, stream>>>(output, ids, choices, count);
    return cudaGetLastError();
}
