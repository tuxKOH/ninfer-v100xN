#include "ninfer/ops/residual_projection.h"

#include "core/device.h"
#include "core/tensor.h"

#include <cuda_bf16.h>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kThreads = 256;

__device__ float warp_sum(float value) {
    for (int delta = 16; delta > 0; delta /= 2) {
        value += __shfl_down_sync(0xffffffff, value, delta);
    }
    return value;
}

__global__ void project_columns(__nv_bfloat16* x, const float* direction, int width,
                                float strength) {
    __shared__ float warp_sums[kThreads / 32];
    __shared__ float amount;
    const int thread = threadIdx.x;
    const int lane = thread % 32;
    x += static_cast<std::size_t>(blockIdx.x) * width;
    float dot = 0;
    for (int j = thread; j < width; j += kThreads) {
        dot = fmaf(__bfloat162float(x[j]), direction[j], dot);
    }
    dot = warp_sum(dot);
    if (lane == 0) { warp_sums[thread / 32] = dot; }
    __syncthreads();
    if (thread < 32) {
        dot = warp_sum(lane < kThreads / 32 ? warp_sums[lane] : 0.0F);
        if (lane == 0) { amount = -strength * dot; }
    }
    __syncthreads();
    for (int j = thread; j < width; j += kThreads) {
        x[j] = __float2bfloat16(fmaf(amount, direction[j], __bfloat162float(x[j])));
    }
}

} // namespace

void residual_projection(Tensor& x, const Tensor& direction, float strength, cudaStream_t stream) {
    if (x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[0] < 1 || x.ne[1] < 1 ||
        x.ne[2] != 1 || x.ne[3] != 1 || direction.dtype != DType::FP32 ||
        !direction.is_contiguous() || direction.numel() != x.ne[0] ||
        !(strength > 0 && strength <= 1)) {
        throw std::invalid_argument("residual projection requires BF16 columns and one FP32 direction");
    }
    project_columns<<<x.ne[1], kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(x.data), static_cast<const float*>(direction.data),
        x.ne[0], strength);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
