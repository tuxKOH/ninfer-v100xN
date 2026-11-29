#pragma once

#include <cuda_runtime_api.h>

namespace ninfer {
struct Tensor;

namespace ops {

// For each BF16 column x, store BF16(x - strength * dot(x, direction) * direction).
// direction is a contiguous FP32 unit vector across the leading dimension of x.
void residual_projection(Tensor& x, const Tensor& direction, float strength, cudaStream_t stream);

} // namespace ops
} // namespace ninfer
