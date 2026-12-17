#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t
#include <array>

namespace ninfer::ops {

/**
 * Applies RMSNorm over the fastest dimension D=ne[0]. For each logical row r:
 *
 *   inv_r    = 1 / sqrt((1/D) * sum_d x[d,r]^2 + eps)
 *   gain[d]  = unit_offset ? 1 + weight[d] : weight[d]
 *   ideal[d,r] = x[d,r] * inv_r * gain[d].
 *
 * `x` and `out` are same-shaped contiguous BF16 tensors, weight is contiguous BF16 [D], and eps
 * is positive and finite. Input, weight, and output must not overlap. The oracle evaluates `ideal`
 * naively in FP64 from the represented inputs. The BF16 output is promoted and compared directly
 * with that result; output storage rounding belongs to the Op's numerical criterion, not the
 * oracle. Kernel reduction, staging, and accumulator precision are implementation choices. There
 * is no workspace or persistent state side effect.
 */
void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
             cudaStream_t stream);

// Apply the same unit-offset normalization to two independent FP16 row batches,
// [2048,T] and [8192,T]. T1..6, shared finite positive epsilon, one BF16 gain
// per column, disjoint contiguous tensors, and 16-byte alignment.
void rmsnorm_fp16_pair(const Tensor& embedding, const Tensor& embedding_gain, Tensor& embedding_out,
                       const Tensor& hidden, const Tensor& hidden_gain, Tensor& hidden_out,
                       float eps, cudaStream_t stream);

// Unit-offset RMSNorm on contiguous FP16 [2048,4,T]. Each of the four
// streams selects its own contiguous BF16 [2048] gain. Rows are independent.
void rmsnorm_four_streams(const Tensor& x, const std::array<Tensor, 4>& weights, float eps,
                          Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
