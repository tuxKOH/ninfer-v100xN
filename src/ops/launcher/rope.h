#pragma once

// ninfer::ops::detail - private launch prototype for rope. Included by the wrapper
// and defined by the CUDA launcher.

#include "core/tensor.h"
#include "ninfer/ops/rope.h" // ninfer::ops::RopeFrequencyOverride

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// `frequency.inv_frequency == nullptr` selects the native theta-derived dispatch, unchanged.
void rope_launch(const Tensor& positions, int rotary_dim, float theta, Tensor& q, Tensor& k,
                 const RopeFrequencyOverride& frequency, cudaStream_t stream);

void rope_single_launch(const Tensor& positions, int rotary_dim, float theta, Tensor& x,
                        const RopeFrequencyOverride& frequency, cudaStream_t stream);

#ifdef NINFER_VOLTA_BUILD
void prepare_rope_r64_image_launch(const Tensor& positions, float theta, Tensor& image,
                                   cudaStream_t stream);
void qk_rmsnorm_rope_tp4_launch(const Tensor& q, const Tensor& k, const Tensor& q_weight,
                               const Tensor& k_weight, float eps, const Tensor& positions,
                               float theta, const Tensor& image, Tensor& q_out, Tensor& k_out,
                               cudaStream_t stream);
#endif

} // namespace ninfer::ops::detail
