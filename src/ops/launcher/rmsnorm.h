#pragma once

// ninfer::ops::detail - private launch prototype for rmsnorm.

#include "core/tensor.h"

#include <cuda_runtime.h>
#include <array>

namespace ninfer::ops::detail {

void rmsnorm_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                    const Tensor* z, Tensor& out, cudaStream_t stream,bool sigmoid_gate=false);
void rmsnorm_sigmoid_d128_instruction_launch(const Tensor& input, const Tensor& gain,
    const Tensor& gate, float eps, Tensor& normalized, Tensor& image, cudaStream_t stream);
void rmsnorm_fp16_pair_launch(const Tensor& embedding, const Tensor& embedding_gain, Tensor& embedding_out,
                       const Tensor& hidden, const Tensor& hidden_gain, Tensor& hidden_out,
                       float eps, cudaStream_t stream);
void rmsnorm_four_streams_launch(const Tensor& x, const std::array<Tensor, 4>& weights, float eps,
                                Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail
