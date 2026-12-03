#pragma once

#include "core/tensor.h"

#include <array>
#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void proposal_q4_sm70_launch(const Tensor& x, const Weight& weight, Tensor& scratch,
                             Tensor& value, Tensor& index, cudaStream_t stream);

void proposal_q4_tp4_packet_sm70_launch(const Tensor& x, const Weight& weight,
    const Tensor& scratch, const Tensor& token, const std::int32_t* id_map,
    const std::array<void*, 4>& votes, int rank, cudaStream_t stream);

void proposal_q4_tp2_packet_sm70_launch(const Tensor& x, const Weight& weight,
    const Tensor& scratch, const Tensor& token, const std::int32_t* id_map,
    const std::array<void*, 2>& votes, int rank, cudaStream_t stream);

} // namespace ninfer::ops::detail
