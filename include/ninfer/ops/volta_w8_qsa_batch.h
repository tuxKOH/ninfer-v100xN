#pragma once

#include "core/tensor.h"

#include <array>
#include <cuda_runtime_api.h>

namespace ninfer::ops {
struct W8QsaLane {
    Tensor input;
    Tensor instruction;
    std::array<Tensor,4> output;
};

// Eight independent T8 projections. Dense blocks omit the first 512 index
// rows and retain raw index keys for subsequent sparse blocks.
void volta_w8_qsa_batch(const std::array<W8QsaLane,8>& lanes,
    const std::array<const Weight*,4>& weights,bool index_queries,cudaStream_t stream);
}  // namespace ninfer::ops
