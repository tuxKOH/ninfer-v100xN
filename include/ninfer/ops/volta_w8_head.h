#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <array>
#include <cuda_runtime_api.h>

namespace ninfer::ops {

inline constexpr std::size_t kVoltaW8HeadWorkspaceBytes = 2048 * 8 * sizeof(std::uint16_t);

// A16 [2048,T] input and BF16 [N,T] output, T=1..8. Optional contiguous I32 rows
// select rank-local IDs from the same bank; out-of-bank rows produce -infinity.
void volta_w8_head(const Tensor& input, const Weight& bank, const Tensor* rows, Tensor& output,
                   WorkspaceArena& workspace, cudaStream_t stream);

// Eight independent FP16 T8 or BF16 T7 inputs with a shared complete TP4 shard.
void volta_w8_head_batch(const std::array<Tensor,8>& inputs,const Weight& bank,
    const std::array<Tensor,8>& outputs,WorkspaceArena& workspace,cudaStream_t stream);

}  // namespace ninfer::ops
