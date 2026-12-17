#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace ninfer::ops {

inline constexpr std::size_t kVoltaBf16QsaWorkspaceBytes = 8 * 2048 * sizeof(std::uint16_t);

// Short TP4 Q/gate, K, V and index QK projections. The FP16 input and
// outputs retain the individual BF16 Linear calls' K64 reduction.
// With index_queries=false, the first 512 rows of the index QK output
// remain untouched. The final 128 index key rows are still written.
void volta_bf16_qsa_projection(const Tensor& input, const std::array<const Weight*, 4>& weights,
                              const std::array<Tensor, 4>& output, WorkspaceArena& workspace,
                              cudaStream_t stream, bool index_queries = true);

}  // namespace ninfer::ops
