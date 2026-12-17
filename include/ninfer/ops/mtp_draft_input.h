#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime_api.h>

namespace ninfer::ops {

// Prepare both normalized MTP FC inputs and the attention position for one
// autoregressive draft. The native BF16 embedding row rounds through FP16
// before unit-offset RMSNorm. The FP16 carrier uses its original RMSNorm.
// Both gains are BF16. Position and FP64 R64 images have the same contract
// as stage_short_indexed_attention_positions. The caller supplies a valid
// in-range device token ID and nonnegative absolute position (start + offset).
// Output views are disjoint from inputs and from each other.
void prepare_mtp_draft_input(const Tensor& token, const Weight& table, const Tensor& start,
    int offset, float theta, const Tensor& embedding_gain, const Tensor& carrier,
    const Tensor& carrier_gain, float eps, Tensor& embedding_out, Tensor& carrier_out,
    Tensor& position, DeviceSpan rope, cudaStream_t stream);

inline constexpr int kMtpHiddenFcResidualRank = 32;
inline constexpr std::size_t kMtpHiddenFcResidualWorkspaceBytes = 33792;

// Add a capped FP32 low-rank residual to each of four represented FP16 FC
// rows, then add the shared FP16 embedding term. Both additions publish at
// their own FP16 boundary. The down and transposed up factors are FP32.
void mtp_hidden_fc_residual(const Tensor& normalized, const Tensor& embedding,
    const Tensor& down, const Tensor& up_transposed, float gain,
    Tensor& carrier, WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninfer::ops
