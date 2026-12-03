#pragma once

#include "core/tensor.h"
#include "core/arena.h"

#include <array>
#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// Load-time permutation of W8 codes and FP16 scales into Volta QPN lane order.
// Both planes retain their original values and size; no second copy remains resident.
void w8_prepack_qpn_sm70(Weight& weight, cudaStream_t stream = nullptr);
void launch_w8_prepacked_vocab_argmax_sm70(
    const Tensor& x, const Weight& weight, const Tensor& scratch,
    const Tensor& values, const Tensor& indices, int valid_rows,
    WorkspaceArena& workspace, cudaStream_t stream);

void launch_w8_prepacked_vocab_argmax_tp4(const Tensor& input, const Weight& weight,
    const Tensor& scratch, const Tensor& tokens, int valid_rows, WorkspaceArena& workspace,
    const std::array<void*, 4>& vote_storage, int rank, cudaStream_t stream);
void launch_w8_prepacked_vocab_argmax_tp2(const Tensor& input, const Weight& weight,
    const Tensor& scratch, const Tensor& tokens, int valid_rows, WorkspaceArena& workspace,
    const std::array<void*, 2>& vote_storage, int rank, cudaStream_t stream);

void launch_w8_prepacked_swiglu_sm70(const Tensor& x, const Weight& weight,
                                    Tensor& out, cudaStream_t stream);
void launch_w8_prepacked_sm70(const Tensor& x, const Weight& weight, Tensor& out,
                               WorkspaceArena* workspace, cudaStream_t stream);

} // namespace ninfer::ops::detail
