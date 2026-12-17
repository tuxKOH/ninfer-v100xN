#pragma once

#include "core/tensor.h"
#include "core/arena.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Keep the candidate domain separate from the measured production crossover so the two kernel
// families remain directly comparable in the benchmark overlap.
inline constexpr std::int32_t kBf16SmallTMinTokens         = 2;
inline constexpr std::int32_t kBf16SmallTMaxTokens         = 32;
inline constexpr std::int32_t kBf16LinearSmallTDispatchEnd = 27;

using Bf16Launch = void (*)(const Tensor&, const Weight&, Tensor&, WorkspaceArena*, cudaStream_t);

void launch_bf16_decode(const Tensor& x, const Weight& weight, Tensor& out, WorkspaceArena* workspace, cudaStream_t stream);
void launch_bf16_small_t(const Tensor& x, const Weight& weight, Tensor& out, WorkspaceArena* workspace, cudaStream_t stream);
void launch_bf16_mma(const Tensor& x, const Weight& weight, Tensor& out, WorkspaceArena* workspace, cudaStream_t stream);
#ifdef NINFER_VOLTA_BUILD
void launch_bf16_dflash_down_partial_sm70(const Tensor& input,const Weight& weight,
    const Tensor& statistics,DeviceSpan partial,WorkspaceArena& workspace,cudaStream_t stream);
void launch_bf16_fp16_sm70(const Tensor& x,const Weight& weight,Tensor& out,WorkspaceArena* workspace,cudaStream_t stream);
void launch_bf16_small_exact_sm70(const Tensor& x,const Weight& weight,Tensor& out,WorkspaceArena* workspace,cudaStream_t stream);
void launch_bf16_prefill_sm70(const Tensor& x,const Weight& weight,Tensor& out,WorkspaceArena* workspace,cudaStream_t stream);
void prepare_bf16_dflash_sm70(const Weight& weight,Tensor& row_statistics,cudaStream_t stream);
void launch_bf16_dflash_sm70(const Tensor& x,const Weight& weight,const Tensor& row_statistics,
                             Tensor& out,WorkspaceArena& workspace,cudaStream_t stream);
void launch_bf16_volta_qpn(const Tensor& x, const Weight& weight, Tensor& out,
                          WorkspaceArena* workspace,cudaStream_t stream);
void launch_bf16_cutlass_sm70(const Tensor& x, const Weight& weight, Tensor& out,
                              WorkspaceArena* workspace,cudaStream_t stream);
#endif

} // namespace ninfer::ops::detail
