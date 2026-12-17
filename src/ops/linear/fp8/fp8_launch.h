#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <array>
#include <span>
#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void launch_fp8_decode(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream);
void launch_fp8_small_t(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream);
void launch_fp8_vocabulary_a16_mma(const Tensor& x, const Weight& weight, Tensor& out,
                                   cudaStream_t stream);

#ifdef NINFER_VOLTA_BUILD
void launch_fp8_dflash_context_kv_sm70(const Tensor& input,
    const std::array<Weight,10>& weights,std::array<Tensor,10>& output,
    WorkspaceArena& workspace,cudaStream_t stream);
void launch_fp8_dflash_down_partial_sm70(const Tensor& input,const Weight& weight,
    std::span<const DeviceSpan> partial,WorkspaceArena& workspace,cudaStream_t stream);
void launch_fp8_dflash_gate_up_sm70(const Tensor& input,const Weight& gate,const Weight& up,
    Tensor& gate_output,Tensor& up_output,WorkspaceArena& workspace,cudaStream_t stream);
void launch_fp8_dflash_qkv_sm70(const Tensor& input,const Weight& query,const Weight& key,
    const Weight& value,Tensor& query_output,Tensor& key_output,Tensor& value_output,
    WorkspaceArena& workspace,cudaStream_t stream);
void launch_fp8_dflash_sm70(const Tensor& input,const Weight& weight,Tensor& output,
                            WorkspaceArena& workspace,cudaStream_t stream);
// Quadpair-split-N form (fp8_volta_qpn_gemm.cuh), for the narrow verify widths where the SIMT
// A16 family decays and the groupwise routes do not. The tile height is mirrored here because
// dispatch is host code and cannot see the device header; the launcher static_asserts the two
// agree.
inline constexpr std::int32_t kFp8VoltaQpnRowsPerTile = 8;
inline constexpr std::int32_t kFp8VoltaQpnMaxTokens   = 32;
void launch_fp8_volta_qpn(const Tensor&, const Weight&, Tensor&, cudaStream_t);
[[nodiscard]] bool fp8_volta_qpn_supported(std::int32_t n, std::int32_t k,
                                           std::int32_t t) noexcept;
void launch_fp8_prepacked_vocab_argmax_tp2(const Tensor& input, const Weight& weight,
    const Tensor& scratch, const Tensor& tokens, int valid_rows, WorkspaceArena& workspace,
    const std::array<void*, 2>& vote_storage, int rank, cudaStream_t stream);
void launch_fp8_prepacked_vocab_argmax_tp4(const Tensor& input, const Weight& weight,
    const Tensor& scratch, const Tensor& tokens, int valid_rows, WorkspaceArena& workspace,
    const std::array<void*, 4>& vote_storage, int rank, cudaStream_t stream);
void launch_fp8_prepacked_vocab_top16_sm70(const Tensor& input, const Weight& weight,
    Tensor& keys, int global_id_offset, WorkspaceArena& workspace, cudaStream_t stream);
#endif // NINFER_VOLTA_BUILD

} // namespace ninfer::ops::detail
