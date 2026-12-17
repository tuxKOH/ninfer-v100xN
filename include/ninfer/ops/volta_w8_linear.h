#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace ninfer::ops {

inline constexpr int kVoltaW8MaxProjectionColumns=8192;
// FP16 projection into the final FP16 destination, on a RowK8 or N8/K16 W8G128 bank.
// Supports N2048/K1024 and N256/640/2048/4096 at K2048.
void volta_w8_linear(const Tensor& input,const Weight& weight,Tensor& output,cudaStream_t stream);

// Native short TP2/TP4 D128 sigmoid RMSNorm and N8/K16 output projection.
// The normalization writes the exact FP16 intermediate into [128,H,T], H in {8,16}.
// The packed instruction image uses bounded caller scratch.
inline constexpr std::size_t kVoltaW8NormProjectionWorkspaceBytes = 2048 * 8 * sizeof(std::uint16_t);
void volta_w8_gated_norm_projection(const Tensor& input, const Tensor& gain, const Tensor& gate,
    float eps, const Weight& weight, Tensor& normalized, Tensor& output,
    WorkspaceArena& workspace, cudaStream_t stream);

// Emit the two native MTP FC projections together. The FP16 embedding has
// shape [2048,T] and the FP16 carrier [2048,4*T], with T in [2,8].
void volta_w8_mtp_projection(const Tensor& embedding, const Weight& embedding_weight,
                            Tensor& embedding_output, const Tensor& carrier,
                            const Weight& carrier_weight, Tensor& carrier_output,
                            cudaStream_t stream);

// T1..8 TP2/TP4 Q/gate, K, V and index QK banks with 4096/2048 Q/gate rows.
// The other three banks have 256, 256 and 640 rows. N8/K16 uses caller scratch
// for its instruction image. The grouped T4/T5/T7/T8 mode, with or without index queries, can consume an image
// prepared by the caller or form the same instruction operands in registers.
// The image holds input scaled by 256 in FP16 with each eight-value group in
// Volta K4 register-pair order. Input remains live for overflow repair.
// With index_queries=false, the first 512 rows of the index QK output
// remain untouched. The final 128 index key rows are still written.
// Without index queries or grouped warps an empty output[0] omits Q/gate
// and produces only the K, V and raw index key needed for history.
void volta_w8_qsa_projection(const Tensor& input,const std::array<const Weight*,4>& weights,
                             const std::array<Tensor,4>& output,WorkspaceArena& workspace,
                             cudaStream_t stream,bool index_queries = true,bool grouped_warps = false,
                             const Tensor& instruction_image = {});

}  // namespace ninfer::ops
