#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime_api.h>
#include <span>

namespace ninfer { struct ExecutionContext; }
namespace ninfer::ops {
class PeerEvents;

struct GatedResidualWeights {
    Tensor norm;       // BF16 [2048,4], zero-centered RMSNorm weight.
    Tensor down;       // BF16 [8192,256], dimension zero contiguous (K,N).
    // Original BF16 up bank in [16,16,4,2048] physical tiles. The last axis
    // combines hidden_tile_16 and k_tile_16; logical projection is [256,8192].
    Tensor up;
    Tensor injection;  // Optional BF16 [8192,4]; absent for the final mixer.
};

// Four BF16 residual streams x [2048,4,T] produce mixed BF16 [2048,T].
// n_s = BF16(x_s * rsqrt(mean(x_s^2)+eps) * (1+norm_s)).
// d = BF16(SiLU(BF16(BF16(down*n)/4))).
// g = BF16(sigmoid(BF16(up*d))).
// mixed = BF16(mean_s(BF16(g_s*n_s))).
// With injection weights, gates [4,T] = BF16(2*BF16(sigmoid(
// BF16(BF16(injection*n)/4)))); otherwise gates must be absent.
// Dot products/normalization use floating-point approximations to their complete
// represented-input formulas. Each named BF16 boundary is retained; no state is
// modified. Inputs, outputs and caller-owned workspace are disjoint and contiguous.
// SM70 also admits matching FP16 activations and output. Replace the named
// BF16 activation boundaries by FP16; immutable weights remain BF16. FP16
// contractions use Tensor Core instruction operands with FP32 accumulation.
[[nodiscard]] std::size_t gated_residual_workspace_bytes(int tokens);
void gated_residual_mix(const Tensor& input, const GatedResidualWeights& weights,
                        float eps, Tensor& mixed, Tensor& gates,
                        WorkspaceArena& workspace, cudaStream_t stream);

// Branch [2048,T], gates [4,T], residual [2048,4,T]. Store in place:
// residual_s = BF16(residual_s + BF16(branch * gates_s)).
// Branch/gates are disjoint from residual. The represented BF16 multiply and add
// are two distinct boundaries, not one FMA. No hidden allocation or workspace.
void gated_residual_add(const Tensor& branch, const Tensor& gates,
                        Tensor& residual, cudaStream_t stream);

// Complete gated_residual_add over residual [2048,4,T], then mix its
// consecutive token range [first, first+mixed.ne[1]) with the same formula as
// gated_residual_mix. The residual is the public result of the explicit A16
// multiply and add boundaries. Only normalization's temporary image is fused.
// gates may alias next_gates: every old gate is consumed before projection.
// Other inputs/outputs and caller-owned workspace are disjoint. The selected
// range permits each TP rank to own consecutive prefill rows while all ranks
// update their complete replicated residual.
void gated_residual_add_mix(const Tensor& branch,const Tensor& gates,Tensor& residual,
    int first,const GatedResidualWeights& weights,float eps,Tensor& mixed,Tensor& next_gates,
    WorkspaceArena& workspace,cudaStream_t stream);

// Packet packs per rank/page: 48 down, 384 up and two sum/synchronization packs.
inline constexpr int kGatedResidualTp4PacketPacks = 434;

// Fixed SM70 TP4 FP16 T1..6 implementation of the complete same formula.
// Each rank computes 64 of the original 256 bottleneck rows, exchanges their
// exact FP16 words through caller-owned packet storage, then contracts 512
// disjoint up/mixing columns. A second channel gathers each rank's completed
// FP16 mixed words, making the full 2048-column result available on every rank. The receiver also prepares the same scaled FP16
// K8 instruction operands in caller-owned transient scratch, retaining the
// original bottleneck for exact overflow repair. Weights remain original and replicated. Optional
// branch/old_gates apply the explicit complete residual transition first.
// All spans have four entries. Packets are contiguous I64
// [4,kGatedResidualTp4PacketPacks,4,2], initially all ones; epoch is I32 [1],
// initially zero and incremented modulo 2^32; low bit selects the page. Both remain private to one serialized
// Program/rank and survive every call and Graph replay. They carry raw words
// without reserving an A16 value. Workspaces follow the usual capacity query.
void gated_residual_mix_tp4(std::span<const Tensor> input,
    std::span<const GatedResidualWeights> weights,float eps,
    std::span<const Tensor> mixed,std::span<const Tensor> gates,
    std::span<const Tensor> packets,std::span<const Tensor> epochs,
    std::span<WorkspaceArena* const> workspace,const ExecutionContext& execution,
    const PeerEvents& events,std::span<const Tensor> branch={},std::span<const Tensor> old_gates={});

// Complete rank-ordered sum of four FP16 branch shards, rounded once to
// FP16, followed by the explicit add/mix transition above. The branch shards
// stay unchanged; old_gates may alias next output gates. SM70 TP4 T1..6,
// original BF16 weights and the same caller-owned packet/epoch/workspace domain.
// The cooperative T5 schedule uses 80 resident CTAs on admitted devices.
// The other short schedules use 64 CTAs. Both retain the same arithmetic
// boundaries and source-ready/down-exchange edges.
void gated_residual_sum_mix_tp4(std::span<const Tensor> input,
    std::span<const GatedResidualWeights> weights,float eps,
    std::span<const Tensor> mixed,std::span<const Tensor> gates,
    std::span<const Tensor> packets,std::span<const Tensor> epochs,
    std::span<WorkspaceArena* const> workspace,const ExecutionContext& execution,
    const PeerEvents& events,std::span<const Tensor> branch,std::span<const Tensor> old_gates);

} // namespace ninfer::ops
