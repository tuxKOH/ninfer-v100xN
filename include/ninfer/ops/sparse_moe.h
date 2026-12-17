#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

struct SparseMoeWeights {
    Weight router_shared_gate;
    Weight routed_gate_up;
    Weight routed_down;
    Weight shared_gate_up;
    Weight shared_down;
};

enum class Nvfp4GateUpLayout { QpnN32K16, VoltaN8K32 };

// Native ModelOpt expert parents, without a reciprocal-scale transformation.
// Each rank retains all E=256 experts with intermediate I=512/TP (128/256/512).
// Original codes/scales use lossless N32/K16 QPN lane order, stored offline.
// Within a tile lane l owns row ((l>>2)&3)*8+(l&3)+4*(l>>4).
// gate_up codes U8 [8,32,128,E*2*(I/32)], scales FP8 [32,128,2*(I/32),E],
// FP32 parent multipliers [2,E] (gate/up). Down codes U8 [8,32,I/16,E*64],
// scales FP8 [32,I/16,64,E], FP32 multipliers [E]. Group size remains 16.
// VoltaN8K32 packs each gate/up lane’s two K16 code words side by side
// and its 16 scale bytes contiguously. The original TP4 storage layout also
// admits adjacent I256 TP2 shards. The down bank keeps N32/K16.
// input scales [2,E]/[E] retain original W4A4 controls; the SM70 A16 profile
// consumes represented BF16 activations directly and does not quantize them.
struct Nvfp4SparseMoeWeights {
    Tensor router;       // BF16 [2048,256].
    Tensor shared_gate;  // BF16 [2048].
    Tensor gate_up_codes, gate_up_scales, gate_up_multipliers, gate_up_input_scales;
    Tensor down_codes, down_scales, down_multipliers, down_input_scales;
    // FP32 [2048,256], prepared once from this immutable down bank.
    Tensor down_l2_bounds;
    Tensor shared_gate_projection, shared_up_projection; // Each BF16 [2048,I].
    Tensor shared_down;    // BF16 [I,2048].
    // Optional offline FP16 control operands, scaled by 256 and stored in
    // Volta K4-pair order: [16,8,128,33+2*(I/8)]. With this image the router,
    // shared_gate and shared gate/up tensors are empty. FP16 compute only.
    Tensor control_instruction;
    int intermediate = 512;
    Nvfp4GateUpLayout gate_up_layout = Nvfp4GateUpLayout::QpnN32K16;
};

// Native NVFP4 sparse-MoE contribution, for A16 [2048,T] input/output. BF16 is
// the default; fp16_compute additionally admits represented FP16 input/output. Router
// logits select eight of 256 global experts (lower ID breaks ties); normalized
// top-eight softmax weights multiply each selected SwiGLU/down result. Add the
// shared expert times sigmoid(shared_gate*x). Every routed/shared expert uses
// this rank's disjoint intermediate rows/columns. The complete decoded-input
// FP64 formula over these represented local weights is the numerical oracle.
// Weight decode is exact E2M1 * E4M3 * original FP32 parent multiplier. Internal
// activation/reduction precision is an A16 compute profile. Destination is
// overwritten in the input dtype; the caller sums rank contributions at that
// same represented boundary.
// Source, weights, destination and caller-owned workspace are disjoint/contiguous.
// fp16_compute uses private FP16 Tensor Core operands and FP32 expert
// contractions, including router/shared controls with the same K64 joins at
// short and wide request widths. Aligned sixteen-word control fragments use
// vector reads and next-K16 software prefetch without changing their represented operands. Short controls
// join all original K64 products in shared memory within each eight-row tile;
// one router-completion counter publishes exact selection and route plans.
// Short NVFP4 gate/up input fragments likewise use vector reads before the
// original K256 products
// and ordered Split8 join. Original codes/scales/multipliers and the selected
// A16 rank-output boundary are retained. This numerical profile uses the same
// FP64 oracle.
// SM70 FP16 I128 T7/T8 down groups equal experts across the active token rows.
// One output-tile CTA owns its compact expert list, FP32 routed products,
// chronological FP64 shared dots and ordered FP64 merge. The shared dot uses
// FP64 at every request width so verifier batching preserves the qualified
// chronological model-state profile.
// Capacity for the selected compute profile, covering both native routed and
// BF16 draft experts. The FP16 profile does not reserve the BF16/FP64 route.
[[nodiscard]] std::size_t sparse_moe_nvfp4_workspace_bytes(int tokens, int intermediate,
                                                         bool fp16_compute);
// Upward-rounded L2 bounds of the represented E2M1/E4M3/FP32 down rows.
// The caller owns the output and retains it with the immutable weight view.
void nvfp4_moe_down_l2_bounds(const Tensor& codes,const Tensor& scales,
                            const Tensor& multipliers,Tensor& bounds,cudaStream_t stream);
void sparse_moe(const Tensor& x, const Nvfp4SparseMoeWeights& weights,
                Tensor& destination, WorkspaceArena& workspace, cudaStream_t stream,
                bool fp16_compute = false);

enum class DraftMoeDownLayout { Bf16Rows, VoltaFp16K4Pairs };

// Native Qwen4 MTP banks use logical extents [2048,2*I,256] and [I,2048,256].
// VoltaFp16K4Pairs stores the original fast W2 BF16-to-FP16 instruction operands
// in (0,4,1,5,2,6,3,7) order per K8. It admits SM70 one-token FP16 I128/I256 calls.
// The one-token FP16 I128 fast path requires a 16-byte-aligned activation row.
struct Bf16SparseMoeWeights {
    Tensor router,shared_gate;
    Tensor gate_up,down;
    Tensor shared_gate_projection,shared_up_projection,shared_down;
    Tensor control_instruction; // Same offline control image as native NVFP4.
    int intermediate=512;
    DraftMoeDownLayout down_layout=DraftMoeDownLayout::Bf16Rows;
};
void sparse_moe(const Tensor& x,const Bf16SparseMoeWeights& weights,
                Tensor& destination,WorkspaceArena& workspace,cudaStream_t stream,
                bool fp16_compute = false);

// Short SM70 control CTAs use this I32[1] counter for one stream's MoE calls.
// The caller initializes it to zero and owns it alongside persistent state.
// Every completed call leaves it at zero. Different streams own disjoint
// counters, with stable addresses during CUDA Graph capture and replay.
// FP16 TP4 packed W13 at T4/T5 can consume the producer's FP16 [2048,T]
// control image, scaled by 256 and arranged in Volta K4 register-pair order.
void sparse_moe(const Tensor& x, const Nvfp4SparseMoeWeights& weights,
                Tensor& destination, WorkspaceArena& workspace, cudaStream_t stream,
                bool fp16_compute, const Tensor& control_counter, const Tensor& control_image = {});
void sparse_moe(const Tensor& x, const Bf16SparseMoeWeights& weights,
                Tensor& destination, WorkspaceArena& workspace, cudaStream_t stream,
                bool fp16_compute, const Tensor& control_counter);

enum class SparseMoeEpilogue : std::uint8_t {
    AddResidual,
};

/**
 * Returns the transient capacity required by SparseMoe for every T in the inclusive
 * [min_tokens,max_tokens] interval. The routed QTypes are the fixed implementation profile.
 * Invalid profiles or intervals throw.
 */
[[nodiscard]] std::size_t sparse_moe_workspace_capacity_bytes(QType routed_gate_up,
                                                              QType routed_down,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

/**
 * Closed sparse-MoE Op for the exact future 35B-A3B geometry.
 *
 * For contiguous BF16 x [2048,T] and destination [2048,T] with T>0, 256 routed experts, top-8
 * selection, and one always-on shared expert, this Op owns router projection and selection,
 * selected routed and shared SwiGLU projections, down projections, their merge, and the
 * AddResidual epilogue independently for every token column. At an exact top-8 boundary tie the
 * lower expert id wins. destination is the only observable mutation: its incoming value is the
 * residual and its outgoing value is the BF16 sparse-MoE result plus that residual.
 *
 * The complete mathematical oracle starts from represented BF16 inputs, exact stored-weight
 * decode, and evaluates the logical formula naively in FP32/FP64. Scores, route weights, expert
 * activations, workspace representation, reduction association, and scale placement are private
 * execution choices rather than semantic rounding boundaries.
 *
 * The five weights have the exact registered shapes: BF16 router/shared gate [257,2048], routed
 * gate/up [256*1024,2048], routed down [256*2048,512], shared gate/up [1024,2048], and shared down
 * [2048,512]. Admitted codec profiles are Q4+Q5, Q4+Q6, and W8+W8 for the two routed banks; both
 * shared banks are W8. Expert e directly selects its stored row spans; no selected-weight gather
 * or repack occurs.
 *
 * Every positive T is supported.
 *
 * x, destination, all weight planes, and live workspace must be pairwise non-overlapping.
 * Execution is enqueued on stream without host synchronization. Workspace is caller-owned,
 * graph-stable transient storage and carries no state beyond the call.
 */
void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninfer::ops
