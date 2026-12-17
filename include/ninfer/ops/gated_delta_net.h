#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Returns the transient arena capacity required by gated_delta_net for the given geometry. It is
 * zero when the private implementation requires no transient storage. The state/head dimension is
 * fixed at 128; `value_heads` must be at least `qk_heads` and divisible by it. The query covers
 * every T in the inclusive interval and throws for an invalid profile or interval.
 */
[[nodiscard]] std::size_t gated_delta_net_workspace_capacity_bytes(std::int32_t qk_heads,
                                                                   std::int32_t value_heads,
                                                                   bool normalize_qk,
                                                                   std::int32_t min_tokens,
                                                                   std::int32_t max_tokens);

/**
 * Applies the Gated DeltaNet recurrence independently for each value head h. Let
 * G=value_heads/qk_heads; its Q/K head is qh=floor(h/G). Starting from S_h, for t in increasing
 * order:
 *
 *   alpha       = exp(g[h,t])
 *   delta       = beta[h,t] * (v[:,h,t] - alpha * S_h * k[:,qh,t])
 *   S_h         = alpha * S_h + outer(delta, k[:,qh,t])
 *   ideal[:,h,t] = scale * S_h * q[:,qh,t].
 *
 * Shapes/dtypes are contiguous q/k BF16 [128,Hqk,T], v/out BF16 [128,Hv,T], g/beta FP32 [Hv,T],
 * and state FP32 [128,128,Hv], where Hqk>=1, Hv>=Hqk, and Hv%Hqk==0. `scale` is 1/sqrt(128). When
 * `normalize_qk` is true, the recurrent implementation consumes raw q/k and applies
 * x / sqrt(sum(x^2) + 1e-6) independently to every 128-element row before using it. When false,
 * q/k are consumed as supplied. The oracle evaluates the complete recurrence and `ideal` naively
 * in FP64 from the represented inputs and FP32 initial state. The BF16 out is promoted and
 * compared directly with that result; output storage rounding belongs to the Op's numerical
 * criterion, not the oracle. Implementations may apply normalization directly or use private
 * normalized staging. The corresponding private storage
 * is included by gated_delta_net_workspace_capacity_bytes when `normalize_qk` is true.
 * Inputs and out do not overlap state or one another. `ws` supplies transient storage reported by
 * gated_delta_net_workspace_capacity_bytes; scratch is scoped to the call. T may be any positive
 * value.
 *
 * The registered native SM70 Hqk=4/8/16, Hv=2*Hqk profile additionally admits
 * FP16 q/k/v/out. Wide normalized calls prepare private FP32 normalized images
 * and retain FP32 contractions and a published FP32 state after each token.
 * At Hv=8 and T=2..6, short calls prepare their immutable normalized Q/K and
 * decay rows in parallel within each CTA, retaining the same FP64 preparation
 * and chronological FP32 transitions with one initial block barrier.
 * Its oracle remains the complete FP64 recurrence above; these private
 * images do not redefine represented public inputs or publication frontiers.
 *
 * This overload reads and writes the same `ssm_state`, publishing the state after all T tokens.
 */
void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     Tensor& ssm_state, Tensor& out, cudaStream_t stream);

/**
 * Distinct-state form of the same recurrence. `ssm_state_out` receives the final state;
 * `ssm_state_in` and `ssm_state_out` may be disjoint or exactly the same storage. No other
 * arguments may overlap either state.
 */
void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                     cudaStream_t stream);

/**
 * Snapshot form for B independent recurrences. q/k are contiguous BF16 [128,Hqk,W,B], v/out are
 * BF16 [128,Hv,W,B], g/beta are FP32 [Hv,W,B], and `ssm_states` is contiguous FP32
 * [128,128,Hv,Slots]. `initial_state_slots` and `snapshot_base_slots` are contiguous I32 [B].
 * `valid_columns` is either contiguous I32 [B], with every value in [1,W], or an empty Tensor
 * meaning every row has W valid columns. B=1 accepts every positive W; B=2..8 accepts W=1..16.
 *
 * Row b starts from initial_state_slots[b] and writes the state after valid column j to
 * snapshot_base_slots[b]+j. Invalid-tail output columns are exact BF16 zero and do not mutate
 * state. The caller reserves disjoint complete [base,base+W) intervals and prevents one row from
 * overwriting another row's initial slot; a row may overwrite its own initial slot after loading
 * it. This form uses no arena allocation and `ssm_states` is the only persistent state mutated.
 */
void gated_delta_net_snapshot(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                              const Tensor& beta, float scale, bool normalize_qk,
                              Tensor& ssm_states, const Tensor& valid_columns,
                              const Tensor& initial_state_slots, const Tensor& snapshot_base_slots,
                              Tensor& out, cudaStream_t stream);

// Native FP16, Hq/Hv=4/8 or 8/16, T=4..8. The recorder evaluates the same
// chronological recurrence as the matching snapshot kernel and leaves the
// state banks intact. Record storage is contiguous FP32 [260,Hv,Capacity]. Each
// token/head record contains 128 normalized keys, 128 deltas, decay and
// padding. Storage has a caller-selected token capacity from T through eight;
// inactive token rows remain untouched and every layer retains that stride.
inline constexpr int kGdnShortReplayMinTokens=4;
inline constexpr int kGdnShortReplayCapacity=8;
inline constexpr int kGdnShortReplayRowWords=260;
void gated_delta_net_record_short_fp16(const Tensor& q,const Tensor& k,const Tensor& v,
    const Tensor& g,const Tensor& beta,float scale,const Tensor& state_banks,const Tensor& initial_slot,
    Tensor& record,Tensor& out,cudaStream_t stream);

// Fold a licensed prefix into slot base+accepted-1 using exactly the
// recorded FP32 decay/mul/FMA transition. Zero accepted columns write no
// slots. The device I64 table has one aligned FP32 [128,128,Hv,Slots] bank
// pointer per layer, in the same order as the final axis of the record
// [260,Hv,Capacity,Layers]. The caller owns the table, valid slot indices, disjoint
// layer banks and event dependencies for the recorded data. The accepted
// count must be at most the active recorded width even when storage is wider.
void gated_delta_net_commit_short_fp16(const Tensor& state_table,const Tensor& records,
    const Tensor& initial_slot,const Tensor& destination_base,int recorded_tokens,int accepted,cudaStream_t stream);

/**
 * Op: gated_delta_net_replay_record
 *
 * Evaluates B independent normalized Gated DeltaNet recurrences from absolute state-pool slots
 * without modifying any state. q/k are BF16 [128,Hq,T,B], v/out are BF16 [128,Hv,T,B], g/beta
 * are FP32 [Hv,T,B], and ssm_states is FP32 [128,128,Hv,S]. The ReplaySSM execution domain is
 * B=1..8 and T=2..16, with Hq=16 and Hv in {32,48}. scale is 1/sqrt(128).
 *
 * valid_columns is empty for dense rows or device I32 [B], with every caller-supplied extent in
 * [1,T]. initial_state_slots is device I32 [B] containing absolute slots in [0,S). For each valid
 * transition, key_record BF16 [128,Hq,T,B], value_record BF16 [128,Hv,T,B], and gate_record FP32
 * [2,Hv,T,B] receive bit-preserving copies of raw k, v, and {g,beta}. The invalid record suffix is
 * unchanged, while the invalid out suffix is exact BF16 zero. Inputs, state, records, and out are
 * pairwise non-overlapping.
 */
void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& ssm_states, const Tensor& valid_columns,
                                   const Tensor& initial_state_slots, Tensor& key_record,
                                   Tensor& value_record, Tensor& gate_record, Tensor& out,
                                   cudaStream_t stream);

/**
 * Optional closed gated-normalization epilogue for replay recording. It consumes the public
 * BF16 readout and applies gated_rmsnorm with BF16 weight [128] and same-shaped BF16 z.
 * out is BF16 or its BF16-rounded FP16 image. B=8, T=5 also admits FP16 [16,40,96] in K16 order.
 * completion_counts is device I32 [12,B], initialized to
 * zero once before first use. Calls sharing these counters must be stream-ordered, including
 * Graph replays; every completed call restores all counters to zero. It is private synchronization
 * storage, never model state, and may not overlap any input, readout, record or normalized output.
 * The admitted fused geometry is Hq=4, Hv=12, B=1..8, T=2..8. Readout/record/state semantics are
 * unchanged. Its norm oracle evaluates FP64 from the represented BF16 readout, weight and z.
 */
struct GdnReplayGatedNorm {
    Tensor weight;
    Tensor z;
    float eps;
    Tensor out;
    Tensor completion_counts;
    // Optional FP32 [2,Hq,T,B] scratch for shared Q/K inverse norms.
    Tensor query_key_inverse{};
};

void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& ssm_states, const Tensor& valid_columns,
                                   const Tensor& initial_state_slots, Tensor& key_record,
                                   Tensor& value_record, Tensor& gate_record, Tensor& out,
                                   const GdnReplayGatedNorm& norm, cudaStream_t stream);

} // namespace ninfer::ops
