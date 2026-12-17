#pragma once

#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <array>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// Largest visible-key window this Op's execution envelope may declare.
//
// This is the Op's supported context domain, and the whole attention path is sized from it: the
// split-KV decode kernels derive their shared-memory page-id staging bound from this constant
// (`kGqaSmallTSplitPageIds`, src/ops/kernel/gqa_attention_decode.cuh), and the wrapper rejects any
// envelope beyond it rather than silently truncating.
//
// It was 262,144 -- the Qwen3.6/3.8 checkpoints' registered NATIVE position capacity -- while
// native RoPE was the only regime. YaRN (`--rope yarn`, EngineOptions::rope_mode) makes positions
// up to 1,048,576 addressable, and the text attention envelope is the sequence plan's context
// capacity verbatim (`GqaExecutionEnvelope{1, plan.capacity}`), so the domain has to cover the
// extended ceiling or a 1M-context engine cannot even be PLANNED.
//
// Raising it changes no formula and no represented input; what it does change is the reduction
// LENGTH, and therefore the accumulated rounding, so the numerical contract is not simply inherited
// from the short-window cases. The domain's boundary (windows 1,048,575 and 1,048,576) is qualified
// against the FP64 oracle in tests/ops/test_gqa_attention_long_context.cpp, judged by the
// suite-owned `long_window_attention_criterion` (tests/ops/gqa_attention_fixture.h): the registered
// profile's gross terms, with a relative-L2 term calibrated per case against the BF16 output
// storage floor that same case measures, because at these output magnitudes the gross arm is nearly
// uninformative and a constant fitted at <= ~1025 keys is not the same contract at 1M.
inline constexpr std::uint32_t kGqaAttentionMaximumVisibleKeys = 1048576;

struct GqaExecutionEnvelope {
    std::uint32_t min_visible_keys = 0;
    std::uint32_t max_visible_keys = 0;
    // Optional SM70 12|2 / 6|1 INT8 complete-history profile. TP2 also admits
    // one-traversal seven/eight-query verification; softmax/PV association changes.
    bool volta_long_attention = false;
};

/**
 * Shared numerical contract for A1/A2/A3.
 *
 * Public q/k/v inputs and BF16 cache values are interpreted after their BF16 storage boundary.
 * INT8-G64 cache rows use one FP16 scale for each contiguous 64-element group. For BF16 source
 * values x, their exact observable encoding is:
 *
 *   a          = max_i abs(FP32(x[i]))
 *   scale_bits = FP16_RNE(a / 127)
 *   s          = FP32(scale_bits)
 *   inv        = s == 0 ? 0 : FP32(1 / s)
 *   code[i]    = s == 0 ? 0 : I8(clamp(RNE_even(FP32(x[i]) * inv), -127, 127))
 *   decode[i]  = FP32(code[i]) * s
 *
 * A1 and A2 produce identical code and scale bits. The common ideal attention oracle uses BF16 Q
 * and logical cache values (BF16 values for a BF16 cache, FP32 decode above for INT8-G64), then
 * evaluates score dot products, stable softmax, and value reduction in FP64. The BF16 Op output is
 * promoted to FP64 for comparison with that result.
 *
 * The registered INT8 implementation defines Q8-G64, paired with INT8-G64 K, as its native query
 * compute profile. Its profile-defined query quantization and any narrower staging do not replace
 * BF16 Q in the ideal oracle. BF16-cache and INT8-cache compute profiles therefore have separate
 * named numerical criteria owned by the GQA conformance test. Those envelopes apply to the
 * registered geometries, tested token extents, conformance matrix, and target-representative
 * activation range; they are not a universal error bound for arbitrary adversarial BF16 tensors.
 * A1 and A3 are each qualified directly against the ideal oracle. A1-versus-A3 parity is only an
 * additional consistency check.
 */

/**
 * Returns the transient arena capacity required for every W in the inclusive interval at one
 * exact logical batch size. Head geometry, cache dtype, and execution envelope are the fixed
 * implementation profile. Invalid profiles or intervals throw; a legal B=1 prompt route may
 * return zero.
 */
[[nodiscard]] std::size_t
gqa_attention_workspace_capacity_bytes(std::int32_t q_heads, DType cache_dtype,
                                       GqaExecutionEnvelope envelope, std::int32_t batch_size,
                                       std::int32_t min_width, std::int32_t max_width,
                                       bool resident_read = false);

/**
 * A1: append K/V for B independent sequences and compute causal grouped-query attention. Let
 * Vb=W when valid_columns is empty and Vb=valid_columns[b] otherwise. For row b, query head h,
 * kvh=floor(h/group), 0<=j<Vb, p=positions[j,b], and that row's populated cache history [0,p]:
 *
 *   score[x]      = scale * dot(q[:,h,j,b], K_cache[b][:,x,kvh]), 0 <= x <= p
 *   probability   = softmax_x(score)
 *   ideal[:,h,j,b] = sum_x probability[x] * V_cache[b][:,x,kvh].
 *
 * The registered geometries are `[256,24|4,W,B]` group 6, `[256,16|2,W,B]` group 8, and
 * `[256,12|2,W,B]` group 6 -- the head-local half of `24|4` that ONE device computes under
 * two-way tensor parallelism. Under that geometry the caller has already split heads: q/out
 * carry that device's own 12 query heads, k/v its own 2 KV heads, and `cache` addresses a pool
 * whose `num_kv_heads` is 2 and which stores ONLY that device's two KV head pairs. Every head
 * index the Op sees is therefore device-local (`q_head` in [0,12), `kv_head = q_head/6` in
 * [0,2)); the Op never learns, and never needs, a global head number. Softmax is exact and
 * entirely local because a query head reads only its own KV head, so the split introduces no
 * cross-device dependency and no collective.
 * q/k/v/out are contiguous BF16 in request-major order, positions is contiguous I32 [W,B], and
 * kv_table_rows is contiguous I32 [B]. valid_columns is either contiguous I32 [B], or an empty
 * Tensor meaning every row has exactly W valid columns. This dense/masked choice is part of the
 * call topology; it is not inferred by copying device metadata to the host. B=1 accepts every
 * positive W in the current prefill/decode domain; B=2..8 accepts W=1..16. Cache storage is BF16
 * or INT8-G64 under the shared numerical contract above. PagedKVBatchLayerView supplies shared
 * planes and the complete block-table matrix; kv_table_rows[b] selects one row for sequence b.
 * With optional read_indices/read_tables (B=1 only), the read set is the chronologically
 * ordered resident logical pages. Every query/write page must be resident. The formula's key
 * domain is restricted to those pages with ORIGINAL key position <= original query position;
 * Q/K RoPE is not changed. Metadata and all query positions are stable through this invocation.
 * The capacity query's resident_read=true includes the temporary I32 position remap.
 *
 * In masked form, every row's valid columns are the prefix [0,valid_columns[b]); positions in that
 * prefix are sequential and address populated causal histories. Each nonempty row repeats its
 * final valid position through the invalid tail; an empty row uses zero positions. Other
 * invalid-tail inputs contain safe dummy values. A1 does not modify cache for invalid columns and
 * writes exact BF16 zero to their output. The caller guarantees that the maximum final valid
 * position plus one over nonempty rows lies in the declared execution envelope. The envelope is a
 * host launch-resource promise over that batch maximum; it does not alter any row's causal mask.
 *
 * q/k/v/positions/valid_columns/kv_table_rows/out, every cache plane/table, and live workspace
 * suballocations are pairwise non-overlapping. The Op overwrites every addressed cache row but
 * owns no persistent frontier, allocation, request identity, or commit authority.
 */
void gqa_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
                   const Tensor& valid_columns, const Tensor& kv_table_rows, float scale,
                   PagedKVBatchLayerView cache, GqaExecutionEnvelope envelope,
                   WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

// A1 followed by an elementwise sigmoid gate. Gate has the same BF16 shape and
// layout as q. Attention is rounded to BF16 before the FP32 multiply, and the
// gated output is rounded to BF16 again. Invalid columns remain zero.
// An optional GPU I32 scalar limits the returned attention to that column.
// All licensed K/V still append and all other output columns are zero.
// This optional route covers SM70 TP4 masked B1 W5 with long INT8-G64 KV.
void gqa_attention_gated(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& gate,
                         const Tensor& positions, const Tensor& valid_columns,
                         const Tensor& kv_table_rows, float scale, PagedKVBatchLayerView cache,
                         GqaExecutionEnvelope envelope, WorkspaceArena& workspace, Tensor& out,
                         cudaStream_t stream, const Tensor* selected_column = nullptr);

/**
 * A2: perform only the cache-write part of A1. k/v are contiguous BF16 `[256,4|2,T]` (a 2-head
 * pool is the tp2 head-local pool as well as the `16|2` geometry's; the append reads only the
 * KV-head count, so the two are the same operation), positions is
 * contiguous sequential I32 [T], and every addressed code and INT8 scale is overwritten. It reads
 * no unrelated cache row, receives no execution envelope, and owns no persistent frontier.
 */
void gqa_kv_append(const Tensor& k, const Tensor& v, const Tensor& positions,
                   PagedKVLayerView cache, cudaStream_t stream);

/**
 * A3: compute causal attention from an already populated cache without accepting new K/V or
 * mutating any cache plane. q/out are contiguous BF16 `[256,24|16|12,T]`, positions is contiguous
 * sequential I32 [T], and the mathematical formula and execution-envelope contract are identical
 * to A1. Caller workspace is reported by gqa_attention_workspace_capacity_bytes().
 */
void gqa_attention_cached(const Tensor& q, const Tensor& positions, float scale,
                          const PagedKVLayerView& cache, GqaExecutionEnvelope envelope,
                          WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

// Native grouped sparse attention. q/out BF16 [256,H,T], positions I32 [T],
// selected I32 [2051,T]. At each query, softmax includes precisely the nonnegative
// selected logical positions <= positions[t] with resident pages. Negative entries are padding. The
// caller supplies unique indices. An empty selection produces zero. K/V are read
// from the original paged BF16 or INT8-G64 cache, without a compact requantized
// copy. No cache write or frontier update occurs. Registered head-local H|KV
// geometries are 16|2, 8|1 and 4|1. A RAM-KV view with INT8-G64 uses the
// original block table to exclude nonresident pages and preserves logical
// positions. The compact read maps do not participate in the lookup.
// The independent oracle uses represented BF16 Q and decoded
// original cache values, stable FP64 softmax and FP64 PV. Scratch is caller-owned
// and graph-stable; arithmetic partitioning is private to the implementation.
// FP16 Q/output additionally admit the SM70 native profile with original INT8 KV.
// Its private grouped Page4 instruction images round decoded K/V and softmax
// probabilities to FP16, with FP32 QK/PV and exact per-query selection masks.
// The H4 route retains raw FP32 QK in caller scratch between its global-maximum
// and PV passes. This avoids recomputing QK with the same fixed page buckets.
// Published output is still compared with the original represented-input oracle.
[[nodiscard]] std::size_t gqa_attention_selected_workspace_bytes(int heads, int tokens);
void gqa_attention_selected(const Tensor& q, const Tensor& positions,
                            const Tensor& selected, float scale,
                            const PagedKVLayerView& cache, WorkspaceArena& workspace,
                            Tensor& out, cudaStream_t stream);

// Fused group selection and Page4 attention for SM70 H4/KV1 FP16 with
// original Q8 group-64 KV and one to eight consecutive query positions.
// scores is the FP32 [G,T] positive multihead score image with G <= 2048
// and positions in [0,4*G+2]. An empty score view admits positions through
// 2050, where every complete group fits in the 512-group selection.
// Selection ties, the causal tail, and the attention arithmetic match the
// grouped form of gqa_attention_selected.
// If gate is present, it is FP16 [256,4,T]. Apply its sigmoid to the rounded
// FP16 attention output and round once more, as in the standalone sigmoid Op.
inline constexpr int kGqaShortScoreMaximumGroups = 2048;
inline constexpr int kGqaSelectedCompleteGroups = 512;
// Eight independent H4/T8 Q8-G64 requests, at most 1024 groups each.
// The score matrix is absent when every complete group fits the selector.
struct ShortScoreLane {
    Tensor query,positions,scores,gate,output;
    PagedKVLayerView cache;
};
// Eight T8 lanes with separate FP16 images of their Q8-G64 pages.
struct ShortDenseLane { Tensor query,positions,mirror,gate,output; };
void gqa_attention_dense_batch(const std::array<ShortDenseLane,8>& lanes,
                               WorkspaceArena& workspace,cudaStream_t stream);
void gqa_attention_short_batch(const std::array<ShortScoreLane,8>& lanes,
                               WorkspaceArena& workspace,cudaStream_t stream);

void gqa_attention_short_scores(const Tensor& q, const Tensor& positions,
                                const Tensor& scores, float scale,
                                const PagedKVLayerView& cache, WorkspaceArena& workspace,
                                Tensor& out, cudaStream_t stream,
                                const Tensor& gate = {});

// SM70 H8/KV1 FP16, T1..6 consecutive positions and the same score contract as
// short_scores. The block table must map every page visible to those queries.
// Directly build the grouped plan used by selected attention and preserve the
// H8 QK, PV and merge operands, logical buckets and rounding.
void gqa_attention_short_grouped_h8(const Tensor& q,const Tensor& positions,
    const Tensor& scores,float scale,const PagedKVLayerView& cache,
    WorkspaceArena& workspace,Tensor& out,cudaStream_t stream);

// Exact grouped selection followed by SM70 Page4 attention with H4/KV1 FP16 and
// complete INT8 group-64 KV. Scores are contiguous FP32 [G,T] with up to 262144
// complete groups and G > kGqaShortScoreMaximumGroups. Positions are consecutive
// I32 [T] within the complete page table and at most 4*G+2. The selected set
// contains the top 512 visible complete groups, ordered by score then lower
// original group ID, and all tokens in the incomplete causal tail. Values
// above each query's visible complete groups are never read. Live scores are
// nonnegative, with signed zeros tied. Attention arithmetic uses the same Page4
// bucket mapping and represented K/V and softmax boundaries as selected GQA.
// The workspace helper takes upper bounds on G*T and T across calls.
[[nodiscard]] std::size_t gqa_attention_long_scores_workspace_bytes(int index_elements, int query_rows);
void gqa_attention_long_scores(const Tensor& q, const Tensor& positions, const Tensor& scores,
                               float scale, const PagedKVLayerView& cache, WorkspaceArena& workspace,
                               Tensor& out, cudaStream_t stream);

// Wide H4 prefill splits the long-score selection by query row, then
// gathers I32 [512,T] complete-group IDs before the local Q/KV attention.
// The selector uses the same score and workspace contract as long_scores.
// It emits ascending IDs with zero padding for rows with <512 complete
// groups. The consumer reconstructs each causal tail from positions.
// For 1..512 groups and T>=64 the consumer takes no IDs and includes
// every visible group. It uses gqa_attention_selected_workspace_bytes(4,T).
void gqa_prefill_select_quads(const Tensor& scores, const Tensor& positions, Tensor& quads,
                              WorkspaceArena& workspace, cudaStream_t stream);
void gqa_attention_prefill_quads(const Tensor& q, const Tensor& positions, const Tensor& quads,
                                 int groups, float scale, const PagedKVLayerView& cache,
                                 WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

// SM70 H4/KV1, T1..8 with the same represented inputs as long-score GQA.
// Uses a shared selected-page union, online FP32 split statistics and
// FP32 PV numerators. Its FP16 result may differ from ordinary Page4.
// Refresh publishes the first query's selected complete groups in an
// I32 [513] device tensor. Reuse keeps those groups and appends every
// causal group since the refresh frontier, with per-query tail masks.
// The saved frontier must precede or equal the first query and the
// retained and new groups must fit 4120 plan entries. Reuse ignores scores.
// The caller owns retained state, stream ordering and the refresh cadence.
enum class LongHeadLocalSelection { Fresh, Refresh, Reuse };
// Shared40 retains the selected-page union used by native MTP. PerQuery16
// gives each query a separate plan and fixed reduction order, independently
// of verifier width. PerQuery16 admits Fresh only and retains no shortlist.
// MtpQueryUnion40 selects a common max-query first-row Top512 on Refresh,
// appends causal tails, and retains that plan across the caller-owned round.
// It is the frozen MTP numerical profile, not per-query native QSA.
enum class LongHeadLocalProfile { Shared40, PerQuery16, MtpQueryUnion40 };
inline constexpr int kGqaLongHeadLocalRetainedWords = kGqaSelectedCompleteGroups + 1;
[[nodiscard]] std::size_t gqa_attention_long_head_local_workspace_bytes(int index_elements, int query_rows,
    LongHeadLocalProfile profile = LongHeadLocalProfile::Shared40);
void gqa_attention_long_head_local(const Tensor& q, const Tensor& positions, const Tensor& scores,
    float scale, const PagedKVLayerView& cache, WorkspaceArena& workspace, Tensor& out, cudaStream_t stream,
    LongHeadLocalSelection selection = LongHeadLocalSelection::Fresh, Tensor retained = {},
    LongHeadLocalProfile profile = LongHeadLocalProfile::Shared40, const Tensor& gate = {});

// Same short geometry and arithmetic using every causally visible key.
// The image stores the exact FP16 dequantization of the original Q8 cache
// as [256,2560,2], with the key plane first. Dense query positions are
// consecutive and end below kGqaShortDensePositionLimit.
inline constexpr int kGqaShortDensePositionLimit = 2560;
void copy_short_dense_kv_image(const PagedKVLayerView& cache, const Tensor& positions,
                               const Tensor& image, cudaStream_t stream);
void gqa_attention_short_dense(const Tensor& q, const Tensor& positions, float scale,
                               const PagedKVLayerView& cache, const Tensor& image,
                               WorkspaceArena& workspace, Tensor& out, cudaStream_t stream,
                               const Tensor& gate = {});

// H4/H8 profiles consume the same full-history FP16 KV mirror and apply the
// optional gate after the attended result is rounded to FP16.
enum class ShortDensePartials { NormalizedFp16, NumeratorFp32 };
std::size_t gqa_attention_short_dense_head_local_workspace_bytes(ShortDensePartials partials);
void gqa_attention_short_dense_head_local(const Tensor& q, const Tensor& positions, float scale,
    const PagedKVLayerView& cache, const Tensor& image, WorkspaceArena& workspace,
    Tensor& out, cudaStream_t stream, const Tensor& gate = {},
    ShortDensePartials partials = ShortDensePartials::NormalizedFp16);

} // namespace ninfer::ops
