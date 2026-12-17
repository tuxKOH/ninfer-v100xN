#pragma once

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime_api.h>
#include <cstddef>
#include <array>

namespace ninfer {
namespace ops {

// Same-dtype BF16/FP16 query [128,4,T], compressed keys [128,G], FP32 score [G,T].
// score[g,t] = sum_h max(0, dot(query[:,h,t], keys[:,g])) / sqrt(128).
// Inputs are finite and contiguous; T,G are positive. The FP32 output is checked
// against the complete decoded-input FP64 formula, not another kernel.
// The SM70 FP16 profile reuses original key tiles in Tensor Core products;
// fixed per-token head rows keep query partitioning independent of call width.
void positive_multihead_scores(const Tensor& query, const Tensor& keys,
                               Tensor& scores, cudaStream_t stream);

// Eight private T8 FP16 score banks, each bounded by its own final position.
struct VisibleScoreLane {Tensor query,keys,positions,scores;};
void positive_multihead_visible_batch(const std::array<VisibleScoreLane,8>& lanes,cudaStream_t stream);

// SM70 FP16 form for grouped attention. Positions are consecutive device I32
// [T] within [0,4*G+2]. Write original FP32 score words through the last query's
// complete-group frontier on every row. Leave the remainder untouched.
// The consumer masks each query's causal frontier independently.
void positive_multihead_visible_scores(const Tensor& query, const Tensor& keys,
                                       const Tensor& positions, Tensor& scores, cudaStream_t stream);

// Frozen MTP query-union profile: FP16 query[128,4,T], keys[128,G],
// consecutive I32 positions[T], T1..8. Write score row0 as the maximum
// positive-head sum across T queries through positions[0]'s complete frontier.
// Other score words are untouched; caller appends causal groups separately.
void positive_multihead_common_max_scores(const Tensor& query,const Tensor& keys,
    const Tensor& positions,Tensor& scores,cudaStream_t stream);

// Raw BF16 indexer keys [128,T], chronological BF16 history [128,3] -> BF16
// [128,T]. Column t is the arithmetic mean of the four raw keys ending at t,
// using history for negative columns. FP32 accumulation, then BF16 storage is
// the model's explicit compression boundary. The history is read only.
void four_key_mean(const Tensor& keys, const Tensor& history,
                   Tensor& means, cudaStream_t stream);

// Exact append of already normalized/rotated BF16 [128,T] keys into compressed
// cache [128,G]. positions is sequential device I32 [T] in [0,4*G). Only columns
// ending a complete group (p%4==3) write cache[:,p/4]. Every other cache byte is
// untouched. The caller normalizes the represented means then rotates at p-3.
// Speculative writes past the committed group count remain invisible to causal
// selection and must be overwritten before a later reader can expose them.
void compressed_key_store(const Tensor& keys, const Tensor& positions,
                          Tensor& cache, cudaStream_t stream);

// Update each chronological last-three raw-key history in place after
// accepting keys[:accepted]. Keys and history are disjoint contiguous A16
// [128,T,L] and [128,3,L] with the same dtype. The shared device I32 scalar
// accepted is in [0,T]. Trailing rejected keys are never published.
void indexer_key_history(const Tensor& keys, const Tensor& accepted,
                         Tensor& history, cudaStream_t stream);

// Exact I32 [T] transform, group_start[t] = 4*floor(positions[t]/4).
// Positions are nonnegative; outputs are distinct and both views contiguous.
void four_key_group_positions(const Tensor& positions,Tensor& group_start,cudaStream_t stream);

// Short FP16 attention preparation for one to eight sequential tokens. Separate
// attention and index Q/K projections feed offset RMSNorm and R64 RoPE, with
// the same FP16 normalization and mean boundaries as the standalone Ops.
// The caller reuses one FP64 RoPE image across all heads and QSA layers
// consuming the same positions. The image stores two coefficients per pair
// for consecutive token positions and for their aligned four-token groups.
[[nodiscard]] constexpr std::size_t short_indexed_attention_rope_bytes(int tokens) {
    return static_cast<std::size_t>(tokens) * 2 * 32 * 2 * sizeof(double);
}
void stage_short_indexed_attention_positions(const Tensor& start, int offset, float theta,
                                             Tensor& positions, DeviceSpan rope,
                                             cudaStream_t stream);

// Stage consecutive logical positions and their interleaved R64 rotary controls.
// prompt_axes is token-major I32 [3, capacity]; prompt_extent is I32
// [prompt_tokens, generated_rope_delta]. Positions inside the prompt use its
// three axes. Later positions use the same logical-position-plus-delta on all
// axes. Grouped keys rotate at the first logical token of each four-token group.
// Write either two axis-major I32 [T,3] outputs or the fused short FP64 image.
void stage_multimodal_indexed_attention_positions(
    const Tensor& start, int offset, const Tensor& prompt_axes, const Tensor& prompt_extent,
    float theta, Tensor& positions, Tensor& rope_positions, Tensor& group_rope_positions,
    DeviceSpan short_rope, cudaStream_t stream);

// For sparse KV append only, omit query_gate, query, gate, index_query and
// next_history together to prepare committed history without query work.
struct ShortIndexedAttentionInput {
    Tensor query_gate;     // [512,H,T], H is 4 or 8, one query/gate pair per head
    Tensor key;            // [256,1,T]
    Tensor index;          // [640,T], four D128 queries (when requested) and a raw D128 key
    Tensor history;        // [128,3], preceding chronological raw index keys
    Tensor positions;      // [T], I32 in [0,4*G)
    DeviceSpan rope;        // staged by stage_short_indexed_attention_positions()
};
struct ShortIndexedAttentionNorms {
    Tensor query, key;             // BF16 [256] each
    Tensor index_query, index_key; // BF16 [128] each
};
struct ShortIndexedAttentionOutput {
    Tensor query, gate;    // FP16 [256,H,T], gate words copied verbatim
    Tensor key;            // FP16 [256,1,T]
    Tensor index_query;    // optional FP16 [128,4,T]
    Tensor index_records;  // FP16 [128,T], raw key words for acceptance
    Tensor index_cache;    // FP16 [128,G], only newly complete groups updated
    // Optional one-token proposal output. Shift input.history by one row and
    // append the raw key exactly. It may equal input.history or be disjoint.
    Tensor next_history;   // FP16 [128,3]
};
void prepare_short_indexed_attention(const ShortIndexedAttentionInput& input,
                                     const ShortIndexedAttentionNorms& norms,
                                     float eps,
                                     const ShortIndexedAttentionOutput& output,
                                     cudaStream_t stream);
// Also append the represented key and value to INT8-G64 paged KV. Positions
// are consecutive and their physical pages are already resident in the
// original logical block table. RAM-KV appends use those same positions.
// An optional [256,2560,2] FP16 image receives the decoded cache rows
// below the short-dense limit, with its key plane first. This image requires
// H4 and complete GPU KV.
void prepare_short_indexed_attention(const ShortIndexedAttentionInput& input,
                                     const ShortIndexedAttentionNorms& norms,
                                     float eps,
                                     const ShortIndexedAttentionOutput& output,
                                     const Tensor& value, const PagedKVLayerView& cache,
                                     cudaStream_t stream, const Tensor& dense_kv = {});

// Eight TP4 verifier lanes, each with H4 and T8. All use the same layer
// norms. Each owns its positions, history, KV pages and output banks.
// Sparse lanes produce index queries, dense lanes write the FP16 mirror.
// One launch uses a uniform mode and leaves accepted history unpublished.
struct ShortIndexedAttentionLane {
    ShortIndexedAttentionInput input;
    ShortIndexedAttentionOutput output;
    Tensor value;
    PagedKVLayerView cache;
    Tensor dense_kv;
};
void prepare_short_indexed_attention_batch(const std::array<ShortIndexedAttentionLane,8>& lanes,
                                           const ShortIndexedAttentionNorms& norms, float eps,
                                           cudaStream_t stream);

// Exact selection from represented FP32 scores [G,T] and I32 positions [T].
// At position p, only groups g < floor((p+1)/4) are eligible. Scores are finite
// and nonnegative, positions are in [0,4*G+2]. Return I32 indices [2051,T]:
// up to 512 highest-scoring groups, descending score, lower group index on ties,
// each expanded to its four chronological tokens. Unavailable slots contain -1.
// Slots 2048..2050 contain the current incomplete group's causally visible tokens,
// padded with -1. Complete history remains eligible; no resident-window policy.
// Inputs and output are disjoint. Caller-owned scratch has stable Graph addresses.
[[nodiscard]] std::size_t causal_group_topk_workspace_bytes(int groups, int tokens);
void causal_group_topk(const Tensor& scores, const Tensor& positions,
                       Tensor& indices, WorkspaceArena& workspace, cudaStream_t stream);

// Same selection over resident pages. logical_block_table is contiguous I32
// indexed by the original 64-token page. Each nonnegative entry names a live
// physical page. Out-of-range pages and negative entries are ineligible,
// including for the incomplete tail. Output indices stay in logical order
// within each selected group and use the same score and tie order as above.
void causal_group_topk(const Tensor& scores, const Tensor& positions,
                       const Tensor& logical_block_table, Tensor& indices,
                       WorkspaceArena& workspace, cudaStream_t stream);

// Rank original 64-token pages for RAM KV residency. queries is contiguous
// BF16/FP16 [128,4,L]. key_images is contiguous device I64 [L], containing
// addresses of same-dtype [128,G] compressed-key arrays with at least
// floor(committed_tokens/4) complete groups each. A page's score is the sum
// over layers of the maximum positive multihead score in that page. Include
// only complete groups below the exclusive committed frontier. A page with
// no complete group scores zero. Output is contiguous FP32 [ceil(T/64)].
void grouped_kv_page_scores(const Tensor& queries, const Tensor& key_images,
                            int committed_tokens, Tensor& scores, cudaStream_t stream);

} // namespace ops
} // namespace ninfer
