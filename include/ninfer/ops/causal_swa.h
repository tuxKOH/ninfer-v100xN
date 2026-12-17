#pragma once

#include "core/cyclic_kv_cache.h"

namespace ninfer::ops {

// Single-sequence Qwen4 DFlash2 attention on SM70. All views are contiguous.
// q/out are BF16 [128,16,T]. query_k/query_v are BF16 [128,2,T]. The one-lane
// context is BF16 [128,2048,2] as defined by CyclicKVCacheLayerView.
// committed_length is device I32 [1] and may change between Graph replays.
// The caller supplies committed positions [max(0,L-2048),L), with each at
// physical slot p mod 2048. Temporary K/V row t is at L+t. Query row t
// sees exactly [max(0,L+t-2047),L+t] with a fixed QK scale of 1/sqrt(128).
// T is 1..8 and L is nonnegative with L+T representable as I32.
// The caller owns disjoint output and workspace. All inputs are read-only.
void causal_swa(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                const Tensor& committed_length, const CyclicKVCacheLayerView& context,
                WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

[[nodiscard]] std::size_t causal_swa_workspace_bytes(int tokens);

} // namespace ninfer::ops
