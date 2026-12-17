#pragma once

#include "core/tensor.h"

#include <cuda_runtime_api.h>

namespace ninfer::ops {

inline constexpr int kCausalProposalMaxHistory = 4096;

// Append the contiguous I32 committed IDs at the device I32 frontier and
// increment their counts in a caller-owned I32 vocabulary histogram. Entries
// beyond the history capacity are ignored. Every input ID is in the histogram
// domain and the appended segment does not overlap the existing prefix.
void append_causal_proposal_history(const Tensor& committed_ids, const Tensor& frontier,
                                    Tensor& history, Tensor& frequency, cudaStream_t stream);

// Drop the first `drop` IDs from `valid` committed history entries, shift the
// remaining entries to zero, and subtract exactly the dropped IDs from the
// vocabulary histogram. The unoccupied history suffix remains unchanged.
// Caller owns valid/drop and advances its logical base by drop after enqueue.
void trim_causal_proposal_history(Tensor& history,Tensor& frequency,int valid,int drop,cudaStream_t stream);

// Rerank one BF16 proposal score vector in place by original vocabulary ID.
// History and frequency describe the exact committed prefix before frontier.
// query_ids starts with the current anchor and may include preceding tentative
// proposals. The anchor is included once in the source history and histogram.
// Tentative proposals participate only in the query. A match of n tokens
// preceding an occurrence of the candidate contributes 2^(n-2) for 2 <= n <= 8.
// Add strength*log1p(weight/sqrt(1+frequency)) in FP32 and round once to BF16.
// The first valid_rows I32 row_ids are strictly increasing. An empty
// valid_rows Tensor selects the entire row_ids vector. The history, query,
// histogram, and row IDs are contiguous and do not alias the scores.
// All IDs are in the histogram domain. Frontiers at or past capacity, empty
// matches and nonfinite scores leave the corresponding scores untouched.
void rerank_causal_proposals(const Tensor& history, const Tensor& frequency, const Tensor& frontier,
                             const Tensor& query_ids, const Tensor& row_ids, const Tensor& valid_rows,
                             float strength, Tensor& scores, cudaStream_t stream);

} // namespace ninfer::ops
