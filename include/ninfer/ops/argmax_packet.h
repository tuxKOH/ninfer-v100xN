#pragma once

#include "core/device.h"
#include "core/tensor.h"
#include <span>

namespace ninfer::ops {
class PeerEvents;

// Exact TP2 value/lower concatenated row argmax, with remapping performed
// after selection. Values have shape FP32 [1,T] and non-NaN values. Indices
// are local I32 [1,T] in [0,shard_rows). The I32 output has shape [T], T=1..6.
// Caller-owned I64 [6,2,2] mailboxes start with all-one bits and I32 [1]
// epochs start at zero. They remain private to the two serialized streams
// across calls and captures. The optional immutable map has 2*shard_rows
// elements and is directly readable by both qualified SM70 devices.
// With shard_rows==0, indices are global token IDs, lower IDs win ties, and
// id_map must be null.
void argmax_packet_tp2(std::span<const Tensor> values,std::span<const Tensor> indices,
    std::span<const Tensor> output,std::span<const Tensor> mailboxes,std::span<const Tensor> epochs,
    int shard_rows,const ExecutionContext& execution,const PeerEvents& qualified,
    const int* id_map=nullptr);

// Exact four-rank value/lower-global-row argmax, then optional I32 id_map.
// Inputs per rank are FP32 [1,T], I32 [1,T]; output is I32 [T], T=1..8.
// Each caller-owned I64 [8,4,2] mailbox starts with all-one bits and each
// I32 [1] epoch starts at zero, before any call. Their lifetime is the whole
// serialized stream domain, independent of Graph capture/replay and request
// boundaries. All directed P2P links must already be qualified by PeerEvents.
// Two epochs and consumed empty markers protect repeated calls with changing
// T. Every rank publishes copied operands, reads only its own incoming slots,
// and writes its own output; original source lifetime is local-stream ordered.
// No host event edges, allocation, rounding, or host synchronization occurs.
// The caller keeps id_map immutable and accessible from all four devices.
// shard_rows==0 means input indices already name global token IDs; their
// represented values and lower global IDs determine the winner directly.
// id_map is null in that global-index form.
void argmax_packet_tp4(std::span<const Tensor> values,std::span<const Tensor> indices,
    std::span<const Tensor> output,std::span<const Tensor> mailboxes,std::span<const Tensor> epochs,
    int shard_rows,const ExecutionContext& execution,const PeerEvents& qualified,
    const int* id_map=nullptr);

struct Mtp4WidthPublication {
    unsigned* device_epoch;
    unsigned* mapped_word;
};

// Select a single proposal from BF16 [rows] logits on each of four ranks.
// Local ties favor the lower row. Peer ties favor the lower mapped token ID.
// The immutable rank-0 I32 map holds four consecutive shards of rows
// nonnegative token IDs and is readable by every rank. Output is I32 [1]
// per rank. Use the argmax mailbox and epoch domain above.
// Rank 0 advances the request-local device epoch and release-stores
// (epoch << 1) | selects_T5 to the naturally aligned mapped host word.
// A finite winner-to-runner-up gap <= margin_threshold selects T4.
// The caller initializes both publication words to zero before the request
// and waits for all prior uses before resetting or destroying them.
void mtp4_proposal_width_tp4(std::span<const Tensor> logits, const Tensor& mapped,
    std::span<const Tensor> output, std::span<const Tensor> mailboxes,
    std::span<const Tensor> epochs, float margin_threshold, Mtp4WidthPublication publication,
    const ExecutionContext& execution, const PeerEvents& qualified);
// Score one proposal shard using its committed history and rank-local map.
// Every rank then receives the same global proposal ID. Supplying publication
// additionally computes the margin between the best two BF16 scores.
struct ProposalRerankShard {
    Tensor history, frequency, frontier, query, valid_rows, local_map;
};

void fused_rerank_proposal_tp4(std::span<const Tensor> logits, const Tensor& mapped,
    std::span<const ProposalRerankShard> rerank, float strength,
    std::span<const Tensor> output, std::span<const Tensor> mailboxes,
    std::span<const Tensor> epochs, float margin_threshold, Mtp4WidthPublication publication,
    const ExecutionContext& execution, const PeerEvents& qualified);

}
