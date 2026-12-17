#pragma once

#include "ninfer/ops/allreduce.h"

namespace ninfer::ops {
// One private stream domain per Program/rank. Tags are raw unsigned 64-bit
// words in I64 [13] storage: ready[4], reduced[4], gathered[4], local epoch.
// Completion is I32 [2]. Initialize both to zero after joining all streams;
// every subsequent call retains them, including independent Graph replay.
struct DeviceCollective4Sync {Tensor tags,completion;};

// Qualified SM70 TP4. Same global-rank sum as allreduce_sum: BF16 uses FP32
// accumulation; FP16 uses FP64 with direct FP16 rounding. N is divisible by 32.
// Each rank supplies disjoint local
// staging of at least N/4 elements. Source and staging reuse is ordered on all
// four streams before return; no host allocation, events, or reads occur.
void device_allreduce_sum4(std::span<const Tensor> buffers,std::span<const Tensor> staging,
    std::span<const DeviceCollective4Sync> sync,const ExecutionContext& execution,
    const PeerEvents& qualified);

// The same global-rank sum, returned only for each rank's consecutive rows.
// Inputs are four equal [channels,rows] matrices; outputs have that channel
// count and four positive row counts covering rows in rank order. Channels
// are divisible by eight. Inputs remain unchanged; source/output lifetimes
// retire on every stream before return. Sum precision/rounding is identical
// to device_allreduce_sum4, including ragged row partitions.
void device_reduce_scatter_rows4(std::span<const Tensor> inputs,std::span<const Tensor> output,
    std::span<const DeviceCollective4Sync> sync,const ExecutionContext& execution,
    const PeerEvents& qualified);

// Same exact relocation as allgather_rows, for BF16/FP16/I32 rows divisible by
// eight bytes. The four positive row counts may differ. Sources and outputs
// are disjoint; tags protect repeated calls using the same source allocations.
// Each shard can transfer when its own source is ready; completion on every
// rank still retires all readers before a source or destination is reused.
// An explicit stream list borrows one stream from each rank in domain order.
// Concurrent stream domains must use separate sync storage.
void device_allgather_rows4(std::span<const Tensor> destination,std::span<const Tensor> parts,
    std::span<const DeviceCollective4Sync> sync,const ExecutionContext& execution,
    const PeerEvents& qualified,std::span<const cudaStream_t> streams={});
}
