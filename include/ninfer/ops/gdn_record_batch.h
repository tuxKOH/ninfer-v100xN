#pragma once
#include "core/tensor.h"
#include <array>
#include <cuda_runtime_api.h>

namespace ninfer::ops {
struct GdnRecordLane {
    Tensor q,k,v,g,beta,states,initial,record,out,gate,norm;
};
using GdnRecordBatch=std::array<GdnRecordLane,8>;

struct GdnCommitLane {
    Tensor state_table,records,initial,base;
};
using GdnCommitBatch=std::array<GdnCommitLane,8>;

// Eight independent short FP16 verifier histories. Each lane has a device
// I64 table of disjoint FP32 state banks and FP32 [260,8,8,L] records.
// The caller supplies valid device I32 slots and counts [8] in 1..8.
// Write only base+count-1 per layer with the scalar replay's FP32 steps.
void gdn_commit_batch(const GdnCommitBatch&,const Tensor& counts,cudaStream_t);

// TP4 T8, FP16 readout with independent initial slots and FP32 replay records.
void gdn_record_norm_batch(const GdnRecordBatch&,float scale,const Tensor& gain,float eps,cudaStream_t);
}
