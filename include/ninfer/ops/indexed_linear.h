#pragma once
#include "core/tensor.h"
#include <cuda_runtime.h>
namespace ninfer::ops {
// Bias-free original BF16 [2048,N] rows selected by I32 [R]. Input is
// BF16/FP16 [2048,T], T1..6; output is BF16 [R,T]. A nonnegative index
// selects a local original row; -1 is padding and produces -infinity.
// Public rows are unique and sorted before padding. The independent oracle
// evaluates each selected complete dot in FP64 from the represented inputs.
// All allocations are caller-owned/disjoint and stable across Graph replay.
void indexed_linear(const Tensor& input,const Weight& weight,const Tensor& rows,
                    Tensor& output,cudaStream_t stream);
}
