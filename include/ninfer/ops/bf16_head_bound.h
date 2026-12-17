#pragma once
#include "core/tensor.h"
#include <cuda_runtime.h>

namespace ninfer::ops {
// TP4 rank-local vocabulary: original contiguous BF16 [2048,62080],
// FP16 [2048,T] inputs, T1..8. The offline bound index stores signed
// nibble codes in U8 [8,32,128,1940], FP16 [2,32,64,1940] scale/error
// factors and FP32 [2,62080] upward row norms. Inputs and index are immutable.
// Approximate products only bound candidate search. Every selected logit uses
// the original BF16 row with the qualified warp FP32 FMA/reduction profile,
// rounded to BF16. This differs from a complete FP64 contraction.
// Publish returns each rank's exact seed value in FP32 and its float bits in
// I32 [1,T]. The caller reduces those values across ranks before completion.
// Completion writes BF16 logits for all rows capable of tying/beating the
// threshold and -infinity for certified losers. It is a greedy-only view,
// not a full-logit API. No allocations, files or stream synchronization here.
void bf16_head_bound_publish(const Tensor& input,const Weight& original,
    const Tensor& codes,const Tensor& factors,const Tensor& row_norms,
    Tensor& activation,Tensor& metadata,Tensor& upper,Tensor& tile_winners,
    Tensor& seed_values,Tensor& seed_bits,Tensor& queue,cudaStream_t stream);
void bf16_head_bound_complete(const Tensor& input,const Weight& original,
    const Tensor& upper,const Tensor& threshold_bits,Tensor& queue,
    Tensor& logits,cudaStream_t stream);
}
