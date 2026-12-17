#pragma once

#include "core/tensor.h"

#include <cuda_runtime_api.h>

namespace ninfer::ops {

// Original 128 FP8 E4M3FN table shards, each [shard_rows,128] in C row order.
// pointers is device I64 [128] containing their device-accessible addresses;
// FP32 scalar multiplier [1], I64 rows [16,T] -> BF16 [2048,T]. Every row is in
// [0,128*shard_rows). Shards may be mapped host allocations accessible to this
// device; their owner keeps them alive until stream completion. Decode the
// original signed FP8 code and multiply by the
// original FP32 scalar; no row-scale inference or requantization is performed.
// All views are contiguous and disjoint. No state, allocation or workspace.
void lexical_embedding(const Tensor& pointers, int shard_rows, const Tensor& multiplier,
                       const Tensor& rows, Tensor& output, cudaStream_t stream);

// Normalized BF16 or FP16 key/query [2048,4,T], value [2048,T] -> [2048,4,T].
// Keys may also be a stream-major view of contiguous [2048,T,4] storage.
// For each stream s: a = sum_d(key[d,s]*query[d,s])/sqrt(2048),
// g = sigmoid(sign(a)*sqrt(max(abs(a),1e-6))), output[d,s] = g*value[d].
// This is the complete represented-input formula. Private reduction and
// intermediate precision are covered by the represented A16 numerical criterion.
void lexical_gate(const Tensor& key, const Tensor& query, const Tensor& value,
                  Tensor& output, cudaStream_t stream);

// BF16 normalized convolution input [8192,T], chronological history [8192,9],
// original BF16 depthwise weights [4,8192], BF16 gated value [8192,T].
// y[c,t] = gated[c,t] + SiLU(sum_{j=0..3} w[j,c]*x[c,t-9+3*j]),
// with negative t supplied by history. Stores BF16 [8192,T]. History is read
// only, including during speculative verification. Conv output rounding to BF16
// precedes the BF16 addition, matching the separately observable conv boundary.
void lexical_dilated_conv(const Tensor& input, const Tensor& history,
                          const Tensor& weights, const Tensor& gated,
                          Tensor& output, cudaStream_t stream);

// Select the last nine chronological columns of concat(history,input[:accepted])
// into BF16/FP16 [8192,9] history in place. accepted is device I32 [1] in [0,T].
// The transform is exact, including accepted=0 and T<9. No speculative suffix
// may enter the next committed state. The input and history are disjoint.
void lexical_conv_history(const Tensor& input, const Tensor& accepted,
                          Tensor& history, cudaStream_t stream);

} // namespace ninfer::ops
