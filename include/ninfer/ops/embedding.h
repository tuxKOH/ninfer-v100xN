#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

/**
 * Gathers one embedding row per token:
 *
 *   ideal[d,t] = dequantize(table)[ids[t],d].
 *
 * `ids` is contiguous I32 [T], `out` is contiguous BF16 [D,T], and every id is in
 * [0,vocab). `table` has logical shape [vocab,D] and is contiguous BF16_CTRL, GGML_K
 * `ggml-k256-v1`, Q6G64_F16S RowSplit, W8G32_F16S RowSplit, or FP8_E4M3FN_ROW_BF16S RowScale.
 * Dense BF16 values are copied
 * bit-exactly. For quantized tables, the oracle independently decodes each code and multiplies it
 * by the exact stored scale in FP64; the BF16 output is promoted and compared directly with that
 * ideal. Final output storage rounding belongs to the quantized embedding criterion, not the
 * oracle. The registered domains are Q6 `[248320,5120]`, W8 `[248320,2048]` or
 * `[248320,5120]`, and FP8 `[248320,5120]`. Q6/W8 scales are FP16; FP8 has one BF16 multiplier per
 * row and requires 4-byte-aligned output storage. `out` must not overlap `ids` or any table plane.
 * There is no workspace or persistent state side effect. GGML_K preserves the source Q4_K/Q6_K
 * rows and decodes their embedded scales directly.
 */
void embedding(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t stream);

// Gather original BF16 rows and round each to FP16 once. Replicate the
// same [2048] row into four contiguous streams of out [2048,4,T].
void embedding_four_streams(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t stream);

// Four-stream lookup with per-position overrides from a compact BF16 [2048,V]
// media table. media_rows is I32 [P] with -1 for a text token and a valid
// compact row otherwise. Positions at or beyond prompt_extent[0] use the
// vocabulary table. Output is BF16 or FP16 [2048,4,T].
void embedding_four_streams(const Tensor& ids, const Weight& table, const Tensor& logical_positions,
                            const Tensor& prompt_extent, const Tensor& media_rows,
                            const Tensor& media_embeddings, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
