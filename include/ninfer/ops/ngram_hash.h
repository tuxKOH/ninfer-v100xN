#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>

namespace ninfer {
struct Tensor;
namespace ops {

// Published bigram/trigram hash tables: eight heads of each order. Multipliers,
// moduli and offsets are original I64 checkpoint values, without regeneration.
struct NgramHashTables {
    std::array<std::int64_t, 3> multipliers;
    std::array<std::int64_t, 16> vocabulary_sizes;
    std::array<std::int64_t, 16> offsets;
};

// tokens: contiguous I32 [T], history: I32 [2] in chronological order, rows:
// I64 [16,T]. T is positive. Token IDs are in [0,248320); eos is in that domain.
// A sequence begins with two EOS IDs. An EOS resets history for subsequent
// tokens; the EOS token itself still sees the preceding segment.
//
// For head h, n=2+h/8. With t0 the current ID and tj the j-th predecessor
// (EOS beyond the previous segment), rows[h,t] = offset[h] +
//   ((t0*m0 XOR ... XOR t(n-1)*m(n-1)) % vocabulary_size[h]).
// Products and XOR are exact unsigned 64-bit operations; registered multipliers
// ensure every token product fits signed I64. This Op does not modify history or
// commit a speculative frontier. The caller selects its represented history.
// Inputs, tables and outputs do not alias; no allocation or workspace is needed.
void ngram_hash_rows(const Tensor& tokens, const Tensor& history,
                     const NgramHashTables& tables, std::int32_t eos,
                     Tensor& rows, cudaStream_t stream);

// Exact last-two I32 token IDs after accepting tokens[:accepted]. Device I32
// scalar accepted is in [0,T]. History [2] is updated in place and is disjoint
// from tokens [T]. An EOS remains an original token ID; hash_rows owns its segment
// interpretation. Unaccepted proposal IDs never enter the committed history.
void ngram_history(const Tensor& tokens,const Tensor& accepted,
                    Tensor& history,cudaStream_t stream);

} // namespace ops
} // namespace ninfer
