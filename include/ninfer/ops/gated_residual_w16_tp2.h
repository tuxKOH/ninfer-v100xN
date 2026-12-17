#pragma once

#include "ninfer/ops/gated_residual_w16.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

struct GatedResidualW16Tp2Scratch {
    static constexpr int tiles                = 64;
    static constexpr int packet_bytes         = 16;
    static constexpr int pages                = 4;
    static constexpr int rows                 = kGatedResidualW16MaxRows;
    static constexpr int down_packets         = rows * tiles * 8 * 4;
    static constexpr std::size_t square_bytes = rows * tiles * 4 * sizeof(float);
    static constexpr std::size_t partial_bytes =
        2 * (down_packets * packet_bytes * 2 + rows * tiles * 4 * sizeof(float));
    static constexpr std::size_t state_bytes  = 2 * sizeof(unsigned);
    static constexpr std::size_t branch_bytes = pages * tiles * rows * 4 * packet_bytes;
    static constexpr std::size_t latent_bytes = pages * (rows * 32 + 4) * packet_bytes;
    static constexpr std::size_t mixed_bytes  = pages * tiles * rows * 2 * packet_bytes;

    DeviceSpan squares, partials, state, branch_packets, latent_packets, mixed_packets;
};

template <class Arena>
GatedResidualW16Tp2Scratch allocate_gated_residual_w16_tp2_scratch(Arena& arena) {
    using Scratch = GatedResidualW16Tp2Scratch;
    return {arena.alloc_bytes(Scratch::square_bytes), arena.alloc_bytes(Scratch::partial_bytes),
            arena.alloc_bytes(Scratch::state_bytes),  arena.alloc_bytes(Scratch::branch_bytes),
            arena.alloc_bytes(Scratch::latent_bytes), arena.alloc_bytes(Scratch::mixed_bytes)};
}

// Qualify a previously enabled direct SM70 peer pair. Every rank must admit all
// 64 resident CTAs because the grid and peer barriers execute inside one kernel.
void require_gated_residual_w16_tp2(const ExecutionContext& execution);
void reset_gated_residual_w16_tp2_packets(const GatedResidualW16Tp2Scratch& scratch,
                                          cudaStream_t stream);

struct GatedResidualW16Tp2Batch {
    // Both ranks hold replicated FP16 norm [8192]. Rank r holds the two
    // adjacent artifact weight shards 2*r and 2*r+1: FP16 down/up [524288,2]
    // and injection [8192,2]. The projection fields are unused by this Op.
    const GatedResidualW16Weights* weights    = nullptr;
    const GatedResidualW16Tp2Scratch* scratch = nullptr;
    Tensor branch, residual, mixed, previous_injection, next_injection;
};

// SM70 TP2 implementation of the W16 residual transition and stream mix for
// T1..8. Each rank supplies its materialized FP16 [2048,T] branch contribution.
// Their sum is rounded once to finite FP16 before the explicit FP16 multiply
// and residual add. An absent branch on both ranks leaves the residual intact.
// RMS covers all 2048 channels of each completed residual stream. Its
// normalized operands round to FP16 before the down/injection contractions;
// their private partials remain FP32 until the complete contraction. The
// complete down/injection outputs round to FP16 before their activations.
// Each physical rank owns
// 128 latent coordinates and 16 columns out of each 32-channel mixed tile.
// Both ranks receive complete FP16 residual [8192,T], mixed [2048,T], and raw
// next injection [4,T]. Previous injection [4,T] may alias the next output.
// Views are contiguous and otherwise disjoint. Caller-owned scratch belongs
// to one serialized NVLink stream pair and persists across Graph replays.
void gated_residual_mix_w16_tp2(const std::array<GatedResidualW16Tp2Batch, 2>& ranks,
                                bool input_is_multiplier, float epsilon,
                                const ExecutionContext& execution);

} // namespace ninfer::ops
