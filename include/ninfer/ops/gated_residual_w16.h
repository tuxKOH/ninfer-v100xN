#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <array>
#include <cuda_runtime_api.h>

namespace ninfer { struct ExecutionContext; }
namespace ninfer::ops {

inline constexpr int kGatedResidualW16MaxRows = 8;

// One immutable rank shard. Norm is a replicated FP16 vector [8192]. Down
// and up are the rank's contiguous FP16 Volta MMA tiles, each [524288].
// Injection is the rank's packed FP16 dot-product weights [8192]. The
// optional W8 projection uses packed U8 codes [2097152] and FP16 K128
// scales [16384]. See the checkpoint storage reference for these layouts.
struct GatedResidualW16Weights {
    Tensor norm, down, injection, up, projection_codes, projection_scales;
};

struct GatedResidualW16Scratch {
    DeviceSpan norm, partial, barrier, epoch, branch, latent, mixed;
};

template<class Arena>
GatedResidualW16Scratch allocate_gated_residual_w16_scratch(Arena& arena) {
    constexpr auto rows = kGatedResidualW16MaxRows;
    constexpr int rank_count = 4, column_tiles = 64, residual_streams = 4;
    constexpr int packet_pages = 4, packet_bytes = 16;
    return {arena.alloc_bytes(rows * column_tiles * residual_streams * sizeof(float)),
        arena.alloc_bytes(rows * (column_tiles + rank_count) * 64 * residual_streams * sizeof(float)),
        arena.alloc_bytes(5 * sizeof(unsigned)), arena.alloc_bytes(sizeof(unsigned)),
        arena.alloc_bytes(packet_pages * rank_count * column_tiles * 32 * packet_bytes),
        arena.alloc_bytes(packet_pages * 512 * packet_bytes),
        arena.alloc_bytes(packet_pages * rank_count * column_tiles * rows * packet_bytes)};
}

// Enter the serialized SM70 TP4 peer domain once before submitting kernels.
// The caller enables full-mesh peer access and keeps all ranks' streams live.
void require_gated_residual_w16_tp4(const ExecutionContext& execution);
void reset_gated_residual_w16_packets(const GatedResidualW16Scratch& scratch, cudaStream_t stream);

enum class GatedResidualW16Branch { RankLocal, W8Projection };

struct GatedResidualW16Batch {
    const GatedResidualW16Weights* weights = nullptr;
    const GatedResidualW16Scratch* scratch = nullptr;
    Tensor branch, residual, mixed, previous_injection, next_injection;
    Tensor instruction_image;
};

// For each token, sum the represented FP16 branch [2048,T] from all four
// ranks, round and saturate to FP16, and update each in-place FP16 residual
// stream [8192,T] by adding the FP16 product of that sum and its previous
// injection multiplier, then round the residual to finite FP16. RankLocal
// admits an absent branch (zero).
// W8Projection first forms each rank's branch from its FP16 [1024,T] input
// and groupwise W8 weights. Previous injection is FP16 [4,T], interpreted as
// 2*sigmoid(logit/4), rounded after division and sigmoid, or directly as a
// multiplier if requested. Down and injection contractions use a private
// locally normalized FP16 operand image and FP16 partials with a global RMS
// join. Round the down logit, divide by four, round, and apply SiLU to form
// the FP16 latent [256,T]. Round the up logit and sigmoid to FP16, multiply
// by the globally normalized FP16 stream, and average the four rounded
// products to FP16 mixed [2048,T]. Publish the next raw FP16 logits [4,T].
// At T4/T5/T7/T8, either mode can also scale mixed by 256 in FP16 and write each
// eight-value group in Volta K4 register-pair order to separate
// per-rank FP16 storage [2048,T].
// The W16 profile uses FP16 weights and internal Tensor Core operand images.
// All views are contiguous. Previous and next injection may alias. The
// serialized per-rank scratch is private to this stream domain and is reset
// only after prior submissions have retired. Graph replay preserves its epochs.
void gated_residual_mix_w16_tp4(const std::array<GatedResidualW16Batch,4>& ranks,
    GatedResidualW16Branch branch_kind,bool input_is_multiplier,float epsilon,
    const ExecutionContext& execution);

// Process eight independent T8 lanes in one resident grid per rank.
// All lanes have private residual, packet and barrier storage.
using GatedResidualW16Lanes=std::array<std::array<GatedResidualW16Batch,4>,8>;
void gated_residual_mix_w16_lanes(const GatedResidualW16Lanes& lanes,
    GatedResidualW16Branch branch_kind,bool input_is_multiplier,float epsilon,
    const ExecutionContext& execution);

// Apply the complete replicated FP16 branch [2048,T] with preceding raw W16
// injection logits [4,T] to the four FP16 residual streams [8192,T]. Use
// a rounded FP16 multiplier from 2*sigmoid(logit/4), a rounded FP16 branch
// product and a finite FP16 residual update.
void gated_residual_add_w16(const Tensor& branch,const Tensor& logits,const Tensor& residual,
    cudaStream_t stream);

} // namespace ninfer::ops
