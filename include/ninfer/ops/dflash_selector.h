#pragma once
#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/sampling.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <span>
namespace ninfer::ops {
inline constexpr std::int32_t kDFlashSelectorTile = 2048;
inline constexpr std::int32_t kDFlashSelectorCandidates = 16;

struct DFlashSelectorSampling {
    SparseDraftDistribution distribution;
    Tensor positions;
    const SamplingConfig* configs = nullptr;
    std::int32_t token_domain = 0;
};
// Greedy DFlash2 lattice walk. logits=[V,K,B], gate=[R,K,B], predecessor/successor=[V,R],
// anchors=[B], partial=[16,ceil(V/2048),K*B] I64, topk=[16,K,B] I32,
// output draft tokens=[K,B]. Scratch is caller-owned for graph address stability.
void dflash2_select(const Tensor& logits, const Tensor& gate, const Tensor& predecessor,
                    const Tensor& successor, const Tensor& anchors, const Tensor& partial,
                    Tensor& topk, Tensor& out,
                    cudaStream_t stream);

// Exact tensor-parallel proposal helpers. Local top-16 keys carry global token IDs and ordered
// FP32 representations of the BF16 logits; the rank-0 sharded selector merges two or four local
// lists before performing the lattice walk. Local logits=[Vshard,C], partial=
// [16,ceil(Vshard/2048),C], keys=[16,C]. A key's high 32 bits encode the ordered logit and its
// low 32 bits encode the complemented global ID (lower IDs win logit ties).
// The selector consumes gathered keys=[16*TP,K*B], gate=[R,K,B], codebooks=[V,R], anchors=[B],
// global_keys=[16,K*B], and output=[K,B]. All scratch is caller-owned and contiguous.
void dflash2_local_topk(const Tensor& logits, Tensor& partial, Tensor& keys,
                        std::int32_t global_id_offset, cudaStream_t stream);
// Exact mapped form: original_ids is contiguous device I32 [Vshard], one
// nonnegative original token ID per local row. Sorting keys carry those IDs
// before every local/tile merge, so ties retain lowest original-ID semantics.
void dflash2_local_topk_mapped(const Tensor& logits,const Tensor& original_ids,
                              Tensor& partial,Tensor& keys,cudaStream_t stream);
bool try_dflash2_fp8_local_topk_column_parallel(const Tensor& rank0_hidden,
                                                std::span<const Weight> heads,
                                                std::span<const Tensor> local_keys,
                                                std::span<WorkspaceArena* const> work,
                                                const ExecutionContext& ec,
                                                const PeerEvents& events);
void dflash2_select_sharded(const Tensor& keys, const Tensor& gate, const Tensor& predecessor,
                            const Tensor& successor, const Tensor& anchors, Tensor& global_keys,
                            Tensor& out, cudaStream_t stream,
                            const DFlashSelectorSampling& sampling = {});
}
