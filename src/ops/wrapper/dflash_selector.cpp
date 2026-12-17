#include "ninfer/ops/dflash_selector.h"
#include "ops/common/split_launch.h"
#include "ops/launcher/dflash_selector.h"
#ifdef NINFER_VOLTA_BUILD
#include "ops/linear/fp8/fp8_launch.h"
#endif
#include <stdexcept>
#include <string>
namespace ninfer::ops {
void dflash2_select(const Tensor& logits, const Tensor& gate, const Tensor& predecessor,
                    const Tensor& successor, const Tensor& anchors, const Tensor& partial,
                    Tensor& topk, Tensor& out,
                    cudaStream_t stream) {
    const int V = logits.ne[0], K = logits.ne[1], B = logits.ne[2], R = gate.ne[0];
    if (logits.dtype != DType::BF16 || gate.dtype != DType::BF16 || predecessor.dtype != DType::BF16 ||
        successor.dtype != DType::BF16 || anchors.dtype != DType::I32 || out.dtype != DType::I32 ||
        V <= 0 || K <= 0 || B <= 0 || R <= 0 || predecessor.ne[0] != V || predecessor.ne[1] != R ||
        successor.ne[0] != V || successor.ne[1] != R || gate.ne[1] != K || gate.ne[2] != B ||
        logits.ne[2] != B || anchors.ne[0] != B ||
        partial.dtype != DType::I64 || partial.ne[0] != 16 ||
        partial.ne[1] != (V + kDFlashSelectorTile - 1) / kDFlashSelectorTile ||
        partial.ne[2] != K * B ||
        topk.dtype != DType::I32 || topk.ne[0] != 16 || topk.ne[1] != K ||
        topk.ne[2] != B || out.ne[0] != K || out.ne[1] != B)
        throw std::invalid_argument("dflash2_select: invalid tensor shape");
    if (!logits.is_contiguous() || !gate.is_contiguous() || !predecessor.is_contiguous() ||
        !successor.is_contiguous() || !anchors.is_contiguous() ||
        !partial.is_contiguous() || !topk.is_contiguous() || !out.is_contiguous())
        throw std::invalid_argument("dflash2_select: tensors must be contiguous");
    detail::dflash2_select_launch(logits, gate, predecessor, successor, anchors,
                                  partial, topk, out, stream);
}

void dflash2_local_topk(const Tensor& logits, Tensor& partial, Tensor& keys,
                        std::int32_t global_id_offset, cudaStream_t stream) {
    constexpr const char* op = "dflash2_local_topk";
    const int V = logits.ne[0], C = logits.ne[1];
    if (logits.dtype != DType::BF16 || partial.dtype != DType::I64 || keys.dtype != DType::I64 ||
        V <= 0 || C <= 0 || logits.ne[2] != 1 || logits.ne[3] != 1 || partial.ne[0] != 16 ||
        partial.ne[1] != (V + kDFlashSelectorTile - 1) / kDFlashSelectorTile || partial.ne[2] != C ||
        keys.ne[0] != 16 || keys.ne[1] != C || keys.ne[2] != 1 || keys.ne[3] != 1 ||
        global_id_offset < 0 || !logits.is_contiguous() || !partial.is_contiguous() ||
        !keys.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": invalid tensor shape");
    }
    detail::dflash2_local_topk_launch(logits, partial, keys, global_id_offset, stream);
}

void dflash2_local_topk_mapped(const Tensor& logits,const Tensor& ids,
                              Tensor& partial,Tensor& keys,cudaStream_t stream){
    const int rows=logits.ne[0],columns=logits.ne[1];
    if(logits.dtype!=DType::BF16 || partial.dtype!=DType::I64 || keys.dtype!=DType::I64 ||
       rows<1 || columns<1 || logits.ne[2]!=1 || logits.ne[3]!=1 ||
       partial.ne[0]!=kDFlashSelectorCandidates || partial.ne[1]!=(rows+kDFlashSelectorTile-1)/kDFlashSelectorTile ||
       partial.ne[2]!=columns || partial.ne[3]!=1 || keys.ne[0]!=kDFlashSelectorCandidates ||
       keys.ne[1]!=columns || keys.ne[2]!=1 || keys.ne[3]!=1 || ids.dtype!=DType::I32 ||
       ids.ne[0]!=rows || ids.ne[1]!=1 || ids.ne[2]!=1 || ids.ne[3]!=1 ||
       !logits.data || !partial.data || !keys.data || !ids.data || !logits.is_contiguous() ||
       !partial.is_contiguous() || !keys.is_contiguous() || !ids.is_contiguous())
        throw std::invalid_argument("dflash2_local_topk_mapped: invalid tensors");
    detail::dflash2_local_topk_mapped_launch(logits,ids,partial,keys,stream);
}

bool try_dflash2_fp8_local_topk_column_parallel(const Tensor& rank0_hidden,
                                                std::span<const Weight> heads,
                                                std::span<const Tensor> local_keys,
                                                std::span<WorkspaceArena* const> work,
                                                const ExecutionContext& ec,
                                                const PeerEvents& events) {
#ifdef NINFER_VOLTA_BUILD
    const int ranks = ec.device_count;
    if ((ranks != 2 && ranks != 4) || !events.direct_peer_access() ||
        heads.size() != static_cast<std::size_t>(ranks) ||
        local_keys.size() != static_cast<std::size_t>(ranks) ||
        work.size() != static_cast<std::size_t>(ranks)) {
        return false;
    }
    const int cols = rank0_hidden.ne[1];
    if (rank0_hidden.dtype != DType::BF16 || cols <= 0 || cols > 8 ||
        rank0_hidden.ne[2] != 1 || rank0_hidden.ne[3] != 1 || !rank0_hidden.is_contiguous()) {
        return false;
    }
    const int shard = heads[0].n;
    for (int rank = 0; rank < ranks; ++rank) {
        if (ec.dev[rank]->sm() != 70 || work[rank] == nullptr ||
            heads[rank].qtype != QType::FP8_E4M3FN_ROW_BF16S ||
            heads[rank].layout != QuantLayout::VoltaQpnPrepacked ||
            heads[rank].n != shard || heads[rank].k != rank0_hidden.ne[0] ||
            (heads[rank].k % 128) != 0 ||
            local_keys[rank].dtype != DType::I64 ||
            local_keys[rank].ne[0] != kDFlashSelectorCandidates ||
            local_keys[rank].ne[1] != cols || !local_keys[rank].is_contiguous()) {
            return false;
        }
    }
    detail::for_each_rank(ec, [&](int rank) {
        const cudaStream_t stream = ec.dev[rank]->stream;
        if (rank == 0) {
            CUDA_CHECK(cudaEventRecord(events.inputs_ready(0), stream));
        } else {
            CUDA_CHECK(cudaStreamWaitEvent(stream, events.inputs_ready(0), 0));
        }
        Tensor keys = local_keys[rank];
        detail::launch_fp8_prepacked_vocab_top16_sm70(
            rank0_hidden, heads[rank], keys, shard * rank, *work[rank], stream);
    });
    return true;
#else
    (void)rank0_hidden; (void)heads; (void)local_keys; (void)work; (void)ec; (void)events;
    return false;
#endif
}

void dflash2_select_sharded(const Tensor& keys, const Tensor& gate, const Tensor& predecessor,
                            const Tensor& successor, const Tensor& anchors, Tensor& global_keys,
                            Tensor& out, cudaStream_t stream, const DFlashSelectorSampling& sampling) {
    constexpr const char* op = "dflash2_select_sharded";
    const int C = gate.ne[1], B = gate.ne[2], R = gate.ne[0];
    if (keys.dtype != DType::I64 || gate.dtype != DType::BF16 || predecessor.dtype != DType::BF16 ||
        successor.dtype != DType::BF16 || anchors.dtype != DType::I32 ||
        global_keys.dtype != DType::I64 || out.dtype != DType::I32 || (keys.ne[0] != 2 * 16 && keys.ne[0] != 4 * 16) ||
        keys.ne[1] != C * B || keys.ne[2] != 1 || keys.ne[3] != 1 || gate.ne[1] != C ||
        gate.ne[2] != B || predecessor.ne[1] != R || successor.ne[1] != R ||
        predecessor.ne[0] != successor.ne[0] || anchors.ne[0] != B || global_keys.ne[0] != 16 ||
        global_keys.ne[1] != C * B || global_keys.ne[2] != 1 || global_keys.ne[3] != 1 ||
        out.ne[0] != C || out.ne[1] != B || !keys.is_contiguous() || !gate.is_contiguous() ||
        !predecessor.is_contiguous() || !successor.is_contiguous() || !anchors.is_contiguous() ||
        !global_keys.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": invalid tensor shape");
    }
    if (sampling.configs != nullptr) {
        const auto valid_support = [C, B](const Tensor& t, DType dtype) {
            return t.data && t.dtype == dtype && t.is_contiguous() &&
                   t.ne[0] == kDFlashSelectorCandidates && t.ne[1] == C &&
                   t.ne[2] == B && t.ne[3] == 1;
        };
        const auto& positions = sampling.positions;
        if (!valid_support(sampling.distribution.ids, DType::I32) ||
            !valid_support(sampling.distribution.probabilities, DType::FP32) ||
            !positions.data || positions.dtype != DType::I32 || !positions.is_contiguous() ||
            positions.numel() != B || sampling.token_domain < 1 ||
            sampling.token_domain > predecessor.ne[0]) {
            throw std::invalid_argument(std::string(op) + ": invalid proposal sampling");
        }
    }
    detail::dflash2_select_sharded_launch(keys, gate, predecessor, successor, anchors,
                                          global_keys, out, stream, sampling);
}
}
