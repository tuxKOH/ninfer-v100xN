#include "ninfer/ops/proposal_argmax.h"

#include "ninfer/ops/argmax.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/linear_dispatch.h"
#include "ops/proposal_argmax/launch.h"

#include <optional>
#include <stdexcept>

namespace ninfer::ops {

void proposal_argmax(const Tensor& x, const Weight& w, Tensor& scratch, Tensor& scores,
                     Tensor& indices, WorkspaceArena& workspace, std::int32_t valid_rows,
                     int device_sm, cudaStream_t stream) {
    validate_linear_semantics(x, w, scratch, LinearPolicy::A16Only);
    const auto output_ok = [&](const Tensor& t, DType dtype) {
        return t.dtype == dtype && t.data && t.is_contiguous() && t.ne[0] == x.ne[1] &&
               t.ne[1] == 1 && t.ne[2] == 1 && t.ne[3] == 1;
    };
    if (!output_ok(scores, DType::FP32) || !output_ok(indices, DType::I32) ||
        valid_rows <= 0 || valid_rows > w.n) {
        throw std::invalid_argument("proposal_argmax: invalid score/index output");
    }
#ifdef NINFER_VOLTA_BUILD
    if (device_sm == 70 && w.qtype == QType::Q4G64_F16S &&
        (w.n == 32768 || w.n == 65536) && w.k == 5120 &&
        w.padded_shape[1] == 5120 && x.ne[1] == 1 && valid_rows == w.n) {
        detail::proposal_q4_sm70_launch(x, w, scratch, scores, indices, stream);
        return;
    }
#endif
    linear(x, w, scratch, LinearPolicy::A16Only, workspace, stream);
    argmax_with_value(scratch, scores, indices, valid_rows, stream);
}

bool try_proposal_argmax_tp4_packet(std::span<const Tensor> input,
    std::span<const Weight> heads, std::span<const std::int32_t* const> id_maps,
    std::span<const Tensor> tokens, std::span<WorkspaceArena* const> workspace,
    const ExecutionContext& ec, const PeerEvents& events) {
#ifdef NINFER_VOLTA_BUILD
    constexpr int Width = 5120;
    const int ranks = ec.device_count;
    if ((ranks != 4 && ranks != 2) || events.ranks() != ranks ||
        events.tp4_winner_mailboxes(0) == nullptr) return false;
    const auto width = static_cast<std::size_t>(ranks);
    if (input.size() != width || heads.size() != width || id_maps.size() != width ||
        tokens.size() != width || workspace.size() != width) {
        throw std::invalid_argument("TP2/TP4 proposal packet requires one view per rank");
    }
    const int rows = heads[0].n;
    if (ranks == 4 && rows != 32768) return false;
    if (ranks == 2 && (rows <= 0 || (rows % 32) != 0)) return false;
    std::array<void*, 4> votes{};
    for (int rank = 0; rank < ranks; ++rank) {
        const auto& weight = heads[rank];
        if (ec.dev[rank]->sm() != 70 || weight.n != rows || weight.k != Width ||
            weight.padded_shape[1] != Width || weight.qtype != QType::Q4G64_F16S ||
            weight.layout != QuantLayout::VoltaQpnPrepacked || input[rank].ne[1] != 1) return false;
        votes[rank] = events.tp4_winner_mailboxes(rank);
        const auto& result = tokens[rank];
        if (!votes[rank] || !id_maps[rank] || !workspace[rank] || !result.data ||
            result.dtype != DType::I32 || !result.is_contiguous() || result.numel() != 1) {
            throw std::invalid_argument("TP2/TP4 proposal packet has incomplete result storage");
        }
    }
    std::array<std::optional<WorkspaceArena::Scope>, 4> scopes;
    std::array<Tensor, 4> scratch;
    for (int rank = 0; rank < ranks; ++rank) {
        scopes[rank].emplace(workspace[rank]->scope());
        scratch[rank] = workspace[rank]->alloc(DType::BF16, {rows, 1});
        validate_linear_semantics(input[rank], heads[rank], scratch[rank], LinearPolicy::A16Only);
    }
    int previous = 0;
    CUDA_CHECK(cudaGetDevice(&previous));
    try {
        for (int rank = 0; rank < ranks; ++rank) {
            CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
            if (ranks == 4) {
                detail::proposal_q4_tp4_packet_sm70_launch(input[rank], heads[rank], scratch[rank],
                    tokens[rank], id_maps[rank], votes, rank, ec.dev[rank]->stream);
            } else {
                const std::array<void*, 2> votes2{votes[0], votes[1]};
                detail::proposal_q4_tp2_packet_sm70_launch(input[rank], heads[rank], scratch[rank],
                    tokens[rank], id_maps[rank], votes2, rank, ec.dev[rank]->stream);
            }
        }
    } catch (...) {
        (void)cudaSetDevice(previous);
        throw;
    }
    CUDA_CHECK(cudaSetDevice(previous));
    return true;
#else
    (void)input;
    (void)heads;
    (void)id_maps;
    (void)tokens;
    (void)workspace;
    (void)ec;
    (void)events;
    return false;
#endif
}

} // namespace ninfer::ops
