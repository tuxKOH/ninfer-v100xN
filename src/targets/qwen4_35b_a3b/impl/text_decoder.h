#pragma once

#include "ninfer/types.h"
#include "targets/qwen4_35b_a3b/impl/model_view.h"

#include <memory>
#include <array>
#include <algorithm>
#include <span>
#include <functional>
#include <string_view>
#include <vector>

namespace ninfer::ops { class PeerEvents; }

namespace ninfer::targets::qwen4_35b_a3b {

class PreparedPrompt;

struct DecoderMemory {
    std::size_t persistent=0,prepared=0,prefill_packets=0,workspace=0,ple_workspace=0,vision_workspace=0,kv=0,gdn=0;
    std::size_t ram_archive=0,external_features=0;
    std::array<std::size_t,4> companion_persistent{},companion_workspace{};
    DecoderMemory for_lanes(std::size_t count)const noexcept{
        auto all=*this;
        all.persistent*=count;all.kv*=count;all.gdn*=count;all.external_features*=count;
        all.ple_workspace*=count;
        for(auto& bytes:all.companion_persistent)bytes*=count;
        return all;
    }
    std::size_t workspace_capacity()const noexcept{
        return workspace+ple_workspace+vision_workspace+*std::max_element(companion_workspace.begin(),companion_workspace.end());
    }
    std::size_t total()const noexcept{
        return persistent+prepared+prefill_packets+workspace_capacity()+kv+external_features+
            *std::max_element(companion_persistent.begin(),companion_persistent.end());
    }
};
struct SpeculativeVerification {
    std::vector<std::int32_t> proposals,targets;
};
// Exact host layout query for the decoder's owned device storage. CUDA
// driver/Graph residency and collective-owned transport packets are separate.
DecoderMemory plan_decoder_memory(int ranks,int context,int prefill_chunk,bool mtp,bool short_dense,
                                  bool overlap_short_verifier=false,bool early_verify=false,bool hcx_w16=false,bool mtp_draft_dense_attention=false,
                                  bool mtp_target_dense_attention=false,bool long_mtp4=false,int vision_max_tokens=0,
                                  bool fast_decode=false,const RamKvOptions& ram_kv={},bool optimized_proposals=false,int vision_max_item_tokens=kMaximumVisionTokenBudget,bool cpu_vision=false,
                                  bool dflash_resources=false,bool long_df2=false);

// Qwen4-owned text execution/state boundary. This is an Engine implementation
// component, not a second product inference API. The immutable materialized
// model and execution domain outlive it. One decoder owns one request's state.
class TextDecoder {
public:
    TextDecoder(std::span<const ModelView> weights,ExecutionContext& execution,
                int context,int prefill_chunk,bool cuda_graph=false,bool fast_decode=false,bool optimized_proposals=false,
                bool short_dense_attention=false,bool overlap_short_verifier=false,bool early_verify=false,bool hcx_w16=false,bool mtp_draft_dense_attention=false,
                bool mtp_target_dense_attention=false,bool long_mtp4=false,int vision_max_tokens=0,
                const RamKvOptions& ram_kv={},int vision_max_item_tokens=kMaximumVisionTokenBudget,bool cpu_vision=false,
                bool dflash_resources=false,const TextDecoder* shared=nullptr,bool row_prefill=false,bool long_df2=false);
    ~TextDecoder();
    TextDecoder(const TextDecoder&)=delete;
    TextDecoder& operator=(const TextDecoder&)=delete;
    // Borrow the startup-qualified transport domain. Target and companion
    // schedules execute sequentially and retain the same stream lifetimes.
    [[nodiscard]] const ops::PeerEvents& peer_events()const;

    void reset(std::size_t prompt_tokens=0,bool greedy_without_logits=false);
    // Install media/positions before prefill. A verified cached frontier may
    // retain embeddings for complete matching media items already on the GPU.
    void set_vision(const PreparedPrompt& prompt,std::size_t cached_tokens=0);
    [[nodiscard]] bool prefix_prefill_compatible(std::size_t old_prompt,std::size_t new_prompt)const noexcept;
    [[nodiscard]] std::size_t prefix_checkpoint_bytes()const;
    // The target distribution is saved before MTP overwrites the logit buffer.
    std::vector<std::byte> archive_prefix(int begin,int end);
    void replay_prefix(int begin,int end,std::span<const std::byte> data);
    void save_prefix_target_logits(std::span<std::byte> image);
    void save_prefix_checkpoint(std::span<std::byte> image);
    void restore_prefix_checkpoint(int frontier,std::span<const std::byte> image,
                                   std::span<const std::int32_t> prompt,bool greedy_without_logits);
    // An exact prompt hit must resample against the saved target head before
    // switching to the saved draft distribution for the matching lookahead.
    void restore_prefix_draft(std::span<const std::byte> image);
    // Request-local draft candidates. Target verification and aligned MTP
    // diagnostics retain the complete original vocabulary.
    void set_proposal_vocabulary(std::span<const std::int32_t> prompt_ids);
    // Complete chronological prefill updates GDN, PLE, indexer and token history.
    // Returns only the tail vocabulary column; intermediate HC outputs remain
    // available for the native MTP prefill schedule.
    void prefill(std::span<const std::int32_t> ids,int start);
    // Candidate block at the committed frontier, width 1..6, or 1..8 when
    // startup DFlash resources are enabled. Writes private
    // GDN/conv snapshots and speculative KV, leaving committed histories intact.
    void verify(std::span<const std::int32_t> ids,int start);
    // Rank-zero I32 [T] candidates. Copies/broadcasts into owned stable storage;
    // target execution and Graph replay never retain the caller's device pointer.
    // The caller submits producers on execution.primary().stream and retains the
    // source through this call. Admits 1..8 only with DFlash resources enabled.
    // Returns proposals and exact full-vocabulary winners in one publication.
    bool can_pack_external()const noexcept;
    bool dense_external_block()const noexcept;
    static std::array<SpeculativeVerification,8> verify_external_batch(
        std::array<TextDecoder*,8> lanes,const std::array<Tensor,8>& candidates);
    [[nodiscard]] SpeculativeVerification verify_device_candidates(const Tensor& rank0_ids,int start);
    // Last target block's five attention-input HC taps from layers20/24/28/32/36.
    // Borrowed rank-zero contiguous [2048,5,T], with the target's actual FP16 or
    // BF16 activation dtype. Valid until the next target execution/reset. Commit
    // does not modify it; only its accepted prefix belongs to committed context.
    [[nodiscard]] Tensor external_features_rank0()const;
    // Project BF16 rank-zero [2048,T], T1..8, through the resident target head.
    // Returns borrowed rank-zero I64 [64,T] keys: four exact original-ID local
    // top16 lists. Overwrites target logit scratch; consume target acceptance
    // before calling. Input production is ordered on execution.primary().stream.
    static std::array<Tensor,8> project_draft_batch(const std::array<TextDecoder*,8>&,const std::array<Tensor,8>&);
    [[nodiscard]] Tensor project_external_head(const Tensor& rank0_hidden);
    // The caller must join the shared rank streams before publishing completion.
    // The lane order must match verify_external_batch. All eight target
    // histories retire before optional shifted MTP inputs reuse their storage.
    struct ExternalAlignment {
        std::span<const std::int32_t> shifted_ids;
        bool continuing=false,history_only=false;
    };
    static void commit_external_batch(const std::array<TextDecoder*,8>& lanes,
        const std::array<int,8>& counts,const std::function<void()>& append,
        std::span<const ExternalAlignment> alignments={});
    void enqueue_external_commit(int accepted,const std::function<void()>& append);
    void commit(int accepted,const std::function<void()>& append={});
    // Native MTP uses target HC[p] and embedding(token[p+1]) at position p.
    // Teacher-forced prompt blocks consume the preceding main block's complete
    // HC image. The final shifted ID is the already sampled target token.
    void prefill_mtp(std::span<const std::int32_t> shifted_ids,int start);
    // Save the aligned full-history MTP frontier for a speculative target
    // transaction. The proposer can be native MTP or external DFlash; the
    // latter need not execute draft_mtp/propose_and_verify before verification.
    void begin_mtp_drafts();
    void draft_mtp(std::int32_t token);
    // Generate the fixed greedy draft window and verify [anchor, proposals]
    // entirely on the device, publishing IDs once at the target boundary.
    [[nodiscard]] SpeculativeVerification propose_and_verify(std::int32_t anchor,int drafts,bool allow_bonus_omission=false);
    // Commit the accepted target frontier and realign native MTP in one
    // device schedule. Restore the saved draft frontier and replace provisional
    // MTP KV with accepted target HC and shifted IDs ending in the target bonus.
    // shifted_ids has one entry per committed target token: 1..6 ordinarily,
    // or 1..8 with startup DFlash resources. External verification uses the
    // same transaction, so every accepted target HC row updates full-history
    // MTP KV before a subsequent native MTP4 proposal. Its draft window is
    // unchanged. A continuing
    // request may queue this work before the next verification on the same streams.
    void commit_and_align_mtp(std::span<const std::int32_t> shifted_ids,
                              bool continuing=false,const std::function<void()>& append={},
                              bool history_only=false);
    void synchronize()const;
    [[nodiscard]] std::span<const Tensor> logits()const;
    // Nonempty only when logits are a draft subset; rank-major original IDs.
    [[nodiscard]] std::span<const std::int32_t> logit_token_ids()const;
    // Exact global tie-broken argmax of every current vocabulary column. Only
    // token IDs cross to the host; logits stay in their owning rank shards.
    [[nodiscard]] std::vector<std::int32_t> greedy_ids();
    // Stochastic target sampling consumes the full vocabulary on rank zero.
    // Caller owns contiguous BF16 [248320,T]; shards retire on every rank.
    void gather_logits(Tensor& destination);
    [[nodiscard]] std::span<const Tensor> hidden()const;
    [[nodiscard]] DecoderMemory memory_layout()const noexcept;
    [[nodiscard]] std::size_t bytes_per_rank()const noexcept;
    [[nodiscard]] std::size_t graph_nodes()const;
    [[nodiscard]] std::array<std::size_t,4> graph_residency()const noexcept;
    [[nodiscard]] std::size_t workspace_peak()const noexcept;
    void reset_workspace_peak()noexcept;
    [[nodiscard]] std::uint64_t ram_transfer_bytes()const noexcept;
    // Explicit diagnostic hook. Views borrow the just-completed layer's full
    // HC image; a reader synchronizes before host access. Empty in inference.
    void set_observer(std::function<void(int,std::string_view,std::span<const Tensor>)> observer);
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ninfer::targets::qwen4_35b_a3b
