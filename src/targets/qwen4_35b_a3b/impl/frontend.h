#pragma once

#include "targets/qwen4_35b_a3b/impl/protocol.h"
#include "runtime/contract/types.h"

#include <array>
#include <memory>

namespace ninfer::targets::qwen4_35b_a3b {

struct PromptTokenSpan {
    std::size_t begin=0;
    std::size_t count=0;
    bool operator==(const PromptTokenSpan&)const=default;
};

struct VisionItem {
    MediaKind kind=MediaKind::Image;
    std::array<int,3> grid{};
    // BF16 [T * H * W, 1536]. Spatial patch rows are in merger order.
    std::vector<std::uint16_t> patches;
    std::vector<PromptTokenSpan> token_spans;
    std::array<std::uint8_t,32> content_digest{};
    // CPU encoding runs before GPU admission; this item owns its BF16 embeddings.
    std::vector<std::uint16_t> host_embeddings;
};

class PreparedPrompt {
public:
    PreparedPrompt()=default;
    PreparedPrompt(PreparedPrompt&&)=default;
    PreparedPrompt& operator=(PreparedPrompt&&)=default;
    PreparedPrompt(const PreparedPrompt&)=delete;
    PreparedPrompt& operator=(const PreparedPrompt&)=delete;
    PromptSummary summary()const{return {.prompt_tokens=static_cast<std::uint32_t>(ids.size()),.has_media=has_media()};}
    PromptPreparationStats preparation_stats()const noexcept{return preparation;}
    bool has_media()const noexcept{return !vision_items.empty();}
    std::vector<TokenId> ids;
    // Axis-major [3, ids.size()] in T/H/W order. Empty for text-only prompts.
    std::vector<std::int32_t> positions;
    std::vector<VisionItem> vision_items;
    std::int32_t rope_delta=0;
    PromptPreparationStats preparation;
    bool starts_in_reasoning=false;
    bool reusable_prefix=true;
};
using PublishedOutput=std::vector<OutputDelta>;
class OutputSession {
public:
    OutputSession(std::shared_ptr<const text::TiktokenBpe> tokenizer,StopPolicy policy,
                  OutputOptions output,bool reasoning,std::optional<std::uint32_t> thinking_budget);
    ~OutputSession();
    OutputSession(OutputSession&&)noexcept;
    OutputSession& operator=(OutputSession&&)noexcept;
    OutputSession(const OutputSession&)=delete;
    OutputSession& operator=(const OutputSession&)=delete;
    runtime::OutputDecision preview(std::span<const TokenId> ids,std::uint32_t remaining,FinishReason limit);
    runtime::OutputDecision preview_terminal(FinishReason reason);
    PublishedOutput commit_preview()noexcept;
    std::uint32_t reasoning_tokens()const noexcept;
    runtime::RoundBudget round_budget(runtime::RoundBudget budget)const;
    void validate_output_capacity(std::uint32_t tokens)const;
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
class Frontend {
public:
    Frontend(std::string_view ranks,std::string_view config,std::string_view generation,
             std::uint32_t vision_max_tokens=0,
             std::uint32_t vision_max_item_tokens=kMaximumVisionTokenBudget);
    PreparedPrompt prepare(PromptInput input,const PreparationControl& control={})const;
    PreparedPrompt prepare_tokens(std::vector<TokenId> ids,bool allow_prefix_identity=true)const;
    std::uint32_t count_tokens(PromptInput input,const PreparationControl& control={})const;
    PromptCapabilities prompt_capabilities()const noexcept;
    MediaCacheSummary media_cache_summary()const noexcept{return {};}
    OutputSession make_output_session(const PreparedPrompt& prompt,const StopPolicy& stop,
                                     const OutputOptions& output={},std::optional<std::uint32_t> thinking_budget={})const;
    const StopPolicy& default_stop_policy()const noexcept{return defaults_;}
private:
    std::shared_ptr<const text::TiktokenBpe> tokenizer_;
    StopPolicy defaults_;
    std::uint32_t vision_max_tokens_;
    std::uint32_t vision_max_item_tokens_;
};
} // namespace ninfer::targets::qwen4_35b_a3b
