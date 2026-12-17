#pragma once

#include "text/tiktoken_bpe.h"

namespace ninfer::targets::qwen4_35b_a3b {

// Qwen4 owns protocol segmentation; byte-BPE mechanics remain identity-free.
// Only original embedded resources are consumed. No external Python is needed
// for Engine prompt preparation.
text::TiktokenBpe make_tokenizer(std::string_view ranks,std::string_view config);
struct EncodedChat {
    std::vector<TokenId> ids;
    bool starts_in_reasoning=false;
    // Owning media follows the normalized message traversal, including tool result ordering.
    std::vector<OwnedMedia> media;
};
inline constexpr TokenId kThinkingOpenToken=248068;
inline constexpr TokenId kThinkingCloseToken=248069;
inline constexpr TokenId kVisionStartToken=248053;
inline constexpr TokenId kVisionEndToken=248054;
inline constexpr TokenId kImagePadToken=248056;
inline constexpr TokenId kVideoPadToken=248057;
EncodedChat encode_chat(const text::TiktokenBpe& tokenizer,PromptInput input,
                        const PreparationControl& control={});

} // namespace ninfer::targets::qwen4_35b_a3b
