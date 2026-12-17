#pragma once

#include "ninfer/types.h"

#include <array>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer::text {

// Immutable byte ranks and explicitly supplied special-token words. No chat
// protocol, model identity, Unicode normalization or GPU state lives here.
class TiktokenBpe {
public:
    TiktokenBpe(std::string_view ranks,std::unordered_map<std::string,int> specials);
    std::vector<TokenId> encode(std::string_view text,bool allow_special=false,
                               const PreparationControl& control={})const;
    std::string_view token_bytes(TokenId token)const;
    bool is_special(TokenId token)const noexcept;
    std::size_t vocabulary_size()const noexcept{return words_.size();}
private:
    std::vector<std::string> words_;
    std::vector<bool> special_;
    std::unordered_map<std::string,int> ranks_;
    std::array<std::vector<std::pair<std::string,int>>,256> controls_;
};

} // namespace ninfer::text
