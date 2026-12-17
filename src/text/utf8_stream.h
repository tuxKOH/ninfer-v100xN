#pragma once
#include <string>
#include <string_view>

namespace ninfer::text {
inline constexpr std::string_view replacement_character="\xef\xbf\xbd";
// Append complete UTF-8 text, replacing ill-formed maximal subparts. Return
// the consumed byte count, retaining any still-completable trailing prefix.
std::size_t decode_utf8_prefix(std::string_view bytes,std::string& output);
} // namespace ninfer::text
