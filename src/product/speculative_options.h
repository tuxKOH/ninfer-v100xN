#pragma once

#include "ninfer/types.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::product {

[[nodiscard]] inline SpeculativeBackend parse_speculative_backend(std::string_view value) {
    if (value == "mtp") { return SpeculativeBackend::Mtp; }
    if (value == "dflash") { return SpeculativeBackend::DFlash; }
    throw std::invalid_argument("invalid speculative backend: " + std::string(value));
}

[[nodiscard]] inline const char* speculative_backend_name(SpeculativeBackend backend) noexcept {
    switch (backend) {
    case SpeculativeBackend::None:
        return "none";
    case SpeculativeBackend::Mtp:
        return "mtp";
    case SpeculativeBackend::DFlash:
        return "dflash";
    }
    return "unknown";
}

[[nodiscard]] inline DraftSelectionPolicy parse_draft_selection_policy(std::string_view value) {
    if(value=="fixed")return DraftSelectionPolicy::Fixed;
    if(value=="acceptance")return DraftSelectionPolicy::Acceptance;
    if(value=="throughput")return DraftSelectionPolicy::Throughput;
    if(value=="phase")return DraftSelectionPolicy::Phase;
    if(value=="phase-probe")return DraftSelectionPolicy::PhaseProbe;
    throw std::invalid_argument("invalid draft selection policy: "+std::string(value));
}
[[nodiscard]] inline const char* draft_selection_policy_name(DraftSelectionPolicy value) noexcept {
    switch(value){
        case DraftSelectionPolicy::Fixed:return "fixed";
        case DraftSelectionPolicy::Acceptance:return "acceptance";
        case DraftSelectionPolicy::Throughput:return "throughput";
        case DraftSelectionPolicy::Phase:return "phase";
        case DraftSelectionPolicy::PhaseProbe:return "phase-probe";
    }
    return "unknown";
}

inline void validate_speculative_cli_options(const SpeculativeOptions& options) {
    if(options.selection_interval==0 ||
       (options.selection_policy!=DraftSelectionPolicy::Fixed &&
        (options.backend!=SpeculativeBackend::DFlash || options.draft_tokens!=7 || options.adaptive_mtp)))
        throw std::invalid_argument("adaptive proposer selection requires DFlash2-7, a positive interval and fixed native MTP4");
    switch (options.backend) {
    case SpeculativeBackend::None:
        if (options.draft_tokens != 0 || options.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument(
                "--draft-tokens and --lm-head-draft require --spec mtp|dflash");
        }
        return;
    case SpeculativeBackend::Mtp:
        if (options.draft_tokens == 0 || options.draft_tokens > 5) {
            throw std::invalid_argument("--spec mtp requires --draft-tokens in [1,5]");
        }
        return;
    case SpeculativeBackend::DFlash:
        if (options.draft_tokens == 0 || options.draft_tokens > 15) {
            throw std::invalid_argument("--spec dflash requires --draft-tokens in [1,15]");
        }
        return;
    }
    throw std::invalid_argument("invalid speculative backend");
}

} // namespace ninfer::product
