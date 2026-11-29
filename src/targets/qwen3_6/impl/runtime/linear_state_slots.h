#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::targets::qwen3_6::detail::NINFER_QWEN36_RUNTIME_NS {

/** Qwen3.6's target-local mapping from a stable request lane to its two state roles. */
struct LinearStateSlots {
    static constexpr std::int32_t kMtpCandidateSlot = 2;

    [[nodiscard]] static bool use_mtp_candidate_fold(int tp, std::uint32_t max_concurrency,
        std::uint32_t drafts, bool mtp, bool long_attention, bool fast_decode) noexcept {
        return tp == 4 && max_concurrency == 1 && (drafts == 4 || drafts == 5) && mtp && long_attention && fast_decode;
    }

    [[nodiscard]] static std::int32_t state_slot_count(std::uint32_t max_concurrency) {
        if (max_concurrency == 0 ||
            max_concurrency >
                static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max() / 2)) {
            throw std::invalid_argument("Qwen3.6 Linear Attention concurrency is invalid");
        }
        return static_cast<std::int32_t>(2U * max_concurrency);
    }

    [[nodiscard]] static std::int32_t current_state_slot(std::uint32_t lane,
                                                         std::uint32_t max_concurrency) {
        if (lane >= max_concurrency) {
            throw std::out_of_range("Qwen3.6 Linear Attention lane is out of range");
        }
        return static_cast<std::int32_t>(lane);
    }

    [[nodiscard]] static std::int32_t rewrite_checkpoint_state_slot(std::uint32_t lane,
                                                                    std::uint32_t max_concurrency) {
        return static_cast<std::int32_t>(max_concurrency) +
               current_state_slot(lane, max_concurrency);
    }
};

} // namespace ninfer::targets::qwen3_6::detail::NINFER_QWEN36_RUNTIME_NS
