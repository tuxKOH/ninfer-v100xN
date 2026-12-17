#pragma once

#include "ninfer/types.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::cli {

struct Options {
    bool help_requested = false;

    std::filesystem::path artifact_path;
    std::string prompt;
    std::filesystem::path messages_path;

    std::uint32_t max_new        = 128;
    std::optional<std::uint32_t> thinking_budget;
    std::uint32_t max_context    = 2048;
    // Rotary regime. `--rope yarn` raises the ceiling `--max-context` is checked against from the
    // artifact's registered native capacity to `--yarn-origin x --yarn-factor`; Engine performs
    // that check, since only it knows the loaded variant's native capacity.
    RopeMode rope_mode           = RopeMode::Native;
    double yarn_factor           = 4.0;
    std::uint32_t yarn_origin    = 262144;
    KvCapacityPolicy kv_capacity = KvCapacityPolicy::explicit_capacity(2048);
    std::uint32_t prefill_chunk  = 1024;
    int device                   = 0;
    int tp                       = 1;
    int pp                       = 1;
    std::uint32_t pipeline_chunks = 8;
    int storage_device           = -1;
    // Resolved device ids, one per tp rank. Always populated by parse_options() (from --devices,
    // or synthesized as {device} when --devices is omitted) so it is safe to forward directly to
    // EngineOptions::devices.
    std::vector<int> devices;

    KvCacheStorage kv_cache = KvCacheStorage::BFloat16;
    RamKvOptions ram_kv;
    std::uint32_t prefix_cache_tokens = 384000;
    bool volta_long_attention = false;
    bool volta_fast_decode = false;
    bool qwen4_short_dense_attention = false;
    bool qwen4_mtp4_draft_dense_attention = false;
    bool qwen4_mtp4_target_dense_attention = false;
    bool qwen4_mtp4_early_verify = false;
    bool qwen4_df2_row_prefill = false;
    // Opt-in TP4/C1 fixed DF2: W16 after prefill and independent long-query plans.
    bool qwen4_df2_long_context = false;
    bool qwen4_hcx_w16 = false;
    bool qwen4_mtp4_long_context = false;
    SpeculativeOptions speculative;
    VisionDevice vision_device = VisionDevice::Gpu;
    bool enable_vision  = false;
    std::uint32_t vision_max_tokens = kMaximumVisionTokenBudget;
    std::uint32_t qwen4_vision_max_item_tokens = kMaximumVisionTokenBudget;
    bool use_cuda_graph = true;

    bool raw_output      = false;
    bool print_token_ids = false;
    bool enable_thinking = true;
    // Drops the checkpoint's own `eos_token_id` set from the request stop policy, so decode runs
    // to the output-token budget or the remaining context capacity instead of terminating on the
    // model's end-of-turn token. Explicit --stop-token-id / --stop conditions still apply.
    bool ignore_eos      = false;
    std::optional<ReasoningEffort> reasoning_effort;

    std::vector<TokenId> stop_token_ids;
    std::vector<StopString> stop_strings;

    // Omitted fields are resolved from the loaded model and rendered prompt mode by Engine.
    SamplingOverrides sampling;
    bool greedy = false;
};

[[nodiscard]] Options parse_options(int argc, char** argv);
[[nodiscard]] std::string usage_text(const char* argv0);

} // namespace ninfer::cli
