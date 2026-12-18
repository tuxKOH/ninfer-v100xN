#include "serve/serve_options.h"
#include "serve/translate.h"

#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer::serve;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

ServeOptions parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return parse_serve_options(static_cast<int>(argv.size()), argv.data());
}

} // namespace

int main() {
    int failures = 0;
    const auto esp = parse({"ninfer-serve", "model.ninfer", "--esp-vectors", "quasar.f32",
                            "--esp-strength", "0.25", "--tp", "2", "--devices", "0,1"});
    failures += check(esp.esp_vectors_path == "quasar.f32" && esp.esp_strength == 0.25F,
                      "ESP vector path and strength did not parse");
    for (const auto& flags : {std::vector<std::string>{"--esp-strength", "0.25"},
                              std::vector<std::string>{"--esp-vectors", "v", "--esp-strength", "0"},
                              std::vector<std::string>{"--esp-vectors", "v", "--esp-strength", "nan"},
                              std::vector<std::string>{"--esp-vectors", "v", "--esp-strength", "1.01"}}) {
        std::vector<std::string> arguments{"ninfer-serve", "model.ninfer"};
        arguments.insert(arguments.end(), flags.begin(), flags.end());
        bool rejected = false;
        try { (void)parse(std::move(arguments)); }
        catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "invalid ESP options were accepted");
    }
    const auto capped = parse({"ninfer-serve", "model.ninfer", "--max-output-tokens", "131072",
                               "--default-max-tokens", "131072", "--no-thinking"});
    failures += check(capped.max_output_tokens == 131072 &&
                          capped.default_max_tokens == 131072 && !capped.enable_thinking,
                      "128K output ceiling or non-thinking default did not parse");
    const auto small_cap = parse({"ninfer-serve", "model.ninfer", "--max-output-tokens", "32"});
    failures += check(small_cap.default_max_tokens == 32, "default budget exceeds output cap");
    bool bad_budget = false;
    try { (void)parse({"ninfer-serve", "model.ninfer", "--max-output-tokens", "32",
                       "--default-max-tokens", "64"}); }
    catch (const std::invalid_argument&) { bad_budget = true; }
    failures += check(bad_budget, "explicit default above output cap was accepted");
    const auto pp2 = parse({"ninfer-serve", "model.ninfer", "--pp", "2", "--devices", "1,0",
                            "--pipeline-chunks", "4"});
    failures += check(pp2.tp == 1 && pp2.pp == 2 && pp2.pipeline_chunks == 4 &&
                          pp2.devices == std::vector<int>({1, 0}), "PP2 server geometry mismatch");
    const auto tp4 = parse({"ninfer-serve", "model.ninfer", "--tp", "4", "--devices", "3,1,0,2"});
    failures += check(tp4.tp == 4 && tp4.devices == std::vector<int>({3, 1, 0, 2}),
                      "TP4 server lost the four-rank device order");

    const ServeOptions defaults = parse({"ninfer-serve", "model.ninfer"});
    failures += check(defaults.prefill_decode_rounds == 1,
                      "default prefill/decode alternation changed");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--prefill-decode-rounds", "4"})
                          .prefill_decode_rounds == 4,
                      "configured decode burst was lost");
    for (const char* invalid : {"0", "65"}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--prefill-decode-rounds", invalid});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "out-of-range decode burst was accepted");
    }
    failures += check(defaults.prefill_decode_share == 0, "decode time share is on by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--prefill-decode-share", "50"})
                          .prefill_decode_share == 50,
                      "configured decode time share was lost");
    for (const char* invalid : {"96"}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--prefill-decode-share", invalid});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "out-of-range decode time share was accepted");
    }
    failures += check(parse({"ninfer-serve", "model.ninfer", "--volta-long-attention"}).volta_long_attention &&
                          !defaults.volta_long_attention,
                      "server Volta long attention must be explicit and disabled by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--volta-fast-decode"}).volta_fast_decode &&
                          !defaults.volta_fast_decode,
                      "experimental fast decode must be explicit and disabled by default");
    failures += check(defaults.allow_prefix_reuse, "prefix reuse is not enabled by default");
    failures +=
        check(!defaults.preserve_thinking, "thinking history is unexpectedly preserved by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--vision", "--vision-device", "cpu"}).vision_device == ninfer::VisionDevice::Cpu,
                      "CPU Vision device did not parse");
    failures += check(defaults.vision_device == ninfer::VisionDevice::Gpu, "Vision device default is not GPU");
    failures += check(!defaults.enable_vision, "Vision is not disabled by default");
    const auto external = parse({"ninfer-serve", "model.ninfer", "--vision-api-base-url",
                                 "http://127.0.0.1:4114/v1", "--vision-api-model", "captioner",
                                 "--vision-api-key", "external-secret", "--thinking-budget", "512"});
    failures += check(!external.enable_vision && external.vision_api_model == "captioner" &&
                          external.thinking_budget == 512 &&
                          external.startup_argv[7] == "<redacted>",
                      "external Vision startup or thinking budget did not parse");
    failures += check(defaults.vision_max_tokens == ninfer::kMaximumVisionTokenBudget,
                      "Vision token budget default changed");
    failures += check(defaults.request_log_jsonl.empty(),
                      "request JSONL logging is not disabled by default");
    failures += check(defaults.log_stats_interval_ms == 5000,
                      "periodic throughput interval default mismatch");
    failures += check(defaults.default_max_tokens == 65536,
                      "default output-token budget mismatch");
    failures += check(defaults.media_cache_bytes == ninfer::kDefaultMediaCacheBytes &&
                          defaults.media_live_bytes == ninfer::kDefaultMediaLiveBytes &&
                          defaults.media_preprocess_threads == 0,
                      "media preparation resource defaults mismatch");
    failures += check(defaults.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          defaults.kv_capacity.explicit_tokens == defaults.max_context,
                      "default KV capacity does not follow max context");
    failures += check(defaults.speculative.backend == ninfer::SpeculativeBackend::None,
                      "speculative decoding is not disabled by default");
    failures += check(defaults.response_store_max_records == kDefaultResponseStoreRecords &&
                          defaults.response_store_max_bytes == kDefaultResponseStoreBytes,
                      "Responses store defaults mismatch");
    failures += check(!defaults.model_id_override.has_value(),
                      "model id override is unexpectedly configured by default");
    failures += check(
        !defaults.sampling_overrides.temperature && !defaults.sampling_overrides.top_p &&
            !defaults.sampling_overrides.top_k && !defaults.sampling_overrides.presence_penalty &&
            !defaults.sampling_overrides.frequency_penalty,
        "server defaults unexpectedly override registered model sampling");
    failures += check(resolve_public_model_id(defaults, "artifact-model") == "artifact-model",
                      "artifact model id was not selected by default");

    const ServeOptions model_alias =
        parse({"ninfer-serve", "model.ninfer", "--model-id", "deployment-alias"});
    failures +=
        check(model_alias.model_id_override == "deployment-alias" &&
                  resolve_public_model_id(model_alias, "artifact-model") == "deployment-alias",
              "explicit model id did not override the artifact identity");

    bool empty_model_id_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--model-id", ""});
    } catch (const std::invalid_argument&) { empty_model_id_rejected = true; }
    failures += check(empty_model_id_rejected, "empty --model-id was accepted");

    failures += check(!defaults.qwen4_df2_long_context, "DF2 long context must be off by default");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--qwen4-df2-long-context"}).qwen4_df2_long_context,
                      "server lost DF2 long context flag");
    const ServeOptions dflash = parse({"ninfer-serve", "model.ninfer", "--spec", "dflash",
                                       "--draft-tokens", "15", "--lm-head-draft"});
    failures += check(dflash.speculative.backend == ninfer::SpeculativeBackend::DFlash,
                      "--spec dflash did not select DFlash");
    failures += check(dflash.speculative.draft_tokens == 15,
                      "--draft-tokens did not preserve the DFlash window");
    failures += check(dflash.speculative.proposal_head == ninfer::ProposalHead::Optimized,
                      "--lm-head-draft did not select the optimized proposal head");
    failures += check(defaults.speculative.selection_policy == ninfer::DraftSelectionPolicy::Fixed &&
                          defaults.speculative.selection_interval == 512,
                      "server draft selection defaults changed");
    for (const std::string policy : {"fixed", "acceptance", "throughput"}) {
        const auto adaptive = parse({"ninfer-serve", "model.ninfer", "--spec", "dflash",
                                      "--draft-tokens", "7", "--draft-selection", policy,
                                      "--draft-selection-interval", "256", "--qwen4-hcx-w16", "--qwen4-df2-row-prefill"});
        const auto expected = policy == "fixed" ? ninfer::DraftSelectionPolicy::Fixed :
            policy == "acceptance" ? ninfer::DraftSelectionPolicy::Acceptance : ninfer::DraftSelectionPolicy::Throughput;
        failures += check(adaptive.qwen4_df2_row_prefill && adaptive.qwen4_hcx_w16 && adaptive.speculative.selection_policy == expected &&
                              adaptive.speculative.selection_interval == 256,
                          "server lost proposer selection policy or interval");
    }
    for (int drafts = 1; drafts <= 5; ++drafts) {
        failures += check(parse({"ninfer-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens",
                                  std::to_string(drafts)}).speculative.draft_tokens == static_cast<unsigned>(drafts),
                          "ordinary MTP draft lengths 1..5 changed");
    }
    for (const auto& flags : {
            std::vector<std::string>{"--draft-selection", "throughput"},
            {"--spec", "mtp", "--draft-tokens", "4", "--draft-selection", "throughput"},
            {"--spec", "dflash", "--draft-tokens", "8", "--draft-selection", "acceptance"},
            {"--spec", "dflash", "--draft-tokens", "7", "--draft-selection", "throughput", "--mtp-adaptive"},
            {"--spec", "dflash", "--draft-tokens", "7", "--draft-selection", "invalid"},
            {"--draft-selection-interval", "0"}, {"--draft-selection-interval", "-1"}}) {
        std::vector<std::string> arguments{"ninfer-serve", "model.ninfer"};
        arguments.insert(arguments.end(), flags.begin(), flags.end());
        bool rejected = false;
        try { (void)parse(std::move(arguments)); }
        catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "server accepted an unsupported adaptive proposer configuration");
    }
    failures += check(serve_usage_text("ninfer-serve").find("--draft-selection fixed|acceptance|throughput") != std::string::npos &&
                          serve_usage_text("ninfer-serve").find("--draft-selection-interval") != std::string::npos,
                      "server help omits adaptive proposer selection");

    bool dflash_vision_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--spec", "dflash", "--draft-tokens", "15",
                     "--vision"});
    } catch (const std::invalid_argument&) { dflash_vision_rejected = true; }
    failures += check(dflash_vision_rejected, "DFlash and Vision were accepted together");

    bool implicit_backend_rejected = false;
    try {
        (void)parse({"ninfer-serve", "model.ninfer", "--draft-tokens", "3"});
    } catch (const std::invalid_argument&) { implicit_backend_rejected = true; }
    failures += check(implicit_backend_rejected, "--draft-tokens selected a backend implicitly");

    const ServeOptions configured = parse({"ninfer-serve",
                                           "model.ninfer",
                                           "--no-prefix-reuse",
                                           "--vision",
                                           "--vision-max-tokens",
                                           "2048",
                                           "--max-concurrency",
                                           "4",
                                           "--max-pending-requests",
                                           "12",
                                           "--pending-timeout-ms",
                                           "2500",
                                           "--max-context",
                                           "4096",
                                           "--kv-capacity",
                                           "8192",
                                           "--log-stats-interval-ms",
                                           "0",
                                           "--preserve-thinking",
                                           "--media-cache-mib",
                                           "256",
                                           "--media-live-mib",
                                           "512",
                                           "--media-preprocess-threads",
                                           "6"});
    failures += check(!configured.allow_prefix_reuse,
                      "--no-prefix-reuse did not disable server prefix reuse");
    failures += check(configured.enable_vision, "--vision did not enable Vision");
    failures += check(configured.vision_max_tokens == 2048,
                      "--vision-max-tokens did not reach serving options");
    failures += check(parse({"ninfer-serve", "model.ninfer", "--qwen4-vision-max-item-tokens", "1024"}).qwen4_vision_max_item_tokens == 1024,
                      "per-item Qwen4 Vision workspace budget did not reach serving options");
    for (const char* invalid : {"0", "65537"}) {
        bool rejected = false;
        try {
            (void)parse({"ninfer-serve", "model.ninfer", "--vision-max-tokens", invalid});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "server accepted an out-of-range Vision token budget");
        rejected = false;
        try { (void)parse({"ninfer-serve", "model.ninfer", "--qwen4-vision-max-item-tokens", invalid}); }
        catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "server accepted an out-of-range per-item Vision workspace budget");
    }
    failures +=
        check(configured.preserve_thinking, "--preserve-thinking did not reach serving options");
    failures +=
        check(configured.max_concurrency == 4, "--max-concurrency did not reach serving options");
    failures += check(configured.max_context == 4096 &&
                          configured.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          configured.kv_capacity.explicit_tokens == 8192,
                      "context and KV capacity options were not kept distinct");
    failures += check(configured.max_pending_requests == 12,
                      "--max-pending-requests did not reach serving options");
    failures += check(configured.pending_timeout_ms == 2500,
                      "--pending-timeout-ms did not reach serving options");
    failures += check(configured.log_stats_interval_ms == 0,
                      "--log-stats-interval-ms did not disable periodic reporting");
    failures += check(configured.media_cache_bytes == (256ULL << 20) &&
                          configured.media_live_bytes == (512ULL << 20) &&
                          configured.media_preprocess_threads == 6,
                      "media preparation limits did not reach serving options");

    const ServeOptions response_store =
        parse({"ninfer-serve", "model.ninfer", "--response-store-max-records", "42",
               "--response-store-max-mib", "8"});
    failures += check(response_store.response_store_max_records == 42 &&
                          response_store.response_store_max_bytes == (8ULL << 20),
                      "Responses store limits did not reach serving options");

    const ServeOptions sampling =
        parse({"ninfer-serve", "model.ninfer", "--temperature", "0", "--top-p", "0.9", "--top-k",
               "40", "--min-p", "0.1", "--presence-penalty", "1.25", "--frequency-penalty", "-0.5",
               "--seed", "0"});
    failures += check(sampling.sampling_overrides.temperature == 0.0F &&
                          sampling.sampling_overrides.top_p == 0.9F &&
                          sampling.sampling_overrides.top_k == 40 &&
                          sampling.sampling_overrides.min_p == 0.1F &&
                          sampling.sampling_overrides.presence_penalty == 1.25F &&
                          sampling.sampling_overrides.frequency_penalty == -0.5F &&
                          sampling.sampling_overrides.seed == 0,
                      "server sampling flags did not preserve explicit values and zeros");

    GenerationRequest request;
    request.max_tokens = 1;
    ninfer::PromptCapabilities prompt_capabilities;
    prompt_capabilities.enable_thinking = true;
    failures += check(to_request_options(request, defaults).execution.allow_prefix_reuse,
                      "default server policy did not reach Engine options");
    failures += check(!to_request_options(request, configured).execution.allow_prefix_reuse,
                      "disabled server policy did not reach Engine options");
    const ninfer::RequestOptions inherited_sampling = to_request_options(request, sampling);
    failures += check(inherited_sampling.execution.sampling.temperature == 0.0F &&
                          inherited_sampling.execution.sampling.top_p == 0.9F &&
                          inherited_sampling.execution.sampling.seed == 0,
                      "server sampling overrides did not reach Engine options");
    request.sampling.temperature = 1.1;
    failures += check(to_request_options(request, sampling).execution.sampling.temperature == 1.1F,
                      "request sampling override did not win over the server override");
    failures +=
        check(resolve_prompt_semantics(request, configured, prompt_capabilities).preserve_thinking,
              "server preserve-thinking default was not resolved");
    request.preserve_thinking = false;
    failures +=
        check(!resolve_prompt_semantics(request, configured, prompt_capabilities).preserve_thinking,
              "request preserve-thinking override did not win");

    failures +=
        check(serve_usage_text("ninfer-serve").find("--no-prefix-reuse") != std::string::npos,
              "serve help omits --no-prefix-reuse");
    failures += check(serve_usage_text("ninfer-serve").find("--prefill-decode-share") !=
                           std::string::npos, "serve help omits decode time share control");
    failures += check(serve_usage_text("ninfer-serve").find("--prefill-decode-rounds") !=
                          std::string::npos, "serve help omits decode burst control");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--preserve-thinking") != std::string::npos,
              "serve help omits --preserve-thinking");
    failures += check(serve_usage_text("ninfer-serve").find("--vision") != std::string::npos,
                      "serve help omits --vision");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--log-stats-interval-ms") != std::string::npos,
              "serve help omits --log-stats-interval-ms");
    failures += check(serve_usage_text("ninfer-serve").find("--media-preprocess-threads") !=
                          std::string::npos,
                      "serve help omits media preparation controls");
    failures += check(serve_usage_text("ninfer-serve").find("--kv-capacity") != std::string::npos,
                      "serve help omits --kv-capacity");
    failures += check(serve_usage_text("ninfer-serve").find("--response-store-max-mib") !=
                          std::string::npos,
                      "serve help omits Responses store limits");
    failures +=
        check(serve_usage_text("ninfer-serve").find("identity.model_id") != std::string::npos,
              "serve help omits the artifact-derived model id default");

    const ServeOptions inherited =
        parse({"ninfer-serve", "model.ninfer", "--max-context", "16384"});
    failures += check(inherited.kv_capacity.mode == ninfer::KvCapacityMode::Explicit &&
                          inherited.kv_capacity.explicit_tokens == 16384,
                      "omitted --kv-capacity did not follow --max-context");

    const ServeOptions automatic = parse({"ninfer-serve", "model.ninfer", "--kv-capacity", "auto"});
    failures += check(automatic.kv_capacity.mode == ninfer::KvCapacityMode::Automatic &&
                          automatic.kv_capacity.explicit_tokens == 0 &&
                          automatic.kv_capacity.automatic_headroom_bytes ==
                              ninfer::kDefaultKvCapacityHeadroomBytes,
                      "--kv-capacity auto did not select automatic sizing");

    const ServeOptions logged = parse({"ninfer-serve", "model.ninfer", "--request-log-jsonl",
                                       "requests.jsonl", "--api-key", "do-not-log"});
    failures += check(logged.request_log_jsonl == "requests.jsonl",
                      "--request-log-jsonl did not preserve its path");
    failures +=
        check(serve_usage_text("ninfer-serve").find("--request-log-jsonl") != std::string::npos,
              "serve help omits --request-log-jsonl");
    bool secret_present    = false;
    bool redaction_present = false;
    for (const std::string& argument : logged.startup_argv) {
        secret_present    = secret_present || argument == "do-not-log";
        redaction_present = redaction_present || argument == "<redacted>";
    }
    failures += check(!secret_present, "startup argv retained the API key");
    failures += check(redaction_present, "startup argv omitted the API-key redaction marker");

    const auto ram = parse({"ninfer-serve", "model.ninfer", "--max-context", "262144",
                            "--ram-kv-window", "98304", "--ram-kv-budget-bytes", "32000000000"});
    failures += check(ram.ram_kv.gpu_tokens == 98304 && ram.kv_capacity.explicit_tokens == 98304 &&
                          ram.ram_kv.budget_bytes == 32000000000ULL,
                      "RAM KV did not separate logical and resident capacity");
    failures += check(defaults.ram_kv.gpu_tokens == 0, "RAM KV unexpectedly enabled by default");
    const auto ram_batch = parse({"ninfer-serve", "model.ninfer", "--tp", "2", "--devices", "0,1",
                                  "--max-context", "262144", "--max-concurrency", "2",
                                  "--ram-kv-window", "32768", "--spec", "mtp", "--draft-tokens", "4",
                                  "--mtp-adaptive"});
    failures += check(ram_batch.ram_kv.gpu_tokens == 32768 &&
                          ram_batch.kv_capacity.explicit_tokens == 65536 &&
                          ram_batch.speculative.adaptive_mtp && ram_batch.speculative.draft_tokens == 4 &&
                          ram_batch.pending_timeout_ms == 600000 && ram.pending_timeout_ms == 30000,
                      "concurrent RAM KV did not set the total GPU capacity or adaptive MTP");
    const auto ram_deadline = parse({"ninfer-serve", "model.ninfer", "--max-context", "262144",
                                     "--max-concurrency", "2", "--ram-kv-window", "32768",
                                     "--pending-timeout-ms", "120000"});
    failures += check(ram_deadline.pending_timeout_ms == 120000,
                      "concurrent RAM KV replaced an explicit pending timeout");
    const auto ram_auto = parse({"ninfer-serve", "model.ninfer", "--max-context", "170000",
                                  "--max-concurrency", "2", "--ram-kv-window", "auto"});
    failures += check(ram_auto.ram_kv.gpu_tokens == 100032 &&
                          ram_auto.kv_capacity.explicit_tokens == 200064 &&
                          ram_auto.ram_kv.resident_window(85000, 9216) == 50048 &&
                          ram_auto.ram_kv.resident_window(4096, 9216) == 9216,
                      "dynamic RAM KV did not apply the 1:1.7 ratio and page alignment");
    const auto ram_fixed = parse({"ninfer-serve", "model.ninfer", "--max-context", "170000",
                                   "--ram-kv-window", "32768", "--ram-kv-ratio", "1"});
    failures += check(ram_fixed.ram_kv.resident_window(170000, 9216) == 32768 &&
                          ram_fixed.ram_kv.resident_window(16384, 9216) == 16384,
                      "RAM KV explicit resident cap and ratio were not applied");
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
