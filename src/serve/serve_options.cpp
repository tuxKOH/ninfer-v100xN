#include "serve/serve_options.h"
#include "product/speculative_options.h"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::serve {
namespace {

int parse_nonnegative_int(const char* text, const char* label) {
    char* end        = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

float parse_float_in(const char* text, const char* label, float lo, float hi) {
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value >= lo) || !(value <= hi)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<float>(value);
}

std::uint64_t parse_u64(const char* text, const char* label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

RopeMode parse_rope_mode(const char* text) {
    const std::string value(text);
    if (value == "native") { return RopeMode::Native; }
    if (value == "yarn") { return RopeMode::Yarn; }
    throw std::invalid_argument("invalid rope: " + value + " (expected native|yarn)");
}

// Mirrors apps/cli/options.cpp's parser, ERANGE check included: the two front ends must accept and
// reject exactly the same strings, or a command line that works against the CLI fails against the
// server for reasons that have nothing to do with the engine.
double parse_ratio(const char* text, const char* label) {
    errno              = 0;
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !(value >= 1.0) || !(value <= 64.0)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return value;
}

KvCacheStorage parse_kv_dtype(const char* text) {
    const std::string value(text);
    if (value == "bf16") { return KvCacheStorage::BFloat16; }
    if (value == "int8") { return KvCacheStorage::Int8Group64; }
    throw std::invalid_argument("invalid kv-dtype: " + value);
}

int parse_tp(const char* text) {
    const int value = parse_nonnegative_int(text, "tp");
    if (value != 1 && value != 2 && value != 4) {
        throw std::invalid_argument(std::string("invalid tp: ") + text + " (must be 1, 2 or 4)");
    }
    return value;
}

std::vector<int> parse_devices(const char* text) {
    std::vector<int> result;
    const std::string_view view(text);
    std::size_t start = 0;
    while (start <= view.size()) {
        const std::size_t comma = view.find(',', start);
        const std::string_view token =
            comma == std::string_view::npos ? view.substr(start) : view.substr(start, comma - start);
        if (token.empty()) { throw std::invalid_argument(std::string("invalid devices: ") + text); }
        result.push_back(parse_nonnegative_int(std::string(token).c_str(), "devices"));
        if (comma == std::string_view::npos) { break; }
        start = comma + 1;
    }
    if (result.size() != 1 && result.size() != 2 && result.size() != 4) {
        throw std::invalid_argument("--devices must list 1, 2 or 4 device ids");
    }
    return result;
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    const int value = parse_nonnegative_int(text, "kv-capacity");
    if (value == 0) { throw std::invalid_argument("--kv-capacity must be positive"); }
    return KvCapacityPolicy::explicit_capacity(static_cast<std::uint32_t>(value));
}

} // namespace

std::string serve_usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.ninfer> [--host H] [--port N] [--api-key KEY] "
           "[--model-id ID] [--max-context N] [--kv-capacity N|auto] [--max-concurrency N] "
           "[--rope native|yarn] [--yarn-factor F] [--yarn-origin O] "
           "[--max-pending-requests N] [--pending-timeout-ms N] "
           "[--prefill-chunk N] [--prefill-decode-rounds N] [--prefill-decode-share N] "
           "[--log-stats-interval-ms N] [--device N] [--tp 1|2|4] "
           "[--devices N,...] [--storage-device N] "
           "[--max-request-mib N] [--media-cache-mib N] [--media-live-mib N] "
           "[--media-preprocess-threads N] "
           "[--request-log-jsonl FILE] "
           "[--response-store-max-records N] [--response-store-max-mib N] "
           "[--kv-dtype bf16|int8] [--spec mtp|dflash --draft-tokens N] [--mtp-adaptive] "
           "[--draft-selection fixed|acceptance|throughput|phase|phase-probe] [--draft-selection-interval N] "
           "[--ram-kv-window auto|N] [--ram-kv-ratio R] [--ram-kv-budget-bytes N] "
           "[--default-max-tokens N] [--max-output-tokens N] "
           "[--vision] [--vision-device gpu|cpu] [--vision-max-tokens N] [--no-cuda-graph] [--no-prefix-reuse] "
           "[--vision-api-base-url URL --vision-api-model ID [--vision-api-key KEY]] "
           "[--lm-head-draft] [--no-thinking] [--thinking-budget N] [--preserve-thinking] [--cors] "
           "[--temperature F] [--top-p F] [--top-k N] [--min-p F] [--presence-penalty F] "
           "[--frequency-penalty F] [--seed N] [--greedy]\n"
           "       serves OpenAI Responses/Chat Completions and Anthropic Messages endpoints\n"
           "       --prefill-decode-rounds N: experimental decode rounds between prefill steps (1..64, default 1); larger values delay the new request's first token\n"
           "       --prefill-decode-share N: experimental minimum share of wall time for decode while a prefill runs (1..95 percent, default off); the prefilling request's first token is delayed accordingly\n"
           "       --volta-long-attention: experimental complete-history SM70 TP2/TP4 INT8 attention (1..8 requests); floating-point output may differ\n"
           "       --volta-fast-decode: experimental QUASAR TP1/TP2/TP4 Text NVFP4 FP32 epilogues and packed MTP W8, or Qwen4 NVFP4 FP16 activations/FP32 compute; output may differ. With --lm-head-draft, QUASAR TP1 uses the first 65536 artifact proposal rows.\n"
           "       --qwen4-short-dense-attention: experimental short dense attention on Qwen4 TP4 fixed DFlash2-7, TP4 MTP4 or text TP2 W16 MTP4 with --volta-fast-decode. Outputs may differ.\n"
           "       --qwen4-mtp4-draft-dense-attention  Experimental Qwen4 TP4 MTP4 head-local draft attention. Requires short dense attention. Outputs may differ.\n"
           "       --qwen4-mtp4-target-dense-attention  Experimental Qwen4 TP4 MTP4 head-local target attention with FP32 partial sums. Requires short dense attention. Outputs may differ.\n"
           "       --qwen4-df2-row-prefill uses experimental TP4 DF2 row-sharded prefill above 256 tokens with W16 decode. Outputs can change.\n"
           "       --qwen4-df2-long-context enables TP4/C1 fixed DF2 W16 decode after prefill with independent long-query plans. Outputs can change.\n"
           "--qwen4-hcx-w16 enables experimental W16 hyper-connections for Qwen4 TP2/TP4 MTP4 prompts through 2051 tokens; TP2 is text-only.\n"
           "       --qwen4-mtp4-long-context  Experimental Qwen4 TP4 long-context MTP4. Requires W16 and early verification. Outputs may differ.\n"
           "       --qwen4-mtp4-early-verify enables experimental early verification and proposal reranking for Qwen4 N8/K16 TP4 MTP4 with short dense attention and --lm-head-draft. Greedy prompts up to 2051 tokens are eligible.\n"
           "       --esp-vectors FILE [--esp-strength F]: experimental QUASAR v3 TP2/TP4 Text residual projection (default off, strength 0.25 with FILE; range (0,1]).\n"
           "       --mtp-adaptive: adapt each MTP request's draft length within --draft-tokens\n"
           "       --draft-selection: fixed keeps the selected backend; acceptance/throughput switch Qwen4 TP4 text between native MTP4 and DFlash2-7. Requires --spec dflash --draft-tokens 7. Indexed long-MTP C1 supports phase (MTP then DF2) and phase-probe (also sample DF2 during reasoning).\n"
           "       --draft-selection-interval: positive committed-token decision interval (default 512); ordinary MTP retains draft lengths 1..5\n"
           "       --ram-kv-window: approximate history retrieval for SM70 27B None/MTP (TP2 PP1 concurrency 1..8) or Qwen4 TP2 Text/CPU Vision None/MTP (one request)\n"
           "       27B TP1/TP2 PP1 CPU Vision uses the complete resident window for media requests\n"
           "       --ram-kv-ratio: context tokens per GPU token (default 1.7); specify 1 with a cap for a fixed window\n"
           "       --pending-timeout-ms defaults to 600000 for concurrent RAM-KV, 30000 otherwise\n"
           "       RAM archive budget defaults to 32000000000 bytes (not process RSS); disabled without the window option\n"
           "       --default-max-tokens defaults to " +
           std::to_string(kDefaultMaxTokens) +
           " when omitted\n"
           "       --max-output-tokens N: reject requests above N output tokens; 0 disables this ceiling\n"
           "       --max-request-mib defaults to 384 and is enforced before JSON parsing\n"
           "       --media-cache-mib defaults to 1024; 0 disables retained media reuse\n"
           "       --media-live-mib defaults to 2048 and bounds all live BF16 patch payloads\n"
           "       --media-preprocess-threads defaults to 0 (auto, at most 16 workers)\n"
           "       --request-log-jsonl appends full-precision server/request records\n"
           "       --model-id overrides the artifact identity.model_id reported by the server\n"
           "       Responses state is process-local and bounded to 1024 records / 256 MiB by "
           "default\n"
           "       --log-stats-interval-ms defaults to 5000; 0 disables periodic throughput logs\n"
           "       --vision enables media; --vision-device gpu (default) or cpu selects the encoder\n"
           "       --vision-api-base-url and --vision-api-model use an external OpenAI-compatible image captioner\n"
           "       --qwen4-vision-max-item-tokens N bounds one image/video tower workspace (1..32768);\n"
           "       its default is 32768. Larger aggregate budgets retain separate prompt embeddings.\n"
           "       --vision-max-tokens N bounds merged visual tokens per prompt (1..65536, target dependent; default 32768)\n"
           "       independently of text context; smaller budgets reduce reserved Vision memory\n"
           "       --kv-capacity auto leaves " +
           std::to_string(kDefaultKvCapacityHeadroomBytes / (1024ULL * 1024ULL)) +
           " MiB of sizing headroom\n"
           "       --prefix-cache-tokens N: historical host KV budget, default 384000; 0 disables history.\n"
           "       --no-prefix-reuse disables compatible-prefix caching (enabled by default).\n"
           "       Prefix reuse supports parallel Text/MTP, including exact prompt hits.\n"
           "       Text/None/MTP also restores RAM state checkpoints within a shared prefix\n"
           "       (up to 2 GiB active state RAM); historical branches also retain exact host KV\n"
           "       under the token budget plus a separate 2 GiB archived state cap. Suffixes are recomputed.\n"
           "       Vision/DFlash/RAM-KV retain frontier and turn/response checkpoint reuse.\n"
           "       --preserve-thinking retains closed-turn assistant reasoning in later prompts\n"
           "       sampler defaults come from the loaded model and resolved thinking mode; "
           "server flags and request fields override individual values.\n"
           "       --greedy forces temperature 0 (exact argmax).\n"
           "       --tp selects the tensor-parallel degree (default 1); --tp 2 splits the model "
           "across two GPUs and requires --devices; it supports --spec mtp, --spec dflash and "
           "--vision.\n"
           "       --tp 4 supports SM70 Qwen3.8-27B NVFP4/native FP8 Text/MTP with "
           "--devices 0,1,2,3. QUASAR also supports experimental Vision/None/MTP "
           "and Text/DFlash2 with --max-concurrency 1.\n"
           "       --pp 2 selects SM70 Qwen3.8 NVFP4/QUASAR layer pipeline "
           "execution with --tp 1 --devices 0,1 (Text/None/MTP, max-concurrency 1). "
           "--pipeline-chunks 1..8 controls the prefill wave (default 8; 1 is serial).\n"
           "       --devices lists --tp * --pp device ids, e.g. --devices 1 for --tp 1, or "
           "--devices 0,1 for --tp 2. When given together with --device they must agree on the "
           "primary device.\n"
           "       --rope selects the rotary regime (default native: the checkpoint\'s own RoPE and "
           "its registered 262144-position ceiling). --rope yarn applies YaRN frequency correction "
           "and raises the --max-context ceiling to --yarn-origin x --yarn-factor (at most "
           "1048576); --yarn-origin must equal the artifact\'s registered native capacity (262144) "
           "and defaults to it, --yarn-factor defaults to 4.0. YaRN works at either --tp width and "
           "is rejected with --vision or --spec dflash.\n"
           "       --no-cuda-graph runs decode eagerly. At --tp 2 that is the same two-stream "
           "forward pass with cross-device event synchronization, in place of one captured "
           "cross-device graph; it is the escape hatch if capture ever misbehaves, and it "
           "produces the same tokens.\n";
}

ServeOptions parse_serve_options(int argc, char** argv) {
    ServeOptions options;
    options.startup_argv.reserve(static_cast<std::size_t>(argc));
    bool redact_next = false;
    for (int i = 0; i < argc; ++i) {
        if (redact_next) {
            options.startup_argv.emplace_back("<redacted>");
            redact_next = false;
            continue;
        }
        options.startup_argv.emplace_back(argv[i] == nullptr ? "" : argv[i]);
        redact_next = options.startup_argv.back() == "--api-key" ||
                      options.startup_argv.back() == "--vision-api-key";
    }
    bool default_max_tokens_explicit = false;
    bool kv_capacity_explicit        = false;
    bool ram_kv_auto                 = false;
    bool pending_timeout_explicit    = false;
    bool device_explicit             = false;
    bool devices_explicit            = false;
    if (argc >= 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        options.help_requested = true;
        return options;
    }
    if (argc < 2) { throw std::invalid_argument("artifact path is required"); }
    options.artifact_path = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string arg    = argv[i];
        const auto require_value = [&](const char* flag) -> const char* {
            if (++i >= argc) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
            return argv[i];
        };
        if (arg == "--host") {
            options.host = require_value("--host");
        } else if (arg == "--port") {
            options.port = parse_nonnegative_int(require_value("--port"), "port");
        } else if (arg == "--api-key") {
            options.api_key = require_value("--api-key");
        } else if (arg == "--model-id") {
            options.model_id_override = require_value("--model-id");
            if (options.model_id_override->empty()) {
                throw std::invalid_argument("--model-id must not be empty");
            }
        } else if (arg == "--max-context") {
            options.max_context = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-context"), "max-context"));
        } else if (arg == "--rope") {
            options.rope_mode = parse_rope_mode(require_value("--rope"));
        } else if (arg == "--yarn-factor") {
            options.yarn_factor = parse_ratio(require_value("--yarn-factor"), "yarn-factor");
        } else if (arg == "--yarn-origin") {
            options.yarn_origin = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--yarn-origin"), "yarn-origin"));
        } else if (arg == "--kv-capacity") {
            options.kv_capacity  = parse_kv_capacity(require_value("--kv-capacity"));
            kv_capacity_explicit = true;
        } else if (arg == "--prefix-cache-tokens") {
            options.prefix_cache_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefix-cache-tokens"), "prefix-cache-tokens"));
        } else if (arg == "--volta-fast-decode") {
            options.volta_fast_decode = true;
        } else if (arg == "--qwen4-short-dense-attention") {
            options.qwen4_short_dense_attention = true;
        } else if (arg == "--qwen4-mtp4-draft-dense-attention") {
            options.qwen4_mtp4_draft_dense_attention = true;
        } else if (arg == "--qwen4-mtp4-target-dense-attention") {
            options.qwen4_mtp4_target_dense_attention = true;
        } else if (arg == "--qwen4-df2-row-prefill") {
            options.qwen4_df2_row_prefill = true;
        } else if (arg == "--qwen4-df2-long-context") {
            options.qwen4_df2_long_context = true;
        } else if (arg == "--qwen4-hcx-w16") {
            options.qwen4_hcx_w16 = true;
        } else if (arg == "--qwen4-mtp4-long-context") {
            options.qwen4_mtp4_long_context = true;
        } else if (arg == "--qwen4-mtp4-early-verify") {
            options.qwen4_mtp4_early_verify = true;
        } else if (arg == "--volta-long-attention") {
            options.volta_long_attention = true;
        } else if (arg == "--esp-vectors") {
            options.esp_vectors_path = require_value("--esp-vectors");
            if (options.esp_vectors_path.empty()) {
                throw std::invalid_argument("--esp-vectors requires a non-empty file path");
            }
        } else if (arg == "--esp-strength") {
            const float strength = parse_float_in(require_value("--esp-strength"), "esp-strength", 0, 1);
            if (strength == 0) { throw std::invalid_argument("--esp-strength must be in (0,1]"); }
            options.esp_strength = strength;
        } else if (arg == "--ram-kv-window") {
            const char* value = require_value("--ram-kv-window");
            ram_kv_auto = std::string_view(value) == "auto";
            options.ram_kv.gpu_tokens = ram_kv_auto ? 0U :
                static_cast<std::uint32_t>(parse_nonnegative_int(value, "ram-kv-window"));
            if (!ram_kv_auto && options.ram_kv.gpu_tokens == 0) {
                throw std::invalid_argument("RAM KV window must be positive or auto");
            }
        } else if (arg == "--ram-kv-ratio") {
            options.ram_kv.context_per_gpu_token = parse_ratio(require_value("--ram-kv-ratio"), "ram-kv-ratio");
        } else if (arg == "--ram-kv-budget-bytes") {
            options.ram_kv.budget_bytes = parse_u64(require_value("--ram-kv-budget-bytes"), "ram-kv-budget-bytes");
        } else if (arg == "--max-concurrency") {
            options.max_concurrency = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-concurrency"), "max-concurrency"));
        } else if (arg == "--max-pending-requests") {
            options.max_pending_requests = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--max-pending-requests"), "max-pending-requests"));
        } else if (arg == "--pending-timeout-ms") {
            options.pending_timeout_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--pending-timeout-ms"), "pending-timeout-ms"));
            pending_timeout_explicit = true;
        } else if (arg == "--prefill-chunk") {
            options.prefill_chunk = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefill-chunk"), "prefill-chunk"));
        } else if (arg == "--prefill-decode-rounds") {
            options.prefill_decode_rounds = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--prefill-decode-rounds"), "prefill-decode-rounds"));
        } else if (arg == "--prefill-decode-share") {
            options.prefill_decode_share = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--prefill-decode-share"), "prefill-decode-share"));
        } else if (arg == "--log-stats-interval-ms") {
            options.log_stats_interval_ms = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--log-stats-interval-ms"), "log-stats-interval-ms"));
        } else if (arg == "--max-request-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--max-request-mib"), "max-request-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--max-request-mib is out of range");
            }
            options.max_request_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-cache-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-cache-mib"), "media-cache-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-cache-mib is out of range");
            }
            options.media_cache_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-live-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-live-mib"), "media-live-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-live-mib is out of range");
            }
            options.media_live_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-preprocess-threads") {
            const int threads = parse_nonnegative_int(require_value("--media-preprocess-threads"),
                                                      "media-preprocess-threads");
            if (threads > 64) {
                throw std::invalid_argument("--media-preprocess-threads must be in [0,64]");
            }
            options.media_preprocess_threads = static_cast<std::uint32_t>(threads);
        } else if (arg == "--request-log-jsonl") {
            options.request_log_jsonl = require_value("--request-log-jsonl");
            if (options.request_log_jsonl.empty()) {
                throw std::invalid_argument("--request-log-jsonl must not be empty");
            }
        } else if (arg == "--response-store-max-records") {
            const int records = parse_nonnegative_int(require_value("--response-store-max-records"),
                                                      "response-store-max-records");
            if (records == 0) {
                throw std::invalid_argument("--response-store-max-records must be positive");
            }
            options.response_store_max_records = static_cast<std::size_t>(records);
        } else if (arg == "--response-store-max-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--response-store-max-mib"), "response-store-max-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--response-store-max-mib is out of range");
            }
            options.response_store_max_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--device") {
            options.device  = parse_nonnegative_int(require_value("--device"), "device");
            device_explicit = true;
        } else if (arg == "--tp") {
            options.tp = parse_tp(require_value("--tp"));
        } else if (arg == "--pp") {
            options.pp = parse_nonnegative_int(require_value("--pp"), "pp");
            if (options.pp != 1 && options.pp != 2) { throw std::invalid_argument("--pp must be 1 or 2"); }
        } else if (arg == "--pipeline-chunks") {
            options.pipeline_chunks = parse_nonnegative_int(require_value("--pipeline-chunks"), "pipeline-chunks");
            if (options.pipeline_chunks < 1 || options.pipeline_chunks > 8) {
                throw std::invalid_argument("--pipeline-chunks must be between 1 and 8");
            }
        } else if (arg == "--devices") {
            options.devices  = parse_devices(require_value("--devices"));
            devices_explicit = true;
        } else if (arg == "--storage-device") {
            options.storage_device = parse_nonnegative_int(require_value("--storage-device"),
                                                            "storage-device");
        } else if (arg == "--kv-dtype") {
            options.kv_cache = parse_kv_dtype(require_value("--kv-dtype"));
        } else if (arg == "--spec") {
            options.speculative.backend =
                product::parse_speculative_backend(require_value("--spec"));
        } else if (arg == "--draft-tokens") {
            options.speculative.draft_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--draft-tokens"), "draft-tokens"));
        } else if (arg == "--mtp-adaptive") {
            options.speculative.adaptive_mtp = true;
        } else if (arg == "--draft-selection") {
            options.speculative.selection_policy=product::parse_draft_selection_policy(require_value("--draft-selection"));
        } else if (arg == "--draft-selection-interval") {
            options.speculative.selection_interval=static_cast<std::uint32_t>(parse_nonnegative_int(require_value("--draft-selection-interval"),"draft-selection-interval"));
        } else if (arg == "--max-output-tokens") {
            options.max_output_tokens =
                parse_nonnegative_int(require_value("--max-output-tokens"), "max-output-tokens");
        } else if (arg == "--default-max-tokens") {
            options.default_max_tokens =
                parse_nonnegative_int(require_value("--default-max-tokens"), "default-max-tokens");
            default_max_tokens_explicit = true;
        } else if (arg == "--vision") {
            options.enable_vision = true;
        } else if (arg == "--vision-api-base-url") {
            options.vision_api_base_url = require_value("--vision-api-base-url");
            if (options.vision_api_base_url.empty()) {
                throw std::invalid_argument("--vision-api-base-url must not be empty");
            }
        } else if (arg == "--vision-api-model") {
            options.vision_api_model = require_value("--vision-api-model");
            if (options.vision_api_model.empty()) {
                throw std::invalid_argument("--vision-api-model must not be empty");
            }
        } else if (arg == "--vision-api-key") {
            options.vision_api_key = require_value("--vision-api-key");
        } else if (arg == "--vision-device") {
            const std::string selected = require_value("--vision-device");
            if (selected == "gpu") { options.vision_device = VisionDevice::Gpu; }
            else if (selected == "cpu") { options.vision_device = VisionDevice::Cpu; }
            else { throw std::invalid_argument("--vision-device must be gpu or cpu"); }
        } else if (arg == "--qwen4-vision-max-item-tokens") {
            options.qwen4_vision_max_item_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--qwen4-vision-max-item-tokens"), "qwen4-vision-max-item-tokens"));
        } else if (arg == "--vision-max-tokens") {
            options.vision_max_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--vision-max-tokens"), "vision-max-tokens"));
        } else if (arg == "--no-cuda-graph") {
            options.use_cuda_graph = false;
        } else if (arg == "--no-prefix-reuse") {
            options.allow_prefix_reuse = false;
        } else if (arg == "--lm-head-draft") {
            options.speculative.proposal_head = ProposalHead::Optimized;
        } else if (arg == "--no-thinking") {
            options.enable_thinking = false;
        } else if (arg == "--thinking-budget") {
            const int tokens = parse_nonnegative_int(require_value("--thinking-budget"), "thinking-budget");
            if (tokens == 0) { throw std::invalid_argument("--thinking-budget must be positive"); }
            options.thinking_budget = static_cast<std::uint32_t>(tokens);
        } else if (arg == "--preserve-thinking") {
            options.preserve_thinking = true;
        } else if (arg == "--cors") {
            options.enable_cors = true;
        } else if (arg == "--temperature") {
            options.sampling_overrides.temperature =
                parse_float_in(require_value("--temperature"), "temperature", 0.0f, 2.0f);
        } else if (arg == "--top-p") {
            options.sampling_overrides.top_p =
                parse_float_in(require_value("--top-p"), "top-p", 0.0f, 1.0f);
        } else if (arg == "--top-k") {
            options.sampling_overrides.top_k =
                parse_nonnegative_int(require_value("--top-k"), "top-k");
        } else if (arg == "--min-p") {
            options.sampling_overrides.min_p =
                parse_float_in(require_value("--min-p"), "min-p", 0.0f, 1.0f);
        } else if (arg == "--presence-penalty") {
            options.sampling_overrides.presence_penalty = parse_float_in(
                require_value("--presence-penalty"), "presence-penalty", -2.0f, 2.0f);
        } else if (arg == "--frequency-penalty") {
            options.sampling_overrides.frequency_penalty = parse_float_in(
                require_value("--frequency-penalty"), "frequency-penalty", -2.0f, 2.0f);
        } else if (arg == "--seed") {
            options.sampling_overrides.seed = parse_u64(require_value("--seed"), "seed");
        } else if (arg == "--greedy") {
            options.greedy = true;
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    if (ram_kv_auto) {
        const auto minimum = RamKvOptions::minimum_window(options.prefill_chunk,
            options.pp == 2 ? options.pipeline_chunks : 1U);
        options.ram_kv.gpu_tokens = options.ram_kv.resident_window(options.max_context, minimum);
    }
    if (!kv_capacity_explicit) {
        const auto ram_capacity = static_cast<std::uint64_t>(options.ram_kv.gpu_tokens) *
            options.max_concurrency;
        if (ram_capacity > std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument("RAM KV aggregate GPU capacity is too large");
        }
        options.kv_capacity = KvCapacityPolicy::explicit_capacity(
            options.ram_kv.gpu_tokens != 0 ? static_cast<std::uint32_t>(ram_capacity) : options.max_context);
    }
    if (!pending_timeout_explicit && options.ram_kv.gpu_tokens != 0 && options.max_concurrency > 1) {
        options.pending_timeout_ms = 600000;
    }
    if (devices_explicit) {
        if (options.devices.size() != static_cast<std::size_t>(options.tp * options.pp)) {
            throw std::invalid_argument("--devices must list exactly --tp * --pp device ids");
        }
        if (device_explicit && options.devices.front() != options.device) {
            throw std::invalid_argument("--device and --devices disagree on the primary device");
        }
        options.device = options.devices.front();
    } else if (options.tp * options.pp == 1) {
        options.devices = {options.device};
    }
    if (options.port <= 0 || options.port > 65535) {
        throw std::invalid_argument("--port must be in [1,65535]");
    }
    if (options.max_context == 0) { throw std::invalid_argument("--max-context must be positive"); }
    if (options.ram_kv.gpu_tokens == 0 && options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-context");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("--max-concurrency must be in [1,8]");
    }
    if (options.max_pending_requests == 0) {
        throw std::invalid_argument("--max-pending-requests must be positive");
    }
    if (options.pending_timeout_ms == 0) {
        throw std::invalid_argument("--pending-timeout-ms must be positive");
    }
    if (options.max_request_bytes == 0) {
        throw std::invalid_argument("--max-request-mib must be positive");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % 128 != 0) {
        throw std::invalid_argument("--prefill-chunk must be a positive multiple of 128");
    }
    if (options.prefill_decode_rounds == 0 || options.prefill_decode_rounds > 64) {
        throw std::invalid_argument("--prefill-decode-rounds must be between 1 and 64");
    }
    if (options.prefill_decode_share > 95) {
        throw std::invalid_argument("--prefill-decode-share must be at most 95");
    }
    product::validate_speculative_cli_options(options.speculative);
    if (options.esp_strength && options.esp_vectors_path.empty()) {
        throw std::invalid_argument("--esp-strength requires --esp-vectors");
    }
    if (!options.esp_vectors_path.empty() && !options.vision_api_base_url.empty()) {
        throw std::invalid_argument("ESP requires text-only serving");
    }
    if (options.vision_api_base_url.empty() != options.vision_api_model.empty() ||
        (!options.vision_api_key.empty() && options.vision_api_base_url.empty())) {
        throw std::invalid_argument("external Vision requires --vision-api-base-url and --vision-api-model");
    }
    if (!options.vision_api_base_url.empty() && options.enable_vision) {
        throw std::invalid_argument("external Vision and --vision select different encoders");
    }
    if (!options.enable_vision && options.vision_device == VisionDevice::Cpu) {
        throw std::invalid_argument("--vision-device cpu requires --vision");
    }
    if (options.qwen4_vision_max_item_tokens == 0 || options.qwen4_vision_max_item_tokens > kMaximumVisionTokenBudget) {
        throw std::invalid_argument("--qwen4-vision-max-item-tokens must be in [1,32768]");
    }
    if (options.vision_max_tokens == 0 || options.vision_max_tokens > kMaximumQwen4VisionTokenBudget) {
        throw std::invalid_argument("--vision-max-tokens must be in [1,65536]; the selected target may impose a lower limit");
    }
    if (options.speculative.backend == SpeculativeBackend::DFlash && options.enable_vision) {
        throw std::invalid_argument("--spec dflash cannot be combined with --vision");
    }
    if (default_max_tokens_explicit) {
        if (options.default_max_tokens <= 0) {
            throw std::invalid_argument("--default-max-tokens must be positive");
        }
    }
    if (options.max_output_tokens > 0 &&
        options.default_max_tokens > options.max_output_tokens) {
        if (default_max_tokens_explicit) {
            throw std::invalid_argument("--default-max-tokens exceeds --max-output-tokens");
        }
        options.default_max_tokens = options.max_output_tokens;
    }
    return options;
}

std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_id) {
    if (options.model_id_override.has_value()) { return *options.model_id_override; }
    if (artifact_model_id.empty()) {
        throw std::logic_error("loaded artifact model_id must not be empty");
    }
    return std::string(artifact_model_id);
}

} // namespace ninfer::serve
