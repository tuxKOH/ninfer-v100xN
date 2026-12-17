#include "ninfer_bench_support.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Json   = nlohmann::json;
namespace qb = ninfer::bench;

int fail(std::string_view message) {
    std::cerr << message << '\n';
    return 1;
}

int expect(bool value, std::string_view label) { return value ? 0 : fail(label); }

int expect_u32(std::uint32_t actual, std::uint32_t expected, std::string_view label) {
    if (actual == expected) { return 0; }
    std::cerr << label << " expected " << expected << ", got " << actual << '\n';
    return 1;
}

int expect_string(std::string_view actual, std::string_view expected, std::string_view label) {
    if (actual == expected) { return 0; }
    std::cerr << label << " expected `" << expected << "`, got `" << actual << "`\n";
    return 1;
}

int expect_near(double actual, double expected, std::string_view label) {
    if (std::abs(actual - expected) < 1e-6) { return 0; }
    std::cerr << label << " expected " << expected << ", got " << actual << '\n';
    return 1;
}

template <typename Exception, typename Fn>
int expect_throws(Fn&& fn, std::string_view label) {
    try {
        fn();
    } catch (const Exception&) { return 0; }
    return fail(std::string(label) + " did not throw");
}

qb::BenchOptions parse_for_test(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return qb::parse_args(static_cast<int>(argv.size()), argv.data());
}

int test_cli_contract() {
    int failures                  = 0;
    const qb::BenchOptions parsed = parse_for_test({
        "ninfer_bench",
        "--weights",
        "model.ninfer",
        "-p",
        "128,512",
        "-n",
        "64",
        "-pg",
        "2048,128",
        "-r",
        "3",
        "--warmup",
        "2",
        "--max-ctx",
        "4096",
        "--prefill-chunk",
        "128",
        "--kv-dtype",
        "int8",
        "--mtp-draft-tokens",
        "5",
        "--lm-head-draft",
        "--device",
        "1",
        "--no-cuda-graph",
        "--profile-measured",
        "--capture-generation",
        "--output",
        "json",
        "--output-file",
        "report.json",
    });

    failures += expect_string(parsed.artifact_path, "model.ninfer", "artifact path");
    failures += expect(parsed.n_prompt == std::vector<int>({128, 512}), "prompt list");
    failures += expect(parsed.n_gen == std::vector<int>({64}), "generation list");
    failures += expect(parsed.prompt_gen == std::vector<std::pair<int, int>>({{2048, 128}}),
                       "combined list");
    failures += expect(parsed.repetitions == 3 && parsed.warmup == 2, "repetition settings");
    failures += expect(parsed.max_context == std::optional<std::uint32_t>(4096), "max context");
    failures += expect(parsed.prefill_chunk == 128, "prefill chunk");
    failures += expect(parsed.kv_cache == ninfer::KvCacheStorage::Int8Group64, "INT8 KV");
    failures += expect(parsed.mtp_draft_tokens == 5, "MTP window");
    const auto dflash = parse_for_test({"ninfer_bench", "--weights", "model.ninfer", "--spec",
                                        "dflash", "--draft-tokens", "7", "--lm-head-draft"});
    failures += expect(dflash.speculative_backend == ninfer::SpeculativeBackend::DFlash &&
                           dflash.mtp_draft_tokens == 7,
                       "DFlash backend and window");
    failures += expect(dflash.draft_selection == ninfer::DraftSelectionPolicy::Fixed &&
                           dflash.draft_selection_interval == 512,
                       "benchmark proposer selection defaults");
    for (const std::string policy : {"acceptance", "throughput"}) {
        const auto adaptive = parse_for_test({"ninfer_bench", "--weights", "model.ninfer", "--spec",
                                               "dflash", "--draft-tokens", "7", "--draft-selection", policy,
                                               "--draft-selection-interval", "256"});
        failures += expect(adaptive.draft_selection == (policy == "acceptance" ?
                               ninfer::DraftSelectionPolicy::Acceptance : ninfer::DraftSelectionPolicy::Throughput) &&
                               adaptive.draft_selection_interval == 256,
                           "benchmark proposer selection options");
    }
    for (int drafts = 1; drafts <= 5; ++drafts) {
        failures += expect(parse_for_test({"ninfer_bench", "--weights", "model.ninfer", "--spec", "mtp",
                                             "--draft-tokens", std::to_string(drafts)}).mtp_draft_tokens == static_cast<unsigned>(drafts),
                           "ordinary MTP draft lengths 1..5 changed");
    }
    for (const auto& flags : {
            std::vector<std::string>{"--draft-selection", "throughput"},
            {"--spec", "mtp", "--draft-tokens", "4", "--draft-selection", "throughput"},
            {"--spec", "dflash", "--draft-tokens", "6", "--draft-selection", "acceptance"},
            {"--spec", "dflash", "--draft-tokens", "7", "--draft-selection", "invalid"},
            {"--draft-selection-interval", "0"}}) {
        failures += expect_throws<std::invalid_argument>([&] {
            std::vector<std::string> args{"ninfer_bench", "--weights", "model.ninfer"};
            args.insert(args.end(), flags.begin(), flags.end());
            (void)parse_for_test(std::move(args));
        }, "benchmark rejects unsupported adaptive proposer options");
    }
    failures +=
        expect(parsed.proposal_head == ninfer::ProposalHead::Optimized, "optimized proposal head");
    failures += expect(parsed.device == 1 && !parsed.use_cuda_graph, "device and graph settings");
    failures += expect(parsed.tp == 1 && parsed.devices == std::vector<int>{1},
                       "single-device selection resolves rank list");
    failures += expect(parsed.profile_measured, "profile-measured flag");
    failures += expect(parsed.capture_generation, "capture-generation flag");
    failures +=
        expect(parsed.output == qb::OutputFormat::Json && parsed.output_file == "report.json",
               "output settings");

    const auto defaults = qb::expand_tests(qb::BenchOptions{});
    failures +=
        expect(defaults.size() == 2 && defaults[0].label == "pp512" && defaults[1].label == "tg128",
               "default pp/tg matrix");
    failures += expect(qb::usage_text("ninfer_bench").find("artifact.ninfer") != std::string::npos,
                       "help names native artifact");
    failures += expect(qb::usage_text("ninfer_bench").find("--draft-selection") != std::string::npos &&
                           qb::usage_text("ninfer_bench").find("--draft-selection-interval") != std::string::npos,
                       "benchmark help includes adaptive proposer selection");
    failures += expect(parse_for_test({"ninfer_bench", "--help"}).help_requested, "help flag");

    const auto tp2 = parse_for_test({"ninfer_bench", "--weights", "model.ninfer", "--devices",
                                    "1,0", "--tp", "2", "--device", "1"});
    const auto pp2 = parse_for_test({"ninfer_bench", "--weights", "model.ninfer", "--pp", "2",
                                    "--devices", "1,0", "--pipeline-chunks", "4"});
    failures += expect(pp2.tp == 1 && pp2.pp == 2 && pp2.pipeline_chunks == 4 &&
                           pp2.devices == std::vector<int>({1, 0}), "PP2 benchmark geometry");
    const auto ram = parse_for_test({"ninfer_bench", "--weights", "model.ninfer", "--ram-kv-window", "98304"});
    failures += expect(parse_for_test({"ninfer_bench", "--weights", "model.ninfer",
                                       "--volta-long-attention"}).volta_long_attention &&
                           !parsed.volta_long_attention,
                       "benchmark Volta long attention must be explicit and disabled by default");
    failures += expect(parse_for_test({"ninfer_bench", "--weights", "model.ninfer",
                                       "--volta-fast-decode"}).volta_fast_decode &&
                           !parsed.volta_fast_decode,
                       "benchmark fast numeric profile must be explicit and disabled by default");
    failures += expect(ram.ram_kv.gpu_tokens == 98304 && parsed.ram_kv.gpu_tokens == 0,
                       "RAM KV benchmark window is explicit and off by default");
    failures += expect_near(ram.ram_kv.context_per_gpu_token, 1.7, "default RAM KV ratio");
    const auto fixed_ram = parse_for_test({"ninfer_bench", "--weights", "model.ninfer",
                                           "--ram-kv-window", "131072", "--ram-kv-ratio", "1"});
    failures += expect_near(fixed_ram.ram_kv.context_per_gpu_token, 1.0, "fixed RAM KV window");
    for (const std::string ratio : {"0.9", "65", "nan", "inf", "1junk", ""}) {
        failures += expect_throws<std::invalid_argument>([&] {
            (void)parse_for_test({"ninfer_bench", "--weights", "model.ninfer", "--ram-kv-ratio", ratio});
        }, "invalid RAM KV ratio");
    }
    failures += expect(tp2.tp == 2 && tp2.device == 1 && tp2.devices == std::vector<int>({1, 0}),
                       "TP2 preserves rank order and primary device");
    const auto tp4 = parse_for_test({"ninfer_bench", "--weights", "model.ninfer", "--tp", "4",
                                    "--devices", "3,1,0,2"});
    failures += expect(tp4.tp == 4 && tp4.device == 3 &&
                           tp4.devices == std::vector<int>({3, 1, 0, 2}),
                       "TP4 preserves rank order and primary device");
    const auto selected = parse_for_test(
        {"ninfer_bench", "--weights", "model.ninfer", "--devices", "2"});
    failures += expect(selected.tp == 1 && selected.device == 2 &&
                           selected.devices == std::vector<int>{2},
                       "single explicit rank resolves primary device");
    for (const std::vector<std::string>& flags :
         std::vector<std::vector<std::string>>{{"--tp", "2"},
                                               {"--tp", "3"},
                                               {"--tp", "4", "--devices", "0,1,2,2"},
                                               {"--devices", "0,1"},
                                               {"--tp", "2", "--devices", "0"},
                                               {"--tp", "2", "--devices", "0,0"},
                                               {"--tp", "2", "--devices", "0,"},
                                               {"--tp", "2", "--devices", "0,-1"},
                                               {"--tp", "2", "--devices", "0,1,2"},
                                               {"--tp", "2", "--devices", "1,0", "--device", "0"}}) {
        failures += expect_throws<std::invalid_argument>(
            [&] {
                std::vector<std::string> args{"ninfer_bench", "--weights", "model.ninfer"};
                args.insert(args.end(), flags.begin(), flags.end());
                (void)parse_for_test(std::move(args));
            },
            "invalid tensor-parallel device selection");
    }

    failures += expect_throws<std::invalid_argument>([] { (void)parse_for_test({"ninfer_bench"}); },
                                                     "missing artifact");
    failures += expect_throws<std::invalid_argument>(
        [] {
            (void)parse_for_test(
                {"ninfer_bench", "--weights", "model.ninfer", "--capture-generation"});
        },
        "generation capture needs a JSON report");
    failures += expect_throws<std::invalid_argument>(
        [] {
            (void)parse_for_test({"ninfer_bench", "--weights", "model.ninfer", "--lm-head-draft"});
        },
        "optimized head without MTP");
    failures += expect_throws<std::invalid_argument>(
        [] {
            (void)parse_for_test(
                {"ninfer_bench", "--weights", "model.ninfer", "--mtp-draft-tokens", "6"});
        },
        "unsupported MTP window");
    failures += expect_throws<std::invalid_argument>(
        [] {
            (void)parse_for_test({"ninfer_bench", "--weights", "model.ninfer", "--spec", "dflash",
                                  "--draft-tokens", "8"});
        },
        "unsupported DFlash window");
    failures += expect_throws<std::invalid_argument>(
        [] {
            (void)parse_for_test(
                {"ninfer_bench", "--weights", "model.ninfer", "--prefill-chunk", "129"});
        },
        "misaligned prefill chunk");
    failures += expect_throws<std::invalid_argument>(
        [] {
            (void)parse_for_test(
                {"ninfer_bench", "--weights", "model.ninfer", "--kv-dtype", "fp8"});
        },
        "unsupported KV storage");
    return failures;
}

int test_measurement_contract() {
    int failures = 0;
    const qb::BenchTest pp{qb::TestKind::Prefill, 512, 0, "pp512"};
    const qb::BenchTest tg{qb::TestKind::Decode, 0, 128, "tg128"};
    const qb::BenchTest combined{qb::TestKind::PrefillDecode, 2048, 128, "pp2048+tg128"};

    failures += expect_u32(pp.requested_output_tokens(), 1, "pp begin output");
    failures += expect_u32(tg.requested_output_tokens(), 129, "tg begin plus G outputs");
    failures +=
        expect_u32(combined.requested_output_tokens(), 129, "combined begin plus G outputs");
    failures += expect_u32(pp.required_context(0), 512, "pp context");
    failures += expect_u32(pp.required_context(5), 522, "MTP pp context");
    failures += expect_u32(tg.required_context(0), 129, "tg context");
    failures += expect_u32(tg.required_context(5), 139, "MTP tg context");
    failures += expect_u32(combined.required_context(5), 2186, "MTP combined context");
    failures += expect_u32(qb::decode_graph_prime_output_tokens(5), 13, "MTP graph-prime outputs");
    failures +=
        expect_u32(qb::decode_graph_prime_required_context(5), 23, "MTP graph-prime context");

    const std::vector<qb::BenchTest> matrix = {pp, tg, combined};
    failures +=
        expect_u32(qb::resolve_max_context(matrix, std::nullopt, 5, true), 2186, "auto context");
    failures +=
        expect_u32(qb::resolve_max_context(matrix, std::optional<std::uint32_t>(4096), 5, true),
                   4096, "explicit context");
    failures += expect_throws<std::invalid_argument>(
        [&] { (void)qb::resolve_max_context(matrix, std::optional<std::uint32_t>(2048), 5, true); },
        "undersized context");
    return failures;
}

ninfer::GenerationTimings timings(double prepare, double prefill, double decode, double total) {
    return {.prepare_seconds = prepare,
            .first_token_seconds = prepare + prefill,
            .vision_seconds  = 0.0,
            .prefill_seconds = prefill,
            .decode_seconds  = decode,
            .total_seconds   = total};
}

ninfer::SpeculativeStats speculative(std::uint64_t rounds, std::uint64_t drafted,
                                     std::uint64_t accepted, std::uint64_t fallback,
                                     std::vector<std::uint64_t> per_position) {
    return {.enabled               = true,
            .draft_window          = 5,
            .rounds                = rounds,
            .drafted_tokens        = drafted,
            .accepted_tokens       = accepted,
            .fallback_steps        = fallback,
            .accepted_per_position = std::move(per_position)};
}

std::vector<qb::TestResult> sample_results() {
    qb::TestResult pp;
    pp.test = {qb::TestKind::Prefill, 512, 0, "pp512"};
    pp.reps = {{timings(0.01, 0.5, 0.0, 0.52), speculative(0, 0, 0, 0, {0, 0, 0, 0, 0}), 1},
               {timings(0.02, 0.25, 0.0, 0.28), speculative(0, 0, 0, 0, {0, 0, 0, 0, 0}), 1}};
    pp.workspace_peak_bytes           = 5ULL * 1024ULL * 1024ULL * 1024ULL;
    pp.workspace_allocator_peak_bytes = 4ULL * 1024ULL * 1024ULL;

    qb::TestResult tg;
    tg.test = {qb::TestKind::Decode, 0, 3, "tg3"};
    tg.reps = {{timings(0.01, 0.1, 0.5, 0.62), speculative(1, 5, 5, 0, {1, 1, 1, 1, 1}), 4},
               {timings(0.02, 0.1, 1.0, 1.13), speculative(0, 0, 0, 3, {0, 0, 0, 0, 0}), 4}};
    tg.reps[0].generation = qb::CapturedGeneration{
        {123, 248044, 248044, 42}, "code: \"x\"\n<|im_end|><|im_end|>", ""};
    tg.workspace_peak_bytes           = 1024ULL * 1024ULL;
    tg.workspace_allocator_peak_bytes = 512ULL * 1024ULL;
    return {std::move(pp), std::move(tg)};
}

qb::BenchEnvironment sample_environment() {
    qb::BenchEnvironment env;
    env.gpu_name                          = "RTX 5090";
    env.cuda_runtime_version              = "13.1";
    env.cuda_driver_version               = "590.1";
    env.device_id                         = 1;
    env.tp                                = 2;
    env.devices                           = {1, 0};
    env.artifact_path                     = "model.ninfer";
    env.artifact_file_size_bytes          = 17500000000ULL;
    env.load                              = {.target               = "qwen3_6_27b",
                                             .weights_id           = "groupwise-int",
                                             .load_seconds         = 2.5,
                                             .upload_seconds       = 2.0,
                                             .artifact_bytes_read  = 17500000000ULL,
                                             .host_to_device_bytes = 17400000000ULL,
                                             .peak_staging_bytes   = 134217728ULL,
                                             .tensor_count         = 1118,
                                             .resource_count       = 6};
    env.memory.device                     = 0;
    env.memory.max_context                = 4096;
    env.memory.kv_capacity                = 8192;
    env.memory.kv_cache                   = ninfer::KvCacheStorage::Int8Group64;
    env.memory.cuda_graph_rank_observed_bytes = {1200,1300,0,0};
    env.memory.weights                    = {17400000000ULL, 17400000000ULL, 17400000000ULL};
    env.memory.sequence                   = {2000000000ULL, 1900000000ULL, 1900000000ULL};
    env.memory.workspace                  = {100000000ULL, 0, 0};
    env.memory.request_transient          = {50000000ULL, 0, 40000000ULL};
    env.memory.cuda_graph_allowance_bytes = 150000000ULL;
    env.memory.kv_payload_bytes           = 123456ULL;
    env.max_context                       = 4096;
    env.prefill_chunk                     = 1024;
    env.ram_kv_context_per_gpu_token       = 1.0;
    env.kv_cache                          = ninfer::KvCacheStorage::Int8Group64;
    env.speculative_backend               = ninfer::SpeculativeBackend::Mtp;
    env.mtp_draft_tokens                  = 5;
    env.proposal_head                     = ninfer::ProposalHead::Optimized;
    env.volta_long_attention              = true;
    env.volta_fast_decode                 = true;
    env.use_cuda_graph                    = true;
    env.decode_graph_primed               = true;
    env.decode_graph_prime_output_tokens  = 13;
    env.repetitions                       = 2;
    env.warmup                            = 1;
    env.corpus_path                       = "bench/fixtures/bench_corpus.ids";
    env.corpus_tokens                     = 65536;
    return env;
}

int test_report_contract() {
    int failures                   = 0;
    const qb::BenchEnvironment env = sample_environment();
    const auto results             = sample_results();
    Json report;
    try {
        report = Json::parse(qb::format_json(
            env, "ninfer_bench --weights model.ninfer --mtp-draft-tokens 5", results));
    } catch (const nlohmann::json::exception& error) {
        return fail(std::string("invalid benchmark JSON: ") + error.what());
    }

    failures += expect(report.at("schema_version") == 15, "report schema v15");
    failures += expect(report.at("environment").at("pp") == 1, "report actual PP degree");
    failures += expect(report.at("memory").at("devices").size() == 2,
                       "report memory on every compute device");
    failures += expect(report.at("artifact_type") == "ninfer_bench_report", "report identity");
    failures += expect(report.at("environment").at("tp") == 2, "report actual TP width");
    failures += expect(report.at("environment").at("devices") == Json({1, 0}),
                       "report ordered CUDA devices");
    failures += expect(report.at("environment").at("device_id") == 1,
                       "report primary CUDA device");
    failures += expect(report.at("artifact").at("path") == "model.ninfer", "artifact path");
    failures += expect(report.at("load").at("target") == "qwen3_6_27b", "load target");
    failures += expect(report.at("load").at("weights_id") == "groupwise-int", "load weights id");
    failures +=
        expect(report.at("load").at("host_to_device_bytes") == 17400000000ULL, "load H2D bytes");
    failures += expect(report.at("memory").at("kv_cache") == "int8-group64", "memory KV");
    failures += expect(report.at("memory").at("kv_capacity") == 8192, "memory KV capacity");
    failures += expect(report.at("memory").at("cuda_graph_rank_observed_bytes") == Json({1200,1300}),
                       "graph residency reports exactly the active ranks");
    failures += expect(report.at("memory").at("workspace").at("capacity_bytes") == 100000000ULL,
                       "workspace capacity");
    failures +=
        expect(report.at("memory").at("request_transient").at("capacity_bytes") == 50000000ULL,
               "request transient capacity");
    failures += expect(report.at("memory").at("cuda_graph_allowance_bytes") == 150000000ULL,
                       "CUDA Graph allowance");
    failures += expect(report.at("memory").at("kv_payload_bytes") == 123456ULL, "KV payload");
    failures += expect(report.at("config").at("proposal_head") == "optimized", "proposal head");
    failures += expect(report.at("config").at("volta_fast_decode") == true,
                       "experimental numerical profile in JSON");
    failures += expect(report.at("config").at("ram_kv_context_per_gpu_token") == 1.0,
                       "JSON records the actual RAM KV resident ratio");
    failures += expect(report.at("config").at("volta_long_attention") == true,
                       "JSON records the attention implementation profile");
    failures += expect(report.at("config").at("speculative_backend") == "mtp" &&
                           report.at("config").at("mtp_draft_tokens") == 5,
                       "speculative configuration");
    failures += expect(report.at("config").at("decode_graph_prime").at("output_tokens") == 13,
                       "graph prime output count");

    const Json& pp = report.at("tests").at(0);
    failures +=
        expect(pp.at("kind") == "pp" && pp.at("requested_output_tokens") == 1, "pp request shape");
    failures += expect_near(pp.at("prefill_tok_s_mean").get<double>(), 1536.0, "pp throughput");
    failures += expect(pp.at("decode_output_tok_s_mean").is_null(), "pp decode is null");
    failures += expect(pp.at("workspace_peak_bytes") == 5ULL * 1024ULL * 1024ULL * 1024ULL,
                       "pp workspace peak");
    failures += expect(pp.at("workspace_allocator_peak_bytes") == 4ULL * 1024ULL * 1024ULL,
                       "pp allocator workspace peak");

    const Json& tg = report.at("tests").at(1);
    failures +=
        expect(tg.at("kind") == "tg" && tg.at("requested_output_tokens") == 4, "tg request shape");
    failures += expect_near(tg.at("decode_output_tok_s_mean").get<double>(), 4.5,
                            "decode output throughput");
    failures += expect_near(tg.at("decode_engine_tok_s_mean").get<double>(), 7.5,
                            "decode engine throughput");
    failures += expect(tg.at("speculative").at("rounds") == 1, "speculative rounds");
    failures += expect(tg.at("speculative").at("fallback_steps") == 3, "speculative fallbacks");
    failures += expect_near(tg.at("speculative").at("acceptance_rate").get<double>(), 1.0,
                            "speculative acceptance");
    failures += expect(tg.at("speculative").at("accepted_per_position").size() == 5,
                       "per-position acceptance");
    failures +=
        expect(tg.at("reps").at(0).at("generated_output_tokens") == 4, "rep generated tokens");
    failures += expect(tg.at("reps").at(0).at("decode_engine_tokens") == 6, "rep engine tokens");
    failures += expect_near(tg.at("reps").at(0).at("timings").at("decode_seconds").get<double>(),
                            0.5, "rep GenerationTimings");
    failures += expect_near(
        tg.at("reps").at(0).at("timings").at("first_token_seconds").get<double>(),
        0.11, "first-token latency retained for decode wall-time comparisons");
    failures += expect(tg.at("reps").at(0).at("speculative").at("drafted_tokens") == 5,
                       "rep SpeculativeStats");
    const Json& generation = tg.at("reps").at(0).at("generation");
    failures += expect(generation.at("token_ids") == Json({123, 248044, 248044, 42}),
                       "captured output preserves repeated special-token IDs");
    failures += expect(generation.at("content") == "code: \"x\"\n<|im_end|><|im_end|>" &&
                           generation.at("reasoning") == "",
                       "captured output text round-trips JSON escaping");
    failures += expect(generation.at("finish_reason") == "output_limit" &&
                           generation.at("model_stops_enabled") == false,
                       "fixed-length generation explicitly identifies disabled model stops");
    failures += expect(!tg.at("reps").at(1).contains("generation"),
                       "uncaptured repetition omits generation payload");
    auto pipeline = env;
    pipeline.tp = 1;
    pipeline.pp = 2;
    pipeline.pipeline_chunks = 8;
    pipeline.load.devices[0].device = 1;
    pipeline.load.devices[0].weights_bytes = 100;
    pipeline.load.devices[1].device = 0;
    pipeline.load.devices[1].weights_bytes = 200;
    const auto pp_report = Json::parse(qb::format_json(pipeline, "ninfer_bench --pp 2", results));
    failures += expect(pp_report.at("environment").at("tp") == 1 &&
                           pp_report.at("environment").at("pp") == 2 &&
                           pp_report.at("environment").at("pipeline_chunks") == 8,
                       "report distinguishes PP2 from TP2");
    const auto& device_memory = pp_report.at("memory").at("devices");
    failures += expect(device_memory.size() == 2 && device_memory[0]["device"] == 1 &&
                           device_memory[1]["device"] == 0 &&
                           device_memory[0]["weights_bytes"] == 100 &&
                           device_memory[1]["weights_bytes"] == 200,
                       "PP report preserves asymmetric per-device weight ownership");
    failures += expect(pp_report.at("memory").at("cuda_graph_rank_observed_bytes") ==
                           Json({1200, 1300}), "PP report includes both graph devices");
    return failures;
}

int test_human_and_csv_reports() {
    int failures                   = 0;
    const qb::BenchEnvironment env = sample_environment();
    const auto results             = sample_results();
    const std::string table        = qb::format_table(env, results);
    failures += expect(table.find("qwen3_6_27b") != std::string::npos, "table target");
    failures += expect(table.find("groupwise-int") != std::string::npos, "table weights id");
    failures += expect(table.find("model.ninfer") != std::string::npos, "table artifact");
    failures += expect(table.find("tp=2 pp=1 devices=1,0") != std::string::npos,
                       "table identifies both devices");
    failures +=
        expect(table.find("proposal_head=optimized") != std::string::npos, "table proposal head");
    failures +=
        expect(table.find("decode eng t/s") != std::string::npos, "table engine throughput");
    failures += expect(table.find("work peak") != std::string::npos, "table workspace peak");

    const std::string csv = qb::format_csv(env, results);
    failures += expect(csv.starts_with("label,kind,n_prompt,n_gen,target,weights_id"),
                       "CSV identity columns");
    failures += expect(csv.find("weights_id,tp,pp,pipeline_chunks,devices,") != std::string::npos,
                       "CSV tensor-parallel columns");
    failures += expect(csv.find(",2,1,1,\"1,0\",") != std::string::npos,
                       "CSV device list remains one quoted field");
    for (const std::string_view field :
         {"proposal_head", "volta_long_attention", "volta_fast_decode", "kv_payload_bytes", "load_host_to_device_bytes",
          "request_transient_capacity_bytes", "cuda_graph_allowance_bytes", "workspace_peak_bytes",
          "workspace_allocator_peak_bytes", "spec_acceptance_rate", "decode_output_tok_s_mean",
          "decode_engine_tok_s_mean", "total_seconds_mean"}) {
        failures += expect(csv.find(field) != std::string::npos,
                           std::string("CSV field ") + std::string(field));
    }
    failures += expect(std::count(csv.begin(), csv.end(), '\n') == 3, "CSV header plus two rows");
    return failures;
}

int test_adaptive_report_contract() {
    auto env = sample_environment();
    env.speculative_backend = ninfer::SpeculativeBackend::DFlash;
    env.mtp_draft_tokens = 7;
    env.draft_selection = ninfer::DraftSelectionPolicy::Throughput;
    env.draft_selection_interval = 256;
    auto results = sample_results();
    auto& first = results[1].reps[0].speculative;
    first.proposer_rounds = {1, 2};
    first.proposer_committed_tokens = {3, 8};
    first.proposer_wall_seconds = {0.125, 0.25};
    first.proposer_switches = 2;
    first.selection_probe_rounds = 2;
    auto& second = results[1].reps[1].speculative;
    second.proposer_rounds = {4, 5};
    second.proposer_committed_tokens = {9, 16};
    second.proposer_wall_seconds = {0.5, 0.75};
    second.proposer_switches = 3;
    second.selection_probe_rounds = 4;
    const Json report = Json::parse(qb::format_json(env, "adaptive", results));
    int failures = 0;
    failures += expect(report.at("config").at("draft_selection") == "throughput" &&
                           report.at("config").at("draft_selection_interval") == 256,
                       "benchmark records active proposer policy");
    const auto& spec = report.at("tests").at(1).at("speculative");
    failures += expect(spec.at("proposer_order") == Json({"mtp4", "dflash2-7"}) &&
                           spec.at("proposer_rounds") == Json({5, 7}) &&
                           spec.at("proposer_committed_tokens") == Json({12, 24}) &&
                           spec.at("proposer_wall_seconds") == Json({0.625, 1.0}) &&
                           spec.at("proposer_switches") == 5 && spec.at("selection_probe_rounds") == 6,
                       "benchmark sums proposer measurements across repetitions");
    failures += expect(report.at("tests").at(1).at("reps").at(0).at("speculative").at("proposer_rounds") == Json({1, 2}),
                       "benchmark retains per-repetition proposer measurements");
    const auto& ordinary = report.at("tests").at(0).at("speculative");
    failures += expect(ordinary.at("proposer_rounds") == Json({0, 0}) &&
                           ordinary.at("proposer_switches") == 0,
                       "non-adaptive reports have explicit zero selection counters");
    failures += expect(qb::format_table(env, results).find("draft_selection=throughput draft_selection_interval=256") != std::string::npos,
                       "human report identifies adaptive policy");
    const auto csv = qb::format_csv(env, results);
    failures += expect(csv.find("mtp4_proposer_rounds,dflash2_7_proposer_rounds") != std::string::npos &&
                           csv.find("throughput,256") != std::string::npos,
                       "CSV names proposer columns and selected policy");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_cli_contract();
    failures += test_measurement_contract();
    failures += test_report_contract();
    failures += test_human_and_csv_reports();
    failures += test_adaptive_report_contract();
    return failures == 0 ? 0 : fail("ninfer_bench support contract failed");
}
