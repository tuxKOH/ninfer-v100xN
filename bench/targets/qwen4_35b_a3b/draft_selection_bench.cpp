// Complete mixed-task comparison. All inference uses the public Engine API.
#include "ninfer/engine.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
constexpr ninfer::TokenId model_stop = 248044, turn_stop = 248046;
constexpr std::string_view w16_weights =
    "nvfp4-w8g128-n8k16-w13k32-mtp-w2k4-hcx-w16-draft";

struct Options {
    std::filesystem::path model, workload, output;
    std::string mode;
    std::uint32_t selection_interval = 512, warmup_tokens = 16;
    std::uint32_t capacity = 262144, chunk = 4096;
    bool warmup = true, row_prefill = false, short_dense = false, long_context = false, mtp_long_context = false;
};

void require(bool condition, std::string_view message) {
    if (!condition) throw std::invalid_argument(std::string(message));
}

Options parse(int argc, char** argv) {
    Options options;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--help") {
            std::cout << "Usage: ninfer_qwen4_draft_selection_bench --model MODEL.ninfer "
                         "--workload mixed-v2-prepared.json --output REPORT.json "
                         "--mode mtp|fixed|acceptance|throughput|phase|phase-probe "
                         "[--capacity N] [--chunk N] [--selection-interval N] [--no-warmup | --warmup-tokens N] [--row-prefill] [--short-dense] [--long-context | --mtp-long-context]\n"
                         "TP4 devices 0,1,2,3; W16/Fast/Q8; default capacity 262144; chunk 4096.\n"
                         "One Engine per mode; every frozen task runs to model stop or its "
                         "configured output limit, without intervention. Default warmup: "
                         "first task, 16 output tokens, excluded from scores.\n";
            std::exit(0);
        }
        require(seen.insert(flag).second, "duplicate option");
        if (flag == "--mtp-long-context") { options.mtp_long_context = true; continue; }
        if (flag == "--long-context") { options.long_context = true; continue; }
        if (flag == "--row-prefill") { options.row_prefill = true; continue; }
        if (flag == "--short-dense") { options.short_dense = true; continue; }
        if (flag == "--no-warmup") { options.warmup = false; continue; }
        require(i + 1 < argc, "option requires a value");
        const std::string value = argv[++i];
        if (flag == "--model") options.model = value;
        else if (flag == "--workload") options.workload = value;
        else if (flag == "--output") options.output = value;
        else if (flag == "--mode") options.mode = value;
        else if (flag == "--selection-interval" || flag == "--warmup-tokens" || flag == "--capacity" || flag == "--chunk") {
            require(!value.empty() && value.find_first_not_of("0123456789") == std::string::npos,
                    "selection interval must be a positive uint32");
            const auto number = std::stoull(value);
            require(number > 0 && number <= UINT32_MAX, "selection interval must be a positive uint32");
            if (flag == "--capacity") options.capacity = static_cast<std::uint32_t>(number);
            else if (flag == "--chunk") options.chunk = static_cast<std::uint32_t>(number);
            else if (flag == "--warmup-tokens") options.warmup_tokens = static_cast<std::uint32_t>(number);
            else options.selection_interval = static_cast<std::uint32_t>(number);
        } else throw std::invalid_argument("unknown option: " + flag);
    }
    require(!options.model.empty() && !options.workload.empty() && !options.output.empty(),
            "--model, --workload and --output are required");
    require(options.capacity <= 1048576 && options.chunk >= 8 && options.chunk <= 8192,
            "capacity must be at most 1048576; chunk must be 8..8192");
    require(options.mode == "mtp" || options.mode == "fixed" || options.mode == "acceptance" ||
            options.mode == "throughput" || options.mode == "phase" || options.mode == "phase-probe", "--mode must be mtp, fixed, acceptance, throughput, phase or phase-probe");
    require(!options.mtp_long_context || (options.mode != "fixed" && !options.long_context && !options.row_prefill),
            "--mtp-long-context requires native/adaptive MTP4 without DF2-only options");
    require(!std::filesystem::exists(options.output), "output already exists; use a new report path");
    return options;
}

Json read_json(const std::filesystem::path& path) {
    std::ifstream input(path);
    require(bool(input), "cannot read workload JSON");
    return Json::parse(input);
}

void save(const std::filesystem::path& path, const Json& report) {
    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
    const auto temporary = path.string() + ".partial";
    std::ofstream output(temporary);
    output << report.dump(2, ' ', false, Json::error_handler_t::replace) << '\n';
    output.close();
    if (!output) throw std::runtime_error("cannot write benchmark report");
    std::filesystem::rename(temporary, path);
}

const char* finish_name(ninfer::FinishReason reason) {
    switch (reason) {
    case ninfer::FinishReason::None: return "none";
    case ninfer::FinishReason::OutputLimit: return "length";
    case ninfer::FinishReason::ContextCapacity: return "context_capacity";
    case ninfer::FinishReason::StopToken: return "stop";
    case ninfer::FinishReason::StopString: return "stop_string";
    case ninfer::FinishReason::Cancelled: return "cancelled";
    }
    throw std::logic_error("unknown finish reason");
}

Json speculative_json(const ninfer::SpeculativeStats& stats) {
    return {{"draft_window", stats.draft_window}, {"rounds", stats.rounds},
        {"drafted_tokens", stats.drafted_tokens}, {"accepted_tokens", stats.accepted_tokens},
        {"fallback_steps", stats.fallback_steps}, {"accepted_per_position", stats.accepted_per_position},
        {"proposer_order", {"mtp4", "dflash2-7"}}, {"proposer_rounds", stats.proposer_rounds},
        {"proposer_committed_tokens", stats.proposer_committed_tokens},
        {"proposer_wall_seconds", stats.proposer_wall_seconds},
        {"proposer_switches", stats.proposer_switches},
        {"selection_probe_rounds", stats.selection_probe_rounds}};
}

ninfer::RequestOptions request_options(const Json& sampling) {
    const bool thinking = sampling.at("enable_thinking").get<bool>();
    const int budget = sampling.at("max_completion_tokens");
    require(sampling.at("temperature") == 0 && sampling.at("thinking_budget").is_null() &&
                budget >= 2 && budget <= 65536, "expected greedy decoding with 2..65536 tokens");
    require(!thinking || sampling.at("reasoning_effort") == "xhigh", "expected XHigh or no reasoning");
    ninfer::RequestOptions request;
    request.execution.sampling.temperature = sampling.at("temperature").get<float>();
    request.execution.sampling.presence_penalty = 0;
    request.execution.sampling.frequency_penalty = 0;
    request.execution.sampling.seed = 0; // Matches the frozen 1Cat control.
    request.execution.requested_output_tokens = sampling.at("max_completion_tokens");
    request.execution.allow_prefix_reuse = false;
    request.execution.thinking_budget = std::nullopt;
    request.output.raw = true; // Consume the already formatted prompt verbatim.
    request.stop.include_model_defaults = false;
    if (!sampling.value("ignore_eos", false)) request.stop.token_ids = {model_stop, turn_stop};
    request.stop.publish_stop_token = false;
    return request;
}

Json generate(ninfer::Engine& engine, const Json& task, ninfer::RequestOptions request,
              bool scored) {
    const auto ids = task.at("prompt_token_ids").get<std::vector<ninfer::TokenId>>();
    const auto started = Clock::now();
    auto prompt = engine.prepare_tokens(ids, false);
    auto result = engine.generate(std::move(prompt), request);
    const auto ended = Clock::now();
    const auto host_seconds = std::chrono::duration<double>(ended - started).count();
    const auto count = result.generated_token_ids.size();
    const auto timed_tokens = count ? count - 1 : 0;
    const auto decode_wall = result.timings.total_seconds - result.timings.first_token_seconds;
    require(result.reused_prompt_tokens == 0, "cold workload unexpectedly reused a prefix");
    require(count <= request.execution.requested_output_tokens, "output exceeded frozen budget");
    require(!scored || (count > 1 && decode_wall > 0), "scored request has no decode interval");
    const auto close = result.content.find("</think>");
    const bool thinking_ended = close != std::string::npos;
    const bool opened_thinking = ids.back() == 248068;
    const auto reasoning = thinking_ended ? result.content.substr(0, close) :
                           opened_thinking ? result.content : std::string{};
    const auto content = thinking_ended ? result.content.substr(close + 8) :
                         opened_thinking ? std::string{} : result.content;
    const auto stop_count = std::count_if(result.generated_token_ids.begin(), result.generated_token_ids.end(),
        [](auto id){return id==model_stop || id==turn_stop;});
    const bool truncated = result.finish_reason == ninfer::FinishReason::OutputLimit ||
                           result.finish_reason == ninfer::FinishReason::ContextCapacity;
    const auto& timing = result.timings;
    return {{"id", task.at("id")}, {"scored", scored}, {"prompt_tokens", ids.size()},
        {"prompt_token_ids", ids}, {"requested_output_tokens", request.execution.requested_output_tokens},
        {"output_tokens", count}, {"timed_output_tokens", timed_tokens},
        {"nonterminal_output_tokens", count - stop_count}, {"stop_token_present", stop_count != 0},
        {"ids", result.generated_token_ids}, {"raw_text", result.content},
        {"reasoning", reasoning}, {"content", content}, {"thinking_ended", thinking_ended},
        {"content_nonempty", !content.empty()}, {"truncated", truncated},
        {"semantic_quality_evaluated", false}, {"finish_reason", finish_name(result.finish_reason)},
        {"finish_reason_code", static_cast<int>(result.finish_reason)}, {"reused_tokens", result.reused_prompt_tokens},
        {"first_token_s", timing.first_token_seconds}, {"total_s", timing.total_seconds},
        {"decode_wall_s", decode_wall}, {"host_request_s", host_seconds},
        {"committed_wall_tok_s", decode_wall > 0 ? timed_tokens / decode_wall : 0.0},
        {"host_request_tok_s", host_seconds > 0 ? count / host_seconds : 0.0},
        {"timings", {{"prepare_s", timing.prepare_seconds}, {"prefill_s", timing.prefill_seconds},
                     {"vision_s", timing.vision_seconds}, {"decode_s", timing.decode_seconds},
                     {"first_token_s", timing.first_token_seconds}, {"total_s", timing.total_seconds}}},
        {"counters", speculative_json(result.speculative)}};
}

void aggregate(Json& report) {
    std::uint64_t tokens = 0, timed = 0;
    double decode = 0, host = 0, total = 0;
    Json counters = speculative_json({});
    for (const auto& row : report.at("mixed")) {
        tokens += row.at("output_tokens").get<std::uint64_t>();
        timed += row.at("timed_output_tokens").get<std::uint64_t>();
        decode += row.at("decode_wall_s").get<double>();
        host += row.at("host_request_s").get<double>();
        total += row.at("total_s").get<double>();
        const auto& stats = row.at("counters");
        counters["draft_window"] = stats.at("draft_window");
        for (const auto* key : {"rounds", "drafted_tokens", "accepted_tokens", "fallback_steps",
                                "proposer_switches", "selection_probe_rounds"})
            counters[key] = counters[key].get<std::uint64_t>() + stats.at(key).get<std::uint64_t>();
        for (int i = 0; i < 2; ++i) {
            for (const auto* key : {"proposer_rounds", "proposer_committed_tokens"})
                counters[key][i] = counters[key][i].get<std::uint64_t>() + stats.at(key)[i].get<std::uint64_t>();
            counters["proposer_wall_seconds"][i] = counters["proposer_wall_seconds"][i].get<double>() +
                                                      stats.at("proposer_wall_seconds")[i].get<double>();
        }
        auto& positions = counters["accepted_per_position"];
        for (std::size_t i = 0; i < stats.at("accepted_per_position").size(); ++i) {
            if (positions.size() <= i) positions.push_back(0);
            positions[i] = positions[i].get<std::uint64_t>() + stats.at("accepted_per_position")[i].get<std::uint64_t>();
        }
    }
    report["aggregate"] = {{"completed_tasks", report.at("mixed").size()},
        {"output_tokens", tokens}, {"timed_output_tokens", timed}, {"decode_wall_s", decode},
        {"host_request_s", host}, {"engine_total_s", total},
        {"committed_wall_tok_s", decode > 0 ? timed / decode : 0.0},
        {"host_request_tok_s", host > 0 ? tokens / host : 0.0},
        {"counters", std::move(counters)}, {"semantic_quality_evaluated", false}};
}

int run(int argc, char** argv) {
    const auto cli = parse(argc, argv);
    const auto capacity = cli.capacity, chunk = cli.chunk;
    const auto suite = read_json(cli.workload);
    auto request = request_options(suite.at("sampling"));
    require(!suite.at("requests").empty(), "empty workload");
    require(!cli.warmup || cli.warmup_tokens <= request.execution.requested_output_tokens,
            "warmup exceeds output budget");
    std::set<std::string> tasks;
    for (const auto& task : suite.at("requests")) {
        require(tasks.insert(task.at("id").get<std::string>()).second, "duplicate task id");
        const auto ids = task.at("prompt_token_ids").get<std::vector<ninfer::TokenId>>();
        require(!ids.empty() && ids.size() == task.at("prompt_tokens").get<std::size_t>(),
                "prompt token count differs from frozen IDs");
        require(ids.size() + request.execution.requested_output_tokens <= capacity, "workload exceeds capacity");
    }

    ninfer::EngineOptions options;
    options.artifact_path = cli.model;
    options.tp = 4;
    options.devices = {0, 1, 2, 3};
    options.max_context = capacity;
    options.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(capacity);
    options.prefix_cache_tokens = 0;
    options.max_concurrency = 1;
    options.prefill_chunk = chunk;
    options.kv_cache = ninfer::KvCacheStorage::Int8Group64;
    options.volta_fast_decode = true;
    options.qwen4_hcx_w16 = true;
    options.qwen4_df2_long_context = cli.long_context;
    options.qwen4_df2_row_prefill = cli.row_prefill;
    options.qwen4_short_dense_attention = cli.short_dense || cli.mtp_long_context;
    options.qwen4_mtp4_draft_dense_attention = cli.mtp_long_context;
    options.qwen4_mtp4_early_verify = cli.mtp_long_context;
    options.qwen4_mtp4_long_context = cli.mtp_long_context;
    options.use_cuda_graph = true;
    options.speculative.backend = cli.mode == "mtp" ? ninfer::SpeculativeBackend::Mtp : ninfer::SpeculativeBackend::DFlash;
    options.speculative.draft_tokens = cli.mode == "mtp" ? 4 : 7;
    options.speculative.proposal_head = cli.mode == "fixed" ? ninfer::ProposalHead::Full : ninfer::ProposalHead::Optimized;
    options.speculative.selection_policy = cli.mode == "acceptance" ? ninfer::DraftSelectionPolicy::Acceptance :
        cli.mode == "phase" ? ninfer::DraftSelectionPolicy::Phase :
        cli.mode == "phase-probe" ? ninfer::DraftSelectionPolicy::PhaseProbe :
        cli.mode == "throughput" ? ninfer::DraftSelectionPolicy::Throughput : ninfer::DraftSelectionPolicy::Fixed;
    options.speculative.selection_interval = cli.selection_interval;
    std::vector<std::pair<std::uint32_t,double>> rounds;
    rounds.reserve(request.execution.requested_output_tokens);
    options.full_batch_decode_observer = [&](double elapsed, std::uint32_t committed) {
        rounds.emplace_back(committed, elapsed);
    };
    std::cout << "Loading " << cli.mode << " TP4 W16 (one Engine, frozen token inputs)" << std::endl;
    const auto load_started = Clock::now();
    ninfer::Engine engine(options);
    const auto load_seconds = std::chrono::duration<double>(Clock::now() - load_started).count();
    const auto summary = engine.load_summary();
    require(summary.model_id == "qwen4-35b-a3b" &&
            (summary.weights_id == w16_weights ||
             (cli.mtp_long_context && summary.weights_id == std::string(w16_weights) + "-fc32")),
            "comparison requires Qwen4 W16; FC32 requires the explicit long-MTP profile");
    Json report{{"schema", 1}, {"runtime", "NInfer"}, {"mode", cli.mode}, {"artifact", cli.model.string()},
        {"model_id", summary.model_id}, {"weights_id", summary.weights_id}, {"workload_path", cli.workload.string()},
        {"workload", suite}, {"mixed_configuration", suite.at("sampling")}, {"load_seconds", load_seconds},
        {"configuration", {{"tp", 4}, {"pp", 1}, {"devices", options.devices}, {"concurrency", 1},
            {"capacity", capacity}, {"chunk", chunk}, {"target_kv", "int8-group64"}, {"graphs", true},
            {"volta_fast_decode", true}, {"qwen4_hcx_w16", true}, {"short_dense_attention", options.qwen4_short_dense_attention}, {"row_prefill", cli.row_prefill}, {"df2_long_context", cli.long_context},
            {"mtp4_early_verify", cli.mtp_long_context}, {"mtp4_draft_dense_attention", cli.mtp_long_context}, {"mtp4_long_context", cli.mtp_long_context},
            {"prefix_reuse", false}, {"ram_kv", false}, {"vision", false},
            {"proposal_head", cli.mode == "fixed" ? "full" : "optimized"},
            {"draft_window", options.speculative.draft_tokens}, {"selection_interval", cli.selection_interval},
            {"stop_token_ids", request.stop.token_ids}, {"seed", 0}, {"thinking_budget", nullptr}}},
        {"measurement", "sum(output_tokens-1)/sum(engine_total_s-engine_TTFT_s); includes reasoning, "
                        "probes, target verification and both histories' maintenance. host_request_s spans "
                        "prepare_tokens through generate return; no postprocessing or file IO is timed."},
        {"output_note", "Engine raw text split at first </think>; frozen token prompts are not retokenized. "
                        "ids retain committed stop tokens; nonterminal_output_tokens excludes token 248044. "
                        "No repetition intervention and no code/math quality claim."},
        {"warmup_configuration", {{"enabled", cli.warmup}, {"output_tokens", cli.warmup_tokens},
                                   {"task", suite.at("requests").front().at("id")}, {"scored", false}}},
        {"status", "running"}, {"mixed", Json::array()}};
    save(cli.output, report);
    try {
        if (cli.warmup) {
            auto warmup_request = request;
            warmup_request.execution.requested_output_tokens = cli.warmup_tokens;
            report["warmup"] = generate(engine, suite.at("requests").front(), warmup_request, false);
            save(cli.output, report);
        }
        for (const auto& task : suite.at("requests")) {
            std::cout << "Starting " << cli.mode << " " << task.at("id") << std::endl;
            rounds.clear();
            auto row = generate(engine, task, request, true);
            row["round_tokens_seconds"] = rounds;
            std::cout << task.at("id") << ": " << row.at("output_tokens") << " tokens, finish="
                      << row.at("finish_reason") << ", " << std::fixed << std::setprecision(3)
                      << row.at("committed_wall_tok_s").get<double>() << " committed wall tok/s, host="
                      << row.at("host_request_s").get<double>() << " s" << std::endl;
            report["mixed"].push_back(std::move(row));
            aggregate(report);
            save(cli.output, report);
        }
        report["status"] = "complete";
        save(cli.output, report);
    } catch (const std::exception& error) {
        report["status"] = "failed";
        report["error"] = error.what();
        save(cli.output, report);
        throw;
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try { return run(argc, argv); }
    catch (const std::exception& error) {
        std::cerr << "draft selection benchmark: " << error.what() << '\n';
        return 1;
    }
}
