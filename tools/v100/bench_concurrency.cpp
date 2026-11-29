// Fixed-token QUASAR/MTP4 request groups through the public Engine.
#include "ninfer/engine.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cuda_profiler_api.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
int main(int argc, char** argv) {
    try {
        if (argc < 7) { throw std::invalid_argument("usage: bench ARTIFACT CORPUS INPUT_TOKENS CONCURRENCY OUTPUT_TOKENS REPORT.json [--tp 2|4] [--kv-capacity TOKENS] [--prefill-decode-rounds N] [--warmup-group 0|1] [--prompt-rows 0|1]"); }
        const unsigned length = std::stoul(argv[3]), concurrency = std::stoul(argv[4]), output = std::stoul(argv[5]);
        unsigned tp = 2, kv_capacity = 180000, decode_rounds = 1;
        bool warmup_group = false, prompt_rows = false;
        for (int i = 7; i < argc; i += 2) {
            if (i + 1 >= argc) { throw std::invalid_argument("benchmark option requires a value"); }
            const std::string option = argv[i];
            const unsigned value = std::stoul(argv[i + 1]);
            if (option == "--tp") { tp = value; }
            else if (option == "--kv-capacity") { kv_capacity = value; }
            else if (option == "--prefill-decode-rounds") { decode_rounds = value; }
            else if (option == "--warmup-group" && value <= 1) { warmup_group = value != 0; }
            else if (option == "--prompt-rows" && value <= 1) { prompt_rows = value != 0; }
            else { throw std::invalid_argument("unknown benchmark option: " + option); }
        }
        if (length < 1 || length > 85000 || concurrency < 1 || concurrency > 8 || output < 2) {
            throw std::invalid_argument("invalid workload");
        }
        if (decode_rounds < 1 || decode_rounds > 64) { throw std::invalid_argument("invalid decode burst"); }
        if ((tp != 2 && tp != 4) || kv_capacity < 180000 || length + output + 7 > 180000) {
            throw std::invalid_argument("invalid tensor-parallel width or KV capacity");
        }
        std::ifstream corpus(argv[2]);
        if (!corpus) { throw std::runtime_error("could not open the prompt fixture"); }
        std::vector<std::vector<ninfer::TokenId>> prompts_ids(concurrency);
        if (prompt_rows) {
            std::string line;
            for (auto& ids : prompts_ids) {
                if (!std::getline(corpus, line)) {
                    throw std::runtime_error("expected one prompt row per request");
                }
                std::istringstream row(line);
                ninfer::TokenId token;
                while (row >> token) { ids.push_back(token); }
                if (!row.eof() || ids.size() != length) {
                    throw std::runtime_error("prompt row does not contain the required token IDs");
                }
            }
        } else {
            auto& ids = prompts_ids.front();
            ninfer::TokenId token;
            while (ids.size() < length && corpus >> token) { ids.push_back(token); }
            if (ids.size() != length) { throw std::runtime_error("corpus too short"); }
            std::fill(prompts_ids.begin() + 1, prompts_ids.end(), ids);
        }
        ninfer::EngineOptions options;
        options.artifact_path = argv[1]; options.tp = tp;
        for (unsigned rank = 0; rank < tp; ++rank) { options.devices.push_back(rank); }
        options.max_context = 180000;
        options.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(kv_capacity);
        options.prefill_chunk = 1024;
        options.prefill_decode_rounds = decode_rounds;
        options.kv_cache = ninfer::KvCacheStorage::Int8Group64;
        options.max_concurrency = concurrency;
        options.use_cuda_graph = std::getenv("NINFER_BENCH_EAGER") == nullptr;
        options.pending_timeout_ms = 1800000; // Eight cold 85K prefills can queue for minutes.
        options.speculative.backend = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 4;
        options.speculative.proposal_head = ninfer::ProposalHead::Optimized;
        options.volta_long_attention = true; options.volta_fast_decode = true;
        options.prefix_cache_tokens = 0; // Cold independent requests; no historical RAM transfers.
        std::vector<std::pair<double, std::uint32_t>> full_batch_samples;
        full_batch_samples.reserve(output + 32);
        std::uint64_t full_batch_tokens = 0;
        options.full_batch_decode_observer = [&](double seconds, std::uint32_t committed) {
            full_batch_samples.emplace_back(seconds, committed);
            full_batch_tokens += committed;
        };
        ninfer::Engine engine(options);
        const auto settled_stats = [&](std::uint64_t expected) {
            const auto deadline = Clock::now() + std::chrono::seconds(5);
            for (;;) {
                const auto stats = engine.runtime_stats();
                if (stats.running_requests == 0 && stats.committed_decode_tokens >= expected) {
                    return stats;
                }
                if (Clock::now() >= deadline) { throw std::runtime_error("final decode counters did not settle"); }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        };
        ninfer::RequestOptions request;
        request.execution.allow_prefix_reuse = false;
        request.execution.requested_output_tokens = output;
        request.execution.sampling.temperature = 0.0F;
        request.execution.sampling.presence_penalty = 0.0F;
        request.execution.sampling.frequency_penalty = 0.0F;
        request.stop.include_model_defaults = false;
        std::uint64_t warmup_tokens = 31;
        if (warmup_group) {
            std::vector<ninfer::GenerationHandle> warm;
            for (unsigned i = 0; i < concurrency; ++i) {
                warm.push_back(engine.submit(engine.prepare_tokens(prompts_ids[i]), request));
            }
            for (auto& handle : warm) {
                if (handle.wait().generated_token_ids.size() != output) {
                    throw std::runtime_error("incomplete warmup output");
                }
            }
            warmup_tokens = std::uint64_t(concurrency) * (output - 1);
        } else {
            auto warm = request;
            warm.execution.requested_output_tokens = 32;
            (void)engine.generate(engine.prepare_tokens({198, 220, 198, 220}), warm);
        }
        std::vector<ninfer::PreparedPrompt> prompts;
        for (unsigned i = 0; i < concurrency; ++i) { prompts.push_back(engine.prepare_tokens(prompts_ids[i])); }
        Json rows = Json::array(), samples = Json::array();
        const auto before = settled_stats(warmup_tokens);
        full_batch_samples.clear();
        full_batch_tokens = 0;
        const auto started = Clock::now();
        const bool profile = std::getenv("NINFER_BENCH_PROFILE") != nullptr;
        if (profile && cudaProfilerStart() != cudaSuccess) {
            throw std::runtime_error("cannot start CUDA profiler");
        }
        std::vector<ninfer::GenerationHandle> handles;
        std::vector<double> submitted;
        for (auto& prompt : prompts) {
            submitted.push_back(std::chrono::duration<double>(Clock::now() - started).count());
            handles.push_back(engine.submit(std::move(prompt), request));
        }
        std::jthread sampler([&](std::stop_token stop) {
            while (!stop.stop_requested()) {
                const auto stats = engine.runtime_stats();
                samples.push_back({{"seconds", std::chrono::duration<double>(Clock::now() - started).count()},
                    {"running", stats.running_requests}, {"prefilling", stats.prefilling_requests},
                    {"decode_ready", stats.decode_ready_requests}, {"waiting", stats.waiting_requests},
                    {"computed_prefill_tokens", stats.computed_prefill_tokens - before.computed_prefill_tokens},
                    {"committed_decode_tokens", stats.committed_decode_tokens - before.committed_decode_tokens}});
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        });
        double all_live_start = 0, all_live_end = std::numeric_limits<double>::infinity();
        unsigned request_index = 0;
        for (auto& handle : handles) {
            const auto result = handle.wait();
            if (result.generated_token_ids.size() != output) { throw std::runtime_error("incomplete output"); }
            const double origin = submitted[request_index++] - result.timings.prepare_seconds;
            all_live_start = std::max(all_live_start, origin + result.timings.first_token_seconds);
            all_live_end = std::min(all_live_end, origin + result.timings.total_seconds);
            rows.push_back({{"prompt_tokens", result.prompt.prompt_tokens},
                {"completion_tokens", result.generated_token_ids.size()}, {"cached_tokens", result.reused_prompt_tokens},
                {"prefill_seconds", result.timings.prefill_seconds}, {"decode_seconds", result.timings.decode_seconds},
                {"first_token_seconds", result.timings.first_token_seconds}, {"total_seconds", result.timings.total_seconds},
                {"stream_wall_tok_s", double(output - 1) / (result.timings.total_seconds - result.timings.first_token_seconds)},
                {"generated_token_ids", result.generated_token_ids},
                {"drafted", result.speculative.drafted_tokens}, {"accepted", result.speculative.accepted_tokens}});
        }
        const double makespan = std::chrono::duration<double>(Clock::now() - started).count();
        if (profile && cudaProfilerStop() != cudaSuccess) {
            throw std::runtime_error("cannot stop CUDA profiler");
        }
        sampler.request_stop(); sampler.join();
        const auto after = settled_stats(before.committed_decode_tokens + std::uint64_t(concurrency) * (output - 1));
        const auto committed = after.committed_decode_tokens - before.committed_decode_tokens;
        const double decode_wall = after.decode_wall_seconds - before.decode_wall_seconds;
        const auto rounds = after.decode_rounds - before.decode_rounds;
        const auto row_rounds = after.decode_row_rounds - before.decode_row_rounds;
        const auto full_rounds = full_batch_samples.size();
        std::vector<double> full_batch_seconds;
        full_batch_seconds.reserve(full_rounds);
        for (const auto& sample : full_batch_samples) { full_batch_seconds.push_back(sample.first); }
        const double full_seconds = std::accumulate(full_batch_seconds.begin(), full_batch_seconds.end(), 0.0);
        double full_median_seconds = 0;
        if (full_rounds != 0) {
            std::sort(full_batch_seconds.begin(), full_batch_seconds.end());
            full_median_seconds = 0.5 * (full_batch_seconds[(full_rounds - 1) / 2] +
                                          full_batch_seconds[full_rounds / 2]);
        }
        if (committed != std::uint64_t(concurrency) * (output - 1) || decode_wall <= 0 || rounds == 0) {
            throw std::runtime_error("invalid committed-token timing counters");
        }
        unsigned peak_running = 0, peak_ready = 0;
        for (const auto& sample : samples) {
            peak_running = std::max(peak_running, sample.at("running").get<unsigned>());
            peak_ready = std::max(peak_ready, sample.at("decode_ready").get<unsigned>());
        }
        // Only intervals whose starting sample has both phases runnable. Counts are committed
        // decode tokens; wall time includes intervening prefill stalls. Boundaries have nominal
        // 10ms sampling uncertainty. This is separate from decode-kernel/round throughput below.
        double mixed_wall = 0;
        std::uint64_t mixed_committed = 0;
        for (std::size_t i = 1; i < samples.size(); ++i) {
            const auto& previous = samples[i - 1];
            const auto& current = samples[i];
            if (previous.at("prefilling").get<unsigned>() > 0 &&
                previous.at("decode_ready").get<unsigned>() > 0) {
                mixed_wall += current.at("seconds").get<double>() - previous.at("seconds").get<double>();
                mixed_committed += current.at("committed_decode_tokens").get<std::uint64_t>() -
                    previous.at("committed_decode_tokens").get<std::uint64_t>();
            }
        }
        // Complete 10ms sample intervals inside the common decode lifetime. Wall time includes
        // intervening prefill; no window is reported if requests never all reach decode together.
        const Json* live_first = nullptr;
        const Json* live_last = nullptr;
        for (const auto& sample : samples) {
            const double seconds = sample.at("seconds").get<double>();
            if (seconds >= all_live_start && seconds < all_live_end) {
                if (!live_first) { live_first = &sample; }
                live_last = &sample;
            }
        }
        const double live_wall = live_first && live_last
            ? live_last->at("seconds").get<double>() - live_first->at("seconds").get<double>() : 0;
        const std::uint64_t live_tokens = live_wall > 0
            ? live_last->at("committed_decode_tokens").get<std::uint64_t>() -
              live_first->at("committed_decode_tokens").get<std::uint64_t>() : 0;
        std::uint64_t accepted = 0, proposed = 0;
        for (const auto& row : rows) {
            accepted += row.at("accepted").get<std::uint64_t>();
            proposed += row.at("drafted").get<std::uint64_t>();
        }
        double steady_seconds = 0.0;
        std::uint64_t steady_tokens = 0;
        std::vector<double> steady_round_seconds;
        // Drop the first and last eight full rounds and the first interval, as in 1Cat.
        for (std::size_t i = 9; i + 8 < full_batch_samples.size(); ++i) {
            const auto [seconds, count] = full_batch_samples[i];
            steady_seconds += seconds;
            steady_tokens += count;
            steady_round_seconds.push_back(seconds);
        }
        std::sort(steady_round_seconds.begin(), steady_round_seconds.end());
        const double steady_median = steady_round_seconds.empty() ? 0.0 :
            0.5 * (steady_round_seconds[(steady_round_seconds.size() - 1) / 2]
                                          + steady_round_seconds[steady_round_seconds.size() / 2]);
        Json report{{"artifact_type", "ninfer_v100_long_concurrency"}, {"input_tokens", length},
            {"prompt_fixture", std::filesystem::path(argv[2]).filename().string()},
            {"prompt_rows", prompt_rows},
            {"proposal_head", options.speculative.proposal_head == ninfer::ProposalHead::Optimized
                                  ? "optimized" : "full"},
            {"concurrency", concurrency}, {"output_tokens_per_request", output},
            {"tp", tp}, {"mtp_drafts", 4}, {"graphs", options.use_cuda_graph},
            {"max_context", options.max_context}, {"kv_capacity", kv_capacity},
            {"prefill_chunk", 1024}, {"prefill_decode_rounds", decode_rounds},
            {"warmup_group", warmup_group},
            {"long_attention", true}, {"fast_decode", true},
            {"prefix_reuse", false}, {"committed_decode_tokens", committed},
            {"decode_wall_seconds", decode_wall}, {"total_decode_tok_s", committed / decode_wall},
            {"group_makespan_seconds", makespan}, {"group_output_tok_s", double(concurrency * output) / makespan},
            {"decode_rounds", rounds}, {"mean_decode_batch", double(row_rounds) / rounds},
            {"full_batch_decode_rounds", full_rounds}, {"full_batch_decode_tokens", full_batch_tokens},
            {"full_batch_decode_seconds", full_seconds},
            {"full_batch_mean_round_ms", full_rounds ? Json(1000 * full_seconds / full_rounds) : Json(nullptr)},
            {"full_batch_median_round_ms", full_rounds ? Json(1000 * full_median_seconds) : Json(nullptr)},
            {"full_batch_measured_tok_s", full_seconds > 0 ? Json(full_batch_tokens / full_seconds) : Json(nullptr)},
            {"full_batch_mtp4_tok_s_at_70pct", full_median_seconds > 0
                ? Json(concurrency * 3.8 / full_median_seconds) : Json(nullptr)},
            {"accepted_drafts", accepted}, {"proposed_drafts", proposed},
            {"draft_acceptance_rate", proposed ? double(accepted) / proposed : 0},
            {"steady_full_batch_decode_rounds", steady_round_seconds.size()},
            {"steady_full_batch_committed_tokens", steady_tokens},
            {"steady_full_batch_tok_s", steady_round_seconds.size() >= 16
                ? Json(steady_tokens / steady_seconds) : Json(nullptr)},
            {"steady_full_batch_median_round_ms", steady_round_seconds.size() >= 16
                ? Json(1000 * steady_median) : Json(nullptr)},
            {"committed_tokens_per_round", double(committed) / rounds},
            {"all_live_sampled_wall_seconds", live_wall}, {"all_live_sampled_tokens", live_tokens},
            {"all_live_sampled_tok_s", live_wall > 0 ? Json(live_tokens / live_wall) : Json(nullptr)},
            {"mixed_wall_seconds", mixed_wall}, {"mixed_committed_decode_tokens", mixed_committed},
            {"mixed_wall_decode_tok_s", mixed_wall > 0 ? Json(mixed_committed / mixed_wall) : Json(nullptr)},
            {"peak_running", peak_running}, {"peak_decode_ready", peak_ready},
            {"requests", rows}, {"scheduler_samples", samples}};
        const std::string temporary = std::string(argv[6]) + ".tmp";
        { std::ofstream stream(temporary); stream << report.dump(2) << '\n'; if (!stream) { throw std::runtime_error("cannot write report"); } }
        std::filesystem::rename(temporary, argv[6]);
        report.erase("scheduler_samples"); report.erase("requests");
        std::cout << report.dump() << std::endl;
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
