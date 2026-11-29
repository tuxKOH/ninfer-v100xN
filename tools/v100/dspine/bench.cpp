#include "ninfer/engine.h"
#include "inline_python.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string_view>

using Json = nlohmann::json;

int main(int argc, char** argv) try {
    if (argc != 7 && argc != 8) {
        throw std::invalid_argument(
            "usage: bench ARTIFACT PROMPT N_INPUT N_OUTPUT "
            "none|mtp3|mtp|dflash|dspine graph|eager [xhigh|medium]");
    }
    const unsigned input = std::stoul(argv[3]);
    const unsigned output = std::stoul(argv[4]);
    const std::string_view backend(argv[5]);
    const std::string_view execution(argv[6]);
    const bool dspine = backend == "dspine";
    const std::string_view effort = argc == 8 ? argv[7] : "";
    const bool thinking = !effort.empty();
    const bool rendered_prompt = input == 0;
    if ((thinking && effort != "xhigh" && effort != "medium") ||
        (!thinking && input == 0) || output < 2 || input + output + 16 > 98304 ||
        (execution != "graph" && execution != "eager") || (dspine && execution != "eager")) {
        throw std::invalid_argument("invalid benchmark settings");
    }
    std::ifstream file(argv[2]);
    if (!file) { throw std::runtime_error("missing benchmark prompt"); }
    std::vector<ninfer::TokenId> ids;
    if (!rendered_prompt) {
        std::string line;
        if (!std::getline(file, line)) { throw std::runtime_error("prompt row is missing"); }
        std::istringstream row(line);
        for (ninfer::TokenId token; row >> token;) {
            ids.push_back(token);
        }
        if (!row.eof() || ids.size() != input) {
            throw std::runtime_error("prompt row has the wrong token count");
        }
    }

    ninfer::EngineOptions options;
    options.artifact_path = argv[1];
    options.tp = 2;
    if (const auto* tp = std::getenv("NINFER_BENCH_TP")) {
        options.tp = std::stoi(tp);
    }
    if (options.tp != 2 && options.tp != 4) {
        throw std::invalid_argument("benchmark requires TP2 or TP4");
    }
    for (int rank = 0; rank < options.tp; ++rank) { options.devices.push_back(rank); }
    options.max_context = 98304;
    options.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(options.max_context);
    options.kv_cache = ninfer::KvCacheStorage::Int8Group64;
    options.prefill_chunk = 1024;
    options.prefix_cache_tokens = 0;
    options.use_cuda_graph = execution == "graph";
    options.volta_long_attention = true;
    options.volta_fast_decode = true;
    if (backend == "mtp" || backend == "mtp3") {
        options.speculative.backend = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = backend == "mtp3" ? 3 : 4;
        options.speculative.proposal_head = ninfer::ProposalHead::Optimized;
    } else if (backend == "dflash" || dspine) {
        options.speculative.backend = ninfer::SpeculativeBackend::DFlash;
        options.speculative.draft_tokens = 7;
        if (dspine) {
            if (std::getenv("NINFER_DSPINE_PYTHON")) {
                ninfer::dspine_experiment::start_inline_drafter(argv[1]);
            } else if (std::getenv("NINFER_DSPINE_SOCKET") == nullptr) {
                throw std::invalid_argument("DSpine requires its local proposal worker");
            }
            if (const auto* drafts = std::getenv("NINFER_DSPINE_DRAFTS")) {
                options.speculative.draft_tokens = std::stoul(drafts);
            }
        }
    } else if (backend != "none") {
        throw std::invalid_argument("unknown speculative backend");
    }
    ninfer::Engine engine(options);
    ninfer::RequestOptions request;
    request.execution.allow_prefix_reuse = false;
    request.execution.requested_output_tokens = output;
    request.execution.sampling.temperature = thinking ? 1.0F : 0.0F;
    if (thinking) {
        request.execution.sampling.top_k = 20;
        request.execution.sampling.top_p = 0.95F;
        request.execution.sampling.min_p = 0.0F;
        request.execution.sampling.seed = 42;
        if (rendered_prompt) { request.execution.thinking_budget = 1536; }
    }
    request.execution.sampling.presence_penalty = 0.0F;
    request.execution.sampling.frequency_penalty = 0.0F;
    request.stop.include_model_defaults = thinking;
    auto prompt = [&] {
        if (!rendered_prompt) { return engine.prepare_tokens(std::move(ids), false); }
        ninfer::PromptInput chat;
        chat.options.enable_thinking = true;
        chat.options.reasoning_effort = effort == "xhigh" ? ninfer::ReasoningEffort::XHigh
                                                        : ninfer::ReasoningEffort::Medium;
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        message.parts.push_back({ninfer::MessagePartKind::Text,
                                 std::string(std::istreambuf_iterator<char>(file), {}), {}});
        chat.messages.push_back(std::move(message));
        return engine.prepare(std::move(chat));
    }();
    const auto prompt_tokens = prompt.debug_token_ids().size();
    if (dspine) {
        const auto count = std::to_string(prompt_tokens);
        setenv("NINFER_DSPINE_PROMPT_TOKENS", count.c_str(), 1);
    }
    auto result = engine.generate(std::move(prompt), request);
    const auto generated = result.generated_token_ids.size();
    if (generated < 2 || (!thinking && generated != output) || result.timings.decode_seconds <= 0) {
        throw std::runtime_error("benchmark did not produce the requested output");
    }
    auto reasoning_tokens = std::size_t(result.reasoning_tokens);
    if (thinking && !rendered_prompt) {
        const auto& ids = result.generated_token_ids;
        reasoning_tokens = static_cast<std::size_t>(std::find(ids.begin(), ids.end(), 248069) - ids.begin());
    }
    std::cout << Json{
        {"backend", backend}, {"tp", options.tp}, {"draft_window", options.speculative.draft_tokens},
        {"execution", execution}, {"input", prompt_tokens}, {"output", generated},
        {"output_budget", output}, {"effort", effort}, {"reasoning_tokens", reasoning_tokens},
        {"thinking_budget", request.execution.thinking_budget ? Json(*request.execution.thinking_budget) : Json(nullptr)},
        {"temperature", *request.execution.sampling.temperature},
        {"finish_reason", static_cast<int>(result.finish_reason)}, {"content", result.content},
        {"prefill_seconds", result.timings.prefill_seconds},
        {"decode_seconds", result.timings.decode_seconds},
        {"decode_tok_s", double(generated - 1) / result.timings.decode_seconds},
        {"rounds", result.speculative.rounds}, {"drafted", result.speculative.drafted_tokens},
        {"accepted", result.speculative.accepted_tokens}, {"ids", result.generated_token_ids}
    }.dump(-1, ' ', false, Json::error_handler_t::replace) << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
