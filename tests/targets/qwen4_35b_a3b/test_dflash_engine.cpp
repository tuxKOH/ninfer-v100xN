#include "ninfer/engine.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace ninfer;
constexpr std::uint32_t context=2176,outputs=64;
struct Observation {
    GenerationResult result;
    std::vector<std::uint16_t> logits;
};
auto counters(const SpeculativeStats& stats){
    return std::tie(stats.backend,stats.enabled,stats.draft_window,stats.rounds,stats.drafted_tokens,
        stats.accepted_tokens,stats.fallback_steps,stats.accepted_per_position,stats.proposer_rounds,
        stats.proposer_committed_tokens,stats.proposer_switches,stats.selection_probe_rounds);
}
void equal(const Observation& left,const Observation& right){
    if(left.result.generated_token_ids!=right.result.generated_token_ids || left.logits!=right.logits ||
       left.result.content!=right.result.content || left.result.reasoning!=right.result.reasoning ||
       left.result.finish_reason!=right.result.finish_reason || counters(left.result.speculative)!=counters(right.result.speculative))
        throw std::runtime_error("DF2 public Engine eager/Graph or reset changed IDs, full logits, output or non-timing counters");
}
RequestOptions request(std::uint32_t count=outputs){
    RequestOptions options;
    options.execution.requested_output_tokens=count;
    options.execution.allow_prefix_reuse=false;
    options.execution.sampling.temperature=0;
    options.execution.sampling.seed=17;
    options.stop.include_model_defaults=false;
    options.stop.publish_stop_token=true;
    return options;
}
void check(const GenerationResult& result,const RuntimeStats& before,const RuntimeStats& after,
           std::size_t prompt_tokens,DraftSelectionPolicy policy){
    const auto count=result.generated_token_ids.size();
    if(count==0 || result.prompt.prompt_tokens!=prompt_tokens || result.reused_prompt_tokens!=0 ||
       result.prefix_reuse_path!=PrefixReusePath::FullReset ||
       after.computed_prefill_tokens-before.computed_prefill_tokens!=prompt_tokens ||
       after.committed_decode_tokens-before.committed_decode_tokens!=count-1)
        throw std::runtime_error("DF2 public Engine committed frontier or cold prefill accounting differs");
    for(int id:result.generated_token_ids)if(id<0 || id>=248320)
        throw std::runtime_error("DF2 public Engine emitted a token outside the checkpoint vocabulary");
    const auto& stats=result.speculative;
    const auto committed=stats.proposer_committed_tokens[0]+stats.proposer_committed_tokens[1];
    const auto rounds=stats.proposer_rounds[0]+stats.proposer_rounds[1];
    const auto accepted=std::accumulate(stats.accepted_per_position.begin(),stats.accepted_per_position.end(),std::uint64_t{0});
    const double wall=stats.proposer_wall_seconds[0]+stats.proposer_wall_seconds[1];
    if(stats.backend!=SpeculativeBackend::DFlash || !stats.enabled || stats.draft_window!=7 ||
       stats.accepted_per_position.size()!=7 || rounds!=stats.rounds || committed!=count-1 ||
       stats.accepted_tokens>stats.drafted_tokens || accepted!=stats.accepted_tokens ||
       stats.drafted_tokens>stats.rounds*7 || stats.fallback_steps>stats.rounds ||
       !std::isfinite(wall) || wall<0 || std::abs(wall-result.timings.decode_seconds)>1e-9*std::max(1.,wall))
        throw std::runtime_error("DF2 public Engine proposer counters or full round-wall accounting differs");
    if(policy==DraftSelectionPolicy::Fixed && (stats.proposer_rounds[0] || stats.proposer_switches || stats.selection_probe_rounds))
        throw std::runtime_error("fixed DF2 unexpectedly selected or probed native MTP");
}
float value(std::uint16_t word){return std::bit_cast<float>(std::uint32_t(word)<<16);}
int winner(const std::vector<std::uint16_t>& logits){
    int best=0;for(int id=1;id<int(logits.size());++id)if(value(logits[id])>value(logits[best]))best=id;return best;
}
// Throughput policy legitimately makes different choices as measured wall cost
// changes. Check its own final target state against a cold chronological
// prefix, rather than requiring identical choices across eager/Graph runs.
void check_target_frontier(Engine& engine,const std::vector<TokenId>& prompt,const Observation& observed){
    auto prefix=prompt;
    prefix.insert(prefix.end(),observed.result.generated_token_ids.begin(),observed.result.generated_token_ids.end()-1);
    // Keep both requests in the same startup W16 target domain. The separate
    // decoder gate covers complete 2K HC and every mixed speculative frontier.
    if(prefix.size()>2051)throw std::runtime_error("throughput state oracle changed the target W16 profile");
    const auto expected=engine.generate(engine.prepare_tokens(prefix),request(1));
    (void)engine.memory_summary();
    const auto logits=engine.debug_last_round_logits_bf16();
    if(logits.size()!=248320 || observed.logits.size()!=logits.size())
        throw std::runtime_error("throughput state oracle lacks the complete target vocabulary");
    double error=0,norm=0;
    for(std::size_t i=0;i<logits.size();++i){
        const double a=value(observed.logits[i]),b=value(logits[i]);
        error+=(a-b)*(a-b);norm+=b*b;
    }
    const double l2=std::sqrt(error/std::max(norm,1e-30));
    if(!std::isfinite(l2) || l2>.01 || winner(observed.logits)!=winner(logits) ||
       expected.generated_token_ids!=std::vector<TokenId>{observed.result.generated_token_ids.back()})
        throw std::runtime_error("throughput policy final target state differs from cold teacher forcing: relative_l2="+std::to_string(l2));
    std::cout<<"PASS throughput target frontier relative_l2="<<l2<<'\n';
}
std::vector<Observation> exercise(EngineOptions options,const std::vector<TokenId>& coding){
    const auto policy=options.speculative.selection_policy;
    const bool exact=policy!=DraftSelectionPolicy::Throughput;
    std::vector<std::uint32_t> committed_rounds;
    options.full_batch_decode_observer=[&](double,std::uint32_t count){committed_rounds.push_back(count);};
    Engine engine(options);engine.debug_enable_logit_capture(true);
    const std::vector<TokenId> prompt(coding.begin(),coding.begin()+256);
    const auto run=[&](const std::vector<TokenId>& ids,const RequestOptions& settings){
        committed_rounds.clear();
        const auto before=engine.runtime_stats();
        auto result=engine.generate(engine.prepare_tokens(ids),settings);
        (void)engine.memory_summary();
        check(result,before,engine.runtime_stats(),ids.size(),policy);
        return Observation{std::move(result),engine.debug_last_round_logits_bf16()};
    };
    std::vector<Observation> observed;
    const auto baseline=run(prompt,request());
    const auto baseline_rounds=committed_rounds;
    if(baseline.result.generated_token_ids.size()!=outputs || baseline.result.finish_reason!=FinishReason::OutputLimit)
        throw std::runtime_error("DF2 baseline did not complete its output budget");
    if(policy!=DraftSelectionPolicy::Fixed &&
       (!baseline.result.speculative.proposer_rounds[0] || !baseline.result.speculative.proposer_rounds[1] ||
        baseline.result.speculative.selection_probe_rounds<4 || !baseline.result.speculative.proposer_switches))
        throw std::runtime_error("adaptive Engine workload did not exercise both native proposers and committed probe rounds");
    const auto replay=run(prompt,request());
    if(exact)equal(baseline,replay);
    else{check_target_frontier(engine,prompt,baseline);check_target_frontier(engine,prompt,replay);}
    observed.push_back(baseline);
    auto changed=prompt;changed[128]=changed[128]==9707?8948:9707;
    const auto changed_result=run(changed,request());
    const auto restored=run(prompt,request());
    if(exact)equal(baseline,restored);else check_target_frontier(engine,prompt,restored);
    observed.push_back(changed_result);

    // Locate a first-occurrence token inside a real licensed multi-token round.
    // Stopping there forces resolve_pending_batch to commit a proper prefix.
    std::size_t stop_index=0,start=1;
    for(auto count:baseline_rounds){
        for(std::size_t i=start;i+1<start+count && i<baseline.result.generated_token_ids.size();++i){
            const int token=baseline.result.generated_token_ids[i];
            if(std::find(baseline.result.generated_token_ids.begin(),baseline.result.generated_token_ids.begin()+i,token)==
               baseline.result.generated_token_ids.begin()+i){stop_index=i;break;}
        }
        if(stop_index)break;
        start+=count;
    }
    if(!stop_index)throw std::runtime_error("DF2 fixture exposed no unique stop inside a licensed multi-token round");
    auto stopped=request();stopped.stop.token_ids={baseline.result.generated_token_ids[stop_index]};
    const auto stop_result=run(prompt,stopped);
    const auto& stop_ids=stop_result.result.generated_token_ids;
    if(stop_result.result.finish_reason!=FinishReason::StopToken || stop_ids.back()!=stopped.stop.token_ids[0])
        throw std::runtime_error("DF2 stop did not retire its licensed prefix");
    if(exact && stop_ids!=std::vector<TokenId>(baseline.result.generated_token_ids.begin(),baseline.result.generated_token_ids.begin()+stop_index+1))
        throw std::runtime_error("DF2 terminal truncation changed its licensed target prefix");
    observed.push_back(stop_result);
    const auto after_stop=run(prompt,request());
    if(exact)equal(baseline,after_stop);else check_target_frontier(engine,prompt,after_stop);

    const auto before=engine.runtime_stats();
    auto handle=engine.submit(engine.prepare_tokens(prompt),request(96));
    const auto cancelled=handle.wait(nullptr,CancellationView([&]{return engine.runtime_stats().decode_rounds>=before.decode_rounds+2;}));
    (void)engine.memory_summary();
    check(cancelled,before,engine.runtime_stats(),prompt.size(),policy);
    if(cancelled.finish_reason!=FinishReason::Cancelled || cancelled.generated_token_ids.size()>=96)
        throw std::runtime_error("DF2 cancellation failed to retire an active request");
    if(exact && (cancelled.generated_token_ids.size()>baseline.result.generated_token_ids.size() ||
       !std::equal(cancelled.generated_token_ids.begin(),cancelled.generated_token_ids.end(),baseline.result.generated_token_ids.begin())))
        throw std::runtime_error("DF2 cancelled publication differs from its licensed target prefix");
    const auto after_cancel=run(prompt,request());
    if(exact)equal(baseline,after_cancel);else check_target_frontier(engine,prompt,after_cancel);

    for(auto count:{1U,2U,7U,8U}){
        auto tail=run(prompt,request(count));
        if(tail.result.generated_token_ids.size()!=count || tail.result.finish_reason!=FinishReason::OutputLimit)
            throw std::runtime_error("DF2 partial draft-window budget was not respected");
        observed.push_back(std::move(tail));
    }
    if(options.qwen4_short_dense_attention){
        // Cross the absolute dense-to-sparse boundary with a full verifier.
        auto crossing=run(coding,request(528));
        if(crossing.result.generated_token_ids.size()!=528)
            throw std::runtime_error("DF2 missed dense-to-sparse transition");
        observed.push_back(std::move(crossing));
    }
    std::vector<TokenId> near(options.max_context-7);
    for(std::size_t i=0;i<near.size();++i)near[i]=coding[i%coding.size()];
    const auto near_result=run(near,request(17));
    if(near_result.result.generated_token_ids.size()!=7 || near_result.result.finish_reason!=FinishReason::ContextCapacity)
        throw std::runtime_error("DF2 near-context tail did not obey the logical capacity");
    observed.push_back(near_result);

    for(int mode=0;mode<3;++mode){
        auto invalid=request();
        if(mode==0)invalid.execution.sampling.temperature=.6F;
        else if(mode==1)invalid.execution.sampling.presence_penalty=.1F;
        else invalid.execution.sampling.frequency_penalty=.1F;
        bool rejected=false;
        try{(void)engine.generate(engine.prepare_tokens(prompt),invalid);}
        catch(const std::invalid_argument&){rejected=true;}
        if(!rejected)throw std::runtime_error("DF2 accepted unsupported sampling or repetition penalties");
    }
    const auto after_rejection=run(prompt,request());
    if(exact)equal(baseline,after_rejection);else check_target_frontier(engine,prompt,after_rejection);
    if(options.use_cuda_graph && engine.memory_summary().cuda_graph_node_count==0)
        throw std::runtime_error("DF2 public Engine did not capture CUDA Graphs");
    std::cout<<"PASS DF2 public Engine graphs="<<options.use_cuda_graph<<" policy="<<int(policy)
             <<" committed="<<baseline.result.generated_token_ids.size()<<" proposer_rounds="
             <<baseline.result.speculative.proposer_rounds[0]<<'/'<<baseline.result.speculative.proposer_rounds[1]
             <<" stop_prefix="<<stop_ids.size()<<'\n'<<std::flush;
    return observed;
}
// The recovered head is greedy-only. Logit capture intentionally selects a
// different reference path, so exercise its actual production request route.
void frozen_lifecycle(EngineOptions options,const std::vector<TokenId>& coding){
    options.max_context=2688;options.kv_capacity=KvCapacityPolicy::explicit_capacity(2688);
    options.prefill_chunk=1024;options.qwen4_short_dense_attention=true;
    options.qwen4_mtp4_draft_dense_attention=true;options.qwen4_mtp4_early_verify=true;
    options.qwen4_mtp4_long_context=true;
    const auto policy=options.speculative.selection_policy;
    // Early verification requires startup Graph support. The underlying Op
    // gates independently exercise the production math with eager launches.
    options.use_cuda_graph=true;
    {
        Engine engine(options);
        const auto run=[&](const std::vector<TokenId>& ids,const RequestOptions& settings){
            const auto before=engine.runtime_stats();
            auto result=engine.generate(engine.prepare_tokens(ids,false),settings);
            (void)engine.memory_summary();check(result,before,engine.runtime_stats(),ids.size(),policy);
            return result;
        };
        const auto full=run(coding,request(528));
        if(full.generated_token_ids.size()!=528 || !full.speculative.proposer_rounds[0] ||
           !full.speculative.proposer_rounds[1] || !full.speculative.proposer_switches)
            throw std::runtime_error("frozen adaptive did not switch both proposers across the short-dense boundary");
        const auto replay=run(coding,request(528));
        if(policy==DraftSelectionPolicy::Acceptance)equal({full,{}},{replay,{}});
        auto changed=coding;changed[128]=changed[128]==9707?8948:9707;
        (void)run(changed,request());
        const auto reset=run(coding,request(528));
        if(policy==DraftSelectionPolicy::Acceptance)equal({full,{}},{reset,{}});
        for(unsigned count:{1U,2U,7U,8U}){
            const auto tail=run(coding,request(count));
            if(tail.generated_token_ids.size()!=count || tail.finish_reason!=FinishReason::OutputLimit)
                throw std::runtime_error("frozen adaptive tail budget mismatch");
        }
        auto stop=request(528);stop.stop.token_ids={full.generated_token_ids[24]};
        const auto stopped=run(coding,stop);
        if(stopped.finish_reason!=FinishReason::StopToken || stopped.generated_token_ids.back()!=stop.stop.token_ids[0])
            throw std::runtime_error("frozen adaptive stop not retired");
        const auto before=engine.runtime_stats();
        auto handle=engine.submit(engine.prepare_tokens(coding,false),request(528));
        const auto cancelled=handle.wait(nullptr,CancellationView([&]{return engine.runtime_stats().decode_rounds>=before.decode_rounds+5;}));
        (void)engine.memory_summary();check(cancelled,before,engine.runtime_stats(),coding.size(),policy);
        if(cancelled.finish_reason!=FinishReason::Cancelled || cancelled.generated_token_ids.size()>=528)
            throw std::runtime_error("frozen adaptive cancellation not retired");
        const auto restored=run(coding,request(528));
        if(policy==DraftSelectionPolicy::Acceptance)equal({full,{}},{restored,{}});
        std::cout<<"PASS frozen adaptive actual greedy route, both proposers, dense boundary, cold replay, reset, tails, stop, cancel; policy="
                 <<int(policy)<<std::endl;
    }
}
void concurrent(EngineOptions options,const std::vector<TokenId>& coding){
    constexpr int lanes=8;
    options.max_concurrency=lanes;
    const bool complete=std::getenv("NINFER_QWEN4_C8_COMPLETE");
    const bool crossing=std::getenv("NINFER_QWEN4_C8_CROSSING");
    if(complete)options.speculative.selection_interval=512;
    options.prefill_chunk=complete?(std::getenv("NINFER_QWEN4_C8_CHUNK2048")?2048:1024):128;
    if(crossing)options.prefill_chunk=2048;
    options.max_context=4096;
    options.kv_capacity=KvCapacityPolicy::explicit_capacity(options.max_context);
    options.use_cuda_graph=true;
    std::atomic<unsigned> rounds=0;
    std::atomic<std::uint64_t> tokens=0;
    std::atomic<double> seconds=0;
    options.full_batch_decode_observer=[&](double elapsed,std::uint32_t committed){
        seconds+=elapsed;
        tokens+=committed;
        ++rounds;
    };
    Engine engine(options);
    if(crossing){
        if(!options.qwen4_short_dense_attention || coding.size()!=2048)
            throw std::invalid_argument("C8 crossing requires the dense 2048 fixture");
        std::array<std::vector<TokenId>,lanes> inputs;
        std::array<GenerationResult,lanes> references;
        for(int i=0;i<lanes;++i){
            inputs[i]=coding;
            inputs[i].resize(2044+i,coding.back());
            references[i]=engine.generate(engine.prepare_tokens(inputs[i]),request(640));
        }
        std::vector<GenerationHandle> pending;
        for(const auto& input:inputs)pending.push_back(engine.submit(engine.prepare_tokens(input),request(640)));
        for(int i=0;i<lanes;++i){
            const auto got=pending[i].wait();
            if(got.generated_token_ids.size()!=640 || got.generated_token_ids!=references[i].generated_token_ids ||
               counters(got.speculative)!=counters(references[i].speculative))
                throw std::runtime_error("C8 dense crossing changed IDs or counters for lane "+std::to_string(i));
        }
        if(!rounds)throw std::runtime_error("C8 dense crossing never reached eight lanes");
        std::cout<<"PASS C8 dense crossing 2044..2051 + 640 IDs and counters, rounds="<<rounds<<std::endl;
        return;
    }
    if(complete){
        using Clock=std::chrono::steady_clock;
        const auto cold=engine.generate(engine.prepare_tokens(coding),request(513));
        if(cold.generated_token_ids.size()!=513)throw std::runtime_error("truncated isolated output");
        const int repeats=std::getenv("NINFER_QWEN4_C8_LONG_RUN")?11:3;
        for(int repeat=0;repeat<repeats;++repeat){
            const auto before=engine.runtime_stats();
            const auto first=Clock::now();
            std::vector<GenerationHandle> handles;
            for(int row=0;row<lanes;++row)
                handles.push_back(engine.submit(engine.prepare_tokens(coding),request(513)));
            double prefill=0;
            std::uint64_t drafted=0,accepted=0;
            for(auto& handle:handles){
                auto result=handle.wait();
                prefill+=result.timings.prefill_seconds;
                drafted+=result.speculative.drafted_tokens;
                accepted+=result.speculative.accepted_tokens;
                if(result.generated_token_ids!=cold.generated_token_ids || result.reused_prompt_tokens)
                    throw std::runtime_error("C8 continuation or prefix reuse changed");
            }
            const double wall=std::chrono::duration<double>(Clock::now()-first).count();
            (void)engine.memory_summary();
            const auto after=engine.runtime_stats();
            if(after.committed_decode_tokens-before.committed_decode_tokens!=4096 || !tokens)
                throw std::runtime_error("C8 committed length or occupancy changed");
            std::cout<<"C8 chunk="<<options.prefill_chunk<<" repeat="<<repeat<<" wall="<<wall<<" end_to_end="<<4104/wall
                     <<" decode="<<4096/(after.decode_wall_seconds-before.decode_wall_seconds)
                     <<" prefill_seconds="<<prefill<<" prefill_rate="<<16384/prefill
                     <<" other_seconds="<<wall-prefill-(after.decode_wall_seconds-before.decode_wall_seconds)
                     <<" accepted="<<accepted<<" drafted="<<drafted
                     <<" full_rounds="<<rounds<<" tokens_per_lane_round="<<double(tokens)/(lanes*rounds)
                     <<" round_ms="<<1000*seconds/rounds
                     <<" full_tokens="<<tokens<<" full_seconds="<<seconds<<" full_rate="<<tokens/seconds<<std::endl;
            tokens=0;seconds=0;rounds=0;
        }
        return;
    }
    std::array<std::vector<TokenId>,lanes> prompts;
    std::array<GenerationResult,lanes> expected;
    for(int i=0;i<lanes;++i){
        prompts[i].assign(coding.begin(),coding.begin()+128+13*i);
        expected[i]=engine.generate(engine.prepare_tokens(prompts[i]),request(128+3*i));
    }
    for(int pass=0;pass<2;++pass){
        std::vector<GenerationHandle> pending;
        const auto before=rounds.load();
        for(int i=0;i<lanes+1;++i){
            const int index=(i+pass)%lanes;
            auto settings=request(128+3*index);
            if(pass && i==1)settings.stop.token_ids={expected[index].generated_token_ids.at(77)};
            pending.push_back(engine.submit(engine.prepare_tokens(prompts[index]),settings));
        }
        for(int i=0;i<=lanes;++i){
            const auto& reference=expected[(i+pass)%lanes];
            auto result=pending[i].wait(nullptr,CancellationView([&]{return pass && i==0 && rounds.load()>before;}));
            const auto& ids=result.generated_token_ids;
            const auto& target=reference.generated_token_ids;
            if(pass && i==0){
                if(result.finish_reason!=FinishReason::Cancelled || ids.size()>=target.size())
                    throw std::runtime_error("concurrent cancellation failed");
            }else if(pass && i==1){
                const auto stop=std::find(target.begin(),target.end(),target.at(77));
                if(result.finish_reason!=FinishReason::StopToken || ids.size()!=std::size_t(stop-target.begin()+1))
                    throw std::runtime_error("concurrent stop boundary changed");
            }else if(ids.size()!=target.size() || result.finish_reason!=reference.finish_reason ||
                     (options.speculative.selection_policy==DraftSelectionPolicy::Fixed &&
                      counters(result.speculative)!=counters(reference.speculative)))
                throw std::runtime_error("concurrent retirement or speculative counters changed");
            if(ids.size()>target.size() || !std::equal(ids.begin(),ids.end(),target.begin()))
                throw std::runtime_error("concurrent tokens differ from isolated run");
        }
    }
    if(!rounds || !tokens || seconds<=0)throw std::runtime_error("no eight-lane decode rounds");
    std::cout<<"PASS TP4 C8 isolated IDs, stop, cancellation, slot reuse, full rounds="<<rounds
             <<" tokens="<<tokens<<" seconds="<<seconds<<" aggregate="<<tokens/seconds<<std::endl;
}
} // namespace

int main(){
    const char* artifact=std::getenv("NINFER_QWEN4_ARTIFACT");
    const char* fixture=std::getenv("NINFER_QWEN4_INPUT_IDS");
    const char* policy=std::getenv("NINFER_QWEN4_DFLASH_POLICY");
    if(!artifact || !fixture || !policy)return 77;
    try{
        DraftSelectionPolicy selection;
        const std::string mode(policy);
        if(mode=="fixed" || (mode=="mtp" && std::getenv("NINFER_QWEN4_C8")))selection=DraftSelectionPolicy::Fixed;
        else if(mode=="acceptance")selection=DraftSelectionPolicy::Acceptance;
        else if(mode=="throughput")selection=DraftSelectionPolicy::Throughput;
        else throw std::invalid_argument("NINFER_QWEN4_DFLASH_POLICY must be fixed, acceptance or throughput");
        std::ifstream input(fixture);std::vector<TokenId> coding;
        for(TokenId id;input>>id;)coding.push_back(id);
        if(!input.eof() || coding.size()!=2048)throw std::invalid_argument("DF2 Engine gate requires the complete explicit 2048-ID fixture");
        EngineOptions options;options.artifact_path=artifact;options.tp=4;options.devices={0,1,2,3};
        options.qwen4_short_dense_attention=std::getenv("NINFER_QWEN4_DFLASH_DENSE")!=nullptr;
        options.max_context=options.qwen4_short_dense_attention?2688:context;
        options.kv_capacity=KvCapacityPolicy::explicit_capacity(options.max_context);
        options.prefill_chunk=1024;options.kv_cache=KvCacheStorage::Int8Group64;options.prefix_cache_tokens=0;
        options.qwen4_df2_row_prefill=std::getenv("NINFER_QWEN4_DF2_ROW_PREFILL")!=nullptr;
        options.volta_fast_decode=true;options.qwen4_hcx_w16=true;
        options.speculative.backend=SpeculativeBackend::DFlash;options.speculative.draft_tokens=7;
        options.speculative.selection_policy=selection;options.speculative.selection_interval=16;
        options.speculative.proposal_head=std::getenv("NINFER_QWEN4_OPTIMIZED_HEAD")?ProposalHead::Optimized:ProposalHead::Full;
        if(std::getenv("NINFER_QWEN4_FROZEN")){
            frozen_lifecycle(options,coding);return 0;
        }
        if(std::getenv("NINFER_QWEN4_C8")){
            if(mode=="mtp"){
                options.speculative.backend=SpeculativeBackend::Mtp;
                options.speculative.draft_tokens=4;
            }
            concurrent(options,coding);
            return 0;
        }
        options.use_cuda_graph=false;
        const auto eager=exercise(options,coding);
        options.use_cuda_graph=true;
        const auto graphs=exercise(options,coding);
        if(selection!=DraftSelectionPolicy::Throughput){
            if(eager.size()!=graphs.size())throw std::runtime_error("DF2 eager/Graph case sets differ");
            for(std::size_t i=0;i<eager.size();++i)equal(eager[i],graphs[i]);
        }
        std::cout<<"PASS fixed/adaptive DF2 public Engine lifecycle, stop, cancellation, reset, tails and sampling rejection\n";
        return 0;
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
