#include "ninfer/engine.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <tuple>

namespace {
using namespace ninfer;
struct Observation {
    GenerationResult result;
    std::vector<std::uint16_t> logits;
};
void equal(const Observation& a,const Observation& b){
    const auto counters=[](const SpeculativeStats& s){
        return std::tie(s.backend,s.enabled,s.draft_window,s.rounds,s.drafted_tokens,
                        s.accepted_tokens,s.fallback_steps,s.accepted_per_position);
    };
    if(a.result.generated_token_ids!=b.result.generated_token_ids || a.logits!=b.logits ||
       a.result.finish_reason!=b.result.finish_reason || a.result.content!=b.result.content ||
       a.result.reasoning!=b.result.reasoning || counters(a.result.speculative)!=counters(b.result.speculative)){
        const auto first_difference=[](const auto& left,const auto& right){
            std::size_t at=0;
            while(at<std::min(left.size(),right.size()) && left[at]==right[at])++at;
            return at;
        };
        std::cerr<<"comparison IDs="<<(a.result.generated_token_ids==b.result.generated_token_ids)
                 <<" first_id_difference="<<first_difference(a.result.generated_token_ids,b.result.generated_token_ids)
                 <<" logits="<<(a.logits==b.logits)<<" logit_sizes="<<a.logits.size()<<'/'<<b.logits.size()
                 <<" first_logit_difference="<<first_difference(a.logits,b.logits)
                 <<" finish="<<(a.result.finish_reason==b.result.finish_reason)
                 <<" content="<<(a.result.content==b.result.content)
                 <<" reasoning="<<(a.result.reasoning==b.result.reasoning)
                 <<" counters="<<(counters(a.result.speculative)==counters(b.result.speculative))
                 <<" rounds="<<a.result.speculative.rounds<<'/'<<b.result.speculative.rounds
                 <<" accepted="<<a.result.speculative.accepted_tokens<<'/'<<b.result.speculative.accepted_tokens
                 <<'\n';
        throw std::runtime_error("Qwen4 eager/Graph IDs, logits, output or speculative counters differ");
    }
}

void test_prefix_reuse(Engine& engine,const std::vector<TokenId>& coding,bool mtp){
    constexpr std::size_t chunk=1024;
    RequestOptions request;
    request.execution.requested_output_tokens=24;
    request.execution.sampling.temperature=0;
    request.execution.sampling.seed=17;
    request.stop.include_model_defaults=false;
    const auto run=[&](const std::vector<TokenId>& ids,std::size_t expected_reuse,
                       PrefixReusePath path,bool request_reuse=true,bool prepared_reuse=true){
        auto settings=request;
        settings.execution.allow_prefix_reuse=request_reuse;
        const auto computed_before=engine.runtime_stats().computed_prefill_tokens;
        const auto result=engine.generate(engine.prepare_tokens(ids,prepared_reuse),settings);
        (void)engine.memory_summary();
        const auto computed=engine.runtime_stats().computed_prefill_tokens-computed_before;
        if(result.reused_prompt_tokens!=expected_reuse || result.prefix_reuse_path!=path ||
           computed!=ids.size()-expected_reuse || result.generated_token_ids.size()!=24)
            throw std::runtime_error("Qwen4 prefix checkpoint differs: input="+std::to_string(ids.size())+
                " reused="+std::to_string(result.reused_prompt_tokens)+"/"+std::to_string(expected_reuse)+
                " computed="+std::to_string(computed)+" outputs="+std::to_string(result.generated_token_ids.size()));
        std::cout<<"Qwen4 prefix input="<<ids.size()<<" cached="<<result.reused_prompt_tokens
                 <<" computed="<<computed<<std::endl;
        return Observation{result,engine.debug_last_round_logits_bf16()};
    };
    const std::vector<TokenId> prefix(coding.begin(),coding.begin()+chunk);
    const auto initial=run(prefix,0,PrefixReusePath::FullReset);
    equal(initial,run(prefix,prefix.size(),PrefixReusePath::AppendAtFrontier));

    auto extended=coding;
    extended[chunk]=initial.result.generated_token_ids.front();
    const auto appended=run(extended,chunk,PrefixReusePath::AppendAtFrontier);
    auto edited=extended;
    edited[chunk+128]=extended[chunk+128]==9707?8948:9707;
    const auto restored=run(edited,chunk,PrefixReusePath::RestorePrefixCheckpoint);
    equal(restored,run(edited,0,PrefixReusePath::FullReset,false));
    equal(appended,run(extended,0,PrefixReusePath::FullReset));
    equal(appended,run(extended,0,PrefixReusePath::FullReset,true,false));

    run(prefix,0,PrefixReusePath::FullReset);
    auto different_lookahead=extended;
    different_lookahead[chunk]=extended[chunk]==9707?8948:9707;
    const auto miss=run(different_lookahead,mtp?0:chunk,
        mtp?PrefixReusePath::FullReset:PrefixReusePath::AppendAtFrontier);
    equal(miss,run(different_lookahead,0,PrefixReusePath::FullReset,false));

    run(prefix,0,PrefixReusePath::FullReset);
    const auto before=engine.runtime_stats().decode_rounds;
    auto cancel_request=request;
    cancel_request.execution.requested_output_tokens=96;
    auto handle=engine.submit(engine.prepare_tokens(prefix),cancel_request);
    const auto cancelled=handle.wait(nullptr,CancellationView([&]{return engine.runtime_stats().decode_rounds>before;}));
    if(cancelled.finish_reason!=FinishReason::Cancelled)
        throw std::runtime_error("Qwen4 prefix cancellation did not retire the active request");
    (void)engine.memory_summary();
    equal(initial,run(prefix,0,PrefixReusePath::FullReset));
    // A five-token final prefill uses a verifier bank instead of slot 0.
    // Retaining its prefix must survive enough decode rounds to reuse both
    // verifier banks, and agree with independent cold computation.
    std::vector<TokenId> short_tail(coding.begin(),coding.begin()+chunk+5);
    short_tail[chunk]=initial.result.generated_token_ids.front();
    const auto short_initial=run(short_tail,chunk,PrefixReusePath::AppendAtFrontier);
    equal(short_initial,run(short_tail,short_tail.size(),PrefixReusePath::AppendAtFrontier));
    equal(short_initial,run(short_tail,0,PrefixReusePath::FullReset,false));
    std::cout<<"PASS Qwen4 prefix exact replay, append, edit, MTP lookahead, short tail, opt-outs and cancel\n";
}

void test_image_prefix(EngineOptions options){
    options.max_context=16384;
    options.kv_capacity=KvCapacityPolicy::explicit_capacity(options.max_context);
    const bool short_history=std::getenv("NINFER_QWEN4_IMAGE_PREFIX_SHORT")!=nullptr;
    options.prefill_chunk=short_history?128:512;
    options.enable_vision=true;
    options.vision_max_tokens=4096;
    options.qwen4_vision_max_item_tokens=2048;
    RequestOptions settings;
    settings.execution.requested_output_tokens=24;
    settings.execution.sampling.temperature=0;
    settings.stop.include_model_defaults=false;
    const auto input=[short_history](int color,bool append,bool second,bool edit){
        const int width=short_history?256:1440,height=short_history?256:900;
        const std::string header="P6\n"+std::to_string(width)+" "+std::to_string(height)+"\n255\n";
        OwnedMedia media{.kind=MediaKind::Image,.bytes={header.begin(),header.end()}};
        for(int i=0;i<width*height;++i){media.bytes.push_back(color?0:255);media.bytes.push_back(0);media.bytes.push_back(color?255:0);}
        PromptInput prompt;prompt.options.enable_thinking=false;
        std::string reference="Reference lines:\n";
        for(int i=0;i<(short_history?30:300);++i)reference+="Row "+std::to_string(i)+": alpha beta gamma delta.\n";
        prompt.messages.push_back({.parts={{.text=reference},{.kind=MessagePartKind::Media,.media=media},{.text=reference},
            {.text=edit?"Describe the color briefly. Changed instruction.":"Describe the color briefly."}}});
        if(append){
            prompt.messages.push_back({.role=ChatRole::Assistant,.parts={{.text="The image shows a solid color."}}});
            prompt.messages.push_back({.parts={{.text="Which color? Answer in a sentence."}}});
        }
        if(second)prompt.messages.back().parts.push_back({.kind=MessagePartKind::Media,.media=std::move(media)});
        return prompt;
    };
    std::vector<Observation> eager;
    const bool fc32=std::getenv("NINFER_QWEN4_IMAGE_PREFIX_FC32")!=nullptr;
    for(bool graphs:{false,true}){
        if(fc32 && !graphs)continue;
        options.use_cuda_graph=graphs;options.qwen4_mtp4_early_verify=graphs;
        Engine engine(options);engine.debug_enable_logit_capture(std::getenv("NINFER_QWEN4_IMAGE_PREFIX_FAST")==nullptr);
        const auto run=[&](int color,bool append,bool second,bool edit,bool reuse){
            auto request=settings;request.execution.allow_prefix_reuse=reuse;
            const auto before=engine.runtime_stats().computed_prefill_tokens;
            auto prepared=engine.prepare(input(color,append,second,edit));
            const auto prompt_tokens=prepared.summary().prompt_tokens;
            const auto result=engine.generate(std::move(prepared),request);
            if(engine.runtime_stats().computed_prefill_tokens-before!=prompt_tokens-result.reused_prompt_tokens)
                throw std::runtime_error("image prefix computed-token accounting differs");
            std::cout<<"image prefix graph="<<graphs<<" color="<<color<<" append="<<append<<" second="<<second
                     <<" edit="<<edit<<" cached="<<result.reused_prompt_tokens<<"/"<<prompt_tokens<<std::endl;
            return Observation{result,engine.debug_last_round_logits_bf16()};
        };
        const auto first=run(0,false,false,false,true);
        const auto repeat=run(0,false,false,false,true);
        if(repeat.result.reused_prompt_tokens!=repeat.result.prompt.prompt_tokens)
            throw std::runtime_error("identical image prompt failed full prefix hit");
        equal(first,repeat);
        std::vector<Observation> observed{first};
        for(auto [color,append,second,edit]:{std::tuple{0,true,false,false},std::tuple{0,true,false,true},
                std::tuple{0,true,true,true},std::tuple{1,true,true,true},std::tuple{0,false,false,false}}){
            const auto cached=run(color,append,second,edit,true);
            if(color==0 && second && cached.result.reused_prompt_tokens<=static_cast<unsigned>(short_history?512:4096))
                throw std::runtime_error("appended image failed to retain the complete earlier image");
            if(!cached.result.reused_prompt_tokens)throw std::runtime_error("image history mutation lost the matching text/media prefix");
            const auto cold=run(color,append,second,edit,false);
            equal(cached,cold);observed.push_back(cached);
            // Reinstate a cache lineage for the next mutation.
            (void)run(color,append,second,edit,true);
        }
        const std::vector<TokenId> raw{9707,8948,9707,8948,9707};
        auto text=engine.generate(engine.prepare_tokens(raw),settings);
        if(text.reused_prompt_tokens)throw std::runtime_error("media/text transition reused incompatible positions");
        const auto after_text=run(0,false,false,false,true);equal(first,after_text);
        if(after_text.result.reused_prompt_tokens)throw std::runtime_error("text/media transition reused incompatible positions");
        if(graphs && !fc32){
            for(std::size_t i=0;i<eager.size();++i)equal(eager[i],observed[i]);
        }else eager=std::move(observed);
    }
    std::cout<<"PASS image prefix repeat/append/edit/add-image/change-image/text transitions, exact IDs/logits/counters; eager/Graph parity when admitted\n";
}

void check_automatic_kv(const Engine& engine,const EngineOptions& options){
    constexpr std::uint32_t page_tokens=64;
    const auto memory=engine.memory_summary();
    const auto pages=(options.max_context+page_tokens-1)/page_tokens;
    if(memory.kv_capacity_mode!=KvCapacityMode::Automatic ||
       memory.kv_capacity_page_groups!=pages || memory.kv_capacity_max_page_groups!=pages ||
       memory.kv_capacity!=pages*page_tokens || memory.max_context!=options.max_context ||
       memory.kv_capacity_headroom_bytes!=options.kv_capacity.automatic_headroom_bytes ||
       memory.planned_slack_bytes<memory.kv_capacity_headroom_bytes ||
       memory.runtime_reservation_bytes>memory.available_after_weights_bytes ||
       memory.minimum_runtime_reservation_bytes>memory.runtime_reservation_bytes)
        throw std::runtime_error("Qwen4 auto KV did not reserve the expected full fitting page-aligned context");
}

void test_ram_kv(EngineOptions options,const std::vector<TokenId>& coding,bool evict){
    constexpr std::uint32_t page_tokens=64;
    const auto cap=options.ram_kv.gpu_tokens;
    const auto occupied=evict?(cap+options.prefill_chunk+page_tokens-1)/page_tokens*page_tokens+60:
                              static_cast<std::uint32_t>(coding.size());
    constexpr std::uint32_t outputs=24;
    if(occupied+outputs+options.speculative.draft_tokens>options.max_context ||
       (!evict && occupied+outputs+options.speculative.draft_tokens>cap))
        throw std::invalid_argument("Qwen4 RAM KV test needs room for its prompt and verification lookahead");
    std::vector<TokenId> ids;
    ids.reserve(occupied);
    for(std::uint32_t i=0;i<occupied;++i)ids.push_back(coding[i%coding.size()]);
    RequestOptions request;
    request.execution.requested_output_tokens=outputs;
    request.execution.sampling.temperature=0;
    request.execution.sampling.seed=17;
    request.stop.include_model_defaults=false;
    const auto run=[&](Engine& engine,bool expect_archive){
        const auto memory_before=engine.memory_summary();
        const auto stats_before=engine.runtime_stats();
        auto result=engine.generate(engine.prepare_tokens(ids),request);
        const auto memory=engine.memory_summary();
        const auto stats=engine.runtime_stats();
        const auto transfers=memory.ram_kv_transfer_bytes-memory_before.ram_kv_transfer_bytes;
        if(result.generated_token_ids.size()!=outputs || result.finish_reason!=FinishReason::OutputLimit ||
           result.reused_prompt_tokens!=0 || result.prefix_reuse_path!=PrefixReusePath::FullReset ||
           stats.computed_prefill_tokens-stats_before.computed_prefill_tokens!=occupied ||
           stats.committed_decode_tokens-stats_before.committed_decode_tokens!=outputs-1 ||
           memory.max_context!=options.max_context ||
           (expect_archive && (memory.kv_capacity!=cap || memory.ram_kv_gpu_tokens!=cap ||
             memory.ram_kv_archive_bytes==0 || memory.ram_kv_archive_bytes>options.ram_kv.budget_bytes)) ||
           (!expect_archive && (memory.ram_kv_gpu_tokens!=0 || memory.ram_kv_archive_bytes!=0)) ||
           ((transfers>0)!=(expect_archive && evict)))
            throw std::runtime_error("Qwen4 RAM KV public Engine counters, residency or logical capacity differ");
        std::cout<<"Qwen4 RAM KV graphs="<<(memory.cuda_graph_node_count>0)<<" input="<<occupied
                 <<" resident_cap="<<memory.ram_kv_gpu_tokens<<" transferred="<<transfers<<'\n';
        return Observation{std::move(result),engine.debug_last_round_logits_bf16()};
    };
    Observation eager;
    for(bool graphs:{false,true}){
        options.use_cuda_graph=graphs;
        Engine engine(options);
        engine.debug_enable_logit_capture(true);
        const auto first=run(engine,true);
        equal(first,run(engine,true));
        if(graphs){
            if(engine.memory_summary().cuda_graph_node_count==0)
                throw std::runtime_error("Qwen4 RAM KV public Engine did not capture Graphs");
            equal(eager,first);
        }else eager=first;
    }
    if(!evict){
        auto complete=options;
        complete.ram_kv={};
        complete.kv_capacity=KvCapacityPolicy::explicit_capacity(complete.max_context);
        Engine engine(complete);
        engine.debug_enable_logit_capture(true);
        equal(eager,run(engine,false));
    }
    std::cout<<"PASS Qwen4 RAM KV "<<(evict?"eviction Graph/eager and cold replay":
                                            "zero-transfer Graph/eager, cold replay and complete GPU parity")<<'\n';
}

void test_ram_kv_cpu_vision(EngineOptions options,bool evict){
    constexpr std::uint32_t outputs=24;
    const auto cap=options.ram_kv.gpu_tokens;
    const auto occupied_target=evict?cap+options.prefill_chunk+60:2048U;
    if(occupied_target+outputs+options.speculative.draft_tokens>=options.max_context)
        throw std::invalid_argument("CPU Vision RAM KV qualification needs logical context beyond its test frontier");
    options.enable_vision=true;options.vision_device=VisionDevice::Cpu;
    options.vision_max_tokens=1024;options.qwen4_vision_max_item_tokens=1024;
    options.ram_kv.context_per_gpu_token=1;
    RequestOptions request;
    request.execution.requested_output_tokens=outputs;
    request.execution.sampling.temperature=0;
    request.stop.include_model_defaults=false;
    const auto input=[](int color,std::size_t lines){
        const std::string header="P6\n256 256\n255\n";
        OwnedMedia media{.kind=MediaKind::Image,.bytes={header.begin(),header.end()}};
        for(int i=0;i<256*256;++i){media.bytes.push_back(color?0:255);media.bytes.push_back(0);media.bytes.push_back(color?255:0);}
        std::string reference;
        const std::string row="Reference row: alpha beta gamma delta.\n";
        reference.reserve(lines*row.size());
        for(std::size_t i=0;i<lines;++i)reference+=row;
        PromptInput prompt;prompt.options.enable_thinking=false;
        prompt.messages.push_back({.parts={{.text="Remember the color of this image.\n"},
            {.kind=MessagePartKind::Media,.media=std::move(media)},
            {.text=std::move(reference)},
            {.text="What solid color is the image? Answer in English, starting with the color name."}}});
        return prompt;
    };
    std::size_t lines=0;
    std::vector<Observation> eager;
    for(bool graphs:{false,true}){
        options.use_cuda_graph=graphs;
        Engine engine(options);engine.debug_enable_logit_capture(true);
        if(!graphs){
            std::size_t low=0,high=occupied_target;
            while(low<high){
                const auto middle=low+(high-low)/2;
                if(engine.count_tokens(input(0,middle))<occupied_target)low=middle+1;
                else high=middle;
            }
            lines=low;
        }
        std::vector<Observation> observed;
        for(int color:{0,1,0}){
            const auto before=engine.memory_summary();
            const auto stats_before=engine.runtime_stats();
            auto prompt=engine.prepare(input(color,lines));
            const auto count=prompt.summary().prompt_tokens;
            if(count+outputs+options.speculative.draft_tokens>=options.max_context ||
               count<occupied_target || (evict?count<=cap:count+outputs+5>cap))
                throw std::runtime_error("CPU Vision RAM KV prompt did not exercise its intended residency");
            auto result=engine.generate(std::move(prompt),request);
            const auto memory=engine.memory_summary();
            const auto transfers=memory.ram_kv_transfer_bytes-before.ram_kv_transfer_bytes;
            const auto stats=engine.runtime_stats();
            if(result.generated_token_ids.size()!=outputs || result.reused_prompt_tokens ||
               result.prefix_reuse_path!=PrefixReusePath::FullReset ||
               result.finish_reason!=FinishReason::OutputLimit ||
               stats.computed_prefill_tokens-stats_before.computed_prefill_tokens!=count ||
               memory.max_context!=options.max_context || memory.ram_kv_gpu_tokens!=cap ||
               !memory.ram_kv_archive_bytes || memory.ram_kv_archive_bytes>options.ram_kv.budget_bytes ||
               ((transfers>0)!=evict))
                throw std::runtime_error("CPU Vision RAM KV logical/resident capacity, transfer or publication differs");
            std::string answer=result.content;
            std::transform(answer.begin(),answer.end(),answer.begin(),[](unsigned char c){return static_cast<char>(std::tolower(c));});
            if(answer.find(color?"blue":"red")==std::string::npos)
                throw std::runtime_error("CPU Vision RAM KV did not retain the checked image color");
            std::cout<<"CPU Vision RAM KV graph="<<graphs<<" color="<<color<<" input="<<count
                     <<" resident="<<cap<<" transferred="<<transfers<<std::endl;
            observed.push_back({std::move(result),engine.debug_last_round_logits_bf16()});
        }
        equal(observed.front(),observed.back());
        if(graphs){
            if(!engine.memory_summary().cuda_graph_node_count)
                throw std::runtime_error("CPU Vision RAM KV did not capture CUDA Graphs");
            for(std::size_t i=0;i<observed.size();++i)equal(eager[i],observed[i]);
        }else eager=std::move(observed);
    }
    if(!evict){
        options.ram_kv={};
        options.max_context=cap;
        options.kv_capacity=KvCapacityPolicy::explicit_capacity(cap);
        Engine complete(options);complete.debug_enable_logit_capture(true);
        for(int color:{0,1}){
            auto result=complete.generate(complete.prepare(input(color,lines)),request);
            equal(eager[color],{std::move(result),complete.debug_last_round_logits_bf16()});
        }
    }
    std::cout<<"PASS CPU Vision + RAM KV None/MTP: changed image, cold replay, full logits/IDs/counters, "
             <<(evict?"eviction eager/Graph":"zero-transfer complete-GPU parity")<<'\n';
}

void test_early_verifier(const char* artifact,const std::vector<TokenId>& coding,
                         const std::vector<TokenId>& long_input={}){
    constexpr unsigned continuation=513;
    EngineOptions options;
    options.artifact_path=artifact;
    options.devices={0,1,2,3};
    options.tp=4;
    const char* capacity=std::getenv("NINFER_QWEN4_CAPACITY");
    options.max_context=capacity?std::stoul(capacity):262144;
    options.kv_capacity=KvCapacityPolicy::explicit_capacity(options.max_context);
    const char* chunk=std::getenv("NINFER_QWEN4_PREFILL_CHUNK");
    if(chunk)options.prefill_chunk=std::stoi(chunk);
    options.kv_cache=KvCacheStorage::Int8Group64;
    options.use_cuda_graph=true;
    options.volta_fast_decode=true;
    options.qwen4_short_dense_attention=true;
    options.qwen4_mtp4_draft_dense_attention=std::getenv("NINFER_QWEN4_MTP4_DRAFT_DENSE_ATTENTION")!=nullptr;
    options.qwen4_mtp4_target_dense_attention=std::getenv("NINFER_QWEN4_MTP4_TARGET_DENSE_ATTENTION")!=nullptr;
    options.qwen4_mtp4_early_verify=true;
    options.qwen4_hcx_w16=std::getenv("NINFER_QWEN4_HCX_W16")!=nullptr;
    options.qwen4_mtp4_long_context=!long_input.empty();
    if(options.qwen4_mtp4_long_context && !chunk)options.prefill_chunk=8192;
    options.prefix_cache_tokens=0;
    options.speculative.backend=SpeculativeBackend::Mtp;
    options.speculative.draft_tokens=4;
    options.speculative.proposal_head=ProposalHead::Optimized;
    if(std::getenv("NINFER_QWEN4_PREFIX_TEST")){
        options.max_context=4099;
        options.kv_capacity=KvCapacityPolicy::automatic();
    }
    Engine engine(options);
    if(std::getenv("NINFER_QWEN4_PREFIX_TEST")){
        std::cout<<"Qwen4 TP4 MTP4 prefix and auto KV qualification"<<std::endl;
        check_automatic_kv(engine,options);
        test_prefix_reuse(engine,coding,true);
        return;
    }

    RequestOptions request;
    request.execution.requested_output_tokens=continuation;
    request.execution.allow_prefix_reuse=false;
    request.execution.sampling.temperature=0;
    request.execution.sampling.seed=17;
    request.stop.include_model_defaults=false;
    request.stop.publish_stop_token=true;
    request.output.raw=true;
    request.output.preserve_special_tokens=true;
    const auto check=[&](const RuntimeStats& before,const GenerationResult& result,std::size_t occupied){
        (void)engine.memory_summary();
        const auto after=engine.runtime_stats();
        const auto& stats=result.speculative;
        if(result.generated_token_ids.empty() || stats.draft_window!=4 || stats.accepted_per_position.size()!=4 ||
           after.computed_prefill_tokens-before.computed_prefill_tokens!=occupied ||
           after.committed_decode_tokens-before.committed_decode_tokens!=result.generated_token_ids.size()-1 ||
           after.speculative_accepted_tokens-before.speculative_accepted_tokens!=stats.accepted_tokens ||
           after.speculative_drafted_tokens-before.speculative_drafted_tokens!=stats.drafted_tokens ||
           after.decode_rounds-before.decode_rounds!=stats.rounds)
            throw std::runtime_error("Qwen4 early MTP4 publication accounting differs");
    };
    const auto run=[&](const std::vector<TokenId>& ids,const RequestOptions& settings){
        const auto before=engine.runtime_stats();
        const auto result=engine.generate(engine.prepare_tokens(ids,false),settings);
        check(before,result,ids.size());
        std::cout<<"Qwen4 early MTP4 outputs="<<result.generated_token_ids.size()<<" rounds="
                 <<result.speculative.rounds<<" drafted="<<result.speculative.drafted_tokens<<" accepted="
                 <<result.speculative.accepted_tokens<<'\n';
        return result;
    };
    if(!long_input.empty()){
        auto settings=request;
        settings.execution.requested_output_tokens=64;
        const auto full=run(long_input,settings);
        if(full.finish_reason!=FinishReason::OutputLimit || full.generated_token_ids.size()!=64 ||
           full.speculative.drafted_tokens<16)
            throw std::runtime_error("Qwen4 long MTP4 did not complete enough rounds to refresh Page4");

        auto stopped=settings;
        const auto stop=full.generated_token_ids[24];
        stopped.stop.token_ids={stop};
        const auto last=std::find(full.generated_token_ids.begin(),full.generated_token_ids.end(),stop)+1;
        const auto actual=run(long_input,stopped);
        if(actual.finish_reason!=FinishReason::StopToken || actual.generated_token_ids.size()!=
                static_cast<std::size_t>(last-full.generated_token_ids.begin()) ||
           !std::equal(actual.generated_token_ids.begin(),actual.generated_token_ids.end(),full.generated_token_ids.begin()))
            throw std::runtime_error("Qwen4 long MTP4 stop changed the committed prefix");

        const auto before=engine.runtime_stats();
        auto handle=engine.submit(engine.prepare_tokens(long_input,false),settings);
        const CancellationView close([&]{return engine.runtime_stats().decode_rounds>=before.decode_rounds+5;});
        const auto cancelled=handle.wait(nullptr,close);
        check(before,cancelled,long_input.size());
        if(cancelled.finish_reason!=FinishReason::Cancelled || cancelled.generated_token_ids.size()>=64 ||
           !std::equal(cancelled.generated_token_ids.begin(),cancelled.generated_token_ids.end(),
                       full.generated_token_ids.begin()))
            throw std::runtime_error("Qwen4 long MTP4 cancelled prefix differs");

        auto changed=long_input;
        changed[changed.size()-1024]=changed[changed.size()-1024]==9707?8948:9707;
        (void)run(changed,settings);
        equal({full,{}},{run(long_input,settings),{}});
        std::cout<<"PASS Qwen4 long MTP4 refresh, committed counters, stop, cancellation and changed-input replay\n";
        return;
    }
    const auto full=run(coding,request);
    if(full.finish_reason!=FinishReason::OutputLimit || full.generated_token_ids.size()!=continuation)
        throw std::runtime_error("Qwen4 early MTP4 did not reach the full fixture output budget");
    // Capture requests use the ordinary native verifier while sharing the artifact and physical head layout.
    engine.debug_enable_logit_capture(true);
    const auto reference=run(coding,request);
    engine.debug_enable_logit_capture(false);
    if(reference.generated_token_ids!=full.generated_token_ids)
        throw std::runtime_error("Qwen4 early MTP4 changed the retained 2K continuation");

    auto stopped=request;
    const auto stop=full.generated_token_ids[2];
    stopped.stop.token_ids={stop};
    const auto end=std::find(full.generated_token_ids.begin(),full.generated_token_ids.end(),stop)+1;
    const auto actual=run(coding,stopped);
    if(actual.finish_reason!=FinishReason::StopToken ||
       !std::equal(actual.generated_token_ids.begin(),actual.generated_token_ids.end(),full.generated_token_ids.begin(),end))
        throw std::runtime_error("Qwen4 early MTP4 stop licensed the wrong prefix");

    auto changed=coding;
    changed[1024]=coding[1024]==9707?8948:9707;
    auto short_request=request;
    short_request.execution.requested_output_tokens=32;
    const auto changed_result=run(changed,short_request);
    for(unsigned budget:{1U,2U,5U,6U,7U}){
        short_request.execution.requested_output_tokens=budget;
        const auto tail=run(changed,short_request);
        if(tail.finish_reason!=FinishReason::OutputLimit || tail.generated_token_ids.size()!=budget ||
           !std::equal(tail.generated_token_ids.begin(),tail.generated_token_ids.end(),changed_result.generated_token_ids.begin()))
            throw std::runtime_error("Qwen4 early MTP4 short budget changed the committed prefix");
    }

    const auto before=engine.runtime_stats();
    auto handle=engine.submit(engine.prepare_tokens(coding,false),request);
    const CancellationView close([&]{return engine.runtime_stats().decode_rounds>=before.decode_rounds+2;});
    const auto cancelled=handle.wait(nullptr,close);
    check(before,cancelled,coding.size());
    if(cancelled.finish_reason!=FinishReason::Cancelled || cancelled.speculative.rounds<2 ||
       cancelled.generated_token_ids.size()>=continuation ||
       !std::equal(cancelled.generated_token_ids.begin(),cancelled.generated_token_ids.end(),full.generated_token_ids.begin()))
        throw std::runtime_error("Qwen4 early MTP4 did not retire the cancelled prefix");
    if(options.qwen4_hcx_w16){
        // The ordinary and W16 requests can share the same graph capacity.
        // Populate both schedules, then replay both from their reset state.
        auto long_prompt=coding;
        long_prompt.insert(long_prompt.end(),coding.end()-4,coding.end());
        const auto ordinary=run(long_prompt,request);
        equal({full,{}},{run(coding,request),{}});
        equal({ordinary,{}},{run(long_prompt,request),{}});
    }
    const auto replay=run(coding,request);
    equal({full,{}},{replay,{}});
    auto crossing=request;
    crossing.execution.requested_output_tokens=576;
    const auto beyond_short_window=run(coding,crossing);
    // The last seven outputs of the shorter run can use different tail
    // widths. Earlier rounds must replay while the longer run crosses 2560.
    const auto common_end=full.generated_token_ids.end()-7;
    if(beyond_short_window.finish_reason!=FinishReason::OutputLimit ||
       beyond_short_window.generated_token_ids.size()!=576 ||
       !std::equal(full.generated_token_ids.begin(),common_end,beyond_short_window.generated_token_ids.begin()))
        throw std::runtime_error("Qwen4 early MTP4 did not preserve the prefix when crossing the short window");
    std::cout<<"PASS Qwen4 TP4 early native MTP4 target IDs, counters, stopping, cancellation, changed input, tails and position 2560\n";
}
}

int main(){
    const char* artifact=std::getenv("NINFER_QWEN4_ARTIFACT");
    const char* width=std::getenv("NINFER_QWEN4_RANKS");
    const char* draft_count=std::getenv("NINFER_QWEN4_DRAFTS");
    const char* fixture=std::getenv("NINFER_QWEN4_INPUT_IDS");
    if(!artifact || !width || !draft_count || !fixture)return 77;
    try{
        using namespace ninfer;
        const int ranks=std::stoi(width),drafts=std::stoi(draft_count);
        if((ranks!=2 && ranks!=4) || drafts<0 || drafts>5)
            throw std::invalid_argument("Qwen4 Engine qualification requires TP2/4 and None/MTP1..5");
        std::ifstream input(fixture);std::vector<TokenId> coding;TokenId id;
        while(input>>id)coding.push_back(id);
        if(!input.eof() || coding.size()!=2048)
            throw std::invalid_argument("Qwen4 Engine qualification requires the explicit 2048-token coding fixture");
        if(std::getenv("NINFER_QWEN4_IMAGE_PREFIX_TEST")){
            EngineOptions options;options.artifact_path=artifact;options.tp=ranks;
            for(int rank=0;rank<ranks;++rank)options.devices.push_back(rank);
            options.kv_cache=KvCacheStorage::Int8Group64;options.volta_fast_decode=true;
            options.qwen4_hcx_w16=true;options.qwen4_short_dense_attention=true;
            options.qwen4_mtp4_draft_dense_attention=true;options.qwen4_mtp4_early_verify=true;
            options.speculative.backend=SpeculativeBackend::Mtp;options.speculative.draft_tokens=4;
            options.speculative.proposal_head=ProposalHead::Optimized;
            test_image_prefix(options);return 0;
        }
        const auto* ram_cap=std::getenv("NINFER_QWEN4_RAM_KV_GPU_TOKENS");
        const bool ram_evict=std::getenv("NINFER_QWEN4_RAM_KV_EVICTION")!=nullptr;
        if(ram_evict && !ram_cap)
            throw std::invalid_argument("Qwen4 RAM KV eviction needs an explicit GPU token cap");
        if(ram_cap){
            if(ranks!=2 || (drafts!=0 && drafts!=4) ||
               std::getenv("NINFER_QWEN4_MTP4_EARLY_VERIFY") ||
               std::getenv("NINFER_QWEN4_PREFIX_TEST"))
                throw std::invalid_argument("Qwen4 RAM KV qualification requires TP2 text None/native MTP4");
            EngineOptions options;
            options.artifact_path=artifact;options.tp=ranks;options.devices={0,1};
            options.kv_cache=KvCacheStorage::Int8Group64;options.prefix_cache_tokens=0;
            options.volta_fast_decode=std::getenv("NINFER_QWEN4_FAST")!=nullptr;
            options.qwen4_hcx_w16=std::getenv("NINFER_QWEN4_HCX_W16")!=nullptr;
            options.qwen4_short_dense_attention=std::getenv("NINFER_QWEN4_SHORT_DENSE_ATTENTION")!=nullptr;
            options.speculative.backend=drafts?SpeculativeBackend::Mtp:SpeculativeBackend::None;
            options.speculative.draft_tokens=drafts;
            if(std::getenv("NINFER_QWEN4_OPTIMIZED_HEAD"))options.speculative.proposal_head=ProposalHead::Optimized;
            options.ram_kv.gpu_tokens=std::stoul(ram_cap);
            if(!options.ram_kv.gpu_tokens)
                throw std::invalid_argument("Qwen4 RAM KV qualification requires a positive GPU token cap");
            if(const char* value=std::getenv("NINFER_QWEN4_RAM_KV_BUDGET_BYTES"))
                options.ram_kv.budget_bytes=std::stoull(value);
            const char* capacity=std::getenv("NINFER_QWEN4_CAPACITY");
            options.max_context=capacity?std::stoul(capacity):16384;
            const char* chunk=std::getenv("NINFER_QWEN4_PREFILL_CHUNK");
            options.prefill_chunk=chunk?std::stoul(chunk):1024;
            options.kv_capacity=KvCapacityPolicy::explicit_capacity(options.ram_kv.gpu_tokens);
            if(std::getenv("NINFER_QWEN4_RAM_KV_CPU_VISION"))
                test_ram_kv_cpu_vision(options,ram_evict);
            else test_ram_kv(options,coding,ram_evict);
            return 0;
        }
        if(std::getenv("NINFER_QWEN4_MTP4_EARLY_VERIFY")){
            if(ranks!=4 || drafts!=4)throw std::invalid_argument("early verifier qualification requires TP4 MTP4");
            std::vector<TokenId> long_input;
            if(const char* path=std::getenv("NINFER_QWEN4_LONG_MTP4_INPUT_IDS")){
                std::ifstream long_file(path);
                while(long_file>>id)long_input.push_back(id);
                if(!long_file.eof() || long_input.size()!=85000)
                    throw std::invalid_argument("long MTP4 qualification requires exactly 85000 input IDs");
            }
            test_early_verifier(artifact,coding,long_input);
            return 0;
        }
        std::vector<Observation> eager;
        EngineOptions control_options;
        for(bool graphs:{false,true}){
        std::vector<Observation> observed;
        EngineOptions options;options.artifact_path=artifact;options.tp=ranks;
        for(int rank=0;rank<ranks;++rank)options.devices.push_back(rank);
        const char* capacity=std::getenv("NINFER_QWEN4_CAPACITY");
        options.max_context=capacity?std::stoul(capacity):262144;
        options.kv_capacity=KvCapacityPolicy::explicit_capacity(options.max_context);
        const char* chunk_option=std::getenv("NINFER_QWEN4_PREFILL_CHUNK");
        options.prefill_chunk=chunk_option?std::stoi(chunk_option):1024;
        options.kv_cache=KvCacheStorage::Int8Group64;options.use_cuda_graph=graphs;options.prefix_cache_tokens=0;
        options.speculative.backend=drafts?SpeculativeBackend::Mtp:SpeculativeBackend::None;
        options.speculative.draft_tokens=drafts;
        if(std::getenv("NINFER_QWEN4_OPTIMIZED_HEAD"))options.speculative.proposal_head=ProposalHead::Optimized;
        options.volta_fast_decode=std::getenv("NINFER_QWEN4_FAST")!=nullptr;
        options.qwen4_hcx_w16=std::getenv("NINFER_QWEN4_HCX_W16")!=nullptr;
        options.qwen4_short_dense_attention=std::getenv("NINFER_QWEN4_SHORT_DENSE_ATTENTION")!=nullptr;
        if(std::getenv("NINFER_QWEN4_PREFIX_TEST")){
            options.max_context=4099;
            options.kv_capacity=KvCapacityPolicy::automatic();
        }
        control_options=options;control_options.use_cuda_graph=false;control_options.speculative.proposal_head=ProposalHead::Full;
        Engine engine(options);engine.debug_enable_logit_capture(true);
        if(std::getenv("NINFER_QWEN4_PREFIX_TEST")){
            std::cout<<"Qwen4 TP"<<ranks<<" drafts="<<drafts<<" graphs="<<graphs
                     <<" prefix and auto KV qualification"<<std::endl;
            if(options.prefill_chunk!=1024)
                throw std::invalid_argument("Qwen4 prefix qualification requires 1024-token chunks");
            check_automatic_kv(engine,options);
            test_prefix_reuse(engine,coding,drafts>0);
            continue;
        }
        auto prompt=[] {
            PromptInput input;input.options.enable_thinking=false;
            input.messages.push_back({.parts={{.text="Write a short Python function that returns the sum of two integers."}}});
            return input;
        };
        RequestOptions request;request.execution.requested_output_tokens=16;
        request.execution.allow_prefix_reuse=false;
        request.execution.sampling.temperature=0;request.execution.sampling.seed=17;
        request.stop.include_model_defaults=false;
        const auto tokens=engine.count_tokens(prompt());
        auto generate=[&](PreparedPrompt prepared,std::size_t input_tokens,const RequestOptions& settings){
            const auto before=engine.runtime_stats();auto result=engine.generate(std::move(prepared),settings);
            // Request completion wakes the consumer just before the executor
            // publishes its final round counters. Join that execution boundary.
            (void)engine.memory_summary();
            const auto after=engine.runtime_stats();
            if(result.generated_token_ids.empty() || after.computed_prefill_tokens-before.computed_prefill_tokens!=input_tokens ||
                after.committed_decode_tokens-before.committed_decode_tokens!=result.generated_token_ids.size()-1)
                throw std::runtime_error("Qwen4 public Engine committed-token accounting differs");
            observed.push_back({result,engine.debug_last_round_logits_bf16()});
            return result;
        };
        auto run=[&](const RequestOptions& settings){return generate(engine.prepare(prompt()),tokens,settings);};
        const auto baseline=run(request);const auto logits=engine.debug_last_round_logits_bf16();
        const auto repeated=run(request);
        if(baseline.generated_token_ids.size()!=16 || baseline.finish_reason!=FinishReason::OutputLimit ||
            baseline.generated_token_ids!=repeated.generated_token_ids || logits!=engine.debug_last_round_logits_bf16() ||
            baseline.speculative.accepted_tokens!=repeated.speculative.accepted_tokens || baseline.speculative.rounds!=repeated.speculative.rounds)
            throw std::runtime_error("Qwen4 public Engine greedy cold replay differs");
        auto stopped=request;const auto stop=baseline.generated_token_ids[2];stopped.stop.token_ids.push_back(stop);
        const auto stopped_result=run(stopped);
        const auto first=std::find(baseline.generated_token_ids.begin(),baseline.generated_token_ids.end(),stop);
        const std::vector<TokenId> expected(baseline.generated_token_ids.begin(),first+1);
        if(stopped_result.finish_reason!=FinishReason::StopToken || stopped_result.generated_token_ids!=expected)
            throw std::runtime_error("Qwen4 public Engine stop did not commit the exact licensed prefix");
        if(run(request).generated_token_ids!=baseline.generated_token_ids)
            throw std::runtime_error("Qwen4 public Engine stop leaked state into the next request");
        auto stochastic=request;stochastic.execution.sampling.temperature=.6F;
        stochastic.execution.sampling.top_k=20;stochastic.execution.sampling.top_p=.95F;
        stochastic.execution.sampling.presence_penalty=.1F;stochastic.execution.sampling.frequency_penalty=.05F;
        const auto sampled=run(stochastic);const auto sampled_again=run(stochastic);
        if(sampled.generated_token_ids!=sampled_again.generated_token_ids || sampled.speculative.accepted_tokens!=sampled_again.speculative.accepted_tokens)
            throw std::runtime_error("Qwen4 stochastic Engine replay/penalty state differs");
        // Replay a live Graph with different IDs at the same occupied length,
        // then restore the original input. Reset must retire private PLE/GDN/KV
        // state while ingress and graph-owned addresses remain stable.
        generate(engine.prepare_tokens(coding),coding.size(),request);
        const auto original=observed.back();auto changed=coding;
        changed[1024]=coding[1024]==9707?8948:9707;
        generate(engine.prepare_tokens(changed),changed.size(),request);
        generate(engine.prepare_tokens(coding),coding.size(),request);
        equal(original,observed.back());
        if(options.qwen4_short_dense_attention){
            auto crossing=request;
            crossing.execution.requested_output_tokens=530;
            const auto boundary=generate(engine.prepare_tokens(coding),coding.size(),crossing);
            if(boundary.generated_token_ids.size()!=530 || boundary.finish_reason!=FinishReason::OutputLimit)
                throw std::runtime_error("Qwen4 short dense attention did not cross position 2560");
        }
        const auto memory=engine.memory_summary();
        if(memory.workspace.peak_used_bytes==0 ||
           memory.workspace.peak_used_bytes>memory.workspace.capacity_bytes ||
           memory.workspace_logical_peak_bytes!=memory.workspace.peak_used_bytes)
            throw std::runtime_error("Qwen4 workspace reporting lost the decoder allocation peak");
        if(graphs){
            if(memory.cuda_graph_node_count==0 || memory.cuda_graph_observed_bytes==0 ||
               memory.cuda_graph_observed_bytes!=memory.cuda_graph_rank_observed_bytes[0] ||
               observed.size()!=eager.size())
                throw std::runtime_error("Qwen4 Graph comparison did not execute matching captured cases");
            for(std::size_t i=0;i<observed.size();++i)equal(eager[i],observed[i]);
            if(const char* report=std::getenv("NINFER_QWEN4_BEHAVIOR_REPORT")){
                nlohmann::json answers=nlohmann::json::array();
                for(const char* task:{
                    "Return only the integer result of 17 * 23.",
                    "用一句中文解释为什么哈希表的平均查询复杂度是 O(1)。",
                    "Write only a Python function is_palindrome(s) that ignores case and non-alphanumeric characters.",
                    "A box has 3 red balls and 2 blue balls. One ball is drawn uniformly. State the probability it is blue as a fraction."}){
                    PromptInput prompt;prompt.options.enable_thinking=false;
                    prompt.messages.push_back({.parts={{.text=task}}});
                    auto settings=request;settings.execution.requested_output_tokens=128;
                    settings.stop.include_model_defaults=true;
                    const auto answer=engine.generate(engine.prepare(prompt),settings);
                    (void)engine.memory_summary();
                    if(answer.content.empty() || answer.content.find("\xef\xbf\xbd")!=std::string::npos)
                        throw std::runtime_error("Qwen4 behavioral sample is empty or contains invalid UTF-8 replacement characters");
                    answers.push_back({{"prompt",task},{"content",answer.content},{"reasoning",answer.reasoning},
                        {"tokens",answer.generated_token_ids},{"output_tokens",answer.generated_token_ids.size()}});
                }
                std::ofstream output(report);if(!output)throw std::runtime_error("cannot write Qwen4 behavior report");
                output<<nlohmann::json{{"experimental",options.volta_fast_decode},{"answers",std::move(answers)}}.dump(2)<<'\n';
            }
        }else eager=std::move(observed);
        }
        if(std::getenv("NINFER_QWEN4_PREFIX_TEST"))return 0;
        if(std::getenv("NINFER_QWEN4_OPTIMIZED_HEAD")){
            Engine control(control_options);control.debug_enable_logit_capture(true);
            PromptInput chat;chat.options.enable_thinking=false;
            chat.messages.push_back({.parts={{.text="Write a short Python function that returns the sum of two integers."}}});
            RequestOptions request;request.execution.requested_output_tokens=16;
            request.execution.sampling.temperature=0;request.execution.sampling.seed=17;request.stop.include_model_defaults=false;
            const auto compare=[&](PreparedPrompt prompt,const RequestOptions& settings,std::size_t index){
                const auto result=control.generate(std::move(prompt),settings);
                (void)control.memory_summary();
                if(result.generated_token_ids!=eager[index].result.generated_token_ids ||
                   control.debug_last_round_logits_bf16()!=eager[index].logits){
                    const auto& actual=control.debug_last_round_logits_bf16();
                    const auto& expected=eager[index].logits;
                    std::size_t differences=0;double error=0,norm=0;
                    if(actual.size()==expected.size())for(std::size_t i=0;i<actual.size();++i){
                        differences+=actual[i]!=expected[i];
                        const double a=std::bit_cast<float>(std::uint32_t(actual[i])<<16);
                        const double b=std::bit_cast<float>(std::uint32_t(expected[i])<<16);
                        error+=(a-b)*(a-b);norm+=b*b;
                    }
                    std::cerr<<"draft-head comparison case="<<index
                             <<" ids_equal="<<(result.generated_token_ids==eager[index].result.generated_token_ids)
                             <<" logits_differ="<<differences<<" relative_l2="<<std::sqrt(error/std::max(norm,1e-30))
                             <<" rounds_full/optimized="<<result.speculative.rounds<<'/'<<eager[index].result.speculative.rounds<<'\n';
                    throw std::runtime_error("draft vocabulary restriction changed target IDs or committed logits");
                }
            };
            compare(control.prepare(chat),request,0);
            auto stochastic=request;stochastic.execution.sampling.temperature=.6F;
            stochastic.execution.sampling.top_k=20;stochastic.execution.sampling.top_p=.95F;
            stochastic.execution.sampling.presence_penalty=.1F;stochastic.execution.sampling.frequency_penalty=.05F;
            // Rejection sampling uses distinct accept/correction/bonus RNG
            // domains. Another greedy proposal head can change the licensed
            // path for the same seed while preserving the target distribution.
            // Check exact replay within this full-head configuration instead.
            const auto sampled=control.generate(control.prepare(chat),stochastic);
            (void)control.memory_summary();
            const Observation full_sample{sampled,control.debug_last_round_logits_bf16()};
            const auto sampled_again=control.generate(control.prepare(chat),stochastic);
            (void)control.memory_summary();
            equal(full_sample,{sampled_again,control.debug_last_round_logits_bf16()});
            compare(control.prepare_tokens(coding),request,6);
            std::cout<<"optimized/full draft heads preserve greedy chat/2K target IDs and committed logits; full-head stochastic replay is exact\n";
        }
        std::cout<<"PASS Qwen4 public Engine TP"<<ranks<<" drafts="<<drafts<<" inputs=chat/2048"
                 <<" greedy/stochastic/penalties/cold replay/exact stop/committed counters/2048 changed-input eager-Graph exact parity; no quality or throughput claim\n";
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
