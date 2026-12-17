#include "targets/qwen4_35b_a3b/impl/vision_cache.h"
#include "targets/qwen4_35b_a3b/impl/program.h"
#include "targets/qwen4_35b_a3b/impl/draft_selection.h"
#include "core/layout.h"
#include "ninfer/ops/position.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/scalar.h"

#include <algorithm>
#include <chrono>
#include <functional>
#include <stdexcept>

namespace ninfer::targets::qwen4_35b_a3b {
namespace {
using Clock=std::chrono::steady_clock;
constexpr std::size_t prefix_state_budget=2ULL*1024*1024*1024;
struct PrefixCheckpoint {
    std::size_t frontier=0;
    TokenId next=-1;
    bool greedy_tail=false;
    std::shared_ptr<std::byte[]> image;
    std::shared_ptr<std::byte[]> ring;
    // Materialized only on a fork. Paths share the same immutable edges.
    std::shared_ptr<const std::vector<std::byte>> edge;
};
struct PrefixMediaIdentity {
    MediaKind kind;
    std::array<int,3> grid;
    std::array<std::uint8_t,32> digest;
    std::vector<PromptTokenSpan> spans;
};
struct PrefixIdentity {
    std::vector<std::int32_t> positions;
    std::vector<PrefixMediaIdentity> media;
    std::size_t tokens=0;
    void assign(const PreparedPrompt& prompt){
        positions=prompt.positions;tokens=prompt.ids.size();media.clear();
        for(const auto& item:prompt.vision_items)
            media.push_back({item.kind,item.grid,item.content_digest,item.token_spans});
    }
    std::size_t matching(const PreparedPrompt& prompt,std::size_t shared)const{
        if(media.empty()!=prompt.vision_items.empty())return 0;
        if(media.empty())return shared;
        const auto incoming=prompt.ids.size();
        for(std::size_t axis=0;axis<3;++axis)for(std::size_t at=0;at<shared;++at){
            const auto left=positions.empty()?static_cast<std::int32_t>(at):positions[axis*tokens+at];
            const auto right=prompt.positions.empty()?static_cast<std::int32_t>(at):prompt.positions[axis*incoming+at];
            if(left!=right){shared=at;break;}
        }
        std::size_t item=0;
        while(item<media.size() && item<prompt.vision_items.size()){
            const auto& left=media[item];const auto& right=prompt.vision_items[item];
            if(left.kind!=right.kind || left.grid!=right.grid || left.digest!=right.content_digest || left.spans!=right.token_spans)
                return std::min({shared,left.spans.front().begin,right.token_spans.front().begin});
            ++item;
        }
        if(item<media.size())shared=std::min(shared,media[item].spans.front().begin);
        if(item<prompt.vision_items.size())shared=std::min(shared,prompt.vision_items[item].token_spans.front().begin);
        return shared;
    }
    static bool complete_items(const PreparedPrompt& prompt,std::size_t frontier){
        for(const auto& item:prompt.vision_items){
            const auto begin=item.token_spans.front().begin;
            const auto& last=item.token_spans.back();
            if(begin<frontier && frontier<last.begin+last.count)return false;
        }
        return true;
    }
};
struct SamplingBuffers {
    Tensor logits,config,counts,positions,token,target,drafts,extent,length,anchor,licensed,licensed_count,accepted,dflash_positions;
};
template<class Arena>SamplingBuffers allocate_sampling(Arena& arena){
    SamplingBuffers b;
    b.logits=arena.alloc(DType::BF16,{Config::vocabulary,8});
    b.config=arena.alloc(DType::U8,{sizeof(ops::SamplingConfig)});
    b.counts=arena.alloc(DType::I32,{Config::vocabulary});
    b.positions=arena.alloc(DType::I32,{1});b.token=arena.alloc(DType::I32,{1});
    b.target=arena.alloc(DType::I32,{8});b.drafts=arena.alloc(DType::I32,{7});
    b.extent=arena.alloc(DType::I32,{1});b.length=arena.alloc(DType::I32,{1});b.anchor=arena.alloc(DType::I32,{1});
    b.licensed=arena.alloc(DType::I32,{8});b.licensed_count=arena.alloc(DType::I32,{1});b.accepted=arena.alloc(DType::I32,{1});
    b.dflash_positions=arena.alloc(DType::I32,{Config::maximum_prefill_chunk});
    return b;
}
std::size_t sampling_workspace(){
    return std::max({std::size_t{256},ops::sampling_workspace_capacity_bytes(Config::vocabulary,1,8),
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(Config::vocabulary,1,7,1,1)});
}
Tensor matrix(const Tensor& backing,int rows,int columns){return Tensor(backing.data,backing.dtype,{rows,columns});}
}
bool requests_short_verifier_overlap(const EngineOptions& options,int ranks)noexcept{
    return ranks==4 && options.volta_fast_decode && options.use_cuda_graph &&
        ((options.speculative.backend==SpeculativeBackend::Mtp && options.speculative.draft_tokens==4) ||
         (options.speculative.selection_policy!=DraftSelectionPolicy::Fixed && options.qwen4_mtp4_long_context));
}
class Program::Impl {
public:
    Impl(std::span<const ModelView> weights,ExecutionContext& execution,const EngineOptions& options,
         std::uint32_t capacity,std::size_t weight_bytes,std::shared_ptr<const HostVisionWeights> host_weights,Impl* shared,int lane)
        :execution(execution),options(options),capacity(capacity),limit(std::min(capacity,options.max_context)),
         decoder(weights,execution,capacity,options.prefill_chunk,options.use_cuda_graph,options.volta_fast_decode,
             (options.speculative.backend==SpeculativeBackend::Mtp || options.speculative.selection_policy!=DraftSelectionPolicy::Fixed) &&
                 options.speculative.proposal_head==ProposalHead::Optimized,
             options.qwen4_short_dense_attention,requests_short_verifier_overlap(options,execution.device_count),
             options.qwen4_mtp4_early_verify,options.qwen4_hcx_w16,options.qwen4_mtp4_draft_dense_attention,
             options.qwen4_mtp4_target_dense_attention,options.qwen4_mtp4_long_context,
             options.enable_vision?options.vision_max_tokens:0,options.ram_kv,options.qwen4_vision_max_item_tokens,options.vision_device==VisionDevice::Cpu,
             options.speculative.backend==SpeculativeBackend::DFlash,shared?&shared->decoder:nullptr,options.qwen4_df2_row_prefill,options.qwen4_df2_long_context),weight_bytes(weight_bytes),
         layout(decoder.memory_layout()),host_vision(std::move(host_weights)),
         selection(options.speculative.selection_policy,options.speculative.selection_interval,options.max_concurrency==1){
        CUDA_CHECK(cudaSetDevice(execution.primary().device));
        WorkspaceLayoutBuilder builder;(void)allocate_sampling(builder);
        sampling=std::make_unique<DeviceArena>(builder.peak_bytes());b=allocate_sampling(*sampling);
        workspace=std::make_unique<DeviceArena>(sampling_workspace());
        mtp=options.speculative.backend==SpeculativeBackend::Mtp || options.speculative.selection_policy!=DraftSelectionPolicy::Fixed;
        if(options.speculative.backend==SpeculativeBackend::DFlash){
            const int attention_rank=DFlash::attention_owner(lane,options.max_concurrency,
                options.use_cuda_graph,options.qwen4_hcx_w16);
            std::array<DFlashWeights,4> companion_weights;
            std::array<DeviceArena*,4> persistent;
            std::array<WorkspaceArena*,4> scratch;
            for(int rank=0;rank<4;++rank){
                if(!weights[rank].dflash)throw std::invalid_argument("Qwen4 artifact has no DFlash2 companion shard");
                companion_weights[rank]=*weights[rank].dflash;
                CUDA_CHECK(cudaSetDevice(execution.dev[rank]->device));
                draft_storage[rank]=std::make_unique<DeviceArena>(DFlash::persistent_bytes(rank,attention_rank));
                draft_workspace[rank]=shared?shared->draft_workspace[rank]:std::make_shared<DeviceArena>(DFlash::workspace_bytes(rank,options.prefill_chunk));
                persistent[rank]=draft_storage[rank].get();scratch[rank]=draft_workspace[rank].get();
                layout.companion_persistent[rank]=draft_storage[rank]->capacity();
                layout.companion_workspace[rank]=draft_workspace[rank]->capacity();
            }
            draft=std::make_unique<DFlash>(companion_weights,weights[0].embedding,execution,
                decoder.peer_events(),persistent,scratch,options.use_cuda_graph,attention_rank);
        }
    }
    void primary()const{CUDA_CHECK(cudaSetDevice(execution.primary().device));}
    cudaStream_t stream()const{return execution.primary().stream;}
    void append_dflash(int count,int start){
        primary();const auto features=decoder.external_features_rank0();
        auto positions=b.dflash_positions.slice(0,0,features.ne[2]);
        ops::fill_i32_positions(positions,start,stream());
        draft->append(features,positions,count);
    }
    void finish_round(int committed,bool packed){
        const auto seconds=std::chrono::duration<double>(Clock::now()-decode_begin).count();
        timings.decode_seconds+=seconds;
        if(!draft)return;
        const auto proposer=draft_decision.proposer;
        if(committed)selection.observe(proposer,committed,accepted_drafts,pending_drafts,seconds,packed);
        ++stats.proposer_rounds[proposer];stats.proposer_committed_tokens[proposer]+=committed;
        stats.proposer_wall_seconds[proposer]+=seconds;
        if(last_proposer>=0 && last_proposer!=proposer)++stats.proposer_switches;
        last_proposer=proposer;stats.selection_probe_rounds+=draft_decision.probe;
    }
    void config(TokenId forced=-1){
        primary();host_config.forced_token_plus_one=forced<0?0:forced+1;
        CUDA_CHECK(cudaMemcpyAsync(b.config.data,&host_config,sizeof(host_config),cudaMemcpyHostToDevice,stream()));
    }
    void install(const ResolvedSamplingParameters& parameters){
        primary();CUDA_CHECK(cudaMemsetAsync(b.counts.data,0,b.counts.bytes(),stream()));
        host_config={.temperature=parameters.temperature,.top_k=parameters.top_k,.top_p=parameters.top_p,
            .min_p=parameters.min_p,.presence_penalty=parameters.presence_penalty,.frequency_penalty=parameters.frequency_penalty,
            .seed=parameters.seed,.token_counts=(parameters.presence_penalty!=0 || parameters.frequency_penalty!=0)?
                static_cast<std::int32_t*>(b.counts.data):nullptr};
        config();
    }
    Tensor gathered(){
        primary();auto output=matrix(b.logits,Config::vocabulary,decoder.logits()[0].ne[1]);decoder.gather_logits(output);return output;
    }
    void capture(int column){
        if(!capture_logits)return;
        auto logits=gathered();primary();
        CUDA_CHECK(cudaMemcpyAsync(logits_image.data(),static_cast<std::uint16_t*>(logits.data)+column*Config::vocabulary,
            logits_image.size()*2,cudaMemcpyDeviceToHost,stream()));decoder.synchronize();
    }
    TokenId sample(int position,int purpose,TokenId forced=-1){
        if(host_config.temperature<=0 && forced<0){auto token=decoder.greedy_ids().back();capture(decoder.logits()[0].ne[1]-1);return token;}
        auto logits=gathered();
        if(logits.ne[1]!=1)throw std::logic_error("ordinary Qwen4 sampling requires one target column");
        primary();config(forced);ops::fill_i32_positions(b.positions,position,stream());
        ops::sample(logits,b.token,Config::vocabulary,static_cast<const ops::SamplingConfig*>(b.config.data),b.positions,purpose,*workspace,stream());
        TokenId token;CUDA_CHECK(cudaMemcpyAsync(&token,b.token.data,4,cudaMemcpyDeviceToHost,stream()));
        decoder.synchronize();capture(0);return token;
    }
    void accept(const std::vector<TokenId>& proposed,const std::vector<TokenId>& target){
        const int count=static_cast<int>(proposed.size());
        if(host_config.temperature<=0){
            int accepted=0;while(accepted<count && target[accepted]==proposed[accepted])++accepted;
            licensed.assign(proposed.begin(),proposed.begin()+accepted);
            if(accepted<int(target.size()))licensed.push_back(target[accepted]);
            accepted_drafts=accepted;capture(accepted);return;
        }
        auto logits=gathered();primary();config();const int length=frontier;
        CUDA_CHECK(cudaMemcpyAsync(b.target.data,target.data(),target.size()*4,cudaMemcpyHostToDevice,stream()));
        CUDA_CHECK(cudaMemcpyAsync(b.drafts.data,proposed.data(),proposed.size()*4,cudaMemcpyHostToDevice,stream()));
        CUDA_CHECK(cudaMemcpyAsync(b.extent.data,&count,4,cudaMemcpyHostToDevice,stream()));
        CUDA_CHECK(cudaMemcpyAsync(b.length.data,&length,4,cudaMemcpyHostToDevice,stream()));
        CUDA_CHECK(cudaMemcpyAsync(b.anchor.data,&anchor,4,cudaMemcpyHostToDevice,stream()));
        auto target_view=matrix(b.target,count+1,1),draft_view=matrix(b.drafts,count,1),out=matrix(b.licensed,count+1,1);
        ops::speculative_accept_drafts(target_view,logits,draft_view,b.extent,b.length,b.anchor,out,b.licensed_count,b.accepted,
            Config::vocabulary,static_cast<const ops::SamplingConfig*>(b.config.data),*workspace,stream());
        std::array<TokenId,8> ids{};int produced=0;
        CUDA_CHECK(cudaMemcpyAsync(ids.data(),out.data,(count+1)*4,cudaMemcpyDeviceToHost,stream()));
        CUDA_CHECK(cudaMemcpyAsync(&produced,b.licensed_count.data,4,cudaMemcpyDeviceToHost,stream()));
        CUDA_CHECK(cudaMemcpyAsync(&accepted_drafts,b.accepted.data,4,cudaMemcpyDeviceToHost,stream()));
        decoder.synchronize();
        if(produced<1 || produced>count+1 || accepted_drafts!=produced-1)throw std::logic_error("Qwen4 sampler returned an invalid licensed prefix");
        licensed.assign(ids.begin(),ids.begin()+produced);capture(accepted_drafts);
    }
    struct Branch {
        std::vector<TokenId> ids;
        PrefixIdentity identity;
        std::vector<PrefixCheckpoint> path;
    };
    std::vector<Branch> branches;
    std::size_t match_path(const PreparedPrompt& next,const runtime::ResolvedExecutionOptions& execution_options,
                           const std::vector<TokenId>& ids,const PrefixIdentity& identity,
                           const std::vector<PrefixCheckpoint>& path)const{
        if(ids.empty() || !decoder.prefix_prefill_compatible(ids.size(),next.ids.size()))return 0;
        const auto [left,right]=std::mismatch(ids.begin(),ids.end(),next.ids.begin(),next.ids.end());
        const auto shared=identity.matching(next,static_cast<std::size_t>(left-ids.begin()));
        for(auto it=path.rbegin();it!=path.rend();++it){
            if(it->frontier>shared || !PrefixIdentity::complete_items(next,it->frontier))continue;
            if(!mtp || (it->frontier<next.ids.size()?next.ids[it->frontier]==it->next:
                        it->greedy_tail && execution_options.sampling.temperature<=0))return it->frontier;
        }
        return 0;
    }
    std::size_t prefix_match(const PreparedPrompt& next,const runtime::ResolvedExecutionOptions& exec)const{
        if(options.ram_kv.gpu_tokens || !exec.allow_prefix_reuse || !next.reusable_prefix)return 0;
        auto best=match_path(next,exec,retained_ids,retained_identity,checkpoints);
        for(const auto& branch:branches){
            if(best==next.ids.size())break;
            if(branch.ids.size()>best)best=std::max(best,match_path(next,exec,branch.ids,branch.identity,branch.path));
        }
        return best;
    }
    void fork_prefix(const PreparedPrompt& next,const runtime::ResolvedExecutionOptions& exec,std::size_t reuse){
        // Save the selected path before FIFO eviction. Restoring a sibling
        // must never write into an archived image or reuse unrelated KV.
        std::vector<PrefixCheckpoint> selected;
        if(reuse && match_path(next,exec,retained_ids,retained_identity,checkpoints)!=reuse){
            for(auto it=branches.begin();it!=branches.end();++it){
                if(match_path(next,exec,it->ids,it->identity,it->path)!=reuse)continue;
                selected=it->path;
                if(reuse==it->ids.size())branches.erase(it);
                break;
            }
            if(selected.empty())throw std::logic_error("missing historical prefix");
        }
        const auto budget=options.prefix_cache_tokens/options.max_concurrency;
        const auto pages=[](std::size_t n){return (n+63)/64*64;};
        if(!checkpoints.empty() && (!selected.empty() || reuse<retained_ids.size()) &&
           pages(retained_ids.size())<=budget && !retained_ids.empty()){
            auto tokens=pages(retained_ids.size()),states=checkpoints.size();
            for(const auto& branch:branches){tokens+=pages(branch.ids.size());states+=branch.path.size();}
            while(!branches.empty() && (tokens>budget || states>prefix_image_limit)){
                tokens-=pages(branches.front().ids.size());states-=branches.front().path.size();
                branches.erase(branches.begin());
            }
            int begin=0;
            for(auto& node:checkpoints){
                if(!node.edge)node.edge=std::make_shared<const std::vector<std::byte>>(
                    decoder.archive_prefix(begin,node.frontier));
                begin=node.frontier;
            }
            branches.push_back({retained_ids,retained_identity,checkpoints});
        }
        if(!selected.empty()){
            checkpoints=std::move(selected);
            retained_prefix_end=0;
            replay_edges=true;
        }
    }
    runtime::BeginSummary begin_summary()const{
        const auto reuse=plan.description.reusable_prompt_tokens;
        const auto path=!reuse?PrefixReusePath::FullReset:
            reuse==retained_prefix_end?PrefixReusePath::AppendAtFrontier:PrefixReusePath::RestorePrefixCheckpoint;
        return {.prompt_tokens=static_cast<std::uint32_t>(prompt.ids.size()),
                .reused_prompt_tokens=reuse,.prefix_reuse_path=path};
    }
    void clear_prefix()noexcept{
        branches.clear();replay_edges=false;
        retained_ids.clear();
        retained_identity={};
        checkpoints.clear();
    }
    bool checkpoint_here(std::size_t end,bool final)const{
        return capture_prefix && PrefixIdentity::complete_items(prompt,end) &&
            (final || end/chunk_checkpoint_interval!=prefill_offset/chunk_checkpoint_interval);
    }
    void finish_prefill(){
        first[0]=anchor;
        prefill_pending=true;
    }
    runtime::PrefillStepResult exact_prefill(const PrefixCheckpoint& checkpoint){
        const auto started=Clock::now();
        anchor=sample(prompt.ids.size(),ops::kSamplePurposePrefill);
        if(mtp){
            if(anchor!=checkpoint.next)
                throw std::logic_error("Qwen4 cached greedy anchor differs from its saved MTP lookahead");
            decoder.restore_prefix_draft(std::span(checkpoint.image.get(),prefix_image_bytes));
        }
        timings.prefill_seconds=std::chrono::duration<double>(Clock::now()-started).count();
        finish_prefill();
        return {.summary=begin_summary(),.round={first},.complete=true};
    }
    runtime::PrefillStepResult prefill(){
        if(!active || pending || prefill_offset>=prompt.ids.size())throw std::logic_error("Qwen4 prefill is not active");
        const auto begin=Clock::now();
        const auto count=std::min<std::size_t>(options.prefill_chunk,prompt.ids.size()-prefill_offset);
        const auto end=prefill_offset+count;
        const bool final=end==prompt.ids.size();
        decoder.prefill(std::span(prompt.ids).subspan(prefill_offset,count),prefill_offset);
        if(draft)append_dflash(count,prefill_offset);
        PrefixCheckpoint checkpoint;
        if(checkpoint_here(end,final)){
            if(checkpoints.size()==prefix_image_limit){
                checkpoints.erase(checkpoints.begin());
                // The new first edge now starts at the root.
                if(!checkpoints.empty())checkpoints.front().edge.reset();
            }
            checkpoint.image=std::make_shared_for_overwrite<std::byte[]>(prefix_image_bytes);
            checkpoint.frontier=end;
            checkpoint.greedy_tail=final && host_config.temperature<=0;
            decoder.save_prefix_target_logits(std::span(checkpoint.image.get(),prefix_image_bytes));
        }
        if(final)anchor=sample(prompt.ids.size(),ops::kSamplePurposePrefill);
        if(mtp){
            const auto next=final?anchor:prompt.ids[end];
            std::vector<TokenId> shifted(prompt.ids.begin()+prefill_offset+1,prompt.ids.begin()+end);
            shifted.push_back(next);decoder.prefill_mtp(shifted,prefill_offset);
            checkpoint.next=next;
        }
        if(checkpoint.image){
            decoder.save_prefix_checkpoint(std::span(checkpoint.image.get(),prefix_image_bytes));
            if(draft){
                checkpoint.ring=std::make_shared_for_overwrite<std::byte[]>(DFlash::prefix_bytes);
                draft->save_prefix({checkpoint.ring.get(),DFlash::prefix_bytes},end);
            }
            checkpoints.push_back(std::move(checkpoint));
        }
        prefill_offset=end;frontier=prefill_offset;
        timings.prefill_seconds+=std::chrono::duration<double>(Clock::now()-begin).count();
        if(final)finish_prefill();
        return {.summary=begin_summary(),
                .round={final?std::span<const TokenId>(first):std::span<const TokenId>{}},
                .processed_prompt_tokens=static_cast<std::uint32_t>(count),.complete=final};
    }
    ExecutionContext& execution;
    EngineOptions options;
    std::uint32_t capacity,limit;
    TextDecoder decoder;
    std::array<std::unique_ptr<DeviceArena>,4> draft_storage;
    std::array<std::shared_ptr<DeviceArena>,4> draft_workspace;
    std::unique_ptr<DFlash> draft;
    DraftSelection selection;
    DraftSelection::Decision draft_decision{0,false};
    int pending_drafts=0,last_proposer=-1;
    std::size_t weight_bytes;
    DecoderMemory layout;
    std::unique_ptr<DeviceArena> sampling,workspace;
    SamplingBuffers b;
    ops::SamplingConfig host_config{};
    PreparedPrompt prompt;
    RequestPlan plan;
    GenerationTimings timings;
    SpeculativeStats stats;
    std::size_t prefill_offset=0;
    int frontier=0,accepted_drafts=0;
    TokenId anchor=0;
    std::array<TokenId,1> first{};
    std::vector<TokenId> licensed;
    void decode(runtime::RoundBudget budget);
    Tensor propose_external(int drafts);
    Tensor select_external(int drafts,const Tensor& keys);
    void complete_decode();
    void validate_commit(int count,bool terminal)const;
    void enqueue_commit(int count,bool terminal,bool packed);
    void finish_commit(int count,bool terminal,bool packed=false);
    Clock::duration proposal_elapsed{};
    bool active=false,pending=false,prefill_pending=false,mtp=false,capture_logits=false;
    std::vector<std::uint16_t> logits_image;
    std::vector<TokenId> retained_ids;
    PrefixIdentity retained_identity;
    std::vector<PrefixCheckpoint> checkpoints;
    std::size_t prefix_image_bytes=0,prefix_image_limit=0,chunk_checkpoint_interval=1,retained_prefix_end=0;
    bool capture_prefix=false,replay_edges=false;
    Clock::time_point decode_begin;
    VisionCache cpu_images;
    std::shared_ptr<const HostVisionWeights> host_vision;
};
Program::Program(std::span<const ModelView> weights,ExecutionContext& execution,const EngineOptions& options,
    std::uint32_t capacity,std::size_t weight_bytes,std::shared_ptr<const HostVisionWeights> host_vision)
{
    lanes_.reserve(options.max_concurrency);
    for(std::uint32_t i=0;i<options.max_concurrency;++i)
        lanes_.push_back(std::make_unique<Impl>(weights,execution,options,capacity,weight_bytes,
            host_vision,i?lanes_.front().get():nullptr,i));
}
Program::~Program()=default;
double Program::prepare_media(PreparedPrompt& prompt,const PreparationControl& control)const{
    if(!lanes_[0]->host_vision || !prompt.has_media())return 0;
    const auto started=Clock::now();
    for(auto& item:prompt.vision_items){
        auto& cache=lanes_[0]->cpu_images;
        if(auto rows=cache.lookup(item))item.host_embeddings=*rows;
        else{
            item.host_embeddings=encode_host_vision(*lanes_[0]->host_vision,item.patches,item.grid,control);
            cache.save(item,item.host_embeddings);
        }
        std::vector<std::uint16_t>().swap(item.patches);
    }
    return std::chrono::duration<double>(Clock::now()-started).count();
}
std::size_t Program::sampling_reservation_bytes(){WorkspaceLayoutBuilder builder;(void)allocate_sampling(builder);return builder.peak_bytes()+sampling_workspace();}
RequestBasePlan Program::plan_request_base(const PreparedPrompt& prompt,const runtime::ResolvedExecutionOptions& options){
    const auto count=prompt.ids.size();const auto limit=lanes_[0]->limit;
    if(count==0 || count>=limit)throw RequestError(RequestErrorKind::ContextLengthExceeded,"Qwen4 prompt must leave room for generated tokens");
    if(lanes_[0]->draft && (options.sampling.temperature>0 || options.sampling.presence_penalty!=0 || options.sampling.frequency_penalty!=0))
        throw std::invalid_argument("Qwen4 DFlash2 currently requires greedy sampling without repetition penalties");
    RequestBasePlan plan;plan.execution=options;auto& summary=plan.description;
    summary.prompt_tokens=count;summary.requested_output_tokens=options.requested_output_tokens;
    summary.effective_output_tokens=std::min<std::uint32_t>(options.requested_output_tokens,limit-count);
    summary.effective_limit_reason=summary.effective_output_tokens<options.requested_output_tokens?FinishReason::ContextCapacity:FinishReason::OutputLimit;
    summary.admission={1,static_cast<std::uint32_t>((count+summary.effective_output_tokens+63)/64),0};
    summary.service_work_quanta=(count+lanes_[0]->options.prefill_chunk-1)/lanes_[0]->options.prefill_chunk+
        (summary.effective_output_tokens?summary.effective_output_tokens-1:0);
    return plan;
}
RequestPlan Program::plan_request_for_lane(std::uint32_t lane,const PreparedPrompt& prompt,const RequestBasePlan& base){
    if(lane>=lanes_.size())throw std::invalid_argument("invalid Qwen4 request lane");
    auto plan=base;
    auto& summary=plan.description;
    summary.reusable_prompt_tokens=static_cast<std::uint32_t>(lanes_[lane]->prefix_match(prompt,base.execution));
    const auto chunk=lanes_[0]->options.prefill_chunk;
    const auto suffix=summary.prompt_tokens-summary.reusable_prompt_tokens;
    summary.service_work_quanta=std::max(1U,(suffix+chunk-1)/chunk)+
        (summary.effective_output_tokens?summary.effective_output_tokens-1:0);
    return plan;
}
bool Program::can_admit_lane(std::uint32_t lane,const RequestPlan& plan)const noexcept{
    return lane<lanes_.size() && !lanes_[lane]->active && plan.description.admission.main_kv_pages<=(lanes_[lane]->capacity+63)/64;
}
runtime::AdmissionResources Program::admission_capacity()const noexcept{return {std::uint32_t(lanes_.size()),std::uint32_t(lanes_.size())*((lanes_[0]->capacity+63)/64),0};}
runtime::PrefillStepResult Program::start_prefill_lane(std::uint32_t lane,PreparedPrompt&& prompt,RequestPlan&& plan,runtime::TransientRegion transient){
    if(!can_admit_lane(lane,plan) || transient)throw std::logic_error("invalid Qwen4 request admission");
    auto& p=*lanes_[lane];
    const auto reuse=plan.description.reusable_prompt_tokens;
    const bool greedy=plan.execution.sampling.temperature<=0 && !p.capture_logits;
    double vision_seconds=0.0;
    p.retained_prefix_end=p.retained_ids.size();
    const bool cacheable=!p.options.ram_kv.gpu_tokens && plan.execution.allow_prefix_reuse && prompt.reusable_prefix;
    if(cacheable)p.fork_prefix(prompt,plan.execution,reuse);
    else p.clear_prefix();
    const PrefixCheckpoint* restored=nullptr;
    if(reuse){
        const auto beyond=std::upper_bound(p.checkpoints.begin(),p.checkpoints.end(),reuse,
            [](std::size_t end,const PrefixCheckpoint& checkpoint){return end<checkpoint.frontier;});
        p.checkpoints.erase(beyond,p.checkpoints.end());
        if(p.checkpoints.empty() || p.checkpoints.back().frontier!=reuse)
            throw std::logic_error("Qwen4 planned prefix checkpoint is unavailable");
        restored=&p.checkpoints.back();
        p.decoder.restore_prefix_checkpoint(reuse,std::span(restored->image.get(),p.prefix_image_bytes),prompt.ids,greedy);
        if(p.replay_edges){
            int begin=0;
            for(const auto& node:p.checkpoints){
                p.decoder.replay_prefix(begin,node.frontier,*node.edge);
                begin=node.frontier;
            }
            p.replay_edges=false;
        }
        if(p.draft)p.draft->restore_prefix({restored->ring.get(),DFlash::prefix_bytes},reuse);
        const auto started=Clock::now();
        p.decoder.set_vision(prompt,reuse);
        vision_seconds=std::chrono::duration<double>(Clock::now()-started).count();
    }else{
        p.checkpoints.clear();p.retained_ids.clear();p.retained_identity={};
        p.decoder.reset(prompt.ids.size(),greedy);
        if(prompt.has_media()){
            const auto started=Clock::now();
            p.decoder.set_vision(prompt);
            vision_seconds=std::chrono::duration<double>(Clock::now()-started).count();
        }
        p.decoder.set_proposal_vocabulary(prompt.ids);
    }
    p.install(plan.execution.sampling);p.prompt=std::move(prompt);p.plan=std::move(plan);
    if(p.draft && !reuse){p.primary();p.draft->reset();}
    p.selection.reset(p.prompt.starts_in_reasoning || p.prompt.ids.back()==kThinkingOpenToken);
    p.last_proposer=-1;
    p.timings={.vision_seconds=vision_seconds};p.stats={.backend=p.options.speculative.backend,.enabled=p.mtp || bool(p.draft),.draft_window=p.options.speculative.draft_tokens,
        .accepted_per_position=std::vector<std::uint64_t>(p.options.speculative.draft_tokens,0)};
    p.capture_prefix=cacheable;
    if(p.capture_prefix){
        p.prefix_image_bytes=p.decoder.prefix_checkpoint_bytes();
        p.prefix_image_limit=prefix_state_budget/lanes_.size()/(p.prefix_image_bytes+(p.draft?DFlash::prefix_bytes:0));
        p.capture_prefix=p.prefix_image_limit!=0;
        const auto intervals=std::max<std::size_t>(1,p.prefix_image_limit-unsigned(p.prefix_image_limit!=0));
        const auto span=(p.prompt.ids.size()+intervals-1)/intervals;
        const auto chunk=p.options.prefill_chunk;
        p.chunk_checkpoint_interval=((span+chunk-1)/chunk)*chunk;
    }
    p.prefill_offset=reuse;p.frontier=reuse;p.active=true;p.pending=false;p.prefill_pending=false;
    return reuse==p.prompt.ids.size()?p.exact_prefill(*restored):p.prefill();
}
runtime::PrefillStepResult Program::advance_prefill_lane(std::uint32_t lane){return lanes_.at(lane)->prefill();}
void Program::resolve_prefill_lane(std::uint32_t lane,bool terminal){
    auto& p=*lanes_.at(lane);if(!p.prefill_pending)throw std::logic_error("Qwen4 prefill has no publication pending");
    if(p.capture_prefix){p.retained_ids=p.prompt.ids;p.retained_identity.assign(p.prompt);}
    if(p.anchor==kThinkingCloseToken)p.selection.end_reasoning();
    p.prefill_pending=false;if(terminal)p.active=false;
}
runtime::BatchedGeneratedRound Program::decode_batch(std::span<const std::uint32_t> lanes,std::span<const runtime::RoundBudget> budgets){
    if(lanes.empty() || lanes.size()>lanes_.size() || budgets.size()!=lanes.size() || pending_count_)
        throw std::logic_error("invalid Qwen4 batch size");
    for(auto lane:lanes){
        auto& state=*lanes_.at(lane);
        state.draft_decision=state.draft?state.selection.next():DraftSelection::Decision{0,false};
    }
    // A captured batch owns a fixed row-to-lane map. Partial membership,
    // forced tokens and tails use the ordinary per-lane verifier.
    bool packed=lanes.size()==8;
    int df2_votes=0;
    bool sample_batch=false;
    for(std::size_t i=0;packed && i<lanes.size();++i){
        const auto& state=*lanes_[i];
        packed=lanes[i]==i && state.active && !state.pending && !state.prefill_pending &&
            state.draft && !state.capture_logits && state.decoder.can_pack_external() &&
            state.decoder.dense_external_block()==lanes_[0]->decoder.dense_external_block() &&
            (state.draft_decision.proposer==1 || (!state.draft_decision.probe &&
                state.options.speculative.selection_policy==DraftSelectionPolicy::Throughput)) &&
            budgets[i].forced_token<0 && budgets[i].generated_tokens_remaining>=8 && state.limit-state.frontier>=8;
        df2_votes+=state.draft_decision.proposer;
        sample_batch|=state.selection.needs_packed_sample();
    }
    // A minority of standalone MTP choices can cost all eight lanes their
    // packed verifier. Preserve every probe and charge the actual proposer.
    packed=packed && (sample_batch || df2_votes>=6);
    if(packed){
        std::array<Tensor,8> candidates;
        std::array<TextDecoder*,8> decoders;
        std::array<DFlash*,8> drafts;
        std::array<int,8> anchors,frontiers;
        const auto started=Clock::now();
        for(int i=0;i<8;++i){
            auto& state=*lanes_[i];
            state.draft_decision.probe|=state.selection.needs_packed_sample();
            state.draft_decision.proposer=1;
            state.decode_begin=started;
            if(state.mtp)state.decoder.begin_mtp_drafts();
            state.pending_drafts=7;
            decoders[i]=&state.decoder;
            drafts[i]=state.draft.get();
            anchors[i]=state.anchor;
            frontiers[i]=state.frontier;
        }
        if(drafts[0]->supports_batch()){
            const auto proposals=DFlash::propose_batch(drafts,anchors,frontiers);
            std::array<Tensor,8> hidden;
            for(int i=0;i<8;++i)hidden[i]=proposals[i].hidden;
            const auto keys=TextDecoder::project_draft_batch(decoders,hidden);
            for(int i=0;i<8;++i)candidates[i]=lanes_[i]->select_external(7,keys[i]);
        }else{
            for(int i=0;i<8;++i)candidates[i]=lanes_[i]->propose_external(7);
        }
        const auto results=TextDecoder::verify_external_batch(decoders,candidates);
        // Allocate the jointly executed proposal and verifier cost evenly.
        // Commit and alignment are still measured individually below.
        const auto share=(Clock::now()-started)/8;
        for(int i=0;i<8;++i){
            lanes_[i]->accept(results[i].proposals,results[i].targets);
            lanes_[i]->complete_decode();
            lanes_[i]->proposal_elapsed=share;
        }
    }
    for(std::size_t row=0;row<lanes.size();++row){
        auto& state=*lanes_.at(lanes[row]);
        if(!packed)state.decode(budgets[row]);
        pending_lanes_[row]=lanes[row];
        counts_[row]=state.licensed.size();
        std::copy(state.licensed.begin(),state.licensed.end(),tokens_.begin()+row*stride);
    }
    packed_pending_=packed;
    pending_count_=lanes.size();
    return {std::span(tokens_).first(lanes.size()*stride),std::span(counts_).first(lanes.size()),stride};
}
void Program::Impl::decode(runtime::RoundBudget budget){
    auto& p=*this;
    if(!active || pending || prefill_pending || !budget.generated_tokens_remaining)
        throw std::logic_error("invalid Qwen4 decode boundary");
    decode_begin=Clock::now();
    const bool use_dflash=p.draft && p.draft_decision.proposer==1;
    const auto requested_drafts=use_dflash?7U:(p.mtp?(p.draft?4U:p.options.speculative.draft_tokens):0U);
    const int drafts=(p.mtp || p.draft) && budget.forced_token<0?std::min({requested_drafts,
        budget.generated_tokens_remaining-1,static_cast<std::uint32_t>(p.limit-p.frontier-1)}):0;
    p.pending_drafts=drafts;
    if(p.mtp && !p.selection.answer_only())p.decoder.begin_mtp_drafts();
    if(drafts && use_dflash && p.limit-p.frontier>=DFlashConfig::width){
        auto inputs=propose_external(drafts);
        // Decoder ingress snapshots the device proposal before verification.
        // Proposal publication can return to the host with the target IDs,
        // eliminating a separate round trip before the target starts.
        const auto verified=p.decoder.verify_device_candidates(inputs,p.frontier);
        p.accept(verified.proposals,verified.targets);
    }else if(drafts && !use_dflash && p.mtp){
        const bool allow_bonus_omission=!p.capture_logits && budget.generated_tokens_remaining>5 && p.limit-p.frontier>5;
        const auto verified=p.decoder.propose_and_verify(p.anchor,drafts,allow_bonus_omission);
        p.accept(verified.proposals,verified.targets);
    }else{
        p.pending_drafts=0;
        const std::array<TokenId,1> candidate{p.anchor};p.decoder.verify(candidate,p.frontier);
        p.licensed={p.sample(p.frontier+1,ops::kSamplePurposeDecode,budget.forced_token)};p.accepted_drafts=0;
    }
    complete_decode();
}
Tensor Program::Impl::propose_external(int drafts){
    auto& p=*this;
    p.primary();
    const auto proposal=p.draft->propose(p.anchor,p.frontier);
    return select_external(drafts,p.decoder.project_external_head(proposal.hidden));
}
Tensor Program::Impl::select_external(int drafts,const Tensor& keys){
    auto& p=*this;

    p.primary();
    const auto candidates=p.draft->select(keys);
    auto inputs=p.b.target.slice(0,0,drafts+1);
    auto anchor=inputs.slice(0,0,1);ops::set_i32_scalar(anchor,p.anchor,p.stream());
    CUDA_CHECK(cudaMemcpyAsync(static_cast<TokenId*>(inputs.data)+1,candidates.data,
        drafts*sizeof(TokenId),cudaMemcpyDeviceToDevice,p.stream()));
    return inputs;
}
void Program::Impl::complete_decode(){
    auto& p=*this;
    if(p.mtp || p.draft){
        ++p.stats.rounds;p.stats.drafted_tokens+=p.pending_drafts;p.stats.accepted_tokens+=p.accepted_drafts;
        if(!p.pending_drafts)++p.stats.fallback_steps;
        for(int i=0;i<p.accepted_drafts;++i)++p.stats.accepted_per_position[i];
    }
    pending=true;
    proposal_elapsed=Clock::now()-decode_begin;
}
void Program::resolve_pending_batch(std::span<const std::uint32_t> lanes,std::span<const std::uint32_t> accepted,
    std::span<const std::uint8_t> terminal,std::span<const std::uint8_t> cancelled){
    if(!pending_count_ || lanes.size()!=pending_count_ || accepted.size()!=pending_count_ ||
       terminal.size()!=pending_count_ || cancelled.size()!=pending_count_ ||
       !std::equal(lanes.begin(),lanes.end(),pending_lanes_.begin()))
        throw std::logic_error("invalid Qwen4 pending membership");
    const bool joint=packed_pending_ && std::all_of(accepted.begin(),accepted.end(),[](auto n){return n>0;}) &&
        std::none_of(cancelled.begin(),cancelled.end(),[](auto v){return v!=0;});
    packed_pending_=false;
    for(std::size_t row=0;row<lanes.size();++row)
        if(!cancelled[row])lanes_[lanes[row]]->validate_commit(accepted[row],terminal[row]);
    if(joint){
        // All eight verifiers have joined. Each append owns private history,
        // with scratch ordered on the same rank streams and replay joined there.
        const auto start=Clock::now();
        try{
            const bool grouped=lanes_[0]->draft->supports_batch();
            if(grouped){
                std::array<TextDecoder*,8> decoders;
                std::array<TextDecoder::ExternalAlignment,8> alignments;
                std::array<DFlash*,8> drafts;
                std::array<Tensor,8> features,positions;
                std::array<int,8> counts;
                lanes_[0]->primary();
                for(int i=0;i<8;++i){
                    auto& state=*lanes_[i];
                    decoders[i]=&state.decoder;
                    drafts[i]=state.draft.get();
                    features[i]=state.decoder.external_features_rank0();
                    positions[i]=state.b.dflash_positions.slice(0,0,8);
                    counts[i]=accepted[i];
                    if(state.mtp)alignments[i]={std::span(state.licensed).first(counts[i]),!terminal[i],
                        state.selection.continues_df2(counts[i],true)};
                    if(drafts[i]->frontier()!=state.frontier)throw std::logic_error("DF2 append frontier mismatch");
                }
                const auto append=[&]{DFlash::append_batch(drafts,features,positions,counts);};
                TextDecoder::commit_external_batch(decoders,counts,append,
                    std::span(alignments).first(lanes_[0]->mtp?8:0));
            }else for(std::size_t i=0;i<lanes.size();++i)
                lanes_[i]->enqueue_commit(accepted[i],terminal[i],true);
        }catch(...){
            lanes_[0]->decoder.synchronize();
            throw;
        }
        lanes_[0]->decoder.synchronize();
        const auto end=Clock::now();
        const auto share=(end-start)/8;
        for(std::size_t i=0;i<lanes.size();++i){
            auto& state=*lanes_[i];
            state.decode_begin=end-share-state.proposal_elapsed;
            state.finish_commit(accepted[i],terminal[i],true);
        }
        pending_count_=0;
        return;
    }
    for(std::size_t row=0;row<lanes.size();++row){
        auto& state=*lanes_[lanes[row]];
        // Sibling proposals and commits must not bias this lane's selector.
        if(lanes_.size()>1)state.decode_begin=Clock::now()-state.proposal_elapsed;
        if(cancelled[row]){
            state.decoder.synchronize();
            state.finish_round(0,false);
            abort_lane(lanes[row]);
        }else{
            state.enqueue_commit(accepted[row],terminal[row],false);
            if(state.draft && state.mtp && !state.selection.phased())state.decoder.synchronize();
            state.finish_commit(accepted[row],terminal[row]);
        }
    }
    pending_count_=0;
}
void Program::Impl::validate_commit(int count,bool terminal)const{
    if(count<1 || count>int(licensed.size()) || (!terminal && count!=int(licensed.size())))
        throw std::logic_error("invalid Qwen4 published token frontier");
}
void Program::Impl::enqueue_commit(int count,bool terminal,bool packed){
    auto& p=*this;
    std::function<void()> append;
    if(p.draft)append=[&]{p.append_dflash(count,p.frontier);};
    // After the committed delimiter the phase policies cannot return to
    // MTP. Only the target and DF2 histories need to advance from here.
    if(p.selection.answer_only())p.decoder.commit(count,append);
    else if(p.draft && p.mtp)p.decoder.commit_and_align_mtp(std::span(p.licensed).first(count),!terminal,
        append,p.selection.continues_df2(count,packed));
    else if(p.mtp)p.decoder.commit_and_align_mtp(std::span(p.licensed).first(count),!terminal);
    else if(packed)p.decoder.enqueue_external_commit(count,append);
    else if(p.draft)p.decoder.commit(count,append);
    else p.decoder.commit(count);
}
void Program::Impl::finish_commit(int count,bool terminal,bool packed){
    auto& p=*this;
    p.frontier+=count;p.anchor=p.licensed[count-1];p.pending=false;
    p.finish_round(count,packed);
    // Only published tokens can change the next round, including a forced
    // close at the thinking budget. Ignore rejected speculative suffixes.
    const auto published=std::span(p.licensed).first(count);
    if(p.draft && std::ranges::find(published,kThinkingCloseToken)!=published.end())
        p.selection.end_reasoning();
    if(terminal)p.active=false;
}
void Program::abort_lane(std::uint32_t lane)noexcept{
    if(lane<lanes_.size()){
        lanes_[lane]->active=false;lanes_[lane]->pending=false;lanes_[lane]->prefill_pending=false;
        lanes_[lane]->clear_prefix();
    }
}
bool Program::has_retained_lane(std::uint32_t lane)const noexcept{
    return lane<lanes_.size() && !lanes_[lane]->active && !lanes_[lane]->retained_ids.empty();
}
void Program::evict_retained_lane(std::uint32_t lane){
    if(lane>=lanes_.size() || lanes_[lane]->active)throw std::logic_error("invalid Qwen4 retained-lane eviction");
    lanes_[lane]->clear_prefix();
}
GenerationTimings Program::generation_timings_lane(std::uint32_t lane)const noexcept{return lanes_[lane]->timings;}
const SpeculativeStats& Program::speculative_stats_lane(std::uint32_t lane)const noexcept{return lanes_[lane]->stats;}
DecoderMemory Program::decoder_memory()const noexcept{
    auto memory=lanes_[0]->layout.for_lanes(lanes_.size());
    memory.companion_persistent.fill(0);
    for(const auto& lane:lanes_)for(int r=0;r<4;++r)
        memory.companion_persistent[r]+=lane->layout.companion_persistent[r];
    return memory;
}
MemorySummary Program::memory_summary()const noexcept{
    const auto& p=*lanes_[0];MemorySummary memory;
    memory.device=p.execution.primary().device;memory.max_context=p.limit;memory.effective_max_context=Config::native_context;
    memory.kv_capacity=p.options.ram_kv.gpu_tokens?p.options.ram_kv.gpu_tokens:p.capacity;
    memory.kv_cache=KvCacheStorage::Int8Group64;memory.weights={p.weight_bytes,p.weight_bytes,p.weight_bytes};
    memory.ram_kv_gpu_tokens=p.options.ram_kv.gpu_tokens;
    memory.ram_kv_archive_bytes=p.layout.ram_archive*p.execution.device_count;
    memory.ram_kv_transfer_bytes=p.decoder.ram_transfer_bytes();
    const auto layout=decoder_memory();
    const auto persistent=layout.persistent+layout.prepared+layout.prefill_packets+layout.kv+layout.external_features+
        layout.companion_persistent[0]+p.sampling->capacity()*lanes_.size();
    std::size_t peak=p.draft_workspace[0]?p.draft_workspace[0]->peak_used():0;
    for(const auto& lane:lanes_){
        peak+=lane->workspace->peak_used();
        memory.cuda_graph_node_count+=lane->decoder.graph_nodes()+(lane->draft?lane->draft->graph_node_count():0);
        const auto residency=lane->decoder.graph_residency();
        for(std::size_t r=0;r<residency.size();++r)memory.cuda_graph_rank_observed_bytes[r]+=residency[r];
        if(lane->draft)memory.cuda_graph_rank_observed_bytes[0]+=lane->draft->graph_memory_bytes();
    }
    peak+=p.decoder.workspace_peak();
    memory.sequence={persistent,persistent,persistent};
    memory.workspace={layout.workspace_capacity()+p.workspace->capacity()*lanes_.size(),0,peak};
    memory.workspace_logical_peak_bytes=peak;
    memory.kv_payload_bytes=layout.kv;memory.gdn_state_bytes=layout.gdn;
    memory.cuda_graph_observed_bytes=memory.cuda_graph_rank_observed_bytes[0];
    memory.cuda_graph_peer_observed_bytes=memory.cuda_graph_rank_observed_bytes[1];
    return memory;
}
void Program::reset_memory_peaks()noexcept{
    for(auto& lane:lanes_){lane->workspace->reset_peak();lane->decoder.reset_workspace_peak();}
    for(auto& scratch:lanes_[0]->draft_workspace)if(scratch)scratch->reset_peak();
}
std::span<const std::uint16_t> Program::last_round_logits_bf16()const noexcept{return lanes_[0]->logits_image;}
void Program::enable_logits_capture(bool enabled){auto& p=*lanes_[0];p.capture_logits=enabled;if(enabled)p.logits_image.resize(Config::vocabulary);else p.logits_image.clear();}
} // namespace ninfer::targets::qwen4_35b_a3b
