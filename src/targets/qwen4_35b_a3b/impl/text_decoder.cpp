#include "targets/qwen4_35b_a3b/impl/vision_cache.h"
#include "ninfer/ops/gdn_record_batch.h"
#include "targets/qwen4_35b_a3b/impl/text_decoder.h"
#include "targets/qwen4_35b_a3b/impl/frontend.h"

#include "core/layout.h"
#include "core/decode_graph.h"
#include "core/paged_kv_cache.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/bf16_head_bound.h"
#include "ninfer/ops/argmax_packet.h"
#include "ninfer/ops/device_collective4.h"
#include "ninfer/ops/dflash_selector.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/causal_proposal.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gated_residual_w16_tp2.h"
#include "ninfer/ops/gated_rmsnorm.h"
#include "ninfer/ops/gdn_gating.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/gqa_attention.h"
#include "ninfer/ops/grouped_sparse_index.h"
#include "ninfer/ops/lexical_features.h"
#include "ninfer/ops/mtp_draft_input.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/indexed_linear.h"
#include "ninfer/ops/volta_bf16_qsa.h"
#include "ninfer/ops/volta_w8_head.h"
#include "ninfer/ops/volta_w8_gdn.h"
#include "ninfer/ops/volta_w8_linear.h"
#include "ninfer/ops/volta_w8_qsa_batch.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/position.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/sigmoid_mul.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <compare>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <map>
#include <tuple>
#include <bit>
#include <numeric>
#include <type_traits>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace ninfer::targets::qwen4_35b_a3b {
namespace {
constexpr int maximum_index_queries=1024,maximum_verifier_tokens=6,maximum_external_verifier_tokens=8;
constexpr int short_verifier_capacity=5;
constexpr int gdn_layers=Config::layers*3/4;
// Slot zero seeds a cold request. Two disjoint startup-sized state banks keep
// the committed input immutable while the verifier publishes every prefix.
constexpr int maximum_proposal_rows=32768,common_proposal_tokens=Config::common_proposal_tokens;
constexpr int maximum_tp2_alignment_rows=
    (Config::aligned_proposal_tokens/2+Config::hcx_maximum_prompt+33+31)/32*32;
static_assert(maximum_tp2_alignment_rows<=Config::vocabulary/2);
constexpr int mtp_proposal_graph=260,mtp_verifier_graph=261,mtp_indexed_proposal_graph=262;
constexpr int mtp_indexed_round_graph=263,mtp_indexed_commit_graph_offset=128;
constexpr float mtp4_bonus_margin=1.8125F;
constexpr std::array<float,4> mtp4_causal_proposal_strengths{1.F,3.F,4.F,4.F};
constexpr int long_causal_prompt_tail=2048;
constexpr int ingress_header_words=4;
constexpr int long_retention_min_position=32768;
constexpr int long_target_refresh_rounds=6;
static_assert(long_causal_prompt_tail<ops::kCausalProposalMaxHistory);
static_assert(ops::kGqaShortDensePositionLimit<=ops::kCausalProposalMaxHistory);
enum class Vocabulary { Full, Proposal, Aligned };
enum class CausalProposalProfile { None, Short, Long };
using LongSelection=ops::LongHeadLocalSelection;
struct ProposalGraphProfile {
    CausalProposalProfile causal=CausalProposalProfile::None;
    bool fc_delta=false,target_committed=false;
    LongSelection target_selection=LongSelection::Fresh;
    LongSelection draft_selection=LongSelection::Fresh;
    auto operator<=>(const ProposalGraphProfile&)const=default;
};
constexpr std::size_t moe_norm_bytes=2048ULL*256*sizeof(float);
constexpr std::size_t index_score_budget=32ULL*1024*1024/sizeof(float);
int index_query_capacity(int chunk){return std::min(chunk,maximum_index_queries);}
int index_score_capacity(int capacity,int chunk){
    return static_cast<int>(std::min(index_score_budget,static_cast<std::size_t>((capacity+3)/4)*index_query_capacity(chunk)));
}
Tensor matrix(const Tensor& storage,int rows,int tokens){return Tensor(storage.data,storage.dtype,{rows,tokens});}
Tensor columns(const Tensor& source,int first,int count){
    return Tensor(static_cast<std::byte*>(source.data)+source.nb[1]*first,source.dtype,{source.ne[0],count});
}
void copy(const Tensor& source,Tensor& destination,cudaStream_t stream){
    if(source.dtype!=destination.dtype || source.numel()!=destination.numel())throw std::logic_error("Qwen4 state copy extents disagree");
    CUDA_CHECK(cudaMemcpyAsync(destination.data,source.data,source.bytes(),cudaMemcpyDeviceToDevice,stream));
}
void put_stream(const Tensor& source,Tensor& destination,int stream,cudaStream_t cuda_stream){
    CUDA_CHECK(cudaMemcpy2DAsync(static_cast<std::byte*>(destination.data)+stream*2048*2,8192*2,
        source.data,2048*2,2048*2,source.ne[1],cudaMemcpyDeviceToDevice,cuda_stream));
}
void normalize_streams(const Tensor& input,const std::array<Tensor,4>& weights,Tensor& output,
                       Tensor& temporary,Tensor& normalized,cudaStream_t stream){
    if (input.dtype == DType::FP16) {
        auto streams = input.view({2048, 4, input.ne[1]});
        auto result = output.view({2048, 4, output.ne[1]});
        ops::rmsnorm_four_streams(streams, weights, Config::eps, result, stream);
        return;
    }
    for(int s=0;s<4;++s){
        ops::extract_rows(input,s*2048,temporary,stream);
        ops::rmsnorm(temporary,weights[s],Config::eps,true,normalized,stream);
        put_stream(normalized,output,s,stream);
    }
}

struct GdnState {Tensor recurrence,convolution;};
struct GdnReplayBuffers {Tensor records,state_table;};

template<class Arena>GdnReplayBuffers allocate_gdn_replay(Arena& arena,int value_heads,int capacity){
    return {arena.alloc(DType::FP32,{ops::kGdnShortReplayRowWords,value_heads,
                 capacity,gdn_layers}),
            arena.alloc(DType::I64,{gdn_layers})};
}
struct IndexState {Tensor keys,history,records,proposal_history,dense_kv,retained_quads;};
enum class HcStage { Attention, Moe, Final };
struct Buffers {
    Tensor ingress,input_ids,ids,positions,group_positions,gdn_initial,gdn_base,accepted,history,pointers,unit_gates,start;
    Tensor residual,mixed,injection,branch,staging,projection,z,a,b,g,beta,conv,q,k,v,readout,norm;
    Tensor index_projection,index_q,index_k,index_mean,index_normal,index_rope;
    Tensor index_histories,index_records;
    Tensor scores,selected,embedding,ple_key,ple_query,ple_value,ple_gated,ple_normal,ple_conv;
    Tensor temporary,normalized,ple_history,ple_records,logits,target_hidden,draft_hidden;
    Tensor winners,winner_values,winner_indices,gather_values,gather_indices,candidates;
    Tensor hc_mixed,hc_injection;
    Tensor proposal_rows,proposal_map,alignment_rows,alignment_map,vocabulary_map,vocabulary_gather;
    Tensor proposal_token_history,proposal_token_frequency,proposal_rerank_rows,proposal_frontier;
    Tensor ram_queries,ram_query_records,ram_key_images,ram_page_scores;
    Tensor verifier_epoch;
    Tensor external_head_input,external_head_partial,external_head_keys,external_head_gathered;
    Tensor argmax_packets,argmax_epoch,hc_packets,hc_epoch;
    DeviceSpan short_attention_rope;
    Tensor moe_control_counter;
    ops::DeviceCollective4Sync collective,ple_collective;
    std::array<GdnState,gdn_layers> gdn;
    std::array<IndexState,11> index;
};
template<class Allocator>Buffers allocate(Allocator& arena,int ranks,int capacity,int tokens,bool mtp,bool short_dense,
                                          DType activation,bool early_verify,bool long_mtp4,bool tp2_aligned_draft,
                                          bool compact_tp4_staging,bool ram_kv,int verifier_width,bool dflash_resources){
    Buffers b;const int qheads=16/ranks,kvheads=ranks==1?2:1,gh=32/ranks,gq=16/ranks,channels=8192/ranks;
    auto bf=[&](std::initializer_list<std::int32_t> shape){return arena.alloc(activation,shape);};
    b.ingress=arena.alloc(DType::I32,{ingress_header_words+tokens});
    b.start=Tensor(b.ingress.data,DType::I32,{1});
    b.gdn_initial=Tensor(static_cast<int*>(b.ingress.data)+1,DType::I32,{1});
    b.gdn_base=Tensor(static_cast<int*>(b.ingress.data)+2,DType::I32,{1});
    b.proposal_frontier=Tensor(static_cast<int*>(b.ingress.data)+3,DType::I32,{1});
    b.input_ids=Tensor(static_cast<int*>(b.ingress.data)+ingress_header_words,DType::I32,{tokens});
    b.moe_control_counter=arena.alloc(DType::I32,{1});
    b.ids=arena.alloc(DType::I32,{tokens});b.positions=arena.alloc(DType::I32,{tokens});
    b.group_positions=arena.alloc(DType::I32,{tokens});
    b.accepted=arena.alloc(DType::I32,{1});
    b.history=arena.alloc(DType::I32,{2});b.pointers=arena.alloc(DType::I64,{128});
    b.unit_gates=bf({4,tokens});
    b.residual=bf({8192,tokens});b.mixed=bf({2048,tokens});b.injection=bf({4,tokens});
    if(ranks>1){
        const int owned_tokens=(tokens+ranks-1)/ranks;
        b.hc_mixed=bf({2048,owned_tokens});b.hc_injection=bf({4,owned_tokens});
    }
    b.branch=bf({2048,tokens});
    // The W16 TP4 domain requires direct peer packets at startup. Its wide
    // reductions store only one row shard; <=6 rows retain the ordinary
    // four-rank staging extent. Other domains keep their full staging route.
    const int staging_rows=compact_tp4_staging
        ? std::max((tokens+3)/4,4*std::min(tokens,6)) : tokens*std::max(2,ranks);
    b.staging=bf({2048,staging_rows});
    b.projection=bf({std::max(channels,512*qheads),tokens});b.z=bf({128*gh,tokens});
    b.a=bf({gh,tokens});b.b=bf({gh,tokens});b.g=arena.alloc(DType::FP32,{gh,tokens});b.beta=arena.alloc(DType::FP32,{gh,tokens});
    b.conv=bf({channels,tokens});b.q=bf({std::max(128*gq,256*qheads),tokens});
    b.k=bf({std::max(128*gq,256*kvheads),tokens});b.v=bf({std::max(128*gh,256*kvheads),tokens});
    b.readout=bf({std::max(128*gh,256*qheads),tokens});b.norm=bf({std::max(128*gh,256*qheads),tokens});
    b.index_projection=bf({640,tokens});b.index_q=bf({512,tokens});b.index_k=bf({128,tokens});
    b.index_mean=bf({128,tokens});b.index_normal=bf({128,tokens});b.index_rope=bf({512,tokens});
    b.scores=arena.alloc(DType::FP32,{index_score_capacity(capacity,tokens)});
    b.selected=arena.alloc(DType::I32,{2051,index_query_capacity(tokens)});
    b.embedding=bf({2048,tokens});b.ple_value=bf({2048,tokens});
    // On the rank stream, key normalization retires the raw key before query
    // normalization. Gating retires the query and normalized key before the
    // convolution input and output reuse their storage. The short verifier's
    // auxiliary prefix owns separate images and joins before gating. Prefill
    // or speculative commit consumes the records before MTP reuses the raw
    // key view for hidden normalization.
    b.ple_key=bf({8192,tokens});b.ple_query=b.ple_key;b.ple_records=b.ple_key;
    b.ple_normal=bf({8192,tokens});b.ple_conv=b.ple_normal;
    b.ple_gated=bf({8192,tokens});
    b.temporary=bf({2048,tokens});b.normalized=bf({2048,tokens});
    b.ple_history=bf({8192,9});
    b.logits=arena.alloc(DType::BF16,{248320/ranks,verifier_width});
    if(ranks>1){
        b.vocabulary_map=arena.alloc(DType::I32,{248320,verifier_width});
        b.vocabulary_gather=arena.alloc(DType::BF16,{248320,verifier_width});
    }
    b.winners=arena.alloc(DType::I32,{verifier_width});b.winner_values=arena.alloc(DType::FP32,{verifier_width});
    b.candidates=arena.alloc(DType::I32,{verifier_width});
    b.winner_indices=arena.alloc(DType::I32,{verifier_width});
    b.gather_values=arena.alloc(DType::FP32,{ranks,verifier_width});b.gather_indices=arena.alloc(DType::I32,{ranks,verifier_width});
    if(ranks>1){
        b.argmax_packets=arena.alloc(DType::I64,{ranks==4?maximum_external_verifier_tokens:maximum_verifier_tokens,ranks,2});
        b.argmax_epoch=arena.alloc(DType::I32,{1});
    }
    if(ranks==4){
        b.collective.tags=arena.alloc(DType::I64,{13});b.collective.completion=arena.alloc(DType::I32,{2});
        b.ple_collective.tags=arena.alloc(DType::I64,{13});b.ple_collective.completion=arena.alloc(DType::I32,{2});
        b.hc_packets=arena.alloc(DType::I64,{4,ops::kGatedResidualTp4PacketPacks,4,2});b.hc_epoch=arena.alloc(DType::I32,{1});}
    if(ranks>=2)b.short_attention_rope=arena.alloc_bytes(ops::short_indexed_attention_rope_bytes(verifier_width));
    b.target_hidden=bf({8192,tokens});b.draft_hidden=bf({8192});
    if(dflash_resources){
        b.external_head_input=arena.alloc(DType::BF16,{2048,verifier_width});
        b.external_head_partial=arena.alloc(DType::I64,{16,(Config::vocabulary/ranks+ops::kDFlashSelectorTile-1)/ops::kDFlashSelectorTile,verifier_width});
        b.external_head_keys=arena.alloc(DType::I64,{16,verifier_width});
        b.external_head_gathered=arena.alloc(DType::I64,{16*ranks,verifier_width});
    }
    if(mtp){b.proposal_rows=arena.alloc(DType::I32,{maximum_proposal_rows});b.proposal_map=arena.alloc(DType::I32,{maximum_proposal_rows*ranks});}
    if(early_verify)b.verifier_epoch=arena.alloc(DType::I32,{1});
    if(early_verify || tp2_aligned_draft){
        const int alignment_capacity=tp2_aligned_draft?maximum_tp2_alignment_rows:maximum_proposal_rows;
        b.alignment_rows=arena.alloc(DType::I32,{alignment_capacity});
        b.alignment_map=arena.alloc(DType::I32,{alignment_capacity*ranks});
        b.proposal_token_history=arena.alloc(DType::I32,
            {long_mtp4?ops::kCausalProposalMaxHistory:ops::kGqaShortDensePositionLimit});
        b.proposal_token_frequency=arena.alloc(DType::I32,{Config::vocabulary});
        b.proposal_rerank_rows=arena.alloc(DType::I32,{2});
    }
    const int snapshot_slots=1+2*verifier_width;
    for(auto& state:b.gdn){state.recurrence=arena.alloc(DType::FP32,{128,128,gh,snapshot_slots});state.convolution=bf({channels,3,snapshot_slots});}
    b.index_histories=bf({128,3,10+int(mtp)});
    b.index_records=bf({128,verifier_width,10});
    if(ram_kv){
        b.ram_queries=bf({128,4,10});
        b.ram_query_records=bf({128,4,verifier_width,10});
        b.ram_key_images=arena.alloc(DType::I64,{10});
        b.ram_page_scores=arena.alloc(DType::FP32,{(capacity+63)/64});
    }
    for(int i=0;i<10+int(mtp);++i){
        auto& state=b.index[i];
        state.keys=bf({128,(capacity+3)/4});
        if(long_mtp4)state.retained_quads=arena.alloc(DType::I32,{ops::kGqaLongHeadLocalRetainedWords});
        if(short_dense)state.dense_kv=arena.alloc(DType::FP16,{256,ops::kGqaShortDensePositionLimit,2});
        if constexpr(std::is_same_v<Allocator,DeviceArena>)
            state.history=columns(b.index_histories.view({128,3*(10+int(mtp))}),i*3,3);
        if(i==10){
            state.proposal_history=bf({128,3});
            // Alignment consumes the full accepted target prefix, including
            // the seventh draft and bonus of an external verifier.
            state.records=bf({128,verifier_width});
        }else if constexpr(std::is_same_v<Allocator,DeviceArena>){
            state.records=columns(b.index_records.view({128,verifier_width*10}),
                                  i*verifier_width,verifier_width);
        }
    }
    return b;
}
struct PlePrefixBuffers {
    Tensor embedding,key,value,normalized_key;
};

template<class Arena>PlePrefixBuffers allocate_ple_prefix(Arena& arena){
    return {arena.alloc(DType::FP16,{2048,short_verifier_capacity}),
            arena.alloc(DType::FP16,{2048,short_verifier_capacity}),
            arena.alloc(DType::FP16,{2048,short_verifier_capacity}),
            arena.alloc(DType::FP16,{8192,short_verifier_capacity})};
}

std::size_t ple_workspace_bytes(){
    WorkspaceLayoutBuilder layout;
    (void)allocate_ple_prefix(layout);
    (void)layout.alloc(DType::I64,{16,short_verifier_capacity});
    const auto projection=ops::linear_workspace_capacity_bytes(QType::BF16_CTRL,2048,2048,
        ops::LinearPolicy::A16Only,ops::kGdnShortReplayMinTokens,short_verifier_capacity);
    (void)layout.alloc_bytes(projection);
    return layout.peak_bytes();
}

// A rank owns one auxiliary stream. PLE rejoins before layer 1, and GDN
// replay rejoins after MTP alignment before the next target call.
class RankAuxiliaryStream {
public:
    RankAuxiliaryStream(int device,std::size_t bytes,bool prepare_ple)
        :workspace(bytes),buffers(prepare_ple?allocate_ple_prefix(workspace):PlePrefixBuffers{}),device_(device){
        try{
            CUDA_CHECK(cudaStreamCreateWithFlags(&stream_,cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&input_ready_,cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&output_ready_,cudaEventDisableTiming));
        }catch(...){release();throw;}
    }
    ~RankAuxiliaryStream(){release();}
    RankAuxiliaryStream(const RankAuxiliaryStream&)=delete;
    RankAuxiliaryStream& operator=(const RankAuxiliaryStream&)=delete;

    cudaStream_t fork(cudaStream_t origin){
        CUDA_CHECK(cudaEventRecord(input_ready_,origin));
        CUDA_CHECK(cudaStreamWaitEvent(stream_,input_ready_,0));
        return stream_;
    }
    cudaStream_t stream()const{return stream_;}
    void publish(){CUDA_CHECK(cudaEventRecord(output_ready_,stream_));}
    void join(cudaStream_t origin){CUDA_CHECK(cudaStreamWaitEvent(origin,output_ready_,0));}

    PlePrefixBuffers prefix_views(int tokens) const {
        return {matrix(buffers.embedding,2048,tokens),matrix(buffers.key,2048,tokens),
                matrix(buffers.value,2048,tokens),matrix(buffers.normalized_key,8192,tokens)};
    }

    DeviceArena workspace;
    PlePrefixBuffers buffers;

private:
    void release()noexcept{
        int previous;
        const bool restore=cudaGetDevice(&previous)==cudaSuccess;
        if(cudaSetDevice(device_)==cudaSuccess){
            if(stream_)(void)cudaStreamSynchronize(stream_);
            if(input_ready_)(void)cudaEventDestroy(input_ready_);
            if(output_ready_)(void)cudaEventDestroy(output_ready_);
            if(stream_)(void)cudaStreamDestroy(stream_);
        }
        if(restore)(void)cudaSetDevice(previous);
    }

    int device_;
    cudaStream_t stream_=nullptr;
    cudaEvent_t input_ready_=nullptr,output_ready_=nullptr;
};

struct VisionBuffers {
    Tensor prompt_axes, prompt_extent, media_rows, embeddings, rope_positions, group_rope_positions;
};
template<class Arena>
VisionBuffers allocate_vision_buffers(Arena& arena, int capacity, int chunk, int media_tokens) {
    return {arena.alloc(DType::I32, {3, capacity}), arena.alloc(DType::I32, {2}),
            arena.alloc(DType::I32, {capacity}),
            arena.alloc(DType::BF16, {VisionConfig::output_hidden, media_tokens}),
            arena.alloc(DType::I32, {chunk, 3}), arena.alloc(DType::I32, {chunk, 3})};
}

struct Rank {
    ops::GatedResidualW16Scratch hcx;
    std::shared_ptr<DeviceArena> prefill_packets;
    std::array<ops::GatedResidualW16Scratch,7> hcx_extra;
    ops::GatedResidualW16Tp2Scratch hcx_tp2;
    Tensor instruction_image;
    std::unique_ptr<RankAuxiliaryStream> auxiliary;
    GdnReplayBuffers gdn_replay;
    std::size_t reset_bytes=0;
    ModelView weights;
    std::unique_ptr<DeviceArena> storage;
    std::shared_ptr<DeviceArena> workspace;
    Buffers b;
    VisionBuffers vision;
    std::unique_ptr<DeviceBuffer> kv_storage;
    std::shared_ptr<DeviceBuffer> moe_norms;
    std::unique_ptr<PagedKVPool> pool;
    PagedKVAllocation allocation;
    std::array<PagedKVLayerView,11> kv;
};
PagedKVPoolSpec kv_spec(int ranks,int capacity,bool mtp,const RamKvOptions& ram_kv={}){
    PagedKVPoolSpec spec;
    spec.logical_page_capacity=(capacity+63)/64;
    spec.page_group_count=ram_kv.gpu_tokens?ram_kv.gpu_tokens/64:spec.logical_page_capacity;
    spec.table_rows=1;spec.ram_enabled=ram_kv.gpu_tokens!=0;
    for(int layer=0;layer<10+int(mtp);++layer)for(int plane=0;plane<4;++plane)
        spec.planes.push_back({plane<2?DType::I8:DType::FP16,plane<2?256:4,ranks==1?2:1,256});
    return spec;
}
}

DecoderMemory plan_decoder_memory(int ranks,int capacity,int chunk,bool mtp,bool short_dense,
    bool overlap_short_verifier,bool early_verify,bool hcx_w16,bool mtp_draft_dense_attention,
    bool mtp_target_dense_attention,bool long_mtp4,int vision_max_tokens,bool fast_decode,const RamKvOptions& ram_kv,
    bool optimized_proposals,int vision_max_item_tokens,bool cpu_vision,bool dflash_resources,bool long_df2){
    if((ranks!=1 && ranks!=2 && ranks!=4) || capacity<1 || capacity>Config::native_context || chunk<6 || chunk>Config::maximum_prefill_chunk)
        throw std::invalid_argument("Qwen4 decoder layout requires TP1/2/4, native capacity and a 6..8192 prefill chunk");
    const int verifier_width=dflash_resources?maximum_external_verifier_tokens:maximum_verifier_tokens;
    if(dflash_resources && (ranks!=4 || chunk<verifier_width || ram_kv.gpu_tokens))
        throw std::invalid_argument("Qwen4 DFlash resources require TP4, chunk at least8 and complete GPU KV");
    if(long_df2 && (!dflash_resources || ranks!=4 || !hcx_w16 || !fast_decode || ram_kv.gpu_tokens))
        throw std::invalid_argument("long DF2 requires TP4 W16 Fast with complete GPU KV");
    WorkspaceLayoutBuilder builder;
    if(long_mtp4 && (ranks!=4 || !mtp || !short_dense || !overlap_short_verifier || !early_verify || !hcx_w16))
        throw std::invalid_argument("Qwen4 long MTP4 requires the TP4 W16 early verifier profile");
    (void)allocate(builder,ranks,capacity,chunk,mtp,short_dense,DType::BF16,early_verify,long_mtp4,
        ranks==2 && hcx_w16 && optimized_proposals,hcx_w16 && ranks==4,ram_kv.gpu_tokens!=0,verifier_width,dflash_resources);
    if(hcx_w16){
        if(ranks==2)(void)ops::allocate_gated_residual_w16_tp2_scratch(builder);
        else{
            (void)ops::allocate_gated_residual_w16_scratch(builder);
            (void)builder.alloc(DType::FP16,{2048,verifier_width});
        }
    }
    if(dflash_resources || overlap_short_verifier || (ranks==2 && mtp && hcx_w16 && optimized_proposals))
        (void)allocate_gdn_replay(builder,32/ranks,dflash_resources?maximum_external_verifier_tokens:short_verifier_capacity);
    const auto tower_workspace = vision_max_tokens && !cpu_vision ? vision_workspace_bytes(std::min(vision_max_tokens,vision_max_item_tokens)) : 0;
    if (vision_max_tokens) (void)allocate_vision_buffers(builder, capacity, chunk, vision_max_tokens);
    DecoderMemory plan;plan.persistent=builder.peak_bytes();plan.prepared=40*moe_norm_bytes;
    if(hcx_w16 && ranks==4 && dflash_resources && chunk>=64){
        WorkspaceLayoutBuilder packets;
        for(int i=0;i<7;++i)(void)ops::allocate_gated_residual_w16_scratch(packets);
        plan.prefill_packets=packets.peak_bytes();
    }
    const int maximum_groups=(capacity+3)/4;
    const int score_elements=index_score_capacity(capacity,chunk);
    // At every occupied frontier, G*T fits the same fixed score allocation.
    // Round the maximum-group witness up so its pair-sort arrays also cover
    // the possible larger product at an intermediate frontier.
    const int sort_queries=(score_elements+maximum_groups-1)/maximum_groups;
    plan.workspace=std::max({ops::linear_workspace_capacity_bytes(QType::BF16_CTRL,8192,2048,ops::LinearPolicy::A16Only,1,chunk),
        ops::linear_workspace_capacity_bytes(QType::BF16_CTRL,248320/ranks,2048,ops::LinearPolicy::A16Only,1,verifier_width),
        ops::kVoltaW8HeadWorkspaceBytes,
        ops::kVoltaBf16QsaWorkspaceBytes,
        ops::kVoltaW8GdnWorkspaceBytes,
        ops::kVoltaW8NormProjectionWorkspaceBytes,
        ops::gated_residual_workspace_bytes(chunk),ops::sparse_moe_nvfp4_workspace_bytes(chunk,512/ranks,fast_decode),
        ops::gdn_input_proj_native_workspace_bytes(32/ranks,6),
        ops::causal_group_topk_workspace_bytes(maximum_groups,sort_queries),
        ops::gqa_attention_selected_workspace_bytes(16/ranks,index_query_capacity(chunk)),
        ranks==4 && maximum_groups>ops::kGqaShortScoreMaximumGroups ?
            ops::gqa_attention_long_scores_workspace_bytes(score_elements,index_query_capacity(chunk)) : 0,
        ops::gated_delta_net_workspace_capacity_bytes(16/ranks,32/ranks,true,1,chunk)});
    if(long_df2 && maximum_groups>ops::kGqaShortScoreMaximumGroups)
        plan.workspace=std::max(plan.workspace,ops::gqa_attention_long_head_local_workspace_bytes(
            score_elements,maximum_external_verifier_tokens,ops::LongHeadLocalProfile::PerQuery16));
    if(dflash_resources && short_dense)
        plan.workspace=std::max(plan.workspace,ops::gqa_attention_short_dense_head_local_workspace_bytes(ops::ShortDensePartials::NumeratorFp32));
    if(mtp_draft_dense_attention || mtp_target_dense_attention){
        if(ranks!=4 || !mtp || !short_dense)
            throw std::invalid_argument("MTP head-local attention requires short dense TP4 native MTP");
        plan.workspace=std::max(plan.workspace,ops::gqa_attention_short_dense_head_local_workspace_bytes(
            mtp_target_dense_attention?ops::ShortDensePartials::NumeratorFp32:ops::ShortDensePartials::NormalizedFp16));
    }
    if(hcx_w16 && early_verify && (mtp_draft_dense_attention || long_mtp4))
        plan.workspace=std::max(plan.workspace,ops::kMtpHiddenFcResidualWorkspaceBytes);
    if(long_mtp4 && maximum_groups>ops::kGqaShortScoreMaximumGroups)
        plan.workspace=std::max(plan.workspace,ops::gqa_attention_long_head_local_workspace_bytes(
            score_elements,maximum_verifier_tokens));
    if(overlap_short_verifier){
        if(ranks!=4 || !mtp)throw std::invalid_argument("Qwen4 short verifier overlap requires TP4 native MTP");
        plan.ple_workspace=ple_workspace_bytes();
    }
    // Replay-only streams need the minimum arena, without PLE views.
    if((ranks==2 && mtp && hcx_w16 && optimized_proposals) || (dflash_resources && !overlap_short_verifier))
        plan.ple_workspace=256;
    if(tower_workspace>plan.workspace)plan.vision_workspace=tower_workspace-plan.workspace;
    LayoutBuilder layout;const auto spec=kv_spec(ranks,capacity,mtp,ram_kv);
    const auto kv_layout=plan_paged_kv_pool(layout,spec);plan.kv=layout.finish();
    if(spec.ram_enabled)plan.ram_archive=kv_layout.payload_bytes()/spec.page_group_count*spec.logical_page_capacity;
    plan.external_features=dflash_resources?2048ULL*5*chunk*sizeof(std::uint16_t):0;
    plan.gdn=std::size_t{gdn_layers}*(1+2*verifier_width)*(128ULL*128*(32/ranks)*sizeof(float)+3ULL*(8192/ranks)*sizeof(std::uint16_t));
    return plan;
}

class TextDecoder::Impl {
    struct Ingress {
        std::int32_t start,gdn_initial,gdn_base,proposal_frontier,ids[Config::maximum_prefill_chunk],proposals[maximum_external_verifier_tokens-1],targets[maximum_external_verifier_tokens];
    };
    static_assert(offsetof(Ingress,ids)==ingress_header_words*sizeof(std::int32_t));
public:
    Impl(std::span<const ModelView> weights,ExecutionContext& execution,int capacity,int chunk,bool cuda_graph,
         bool fast_decode,bool optimized_proposals,bool short_dense_attention,bool overlap_short_verifier,
         bool early_verify,bool hcx_w16,bool mtp_draft_dense_attention,bool mtp_target_dense_attention,bool long_mtp4,
         int vision_max_tokens,const RamKvOptions& ram_kv,int vision_max_item_tokens,bool cpu_vision,bool dflash_resources,const Impl* shared,bool long_df2)
        :execution_(execution),capacity_(capacity),chunk_(chunk),ranks_(execution.device_count),
         verifier_width_(dflash_resources?maximum_external_verifier_tokens:maximum_verifier_tokens),dflash_resources_(dflash_resources),long_df2_(long_df2),
         vision_max_tokens_(vision_max_tokens),vision_max_item_tokens_(std::min(vision_max_tokens,vision_max_item_tokens)),cpu_vision_(cpu_vision),ram_kv_(ram_kv),cuda_graph_(cuda_graph),
         fast_decode_(fast_decode),
         hcx_enabled_(hcx_w16),optimized_proposals_(optimized_proposals),short_dense_attention_(short_dense_attention),
         mtp_draft_dense_attention_(mtp_draft_dense_attention),
         mtp_target_dense_attention_(mtp_target_dense_attention),early_verify_(early_verify),long_mtp4_(long_mtp4),
         tp2_aligned_draft_(ranks_==2 && hcx_enabled_ && optimized_proposals_){
        if(weights.size()!=static_cast<std::size_t>(ranks_) || capacity<1 || capacity>Config::native_context ||
            chunk<6 || chunk>Config::maximum_prefill_chunk)throw std::invalid_argument("Qwen4 decoder requires its fixed domain and a 6..8192 prefill chunk");
        if(ranks_>1)events_=std::make_unique<ops::PeerEvents>(execution,ops::enable_peer_access(execution));
        packet_graphs_=ranks_==4 && events_->packet_storage(0);
        tp2_packet_graphs_=ranks_==2 && fast_decode_ && events_->direct_peer_access() &&
            events_->packet_storage(0) && events_->packet_capacity_bytes()>=
                2048*maximum_verifier_tokens*sizeof(std::uint16_t);
        if(cuda_graph_ && (packet_graphs_ || tp2_packet_graphs_)){
            std::array<int,4> devices;
            for(int r=0;r<ranks_;++r)devices[r]=execution.dev[r]->device;
            graph_launcher_=std::make_unique<DecodeGraphDeviceLauncher>(std::span(devices).first(ranks_));
        }
        ingress_storage_=std::make_unique<PinnedHostBuffer>(sizeof(Ingress));
        ingress_=static_cast<Ingress*>(ingress_storage_->data());
        if(cuda_graph_ && !packet_graphs_)for(int r=1;r<ranks_;++r)
            bridges_.push_back(std::make_unique<DecodeGraphPeerBridge>(execution.dev[0]->device,execution.dev[r]->device));
        if(cuda_graph_ && dflash_resources_)for(int r=1;r<ranks_;++r)
            external_head_bridges_.push_back(std::make_unique<DecodeGraphPeerBridge>(execution.dev[0]->device,execution.dev[r]->device));
        mtp_=weights[0].mtp;
        if(hcx_enabled_){
            if(!fast_decode_ || (!mtp_ && !dflash_resources_) || !events_ || !events_->direct_peer_access())
                throw std::invalid_argument("W16 hyper-connections require SM70 direct NVLink and native MTP or DFlash resources");
            if(ranks_==2)ops::require_gated_residual_w16_tp2(execution);
            else ops::require_gated_residual_w16_tp4(execution);
        }
        if(graph_launcher_ && (packet_graphs_ || tp2_packet_graphs_) && fast_decode_ && mtp_)
            alignment_ingress_storage_=std::make_unique<PinnedHostBuffer>(sizeof(Ingress));
        if(early_verify_){
            if(!alignment_ingress_storage_ || !optimized_proposals_ || !short_dense_attention_ || !overlap_short_verifier)
                throw std::invalid_argument("Qwen4 early MTP4 verification requires direct TP4 NVLink graph execution");
            set(0);
            width_storage_=std::make_unique<PinnedHostBuffer>(sizeof(unsigned),true);
            width_host_=std::construct_at(static_cast<unsigned*>(width_storage_->data()),0U);
            void* mapped=nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&mapped,width_host_,0));
            width_device_=static_cast<unsigned*>(mapped);
        }
        for(const auto& model:weights)if(model.mtp!=mtp_)throw std::invalid_argument("Qwen4 ranks disagree on native MTP ownership");
        memory_=plan_decoder_memory(ranks_,capacity_,chunk_,mtp_,short_dense_attention_,
            overlap_short_verifier && mtp_ && fast_decode_ && graph_launcher_,early_verify_,hcx_enabled_,
            mtp_draft_dense_attention_,mtp_target_dense_attention_,long_mtp4_,vision_max_tokens_,fast_decode_,ram_kv_,
            optimized_proposals_,vision_max_item_tokens_,cpu_vision_,dflash_resources_,long_df2_);
        if (bool(vision_max_tokens_ && !cpu_vision_) != weights[0].vision.has_value())
            throw std::invalid_argument("Qwen4 Vision storage and runtime settings disagree");
        const auto& memory=memory_;
        for(int r=0;r<ranks_;++r){
            CUDA_CHECK(cudaSetDevice(execution.dev[r]->device));auto& rank=rank_[r];rank.weights=weights[r];
            rank.storage=std::make_unique<DeviceArena>(memory.persistent+(r==0?memory.external_features:0));
            rank.b=allocate(*rank.storage,ranks_,capacity_,chunk_,mtp_,short_dense_attention_,
                            fast_decode_?DType::FP16:DType::BF16,early_verify_,long_mtp4_,tp2_aligned_draft_,
                            hcx_enabled_ && ranks_==4,ram_kv_.gpu_tokens!=0,verifier_width_,dflash_resources_);
            if(r==0 && dflash_resources_)
                external_features_=rank.storage->alloc(fast_decode_?DType::FP16:DType::BF16,{2048,5,chunk_});
            if(hcx_enabled_){
                if(ranks_==2)rank.hcx_tp2=ops::allocate_gated_residual_w16_tp2_scratch(*rank.storage);
                else{
                    rank.hcx=ops::allocate_gated_residual_w16_scratch(*rank.storage);
                    // Prefill is serialized on the rank streams. Decode only
                    // reads the private hcx packets, including packed rounds.
                    if(memory.prefill_packets){
                        if(shared){
                            rank.prefill_packets=shared->rank_[r].prefill_packets;
                            rank.hcx_extra=shared->rank_[r].hcx_extra;
                        }else{
                            rank.prefill_packets=std::make_shared<DeviceArena>(memory.prefill_packets);
                            for(auto& scratch:rank.hcx_extra)
                                scratch=ops::allocate_gated_residual_w16_scratch(*rank.prefill_packets);
                        }
                    }
                    rank.instruction_image=rank.storage->alloc(DType::FP16,{2048,verifier_width_});
                }
            }
            // All lanes enqueue on the same rank streams. Only transient Op
            // scratch and immutable weight-derived bounds are shared.
            rank.workspace=shared?shared->rank_[r].workspace:std::make_shared<DeviceArena>(memory.workspace+(r==0?memory.vision_workspace:0));
            rank.reset_bytes=rank.storage->used();
            if(memory.ple_workspace){
                rank.auxiliary=std::make_unique<RankAuxiliaryStream>(execution.dev[r]->device,memory.ple_workspace,overlap_short_verifier);
            }
            if(dflash_resources_ || rank.auxiliary){
                rank.gdn_replay=allocate_gdn_replay(*rank.storage,32/ranks_,
                    dflash_resources_?maximum_external_verifier_tokens:short_verifier_capacity);
                std::array<std::int64_t,gdn_layers> state_pointers;
                for(int layer=0;layer<gdn_layers;++layer)
                    state_pointers[layer]=reinterpret_cast<std::int64_t>(rank.b.gdn[layer].recurrence.data);
                CUDA_CHECK(cudaMemcpy(rank.gdn_replay.state_table.data,state_pointers.data(),
                    sizeof(state_pointers),cudaMemcpyHostToDevice));
            }
            if (vision_max_tokens_) rank.vision = allocate_vision_buffers(*rank.storage,capacity_,chunk_,vision_max_tokens_);
            rank.moe_norms=shared?shared->rank_[r].moe_norms:std::make_shared<DeviceBuffer>(memory.prepared);
            for(int layer=0;layer<40;++layer){
                auto& moe=rank.weights.layers[layer].moe;
                moe.down_l2_bounds=Tensor(static_cast<std::byte*>(rank.moe_norms->p)+layer*moe_norm_bytes,DType::FP32,{2048,256});
                if(!shared)ops::nvfp4_moe_down_l2_bounds(moe.down_codes,moe.down_scales,moe.down_multipliers,
                    moe.down_l2_bounds,execution.dev[r]->stream);
            }
            LayoutBuilder layout;const auto spec=kv_spec(ranks_,capacity_,mtp_,ram_kv_);
            const int kvheads=ranks_==1?2:1;
            const auto kv_layout=plan_paged_kv_pool(layout,spec);const auto bytes=layout.finish();
            rank.kv_storage=std::make_unique<DeviceBuffer>(bytes);
            rank.pool=std::make_unique<PagedKVPool>(DeviceSpan{rank.kv_storage->p,bytes},kv_layout);
            rank.allocation=rank.pool->reserve(spec.page_group_count);
            if(!spec.ram_enabled)rank.allocation.materialize_pages(spec.page_group_count,execution.dev[r]->stream);
            rank.allocation.bind_row(0,execution.dev[r]->stream);
            for(int layer=0;layer<10+int(mtp_);++layer){
                auto& kv=rank.kv[layer];kv.k_pages=rank.pool->plane(layer*4);kv.v_pages=rank.pool->plane(layer*4+1);
                kv.k_scale_pages=rank.pool->plane(layer*4+2);kv.v_scale_pages=rank.pool->plane(layer*4+3);
                kv.block_table=rank.allocation.block_table();kv.head_dim=256;kv.num_kv_heads=kvheads;kv.dtype=DType::I8;kv.quant_group=64;
                if(spec.ram_enabled){
                    kv.read_indices=rank.pool->read_indices().slice(1,0,1);
                    kv.read_table=rank.pool->read_tables().slice(1,0,1);
                    kv.read_capacity=ram_kv_.gpu_tokens;
                }
            }
        }
        reset();
        if(optimized_proposals_)set_proposal_vocabulary({});
    }
    ~Impl(){
        if(alignment_pending_ || memory_.ple_workspace){
            int previous;
            const bool restore=cudaGetDevice(&previous)==cudaSuccess;
            for(int r=0;r<ranks_;++r){
                if(cudaSetDevice(execution_.dev[r]->device)==cudaSuccess)
                    (void)cudaStreamSynchronize(execution_.dev[r]->stream);
            }
            if(restore)(void)cudaSetDevice(previous);
        }
    }
    void sync()const{
        for(int r=0;r<ranks_;++r)execution_.dev[r]->synchronize();
        alignment_pending_=false;
    }
    void prepare_ram_kv(int start,int tokens){
        if(!ram_kv_.gpu_tokens)return;
        const auto end=std::min(capacity_,start+tokens);
        const auto first_page=static_cast<std::uint32_t>(start/64);
        const auto end_page=static_cast<std::uint32_t>((end+63)/64);
        const auto minimum=(RamKvOptions::minimum_window(chunk_)+63)/64*64;
        const auto window=ram_kv_.resident_window(end,minimum)/64;
        // A full native round keeps one mapping until the accepted prefix and
        // shifted draft alignment retire. Remapping is a host boundary outside
        // graph capture; the graphs retain stable table and plane addresses.
        const bool refresh=start>static_cast<int>(window*64) &&
            (ram_rank_frontier_<0 || start-ram_rank_frontier_>=256);
        bool change=refresh || window!=ram_window_pages_;
        for(int r=0;r<ranks_;++r){
            const auto pages=rank_[r].allocation.page_ids();
            for(auto page=first_page;page<end_page;++page)
                change=change || page>=pages.size() || pages[page]<0;
        }
        if(!change)return;
        sync();
        if(refresh){
            const int count=(start+63)/64;
            std::vector<double> combined(count,0.);
            std::vector<float> local(count);
            for(int r=0;r<ranks_;++r){
                set(r);auto& b=rank_[r].b;const auto stream=execution_.dev[r]->stream;
                auto scores=matrix(b.ram_page_scores,count,1);
                ops::grouped_kv_page_scores(b.ram_queries,b.ram_key_images,start,scores,stream);
                CUDA_CHECK(cudaMemcpyAsync(local.data(),scores.data,count*sizeof(float),cudaMemcpyDeviceToHost,stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                for(int page=0;page<count;++page)combined[page]+=local[page]/ranks_;
            }
            std::vector<int> ranked(count);std::iota(ranked.begin(),ranked.end(),0);
            std::stable_sort(ranked.begin(),ranked.end(),[&](int a,int b){return combined[a]>combined[b];});
            // Bound historical promotions to four pages per 256 committed
            // tokens. Keep retained pages in score order after promotions;
            // core additionally protects the append span, sink and recent band.
            // This is an approximate residency policy, not native full-history QSA.
            const auto current=rank_[0].allocation.page_ids();
            std::vector<int> preferred;preferred.reserve(count);
            int promoted=0;
            for(int page:ranked)if(page>=static_cast<int>(current.size()) || current[page]<0){
                if(promoted++<4)preferred.push_back(page);
            }
            for(int page:ranked)if(page<static_cast<int>(current.size()) && current[page]>=0)preferred.push_back(page);
            for(int page:ranked)if(page>=static_cast<int>(current.size()) || current[page]<0)preferred.push_back(page);
            for(int r=0;r<ranks_;++r)rank_[r].allocation.prefer_pages(preferred);
            ram_rank_frontier_=start;
        }
        for(int r=0;r<ranks_;++r){
            set(r);auto& allocation=rank_[r].allocation;
            allocation.set_ram_resident_limit(window);
            allocation.require_pages(first_page,end_page);
            const auto extent=std::max(end_page,static_cast<std::uint32_t>(allocation.page_ids().size()));
            allocation.materialize_pages(extent,execution_.dev[r]->stream);
        }
        ram_window_pages_=window;
        sync();
    }
    void reset_request_profile(std::size_t prompt_tokens,bool greedy_without_logits){
        bound_head_request_=greedy_without_logits && ranks_==4 && rank_[0].weights.head_bound_index.has_value();
        hcx_request_=hcx_enabled_ && prompt_tokens>0 && prompt_tokens<=Config::hcx_maximum_prompt;
        long_mtp4_request_=long_mtp4_ && greedy_without_logits &&
            prompt_tokens>Config::hcx_maximum_prompt && prompt_tokens<=static_cast<std::size_t>(capacity_);
        hcx_prefill_frontier_=(long_mtp4_request_ || long_df2_)?static_cast<int>(prompt_tokens):0;
        // All complete groups in an eligible prefill fit the sparse selector.
        dense_request_=short_dense_attention_ && prompt_tokens>0 &&
            prompt_tokens<=4*ops::kGqaSelectedCompleteGroups+3;
        early_verify_request_=early_verify_ && dense_request_ && greedy_without_logits;
        tp2_aligned_draft_request_=tp2_aligned_draft_ && hcx_request_ && greedy_without_logits;
        aligned_seed_request_=false;
        aligned_logits_=false;
        proposal_history_base_=0;
        long_target_round_=0;
        long_draft_selection_ready_=false;
        if(width_host_){
            width_epoch_=0;
            std::atomic_ref<unsigned>(*width_host_).store(0,std::memory_order_relaxed);
        }
    }
    void reset(std::size_t prompt_tokens=0,bool greedy_without_logits=false){
        resident_prefix_image_=nullptr;resident_prefix_frontier_=0;
        sync();pending_=0;pending_gdn_record_=false;external_feature_tokens_=0;
        ram_rank_frontier_=-1;ram_window_pages_=0;
        vision_active_=false;
        reset_request_profile(prompt_tokens,greedy_without_logits);
        for(int r=0;r<ranks_;++r){
            set(r);auto& state=rank_[r];auto& b=state.b;const auto stream=execution_.dev[r]->stream;
            CUDA_CHECK(cudaMemsetAsync(state.storage->base(),0,state.reset_bytes,stream));
            if(ram_kv_.gpu_tokens){
                state.allocation.trim_pages(0);
                state.allocation.prefer_pages({});
                state.allocation.require_pages(0,0);
                state.allocation.publish_mapping(stream);
                std::array<std::int64_t,10> images;
                for(int layer=0;layer<10;++layer)images[layer]=reinterpret_cast<std::int64_t>(b.index[layer].keys.data);
                CUDA_CHECK(cudaMemcpyAsync(b.ram_key_images.data,images.data(),sizeof(images),cudaMemcpyHostToDevice,stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            if(b.argmax_packets.data)CUDA_CHECK(cudaMemsetAsync(b.argmax_packets.data,0xff,b.argmax_packets.bytes(),stream));
            if(b.hc_packets.data)CUDA_CHECK(cudaMemsetAsync(b.hc_packets.data,0xff,b.hc_packets.bytes(),stream));
            if(hcx_enabled_){
                if(ranks_==2)ops::reset_gated_residual_w16_tp2_packets(state.hcx_tp2,stream);
                else{
                    ops::reset_gated_residual_w16_packets(state.hcx,stream);
                    if(state.prefill_packets)for(auto& scratch:state.hcx_extra)
                        ops::reset_gated_residual_w16_packets(scratch,stream);
                }
            }
            const std::array<int,2> eos{248044,248044};
            CUDA_CHECK(cudaMemcpyAsync(b.history.data,eos.data(),8,cudaMemcpyHostToDevice,stream));
            std::array<std::int64_t,128> pointers;
            for(int shard=0;shard<128;++shard)pointers[shard]=reinterpret_cast<std::int64_t>(state.weights.ple.shards[shard]);
            CUDA_CHECK(cudaMemcpyAsync(b.pointers.data,pointers.data(),sizeof(pointers),cudaMemcpyHostToDevice,stream));
            std::vector<std::uint16_t> unit_gates(4*chunk_,fast_decode_?0x3c00:0x3f80);
            CUDA_CHECK(cudaMemcpyAsync(b.unit_gates.data,unit_gates.data(),unit_gates.size()*2,cudaMemcpyHostToDevice,stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        frontier_=0;mtp_frontier_=0;draft_checkpoint_=-1;last_main_width_=0;
        active_gdn_slot_=0;next_gdn_base_=1;
        if(ranks_>1){
            const int shard=Config::vocabulary/ranks_;
            if(vocabulary_map_.empty()){
                vocabulary_map_.resize(Config::vocabulary);
                for(int rank=0;rank<ranks_;++rank)for(int row=0;row<shard;++row)
                    vocabulary_map_[rank*shard+row]=Config::head_token(rank,row,ranks_,early_verify_);
            }
            std::vector<int> gather_map(Config::vocabulary*verifier_width_);
            for(int t=0;t<verifier_width_;++t)for(int row=0;row<Config::vocabulary;++row)
                gather_map[t*Config::vocabulary+row]=t*Config::vocabulary+vocabulary_map_[row];
            set(0);CUDA_CHECK(cudaMemcpyAsync(rank_[0].b.vocabulary_map.data,gather_map.data(),gather_map.size()*4,
                cudaMemcpyHostToDevice,execution_.dev[0]->stream));
            for(int rank=1;rank<ranks_;++rank){
                set(rank);
                const int offset=rank*shard;
                CUDA_CHECK(cudaMemcpyAsync(static_cast<int*>(rank_[rank].b.vocabulary_map.data)+offset,
                    vocabulary_map_.data()+offset,shard*sizeof(int),cudaMemcpyHostToDevice,execution_.dev[rank]->stream));
            }
            sync();
        }
        if(optimized_proposals_ && !proposal_map_.empty())upload_proposal_vocabulary();
    }
    void set_vision(const PreparedPrompt& prompt,std::size_t cached_tokens=0) {
        if (!prompt.has_media()){vision_active_=false;return;}
        const auto length = prompt.ids.size();
        if (!vision_max_tokens_ || (!cached_tokens && vision_active_) || frontier_!=cached_tokens || pending_ || !length ||
            length > static_cast<std::size_t>(capacity_) || prompt.positions.size() != 3 * length) {
            throw std::invalid_argument("Qwen4 Vision requires a cold decoder and matching prompt positions");
        }
        const std::array<int,2> extent{static_cast<int>(length),prompt.rope_delta};
        std::vector<int> prompt_axes(3 * length);
        std::vector<int> media_rows(length, -1);
        for (std::size_t t = 0; t < length; ++t) {
            for (int axis = 0; axis < 3; ++axis) prompt_axes[t * 3 + axis] = prompt.positions[axis * length + t];
        }
        std::vector<int> item_tokens;
        item_tokens.reserve(prompt.vision_items.size());
        int merged = 0;
        std::size_t previous_end = 0;
        for (const auto& item : prompt.vision_items) {
            const auto [t,h,w] = item.grid;
            if(t<=0 || h<=0 || w<=0 || h%VisionConfig::merge || w%VisionConfig::merge ||
               item.token_spans.size()!=static_cast<std::size_t>(t))
                throw std::invalid_argument("Qwen4 Vision requires a merge-aligned grid and one span per temporal group");
            const auto per_group = static_cast<std::int64_t>(h/VisionConfig::merge) * (w/VisionConfig::merge);
            if (per_group > (vision_max_tokens_-merged)/t)
                throw std::invalid_argument("Qwen4 Vision prompt exceeds its embedding capacity");
            const int before = merged;
            for (const auto& span : item.token_spans) {
                if (span.begin < previous_end || span.begin > length || span.count > length-span.begin ||
                    span.count != static_cast<std::size_t>(per_group)) {
                    throw std::invalid_argument("Qwen4 Vision token spans do not match its grid");
                }
                for (std::size_t i=0;i<span.count;++i) media_rows[span.begin+i]=merged++;
                previous_end=span.begin+span.count;
            }
            if(merged-before>vision_max_item_tokens_)
                throw std::invalid_argument("Qwen4 Vision item exceeds its tower workspace budget");
            item_tokens.push_back(merged-before);
        }
        set(0);
        auto& primary=rank_[0];
        const auto primary_stream=execution_.dev[0]->stream;
        int first=0;
        for (std::size_t i=0;i<prompt.vision_items.size();++i) {
            const auto& item=prompt.vision_items[i];
            auto output=columns(primary.vision.embeddings,first,item_tokens[i]);
            const auto& last=item.token_spans.back();
            const bool retained=cached_tokens && last.begin+last.count<=cached_tokens;
            if(retained){
                // Program verified content, grid, spans and all prefix positions.
                // Restored KV covers these rows. Only the suffix reads embeddings.
            }else if(cpu_vision_){
                if(item.host_embeddings.size()*sizeof(std::uint16_t)!=output.bytes())
                    throw std::invalid_argument("Qwen4 CPU Vision embeddings do not match the image grid");
                CUDA_CHECK(cudaMemcpyAsync(output.data,item.host_embeddings.data(),output.bytes(),cudaMemcpyHostToDevice,primary_stream));
            }else if(auto rows=gpu_images_.lookup(item)){
                if(rows->size()*sizeof(std::uint16_t)!=output.bytes())
                    throw std::logic_error("Qwen4 cached Vision rows do not match the image grid");
                CUDA_CHECK(cudaMemcpyAsync(output.data,rows->data(),output.bytes(),cudaMemcpyHostToDevice,primary_stream));
                execution_.dev[0]->synchronize();
            }else{
                encode_vision(*primary.weights.vision,item.patches,item.grid,*primary.workspace,output,primary_stream);
                std::vector<std::uint16_t> encoded(output.bytes()/sizeof(std::uint16_t));
                CUDA_CHECK(cudaMemcpyAsync(encoded.data(),output.data,output.bytes(),cudaMemcpyDeviceToHost,primary_stream));
                execution_.dev[0]->synchronize();
                gpu_images_.save(item,std::move(encoded));
            }
            first+=item_tokens[i];
        }
        execution_.dev[0]->synchronize();
        const auto embeddings=columns(primary.vision.embeddings,0,merged);
        for(int r=0;r<ranks_;++r){
            set(r);auto& vision=rank_[r].vision;const auto stream=execution_.dev[r]->stream;
            const auto upload=[stream](const Tensor& dst,const void* src,std::size_t bytes){
                CUDA_CHECK(cudaMemcpyAsync(dst.data,src,bytes,cudaMemcpyHostToDevice,stream));
            };
            upload(vision.prompt_axes,prompt_axes.data(),prompt_axes.size()*sizeof(int));
            upload(vision.media_rows,media_rows.data(),media_rows.size()*sizeof(int));
            upload(vision.prompt_extent,extent.data(),sizeof(extent));
            if(r)CUDA_CHECK(cudaMemcpyPeerAsync(vision.embeddings.data,execution_.dev[r]->device,
                embeddings.data,execution_.dev[0]->device,embeddings.bytes(),stream));
        }
        sync();
        vision_active_=true;
    }
    bool prefix_prefill_compatible(std::size_t a,std::size_t b)const noexcept{
        return (!hcx_enabled_ || (a<=Config::hcx_maximum_prompt)==(b<=Config::hcx_maximum_prompt)) &&
            (!short_dense_attention_ ||
             (a<=4*ops::kGqaSelectedCompleteGroups+3)==(b<=4*ops::kGqaSelectedCompleteGroups+3));
    }
    // Position-addressed QSA KV, compressed keys and the dense KV mirror
    // remain resident. Every other input to prefill/continuation is below.
    template<class Visit>
    void prefix_gdn_state(int rank,int gdn_slot,Visit&& visit)const{
        const auto& b=rank_[rank].b;
        for(const auto& layer:b.gdn){
            const int heads=layer.recurrence.ne[2];
            visit(Tensor(static_cast<std::byte*>(layer.recurrence.data)+gdn_slot*layer.recurrence.nb[3],
                DType::FP32,{128,128,heads}));
            visit(matrix(layer.convolution,b.conv.ne[0],3*layer.convolution.ne[2]).slice(1,gdn_slot*3,3));
        }
    }
    template<class Visit>
    void prefix_tail_state(int rank,int last_column,Visit&& visit)const{
        const auto& b=rank_[rank].b;
        visit(b.history);
        visit(b.ple_history);
        visit(b.index_histories);
        visit(columns(matrix(b.target_hidden,8192,b.target_hidden.ne[1]),last_column,1));
        if(mtp_)visit(b.draft_hidden);
    }
    template<class Visit>
    void prefix_state(int rank,int gdn_slot,int last_column,Visit&& visit)const{
        prefix_gdn_state(rank,gdn_slot,visit);
        prefix_tail_state(rank,last_column,visit);
    }
    struct PrefixGdnLayout{std::size_t recurrence,convolution,device_pitch,host_pitch;};
    PrefixGdnLayout prefix_gdn_layout(int rank)const{
        const auto& layers=rank_[rank].b.gdn;
        const auto recurrence=static_cast<std::size_t>(layers[0].recurrence.nb[3]);
        const auto convolution=static_cast<std::size_t>(layers[0].convolution.nb[2]);
        // The private arena allocates the same recurrence/convolution pair
        // for every layer. A checkpoint interleaves its two occupied slices.
        const auto pitch=static_cast<std::byte*>(layers[1].recurrence.data)-
                         static_cast<std::byte*>(layers[0].recurrence.data);
        return {recurrence,convolution,static_cast<std::size_t>(pitch),recurrence+convolution};
    }
    template<bool Save>
    void transfer_prefix_gdn(int rank,int slot,std::conditional_t<Save,std::byte*,const std::byte*> host){
        const auto layout=prefix_gdn_layout(rank);
        const auto& first=rank_[rank].b.gdn[0];
        auto* recurrence=static_cast<std::byte*>(first.recurrence.data)+slot*layout.recurrence;
        auto* convolution=static_cast<std::byte*>(first.convolution.data)+slot*layout.convolution;
        const auto stream=execution_.dev[rank]->stream;
        if constexpr(Save){
            CUDA_CHECK(cudaMemcpy2DAsync(host,layout.host_pitch,recurrence,layout.device_pitch,
                layout.recurrence,gdn_layers,cudaMemcpyDeviceToHost,stream));
            CUDA_CHECK(cudaMemcpy2DAsync(host+layout.recurrence,layout.host_pitch,convolution,layout.device_pitch,
                layout.convolution,gdn_layers,cudaMemcpyDeviceToHost,stream));
        }else{
            CUDA_CHECK(cudaMemcpy2DAsync(recurrence,layout.device_pitch,host,layout.host_pitch,
                layout.recurrence,gdn_layers,cudaMemcpyHostToDevice,stream));
            CUDA_CHECK(cudaMemcpy2DAsync(convolution,layout.device_pitch,host+layout.recurrence,layout.host_pitch,
                layout.convolution,gdn_layers,cudaMemcpyHostToDevice,stream));
        }
    }
    // Decode's two alternating verifier banks start at slot 1. Slot 0
    // retains the latest exact prefill GDN state until wide prefill/reset
    // or a different checkpoint restoration replaces it.
    void retain_prefix_gdn(const std::byte* image){
        if(active_gdn_slot_!=0){
            for(int r=0;r<ranks_;++r){
                set(r);
                std::array<Tensor,2*gdn_layers> destination;
                std::size_t index=0;
                prefix_gdn_state(r,0,[&](const Tensor& state){destination[index++]=state;});
                index=0;
                prefix_gdn_state(r,active_gdn_slot_,[&](const Tensor& state){
                    copy(state,destination[index++],execution_.dev[r]->stream);
                });
            }
            sync();
        }
        resident_prefix_image_=image;
        resident_prefix_frontier_=frontier_;
    }
    // A complete GPU lane reserves the entire pool at startup. Archive
    // physical pages, including their original quantization scales, and
    // the position-addressed selector and dense mirrors on the same path.
    template<class Visit>
    void prefix_range(int begin,int end,Visit visit){
        if(begin<0 || begin>=end || end>capacity_ || ram_kv_.gpu_tokens)
            throw std::logic_error("invalid prefix page range");
        for(int r=0;r<ranks_;++r){
            const auto& rank=rank_[r];
            const auto ids=rank.allocation.page_ids();
            for(int i=0;i<10+int(mtp_);++i){
                for(int p=0;p<4;++p){
                    const auto& plane=rank.pool->plane(i*4+p);
                    const int last=(end+63)/64;
                    for(int first=begin/64;first<last;){
                        int next=first+1;
                        while(next<last && ids[next]==ids[first]+next-first)++next;
                        visit(r,static_cast<std::byte*>(plane.data)+ids[first]*plane.nb[3],(next-first)*plane.nb[3]);
                        first=next;
                    }
                }
                const auto& index=rank.b.index[i];
                if(end/4>begin/4)visit(r,static_cast<std::byte*>(index.keys.data)+(begin/4)*index.keys.nb[1],
                    (end/4-begin/4)*index.keys.nb[1]);
                const auto& dense=index.dense_kv;
                if(dense_request_ && dense.data && begin<dense.ne[1]){
                    const auto bytes=(std::min<int>(end,dense.ne[1])-begin)*dense.nb[1];
                    for(int j=0;j<2;++j)visit(r,static_cast<std::byte*>(dense.data)+j*dense.nb[2]+begin*dense.nb[1],bytes);
                }
            }
        }
    }
    template<bool Save>
    void transfer_range(int begin,int end,std::conditional_t<Save,std::span<std::byte>,std::span<const std::byte>> image){
        int current=-1;
        prefix_range(begin,end,[&](int r,std::byte* device,std::size_t bytes){
            if(bytes>image.size())throw std::logic_error("truncated prefix tree edge");
            if(current!=r){set(r);current=r;}
            const auto stream=execution_.dev[r]->stream;
            if constexpr(Save)CUDA_CHECK(cudaMemcpyAsync(image.data(),device,bytes,cudaMemcpyDeviceToHost,stream));
            else CUDA_CHECK(cudaMemcpyAsync(device,image.data(),bytes,cudaMemcpyHostToDevice,stream));
            image=image.subspan(bytes);
        });
        sync();
        if(!image.empty())throw std::logic_error("unexpected prefix tree edge size");
    }
    std::size_t prefix_logits_bytes()const{
        return static_cast<std::size_t>(Config::vocabulary)*sizeof(std::uint16_t);
    }
    std::size_t prefix_checkpoint_bytes()const{
        std::size_t bytes=prefix_logits_bytes()*(mtp_?2:1);
        for(int r=0;r<ranks_;++r)
            prefix_state(r,0,0,[&](const Tensor& state){bytes+=state.bytes();});
        return bytes;
    }
    template<bool Save>
    void transfer_prefix_logits(std::conditional_t<Save,std::span<std::byte>,std::span<const std::byte>> image,
                                std::size_t begin){
        if(image.size()<begin+prefix_logits_bytes())throw std::logic_error("Qwen4 prefix logit image is too small");
        const int rows=Config::vocabulary/ranks_;
        for(int r=0;r<ranks_;++r){
            set(r);auto view=matrix(rank_[r].b.logits,rows,1);
            auto* host=image.data()+begin+r*view.bytes();
            if constexpr(Save){
                if(logits_[r].data!=view.data || logits_[r].ne[0]!=rows || logits_[r].ne[1]!=1)
                    throw std::logic_error("Qwen4 prefix checkpoint requires one full vocabulary column");
                CUDA_CHECK(cudaMemcpyAsync(host,view.data,view.bytes(),cudaMemcpyDeviceToHost,execution_.dev[r]->stream));
            }else{
                CUDA_CHECK(cudaMemcpyAsync(view.data,host,view.bytes(),cudaMemcpyHostToDevice,execution_.dev[r]->stream));
                logits_[r]=view;
            }
        }
        sync();
    }
    void save_prefix_target_logits(std::span<std::byte> image){
        transfer_prefix_logits<true>(image,0);
    }
    void save_prefix_checkpoint(std::span<std::byte> image){
        if(image.size()!=prefix_checkpoint_bytes() || !frontier_ || pending_ || last_main_width_<1 ||
           (mtp_ && mtp_frontier_!=frontier_))
            throw std::logic_error("Qwen4 prefix checkpoint requires a completed prompt block");
        if(mtp_)transfer_prefix_logits<true>(image,prefix_logits_bytes());
        const auto begin=prefix_logits_bytes()*(mtp_?2:1);
        auto* staging=image.data();
        std::size_t offset=begin;
        for(int r=0;r<ranks_;++r){
            set(r);
            transfer_prefix_gdn<true>(r,active_gdn_slot_,staging+offset);
            offset+=gdn_layers*prefix_gdn_layout(r).host_pitch;
            prefix_tail_state(r,last_main_width_-1,[&](const Tensor& state){
                CUDA_CHECK(cudaMemcpyAsync(staging+offset,state.data,state.bytes(),
                    cudaMemcpyDeviceToHost,execution_.dev[r]->stream));
                offset+=state.bytes();
            });
        }
        sync();
        retain_prefix_gdn(image.data());
    }
    void restore_prefix_checkpoint(int frontier,std::span<const std::byte> image,
                                   std::span<const std::int32_t> prompt,bool greedy_without_logits){
        if(frontier<1 || frontier>static_cast<int>(prompt.size()) || image.size()!=prefix_checkpoint_bytes())
            throw std::logic_error("invalid Qwen4 prefix checkpoint");
        sync();
        const bool resident=resident_prefix_image_==image.data() && resident_prefix_frontier_==frontier;
        pending_=0;pending_gdn_record_=false;frontier_=0;mtp_frontier_=0;
        draft_checkpoint_=-1;last_main_width_=1;active_gdn_slot_=0;next_gdn_base_=1;
        reset_request_profile(prompt.size(),greedy_without_logits);
        if(optimized_proposals_)set_proposal_vocabulary(prompt);
        std::size_t offset=prefix_logits_bytes()*(mtp_?2:1);
        for(int r=0;r<ranks_;++r){
            set(r);
            auto& b=rank_[r].b;
            const auto stream=execution_.dev[r]->stream;
            if(b.verifier_epoch.data)
                CUDA_CHECK(cudaMemsetAsync(b.verifier_epoch.data,0,b.verifier_epoch.bytes(),stream));
            const auto restore=[&](const Tensor& state){
                CUDA_CHECK(cudaMemcpyAsync(state.data,image.data()+offset,state.bytes(),cudaMemcpyHostToDevice,stream));
                offset+=state.bytes();
            };
            const auto gdn_bytes=gdn_layers*prefix_gdn_layout(r).host_pitch;
            if(!resident){
                transfer_prefix_gdn<false>(r,0,image.data()+offset);
            }
            offset+=gdn_bytes;
            prefix_tail_state(r,0,restore);
            hidden_[r]=columns(matrix(b.target_hidden,8192,b.target_hidden.ne[1]),0,1);
        }
        frontier_=frontier;
        if(mtp_)mtp_frontier_=frontier;
        transfer_prefix_logits<false>(image,0);
        resident_prefix_image_=image.data();resident_prefix_frontier_=frontier;
    }
    void restore_prefix_draft(std::span<const std::byte> image){
        if(!mtp_)return;
        transfer_prefix_logits<false>(image,prefix_logits_bytes());
        if(hcx_prefill_frontier_==frontier_){
            hcx_request_=true;
            hcx_prefill_frontier_=0;
        }
    }
    void upload_proposal_vocabulary(){
        for(int r=0;r<ranks_;++r){
            set(r);const auto stream=execution_.dev[r]->stream;
            CUDA_CHECK(cudaMemcpyAsync(rank_[r].b.proposal_rows.data,proposal_rows_[r].data(),proposal_width_*4,cudaMemcpyHostToDevice,stream));
            const int offset=r*proposal_width_;
            const auto count=r==0?proposal_map_.size():std::size_t(proposal_width_);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<int*>(rank_[r].b.proposal_map.data)+offset,proposal_map_.data()+offset,
                count*sizeof(int),cudaMemcpyHostToDevice,stream));
        }
        sync();
    }
    void set_proposal_vocabulary(std::span<const std::int32_t> prompt){
        if(!optimized_proposals_)return;
        if(!mtp_ || frontier_ || pending_)throw std::logic_error("draft vocabulary changes require an empty Qwen4 request frontier");
        std::vector<std::uint32_t> frequency(Config::vocabulary,0);
        for(int id:prompt){if(id<0 || id>=Config::vocabulary)throw std::invalid_argument("draft vocabulary token outside checkpoint");++frequency[id];}
        std::array<std::vector<int>,4> selected;
        const int shard=Config::vocabulary/ranks_;
        int width=32;
        for(int r=0;r<ranks_;++r){
            auto& ids=selected[r];
            for(int row=0;row<shard;++row){const int id=Config::head_token(r,row,ranks_,early_verify_);
                if(id<common_proposal_tokens || (id>=248044 && id<=248076) || frequency[id])ids.push_back(id);
            }
            if(ids.empty())ids.push_back(Config::head_token(r,0,ranks_,early_verify_));
            std::sort(ids.begin(),ids.end(),[&](int a,int b){
                const auto priority=[&](int id){return id<common_proposal_tokens || (id>=248044 && id<=248076);};
                if(priority(a)!=priority(b))return priority(a)>priority(b);
                if(frequency[a]!=frequency[b])return frequency[a]>frequency[b];return a<b;
            });
            if(ids.size()>maximum_proposal_rows)ids.resize(maximum_proposal_rows);
            std::sort(ids.begin(),ids.end());width=std::max(width,int((ids.size()+31)/32*32));
        }
        sync();if(width!=proposal_width_)graphs_.clear();proposal_width_=width;
        proposal_map_.assign(width*ranks_,0);
        for(int r=0;r<ranks_;++r){
            proposal_rows_[r].assign(width,-1);
            proposal_valid_rows_[r]=static_cast<int>(selected[r].size());
            for(int i=0;i<int(selected[r].size());++i){proposal_rows_[r][i]=Config::head_row(selected[r][i],ranks_,early_verify_);proposal_map_[r*width+i]=selected[r][i];}
        }
        upload_proposal_vocabulary();
        if(!early_verify_request_ && !long_mtp4_request_ && !tp2_aligned_draft_request_)return;
        aligned_seed_request_=select_alignment_vocabulary(frequency);
        if(!aligned_seed_request_)return;
        if(early_verify_request_ || tp2_aligned_draft_request_){
            initialize_causal_proposals(prompt,frequency);
            return;
        }
        const int prompt_size=static_cast<int>(prompt.size());
        proposal_history_base_=std::max(0,prompt_size-long_causal_prompt_tail);
        const auto tail=prompt.subspan(proposal_history_base_);
        std::fill(frequency.begin(),frequency.end(),0);
        for(int token:tail)++frequency[token];
        initialize_causal_proposals(tail,frequency);
    }
    bool select_alignment_vocabulary(const std::vector<std::uint32_t>& frequency){
        static_assert(Config::aligned_proposal_tokens/4+4*ops::kGqaSelectedCompleteGroups+3+33 < maximum_proposal_rows);
        const int shard=Config::vocabulary/ranks_;
        std::array<std::vector<int>,4> rows;
        int width=0;
        for(int rank=0;rank<ranks_;++rank){
            for(int row=0;row<shard;++row){
                const int token=vocabulary_map_[rank*shard+row];
                if(token<Config::aligned_proposal_tokens || (token>=248044 && token<=248076) || frequency[token])
                    rows[rank].push_back(row);
            }
            width=std::max(width,int((rows[rank].size()+31)/32*32));
        }
        if(width>rank_[0].b.alignment_rows.ne[0])return false;
        if(width!=alignment_width_)graphs_.clear();
        alignment_width_=width;
        alignment_map_.assign(width*ranks_,0);
        for(int rank=0;rank<ranks_;++rank){
            alignment_valid_rows_[rank]=static_cast<int>(rows[rank].size());
            for(std::size_t i=0;i<rows[rank].size();++i)
                alignment_map_[rank*width+i]=vocabulary_map_[rank*shard+rows[rank][i]];
            rows[rank].resize(width,-1);
            set(rank);
            CUDA_CHECK(cudaMemcpyAsync(rank_[rank].b.alignment_rows.data,rows[rank].data(),width*sizeof(int),
                cudaMemcpyHostToDevice,execution_.dev[rank]->stream));
            if(rank>0){
                const int offset=rank*width;
                CUDA_CHECK(cudaMemcpyAsync(static_cast<int*>(rank_[rank].b.alignment_map.data)+offset,
                    alignment_map_.data()+offset,width*sizeof(int),cudaMemcpyHostToDevice,execution_.dev[rank]->stream));
            }
        }
        set(0);
        CUDA_CHECK(cudaMemcpyAsync(rank_[0].b.alignment_map.data,alignment_map_.data(),alignment_map_.size()*sizeof(int),
            cudaMemcpyHostToDevice,execution_.dev[0]->stream));
        sync();
        return true;
    }
    void initialize_causal_proposals(std::span<const std::int32_t> prompt,
                                     const std::vector<std::uint32_t>& frequency){
        std::array<std::array<int,2>,4> valid_rows;
        for(int rank=0;rank<ranks_;++rank){
            set(rank);
            const auto& b=rank_[rank].b;
            const auto stream=execution_.dev[rank]->stream;
            CUDA_CHECK(cudaMemcpyAsync(b.proposal_token_history.data,prompt.data(),prompt.size_bytes(),
                cudaMemcpyHostToDevice,stream));
            CUDA_CHECK(cudaMemcpyAsync(b.proposal_token_frequency.data,frequency.data(),b.proposal_token_frequency.bytes(),
                cudaMemcpyHostToDevice,stream));
            valid_rows[rank]={proposal_valid_rows_[rank],alignment_valid_rows_[rank]};
            CUDA_CHECK(cudaMemcpyAsync(b.proposal_rerank_rows.data,valid_rows[rank].data(),
                b.proposal_rerank_rows.bytes(),cudaMemcpyHostToDevice,stream));
        }
        sync();
    }
    CausalProposalProfile causal_profile(int start)const{
        if(!aligned_seed_request_)return CausalProposalProfile::None;
        if((early_verify_request_ || tp2_aligned_draft_request_) && start<ops::kGqaShortDensePositionLimit)
            return CausalProposalProfile::Short;
        if(long_mtp4_request_ && hcx_request_ && start>=proposal_history_base_ &&
           start-proposal_history_base_<ops::kCausalProposalMaxHistory)
            return CausalProposalProfile::Long;
        return CausalProposalProfile::None;
    }
    bool can_retain_long_attention(int start)const{
        return start>=long_retention_min_position && !observer_ &&
            (bound_head_request_ ? long_mtp4_request_ && hcx_request_ :
                causal_profile(start)==CausalProposalProfile::Long);
    }
    Tensor causal_history(const Buffers& b,CausalProposalProfile profile)const{
        const int capacity=profile==CausalProposalProfile::Long?
            ops::kCausalProposalMaxHistory:ops::kGqaShortDensePositionLimit;
        return Tensor(b.proposal_token_history.data,DType::I32,{capacity});
    }
    void set(int rank)const{CUDA_CHECK(cudaSetDevice(execution_.dev[rank]->device));}
    bool short_fp16_attention(int tokens) const {
        const bool tp2_w8=ranks_==2 && rank_[0].weights.head.qtype==QType::W8G128_F16S;
        return fast_decode_ && (ranks_==4 || tp2_w8) && tokens<=verifier_width_;
    }
    bool fully_dense_short_qsa(int tokens,int start) const {
        return short_fp16_attention(tokens) && dense_request_ &&
            start+tokens<=ops::kGqaShortDensePositionLimit;
    }
    void stage_positions(Rank& rank,Tensor& positions,cudaStream_t stream,int offset=0){
        auto& b=rank.b;
        if (vision_active_) {
            Tensor rotary,grouped;
            DeviceSpan image;
            const int tokens=positions.ne[0];
            if(short_fp16_attention(tokens))image=b.short_attention_rope;
            else{
                rotary=matrix(rank.vision.rope_positions,tokens,3);
                grouped=matrix(rank.vision.group_rope_positions,tokens,3);
            }
            ops::stage_multimodal_indexed_attention_positions(
                b.start,offset,rank.vision.prompt_axes,rank.vision.prompt_extent,Config::theta,
                positions,rotary,grouped,image,stream);
            return;
        }
        if (short_fp16_attention(positions.ne[0])) {
            ops::stage_short_indexed_attention_positions(b.start,offset,Config::theta,positions,
                                                         b.short_attention_rope,stream);
            return;
        }
        ops::fill_i32_positions(positions,offset,stream);
        ops::offset_i32_positions(positions,b.start,positions,stream);
    }
    void enqueue(std::span<const std::int32_t> ids,int start,int kind,const std::function<void()>& body,
                 Ingress* alignment_input=nullptr,bool replay_gdn=false,bool reuse_ingress=false,
                 ProposalGraphProfile proposal_profile={},bool packed_batch=false){
        auto* input=alignment_input?alignment_input:ingress_;
        if(!reuse_ingress){
            input->start=start;
            input->proposal_frontier=start-proposal_history_base_;
            input->gdn_initial=active_gdn_slot_;input->gdn_base=next_gdn_base_;
            std::copy(ids.begin(),ids.end(),input->ids);
        }
        // One immutable input image precedes every captured/eager schedule.
        // Main, all autoregressive draft steps and commit graphs read its
        // stable device addresses instead of reissuing H2D scalar transfers.
        // Independent graphs submit their inputs with the graph on each
        // device's host worker. Event-ordered/eager schedules stage here.
        const auto ingress_bytes=reuse_ingress?0:(ingress_header_words+ids.size())*sizeof(std::int32_t);
        const bool wide=!vision_active_ && !hcx_request_ && fast_decode_ && packet_graphs_ && start==0 &&
            ids.size()>=512 && (kind==0 || kind==2);
        const bool independent=packet_graphs_ || (tp2_packet_graphs_ && !vision_active_);
        const bool parallel=cuda_graph_ && independent && !observer_ && (ids.size()<=static_cast<std::size_t>(verifier_width_) || wide);
        if(!parallel && ingress_bytes)for(int r=0;r<ranks_;++r){
            set(r);CUDA_CHECK(cudaMemcpyAsync(rank_[r].b.ingress.data,input,
                ingress_bytes,cudaMemcpyHostToDevice,execution_.dev[r]->stream));
        }
        if(!cuda_graph_ || observer_ || (ids.size()>static_cast<std::size_t>(verifier_width_) && !wide)){body();return;}
        const int actual_groups=std::max(1,(start+int(ids.size()))/4);
        if(wide){
            auto& slot=wide_graphs_[kind==2?1:0];
            if(slot.tokens!=int(ids.size()) || slot.dense!=dense_request_){
                sync();slot.graph.reset();slot.tokens=ids.size();slot.dense=dense_request_;
            }
            if(!slot.graph){
                if(!graph_memory_baseline_ready_){sync();graph_memory_baseline_=free_device_bytes();graph_memory_baseline_ready_=true;}
                slot.graph=std::make_unique<Graph>();const int previous_groups=graph_groups_;
                graph_groups_=actual_groups;graph_body_=true;
                try{
                    std::array<DecodeGraphDeviceCapture,4> devices;
                    for(int r=0;r<4;++r)devices[r]={execution_.dev[r]->device,execution_.dev[r]->stream,&slot.graph->local_definition[r]};
                    capture_device_graphs(devices,body);
                }catch(...){graph_body_=false;graph_groups_=previous_groups;slot.graph.reset();throw;}
                graph_body_=false;graph_groups_=previous_groups;
                for(int r=0;r<4;++r){set(r);slot.graph->local_executable[r].instantiate(slot.graph->local_definition[r]);
                    slot.graph->local_executable[r].upload(execution_.dev[r]->stream);}
                sync();const auto free=free_device_bytes();
                for(int r=0;r<4;++r)graph_residency_[r]=graph_memory_baseline_[r]>free[r]?graph_memory_baseline_[r]-free[r]:0;
            }
            std::array<DecodeGraphDeviceLaunch,4> launches;
            for(int r=0;r<4;++r)launches[r]={&slot.graph->local_executable[r],execution_.dev[r]->stream,
                rank_[r].b.ingress.data,input,ingress_bytes};
            graph_launcher_->launch(launches);return;
        }
        // Align the envelope with the committed target frontier and its full
        // lookahead. MTP alignment can read the final prompt token immediately
        // before a group boundary; sizing only that read would discard warmed
        // verifier graphs just before the next round crosses the boundary.
        const int lookahead=(mtp_ || dflash_resources_)?verifier_width_:1;
        const int envelope_end=std::min(capacity_,std::max(start+int(ids.size()),frontier_+lookahead));
        const int envelope_groups=std::max(1,(envelope_end+3)/4);
        constexpr int long_group_step=1024;
        const int bucket=fast_decode_ && ranks_==4 && envelope_groups>ops::kGqaShortScoreMaximumGroups ?
            (envelope_groups+long_group_step-1)/long_group_step*long_group_step :
            int(std::bit_ceil(static_cast<unsigned>(envelope_groups)));
        const int groups=std::min((capacity_+3)/4,bucket);
        // A growing history retires the older envelope's graphs. Main/draft
        // schedules and the seven commit frontiers each have at most six
        // widths, independent of context.
        if(!packed_batch && graph_groups_!=groups){sync();graphs_.clear();graph_groups_=groups;}
        const int dense_rows=dense_request_ ?
            std::clamp(ops::kGqaShortDensePositionLimit-start,0,verifier_width_) : 0;
        // Retain the native H8 arithmetic while its selector contains the
        // complete causal history. Eligible prompts end before this boundary,
        // so even a short prefill tail retains the native prefill profile.
        // Capture a crossing verifier with its own query partition.
        constexpr int complete_prefix=4*ops::kGqaSelectedCompleteGroups+3;
        const int native_dense_rows=ranks_==2 && dense_request_ ?
            std::clamp(complete_prefix-start,0,verifier_width_) : 0;
        const auto key=std::tuple{kind,int(ids.size()),groups,dense_rows,native_dense_rows,replay_gdn,hcx_request_,vision_active_,proposal_profile};
        auto& graph=packed_batch?packed_graphs_[dense_rows!=0]:graphs_[key];
        if(!graph){
            if(!graph_memory_baseline_ready_){
                sync();graph_memory_baseline_=free_device_bytes();graph_memory_baseline_ready_=true;
            }
            graph=std::make_unique<Graph>();set(0);graph_body_=true;
            try{
                if(parallel){
                    std::array<DecodeGraphDeviceCapture,4> devices;
                    for(int r=0;r<ranks_;++r)devices[r]={execution_.dev[r]->device,execution_.dev[r]->stream,&graph->local_definition[r]};
                    capture_device_graphs(std::span(devices).first(ranks_),body);
                }else{
                    std::array<DecodeGraphPeerCapture,3> peers;
                    for(int r=1;r<ranks_;++r)peers[r-1]={bridges_[r-1].get(),execution_.dev[r]->stream};
                    graph->definition.capture(execution_.dev[0]->stream,body,std::span(peers).first(ranks_-1));
                }
            }catch(...){graph_body_=false;if(packed_batch)graph.reset();else graphs_.erase(key);throw;}
            graph_body_=false;
            if(parallel){
                for(int r=0;r<ranks_;++r){set(r);graph->local_executable[r].instantiate(graph->local_definition[r]);graph->local_executable[r].upload(execution_.dev[r]->stream);}
            }else{graph->executable.instantiate(graph->definition);graph->executable.upload(execution_.dev[0]->stream);}
            sync();const auto free=free_device_bytes();
            for(int r=0;r<ranks_;++r)graph_residency_[r]=graph_memory_baseline_[r]>free[r]?graph_memory_baseline_[r]-free[r]:0;
        }
        if(parallel){
            std::array<DecodeGraphDeviceLaunch,4> launches;
            for(int r=0;r<ranks_;++r)launches[r]={&graph->local_executable[r],execution_.dev[r]->stream,
                rank_[r].b.ingress.data,input,ingress_bytes};
            if(alignment_input)alignment_pending_=true;
            graph_launcher_->launch(std::span(launches).first(ranks_));
        }else{
            for(int r=1;r<ranks_;++r)bridges_[r-1]->gate_launch(execution_.dev[r]->stream,execution_.dev[0]->stream);
            set(0);graph->executable.launch(execution_.dev[0]->stream);
            for(int r=1;r<ranks_;++r)bridges_[r-1]->gate_followup(execution_.dev[r]->stream,execution_.dev[0]->stream);
        }
    }
    std::array<std::size_t,4> free_device_bytes()const{
        std::array<std::size_t,4> free{};
        for(int r=0;r<ranks_;++r){set(r);std::size_t total=0;CUDA_CHECK(cudaMemGetInfo(&free[r],&total));}
        set(0);return free;
    }
    void gather(Tensor& destination){
        if(!logits_[0].data || destination.dtype!=DType::BF16 ||
            destination.ne[0]!=248320 || destination.ne[1]!=logits_[0].ne[1] ||
            destination.ne[2]!=1 || destination.ne[3]!=1 || !destination.is_contiguous())
            throw std::invalid_argument("Qwen4 gathered logits must cover every current vocabulary column");
        if(ranks_>1){
            auto gathered=matrix(rank_[0].b.vocabulary_gather,Config::vocabulary,logits_[0].ne[1]);
            ops::gather_columns_rank0(gathered,std::span(logits_).first(ranks_),execution_,*events_);
            set(0);const int words=Config::vocabulary*logits_[0].ne[1];
            auto source=gathered.view({1,words}),out=destination.view({1,words});
            auto indices=Tensor(rank_[0].b.vocabulary_map.data,DType::I32,{words});
            ops::scatter(source,indices,out,execution_.dev[0]->stream);
        }else{set(0);copy(logits_[0],destination,execution_.dev[0]->stream);}
    }
    void greedy_device(int tokens,Vocabulary vocabulary=Vocabulary::Full,int proposal_slot=-1){
        const bool proposal=vocabulary==Vocabulary::Proposal;
        const bool aligned=vocabulary==Vocabulary::Aligned;
        const int rows=aligned?alignment_width_:proposal?proposal_width_:Config::vocabulary/ranks_;
        std::array<Tensor,4> values,indices,winners;
        for(int r=0;r<ranks_;++r){
            set(r);auto& b=rank_[r].b;
            values[r]=Tensor(b.winner_values.data,DType::FP32,{tokens});
            indices[r]=Tensor(b.winner_indices.data,DType::I32,{tokens});
            auto* destination = proposal_slot < 0 ? static_cast<int*>(b.winners.data)
                                                : static_cast<int*>(b.candidates.data) + proposal_slot;
            winners[r]=Tensor(destination,DType::I32,{tokens});
            auto logits=matrix(b.logits,rows,tokens);
            ops::argmax_with_value(logits,values[r],indices[r],rows,execution_.dev[r]->stream);
            if(ranks_>1){
                const auto& token_map=aligned?b.alignment_map:proposal?b.proposal_map:b.vocabulary_map;
                const auto* map=static_cast<const int*>(token_map.data)+r*rows;
                ops::proposal_remap_token_ids(indices[r],map,rows,execution_.dev[r]->stream);
            }
            values[r]=values[r].view({1,tokens});indices[r]=indices[r].view({1,tokens});
        }
        if(ranks_>1){
            if(tp2_packet_graphs_ && graph_body_ && !vision_active_){
                const std::array packets{rank_[0].b.argmax_packets,rank_[1].b.argmax_packets};
                const std::array epochs{rank_[0].b.argmax_epoch,rank_[1].b.argmax_epoch};
                ops::argmax_packet_tp2(std::span(values).first(2),std::span(indices).first(2),
                    std::span(winners).first(2),packets,epochs,0,execution_,*events_);
                return;
            }
            if(packet_graphs_ && tokens<=maximum_external_verifier_tokens){
                std::array<Tensor,4> packets,epochs;
                for(int r=0;r<4;++r){packets[r]=rank_[r].b.argmax_packets;epochs[r]=rank_[r].b.argmax_epoch;}
                ops::argmax_packet_tp4(values,indices,winners,packets,epochs,0,execution_,*events_);
                return;
            }
            auto gathered_values=Tensor(rank_[0].b.gather_values.data,DType::FP32,{ranks_,tokens});
            auto gathered_indices=Tensor(rank_[0].b.gather_indices.data,DType::I32,{ranks_,tokens});
            ops::allreduce_argmax(std::span(values).first(ranks_),std::span(indices).first(ranks_),
                std::span(winners).first(ranks_),gathered_values,gathered_indices,0,execution_,*events_);
        }else{
            set(0);copy(indices[0],winners[0],execution_.dev[0]->stream);
            if(proposal)ops::proposal_remap_token_ids(winners[0],static_cast<const int*>(rank_[0].b.proposal_map.data),rows,execution_.dev[0]->stream);
        }
    }
    std::vector<std::int32_t> greedy(){
        if(!logits_[0].data)throw std::logic_error("Qwen4 greedy selection requires completed logits");
        const int tokens=logits_[0].ne[1];
        const auto vocabulary=aligned_logits_?Vocabulary::Aligned:
            logits_[0].ne[0]==Config::vocabulary/ranks_?Vocabulary::Full:Vocabulary::Proposal;
        greedy_device(tokens,vocabulary);
        std::vector<std::int32_t> ids(tokens);set(0);
        CUDA_CHECK(cudaMemcpyAsync(ids.data(),rank_[0].b.winners.data,tokens*4,cudaMemcpyDeviceToHost,execution_.dev[0]->stream));
        sync();return ids;
    }
    void reduce(int tokens,bool owned_rows=false){
        if(ranks_==1)return;
        std::array<Tensor,4> partial,staging;
        for(int r=0;r<ranks_;++r){
            partial[r]=matrix(rank_[r].b.branch,2048,tokens);
        }
        if(ranks_==2 && owned_rows){
            for(int r=0;r<2;++r)
                staging[r]=matrix(rank_[r].b.staging,2048,tokens*(r+1)/2-tokens*r/2);
            ops::reduce_scatter_rows_tp2(std::span(partial).first(2),std::span(staging).first(2),
                execution_,*events_);
            return;
        }
        if(fast_decode_ && packet_graphs_ && tokens>6){
            std::array<ops::DeviceCollective4Sync,4> sync;
            for(int r=0;r<4;++r){
                sync[r]=rank_[r].b.collective;
                staging[r]=matrix(rank_[r].b.staging,2048,(tokens+3)/4);
            }
            if(owned_rows){
                for(int r=0;r<4;++r)staging[r]=matrix(rank_[r].b.staging,2048,tokens*(r+1)/4-tokens*r/4);
                ops::device_reduce_scatter_rows4(partial,staging,sync,execution_,*events_);
            }else ops::device_allreduce_sum4(partial,staging,sync,execution_,*events_);
        }else{
            for(int r=0;r<ranks_;++r)
                staging[r]=ranks_==2?matrix(rank_[r].b.staging,2048,tokens):
                    Tensor(rank_[r].b.staging.data,rank_[r].b.staging.dtype,{2048*tokens*ranks_});
            ops::allreduce_sum(std::span(partial).first(ranks_),std::span(staging).first(ranks_),execution_,*events_);
        }
    }
    void observe(int layer,std::string_view stage,Tensor Buffers::*member,int rows,int tokens){
        if(!observer_)return;
        std::array<Tensor,4> images;
        for(int r=0;r<ranks_;++r)images[r]=matrix(rank_[r].b.*member,rows,tokens);
        observer_(layer,stage,std::span(images).first(ranks_));
    }
    void ple_embedding(const Rank& rank,int tokens,Tensor& embedding,DeviceArena& workspace,cudaStream_t stream){
        const auto& b=rank.b;const auto& w=rank.weights.ple;
        auto scope=workspace.scope();
        auto rows=workspace.alloc(DType::I64,{16,tokens});
        auto ids=matrix(b.ids,tokens,1);
        ops::ngram_hash_rows(ids,b.history,w.hash,248044,rows,stream);
        ops::lexical_embedding(b.pointers,Config::ple_shard_rows,w.multiplier,rows,embedding,stream);
    }
    void fork_ple(int tokens){
        std::array<Tensor,4> keys,parts;
        std::array<cudaStream_t,4> streams;
        std::array<ops::DeviceCollective4Sync,4> sync;
        for(int r=0;r<4;++r){
            set(r);
            auto& rank=rank_[r];auto& prefix=*rank.auxiliary;
            auto images=prefix.prefix_views(tokens);
            const auto stream=streams[r]=prefix.fork(execution_.dev[r]->stream);
            const auto& weights=rank.weights.ple;
            ple_embedding(rank,tokens,images.embedding,prefix.workspace,stream);

            // Each rank owns one D2048 key stream and its normalization.
            auto shard=weights.key;
            shard.n=shard.shape[0]=shard.padded_shape[0]=2048;
            shard.payload_bytes=2048ULL*shard.k*sizeof(std::uint16_t);
            shard.payload=shard.qdata=static_cast<const std::byte*>(weights.key.qdata)+r*shard.payload_bytes;
            ops::linear(images.embedding,shard,images.key,ops::LinearPolicy::A16Only,prefix.workspace,stream);
            ops::linear(images.embedding,weights.value,images.value,ops::LinearPolicy::A16Only,prefix.workspace,stream);
            ops::rmsnorm(images.key,weights.norm_key[r],Config::eps,true,images.embedding,stream);
            parts[r]=images.embedding;
            keys[r]=images.normalized_key.view({2048,4*tokens});
            sync[r]=rank.b.ple_collective;
        }
        ops::device_allgather_rows4(keys,parts,sync,execution_,*events_,streams);
        for(int r=0;r<4;++r){set(r);rank_[r].auxiliary->publish();}
    }
    void ple(Rank& rank,int tokens,cudaStream_t stream,bool prepared,const PlePrefixBuffers* packed=nullptr){
        auto& b=rank.b;const auto& w=rank.weights.ple;
        auto temporary=matrix(b.temporary,2048,tokens),normalized=matrix(b.normalized,2048,tokens);
        PlePrefixBuffers prefix;
        if(prepared){
            rank.auxiliary->join(stream);
            prefix=rank.auxiliary->prefix_views(tokens);
        }else if(packed){
            prefix=*packed;
        }else{
            prefix={matrix(b.embedding,2048,tokens),matrix(b.ple_key,8192,tokens),
                    matrix(b.ple_value,2048,tokens),matrix(b.ple_normal,8192,tokens)};
            ple_embedding(rank,tokens,prefix.embedding,*rank.workspace,stream);
            ops::linear(prefix.embedding,w.key,prefix.key,ops::LinearPolicy::A16Only,*rank.workspace,stream);
            ops::linear(prefix.embedding,w.value,prefix.value,ops::LinearPolicy::A16Only,*rank.workspace,stream);
            normalize_streams(prefix.key,w.norm_key,prefix.normalized_key,temporary,normalized,stream);
        }
        auto residual=matrix(b.residual,8192,tokens),query=matrix(b.ple_query,8192,tokens);
        normalize_streams(residual,w.norm_query,query,temporary,normalized,stream);
        auto gated=matrix(b.ple_gated,8192,tokens);
        const auto k=prepared?prefix.normalized_key.view({2048,tokens,4}).permute({0,2,1,3})
                             :prefix.normalized_key.view({2048,4,tokens});
        const auto q=query.view({2048,4,tokens});auto g=gated.view({2048,4,tokens});
        ops::lexical_gate(k,q,prefix.value,g,stream);
        auto norm=matrix(b.ple_records,8192,tokens);
        normalize_streams(gated,w.norm_conv,norm,temporary,normalized,stream);
        auto out=matrix(b.ple_conv,8192,tokens);
        ops::lexical_dilated_conv(norm,b.ple_history,w.conv,gated,out,stream);ops::residual_add(out,residual,stream);
    }
    void project(Rank& rank,const Tensor& input,const Weight& weight,Tensor& output,cudaStream_t stream){
        if(weight.qtype==QType::W8G128_F16S){
            constexpr int limit=ops::kVoltaW8MaxProjectionColumns;
            // The MTP hidden projection has four columns per input token.
            for(int first=0;first<input.ne[1];first+=limit){
                const int count=std::min(limit,input.ne[1]-first);
                auto destination=columns(output,first,count);
                ops::volta_w8_linear(columns(input,first,count),weight,destination,stream);
            }
            return;
        }
        ops::linear(input,weight,output,ops::LinearPolicy::A16Only,*rank.workspace,stream);
    }
    void vocabulary(Rank& rank,const Tensor& input,const Tensor* rows,Tensor& output,cudaStream_t stream,bool draft=false){
        const auto& head=draft?rank.weights.draft.head:rank.weights.head;
        if(head.qtype==QType::W8G128_F16S)
            ops::volta_w8_head(input,head,rows,output,*rank.workspace,stream);
        else if(rows)
            ops::indexed_linear(input,head,*rows,output,stream);
        else
            project(rank,input,head,output,stream);
    }
    void gdn(Rank& rank,int index,const GdnWeights& w,int tokens,cudaStream_t stream,bool record,
             bool defer_projection,bool use_instruction_image,ops::GdnRecordLane* batch=nullptr){
        auto& b=rank.b;auto& state=b.gdn[index];const int qh=16/ranks_,vh=32/ranks_,channels=8192/ranks_;
        auto x=matrix(b.mixed,2048,tokens),proj=matrix(b.projection,channels,tokens),z=matrix(b.z,128*vh,tokens);
        auto a=matrix(b.a,vh,tokens),bb=matrix(b.b,vh,tokens),g=matrix(b.g,vh,tokens),beta=matrix(b.beta,vh,tokens);
        auto conv=matrix(b.conv,channels,tokens);
        auto q=matrix(b.q,128*qh,tokens),k=matrix(b.k,128*qh,tokens),v=matrix(b.v,128*vh,tokens);
        const bool packed=w.qkv.qtype==QType::W8G128_F16S;
        if(!batch){
            if(packed){
                const auto instruction_image=use_instruction_image?matrix(rank.instruction_image,2048,tokens):Tensor{};
                const auto observers=use_instruction_image?ops::VoltaW8GdnObserverStores::Omit:
                                                           ops::VoltaW8GdnObserverStores::Publish;
                ops::volta_w8_gdn_input(x,{w.qkv,w.z,w.a,w.b,w.conv,w.alog,w.dt},
                    state.convolution,b.gdn_initial,b.gdn_base,tokens<=verifier_width_,
                    {proj,conv,q,k,v,z,g,beta},*rank.workspace,stream,instruction_image,observers);
            }else if(tokens<=6){
                ops::gdn_input_proj_native(x,{w.qkv,w.z,w.a,w.b,w.conv,w.alog,w.dt},state.convolution,b.gdn_initial,b.gdn_base,true,
                    {proj,conv,q,k,v,z,g,beta},*rank.workspace,stream);
            }else{
            project(rank,x,w.qkv,proj,stream);project(rank,x,w.z,z,stream);project(rank,x,w.a,a,stream);project(rank,x,w.b,bb,stream);
            ops::gdn_gating(a,bb,w.alog,w.dt,g,beta,stream);
            const auto state_bytes=state.convolution.nb[2];
            auto source=Tensor(static_cast<std::byte*>(state.convolution.data)+active_gdn_slot_*state_bytes,state.convolution.dtype,{channels,3});
            auto destination=Tensor(state.convolution.data,state.convolution.dtype,{channels,3});
            if(tokens<=verifier_width_)
                ops::causal_conv1d_silu_snapshot(proj,w.conv,state.convolution,{},b.gdn_initial,b.gdn_base,conv,stream);
            else ops::causal_conv1d_silu(proj,w.conv,source,destination,conv,stream);
            ops::extract_rows(conv,0,q,stream);ops::extract_rows(conv,128*qh,k,stream);ops::extract_rows(conv,256*qh,v,stream);
            }
        }
        q=q.view({128,qh,tokens});k=k.view({128,qh,tokens});v=v.view({128,vh,tokens});
        auto readout=Tensor(b.readout.data,b.readout.dtype,{128,vh,tokens});
        if(record){
            auto& backing=rank.gdn_replay.records;
            auto* data=static_cast<std::byte*>(backing.data)+index*backing.nb[3];
            Tensor layer_record(data,DType::FP32,{ops::kGdnShortReplayRowWords,vh,
                backing.ne[2]});
            if(batch){
                *batch={q,k,v,g,beta,state.recurrence,b.gdn_initial,layer_record,readout,
                    z.view({128,vh,tokens}),Tensor(b.norm.data,b.norm.dtype,{128,vh,tokens})};
                return;
            }
            ops::gated_delta_net_record_short_fp16(q,k,v,g,beta,.08838834764831845F,
                state.recurrence,b.gdn_initial,layer_record,readout,stream);
        }else if(tokens<=verifier_width_)ops::gated_delta_net_snapshot(q,k,v,g,beta,.08838834764831845F,true,
            state.recurrence,{},b.gdn_initial,b.gdn_base,readout,stream);
        else{
            const auto state_bytes=state.recurrence.nb[3];
            auto source=Tensor(static_cast<std::byte*>(state.recurrence.data)+active_gdn_slot_*state_bytes,DType::FP32,{128,128,vh});
            auto destination=Tensor(state.recurrence.data,DType::FP32,{128,128,vh});
            ops::gated_delta_net(q,k,v,g,beta,.08838834764831845F,true,*rank.workspace,source,destination,readout,stream);
        }
        auto norm=Tensor(b.norm.data,b.norm.dtype,{128,vh,tokens}),gate=z.view({128,vh,tokens});
        auto branch=matrix(b.branch,2048,tokens);
        if(defer_projection){
            ops::gated_rmsnorm(readout,w.norm,gate,Config::eps,ops::GatedNormActivation::Sigmoid,norm,stream);
        } else if ((vh==8 || vh==16) && tokens<=verifier_width_ && w.out.layout==QuantLayout::VoltaW8N8K16) {
            ops::volta_w8_gated_norm_projection(readout,w.norm,gate,Config::eps,w.out,norm,branch,*rank.workspace,stream);
        } else {
            ops::gated_rmsnorm(readout,w.norm,gate,Config::eps,ops::GatedNormActivation::Sigmoid,norm,stream);
            project(rank,norm.view({128*vh,tokens}),w.out,branch,stream);
        }
    }
    enum class ProposalHistory { None, First, Ongoing };
    void attention(Rank& rank,int layer,const AttentionWeights& w,int tokens,int start,bool snapshots,
        int query_first,cudaStream_t stream,ProposalHistory proposal=ProposalHistory::None,
        bool defer_projection=false,bool consume_instruction_image=false,
        LongSelection selection=LongSelection::Fresh,bool prepare_only=false,int batch_groups=0,ops::ShortScoreLane* batch=nullptr,ops::VisibleScoreLane* score_lane=nullptr,bool projected=false,
        ops::ShortDenseLane* dense_lane=nullptr,ops::ShortIndexedAttentionLane* prepare_lane=nullptr){
        auto& b=rank.b;auto& state=b.index[layer];const int qh=16/ranks_,kvh=ranks_==1?2:1;
        auto x=matrix(b.mixed,2048,tokens),projection=matrix(b.projection,512*qh,tokens);
        auto kflat=matrix(b.k,256*kvh,tokens),vflat=matrix(b.v,256*kvh,tokens);
        auto iqk=matrix(b.index_projection,640,tokens);
        const bool short_fp16=short_fp16_attention(tokens);
        // A crossing block still produces index queries for its sparse
        // suffix. The graph key already encodes the leading dense extent.
        const bool kv_only=prepare_only && short_fp16 && !dense_request_ && ranks_==4 &&
            w.q.qtype==QType::W8G128_F16S;
        const bool index_queries=!kv_only && (ranks_==2 || !fully_dense_short_qsa(tokens,start));
        if(projected){
            // The batch wrote all required rows, including the raw index keys.
        }else if(w.q.qtype==QType::W8G128_F16S && tokens<=verifier_width_){
            const bool grouped=defer_projection && layer!=10 && (!index_queries || bound_head_request_) && !observer_ &&
                (tokens==4 || tokens==5 || tokens==7 || tokens==8);
            const auto instruction_image=consume_instruction_image
                ? matrix(rank.instruction_image,2048,tokens) : Tensor{};
            ops::volta_w8_qsa_projection(x,{&w.q,&w.k,&w.v,&w.index_qk},
                {kv_only?Tensor{}:projection,kflat,vflat,iqk},*rank.workspace,stream,index_queries,grouped,instruction_image);
        }else if(short_fp16 && w.q.qtype==QType::BF16_CTRL){
            ops::volta_bf16_qsa_projection(x,{&w.q,&w.k,&w.v,&w.index_qk},
                {projection,kflat,vflat,iqk},*rank.workspace,stream,index_queries);
        }else{
            project(rank,x,w.q,projection,stream);
            project(rank,x,w.k,kflat,stream);
            project(rank,x,w.v,vflat,stream);
            project(rank,x,w.index_qk,iqk,stream);
        }
        auto gateflat=matrix(b.z,256*qh,tokens);
        auto qout=Tensor(b.readout.data,b.readout.dtype,{256,qh,tokens}),kout=Tensor(b.norm.data,b.norm.dtype,{256,kvh,tokens});
        auto positions=matrix(b.positions,tokens,1);
        auto iqout=Tensor(b.index_rope.data,b.index_rope.dtype,{128,4,tokens});
        const auto dense_kv=dense_request_ && start<ops::kGqaShortDensePositionLimit ? state.dense_kv : Tensor{};
        auto raw=short_fp16?state.records.slice(1,0,tokens):matrix(b.index_k,128,tokens);
        auto v=vflat.view({256,kvh,tokens});
        if(short_fp16){
            const auto history=proposal==ProposalHistory::Ongoing?state.proposal_history:state.history;
            const ops::ShortIndexedAttentionInput input{
                kv_only?Tensor{}:projection.view({512,qh,tokens}),kflat.view({256,kvh,tokens}),iqk,history,positions,b.short_attention_rope};
            const ops::ShortIndexedAttentionNorms norms{w.qnorm,w.knorm,w.index_qnorm,w.index_knorm};
            const auto next_history=proposal==ProposalHistory::None?Tensor{}:state.proposal_history;
            const ops::ShortIndexedAttentionOutput output{kv_only?Tensor{}:qout,
                kv_only?Tensor{}:gateflat.view({256,qh,tokens}),kout,index_queries?iqout:Tensor{},raw,state.keys,next_history};
            if(prepare_lane)*prepare_lane={input,output,v,rank.kv[layer],dense_kv};
            else ops::prepare_short_indexed_attention(input,norms,Config::eps,output,v,rank.kv[layer],
                stream,ranks_==2?Tensor{}:dense_kv);
            if(ranks_==2 && dense_kv.data){
                // Short dense positions are below2560; the RAM prefill floor
                // keeps all of these pages resident. Clear only compact-read hints.
                auto complete=rank.kv[layer];complete.read_indices={};complete.read_table={};complete.read_capacity=0;
                ops::copy_short_dense_kv_image(complete,positions,dense_kv,stream);
            }
        }else{
            auto pairs=projection.view({512,qh*tokens});
            auto qp=matrix(b.q,256,qh*tokens),gp=gateflat.view({256,qh*tokens});
            ops::extract_rows(pairs,0,qp,stream);
            ops::extract_rows(pairs,256,gp,stream);
            auto qnorm=qout.view({256,qh*tokens}),knorm=kout.view({256,kvh*tokens}),ki=kflat.view({256,kvh*tokens});
            ops::rmsnorm(qp,w.qnorm,Config::eps,true,qnorm,stream);
            ops::rmsnorm(ki,w.knorm,Config::eps,true,knorm,stream);
            const auto rope_positions=vision_active_?matrix(rank.vision.rope_positions,tokens,3):positions;
            ops::rope(rope_positions,64,Config::theta,qout,kout,stream);
            auto iq=matrix(b.index_q,512,tokens);
            ops::extract_rows(iqk,0,iq,stream);
            ops::extract_rows(iqk,512,raw,stream);
            auto iqin=iq.view({128,4*tokens}),iqnorm=iqout.view({128,4*tokens});
            ops::rmsnorm(iqin,w.index_qnorm,Config::eps,true,iqnorm,stream);
            ops::rope(rope_positions,64,Config::theta,iqout,stream);
            auto means=matrix(b.index_mean,128,tokens),normalized=matrix(b.index_normal,128,tokens);
            ops::four_key_mean(raw,state.history,means,stream);
            ops::rmsnorm(means,w.index_knorm,Config::eps,true,normalized,stream);
            auto grouped=vision_active_?matrix(rank.vision.group_rope_positions,tokens,3):
                matrix(b.group_positions,tokens,1);
            if(!vision_active_)ops::four_key_group_positions(positions,grouped,stream);
            auto compressed=normalized.view({128,1,tokens});
            ops::rope(grouped,64,Config::theta,compressed,stream);
            ops::compressed_key_store(normalized,positions,state.keys,stream);
            if(snapshots){
                auto raw_records=state.records.slice(1,0,tokens);
                copy(raw,raw_records,stream);
            }
            ops::gqa_kv_append(kout,v,positions,rank.kv[layer],stream);
            if(dense_kv.data){
                auto complete=rank.kv[layer];
                if(ranks_==2){complete.read_indices={};complete.read_table={};complete.read_capacity=0;}
                ops::copy_short_dense_kv_image(complete,positions,dense_kv,stream);
            }
        }
        if(!snapshots && proposal==ProposalHistory::None)
            ops::indexer_key_history(raw,b.accepted,state.history,stream);
        if(prepare_only)return;
        if(ram_kv_.gpu_tokens && layer<10){
            auto queries=iqout.view({512,tokens});
            if(snapshots){
                auto records=columns(matrix(b.ram_query_records,512,verifier_width_*10),
                    layer*verifier_width_,tokens);
                copy(queries,records,stream);
            }else{
                auto committed=columns(matrix(b.ram_queries,512,10),layer,1);
                copy(columns(queries,tokens-1,1),committed,stream);
            }
        }
        const int groups=batch_groups?batch_groups:graph_body_?graph_groups_:std::max(1,(start+tokens)/4);
        auto keys=matrix(state.keys,128,groups);
        // Short occupied prefixes can consume the whole prefill query block.
        // Growing history decreases the tile within the same bounded storage;
        // capacity alone no longer forces 32-query launches at a 2K frontier.
        const int tile=std::min(index_query_capacity(chunk_),int(b.scores.numel()/groups));
        const bool short_score_width=tokens<=maximum_verifier_tokens ||
            (ranks_==4 && tokens<=verifier_width_);
        const bool fuse_gate=short_fp16 && short_score_width && ((ranks_==4 && groups<=ops::kGqaShortScoreMaximumGroups) ||
            (ranks_==2 && dense_request_) || (bound_head_request_ && long_mtp4_request_ && hcx_request_ && ranks_==4 && groups>ops::kGqaShortScoreMaximumGroups)) && !observer_;
        for(int first=query_first;first<tokens;){
            const int dense_end=ops::kGqaShortDensePositionLimit-start;
            constexpr int complete_prefix=4*ops::kGqaSelectedCompleteGroups+3;
            const bool native_dense_prefix=ranks_==2 && start+first<complete_prefix;
            const bool dense=dense_request_ && short_fp16 && first<dense_end && !native_dense_prefix;
            const int end=dense ? std::min(tokens,dense_end) :
                (dense_request_ && native_dense_prefix ? std::min(tokens,complete_prefix-start) : tokens);
            const int count=std::min(tile,end-first);
            auto query=Tensor(static_cast<std::byte*>(iqout.data)+first*512*2,iqout.dtype,{128,4,count});
            auto scores=matrix(b.scores,groups,count),pos=Tensor(static_cast<int*>(positions.data)+first,DType::I32,{count});
            auto qpart=Tensor(static_cast<std::byte*>(qout.data)+first*256*qh*2,qout.dtype,{256,qh,count});
            auto out=Tensor(static_cast<std::byte*>(b.conv.data)+first*256*qh*2,b.conv.dtype,{256,qh,count});
            if(row_prefill_ && ranks_==4 && tokens>256 && count>=64 && !snapshots && !observer_ &&
               !vision_active_ && !ram_kv_.gpu_tokens && start+first+count<=complete_prefix &&
               qpart.dtype==DType::FP16 && rank.kv[layer].dtype==DType::I8 &&
               rank.kv[layer].block_table.ne[0]<=16384){
                // All complete groups fit. The exact Page4 plan needs only
                // the causal positions, not an expanded list of 2051 IDs.
                ops::gqa_attention_prefill_quads(qpart,pos,{},(start+first+count)/4,.0625F,
                    rank.kv[layer],*rank.workspace,out,stream);
            }else if(fast_decode_ && ranks_==2 && count<=6 && groups<=ops::kGqaShortScoreMaximumGroups){
                if(groups>ops::kGqaSelectedCompleteGroups)ops::positive_multihead_scores(query,keys,scores,stream);
                else scores={};
                auto complete_short_visible_history=rank.kv[layer];
                // This bounded selector can see at most 8195 positions. RAM
                // KV's prefill floor is at least chunk+8192, so every causal
                // page here is resident. RAM requests always start cold.
                // Preserve logical addressing; only omit compact-read hints
                // from this complete visible-history view.
                complete_short_visible_history.read_indices={};
                complete_short_visible_history.read_table={};
                complete_short_visible_history.read_capacity=0;
                if(dense){
                    const auto gate=fuse_gate?columns(gateflat,first,count).view({256,qh,count}):Tensor{};
                    ops::gqa_attention_short_dense_head_local(qpart,pos,.0625F,complete_short_visible_history,
                        dense_kv,*rank.workspace,out,stream,gate,ops::ShortDensePartials::NumeratorFp32);
                }else{
                    ops::gqa_attention_short_grouped_h8(qpart,pos,scores,.0625F,complete_short_visible_history,
                        *rank.workspace,out,stream);
                    if(fuse_gate){
                        auto gate=columns(gateflat,first,count).view({256,qh,count});
                        ops::sigmoid_mul(gate,out,stream);
                    }
                }
            }else if(fast_decode_ && ranks_==4 && count<=verifier_width_ &&
                     groups<=ops::kGqaShortScoreMaximumGroups){
                const auto gate=fuse_gate?columns(gateflat,first,count).view({256,qh,count}):Tensor{};
                if(dense){
                    if(dense_lane)*dense_lane={qpart,pos,dense_kv,gate,out};
                    else if(mtp_draft_dense_attention_ && layer==10)
                        ops::gqa_attention_short_dense_head_local(qpart,pos,.0625F,rank.kv[layer],
                            dense_kv,*rank.workspace,out,stream,gate);
                    else if((mtp_target_dense_attention_ || (dflash_resources_ && !bound_head_request_)) && layer!=10)
                        ops::gqa_attention_short_dense_head_local(qpart,pos,.0625F,rank.kv[layer],
                            dense_kv,*rank.workspace,out,stream,gate,ops::ShortDensePartials::NumeratorFp32);
                    else
                        ops::gqa_attention_short_dense(qpart,pos,.0625F,rank.kv[layer],dense_kv,*rank.workspace,out,stream,gate);
                }else{
                    if(groups<=ops::kGqaSelectedCompleteGroups)scores={};
                    else if(score_lane)*score_lane={query,keys,pos,scores};
                    else ops::positive_multihead_scores(query,keys,scores,stream);
                    if(batch)*batch={qpart,pos,scores,gate,out,rank.kv[layer]};
                    else ops::gqa_attention_short_scores(qpart,pos,scores,.0625F,rank.kv[layer],*rank.workspace,out,stream,gate);
                }
            }else if(fast_decode_ && ranks_==4 && groups>ops::kGqaShortScoreMaximumGroups &&
                     qpart.dtype==DType::FP16 && rank.kv[layer].dtype==DType::I8 &&
                     rank.kv[layer].block_table.ne[0]<=16384){
                const bool frozen_union=bound_head_request_ && long_mtp4_request_;
                const bool shared_block=frozen_union && snapshots && tokens<=verifier_width_ &&
                    hcx_request_ && !observer_ && count<=verifier_width_ && layer!=10 && start>=long_retention_min_position;
                if(selection!=LongSelection::Reuse){
                    if(shared_block)ops::positive_multihead_common_max_scores(query,keys,pos,scores,stream);
                    else ops::positive_multihead_visible_scores(query,keys,pos,scores,stream);
                }
                if((long_mtp4_request_ || long_df2_) && hcx_request_ && count<=verifier_width_ && !observer_){
                    const auto retained=selection==LongSelection::Fresh?Tensor{}:state.retained_quads;
                    ops::gqa_attention_long_head_local(qpart,pos,scores,.0625F,rank.kv[layer],
                        *rank.workspace,out,stream,selection,retained,
                        frozen_union?ops::LongHeadLocalProfile::MtpQueryUnion40:
                            long_df2_?ops::LongHeadLocalProfile::PerQuery16:ops::LongHeadLocalProfile::Shared40,
                        frozen_union && fuse_gate?columns(gateflat,first,count).view({256,qh,count}):Tensor{});
                }else{
                    ops::gqa_attention_long_scores(qpart,pos,scores,.0625F,rank.kv[layer],*rank.workspace,out,stream);
                }
            }else{
                auto selected=matrix(b.selected,2051,count);
                ops::positive_multihead_scores(query,keys,scores,stream);
                if(ram_kv_.gpu_tokens)
                    ops::causal_group_topk(scores,pos,rank.kv[layer].block_table,selected,*rank.workspace,stream);
                else ops::causal_group_topk(scores,pos,selected,*rank.workspace,stream);
                ops::gqa_attention_selected(qpart,pos,selected,.0625F,rank.kv[layer],*rank.workspace,out,stream);
            }
            first+=count;
        }
        const int query_tokens=tokens-query_first;
        auto attended=columns(matrix(b.conv,256*qh,tokens),query_first,query_tokens);
        auto gates=columns(gateflat,query_first,query_tokens);
        if(observer_ && ranks_>=2){auto raw_attention=matrix(b.temporary,256*qh,query_tokens);copy(attended,raw_attention,stream);}
        if(!fuse_gate)ops::sigmoid_mul(gates,attended,stream);
        if(!defer_projection){
            auto branch=matrix(b.branch,2048,query_tokens);project(rank,attended,w.out,branch,stream);
        }
    }
    void tp4_prefill_attention(int layer,int ai,int tokens,int groups){
        // HC gathered the same mixed rows on every rank. Both the 640x2048
        // indexer and its norms are replicated. Split queries, never index
        // heads, so each score retains the full four-head sum.
        constexpr int top=ops::kGqaSelectedCompleteGroups;
        static_assert(top*((Config::maximum_prefill_chunk+3)/4)<=2051*maximum_index_queries);
        const int tile=std::min(index_query_capacity(chunk_),int(rank_[0].b.scores.numel()/groups));
        std::array<Tensor,4> parts,quads;
        std::array<ops::DeviceCollective4Sync,4> sync;
        for(int r=0;r<4;++r){
            set(r);auto& rank=rank_[r];auto& b=rank.b;const auto stream=execution_.dev[r]->stream;
            const int begin=tokens*r/4,rows=tokens*(r+1)/4-begin;
            // The expanded selection buffer holds a quarter of the rows.
            // PLE has retired its 4096-byte scratch rows before the first
            // QSA layer. Reuse 2048 bytes per token for gathered group IDs.
            parts[r]=matrix(b.selected,top,rows);
            quads[r]=Tensor(b.temporary.data,DType::I32,{top,tokens});
            sync[r]=b.collective;
            const auto keys=matrix(b.index[ai].keys,128,groups);
            const auto queries=matrix(b.index_rope,512,tokens).view({128,4,tokens});
            for(int first=0;first<rows;first+=tile){
                const int count=std::min(tile,rows-first);
                auto scores=matrix(b.scores,groups,count);
                const auto pos=b.positions.slice(0,begin+first,count);
                ops::positive_multihead_visible_scores(queries.slice(2,begin+first,count),keys,pos,scores,stream);
                auto selected=parts[r].slice(1,first,count);
                ops::gqa_prefill_select_quads(scores,pos,selected,*rank.workspace,stream);
            }
        }
        ops::device_allgather_rows4(quads,parts,sync,execution_,*events_);
        // Only the selected IDs move. Q and KV stay head-local, and the
        // original query tiles retain their Page4 masks and split ordering.
        for(int r=0;r<4;++r){
            set(r);auto& rank=rank_[r];auto& b=rank.b;const auto stream=execution_.dev[r]->stream;
            const auto q=matrix(b.readout,1024,tokens).view({256,4,tokens});
            auto attended=matrix(b.conv,1024,tokens);
            for(int first=0;first<tokens;first+=tile){
                const int count=std::min(tile,tokens-first);
                auto out=attended.view({256,4,tokens}).slice(2,first,count);
                ops::gqa_attention_prefill_quads(q.slice(2,first,count),b.positions.slice(0,first,count),
                    quads[r].slice(1,first,count),groups,.0625F,rank.kv[ai],*rank.workspace,out,stream);
            }
            auto gates=matrix(b.z,1024,tokens),branch=matrix(b.branch,2048,tokens);
            ops::sigmoid_mul(gates,attended,stream);
            project(rank,attended,rank.weights.layers[layer].attention.out,branch,stream);
        }
    }
    static void history(Buffers& b,int tokens,const Tensor& count,cudaStream_t stream){
        auto ids=matrix(b.ids,tokens,1);ops::ngram_history(ids,count,b.history,stream);
        auto input=matrix(b.ple_records,8192,tokens);
        ops::lexical_conv_history(input,count,b.ple_history,stream);
    }
    bool distributed_hc(int tokens,const std::array<Tensor,4>& residual,const std::array<ops::GatedResidualWeights,4>& weights,
        const std::array<Tensor,4>& mixed,const std::array<Tensor,4>& gates,
        const std::array<Tensor,4>* branch=nullptr,const std::array<Tensor,4>* previous=nullptr,bool sum_branch=false){
        if(!fast_decode_ || !packet_graphs_ || tokens>6)return false;
        std::array<Tensor,4> packets,epochs;std::array<WorkspaceArena*,4> workspace;
        for(int r=0;r<4;++r){packets[r]=rank_[r].b.hc_packets;epochs[r]=rank_[r].b.hc_epoch;workspace[r]=rank_[r].workspace.get();}
        if(sum_branch){
            ops::gated_residual_sum_mix_tp4(residual,weights,Config::eps,mixed,gates,packets,epochs,workspace,execution_,*events_,*branch,*previous);
            return true;
        }
        ops::gated_residual_mix_tp4(residual,weights,Config::eps,mixed,gates,packets,epochs,workspace,execution_,*events_,
            branch?std::span<const Tensor>(*branch):std::span<const Tensor>{},
            previous?std::span<const Tensor>(*previous):std::span<const Tensor>{});
        return true;
    }
    void draft_hc(int total_tokens,HcStage stage,bool add,bool tail){
        const int first=tail?total_tokens-1:0,count=tail?1:total_tokens;
        std::array<Tensor,4> residual,mixed,gates,branch,previous;
        std::array<ops::GatedResidualWeights,4> weights;
        for(int r=0;r<ranks_;++r){
            auto& b=rank_[r].b;const auto& w=rank_[r].weights.draft;
            residual[r]=columns(matrix(b.residual,8192,total_tokens),first,count).view({2048,4,count});
            mixed[r]=matrix(b.mixed,2048,count);
            if(stage!=HcStage::Final)gates[r]=matrix(b.injection,4,count);
            weights[r]=stage==HcStage::Attention?w.attn_hc:stage==HcStage::Moe?w.moe_hc:w.mixer;
            if(add){branch[r]=matrix(b.branch,2048,count);previous[r]=columns(matrix(b.injection,4,total_tokens),stage==HcStage::Moe?first:0,count);}
        }
        if(distributed_hc(count,residual,weights,mixed,gates,add?&branch:nullptr,add?&previous:nullptr))return;
        for(int r=0;r<ranks_;++r){set(r);const auto stream=execution_.dev[r]->stream;
            if(add)ops::gated_residual_add_mix(branch[r],previous[r],residual[r],0,weights[r],Config::eps,mixed[r],gates[r],*rank_[r].workspace,stream);
            else ops::gated_residual_mix(residual[r],weights[r],Config::eps,mixed[r],gates[r],*rank_[r].workspace,stream);
        }
    }
    void mix_hc(int tokens,HcStage stage,int layer=0,bool add_branch=false,bool owned_branch=false,bool sum_branch=false){
        // HC is independent across tokens. Wide prefill assigns consecutive
        // token rows to ranks, then gathers the unchanged A16 results. Short
        // blocks keep the replicated path to avoid two collectives per HC.
        const bool sharded=ranks_>1 && tokens>64*ranks_;
        const bool injection=stage!=HcStage::Final;
        // After layer zero, each wide row owner injects the next branch
        // into the same residual rows. Only the mixed hidden image has
        // cross-rank readers. Old and next gate views may alias in add_mix.
        const bool local_injection=owned_branch;
        if(fast_decode_ && packet_graphs_ && tokens<=6){
            std::array<Tensor,4> residual,mixed,gates,branch,previous;
            std::array<ops::GatedResidualWeights,4> weights;
            for(int r=0;r<4;++r){
                auto& b=rank_[r].b;residual[r]=matrix(b.residual,8192,tokens).view({2048,4,tokens});
                mixed[r]=matrix(b.mixed,2048,tokens);if(injection)gates[r]=matrix(b.injection,4,tokens);
                weights[r]=stage==HcStage::Final?rank_[r].weights.mixer:
                    stage==HcStage::Attention?rank_[r].weights.layers[layer].attn_hc:rank_[r].weights.layers[layer].moe_hc;
                if(add_branch){branch[r]=matrix(b.branch,2048,tokens);previous[r]=matrix(b.injection,4,tokens);}
            }
            (void)distributed_hc(tokens,residual,weights,mixed,gates,add_branch?&branch:nullptr,add_branch?&previous:nullptr,sum_branch);return;
        }
        std::array<Tensor,4> mixed_parts,mixed_full,gates_parts,gates_full;
        for(int r=0;r<ranks_;++r){
            set(r);auto& rank=rank_[r];auto& b=rank.b;
            const int first=sharded?tokens*r/ranks_:0;
            const int count=sharded?tokens*(r+1)/ranks_-first:tokens;
            auto residual=columns(matrix(b.residual,8192,tokens),first,count).view({2048,4,count});
            auto mixed=matrix(sharded?b.hc_mixed:b.mixed,2048,count);
            Tensor gates;
            if(injection){
                if(local_injection)gates=columns(matrix(b.injection,4,tokens),first,count);
                else gates=matrix(sharded?b.hc_injection:b.injection,4,count);
            }
            const auto& weights=stage==HcStage::Final?rank.weights.mixer:
                stage==HcStage::Attention?rank.weights.layers[layer].attn_hc:rank.weights.layers[layer].moe_hc;
            if(add_branch){
                if(owned_branch){
                    auto branch=matrix(b.staging,2048,count),previous=columns(matrix(b.injection,4,tokens),first,count);
                    ops::gated_residual_add_mix(branch,previous,residual,0,weights,Config::eps,mixed,gates,*rank.workspace,execution_.dev[r]->stream);
                }else{
                    auto whole=Tensor(b.residual.data,b.residual.dtype,{2048,4,tokens});
                    auto branch=matrix(b.branch,2048,tokens),previous=matrix(b.injection,4,tokens);
                    ops::gated_residual_add_mix(branch,previous,whole,first,weights,Config::eps,mixed,gates,*rank.workspace,execution_.dev[r]->stream);
                }
            }else ops::gated_residual_mix(residual,weights,Config::eps,mixed,gates,*rank.workspace,execution_.dev[r]->stream);
            mixed_parts[r]=mixed;mixed_full[r]=matrix(b.mixed,2048,tokens);
            if(injection && !local_injection){gates_parts[r]=gates;gates_full[r]=matrix(b.injection,4,tokens);}
        }
        if(sharded){
            if(fast_decode_ && packet_graphs_){
                std::array<ops::DeviceCollective4Sync,4> sync;
                for(int r=0;r<4;++r)sync[r]=rank_[r].b.collective;
                ops::device_allgather_rows4(mixed_full,mixed_parts,sync,execution_,*events_);
                if(injection && !local_injection)ops::device_allgather_rows4(gates_full,gates_parts,sync,execution_,*events_);
            }else{
                ops::allgather_rows(std::span(mixed_full).first(ranks_),std::span(mixed_parts).first(ranks_),execution_,*events_);
                if(injection && !local_injection)
                    ops::allgather_rows(std::span(gates_full).first(ranks_),std::span(gates_parts).first(ranks_),execution_,*events_);
            }
        }
    }
    void run(std::span<const std::int32_t> ids,int start,bool snapshots){
        aligned_logits_=false;
        const int tokens=static_cast<int>(ids.size());
        if(pending_ || (!snapshots && draft_checkpoint_>=0) || tokens<1 || tokens>chunk_ || (snapshots && tokens>verifier_width_) || start!=frontier_ || start+tokens>capacity_)
            throw std::invalid_argument("Qwen4 block is outside its committed frontier/capacity or another block is pending");
        for(auto id:ids)if(id<0 || id>=Config::vocabulary)throw std::invalid_argument("Qwen4 token outside vocabulary");
        if(draft_checkpoint_<0)prepare_ram_kv(start,tokens);
        const bool record_gdn=snapshots && external_gdn_record(tokens);
        if(!snapshots && tokens>verifier_width_){
            resident_prefix_image_=nullptr;resident_prefix_frontier_=0;
        }
        enqueue(ids,start,snapshots?1:0,[&]{main_body(tokens,start,snapshots,false,false,LongSelection::Fresh,record_gdn);},
            nullptr,record_gdn);
        for(int r=0;r<ranks_;++r){
            logits_[r]=matrix(rank_[r].b.logits,248320/ranks_,snapshots?tokens:1);
            hidden_[r]=matrix(rank_[r].b.target_hidden,8192,tokens);
        }
        pending_gdn_record_=record_gdn;
        if(snapshots)pending_=tokens;else frontier_+=tokens;
        last_main_width_=tokens;external_feature_tokens_=dflash_resources_?tokens:0;
        // Host IDs and acceptance scalars above are caller-owned until this
        // return. Retire their transfers before those host values go out of scope.
        sync();
        if(!snapshots){
            if(tokens<=verifier_width_)advance_gdn_frontier(tokens);
            else{active_gdn_slot_=0;next_gdn_base_=1;}
        }
    }
    void stage_candidates(const Tensor& ids,int start,Tensor packed={}){
        if(long_df2_ && hcx_prefill_frontier_ && start>=hcx_prefill_frontier_){
            hcx_request_=true;hcx_prefill_frontier_=0;
        }
        const int tokens=ids.ne[0];
        if(!dflash_resources_ || pending_ || tokens<1 || tokens>verifier_width_ ||
           ids.dtype!=DType::I32 || !ids.data || !ids.is_contiguous() || ids.ne[1]!=1 || ids.ne[2]!=1 || ids.ne[3]!=1 ||
           start!=frontier_ || start+tokens>capacity_)
            throw std::invalid_argument("Qwen4 device verifier requires rank-zero I32 candidates at its committed frontier");
        if(draft_checkpoint_<0)prepare_ram_kv(start,tokens);
        set(0);
        if(packed.data){
            copy(ids,packed,execution_.dev[0]->stream);
            return;
        }
        std::array<Tensor,4> candidates;
        for(int rank=0;rank<ranks_;++rank)candidates[rank]=matrix(rank_[rank].b.candidates,tokens,1);
        copy(ids,candidates[0],execution_.dev[0]->stream);
        ops::broadcast_rank0(candidates[0],std::span(candidates).subspan(1,ranks_-1),execution_,*events_);
    }
    SpeculativeVerification verify_device_candidates(const Tensor& ids,int start){
        stage_candidates(ids,start);
        const int tokens=ids.ne[0];
        const std::array<std::int32_t,maximum_external_verifier_tokens> unused_ids{};
        // Device candidates live in stable decoder-owned storage; they are
        // copied before the captured body, never captured from a caller pointer.
        const bool record_gdn=external_gdn_record(tokens);
        const auto selection=bound_head_request_ && long_mtp4_request_ && start>=long_retention_min_position
            ?LongSelection::Refresh:LongSelection::Fresh;
        enqueue(std::span(unused_ids).first(tokens),start,264,[&]{
            main_body(tokens,start,true,true,false,selection,record_gdn);
            publish_verification(tokens-1,tokens);
        },nullptr,record_gdn);
        for(int rank=0;rank<ranks_;++rank){
            logits_[rank]=matrix(rank_[rank].b.logits,Config::vocabulary/ranks_,tokens);
            hidden_[rank]=matrix(rank_[rank].b.target_hidden,8192,tokens);
        }
        aligned_logits_=false;pending_=tokens;pending_gdn_record_=record_gdn;
        last_main_width_=tokens;external_feature_tokens_=tokens;
        sync();
        return {{ingress_->proposals,ingress_->proposals+tokens-1},
                {ingress_->targets,ingress_->targets+tokens}};
    }
    Tensor project_external_head(const Tensor& hidden){
        const int tokens=hidden.ne[1];
        if(!dflash_resources_ || hidden.dtype!=DType::BF16 || hidden.ne[0]!=2048 ||
           tokens<1 || tokens>maximum_external_verifier_tokens || hidden.ne[2]!=1 || hidden.ne[3]!=1 ||
           !hidden.data || !hidden.is_contiguous())
            throw std::invalid_argument("Qwen4 DFlash head requires rank-zero BF16 H2048 T1..8");
        std::array<Tensor,4> input,keys;
        for(int rank=0;rank<ranks_;++rank){
            input[rank]=matrix(rank_[rank].b.external_head_input,2048,tokens);
            keys[rank]=matrix(rank_[rank].b.external_head_keys,ops::kDFlashSelectorCandidates,tokens);
        }
        set(0);copy(hidden,input[0],execution_.dev[0]->stream);
        auto gathered=matrix(rank_[0].b.external_head_gathered,ops::kDFlashSelectorCandidates*ranks_,tokens);
        const auto body=[&]{
            ops::broadcast_rank0(input[0],std::span(input).subspan(1,ranks_-1),execution_,*events_);
            const int shard=Config::vocabulary/ranks_;
            for(int rank=0;rank<ranks_;++rank){
                set(rank);auto& state=rank_[rank];const auto stream=execution_.dev[rank]->stream;
                auto logits=matrix(state.b.logits,shard,tokens);
                vocabulary(state,input[rank],nullptr,logits,stream);logits_[rank]=logits;
                Tensor ids(static_cast<int*>(state.b.vocabulary_map.data)+rank*shard,DType::I32,{shard});
                Tensor partial(state.b.external_head_partial.data,DType::I64,
                    {ops::kDFlashSelectorCandidates,(shard+ops::kDFlashSelectorTile-1)/ops::kDFlashSelectorTile,tokens});
                ops::dflash2_local_topk_mapped(logits,ids,partial,keys[rank],stream);
            }
            ops::gather_columns_rank0(gathered,std::span(keys).first(ranks_),execution_,*events_);
        };
        launch_head(tokens-1,body);
        aligned_logits_=false;set(0);return gathered;
    }
    void launch_head(int slot,const std::function<void()>& body){
        if(cuda_graph_){
            auto& graph=external_head_graphs_[slot];
            if(!graph){
                if(!graph_memory_baseline_ready_){sync();graph_memory_baseline_=free_device_bytes();graph_memory_baseline_ready_=true;}
                body();sync();graph=std::make_unique<Graph>();
                std::array<DecodeGraphPeerCapture,3> peers;
                for(int r=1;r<ranks_;++r)peers[r-1]={external_head_bridges_[r-1].get(),execution_.dev[r]->stream};
                set(0);graph->definition.capture(execution_.dev[0]->stream,body,std::span(peers).first(ranks_-1));
                graph->executable.instantiate(graph->definition);graph->executable.upload(execution_.dev[0]->stream);sync();
                const auto free=free_device_bytes();
                for(int r=0;r<ranks_;++r)graph_residency_[r]=graph_memory_baseline_[r]>free[r]?graph_memory_baseline_[r]-free[r]:0;
            }
            for(int r=1;r<ranks_;++r)external_head_bridges_[r-1]->gate_launch(execution_.dev[r]->stream,execution_.dev[0]->stream);
            set(0);graph->executable.launch(execution_.dev[0]->stream);
            for(int r=1;r<ranks_;++r)external_head_bridges_[r-1]->gate_followup(execution_.dev[r]->stream,execution_.dev[0]->stream);
        }else body();

    }
    void capture_external_features(int layer,int tokens){
        if(!dflash_resources_ || layer<20 || layer>36 || (layer-20)%4)return;
        set(0);
        const int tap=(layer-20)/4;
        const auto source=matrix(rank_[0].b.mixed,2048,tokens);
        // [H,Tap,T] makes every token's concatenated five features contiguous.
        // Copy each HC image exactly, preserving its represented A16 dtype.
        CUDA_CHECK(cudaMemcpy2DAsync(static_cast<std::byte*>(external_features_.data)+tap*2048*sizeof(std::uint16_t),
            2048*5*sizeof(std::uint16_t),source.data,2048*sizeof(std::uint16_t),
            2048*sizeof(std::uint16_t),tokens,cudaMemcpyDeviceToDevice,execution_.dev[0]->stream));
    }
    bool hcx_prepares_gdn_input(int layer,int tokens) const {
        return hcx_request_ && ranks_==4 && layer>=2 && !observer_ && (tokens==4 || tokens==5 || tokens==7 || tokens==8) &&
            !Config::is_qsa(layer) && rank_[0].weights.layers[layer].gdn.qkv.layout==QuantLayout::VoltaW8N8K16;
    }

    void hcx_mix(int tokens,HcStage stage,int layer,bool input_is_multiplier=false,
                 int row_start=0,bool draft=false,bool prepare_instruction_image=false,Impl* packed=nullptr,int offset=0,ops::GatedResidualW16Lanes* group=nullptr){
        const bool project_branch=stage==HcStage::Moe;
        const bool draft_entry=draft && stage==HcStage::Attention;
        const bool final=stage==HcStage::Final;
        if(ranks_==2){
            if(prepare_instruction_image)
                throw std::logic_error("TP2 W16 consumes materialized projection inputs");
            for(int first=row_start;first<tokens;first+=ops::kGatedResidualW16MaxRows){
                const int count=std::min(tokens-first,ops::kGatedResidualW16MaxRows);
                const int result_row=first-row_start;
                std::array<ops::GatedResidualW16Tp2Batch,2> batches;
                for(int r=0;r<2;++r){
                    const auto& rank=rank_[r];const auto& b=rank.b;auto& batch=batches[r];
                    if(final)batch.weights=draft?&rank.weights.hcx_draft_final:&rank.weights.hcx_final;
                    else{
                        const auto& weights=draft?rank.weights.hcx_draft:rank.weights.hcx_layers[layer];
                        batch.weights=project_branch?&weights.moe:&weights.attention;
                    }
                    if(!draft_entry)batch.branch=columns(matrix(b.branch,2048,tokens-row_start),result_row,count);
                    batch.residual=columns(matrix(b.residual,8192,tokens),first,count);
                    batch.mixed=columns(matrix(b.mixed,2048,tokens-row_start),result_row,count);
                    const auto& previous=draft_entry?b.unit_gates:b.injection;
                    const int injection_row=draft && final?0:first;
                    batch.previous_injection=columns(matrix(previous,4,tokens),injection_row,count);
                    batch.next_injection=columns(matrix(b.injection,4,tokens-row_start),result_row,count);
                    batch.scratch=&rank.hcx_tp2;
                }
                ops::gated_residual_mix_w16_tp2(batches,input_is_multiplier,Config::eps,execution_);
            }
            return;
        }
        const auto mode=project_branch?ops::GatedResidualW16Branch::W8Projection:
                                      ops::GatedResidualW16Branch::RankLocal;
        const int grouped_end=dflash_resources_ && !draft && !group && !prepare_instruction_image &&
            row_start==0 ? tokens/64*64 : 0;
        ops::GatedResidualW16Lanes tiles;
        for(int first=row_start;first<tokens;first+=ops::kGatedResidualW16MaxRows){
            const int count=std::min(tokens-first,ops::kGatedResidualW16MaxRows);
            const int result_row=first-row_start;
            std::array<ops::GatedResidualW16Batch,4> batches;
            for(int r=0;r<4;++r){
                const auto& rank=rank_[r];
                const auto& b=rank.b;
                auto& batch=batches[r];
                if(final){
                    batch.weights=draft?&rank.weights.hcx_draft_final:&rank.weights.hcx_final;
                }else{
                    const auto& weights=draft?rank.weights.hcx_draft:rank.weights.hcx_layers[layer];
                    batch.weights=project_branch?&weights.moe:&weights.attention;
                }
                if(project_branch){
                    const auto& input=draft || Config::is_qsa(layer)?b.conv:b.norm;
                    batch.branch=matrix(input,1024,tokens).slice(1,first,count);
                }else if(!draft_entry){
                    const auto& source=packed?packed->rank_[r].b.branch:b.branch;
                    batch.branch=columns(matrix(source,2048,offset+tokens-row_start),offset+result_row,count);
                }
                batch.residual=matrix(b.residual,8192,tokens).slice(1,first,count);
                const bool pack_output=packed && project_branch;
                const auto& output=pack_output?packed->rank_[r].b.mixed:b.mixed;
                batch.mixed=columns(matrix(output,2048,offset+tokens-row_start),(pack_output?offset:0)+result_row,count);
                const auto& previous=draft_entry?b.unit_gates:b.injection;
                const int injection_row=draft && final?0:first;
                batch.previous_injection=matrix(previous,4,tokens).slice(1,injection_row,count);
                batch.next_injection=matrix(b.injection,4,tokens-row_start).slice(1,result_row,count);
                const int tile=(first/8)%8;
                batch.scratch=first<grouped_end && tile ? &rank.hcx_extra[tile-1] : &rank.hcx;
                if(prepare_instruction_image)
                    batch.instruction_image=matrix(rank.instruction_image,2048,tokens);
            }
            if(first<grouped_end){
                const int tile=(first/8)%8;
                tiles[tile]=batches;
                if(tile==7)ops::gated_residual_mix_w16_lanes(tiles,mode,input_is_multiplier,Config::eps,execution_);
            }else if(group)(*group)[offset/8]=batches;
            else ops::gated_residual_mix_w16_tp4(batches,mode,input_is_multiplier,Config::eps,execution_);
        }
    }

    void hcx_draft_mix(int tokens,HcStage stage){
        const bool entry=stage==HcStage::Attention;
        hcx_mix(tokens,stage,0,entry,entry?0:tokens-1,true);
    }

    // HC writes/reads disjoint eight-row slices of the expert matrix.
    // GDN batches use private snapshot slots and convolution history.
    bool packed_qsa_image(int layer) const {
        return layer>=2 && Config::is_qsa(layer) && hcx_request_ && !observer_ &&
            rank_[0].weights.layers[layer].attention.q.layout==QuantLayout::VoltaW8N8K16;
    }

    void packed_body(const std::array<Impl*,8>& lanes){
        constexpr int width=8,total=64;
        for(int i=0;i<8;++i)for(int r=0;r<4;++r){
            auto* lane=lanes[i];
            set(r);auto& rank=lane->rank_[r];auto& b=rank.b;
            auto stream=execution_.dev[r]->stream;
            auto ids=matrix(b.ids,width,1);
            Tensor packed(static_cast<int*>(rank_[r].b.embedding.data)+i*width,DType::I32,{width,1});
            CUDA_CHECK(cudaMemcpyAsync(b.ingress.data,static_cast<int*>(rank_[r].b.embedding.data)+64+3*i,
                3*sizeof(int),cudaMemcpyDeviceToDevice,stream));
            copy(packed,ids,stream);
            if(r==0){auto out=matrix(b.candidates,width,1);copy(packed,out,stream);}
            ops::fill_i32_positions(b.accepted,width,stream);
            auto positions=matrix(b.positions,width,1);
            lane->stage_positions(rank,positions,stream);
            auto residual=matrix(b.residual,8192,width).view({2048,4,width});
            ops::embedding_four_streams(ids,rank.weights.embedding,residual,stream);
        }
        int ai=0,gi=0;
        for(int layer=0;layer<40;++layer){
            const bool qsa=Config::is_qsa(layer);
            ops::GatedResidualW16Lanes group;
            std::array<std::array<ops::ShortIndexedAttentionLane,8>,4> prepare_rows;
            std::array<std::array<ops::ShortScoreLane,8>,4> attention_rows;
            std::array<std::array<ops::VisibleScoreLane,8>,4> score_rows;
            std::array<std::array<ops::ShortDenseLane,8>,4> dense_rows;
            const bool batch_dense=qsa && fully_dense_short_qsa(width,frontier_) && chunk_>=128;
            const bool batch_attention=qsa && !batch_dense && chunk_>=128;
            std::array<ops::GdnRecordBatch,4> records;
            const bool batch_gdn=hcx_prepares_gdn_input(layer,width);
            const bool batch_qsa=packed_qsa_image(layer);
            if(batch_qsa)for(int r=0;r<4;++r){
                set(r);
                const auto& w=rank_[r].weights.layers[layer].attention;
                std::array<ops::W8QsaLane,8> inputs;
                for(int j=0;j<8;++j){
                    auto& rank=lanes[j]->rank_[r];
                    auto& b=rank.b;
                    inputs[j]={matrix(b.mixed,2048,width),matrix(rank.instruction_image,2048,width),
                        {matrix(b.projection,2048,width),matrix(b.k,256,width),matrix(b.v,256,width),
                         matrix(b.index_projection,640,width)}};
                }
                ops::volta_w8_qsa_batch(inputs,{&w.q,&w.k,&w.v,&w.index_qk},
                    !fully_dense_short_qsa(width,frontier_),execution_.dev[r]->stream);
            }
            if(batch_gdn)for(int r=0;r<4;++r){
                set(r);
                const auto& w=rank_[r].weights.layers[layer].gdn;
                std::array<ops::W8GdnLane,8> inputs;
                for(int j=0;j<8;++j){
                    auto& rank=lanes[j]->rank_[r];
                    auto& b=rank.b;
                    inputs[j]={matrix(b.mixed,2048,width),b.gdn[gi].convolution,b.gdn_initial,b.gdn_base,
                        matrix(rank.instruction_image,2048,width),
                        {matrix(b.projection,2048,width),matrix(b.conv,2048,width),matrix(b.q,512,width),
                         matrix(b.k,512,width),matrix(b.v,1024,width),matrix(b.z,1024,width),
                         matrix(b.g,8,width),matrix(b.beta,8,width)}};
                }
                ops::volta_w8_gdn_batch(inputs,{w.qkv,w.z,w.a,w.b,w.conv,w.alog,w.dt},execution_.dev[r]->stream);
            }
            if(layer==1)for(int r=0;r<4;++r){
                set(r);
                auto& rank=rank_[r];
                auto stream=execution_.dev[r]->stream;
                auto inputs=matrix(rank.b.embedding,2048,total);
                auto keys=matrix(rank.b.ple_key,8192,total);
                for(int i=0;i<8;++i){
                    auto input=inputs.slice(1,i*width,width);
                    lanes[i]->ple_embedding(lanes[i]->rank_[r],width,input,*rank.workspace,stream);
                }
                ops::linear(inputs,rank.weights.ple.key,keys,ops::LinearPolicy::A16Only,*rank.workspace,stream);
                auto values=matrix(rank.b.ple_value,2048,total);
                auto norms=matrix(rank.b.ple_normal,8192,total);
                auto temporary=matrix(rank.b.temporary,2048,total),normalized=matrix(rank.b.normalized,2048,total);
                ops::linear(inputs,rank.weights.ple.value,values,ops::LinearPolicy::A16Only,*rank.workspace,stream);
                normalize_streams(keys,rank.weights.ple.norm_key,norms,temporary,normalized,stream);
                // Each gate consumes its slice before that lane reuses the
                // normalized key buffer for convolution output.
                for(int i=0;i<8;++i){
                    const int start=i*width;
                    const PlePrefixBuffers prefix{inputs.slice(1,start,width),keys.slice(1,start,width),
                        values.slice(1,start,width),norms.slice(1,start,width)};
                    lanes[i]->ple(lanes[i]->rank_[r],width,stream,false,&prefix);
                }
            }
            for(int i=0;i<8;++i){
                auto& d=*lanes[i];
                if(layer<=1)d.mix_hc(width,HcStage::Attention,layer);
                d.capture_external_features(layer,width);
                for(int r=0;r<4;++r){
                    set(r);auto& rank=d.rank_[r];auto stream=execution_.dev[r]->stream;
                    const auto& w=rank.weights.layers[layer];
                    if(qsa)d.attention(rank,ai,w.attention,width,d.frontier_,true,0,stream,
                        ProposalHistory::None,true,false,LongSelection::Fresh,false,std::min(1024,(capacity_+3)/4),
                        batch_attention?&attention_rows[r][i]:nullptr,batch_attention?&score_rows[r][i]:nullptr,batch_qsa,
                        batch_dense?&dense_rows[r][i]:nullptr,
                        (batch_attention || batch_dense)?&prepare_rows[r][i]:nullptr);
                    else d.gdn(rank,gi,w.gdn,width,stream,true,true,batch_gdn,batch_gdn?&records[r][i]:nullptr);
                }
                d.hcx_mix(width,HcStage::Moe,layer,layer<=1,0,false,false,this,i*width,&group);
            }
            if(batch_gdn)for(int r=0;r<4;++r){
                set(r);
                ops::gdn_record_norm_batch(records[r],.08838834764831845F,
                    rank_[r].weights.layers[layer].gdn.norm,Config::eps,execution_.dev[r]->stream);
            }
            // Packed attention already defers every consumer until all lane
            // projections are ready. Publish their private K/V and index rows
            // together before either the dense read or the sparse score pass.
            if(batch_attention || batch_dense)for(int r=0;r<4;++r){
                set(r);
                const auto& w=rank_[r].weights.layers[layer].attention;
                ops::prepare_short_indexed_attention_batch(prepare_rows[r],
                    {w.qnorm,w.knorm,w.index_qnorm,w.index_knorm},Config::eps,execution_.dev[r]->stream);
            }
            if(batch_dense)for(int r=0;r<4;++r){
                set(r);
                ops::gqa_attention_dense_batch(dense_rows[r],*rank_[r].workspace,execution_.dev[r]->stream);
            }
            if(batch_attention)for(int r=0;r<4;++r){
                set(r);
                if(attention_rows[r][0].scores.data)ops::positive_multihead_visible_batch(score_rows[r],execution_.dev[r]->stream);
                ops::gqa_attention_short_batch(attention_rows[r],*rank_[r].workspace,execution_.dev[r]->stream);
            }
            ops::gated_residual_mix_w16_lanes(group,ops::GatedResidualW16Branch::W8Projection,layer<=1,Config::eps,execution_);
            for(int r=0;r<4;++r){
                set(r);auto& rank=rank_[r];auto& b=rank.b;
                auto mixed=matrix(b.mixed,2048,total),branch=matrix(b.branch,2048,total);
                ops::sparse_moe(mixed,rank.weights.layers[layer].moe,branch,*rank.workspace,
                    execution_.dev[r]->stream,true,b.moe_control_counter);
            }
            if(layer==0)reduce(total);
            for(int i=0;i<8;++i){
                auto& d=*lanes[i];
                if(layer==0)for(int r=0;r<4;++r){
                    set(r);auto& b=d.rank_[r].b;
                    auto branch=columns(matrix(rank_[r].b.branch,2048,total),i*width,width);
                    auto injection=matrix(b.injection,4,width),residual=matrix(b.residual,8192,width);
                    ops::gated_residual_add_w16(branch,injection,residual,execution_.dev[r]->stream);
                }else d.hcx_mix(width,layer==39?HcStage::Final:HcStage::Attention,layer+1,
                    false,0,false,layer!=39 && (d.hcx_prepares_gdn_input(layer+1,width) || d.packed_qsa_image(layer+1)),this,i*width,&group);
            }
            if(layer)ops::gated_residual_mix_w16_lanes(group,ops::GatedResidualW16Branch::RankLocal,false,Config::eps,execution_);
            if(qsa)++ai;else ++gi;
        }
        for(int r=0;r<4;++r){
            set(r);
            auto stream=execution_.dev[r]->stream;
            std::array<Tensor,8> inputs,outputs;
            for(int i=0;i<8;++i){
                auto& b=lanes[i]->rank_[r].b;
                inputs[i]=matrix(b.mixed,2048,width);
                outputs[i]=matrix(b.logits,Config::vocabulary/4,width);
                auto target=matrix(b.target_hidden,8192,width);
                copy(matrix(b.residual,8192,width),target,stream);
            }
            auto& rank=rank_[r];
            if(rank.weights.head.qtype==QType::W8G128_F16S)
                ops::volta_w8_head_batch(inputs,rank.weights.head,outputs,*rank.workspace,stream);
            else for(int i=0;i<8;++i)vocabulary(rank,inputs[i],nullptr,outputs[i],stream);
        }
        for(auto* lane:lanes)lane->publish_verification(7,width);
    }
    void bounded_vocabulary(int tokens){
#ifdef NINFER_VOLTA_BUILD
        constexpr int rows=Config::vocabulary/4;
        std::array<Tensor,4> upper,queue,values,indices,threshold,packets,epochs;
        std::array<std::optional<WorkspaceArena::Scope>,4> scopes;
        for(int r=0;r<4;++r){
            set(r);auto& rank=rank_[r];auto& b=rank.b;auto& arena=*rank.workspace;
            scopes[r].emplace(arena.scope());
            auto image=arena.alloc(DType::FP16,{2048,tokens});
            auto metadata=arena.alloc(DType::FP32,{3,65,tokens});
            upper[r]=arena.alloc(DType::FP32,{rows,tokens});
            auto tiles=arena.alloc(DType::I32,{2,rows/32,tokens});
            queue[r]=arena.alloc(DType::I32,{rows+1});
            values[r]=Tensor(b.winner_values.data,DType::FP32,{1,tokens});
            indices[r]=Tensor(b.winner_indices.data,DType::I32,{1,tokens});
            threshold[r]=Tensor(b.winners.data,DType::I32,{tokens});
            packets[r]=b.argmax_packets;epochs[r]=b.argmax_epoch;
            auto input=matrix(b.mixed,2048,tokens);const auto& index=*rank.weights.head_bound_index;
            ops::bf16_head_bound_publish(input,rank.weights.head,index.codes,index.factors,index.row_norms,
                image,metadata,upper[r],tiles,values[r],indices[r],queue[r],execution_.dev[r]->stream);
        }
        ops::argmax_packet_tp4(values,indices,threshold,packets,epochs,0,execution_,*events_);
        for(int r=0;r<4;++r){
            set(r);auto& rank=rank_[r];auto input=matrix(rank.b.mixed,2048,tokens);
            auto output=matrix(rank.b.logits,rows,tokens);
            ops::bf16_head_bound_complete(input,rank.weights.head,upper[r],threshold[r],queue[r],output,
                execution_.dev[r]->stream);
        }
#else
        throw std::invalid_argument("BF16 bound vocabulary requires SM70");
#endif
    }
    void main_body(int tokens,int start,bool snapshots,bool device_candidates=false,bool overlap_verifier=false,
                   LongSelection selection=LongSelection::Fresh,bool record_state=false){
        // PLE consumes the complete layer-zero carrier. Thereafter each wide
        // prefill rank owns consecutive residual rows, while HC publishes the
        // mixed rows needed by every TP projection. The complete main hidden
        // image is gathered once before it becomes MTP/committed state.
        const bool hcx=hcx_request_ && !(row_prefill_ && !snapshots && tokens>256);
        const bool prepare_moe_control=hcx && ranks_==4 && snapshots && !observer_ &&
            (tokens==4 || tokens==5);
        const bool prepare_dense_qsa=ranks_==4 && snapshots && hcx && !observer_ && (tokens==4 || tokens==5 || tokens==7 || tokens==8) &&
            (bound_head_request_ || fully_dense_short_qsa(tokens,start));
        const auto use_qsa_instruction_image=[&](int layer){
            if(!prepare_dense_qsa || !Config::is_qsa(layer))return false;
            const auto& query=rank_[0].weights.layers[layer].attention.q;
            return query.qtype==QType::W8G128_F16S && query.layout==QuantLayout::VoltaW8N8K16;
        };
        const bool row_scatter_tp2=ranks_==2 && events_->direct_peer_access();
        const bool owned_residual=!hcx && fast_decode_ && (packet_graphs_ || row_scatter_tp2) &&
            tokens>256 && !observer_;
        const bool sum_hc=hcx || (fast_decode_ && packet_graphs_ && tokens>1 && tokens<=6 && !observer_);
        for(int r=0;r<ranks_;++r){
            set(r);auto& rank=rank_[r];auto& b=rank.b;const auto stream=execution_.dev[r]->stream;
            CUDA_CHECK(cudaMemcpyAsync(b.ids.data,device_candidates?b.candidates.data:b.input_ids.data,tokens*4,
                cudaMemcpyDeviceToDevice,stream));
        }
        if(overlap_verifier)fork_ple(tokens);
        for(int r=0;r<ranks_;++r){
            set(r);auto& rank=rank_[r];auto& b=rank.b;const auto stream=execution_.dev[r]->stream;
            ops::fill_i32_positions(b.accepted,tokens,stream);
            auto positions=matrix(b.positions,tokens,1);stage_positions(rank,positions,stream);
            auto input=matrix(b.ids,tokens,1),embedding=matrix(b.embedding,2048,tokens),residual=matrix(b.residual,8192,tokens);
            if (vision_active_) {
                auto output=residual.view({2048,4,tokens});
                ops::embedding_four_streams(input,rank.weights.embedding,positions,rank.vision.prompt_extent,
                    rank.vision.media_rows,rank.vision.embeddings,output,stream);
            } else if (packet_graphs_ && residual.dtype == DType::FP16) {
                auto output = residual.view({2048,4,tokens});
                ops::embedding_four_streams(input,rank.weights.embedding,output,stream);
            } else {
                ops::embedding(input,rank.weights.embedding,embedding,stream);
                for(int s=0;s<4;++s)put_stream(embedding,residual,s,stream);
            }
        }
        int gi=0,ai=0;
        for(int layer=0;layer<40;++layer){
            const bool owned=owned_residual && layer>0;
            const bool qsa=Config::is_qsa(layer);
            const bool use_qsa_image=use_qsa_instruction_image(layer);
            const bool use_gdn_image=hcx_prepares_gdn_input(layer,tokens);
            if(layer==1)for(int r=0;r<ranks_;++r){set(r);ple(rank_[r],tokens,execution_.dev[r]->stream,overlap_verifier);}
            // Layer one applies PLE before its HC mix. Subsequent attention
            // mixes are already prepared with the preceding MoE injection.
            if(layer<=1)mix_hc(tokens,HcStage::Attention,layer);
            capture_external_features(layer,tokens);
            const int prefill_groups=graph_body_?graph_groups_:std::max(1,(start+tokens)/4);
            const bool split_index=qsa && owned && row_prefill_ && dflash_resources_ && ranks_==4 &&
                !snapshots && !vision_active_ && !ram_kv_.gpu_tokens &&
                prefill_groups>ops::kGqaShortScoreMaximumGroups &&
                rank_[0].kv[ai].dtype==DType::I8 && rank_[0].kv[ai].block_table.ne[0]<=16384;
            for(int r=0;r<ranks_;++r){
                set(r);auto& rank=rank_[r];const auto stream=execution_.dev[r]->stream;
                const auto& w=rank.weights.layers[layer];
                if(qsa)attention(rank,ai,w.attention,tokens,start,snapshots,0,stream,
                    ProposalHistory::None,hcx && ranks_==4,use_qsa_image,selection,split_index);
                else gdn(rank,gi,w.gdn,tokens,stream,overlap_verifier || record_state,hcx && ranks_==4,use_gdn_image);
            }
            if(split_index)tp4_prefill_attention(layer,ai,tokens,prefill_groups);
            if(qsa){
                observe(layer,"attn-query",&Buffers::readout,4096/ranks_,tokens);
                observe(layer,"attn-key",&Buffers::norm,ranks_==1?512:256,tokens);
                observe(layer,"attn-value",&Buffers::v,ranks_==1?512:256,tokens);
                observe(layer,"attn-gate",&Buffers::z,4096/ranks_,tokens);
                if(ranks_>=2)observe(layer,"attn-raw",&Buffers::temporary,4096/ranks_,tokens);
                observe(layer,"attn-gated",&Buffers::conv,4096/ranks_,tokens);
            }else{
                observe(layer,"gdn-projection",&Buffers::projection,8192/ranks_,tokens);
                observe(layer,"gdn-conv",&Buffers::conv,8192/ranks_,tokens);
                observe(layer,"gdn-z",&Buffers::z,4096/ranks_,tokens);
                observe(layer,"gdn-readout",&Buffers::readout,4096/ranks_,tokens);
                observe(layer,"gdn-norm",&Buffers::norm,4096/ranks_,tokens);
            }
            if(!sum_hc)reduce(tokens,owned);
            observe(layer,"mixer-input",&Buffers::mixed,2048,tokens);
            const bool use_moe_control_image=prepare_moe_control &&
                rank_[0].weights.layers[layer].moe.gate_up_layout==ops::Nvfp4GateUpLayout::VoltaN8K32;
            if(hcx)hcx_mix(tokens,HcStage::Moe,layer,layer<=1,0,false,use_moe_control_image);
            else {
                observe(layer,"mixer-output",&Buffers::branch,2048,tokens);
                mix_hc(tokens,HcStage::Moe,layer,true,owned,sum_hc);
            }
            for(int r=0;r<ranks_;++r){
                set(r);auto& rank=rank_[r];auto& b=rank.b;const auto stream=execution_.dev[r]->stream;const auto& w=rank.weights.layers[layer];
                auto mixed=matrix(b.mixed,2048,tokens),branch=matrix(b.branch,2048,tokens);
                const auto control_image=use_moe_control_image
                    ? matrix(rank.instruction_image,2048,tokens) : Tensor{};
                ops::sparse_moe(mixed,w.moe,branch,*rank.workspace,stream,fast_decode_,
                    b.moe_control_counter,control_image);
            }
            if(!sum_hc || layer==0)reduce(tokens,owned);
            observe(layer,"moe-input",&Buffers::mixed,2048,tokens);
            observe(layer,"moe-output",&Buffers::branch,2048,tokens);
            if(layer==0)for(int r=0;r<ranks_;++r){
                set(r);auto& b=rank_[r].b;auto residual=Tensor(b.residual.data,b.residual.dtype,{2048,4,tokens}),branch=matrix(b.branch,2048,tokens),injection=matrix(b.injection,4,tokens);
                if(hcx)ops::gated_residual_add_w16(branch,injection,residual.view({8192,tokens}),execution_.dev[r]->stream);
                else ops::gated_residual_add(branch,injection,residual,execution_.dev[r]->stream);
            }
            else if(hcx)hcx_mix(tokens,layer==39?HcStage::Final:HcStage::Attention,layer+1,
                false,0,false,layer!=39 &&
                    (use_qsa_instruction_image(layer+1) || hcx_prepares_gdn_input(layer+1,tokens)));
            else if(layer==39)mix_hc(tokens,HcStage::Final,0,true,owned,sum_hc);
            else mix_hc(tokens,HcStage::Attention,layer+1,true,owned,sum_hc);
            observe(layer,"layer",&Buffers::residual,8192,tokens);
            if(qsa)++ai;else ++gi;
        }
        if(owned_residual){
            std::array<Tensor,4> target,parts;
            std::array<ops::DeviceCollective4Sync,4> sync;
            for(int r=0;r<ranks_;++r){
                auto& b=rank_[r].b;const int first=tokens*r/ranks_,count=tokens*(r+1)/ranks_-first;
                target[r]=matrix(b.target_hidden,8192,tokens);
                parts[r]=columns(matrix(b.residual,8192,tokens),first,count);
                sync[r]=b.collective;
            }
            if(packet_graphs_)ops::device_allgather_rows4(target,parts,sync,execution_,*events_);
            else ops::allgather_rows(std::span(target).first(2),std::span(parts).first(2),execution_,*events_);
        }
        for(int r=0;r<ranks_;++r){
            set(r);auto& rank=rank_[r];auto& b=rank.b;const auto stream=execution_.dev[r]->stream;
            auto mixed=matrix(b.mixed,2048,tokens);
            auto last=snapshots?mixed:columns(mixed,tokens-1,1);auto output=matrix(b.logits,248320/ranks_,snapshots?tokens:1);
            if(!(bound_head_request_ && snapshots && !observer_))vocabulary(rank,last,nullptr,output,stream);
            logits_[r]=output;
            auto target=matrix(b.target_hidden,8192,tokens);
            if(!owned_residual){auto source=matrix(b.residual,8192,tokens);copy(source,target,stream);}
            hidden_[r]=target;
            if(!snapshots)history(b,tokens,b.accepted,stream);
        }
        if(bound_head_request_ && snapshots && !observer_)bounded_vocabulary(tokens);
    }
    void advance_gdn_frontier(int accepted){
        if(!accepted)return;
        active_gdn_slot_=next_gdn_base_+accepted-1;
        next_gdn_base_=next_gdn_base_==1?1+verifier_width_:1;
    }
    bool external_gdn_record(int tokens)const{
        return dflash_resources_ && fast_decode_ && ranks_==4 && !observer_ &&
            tokens>=ops::kGdnShortReplayMinTokens && tokens<=maximum_external_verifier_tokens;
    }
    static void commit_history(Buffers& b,int tokens,const Tensor& count,cudaStream_t stream){
        auto histories=Tensor(b.index_histories.data,b.index_histories.dtype,{128,3,10});
        ops::indexer_key_history(b.index_records,count,histories,stream);
        history(b,tokens,count,stream);
    }
    void commit_body(int accepted){
        for(int r=0;r<ranks_;++r){
            set(r);auto& rank=rank_[r];auto& b=rank.b;const auto stream=execution_.dev[r]->stream;
            ops::fill_i32_positions(b.accepted,accepted,stream);
            commit_history(b,pending_,b.accepted,stream);
            if(ram_kv_.gpu_tokens && accepted>0)for(int layer=0;layer<10;++layer){
                auto committed=columns(matrix(b.ram_queries,512,10),layer,1);
                const auto record=columns(matrix(b.ram_query_records,512,verifier_width_*10),
                    layer*verifier_width_+accepted-1,1);
                copy(record,committed,stream);
            }
        }
    }
    void fork_gdn_replay(int accepted){
        for(int r=0;r<ranks_;++r){
            set(r);auto& rank=rank_[r];auto& b=rank.b;
            const auto stream=rank.auxiliary?rank.auxiliary->fork(execution_.dev[r]->stream):execution_.dev[r]->stream;
            ops::gated_delta_net_commit_short_fp16(rank.gdn_replay.state_table,rank.gdn_replay.records,
                b.gdn_initial,b.gdn_base,pending_,accepted,stream);
            if(rank.auxiliary)rank.auxiliary->publish();
        }
    }
    void join_gdn_replay(){
        for(int r=0;r<ranks_;++r){
            set(r);if(rank_[r].auxiliary)rank_[r].auxiliary->join(execution_.dev[r]->stream);
        }
    }
    void commit(int accepted,const std::function<void()>& append={},bool defer=false){
        const bool overlap=append && pending_gdn_record_ && accepted>0 && !mtp_;
        if(pending_==0 || accepted<0 || accepted>pending_)throw std::invalid_argument("invalid Qwen4 candidate acceptance frontier");
        // Replay the complete state transition as one graph. Width and accepted
        // count remain part of its key; each captured accepted count is a
        // constant in that graph's exact frontier-specific schedule.
        const std::array<std::int32_t,maximum_external_verifier_tokens> unused_ids{};
        // Replay reads the verified state records while the companion
        // appends the separate immutable feature taps. Join before advancing.
        if(overlap)fork_gdn_replay(accepted);
        if(append){
            try{append();}
            catch(...){
                if(overlap)join_gdn_replay();
                throw;
            }
        }
        const bool replay_gdn=accepted>0 && pending_gdn_record_ && !overlap;
        // Fixed DFlash has no intervening MTP alignment. Its pending
        // verifier still owns the same GDN slot indices on every rank.
        enqueue(std::span(unused_ids).first(pending_),frontier_,5+accepted,[&]{
            if(replay_gdn)fork_gdn_replay(accepted);
            commit_body(accepted);
            if(replay_gdn)join_gdn_replay();
        },nullptr,replay_gdn,dflash_resources_ && !mtp_);
        if(overlap)join_gdn_replay();
        if(!defer)sync();
        finish_target_commit(accepted);
    }
    void finish_target_commit(int accepted){
        advance_gdn_frontier(accepted);frontier_+=accepted;pending_=0;pending_gdn_record_=false;
    }
    void run_mtp(std::span<const std::int32_t> ids,int start,bool autoregressive){
        aligned_logits_=false;
        const int tokens=static_cast<int>(ids.size());
        if(!mtp_ || tokens<1 || tokens>chunk_ || (autoregressive && tokens!=1) || start<0 || start+tokens>capacity_)
            throw std::invalid_argument("native Qwen4 MTP block outside its checkpoint/capacity domain");
        for(const int id:ids)if(id<0 || id>=Config::vocabulary)throw std::invalid_argument("Qwen4 MTP token outside vocabulary");
        const bool first=autoregressive && short_fp16_attention(1) && start==draft_checkpoint_;
        constexpr int first_private_proposal_graph = 12;
        enqueue(ids,start,first?first_private_proposal_graph:autoregressive?3:2,
            [&]{mtp_body(tokens,start,autoregressive,-1,first);});
        for(int r=0;r<ranks_;++r)logits_[r]=matrix(rank_[r].b.logits,autoregressive && optimized_proposals_?proposal_width_:248320/ranks_,1);
        sync();mtp_frontier_=start+tokens;
    }
    void mtp_body(int tokens,int start,bool autoregressive,int candidate=-1,bool first=false,
                  bool commit_alignment=false,bool indexed_alignment=false,int fc_step=-1,
                  LongSelection selection=LongSelection::Fresh,bool history_only=false){
        const auto proposal=autoregressive && short_fp16_attention(1)
            ? (first?ProposalHistory::First:ProposalHistory::Ongoing) : ProposalHistory::None;
        for(int r=0;r<ranks_;++r){
            set(r);auto& rank=rank_[r];auto& b=rank.b;const auto& w=rank.weights.draft;const auto stream=execution_.dev[r]->stream;
            const auto input = candidate >= 0
                ? Tensor(static_cast<int*>(b.candidates.data) + candidate, DType::I32, {1})
                : matrix(b.input_ids, tokens, 1);
            if(proposal==ProposalHistory::None)ops::fill_i32_positions(b.accepted,tokens,stream);
            auto positions=matrix(b.positions,tokens,1);
            const int offset=candidate>=0?candidate-1:0;
            auto normalized=matrix(b.normalized,2048,tokens),projected=matrix(b.temporary,2048,tokens);
            auto target=matrix(autoregressive?b.draft_hidden:b.target_hidden,8192,tokens),hidden_norm=matrix(b.ple_key,8192,tokens);
            // Paired normalization admits up to six rows. The paired W8
            // projection also handles seven/eight committed DF2 rows
            // when only MTP history is needed.
            const bool fused_norm=fast_decode_ && (packet_graphs_ || tp2_packet_graphs_) &&
                tokens<=maximum_verifier_tokens;
            if(fused_norm && candidate>0 && tokens==1 && proposal!=ProposalHistory::None && !vision_active_){
                ops::prepare_mtp_draft_input(input,rank.weights.embedding,b.start,offset,Config::theta,
                    w.norm_embedding,target,w.norm_hidden,Config::eps,normalized,hidden_norm,positions,
                    b.short_attention_rope,stream);
            }else{
                stage_positions(rank,positions,stream,offset);
                auto embedding=matrix(b.embedding,2048,tokens);
                ops::embedding(input,rank.weights.embedding,embedding,stream);
                if(fused_norm){
                    ops::rmsnorm_fp16_pair(embedding,w.norm_embedding,normalized,target,w.norm_hidden,hidden_norm,Config::eps,stream);
                }else{
                    ops::rmsnorm(embedding,w.norm_embedding,Config::eps,true,normalized,stream);
                    ops::rmsnorm(target,w.norm_hidden,Config::eps,true,hidden_norm,stream);
                }
            }
            auto fc_input=hidden_norm.view({2048,4*tokens}),fc_output=Tensor(b.residual.data,b.residual.dtype,{2048,4*tokens});
            const bool history_projection=history_only && ranks_==4 && fast_decode_ &&
                tokens<=maximum_external_verifier_tokens;
            const bool paired_projection=commit_alignment && cuda_graph_ && tokens>=2 &&
                (fused_norm || history_projection) &&
                w.fc_embedding.qtype==QType::W8G128_F16S && w.fc_hidden.qtype==QType::W8G128_F16S;
            if(paired_projection){
                ops::volta_w8_mtp_projection(normalized,w.fc_embedding,projected,fc_input,w.fc_hidden,fc_output,stream);
            }else{
                project(rank,normalized,w.fc_embedding,projected,stream);
                project(rank,fc_input,w.fc_hidden,fc_output,stream);
            }
            auto residual=Tensor(b.residual.data,b.residual.dtype,{2048,4,tokens}),ones=matrix(b.unit_gates,4,tokens);
            if(fc_step>=0){
                ops::mtp_hidden_fc_residual(fc_input,projected,w.fc_delta_down,w.fc_delta_up,
                    w.fc_delta_gains[fc_step],fc_output,*rank.workspace,stream);
            }else ops::gated_residual_add(projected,ones,residual,stream);
        }
        const bool hcx_draft=hcx_request_;
        if(hcx_draft)hcx_draft_mix(tokens,HcStage::Attention);
        else draft_hc(tokens,HcStage::Attention,false,false);
        for(int r=0;r<ranks_;++r){
            set(r);auto& rank=rank_[r];
            // Every input row contributes K/V and index history. Only the
            // final query feeds a future draft hidden image or logits.
            attention(rank,10,rank.weights.draft.attention,tokens,start,false,tokens-1,execution_.dev[r]->stream,
                proposal,hcx_draft && ranks_==4,false,selection,history_only);
        }
        if(history_only)return;
        if(hcx_draft)hcx_draft_mix(tokens,HcStage::Moe);
        else {reduce(1);draft_hc(tokens,HcStage::Moe,true,true);}
        for(int r=0;r<ranks_;++r){
            set(r);auto& rank=rank_[r];auto& b=rank.b;const auto& w=rank.weights.draft;const auto stream=execution_.dev[r]->stream;
            auto mixed=matrix(b.mixed,2048,1),branch=matrix(b.branch,2048,1);
            ops::sparse_moe(mixed,w.moe,branch,*rank.workspace,stream,fast_decode_,b.moe_control_counter);
        }
        if(hcx_draft)hcx_draft_mix(tokens,HcStage::Final);
        else {reduce(1);draft_hc(tokens,HcStage::Final,true,true);}
        for(int r=0;r<ranks_;++r){
            set(r);auto& rank=rank_[r];auto& b=rank.b;const auto& w=rank.weights.draft;const auto stream=execution_.dev[r]->stream;
            auto mixed=matrix(b.mixed,2048,1);
            const bool subset=(autoregressive && optimized_proposals_) || indexed_alignment;
            const int rows_count=indexed_alignment?alignment_width_:proposal_width_;
            auto output=matrix(b.logits,subset?rows_count:Config::vocabulary/ranks_,1);
            if(subset){
                auto rows=matrix(indexed_alignment?b.alignment_rows:b.proposal_rows,rows_count,1);
                vocabulary(rank,mixed,&rows,output,stream,true);
            }
            else vocabulary(rank,mixed,nullptr,output,stream,true);
            logits_[r]=output;
            auto hidden=columns(matrix(b.residual,8192,tokens),tokens-1,1),next=matrix(b.draft_hidden,8192,1);copy(hidden,next,stream);
        }
    }
    void prefill_mtp(std::span<const std::int32_t> ids,int start){
        if(pending_ || draft_checkpoint_>=0 || start!=mtp_frontier_ ||
            int(ids.size())!=last_main_width_ || start+int(ids.size())!=frontier_)
            throw std::invalid_argument("Qwen4 MTP prefill is not aligned with the preceding complete target HC block");
        run_mtp(ids,start,false);
        // Keep both target and native draft prefill on the ordinary profile.
        // At the completed prompt frontier their carried state can enter W16.
        if(hcx_prefill_frontier_ && mtp_frontier_==hcx_prefill_frontier_){
            hcx_request_=true;
            hcx_prefill_frontier_=0;
        }
    }
    void roll_proposal_history(){
        if(bound_head_request_ && long_mtp4_request_ && hcx_request_ && aligned_seed_request_ &&
           frontier_-proposal_history_base_>=3072){
            const int valid=frontier_-proposal_history_base_;
            if(valid>ops::kCausalProposalMaxHistory)throw std::logic_error("rolling proposal history missed its frontier");
            constexpr int drop=1024;
            for(int rank=0;rank<ranks_;++rank){
                set(rank);auto& b=rank_[rank].b;
                auto history=causal_history(b,CausalProposalProfile::Long);
                ops::trim_causal_proposal_history(history,b.proposal_token_frequency,valid,drop,execution_.dev[rank]->stream);
            }
            proposal_history_base_+=drop;
        }
    }
    void begin_drafts(){
        if(!mtp_ || pending_ || draft_checkpoint_>=0 || mtp_frontier_!=frontier_)
            throw std::invalid_argument("Qwen4 MTP proposals require the complete aligned target frontier");
        prepare_ram_kv(frontier_,verifier_width_);
        roll_proposal_history();
        // The short proposal path reads committed keys at its first
        // step, then advances a separate history until target verification.
        // Alignment uses the committed bank and overwrites visible cache
        // entries using the target carrier.
        if(!short_fp16_attention(1)){
            for(int r=0;r<ranks_;++r){set(r);auto& state=rank_[r].b.index[10];copy(state.history,state.proposal_history,execution_.dev[r]->stream);}
            sync();
        }
        draft_checkpoint_=mtp_frontier_;
    }
    void draft(std::int32_t token){
        if(draft_checkpoint_<0 || pending_)throw std::invalid_argument("Qwen4 MTP draft has no saved proposal frontier");
        const std::array<std::int32_t,1> ids{token};run_mtp(ids,mtp_frontier_,true);
    }
    int wait_verify_width(){
        static_assert(std::atomic_ref<unsigned>::is_always_lock_free);
        const std::atomic_ref<unsigned> publication(*width_host_);
        const unsigned epoch=++width_epoch_;
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(5);
        do{
            for(int poll=0;poll<64;++poll){
                const unsigned word=publication.load(std::memory_order_acquire);
                if((word>>1)==epoch)return 4+static_cast<int>(word&1U);
#if defined(__x86_64__)
                _mm_pause();
#endif
            }
        }while(std::chrono::steady_clock::now()<deadline);
        // Stream synchronization surfaces asynchronous CUDA errors before a retry can reset the request.
        execution_.primary().synchronize();
        const unsigned word=publication.load(std::memory_order_acquire);
        if((word>>1)!=epoch)throw std::runtime_error("Qwen4 MTP4 did not publish its verifier width");
        return 4+static_cast<int>(word&1U);
    }
    void select_proposal_and_width(){
        std::array<Tensor,4> scores,outputs,packets,epochs;
        for(int rank=0;rank<4;++rank){
            const auto& b=rank_[rank].b;
            scores[rank]=matrix(b.logits,proposal_width_,1);
            outputs[rank]=Tensor(static_cast<int*>(b.candidates.data)+3,DType::I32,{1});
            packets[rank]=b.argmax_packets;
            epochs[rank]=b.argmax_epoch;
        }
        const auto& origin=rank_[0].b;
        const ops::Mtp4WidthPublication publication{static_cast<unsigned*>(origin.verifier_epoch.data),width_device_};
        ops::mtp4_proposal_width_tp4(scores,origin.proposal_map,outputs,packets,epochs,mtp4_bonus_margin,
                                    publication,execution_,*events_);
    }
    void rerank_proposals(int step,Vocabulary vocabulary,CausalProposalProfile history_profile){
        const bool proposal=vocabulary==Vocabulary::Proposal;
        const bool aligned=vocabulary==Vocabulary::Aligned;
        const int stride=aligned?alignment_width_:proposal?proposal_width_:Config::vocabulary/ranks_;
        for(int rank=0;rank<ranks_;++rank){
            set(rank);
            const auto& b=rank_[rank].b;
            const auto& map=aligned?b.alignment_map:proposal?b.proposal_map:b.vocabulary_map;
            const Tensor token_ids(static_cast<int*>(map.data)+rank*stride,DType::I32,{stride});
            const Tensor valid_rows=aligned || proposal
                ? Tensor(static_cast<int*>(b.proposal_rerank_rows.data)+static_cast<int>(aligned),DType::I32,{1}) : Tensor{};
            auto scores=matrix(b.logits,stride,1);
            ops::rerank_causal_proposals(causal_history(b,history_profile),b.proposal_token_frequency,b.proposal_frontier,
                matrix(b.candidates,step+1,1),token_ids,valid_rows,mtp4_causal_proposal_strengths[step],scores,
                execution_.dev[rank]->stream);
        }
    }
    void fused_proposal(int step,Vocabulary vocabulary,bool width,CausalProposalProfile history_profile){
        const bool proposal=vocabulary==Vocabulary::Proposal;
        const bool aligned=vocabulary==Vocabulary::Aligned;
        const int stride=aligned?alignment_width_:proposal?proposal_width_:Config::vocabulary/ranks_;
        std::array<Tensor,4> scores,outputs,packets,epochs;
        std::array<ops::ProposalRerankShard,4> rerank;
        for(int rank=0;rank<4;++rank){
            const auto& b=rank_[rank].b;
            const auto& map=aligned?b.alignment_map:proposal?b.proposal_map:b.vocabulary_map;
            const Tensor local_map(static_cast<int*>(map.data)+rank*stride,DType::I32,{stride});
            const Tensor valid_rows=aligned || proposal
                ? Tensor(static_cast<int*>(b.proposal_rerank_rows.data)+static_cast<int>(aligned),DType::I32,{1}) : Tensor{};
            scores[rank]=matrix(b.logits,stride,1);
            outputs[rank]=Tensor(static_cast<int*>(b.candidates.data)+step+1,DType::I32,{1});
            packets[rank]=b.argmax_packets;
            epochs[rank]=b.argmax_epoch;
            rerank[rank]={causal_history(b,history_profile),b.proposal_token_frequency,b.proposal_frontier,
                matrix(b.candidates,step+1,1),valid_rows,local_map};
        }
        const auto& origin=rank_[0].b;
        const auto& storage=aligned?origin.alignment_map:proposal?origin.proposal_map:origin.vocabulary_map;
        const Tensor map(storage.data,DType::I32,{4*stride});
        const auto publication=width
            ? ops::Mtp4WidthPublication{static_cast<unsigned*>(origin.verifier_epoch.data),width_device_}
            : ops::Mtp4WidthPublication{};
        ops::fused_rerank_proposal_tp4(scores,map,rerank,mtp4_causal_proposal_strengths[step],
            outputs,packets,epochs,mtp4_bonus_margin,publication,execution_,*events_);
    }
    void propose_device(int start,int drafts,Vocabulary seed,bool choose_width,ProposalGraphProfile profile){
        const bool causal_proposals=profile.causal!=CausalProposalProfile::None;
        for(int rank=0;rank<ranks_;++rank){
            set(rank);
            auto& b=rank_[rank].b;
            CUDA_CHECK(cudaMemcpyAsync(b.candidates.data,b.input_ids.data,sizeof(int),
                cudaMemcpyDeviceToDevice,execution_.dev[rank]->stream));
        }
        for(int i=0;i<drafts;++i){
            if(i)mtp_body(1,start+i-1,true,i,i==1,false,false,profile.fc_delta?i-1:-1,profile.draft_selection);
            const auto head=i?(optimized_proposals_?Vocabulary::Proposal:Vocabulary::Full):seed;
            if(causal_proposals && packet_graphs_ && drafts==4){
                fused_proposal(i,head,choose_width && i==2,profile.causal);
                continue;
            }
            if(causal_proposals)rerank_proposals(i,head,profile.causal);
            if(choose_width && i==2)select_proposal_and_width();
            else greedy_device(1,head,packet_graphs_?i+1:-1);
            if(packet_graphs_)continue;
            for(int rank=0;rank<ranks_;++rank){
                set(rank);
                auto& b=rank_[rank].b;
                CUDA_CHECK(cudaMemcpyAsync(static_cast<int*>(b.candidates.data)+i+1,b.winners.data,sizeof(int),
                    cudaMemcpyDeviceToDevice,execution_.dev[rank]->stream));
            }
        }
    }
    void verify_device(int start,int drafts,int width,bool record_gdn,LongSelection selection){
        main_body(width,start,true,true,record_gdn && ranks_==4,selection,record_gdn && ranks_==2);
        publish_verification(drafts,width);
    }
    // The mapped proposal IDs and full-vocabulary target winners use
    // stable pinned destinations. Both are read only after the rank join.
    void publish_verification(int drafts,int width){
        greedy_device(width);
        set(0);
        const auto stream=execution_.dev[0]->stream;
        if(drafts)CUDA_CHECK(cudaMemcpyAsync(ingress_->proposals,static_cast<int*>(rank_[0].b.candidates.data)+1,
            drafts*sizeof(int),cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaMemcpyAsync(ingress_->targets,rank_[0].b.winners.data,width*sizeof(int),cudaMemcpyDeviceToHost,stream));
    }
    SpeculativeVerification propose_and_verify(std::int32_t anchor,int drafts,bool allow_bonus_omission){
        if(draft_checkpoint_<0 || pending_ || mtp_frontier_!=frontier_ || drafts<1 || drafts>5 ||
           anchor<0 || anchor>=Config::vocabulary || frontier_+drafts+1>capacity_ || observer_)
            throw std::invalid_argument("Qwen4 device proposal round requires an aligned MTP frontier and one to five drafts");
        const int start=frontier_;
        int width=drafts+1;
        const bool record_gdn=width>=ops::kGdnShortReplayMinTokens &&
            width<=short_verifier_capacity && rank_[0].auxiliary &&
            (ranks_==2 || rank_[0].auxiliary->buffers.embedding.data);
        const auto available_history=causal_profile(start);
        const bool early=allow_bonus_omission && drafts==4 && record_gdn &&
            (early_verify_request_ || available_history==CausalProposalProfile::Long || (bound_head_request_ && long_mtp4_request_ && hcx_request_));
        const bool indexed_seed=aligned_logits_;
        const auto seed=indexed_seed?Vocabulary::Aligned:Vocabulary::Full;
        const bool use_causal=drafts<=static_cast<int>(mtp4_causal_proposal_strengths.size()) &&
            (early || indexed_seed || long_mtp4_request_ || tp2_aligned_draft_request_);
        const bool use_fc=hcx_request_ && drafts==4 && rank_[0].weights.draft.fc_delta_down.data &&
            (long_mtp4_request_ || (early && start+5<=ops::kGqaShortDensePositionLimit));
        const bool retain=can_retain_long_attention(start);
        const auto target_selection=retain && drafts==4
            ? (long_target_round_++ % (bound_head_request_?2:long_target_refresh_rounds)==0?LongSelection::Refresh:LongSelection::Reuse)
            : LongSelection::Fresh;
        const ProposalGraphProfile profile{
            .causal=use_causal?available_history:CausalProposalProfile::None,.fc_delta=use_fc,
            .target_selection=target_selection,
            .draft_selection=retain && long_draft_selection_ready_?LongSelection::Reuse:LongSelection::Fresh};
        std::array<std::int32_t,6> ingress{anchor};
        const auto input=std::span(ingress).first(width);
        if(early){
            enqueue(input,start,indexed_seed?mtp_indexed_proposal_graph:mtp_proposal_graph,[&]{
                propose_device(start,drafts,seed,true,profile);
            },nullptr,false,false,profile);
            // The third proposal publishes while the fourth executes. The verifier reuses each rank's ingress.
            width=wait_verify_width();
            enqueue(input.first(width),start,mtp_verifier_graph,[&]{
                verify_device(start,drafts,width,record_gdn,target_selection);
            },nullptr,false,true,{.target_selection=target_selection});
        }else{
            enqueue(input,start,indexed_seed?mtp_indexed_round_graph:4,[&]{
                propose_device(start,drafts,seed,false,profile);
                verify_device(start,drafts,width,record_gdn,target_selection);
            },nullptr,false,false,profile);
        }
        aligned_logits_=false;
        pending_=width;pending_gdn_record_=record_gdn;last_main_width_=width;external_feature_tokens_=dflash_resources_?width:0;mtp_frontier_=start+drafts-1;
        for(int r=0;r<ranks_;++r){
            logits_[r]=matrix(rank_[r].b.logits,248320/ranks_,width);
            hidden_[r]=matrix(rank_[r].b.target_hidden,8192,width);
        }
        sync();return {{ingress_->proposals,ingress_->proposals+drafts},{ingress_->targets,ingress_->targets+width}};
    }
    void validate_alignment(std::span<const std::int32_t> ids)const{
        const int accepted=static_cast<int>(ids.size());
        if(!mtp_ || draft_checkpoint_<0 || pending_==0 || pending_>verifier_width_ ||
           last_main_width_!=pending_ || accepted<1 || accepted>pending_ ||
           draft_checkpoint_!=frontier_ || mtp_frontier_<frontier_ || frontier_+accepted>capacity_)
            throw std::invalid_argument("combined Qwen4 commit/alignment requires a saved pending target/MTP frontier within its verifier width");
        for(int id:ids)if(id<0 || id>=Config::vocabulary)throw std::invalid_argument("Qwen4 alignment token outside vocabulary");
    }
    void commit_and_align(std::span<const std::int32_t> ids,bool continuing,const std::function<void()>& append,
                          bool history_only,bool target_committed=false){
        if(!target_committed)validate_alignment(ids);
        // DF2 intervals maintain the same bounded native proposal history.
        roll_proposal_history();
        const int accepted=static_cast<int>(ids.size());
        // Pending width owns every snapshot/history stride; accepted width
        // owns the MTP input. Both remain explicit in the captured profile.
        const bool indexed_alignment=continuing && aligned_seed_request_ && !observer_ &&
            (!tp2_aligned_draft_request_ || frontier_+accepted<ops::kGqaShortDensePositionLimit);
        const int kind=(history_only?512:16)+pending_*8+accepted+(indexed_alignment?mtp_indexed_commit_graph_offset:0);
        const bool defer=continuing && alignment_ingress_storage_ && !observer_;
        // Independent rank streams order alignment before the next proposal.
        // Keep this H2D source live through that proposal's synchronization
        // while the next graph writes the ordinary host input image.
        auto* alignment_input=defer?static_cast<Ingress*>(alignment_ingress_storage_->data()):nullptr;
        // The companion reads immutable taps. Join replay before alignment
        // replaces the ingress words holding its initial and destination slots.
        const bool overlap=append && pending_gdn_record_;
        if(overlap)fork_gdn_replay(accepted);
        if(append){
            try{append();}
            catch(...){
                if(overlap)join_gdn_replay();
                throw;
            }
        }
        if(overlap)join_gdn_replay();
        const bool replay_gdn=!target_committed && pending_gdn_record_ && !overlap;
        const bool retain=!history_only && can_retain_long_attention(frontier_);
        const ProposalGraphProfile profile{
            .causal=indexed_alignment?causal_profile(frontier_):CausalProposalProfile::None,
            .target_committed=target_committed,
            .draft_selection=retain?LongSelection::Refresh:LongSelection::Fresh};
        enqueue(ids,frontier_,kind,[&]{
            if(replay_gdn)fork_gdn_replay(accepted);
            if(!target_committed)commit_body(accepted);
            if(profile.causal!=CausalProposalProfile::None)for(int rank=0;rank<ranks_;++rank){
                set(rank);
                auto& b=rank_[rank].b;
                // Input row zero is the anchor. The following accepted target
                // rows are the exact committed prefix, including T4 commits
                // that retain the fourth proposal as the next anchor.
                auto history=causal_history(b,profile.causal);
                ops::append_causal_proposal_history(matrix(b.ids,accepted,1),b.proposal_frontier,
                    history,b.proposal_token_frequency,execution_.dev[rank]->stream);
            }
            if(!short_fp16_attention(1))for(int r=0;r<ranks_;++r){
                set(r);auto& state=rank_[r].b.index[10];copy(state.proposal_history,state.history,execution_.dev[r]->stream);
            }
            mtp_body(accepted,frontier_,false,-1,false,true,indexed_alignment,-1,profile.draft_selection,history_only);
            if(replay_gdn)join_gdn_replay();
        },alignment_input,replay_gdn,false,profile);
        long_draft_selection_ready_=retain;
        if(!defer)sync();
        finish_target_commit(accepted);
        mtp_frontier_=frontier_;draft_checkpoint_=-1;
        aligned_logits_=indexed_alignment && !history_only;
        if(history_only){logits_={};return;}
        for(int r=0;r<ranks_;++r)logits_[r]=matrix(rank_[r].b.logits,indexed_alignment?alignment_width_:Config::vocabulary/ranks_,1);
    }
    ExecutionContext& execution_;
    int capacity_,chunk_,ranks_,pending_=0,frontier_=0;
    const int vision_max_tokens_,vision_max_item_tokens_;
    const bool cpu_vision_;
    RamKvOptions ram_kv_;
    int ram_rank_frontier_=-1;
    std::uint32_t ram_window_pages_=0;
    VisionCache gpu_images_;
    bool vision_active_=false;
    const int verifier_width_;
    const bool dflash_resources_;
    const bool long_df2_;
    Tensor external_features_;
    int external_feature_tokens_=0;
    int active_gdn_slot_=0,next_gdn_base_=1;
    const std::byte* resident_prefix_image_=nullptr;
    int resident_prefix_frontier_=0;
    bool mtp_=false,pending_gdn_record_=false;
    int mtp_frontier_=0,draft_checkpoint_=-1,last_main_width_=0;
    DecoderMemory memory_;
    std::array<Rank,4> rank_;
    std::unique_ptr<ops::PeerEvents> events_;
    std::array<Tensor,4> logits_,hidden_;
    std::function<void(int,std::string_view,std::span<const Tensor>)> observer_;
    struct Graph {
        DecodeGraphDefinition definition;DecodeGraphExecutable executable;
        std::array<DecodeGraphDefinition,4> local_definition;
        std::array<DecodeGraphExecutable,4> local_executable;
    };
    struct WideGraph {int tokens=0;bool dense=false;std::unique_ptr<Graph> graph;};
    std::array<std::unique_ptr<Graph>,2> packed_graphs_;
    std::unique_ptr<Graph> packed_commit_;
    std::array<WideGraph,2> wide_graphs_;
    std::array<std::unique_ptr<Graph>,maximum_external_verifier_tokens+1> external_head_graphs_;
    std::vector<std::unique_ptr<DecodeGraphPeerBridge>> external_head_bridges_;
    bool cuda_graph_=false,fast_decode_=false,graph_body_=false;
    bool packet_graphs_=false,tp2_packet_graphs_=false;
    bool row_prefill_=false;
    bool hcx_enabled_=false,hcx_request_=false;
    bool bound_head_request_=false;
    bool optimized_proposals_=false;
    const bool short_dense_attention_;
    const bool mtp_draft_dense_attention_;
    const bool mtp_target_dense_attention_;
    const bool early_verify_;
    const bool long_mtp4_;
    const bool tp2_aligned_draft_;
    bool dense_request_=false,early_verify_request_=false,long_mtp4_request_=false;
    bool tp2_aligned_draft_request_=false;
    bool long_draft_selection_ready_=false;
    int long_target_round_=0;
    bool aligned_seed_request_=false,aligned_logits_=false;
    int hcx_prefill_frontier_=0,proposal_history_base_=0;
    int proposal_width_=0,alignment_width_=0;
    std::array<int,4> proposal_valid_rows_{},alignment_valid_rows_{};
    std::array<std::vector<int>,4> proposal_rows_;
    std::vector<int> proposal_map_;
    std::vector<int> alignment_map_;
    std::vector<int> vocabulary_map_;
    bool graph_memory_baseline_ready_=false;
    std::array<std::size_t,4> graph_memory_baseline_{},graph_residency_{};
    int graph_groups_=0;
    std::unique_ptr<PinnedHostBuffer> ingress_storage_;
    std::unique_ptr<PinnedHostBuffer> alignment_ingress_storage_;
    std::unique_ptr<PinnedHostBuffer> width_storage_;
    unsigned *width_host_=nullptr,*width_device_=nullptr;
    unsigned width_epoch_=0;
    Ingress* ingress_=nullptr;
    mutable bool alignment_pending_=false;
    std::vector<std::unique_ptr<DecodeGraphPeerBridge>> bridges_;
    std::unique_ptr<DecodeGraphDeviceLauncher> graph_launcher_;
    std::map<std::tuple<int,int,int,int,int,bool,bool,bool,ProposalGraphProfile>,std::unique_ptr<Graph>> graphs_;
};

TextDecoder::TextDecoder(std::span<const ModelView> weights,ExecutionContext& execution,int context,int chunk,
                         bool cuda_graph,bool fast_decode,bool optimized_proposals,bool short_dense_attention,
                         bool overlap_short_verifier,bool early_verify,bool hcx_w16,bool mtp_draft_dense_attention,
                         bool mtp_target_dense_attention,bool long_mtp4,int vision_max_tokens,const RamKvOptions& ram_kv,int vision_max_item_tokens,bool cpu_vision,bool dflash_resources,const TextDecoder* shared,bool row_prefill,bool long_df2)
    :impl_(std::make_unique<Impl>(weights,execution,context,chunk,cuda_graph,fast_decode,optimized_proposals,
                                 short_dense_attention,overlap_short_verifier,early_verify,hcx_w16,mtp_draft_dense_attention,
                                 mtp_target_dense_attention,long_mtp4,vision_max_tokens,ram_kv,vision_max_item_tokens,cpu_vision,dflash_resources,shared?shared->impl_.get():nullptr,long_df2)){impl_->row_prefill_=row_prefill;}
TextDecoder::~TextDecoder()=default;
void TextDecoder::reset(std::size_t prompt_tokens,bool greedy_without_logits){impl_->reset(prompt_tokens,greedy_without_logits);}
void TextDecoder::set_vision(const PreparedPrompt& prompt,std::size_t cached_tokens){impl_->set_vision(prompt,cached_tokens);}
bool TextDecoder::prefix_prefill_compatible(std::size_t a,std::size_t b)const noexcept{
    return impl_->prefix_prefill_compatible(a,b);
}
std::size_t TextDecoder::prefix_checkpoint_bytes()const{return impl_->prefix_checkpoint_bytes();}
void TextDecoder::save_prefix_target_logits(std::span<std::byte> image){impl_->save_prefix_target_logits(image);}
std::vector<std::byte> TextDecoder::archive_prefix(int begin,int end){
    std::size_t bytes=0;
    impl_->prefix_range(begin,end,[&](int,auto*,std::size_t n){bytes+=n;});
    std::vector<std::byte> image(bytes);
    impl_->transfer_range<true>(begin,end,image);
    return image;
}
void TextDecoder::replay_prefix(int begin,int end,std::span<const std::byte> data){
    impl_->transfer_range<false>(begin,end,data);
}
void TextDecoder::save_prefix_checkpoint(std::span<std::byte> image){impl_->save_prefix_checkpoint(image);}
void TextDecoder::restore_prefix_checkpoint(int frontier,std::span<const std::byte> image,
                                            std::span<const std::int32_t> prompt,bool greedy_without_logits){
    impl_->restore_prefix_checkpoint(frontier,image,prompt,greedy_without_logits);
}
void TextDecoder::restore_prefix_draft(std::span<const std::byte> image){impl_->restore_prefix_draft(image);}
void TextDecoder::set_proposal_vocabulary(std::span<const std::int32_t> ids){impl_->set_proposal_vocabulary(ids);}
void TextDecoder::prefill(std::span<const std::int32_t> ids,int start){impl_->run(ids,start,false);}
void TextDecoder::verify(std::span<const std::int32_t> ids,int start){impl_->run(ids,start,true);}
bool TextDecoder::dense_external_block()const noexcept{
    return impl_->fully_dense_short_qsa(8,impl_->frontier_);
}
bool TextDecoder::can_pack_external()const noexcept{
    const auto& d=*impl_;
    return d.hcx_request_ && d.packet_graphs_ && d.cuda_graph_ && d.external_gdn_record(8) &&
        (!d.dense_request_ || dense_external_block() || d.frontier_>=ops::kGqaShortDensePositionLimit) && d.chunk_>=64 && d.frontier_+8<=d.capacity_ &&
        d.frontier_+8<=4*ops::kGqaSelectedCompleteGroups*2;
}
std::array<SpeculativeVerification,8> TextDecoder::verify_external_batch(
    std::array<TextDecoder*,8> decoders,const std::array<Tensor,8>& candidates){
    std::array<Impl*,8> lanes;
    auto& leader=*decoders.front()->impl_;
    for(int i=0;i<8;++i){
        auto& d=*decoders[i]->impl_;lanes[i]=&d;
        Tensor packed(static_cast<int*>(leader.rank_[0].b.embedding.data)+i*8,DType::I32,{8,1});
        d.stage_candidates(candidates[i],d.frontier_,packed);
        auto* input=leader.ingress_->ids+3*i;
        input[0]=d.frontier_;input[1]=d.active_gdn_slot_;input[2]=d.next_gdn_base_;
    }
    // The draft head has retired its input. Publish eight candidate rows
    // followed by eight (position, initial slot, next slot) triples.
    std::array<Tensor,4> packed;
    for(int r=0;r<4;++r)packed[r]=Tensor(leader.rank_[r].b.embedding.data,DType::I32,{88});
    leader.set(0);
    CUDA_CHECK(cudaMemcpyAsync(static_cast<int*>(packed[0].data)+64,leader.ingress_->ids,24*sizeof(int),
        cudaMemcpyHostToDevice,leader.execution_.dev[0]->stream));
    ops::broadcast_rank0(packed[0],std::span(packed).subspan(1),leader.execution_,*leader.events_);
    const std::array<int,8> unused{};
    leader.enqueue(unused,leader.frontier_,900,[&]{leader.packed_body(lanes);},nullptr,true,true,{},true);
    leader.sync();
    std::array<SpeculativeVerification,8> results;
    for(int i=0;i<8;++i){
        auto& d=*lanes[i];
        d.aligned_logits_=false;d.pending_=8;d.pending_gdn_record_=true;
        d.last_main_width_=8;d.external_feature_tokens_=8;
        for(int r=0;r<4;++r){
            d.logits_[r]=matrix(d.rank_[r].b.logits,Config::vocabulary/4,8);
            d.hidden_[r]=matrix(d.rank_[r].b.target_hidden,8192,8);
        }
        results[i]={{d.ingress_->proposals,d.ingress_->proposals+7},{d.ingress_->targets,d.ingress_->targets+8}};
    }
    return results;
}
SpeculativeVerification TextDecoder::verify_device_candidates(const Tensor& ids,int start){return impl_->verify_device_candidates(ids,start);}
Tensor TextDecoder::external_features_rank0()const{
    if(!impl_->dflash_resources_ || !impl_->external_feature_tokens_)return {};
    return Tensor(impl_->external_features_.data,impl_->external_features_.dtype,{2048,5,impl_->external_feature_tokens_});
}
std::array<Tensor,8> TextDecoder::project_draft_batch(const std::array<TextDecoder*,8>& lanes,
    const std::array<Tensor,8>& hidden){
    auto& leader=*lanes[0]->impl_;
    constexpr int shard=Config::vocabulary/4,k=ops::kDFlashSelectorCandidates;
    std::array<Tensor,8> gathered;
    std::array<std::array<Tensor,4>,8> input,keys;
    // The packed verifier reserves at least 64 rows. Its embedding and
    // normalization scratch is idle through projection and key selection.
    std::array<Tensor,4> blocks;
    for(int r=0;r<4;++r)
        blocks[r]=Tensor(leader.rank_[r].b.embedding.data,DType::BF16,{2048,56});
    std::array<Tensor,4> parts;
    for(int r=0;r<4;++r)
        parts[r]=Tensor(leader.rank_[r].b.temporary.data,DType::I64,{k,56});
    Tensor joined(leader.rank_[0].b.normalized.data,DType::I64,{4*k,56});
    leader.set(0);
    for(int i=0;i<8;++i){
        auto& d=*lanes[i]->impl_;
        for(int r=0;r<4;++r){
            input[i][r]=blocks[r].slice(1,i*7,7);
            keys[i][r]=parts[r].slice(1,i*7,7);
        }
        copy(hidden[i],input[i][0],leader.execution_.dev[0]->stream);
        gathered[i]=joined.slice(1,i*7,7);
        d.aligned_logits_=false;
    }
    leader.launch_head(maximum_external_verifier_tokens,[&]{
        ops::broadcast_rank0(blocks[0],std::span(blocks).subspan(1),leader.execution_,*leader.events_);
        for(int r=0;r<4;++r){
            leader.set(r);
            auto& rank=leader.rank_[r];
            auto stream=leader.execution_.dev[r]->stream;
            std::array<Tensor,8> x,y;
            for(int i=0;i<8;++i){
                x[i]=input[i][r];
                y[i]=matrix(lanes[i]->impl_->rank_[r].b.logits,shard,7);
            }
            if(rank.weights.head.qtype==QType::W8G128_F16S)
                ops::volta_w8_head_batch(x,rank.weights.head,y,*rank.workspace,stream);
            else for(int i=0;i<8;++i)leader.vocabulary(rank,x[i],nullptr,y[i],stream);
            Tensor ids(static_cast<int*>(rank.b.vocabulary_map.data)+r*shard,DType::I32,{shard});
            for(int i=0;i<8;++i){
                Tensor partial(lanes[i]->impl_->rank_[r].b.external_head_partial.data,DType::I64,
                    {k,(shard+ops::kDFlashSelectorTile-1)/ops::kDFlashSelectorTile,7});
                ops::dflash2_local_topk_mapped(y[i],ids,partial,keys[i][r],stream);
            }
        }
        ops::gather_columns_rank0(joined,parts,leader.execution_,*leader.events_);
    });
    leader.set(0);
    return gathered;
}
Tensor TextDecoder::project_external_head(const Tensor& hidden){return impl_->project_external_head(hidden);}
const ops::PeerEvents& TextDecoder::peer_events()const{
    if(!impl_->events_)throw std::logic_error("Qwen4 peer transport requires a parallel execution domain");
    return *impl_->events_;
}
void TextDecoder::commit_external_batch(const std::array<TextDecoder*,8>& lanes,
    const std::array<int,8>& counts,const std::function<void()>& append,
    std::span<const ExternalAlignment> alignments){
    auto& leader=*lanes[0]->impl_;
    if(alignments.size()!=(leader.mtp_?8:0))throw std::logic_error("invalid DF2 batch alignment count");
    for(int i=0;i<8;++i){
        auto& d=*lanes[i]->impl_;
        if(!d.pending_gdn_record_ || d.pending_!=8 || d.mtp_!=leader.mtp_ || !d.dflash_resources_ ||
           counts[i]<1 || counts[i]>d.pending_ || !lanes[i]->can_pack_external())
            throw std::logic_error("expected packed DF2 commit");
        if(d.mtp_){
            const auto ids=alignments[i].shifted_ids;
            if(ids.size()!=counts[i])throw std::logic_error("invalid shifted DF2 acceptance length");
            d.validate_alignment(ids);
        }
    }
    // The packed verifier has synchronized all four devices. The target
    // records are private, while the companion reads only immutable taps.
    // Preserve ingress[0..2] (position and GDN slots) through replay.
    std::array<cudaStream_t,4> streams;
    for(int r=0;r<4;++r)streams[r]=leader.rank_[r].auxiliary->stream();
    if(!leader.packed_commit_){
        auto graph=std::make_unique<Impl::Graph>();
        std::array<DecodeGraphDeviceCapture,4> devices;
        for(int r=0;r<4;++r)
            devices[r]={leader.execution_.dev[r]->device,streams[r],&graph->local_definition[r]};
        capture_device_graphs(devices,[&]{
            for(int r=0;r<4;++r){
                leader.set(r);
                const auto accepted=leader.rank_[r].b.input_ids.slice(0,0,8);
                ops::GdnCommitBatch batch;
                for(int i=0;i<8;++i){
                    auto& rank=lanes[i]->impl_->rank_[r];
                    batch[i]={rank.gdn_replay.state_table,rank.gdn_replay.records,rank.b.gdn_initial,rank.b.gdn_base};
                }
                ops::gdn_commit_batch(batch,accepted,streams[r]);
                for(int i=0;i<8;++i)
                    Impl::commit_history(lanes[i]->impl_->rank_[r].b,8,accepted.slice(0,i,1),streams[r]);
            }
        });
        for(int r=0;r<4;++r){
            leader.set(r);
            graph->local_executable[r].instantiate(graph->local_definition[r]);
            graph->local_executable[r].upload(streams[r]);
        }
        leader.packed_commit_=std::move(graph);
        const auto free=leader.free_device_bytes();
        for(int r=0;r<4;++r)leader.graph_residency_[r]=leader.graph_memory_baseline_[r]>free[r]?
            leader.graph_memory_baseline_[r]-free[r]:0;
    }
    // Alignment can immediately overwrite the leader's pinned ID prefix.
    // Keep accepted counts disjoint until the caller joins every stream.
    auto* host_counts=leader.ingress_->ids+maximum_external_verifier_tokens;
    std::copy(counts.begin(),counts.end(),host_counts);
    std::array<DecodeGraphDeviceLaunch,4> launches;
    for(int r=0;r<4;++r)launches[r]={&leader.packed_commit_->local_executable[r],streams[r],
        leader.rank_[r].b.input_ids.data,host_counts,8*sizeof(std::int32_t)};
    const auto join=[&]{
        for(int r=0;r<4;++r){
            leader.set(r);
            auto& aux=*leader.rank_[r].auxiliary;
            aux.publish();
            aux.join(leader.execution_.dev[r]->stream);
        }
    };
    try{
        leader.graph_launcher_->launch(launches);
        append();
    }catch(...){join();throw;}
    join();
    // The wait above protects the GDN slot words in ingress and lexical
    // records in ple_key before the MTP graphs reuse both for alignment.
    for(int i=0;i<8;++i){
        auto& d=*lanes[i]->impl_;
        if(d.mtp_){
            const auto& a=alignments[i];
            d.commit_and_align(a.shifted_ids,a.continuing,{},a.history_only,true);
        }else d.finish_target_commit(counts[i]);
    }
}
void TextDecoder::enqueue_external_commit(int accepted,const std::function<void()>& append){
    // Companions without grouped append still commit independently.
    if(!impl_->pending_gdn_record_ || impl_->mtp_ || !impl_->dflash_resources_)
        throw std::logic_error("expected fixed DF2 record commit");
    impl_->commit(accepted,append,true);
}
void TextDecoder::commit(int accepted,const std::function<void()>& append){impl_->commit(accepted,append);}
void TextDecoder::prefill_mtp(std::span<const std::int32_t> ids,int start){impl_->prefill_mtp(ids,start);}
void TextDecoder::begin_mtp_drafts(){impl_->begin_drafts();}
void TextDecoder::draft_mtp(std::int32_t token){impl_->draft(token);}
SpeculativeVerification TextDecoder::propose_and_verify(std::int32_t anchor,int drafts,bool allow_bonus_omission){
    return impl_->propose_and_verify(anchor,drafts,allow_bonus_omission);
}
void TextDecoder::commit_and_align_mtp(std::span<const std::int32_t> ids,bool continuing,const std::function<void()>& append,bool history_only){impl_->commit_and_align(ids,continuing,append,history_only);}
void TextDecoder::synchronize()const{impl_->sync();}
std::span<const Tensor> TextDecoder::logits()const{return std::span(impl_->logits_).first(impl_->ranks_);}
std::span<const std::int32_t> TextDecoder::logit_token_ids()const{
    if(impl_->aligned_logits_)return impl_->alignment_map_;
    if(impl_->logits_[0].ne[0]==248320/impl_->ranks_)return impl_->vocabulary_map_;
    return impl_->proposal_map_;
}
std::vector<std::int32_t> TextDecoder::greedy_ids(){return impl_->greedy();}
void TextDecoder::gather_logits(Tensor& destination){impl_->gather(destination);}
std::span<const Tensor> TextDecoder::hidden()const{return std::span(impl_->hidden_).first(impl_->ranks_);}
DecoderMemory TextDecoder::memory_layout()const noexcept{return impl_->memory_;}
std::size_t TextDecoder::bytes_per_rank()const noexcept{return impl_->memory_.total();}
std::uint64_t TextDecoder::ram_transfer_bytes()const noexcept{
    std::uint64_t bytes=0;for(int r=0;r<impl_->ranks_;++r)bytes+=impl_->rank_[r].allocation.ram_transfer_bytes();return bytes;
}
std::size_t TextDecoder::graph_nodes()const{
    std::size_t nodes=0;for(const auto& [key,graph]:impl_->graphs_){
        nodes+=graph->definition.node_count();for(const auto& local:graph->local_definition)nodes+=local.node_count();
    }
    if(impl_->packed_commit_)
        for(const auto& local:impl_->packed_commit_->local_definition)nodes+=local.node_count();
    for(const auto& graph:impl_->packed_graphs_)if(graph)
        for(const auto& local:graph->local_definition)nodes+=local.node_count();
    for(const auto& graph:impl_->external_head_graphs_)if(graph)nodes+=graph->definition.node_count();
    for(const auto& slot:impl_->wide_graphs_)if(slot.graph)
        for(const auto& local:slot.graph->local_definition)nodes+=local.node_count();
    return nodes;
}
std::array<std::size_t,4> TextDecoder::graph_residency()const noexcept{return impl_->graph_residency_;}
std::size_t TextDecoder::workspace_peak()const noexcept{
    const auto& rank=impl_->rank_[0];
    return rank.workspace->peak_used()+(rank.auxiliary?rank.auxiliary->workspace.peak_used():0);
}
void TextDecoder::reset_workspace_peak()noexcept{
    for(int r=0;r<impl_->ranks_;++r){
        auto& rank=impl_->rank_[r];
        rank.workspace->reset_peak();
        if(rank.auxiliary)rank.auxiliary->workspace.reset_peak();
    }
}
void TextDecoder::set_observer(std::function<void(int,std::string_view,std::span<const Tensor>)> observer){impl_->observer_=std::move(observer);}
} // namespace ninfer::targets::qwen4_35b_a3b
