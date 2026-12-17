#include "targets/qwen4_35b_a3b/impl/dflash.h"
#include "core/decode_graph.h"
#include "core/layout.h"
#include "ninfer/ops/causal_swa.h"
#include "ninfer/ops/dflash2_state.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/prepare_masked_block.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/scalar.h"
#include "ninfer/ops/silu_mul.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::targets::qwen4_35b_a3b {
namespace {
using C=DFlashConfig;
template<class T>struct ProjectionLayer {T query,key,value,output,gate,up,down,attention_conv,mlp_conv;};
template<class T>struct Projections {T feature_projection,selector_hidden;std::array<ProjectionLayer<T>,C::layers> layers;};
struct Persistent {
 Projections<Tensor> statistics;
 std::array<CyclicKVCacheLayerView,C::layers> rings;
 Tensor anchor,length,width,ids,positions,normalized,gate,global_keys,winners,proposals;
 Tensor input,gate_up,up,intermediate;DeviceSpan down_partial,down_gathered;
};
template<class Arena>Persistent allocate_persistent(Arena& arena,int rank,int attention_rank){
 Persistent p;
 p.statistics.feature_projection=arena.alloc(DType::FP32,{3,C::hidden/4});
 for(auto& layer:p.statistics.layers){
  layer.gate=arena.alloc(DType::FP32,{3,C::intermediate/4});layer.up=arena.alloc(DType::FP32,{3,C::intermediate/4});
  layer.down=arena.alloc(DType::FP32,{3,C::hidden});
 }
 if(rank!=0)p.input=arena.alloc(DType::BF16,{C::hidden,C::width});
 p.gate_up=arena.alloc(DType::BF16,{C::intermediate/4,C::width});p.up=arena.alloc(DType::BF16,{C::intermediate/4,C::width});
 p.intermediate=arena.alloc(DType::BF16,{C::intermediate/4,C::width});
 p.down_partial=arena.alloc_bytes(C::hidden*C::width*sizeof(double));
 if(rank==0)p.down_gathered=arena.alloc_bytes(4*C::hidden*C::width*sizeof(double));
 if(rank==attention_rank)for(auto& ring:p.rings){
  ring.k=arena.alloc(DType::BF16,{C::head_dim,C::window,C::kv_heads});ring.v=arena.alloc(DType::BF16,{C::head_dim,C::window,C::kv_heads});
  ring.capacity=ring.padded_capacity=C::window;ring.num_kv_heads=C::kv_heads;ring.head_dim=C::head_dim;ring.lane_capacity=1;
 }
 if(rank!=0)return p;
 p.statistics.selector_hidden=arena.alloc(DType::FP32,{3,C::selector_rank});
 for(auto& layer:p.statistics.layers){
  layer.query=arena.alloc(DType::FP32,{3,C::hidden});layer.key=arena.alloc(DType::FP32,{3,256});
  layer.value=arena.alloc(DType::FP32,{3,256});layer.output=arena.alloc(DType::FP32,{3,C::hidden});
  layer.attention_conv=arena.alloc(DType::FP32,{3,512});layer.mlp_conv=arena.alloc(DType::FP32,{3,512});
 }
 p.anchor=arena.alloc(DType::I32,{1});p.length=arena.alloc(DType::I32,{1});p.width=arena.alloc(DType::I32,{1});
 p.ids=arena.alloc(DType::I32,{C::width});p.positions=arena.alloc(DType::I32,{C::width});
 p.normalized=arena.alloc(DType::BF16,{C::hidden,C::width});p.gate=arena.alloc(DType::BF16,{C::selector_rank,C::drafts});
 p.winners=arena.alloc(DType::I32,{97});p.global_keys=arena.alloc(DType::I64,{C::candidates,C::drafts});p.proposals=arena.alloc(DType::I32,{C::drafts});return p;
}
void check_weight(const Weight& w,int n,int k){
 if(w.qtype!=QType::BF16_CTRL || w.n!=n || w.k!=k || !w.qdata || w.layout!=QuantLayout::Contiguous)throw std::invalid_argument("Qwen4 DFlash requires original contiguous BF16 matrices");
}
void check_projection(const Weight& w,int n,int k){
 if(w.qtype==QType::FP8_E4M3FN_ROW_BF16S && w.layout==QuantLayout::VoltaQpnPrepacked && w.n==n && w.k==k && w.qdata && w.scales)return;
 check_weight(w,n,k);
}
void check_tensor(const Tensor& t,int a,int b=1,int c=1){
 if(t.dtype!=DType::BF16 || !t.data || !t.is_contiguous() || t.ne[0]!=a || t.ne[1]!=b || t.ne[2]!=c || t.ne[3]!=1)throw std::invalid_argument("Qwen4 DFlash tensor does not match original BF16 geometry");
}
void validate(const DFlashWeights& w){
 check_projection(w.feature_projection,C::hidden/4,C::features);check_tensor(w.context_norm,C::hidden);check_tensor(w.output_norm,C::hidden);
 check_weight(w.selector_hidden,C::selector_rank,C::hidden);check_tensor(w.predecessor,C::selector_rank,C::vocabulary);check_tensor(w.successor,C::selector_rank,C::vocabulary);
 for(const auto& l:w.layers){
  check_projection(l.query,C::hidden,C::hidden);check_projection(l.key,256,C::hidden);check_projection(l.value,256,C::hidden);check_projection(l.output,C::hidden,C::hidden);
  check_tensor(l.query_norm,128);check_tensor(l.key_norm,128);check_tensor(l.input_norm,C::hidden);check_tensor(l.post_attention_norm,C::hidden);
  check_projection(l.gate,C::intermediate/4,C::hidden);check_projection(l.up,C::intermediate/4,C::hidden);check_projection(l.down,C::hidden,C::intermediate/4);
  for(const auto* c:{&l.attention_conv,&l.mlp_conv}){check_projection(c->projection,512,C::hidden);check_tensor(c->base,C::hidden,2,2);}
 }
}
// Keep the dry-run allocations identical to method scopes; reserve the largest
// nested Linear/SWA workspace separately because Ops return their own scopes.
std::size_t nested_workspace(int columns){
 std::size_t bytes=ops::causal_swa_workspace_bytes(C::width);
 for(const auto shape:{std::pair{C::hidden,C::features},std::pair{256,C::hidden},std::pair{C::hidden,C::hidden},std::pair{512,C::hidden},std::pair{C::intermediate,C::hidden},std::pair{C::hidden,C::intermediate},std::pair{512,C::features},std::pair{1536,C::hidden},std::pair{512,C::intermediate},std::pair{C::hidden,C::intermediate/4}})
  bytes=std::max({bytes,ops::dflash2_linear_workspace_bytes(shape.first,shape.second,columns),
      ops::dflash2_linear_workspace_bytes(shape.first,shape.second,C::width)});
 return bytes;
}
}
struct DFlash::Impl {
 struct Rank {DFlashWeights weights;WorkspaceArena* work=nullptr;Persistent state;Projections<ops::DFlash2LinearWeight> projections;};
 std::array<Rank,4> rank;
 ExecutionContext& execution;const ops::PeerEvents& events;const Weight embedding;
 DeviceContext& device;WorkspaceArena& work;Persistent& state;const DFlashWeights& weights;const Projections<ops::DFlash2LinearWeight>& projections;
 int length=0;const bool cuda_graph;const int attention_rank;
 std::array<std::optional<DecodeGraphPeerBridge>,3> bridges;
 DecodeGraphDefinition batch_definition;
 DecodeGraphExecutable batch_exec;
 DecodeGraphDefinition graph_definition;DecodeGraphExecutable graph_executable;
 std::array<void*,4> graph_work_base{};std::array<std::size_t,4> graph_work_offset{};
 std::size_t graph_nodes=0,graph_bytes=0,batch_bytes=0;
 Impl(std::span<const DFlashWeights> w,const Weight& e,ExecutionContext& ec,const ops::PeerEvents& ev,
      std::span<DeviceArena*> arena,std::span<WorkspaceArena*> scratch,bool graph,int owner)
  :execution(ec),events(ev),embedding(e),device(ec.primary()),work(*scratch[0]),state(rank[0].state),weights(rank[0].weights),projections(rank[0].projections),cuda_graph(graph),attention_rank(owner){
  for(int r=0;r<4;++r){
   primary(r);auto& local=rank[r];local.weights=w[r];local.work=scratch[r];local.state=allocate_persistent(*arena[r],r,owner);
   const auto prepare=[&](const Weight& weight,const Tensor& stats){return ops::dflash2_prepare_linear_weight(weight,stats,ec.dev[r]->stream);};
   local.projections.feature_projection=prepare(local.weights.feature_projection,local.state.statistics.feature_projection);
   for(int i=0;i<C::layers;++i){const auto& l=local.weights.layers[i];const auto& st=local.state.statistics.layers[i];auto& out=local.projections.layers[i];
    out.gate=prepare(l.gate,st.gate);out.up=prepare(l.up,st.up);out.down=prepare(l.down,st.down);
    if(r==0){out.query=prepare(l.query,st.query);out.key=prepare(l.key,st.key);out.value=prepare(l.value,st.value);out.output=prepare(l.output,st.output);out.attention_conv=prepare(l.attention_conv.projection,st.attention_conv);out.mlp_conv=prepare(l.mlp_conv.projection,st.mlp_conv);}
   }
   if(r==0)local.projections.selector_hidden=prepare(local.weights.selector_hidden,local.state.statistics.selector_hidden);
   if(r && graph)bridges[r-1].emplace(device.device,ec.dev[r]->device);
  }
  // Rank zero appends verified K/V through direct peer writes. Its view
  // borrows the owner's storage and never duplicates the ring.
  if(owner)state.rings=rank[owner].state.rings;
  primary();
 }
 void primary(int r=0)const{CUDA_CHECK(cudaSetDevice(execution.dev[r]->device));}
 template<bool Save>
 void transfer_prefix(std::conditional_t<Save,std::span<std::byte>,std::span<const std::byte>> image,int frontier){
  if(image.size()!=DFlash::prefix_bytes || frontier<=0 || (Save && frontier!=length))
   throw std::logic_error("invalid DF2 prefix frontier");
  sync();
  primary(attention_rank);
  // Keep physical ring order, including the wrapped tail. Before the first
  // wrap only the occupied rows of each head are defined.
  constexpr auto pitch=C::head_dim*sizeof(std::uint16_t);
  const auto bytes=pitch*std::min(frontier,C::window);
  for(const auto& ring:state.rings)for(const auto& plane:{ring.k,ring.v}){
   for(int h=0;h<C::kv_heads;++h){
    auto* ptr=static_cast<std::byte*>(plane.data)+h*plane.nb[2];
    if constexpr(Save)CUDA_CHECK(cudaMemcpyAsync(image.data(),ptr,bytes,cudaMemcpyDeviceToHost,execution.dev[attention_rank]->stream));
    else CUDA_CHECK(cudaMemcpyAsync(ptr,image.data(),bytes,cudaMemcpyHostToDevice,execution.dev[attention_rank]->stream));
    image=image.subspan(C::window*pitch);
   }
  }
  sync();
  if constexpr(!Save){
   length=frontier;
   ops::set_i32_scalar(state.length,length,device.stream);
   ops::set_i32_scalar(state.width,C::width,device.stream);
  }
 }
 void sync()const{for(int r=0;r<4;++r)execution.dev[r]->synchronize();primary();}
 void linear(const Tensor& x,const ops::DFlash2LinearWeight& w,Tensor& out){ops::dflash2_linear(x,w,work,out,device.stream);}
 DFlashProposal proposal()const{return {state.normalized.slice(1,1,C::drafts),state.gate};}
 void attention(const Tensor& q,const Tensor& k,const Tensor& v,Tensor& out,int layer){
    auto& arena=*rank[attention_rank].work;
    auto tile=arena.scope();
    const auto rs=execution.dev[attention_rank]->stream;
    // Every split reads Q, but only the last visible tile reads proposed
    // K/V. Keep the latter on rank zero alongside the merged destination.
    Tensor query=q;
    if(attention_rank){
        query=arena.alloc(DType::BF16,{C::head_dim,C::query_heads,C::width});
        CUDA_CHECK(cudaMemcpyAsync(query.data,q.data,q.bytes(),cudaMemcpyDeviceToDevice,rs));
    }
    ops::causal_swa(query,k,v,state.length,state.rings[layer],arena,out,rs);
 }
 void batch_body(const std::array<Impl*,8>& lanes);
 DFlashProposal propose_body();DFlashProposal run_proposal();
 std::array<Tensor,10> project_context(const Tensor& context){
  auto& p=*this;
  const int width=context.ne[1];
  std::array<Tensor,10> outputs;std::array<ops::DFlash2LinearWeight,10> banks;
  for(int i=0;i<C::layers;++i){
   banks[i*2]=p.projections.layers[i].key;banks[i*2+1]=p.projections.layers[i].value;
   outputs[i*2]=p.work.alloc(DType::BF16,{256,width});outputs[i*2+1]=p.work.alloc(DType::BF16,{256,width});
  }
  ops::dflash2_context_kv(context,banks,p.work,outputs,p.device.stream);
  return outputs;
 }
 void commit_context(const std::array<Tensor,10>& outputs,const Tensor& pos){
  auto& p=*this;
  static_assert(C::eps==1.e-6F && C::theta==1.e7F);
  std::array<Tensor,C::layers> norms;
  for(int i=0;i<C::layers;++i)norms[i]=p.weights.layers[i].key_norm;
  ops::dflash2_commit_context(outputs,norms,pos,p.state.rings,p.device.stream);
 }
 void append_short(const Tensor& context,const Tensor& pos){
  auto scope=work.scope();
  commit_context(project_context(context),pos);
 }
 void feature_projection(const Tensor& input,Tensor& output){
  const int columns=input.ne[1];std::array<Tensor,4> inputs,parts;
  std::array<std::optional<DeviceArena::Scope>,4> scopes;
  for(int r=0;r<4;++r){primary(r);scopes[r].emplace(rank[r].work->scope());inputs[r]=r==0?input:rank[r].work->alloc(DType::BF16,{C::features,columns});parts[r]=rank[r].work->alloc(DType::BF16,{C::hidden/4,columns});}
  ops::broadcast_rank0(input,std::span(inputs).subspan(1),execution,events);
  for(int r=0;r<4;++r){primary(r);ops::dflash2_linear(inputs[r],rank[r].projections.feature_projection,*rank[r].work,parts[r],execution.dev[r]->stream);}
  ops::gather_columns_rank0(output,parts,execution,events);primary();
 }
 void mlp(const Tensor& input,int layer,const Tensor& dynamic,Tensor& residual){
  std::array<Tensor,4> inputs{input},parts;
  for(int r=1;r<4;++r)inputs[r]=rank[r].state.input;
  primary();
  // The broadcast also orders every peer after rank zero's previous join,
  // so no producer can overwrite a partial while it is still being read.
  ops::broadcast_rank0(input,std::span(inputs).subspan(1),execution,events);
  const bool direct=events.direct_peer_access();
  for(int r=0;r<4;++r){
   primary(r);
   auto& local=rank[r];
   const auto stream=execution.dev[r]->stream;
   const auto& l=local.projections.layers[layer];
   ops::dflash2_gate_up(inputs[r],l.gate,l.up,*local.work,local.state.gate_up,local.state.up,stream);
   ops::silu_mul(local.state.gate_up,local.state.up,local.state.intermediate,stream);
   auto partial=local.state.down_partial;
   if(direct){
    partial.data=static_cast<std::byte*>(state.down_gathered.data)+r*partial.bytes;
   }else{
    parts[r]=Tensor(partial.data,DType::U8,{int(partial.bytes),1});
   }
   ops::dflash2_down_partial(local.state.intermediate,l.down,*local.work,partial,stream);
   if(direct && r)CUDA_CHECK(cudaEventRecord(events.inputs_ready(r),stream));
  }
  primary();
  if(direct){
   for(int r=1;r<4;++r)CUDA_CHECK(cudaStreamWaitEvent(device.stream,events.inputs_ready(r),0));
  }else{
   auto gathered=Tensor(state.down_gathered.data,DType::U8,{int(state.down_gathered.bytes),1});
   ops::gather_columns_rank0(gathered,parts,execution,events);
  }
  ops::dflash2_down_join_conv_add(state.down_gathered,dynamic,weights.layers[layer].mlp_conv.base,residual,device.stream);
 }
};
std::size_t DFlash::persistent_bytes(int rank,int owner){if(rank<0 || rank>=4 || owner<0 || owner>=4)throw std::invalid_argument("DFlash rank must be0..3");WorkspaceLayoutBuilder layout;(void)allocate_persistent(layout,rank,owner);return layout.peak_bytes();}
std::size_t DFlash::workspace_bytes(int rank,int chunk){
 if(rank<0 || rank>=4 || chunk<1)throw std::invalid_argument("DFlash requires rank0..3 and a positive context chunk");chunk=std::min(chunk,C::window);
 const auto append_bytes=[&](int columns,bool grouped){
  WorkspaceLayoutBuilder layout;
  if(rank==0){(void)layout.alloc(DType::BF16,{C::features,columns});(void)layout.alloc(DType::BF16,{C::hidden,columns});(void)layout.alloc(DType::BF16,{C::hidden,columns});}
  else (void)layout.alloc(DType::BF16,{C::features,columns});
  (void)layout.alloc(DType::BF16,{C::hidden/4,columns});
  if(rank==0)for(int i=0;i<(grouped?10:3);++i)(void)layout.alloc(DType::BF16,{256,columns});
  return layout.peak_bytes();
 };
 WorkspaceLayoutBuilder proposal;if(rank==0){for(int i=0;i<8;++i)(void)proposal.alloc(DType::BF16,{C::hidden,C::width});(void)proposal.alloc(DType::BF16,{512,C::width});for(int i=0;i<3;++i)(void)proposal.alloc(DType::BF16,{C::intermediate,C::width});}
 return std::max({append_bytes(chunk,false),append_bytes(std::min(chunk,C::width),true),proposal.peak_bytes()})+nested_workspace(std::max(chunk,C::width))+4096;
}
DFlash::DFlash(std::span<const DFlashWeights> w,const Weight& e,ExecutionContext& ec,const ops::PeerEvents& events,
 std::span<DeviceArena*> arena,std::span<WorkspaceArena*> scratch,bool graph,int owner){
 if(owner<0 || owner>=4 || (owner && !events.direct_peer_access()))throw std::invalid_argument("DF2 remote rings require direct peer access");
 if(w.size()!=4 || ec.device_count!=4 || arena.size()!=4 || scratch.size()!=4 || !events.live() || events.ranks()!=4)throw std::invalid_argument("DFlash requires one fixed four-rank execution domain");
 validate(w[0]);check_weight(e,C::vocabulary,C::hidden);
 for(int r=0;r<4;++r){if(!arena[r] || !scratch[r])throw std::invalid_argument("DFlash requires owner arenas on every rank");check_projection(w[r].feature_projection,512,C::features);for(const auto& l:w[r].layers){check_projection(l.gate,1536,2048);check_projection(l.up,1536,2048);check_projection(l.down,2048,1536);}}
 impl_=std::make_unique<Impl>(w,e,ec,events,arena,scratch,graph,owner);reset();
}
DFlash::~DFlash()=default;
void DFlash::save_prefix(std::span<std::byte> image,int frontier){impl_->transfer_prefix<true>(image,frontier);}
void DFlash::restore_prefix(std::span<const std::byte> image,int frontier){impl_->transfer_prefix<false>(image,frontier);}
void DFlash::reset(){auto& p=*impl_;p.primary();p.length=0;ops::set_i32_scalar(p.state.length,0,p.device.stream);ops::set_i32_scalar(p.state.width,C::width,p.device.stream);}
int DFlash::frontier()const noexcept{return impl_->length;}
std::size_t DFlash::graph_node_count()const noexcept{return impl_->graph_nodes+(impl_->batch_exec.ready()?impl_->batch_definition.node_count():0);}
std::size_t DFlash::graph_memory_bytes()const noexcept{return impl_->graph_bytes+impl_->batch_bytes;}
void DFlash::append_batch(const std::array<DFlash*,8>& lanes,const std::array<Tensor,8>& features,
    const std::array<Tensor,8>& positions,const std::array<int,8>& counts){
    auto& p=*lanes[0]->impl_;
    int total=0;
    for(int i=0;i<8;++i){
        if(counts[i]<1 || counts[i]>8 || features[i].numel()!=C::features*8 ||
           !features[i].is_contiguous() || positions[i].numel()!=8 || positions[i].dtype!=DType::I32 ||
           !positions[i].is_contiguous())throw std::logic_error("invalid packed DF2 append");
        total+=counts[i];
    }
    p.primary();
    auto scope=p.work.scope();
    auto image=p.work.alloc(DType::BF16,{C::features,total});
    auto projected=p.work.alloc(DType::BF16,{C::hidden,total});
    auto context=p.work.alloc(DType::BF16,{C::hidden,total});
    std::array<ops::DFlash2FeatureLane,8> inputs;
    for(int i=0;i<8;++i){
        auto& lane=*lanes[i]->impl_;
        inputs[i]={features[i],positions[i],lane.state.length,lane.length,counts[i]};
    }
    ops::dflash2_pack_features(inputs,image,p.device.stream);
    p.feature_projection(image,projected);
    ops::rmsnorm(projected,p.weights.context_norm,C::eps,false,context,p.device.stream);
    const auto projected_kv=p.project_context(context);
    int offset=0;
    for(int i=0;i<8;++i){
        auto& lane=*lanes[i]->impl_;
        std::array<Tensor,10> rows;
        for(int bank=0;bank<10;++bank)rows[bank]=projected_kv[bank].slice(1,offset,counts[i]);
        lane.commit_context(rows,positions[i].slice(0,0,counts[i]));
        lane.length+=counts[i];
        offset+=counts[i];
    }
}

void DFlash::append(const Tensor& features,const Tensor& positions,int count){
 auto& p=*impl_;p.primary();auto scope=p.work.scope();
 const int columns=features.ne[0]==C::hidden && features.ne[1]==5?features.ne[2]:features.ne[1];
 if(!features.data || !features.is_contiguous() || features.numel()!=std::int64_t(C::features)*columns || count<0 || count>columns || positions.dtype!=DType::I32 || !positions.data || !positions.is_contiguous() || positions.numel()!=columns)throw std::invalid_argument("DFlash append requires ordered five-tap rows and absolute positions");
 if(count==0)return;
 const int width=std::min(count,C::window),first=count-width;
 Tensor source=features.view({C::features,columns}).slice(1,first,width);
 Tensor pos=positions.view({columns}).slice(0,first,width);
 Tensor image=p.work.alloc(DType::BF16,{C::features,width}),projected=p.work.alloc(DType::BF16,{C::hidden,width}),context=p.work.alloc(DType::BF16,{C::hidden,width});
 ops::dflash2_bf16_image(source,image,p.device.stream);p.feature_projection(image,projected);
 ops::rmsnorm(projected,p.weights.context_norm,C::eps,false,context,p.device.stream);
 if(width<=C::width){
  p.append_short(context,pos);
 }else{
 for(int i=0;i<C::layers;++i){
  auto layer_scope=p.work.scope();const auto& w=p.weights.layers[i];const auto& projection=p.projections.layers[i];
  Tensor raw=p.work.alloc(DType::BF16,{128,2,width}),key=p.work.alloc(DType::BF16,{128,2,width}),value=p.work.alloc(DType::BF16,{128,2,width});
  auto flat=raw.view({256,width});p.linear(context,projection.key,flat);flat=value.view({256,width});p.linear(context,projection.value,flat);
  ops::rmsnorm(raw,w.key_norm,C::eps,false,key,p.device.stream);ops::rope(pos,128,C::theta,key,p.device.stream);
  ops::dflash2_append_context(key,value,pos,width,p.state.rings[i],p.device.stream);
 }
 }
 p.length+=count;ops::set_i32_scalar(p.state.length,p.length,p.device.stream);
}
DFlashProposal DFlash::propose(std::int32_t anchor,std::int32_t length){
 auto& p=*impl_;p.primary();auto stream=p.device.stream;
 if(length!=p.length || length<0 || length>1048576-C::width || anchor<0 || anchor>=C::vocabulary)throw std::invalid_argument("DFlash proposal frontier differs from appended committed context");
 ops::set_i32_scalar(p.state.anchor,anchor,stream);ops::set_i32_scalar(p.state.length,length,stream);
 return p.run_proposal();
}
DFlashProposal DFlash::propose_device(const Tensor& anchor,const Tensor& length){
 auto& p=*impl_;p.primary();
 for(const auto* value:{&anchor,&length})if(value->dtype!=DType::I32 || !value->data || !value->is_contiguous() || value->numel()!=1)throw std::invalid_argument("DFlash proposal inputs must be contiguous device I32 scalars");
 if(p.length<0 || p.length>1048576-C::width)throw std::invalid_argument("DFlash proposal frontier exceeds complete block capacity");
 if(anchor.data!=p.state.anchor.data)ops::assign_i32_scalar(anchor,p.state.anchor,p.device.stream);
 if(length.data!=p.state.length.data)ops::assign_i32_scalar(length,p.state.length,p.device.stream);
 return p.run_proposal();
}
DFlashProposal DFlash::Impl::run_proposal(){
 primary();if(!cuda_graph)return propose_body();
 bool reusable=graph_executable.ready();for(int r=0;r<4;++r)reusable &= graph_work_base[r]==rank[r].work->base() && graph_work_offset[r]==rank[r].work->used();
 if(reusable){for(int r=1;r<4;++r)bridges[r-1]->gate_launch(execution.dev[r]->stream,device.stream);graph_executable.launch(device.stream);for(int r=1;r<4;++r)bridges[r-1]->gate_followup(execution.dev[r]->stream,device.stream);return proposal();}
 (void)propose_body();sync();graph_executable.reset();graph_definition.reset();graph_nodes=graph_bytes=0;
 std::array<std::size_t,4> before{},after{};std::size_t total;
 for(int r=0;r<4;++r){primary(r);CUDA_CHECK(cudaMemGetInfo(&before[r],&total));}primary();
 std::array<DecodeGraphPeerCapture,3> peers;for(int r=1;r<4;++r)peers[r-1]={&*bridges[r-1],execution.dev[r]->stream};
 graph_definition.capture(device.stream,[&]{(void)propose_body();},peers);graph_executable.instantiate(graph_definition);graph_executable.upload(device.stream);sync();
 for(int r=0;r<4;++r){primary(r);CUDA_CHECK(cudaMemGetInfo(&after[r],&total));graph_bytes+=before[r]>after[r]?before[r]-after[r]:0;graph_work_base[r]=rank[r].work->base();graph_work_offset[r]=rank[r].work->used();}
 graph_nodes=graph_definition.node_count();primary();return proposal();
}
DFlashProposal DFlash::Impl::propose_body(){
 auto& p=*this;p.primary();auto scope=p.work.scope();auto stream=p.device.stream;
 ops::prepare_masked_block(p.state.anchor,p.state.length,p.state.width,C::mask_token,p.state.ids,p.state.positions,stream);
 Tensor residual=p.work.alloc(DType::BF16,{C::hidden,C::width});ops::embedding(p.state.ids,p.embedding,residual,stream);
 for(int i=0;i<C::layers;++i){
  const auto& w=p.weights.layers[i];const auto& projection=p.projections.layers[i];
  {
   auto layer_scope=p.work.scope();
   Tensor hidden=p.work.alloc(DType::BF16,{C::hidden,8}),dynamic=p.work.alloc(DType::BF16,{512,8}),input=p.work.alloc(DType::BF16,{C::hidden,8});
   ops::rmsnorm(residual,w.input_norm,C::eps,false,hidden,stream);p.linear(hidden,projection.attention_conv,dynamic);ops::dflash2_conv_bf16_stages(hidden,dynamic,w.attention_conv.base,0,input,stream);
   Tensor query=p.work.alloc(DType::BF16,{128,16,8}),key=p.work.alloc(DType::BF16,{128,2,8}),value=p.work.alloc(DType::BF16,{128,2,8});
   Tensor attn=p.work.alloc(DType::BF16,{128,16,8});
   auto qflat=query.view({2048,8}),kflat=key.view({256,8}),vflat=value.view({256,8});ops::dflash2_qkv(input,projection.query,projection.key,projection.value,p.work,qflat,kflat,vflat,stream);
   ops::dflash2_normalize_rotate(query,key,w.query_norm,w.key_norm,p.state.positions,stream);
   const int r=p.attention_rank;
   if(r){
       CUDA_CHECK(cudaEventRecord(events.inputs_ready(0),stream));
       primary(r);
       CUDA_CHECK(cudaStreamWaitEvent(execution.dev[r]->stream,events.inputs_ready(0),0));
   }
   attention(query,key,value,attn,i);
   if(r){
       CUDA_CHECK(cudaEventRecord(events.inputs_ready(r),execution.dev[r]->stream));
       primary();
       CUDA_CHECK(cudaStreamWaitEvent(stream,events.inputs_ready(r),0));
   }
   Tensor projected=p.work.alloc(DType::BF16,{C::hidden,8});p.linear(attn.view({C::hidden,8}),projection.output,projected);
   ops::dflash2_conv_bf16_stages_add(projected,dynamic,w.attention_conv.base,residual,stream);
  }
  {
   auto layer_scope=p.work.scope();Tensor hidden=p.work.alloc(DType::BF16,{C::hidden,8}),dynamic=p.work.alloc(DType::BF16,{512,8}),input=p.work.alloc(DType::BF16,{C::hidden,8});
   ops::rmsnorm(residual,w.post_attention_norm,C::eps,false,hidden,stream);p.linear(hidden,projection.mlp_conv,dynamic);ops::dflash2_conv_bf16_stages(hidden,dynamic,w.mlp_conv.base,0,input,stream);
   p.mlp(input,i,dynamic,residual);
  }
 }
 ops::rmsnorm(residual,p.weights.output_norm,C::eps,false,p.state.normalized,stream);
 Tensor hidden=p.state.normalized.slice(1,1,C::drafts);p.linear(hidden,p.projections.selector_hidden,p.state.gate);
 return {hidden,p.state.gate};
}
bool DFlash::supports_batch()const noexcept{
    const auto& p=*impl_;
    if(!p.cuda_graph || !p.events.direct_peer_access() ||
       p.weights.feature_projection.qtype!=QType::FP8_E4M3FN_ROW_BF16S)return false;
    for(const auto& layer:p.weights.layers){
        for(auto* weight:{&layer.query,&layer.key,&layer.value,&layer.output,&layer.gate,&layer.up,
                         &layer.down,&layer.attention_conv.projection,&layer.mlp_conv.projection})
            if(weight->qtype!=QType::FP8_E4M3FN_ROW_BF16S)return false;
    }
    return true;
}
std::array<DFlashProposal,8> DFlash::propose_batch(const std::array<DFlash*,8>& drafts,
    const std::array<int,8>& anchors,const std::array<int,8>& frontiers){
    auto& p=*drafts[0]->impl_;
    if(!p.cuda_graph || !p.events.direct_peer_access())
        throw std::logic_error("DF2 packed proposals require peer writes and CUDA Graphs");
    p.primary();
    std::array<Impl*,8> lanes;
    for(int i=0;i<8;++i){
        auto& lane=*drafts[i]->impl_;
        if(lane.length!=frontiers[i] || anchors[i]<0 || anchors[i]>=C::vocabulary)
            throw std::logic_error("invalid DF2 batch frontier");
        ops::set_i32_scalar(lane.state.anchor,anchors[i],p.device.stream);
        lanes[i]=&lane;
    }
    if(!p.batch_exec.ready()){
        p.sync();
        std::array<std::size_t,4> before{};
        std::size_t total;
        for(int r=0;r<4;++r){p.primary(r);CUDA_CHECK(cudaMemGetInfo(&before[r],&total));}
        p.primary();
        std::array<DecodeGraphPeerCapture,3> peers;
        for(int r=1;r<4;++r)peers[r-1]={&*p.bridges[r-1],p.execution.dev[r]->stream};
        p.batch_definition.capture(p.device.stream,[&]{p.batch_body(lanes);},peers);
        p.batch_exec.instantiate(p.batch_definition);
        p.batch_exec.upload(p.device.stream);
        p.sync();
        for(int r=0;r<4;++r){
            p.primary(r);
            std::size_t free;
            CUDA_CHECK(cudaMemGetInfo(&free,&total));
            if(before[r]>free)p.batch_bytes+=before[r]-free;
        }
        p.primary();
    }
    for(int r=1;r<4;++r)p.bridges[r-1]->gate_launch(p.execution.dev[r]->stream,p.device.stream);
    p.primary();
    p.batch_exec.launch(p.device.stream);
    for(int r=1;r<4;++r)p.bridges[r-1]->gate_followup(p.execution.dev[r]->stream,p.device.stream);
    std::array<DFlashProposal,8> results;
    for(int i=0;i<8;++i)results[i]=lanes[i]->proposal();
    return results;
}

void DFlash::Impl::batch_body(const std::array<Impl*,8>& lanes){
    primary();
    auto scope=work.scope();
    const auto stream=device.stream;
    const auto plane=[&](int rows){return work.alloc(DType::BF16,{rows,64});};
    const auto part=[](const Tensor& t,int i){return t.slice(1,i*8,8);};
    auto residual=plane(C::hidden),hidden=plane(C::hidden),dynamic=plane(512),input=plane(C::hidden);
    for(int i=0;i<8;++i){
        auto& s=lanes[i]->state;
        ops::prepare_masked_block(s.anchor,s.length,s.width,C::mask_token,s.ids,s.positions,stream);
        auto out=part(residual,i);
        ops::embedding(s.ids,embedding,out,stream);
    }
    for(int layer=0;layer<C::layers;++layer){
        const auto& w=weights.layers[layer];
        const auto& proj=projections.layers[layer];
        const auto prepare=[&](const Tensor& norm,const auto& conv,const Tensor& base){
            ops::rmsnorm(residual,norm,C::eps,false,hidden,stream);
            linear(hidden,conv,dynamic);
            ops::dflash2_conv_bf16_stages(hidden,dynamic,base,0,input,stream);
        };
        prepare(w.input_norm,proj.attention_conv,w.attention_conv.base);
        {
            auto attention_scope=work.scope();
            auto q=plane(2048),k=plane(256),v=plane(256),attended=plane(2048);
            ops::dflash2_qkv(input,proj.query,proj.key,proj.value,work,q,k,v,stream);
            std::array<Tensor,8> positions;
            for(int i=0;i<8;++i)positions[i]=lanes[i]->state.positions;
            ops::dflash2_normalize_rotate_batch(q,k,w.query_norm,w.key_norm,positions,stream);
            // Publish normalized tiles before peers read the Q/K/V buffers.
            CUDA_CHECK(cudaEventRecord(events.inputs_ready(0),stream));
            for(int r=3;r>=0;--r){
                primary(r);
                auto rs=execution.dev[r]->stream;
                if(r)CUDA_CHECK(cudaStreamWaitEvent(rs,events.inputs_ready(0),0));
                for(int i=0;i<8;++i){
                    if(lanes[i]->attention_rank!=r)continue;
                    auto out=part(attended,i).view({128,16,8});
                    lanes[i]->attention(part(q,i).view({128,16,8}),part(k,i).view({128,2,8}),
                        part(v,i).view({128,2,8}),out,layer);
                }
                if(r)CUDA_CHECK(cudaEventRecord(events.inputs_ready(r),rs));
            }
            for(int r=1;r<4;++r)CUDA_CHECK(cudaStreamWaitEvent(stream,events.inputs_ready(r),0));
            linear(attended,proj.output,hidden);
            ops::dflash2_conv_bf16_stages_add(hidden,dynamic,w.attention_conv.base,residual,stream);
        }
        prepare(w.post_attention_norm,proj.mlp_conv,w.mlp_conv.base);
        std::array<std::optional<DeviceArena::Scope>,4> scopes;
        std::array<Tensor,4> inputs{input};
        for(int r=0;r<4;++r){
            scopes[r].emplace(rank[r].work->scope());
            if(r)inputs[r]=rank[r].work->alloc(DType::BF16,{2048,64});
        }
        ops::broadcast_rank0(input,std::span(inputs).subspan(1),execution,events);
        for(int r=0;r<4;++r){
            primary(r);
            auto& local=rank[r];
            const auto& l=local.projections.layers[layer];
            auto& arena=*local.work;
            const auto rs=execution.dev[r]->stream;
            auto gate=arena.alloc(DType::BF16,{1536,64}),up=arena.alloc(DType::BF16,{1536,64});
            auto intermediate=arena.alloc(DType::BF16,{1536,64});
            ops::dflash2_gate_up(inputs[r],l.gate,l.up,arena,gate,up,rs);
            ops::silu_mul(gate,up,intermediate,rs);
            std::array<DeviceSpan,8> planes;
            for(int i=0;i<8;++i){
                const auto bytes=local.state.down_partial.bytes;
                planes[i]={static_cast<std::byte*>(lanes[i]->state.down_gathered.data)+r*bytes,bytes};
            }
            ops::dflash2_down_batch(intermediate,l.down,arena,planes,rs);
            if(r)CUDA_CHECK(cudaEventRecord(events.inputs_ready(r),rs));
        }
        primary();
        for(int r=1;r<4;++r)CUDA_CHECK(cudaStreamWaitEvent(stream,events.inputs_ready(r),0));
        std::array<DeviceSpan,8> gathered;
        for(int i=0;i<8;++i)gathered[i]=lanes[i]->state.down_gathered;
        ops::dflash2_down_join_conv_batch(gathered,dynamic,w.mlp_conv.base,residual,stream);
    }
    for(int i=0;i<8;++i){
        auto& s=lanes[i]->state;
        ops::rmsnorm(part(residual,i),weights.output_norm,C::eps,false,s.normalized,stream);
        linear(s.normalized.slice(1,1,C::drafts),projections.selector_hidden,s.gate);
    }
}
Tensor DFlash::select(const Tensor& keys){auto& p=*impl_;p.primary();ops::dflash2_select_candidates(keys,p.state.gate,p.weights.predecessor,p.weights.successor,p.state.anchor,p.state.global_keys,p.state.winners,p.state.proposals,p.device.stream);return p.state.proposals;}
}
