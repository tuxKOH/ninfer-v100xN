#include "ninfer/ops/dflash2_state.h"
#include "core/layout.h"
#include "ops/linear/fp8/fp8_format.h"
#include "ops/linear/fp8/fp8_launch.h"
#include "ops/linear/bf16/bf16_launch.h"
#include <stdexcept>
#include <utility>
namespace ninfer::ops {
namespace {
bool geometry(int n,int k){return (n==2048 && k==1536) || (k==2048 && (n==256 || n==512 || n==1536 || n==2048 || n==6144)) || ((n==512 || n==2048) && (k==6144 || k==10240));}
void require_weight(const Weight& w){
 if(w.qtype==QType::FP8_E4M3FN_ROW_BF16S){detail::validate_fp8_weight(w,"DF2 FP8");if(!geometry(w.n,w.k) || w.layout!=QuantLayout::VoltaQpnPrepacked)throw std::invalid_argument("DF2 FP8 requires registered offline QPN weights");return;}
 if(!geometry(w.n,w.k) || w.qtype!=QType::BF16_CTRL || w.layout!=QuantLayout::Contiguous || !w.qdata)
  throw std::invalid_argument("dflash2_linear requires a registered original contiguous BF16 matrix");
}
void require_statistics(const Tensor& t,int rows){
 if(t.dtype!=DType::FP32 || !t.data || !t.is_contiguous() || t.ne[0]!=3 || t.ne[1]!=rows || t.ne[2]!=1 || t.ne[3]!=1)
  throw std::invalid_argument("dflash2_linear requires its prepared FP32 [3,N] row statistics");
}
}
DFlash2LinearWeight dflash2_prepare_linear_weight(const Weight& w,Tensor statistics,cudaStream_t stream){
 require_weight(w);require_statistics(statistics,w.n);
#ifdef NINFER_VOLTA_BUILD
 if(w.qtype==QType::BF16_CTRL)detail::prepare_bf16_dflash_sm70(w,statistics,stream);
#else
 throw std::invalid_argument("dflash2_linear is an SM70 companion projection");
#endif
 return {w,statistics};
}
std::size_t dflash2_linear_workspace_bytes(int n,int k,int tokens){
 if(!geometry(n,k) || tokens<1 || tokens>2048)throw std::invalid_argument("dflash2_linear requires a registered Qwen4 companion geometry and T1..2048");
 WorkspaceLayoutBuilder layout;(void)layout.alloc(DType::FP16,{k,tokens});(void)layout.alloc(DType::I32,{3,tokens});(void)layout.alloc(DType::I32,{k,tokens});return layout.peak_bytes();
}
void dflash2_linear(const Tensor& x,const DFlash2LinearWeight& prepared,WorkspaceArena& workspace,Tensor& y,cudaStream_t stream){
 const auto& w=prepared.original;require_weight(w);require_statistics(prepared.row_statistics,w.n);
 (void)dflash2_linear_workspace_bytes(w.n,w.k,x.ne[1]);
 if(x.dtype!=DType::BF16 || y.dtype!=DType::BF16 || !x.data || !y.data || !x.is_contiguous() || !y.is_contiguous() || x.ne[0]!=w.k || y.ne[0]!=w.n || x.ne[1]!=y.ne[1] || x.ne[2]!=1 || x.ne[3]!=1 || y.ne[2]!=1 || y.ne[3]!=1 || x.data==y.data)throw std::invalid_argument("dflash2_linear requires disjoint original BF16 operands");
#ifdef NINFER_VOLTA_BUILD
 if(w.qtype==QType::FP8_E4M3FN_ROW_BF16S)detail::launch_fp8_dflash_sm70(x,w,y,workspace,stream);
 else if(x.ne[1]<=32)detail::launch_bf16_dflash_sm70(x,w,prepared.row_statistics,y,workspace,stream);
 else detail::launch_bf16_cutlass_sm70(x,w,y,&workspace,stream);
#else
 throw std::invalid_argument("dflash2_linear is an SM70 companion projection");
#endif
}
void dflash2_qkv(const Tensor& x,const DFlash2LinearWeight& q,const DFlash2LinearWeight& k,
 const DFlash2LinearWeight& v,WorkspaceArena& workspace,Tensor& qo,Tensor& ko,Tensor& vo,cudaStream_t stream){
 for(const auto* w:{&q,&k,&v}){require_weight(w->original);require_statistics(w->row_statistics,w->original.n);}
 if(q.original.n!=2048 || k.original.n!=256 || v.original.n!=256 || q.original.k!=2048 || k.original.k!=2048 || v.original.k!=2048 || q.original.qtype!=k.original.qtype || q.original.qtype!=v.original.qtype)throw std::invalid_argument("dflash2_qkv requires one registered Q2048/KV256 projection profile");
 if(x.dtype!=DType::BF16 || !x.data || !x.is_contiguous() || x.ne[0]!=2048 || x.ne[2]!=1 || x.ne[3]!=1)throw std::invalid_argument("dflash2_qkv requires BF16 H2048 input");
 (void)dflash2_linear_workspace_bytes(2048,2048,x.ne[1]);
 for(const auto& item:{std::pair{&qo,2048},std::pair{&ko,256},std::pair{&vo,256}}){const auto& y=*item.first;if(y.dtype!=DType::BF16 || !y.data || !y.is_contiguous() || y.ne[0]!=item.second || y.ne[1]!=x.ne[1] || y.ne[2]!=1 || y.ne[3]!=1 || y.data==x.data)throw std::invalid_argument("dflash2_qkv requires disjoint BF16 projection outputs");}
 if(qo.data==ko.data || qo.data==vo.data || ko.data==vo.data)throw std::invalid_argument("dflash2_qkv output planes overlap");
#ifdef NINFER_VOLTA_BUILD
 if(q.original.qtype==QType::FP8_E4M3FN_ROW_BF16S)detail::launch_fp8_dflash_qkv_sm70(x,q.original,k.original,v.original,qo,ko,vo,workspace,stream);
 else{dflash2_linear(x,q,workspace,qo,stream);dflash2_linear(x,k,workspace,ko,stream);dflash2_linear(x,v,workspace,vo,stream);}
#else
 throw std::invalid_argument("dflash2_qkv is an SM70 companion projection");
#endif
}
void dflash2_context_kv(const Tensor& x,const std::array<DFlash2LinearWeight,10>& weights,
 WorkspaceArena& workspace,std::array<Tensor,10>& output,cudaStream_t stream){
 if(x.dtype!=DType::BF16 || !x.data || !x.is_contiguous() || x.ne[0]!=2048 ||
    x.ne[1]<1 || x.ne[1]>64 || x.ne[2]!=1 || x.ne[3]!=1)
  throw std::invalid_argument("DF2 context K/V requires BF16 H2048 T1..64");
 std::array<Weight,10> banks;
 for(int i=0;i<10;++i){
  const auto& w=weights[i];require_weight(w.original);require_statistics(w.row_statistics,256);
  auto& y=output[i];
  if(w.original.n!=256 || w.original.k!=2048 || w.original.qtype!=weights[0].original.qtype ||
     y.dtype!=DType::BF16 || !y.data || !y.is_contiguous() || y.ne[0]!=256 ||
     y.ne[1]!=x.ne[1] || y.ne[2]!=1 || y.ne[3]!=1 || y.data==x.data)
   throw std::invalid_argument("DF2 context K/V requires ten disjoint N256 outputs and one projection profile");
  for(int j=0;j<i;++j)if(output[j].data==y.data)
   throw std::invalid_argument("DF2 context K/V output planes overlap");
  banks[i]=w.original;
 }
#ifdef NINFER_VOLTA_BUILD
 if(banks[0].qtype==QType::FP8_E4M3FN_ROW_BF16S)
  detail::launch_fp8_dflash_context_kv_sm70(x,banks,output,workspace,stream);
 else for(int i=0;i<10;++i)dflash2_linear(x,weights[i],workspace,output[i],stream);
#else
 throw std::invalid_argument("DF2 context K/V requires SM70");
#endif
}
void dflash2_down_partial(const Tensor& x,const DFlash2LinearWeight& prepared,
 WorkspaceArena& workspace,DeviceSpan partial,cudaStream_t stream){
 const auto& w=prepared.original;require_weight(w);require_statistics(prepared.row_statistics,w.n);
 if(w.n!=2048 || w.k!=1536 || x.dtype!=DType::BF16 || !x.data || !x.is_contiguous() || x.ne[0]!=1536 || x.ne[1]<1 || x.ne[1]>8 || x.ne[2]!=1 || x.ne[3]!=1 || !partial.data || partial.bytes!=std::size_t(2048)*x.ne[1]*sizeof(double) || (reinterpret_cast<std::uintptr_t>(partial.data)&15U))
  throw std::invalid_argument("DF2 down partial requires BF16 K1536 T1..8 and aligned FP64 N2048 words");
#ifdef NINFER_VOLTA_BUILD
 if(w.qtype==QType::FP8_E4M3FN_ROW_BF16S)detail::launch_fp8_dflash_down_partial_sm70(x,w,{&partial,1},workspace,stream);
 else detail::launch_bf16_dflash_down_partial_sm70(x,w,prepared.row_statistics,partial,workspace,stream);
#else
 throw std::invalid_argument("DF2 down partial requires SM70");
#endif
}
void dflash2_down_batch(const Tensor& x,const DFlash2LinearWeight& prepared,
 WorkspaceArena& workspace,const std::array<DeviceSpan,8>& partial,cudaStream_t stream){
 const auto& w=prepared.original;
 require_weight(w);require_statistics(prepared.row_statistics,w.n);
 if(w.qtype!=QType::FP8_E4M3FN_ROW_BF16S || w.n!=2048 || w.k!=1536 ||
    x.dtype!=DType::BF16 || !x.data || !x.is_contiguous() || x.ne[0]!=1536 ||
    x.ne[1]!=64 || x.numel()!=1536*64)
  throw std::invalid_argument("DF2 FP8 batch requires BF16 [1536,64]");
 for(const auto& plane:partial)
  if(!plane.data || plane.bytes!=2048*8*sizeof(double) || (reinterpret_cast<std::uintptr_t>(plane.data)&15U))
   throw std::invalid_argument("DF2 batch requires eight aligned FP64 partial planes");
#ifdef NINFER_VOLTA_BUILD
 detail::launch_fp8_dflash_down_partial_sm70(x,w,partial,workspace,stream);
#else
 throw std::invalid_argument("DF2 down batch requires SM70");
#endif
}
void dflash2_gate_up(const Tensor& x,const DFlash2LinearWeight& gate,const DFlash2LinearWeight& up,
 WorkspaceArena& workspace,Tensor& go,Tensor& uo,cudaStream_t stream){
 for(const auto* w:{&gate,&up}){require_weight(w->original);require_statistics(w->row_statistics,w->original.n);}
 if(gate.original.n!=1536 || up.original.n!=1536 || gate.original.k!=2048 || up.original.k!=2048 || gate.original.qtype!=up.original.qtype)
  throw std::invalid_argument("dflash2_gate_up requires one registered I1536/K2048 projection profile");
 if(x.dtype!=DType::BF16 || !x.data || !x.is_contiguous() || x.ne[0]!=2048 || x.ne[2]!=1 || x.ne[3]!=1)
  throw std::invalid_argument("dflash2_gate_up requires BF16 H2048 input");
 (void)dflash2_linear_workspace_bytes(1536,2048,x.ne[1]);
 for(const auto* y:{&go,&uo})if(y->dtype!=DType::BF16 || !y->data || !y->is_contiguous() || y->ne[0]!=1536 || y->ne[1]!=x.ne[1] || y->ne[2]!=1 || y->ne[3]!=1 || y->data==x.data)
  throw std::invalid_argument("dflash2_gate_up requires disjoint BF16 projection outputs");
 if(go.data==uo.data)throw std::invalid_argument("dflash2_gate_up output planes overlap");
#ifdef NINFER_VOLTA_BUILD
 if(gate.original.qtype==QType::FP8_E4M3FN_ROW_BF16S)
  detail::launch_fp8_dflash_gate_up_sm70(x,gate.original,up.original,go,uo,workspace,stream);
 else{dflash2_linear(x,gate,workspace,go,stream);dflash2_linear(x,up,workspace,uo,stream);}
#else
 throw std::invalid_argument("dflash2_gate_up is an SM70 companion projection");
#endif
}

}
