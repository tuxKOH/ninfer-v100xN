#include "ops/linear/fp8/fp8_launch.h"
#include "core/device.h"
#include "ops/common/volta_mma.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {
// The delivered QPN byte image contains exact E4M3FN codes. Decode the
// represented value, including all fourteen finite subnormals, into a normal
// FP16 instruction operand. Multiplication by 2^8 after the usual bit map is
// exact for this complete finite set and avoids Volta FP16 input FTZ.
__device__ __forceinline__ unsigned decode_pair(unsigned codes){
 const unsigned a=codes&255U,b=(codes>>8)&255U;
 const unsigned packed=((a&128U)<<8)|((a&127U)<<7)|((b&128U)<<24)|((b&127U)<<23);
 const __half2 small=*reinterpret_cast<const __half2*>(&packed);
 const __half2 value=__hmul2(small,__float2half2_rn(256.F));
 return *reinterpret_cast<const unsigned*>(&value);
}
__device__ __forceinline__ float code_value(unsigned code){
 const unsigned exponent=(code>>3)&15U,mantissa=code&7U;
 const float value=exponent?ldexpf(1.F+mantissa*.125F,int(exponent)-7):mantissa*0x1p-9F;
 return code&128U?-value:value;
}
__device__ __forceinline__ std::int64_t packed_offset(int row,int col,int k){
 const int lane=(row&3)|(((row>>3)&3)<<2)|((row&4)<<2);
 return (((static_cast<std::int64_t>(row/32)*(k/128)+col/128)*8+(col%128)/16)*32+lane)*16+col%16;
}
// A finite BF16 magnitude has binary exponent in [-133,127]. Both
// directions of the activation shift therefore fit a normal FP64 power
// of two. Products stay normal in FP64 for every nonzero finite input.
__device__ __forceinline__ double activation_scale(int shift){
 return __hiloint2double((shift+1023)<<20,0);
}
__global__ void prepare_input(const __nv_bfloat16* input,__half* image,int* metadata,int* lost_columns,int k){
 const int token=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid/32;
 float maximum=0;unsigned nonfinite=0;
 const auto* source=input+static_cast<std::int64_t>(token)*k;
 // The common 2048-wide row takes one vector per thread.
 const bool vector_row=(k==2048 || k==1536) && (reinterpret_cast<std::uintptr_t>(source)&15U)==0;
 uint4 packed;
 const bool active=tid*8<k;
 if(vector_row && active)packed=__ldg(reinterpret_cast<const uint4*>(source)+tid);
 const auto* values=reinterpret_cast<const __nv_bfloat16*>(&packed);
 if(vector_row){
  if(active){
#pragma unroll
  for(int i=0;i<8;++i){
   const float value=fabsf(__bfloat162float(values[i]));
   maximum=fmaxf(maximum,value);nonfinite|=!isfinite(value);
  }
  }
 }else for(int col=tid;col<k;col+=256){
  const float value=fabsf(__bfloat162float(source[col]));
  maximum=fmaxf(maximum,value);nonfinite|=!isfinite(value);
 }
 for(int d=16;d;d/=2){maximum=fmaxf(maximum,__shfl_down_sync(0xffffffffU,maximum,d));nonfinite|=__shfl_down_sync(0xffffffffU,nonfinite,d);}
 __shared__ float maxima[8];__shared__ unsigned flags[8];__shared__ int exponent;
 if(!lane){maxima[warp]=maximum;flags[warp]=nonfinite;}__syncthreads();
 if(!tid){maximum=0;for(int w=0;w<8;++w)maximum=fmaxf(maximum,maxima[w]);
  // Maximize normal FP16 activation range. Finite E4M3 operands are at
  // most448, so even K10240 partials stay well inside FP32 range.
  exponent=maximum>0 && isfinite(maximum)?15-ilogbf(maximum):0;
  metadata[token*3]=exponent;metadata[token*3+1]=0;metadata[token*3+2]=flags[0]|flags[1]|flags[2]|flags[3]|flags[4]|flags[5]|flags[6]|flags[7];
 }__syncthreads();
 const double scale=activation_scale(exponent);
 auto convert=[&](int col,float original){
  __half converted=__double2half(double(original)*scale);
  if(original!=0 && isfinite(original) && fabsf(__half2float(converted))<0x1p-14F){
   const int index=atomicAdd(metadata+token*3+1,1);
   lost_columns[static_cast<std::int64_t>(token)*k+index]=col;
   converted=__float2half_rn(0.F);
  }
  return converted;
 };
 auto* dest=image+static_cast<std::int64_t>(token)*k;
 if(vector_row){
  if(!active)return;
  uint4 result;
#pragma unroll
  for(int i=0;i<8;++i)
   reinterpret_cast<__half*>(&result)[i]=convert(tid*8+i,__bfloat162float(values[i]));
  reinterpret_cast<uint4*>(dest)[tid]=result;
 }else{
  for(int col=tid;col<k;col+=256)dest[col]=convert(col,__bfloat162float(source[col]));
 }
}
struct ContextKvBanks {
 const std::uint8_t* codes[10];const __nv_bfloat16* scales[10];__nv_bfloat16* output[10];
};
// K2048 uses one warp per K128 group. Pair consecutive groups before
// adding them to preserve the eight-part projection reduction order.
template<int Warps>
__device__ __forceinline__ float reduce_projection(const float (&partial)[Warps][8][32],int at){
 float value=0;
#pragma unroll
 for(int p=0;p<8;++p){
  if constexpr(Warps==16)value+=partial[2*p][at/32][at%32]+partial[2*p+1][at/32][at%32];
  else value+=partial[p][at/32][at%32];
 }
 return value;
}
struct PartialPlanes { double* data[8]; };
template<int Warps,bool Fused=false,bool GateUp=false,bool Partial=false,bool ContextKv=false>
__global__ __launch_bounds__(Warps*32,2) void narrow_projection(
 const __nv_bfloat16* original,const __half* image,const int* metadata,const int* lost_columns,
 const std::uint8_t* codes,const __nv_bfloat16* scales,__nv_bfloat16* output,int n,int k,int tokens,
 const std::uint8_t* key_codes=nullptr,const __nv_bfloat16* key_scales=nullptr,__nv_bfloat16* key_output=nullptr,
 const std::uint8_t* value_codes=nullptr,const __nv_bfloat16* value_scales=nullptr,__nv_bfloat16* value_output=nullptr,PartialPlanes planes={},ContextKvBanks context={}){
 const int linear_tile=blockIdx.y*gridDim.x+blockIdx.x;
 const int stripe=tokens==64?linear_tile%8:blockIdx.y;
 int tile=tokens==64?linear_tile/8:blockIdx.x;
 static_assert(!(Fused && GateUp));
 if constexpr(Fused){if(tile>=64){const bool value=tile>=72;tile-=value?72:64;n=256;codes=value?value_codes:key_codes;scales=value?value_scales:key_scales;output=value?value_output:key_output;}}
 if constexpr(GateUp){if(tile>=n/32){tile-=n/32;codes=key_codes;scales=key_scales;output=key_output;}}
 if constexpr(ContextKv){const int bank=tile/8;tile%=8;n=256;codes=context.codes[bank];scales=context.scales[bank];output=context.output[bank];}
 const int tid=threadIdx.x,lane=tid&31,warp=tid/32,quad=(lane>>2)&3;
 const int r=(lane&3)+((lane&16)?4:0);
 if constexpr(Warps==16)k=2048;
 const int first=stripe*8,groups=k/128,base=groups/Warps,extra=groups%Warps;
 const int begin=warp*base+min(warp,extra),end=begin+base+(warp<extra);
 float sums[8]={};
 for(int group=begin;group<end;++group){float product[8]={};
#pragma unroll 4
  for(int step=0;step<8;++step){
   const auto offset=(((static_cast<std::int64_t>(tile)*groups+group)*8+step)*32+lane)*16;
   const uint4 raw=__ldg(reinterpret_cast<const uint4*>(codes+offset));
   const unsigned words[4]={raw.x,raw.y,raw.z,raw.w};unsigned weight[8];
#pragma unroll
   for(int item=0;item<4;++item){weight[item*2]=decode_pair(words[item]);weight[item*2+1]=decode_pair(words[item]>>16);}
   uint4 a0=make_uint4(0,0,0,0),a1=make_uint4(0,0,0,0);
   if(first+r<tokens){const auto* src=image+static_cast<std::int64_t>(first+r)*k+group*128+step*16;a0=__ldg(reinterpret_cast<const uint4*>(src));a1=__ldg(reinterpret_cast<const uint4*>(src+8));}
   volta_mma_qp_n(product,a0.x,a0.y,weight[0],weight[1]);volta_mma_qp_n(product,a0.z,a0.w,weight[2],weight[3]);volta_mma_qp_n(product,a1.x,a1.y,weight[4],weight[5]);volta_mma_qp_n(product,a1.z,a1.w,weight[6],weight[7]);
  }
#pragma unroll
  for(int item=0;item<8;++item)sums[item]+=product[item];
 }
 __shared__ float partial[Warps][8][32];
#pragma unroll
 for(int item=0;item<8;++item){const int token=(item&2)|((lane&16)?4:0)|(lane&1),row=(item&1)+(((lane>>1)&1)<<1)+((item>>2)<<2);partial[warp][token][quad*8+row]=sums[item];}
 __shared__ int fallback_count;__shared__ unsigned short fallback[256];if(!tid)fallback_count=0;__syncthreads();
 for(int at=tid;at<256;at+=Warps*32){const int token=first+at/32,row=tile*32+at%32;if(token>=tokens)continue;
  float value=reduce_projection(partial,at);
  const double represented=double(value)*activation_scale(-metadata[token*3])*double(__bfloat162float(scales[row]));
  if(!metadata[token*3+1] && !metadata[token*3+2] && isfinite(represented)){
   if constexpr(Partial)planes.data[stripe][(token-first)*n+row]=represented;
   else output[static_cast<std::int64_t>(token)*n+row]=__float2bfloat16_rn(float(represented));
  }
  else fallback[atomicAdd(&fallback_count,1)]=static_cast<unsigned short>(at);
 }
 __syncthreads();
 for(int item=warp;item<fallback_count;item+=Warps){
  const int at=fallback[item],token=first+at/32,row=tile*32+at%32;
  const bool complete=metadata[token*3+2]!=0;
  const int count=complete?k:metadata[token*3+1];
  double correction=0;
  for(int index=lane;index<count;index+=32){
   const int col=complete?index:lost_columns[static_cast<std::int64_t>(token)*k+index];
   correction+=double(__bfloat162float(original[static_cast<std::int64_t>(token)*k+col]))*code_value(codes[packed_offset(row,col,k)]);
  }
  for(int d=16;d;d/=2)correction+=__shfl_down_sync(0xffffffffU,correction,d);
  if(!lane){
   float represented=reduce_projection(partial,at);
   const double exact=complete?correction:double(represented)*activation_scale(-metadata[token*3])+correction;
   const double result=exact*double(__bfloat162float(scales[row]));
   if constexpr(Partial)planes.data[stripe][(token-first)*n+row]=result;
   else output[static_cast<std::int64_t>(token)*n+row]=__float2bfloat16_rn(float(result));
  }
 }
}


}
void launch_fp8_dflash_sm70(const Tensor& x,const Weight& weight,Tensor& y,WorkspaceArena& workspace,cudaStream_t stream){
 auto scope=workspace.scope();auto image=workspace.alloc(DType::FP16,{weight.k,x.ne[1]});auto metadata=workspace.alloc(DType::I32,{3,x.ne[1]});auto lost=workspace.alloc(DType::I32,{weight.k,x.ne[1]});
  prepare_input<<<x.ne[1],256,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),static_cast<__half*>(image.data),static_cast<int*>(metadata.data),static_cast<int*>(lost.data),weight.k);
  if(weight.k==2048 && x.ne[1]<=8)narrow_projection<16><<<dim3(weight.n/32,(x.ne[1]+7)/8),512,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),static_cast<const __half*>(image.data),static_cast<const int*>(metadata.data),static_cast<const int*>(lost.data),static_cast<const std::uint8_t*>(weight.qdata),static_cast<const __nv_bfloat16*>(weight.scales),static_cast<__nv_bfloat16*>(y.data),weight.n,weight.k,x.ne[1]);
  else narrow_projection<8><<<dim3(weight.n/32,(x.ne[1]+7)/8),256,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),static_cast<const __half*>(image.data),static_cast<const int*>(metadata.data),static_cast<const int*>(lost.data),static_cast<const std::uint8_t*>(weight.qdata),static_cast<const __nv_bfloat16*>(weight.scales),static_cast<__nv_bfloat16*>(y.data),weight.n,weight.k,x.ne[1]);
 CUDA_CHECK(cudaGetLastError());
}
}

namespace ninfer::ops::detail {
void launch_fp8_dflash_context_kv_sm70(const Tensor& x,const std::array<Weight,10>& weights,
 std::array<Tensor,10>& output,WorkspaceArena& workspace,cudaStream_t stream){
 auto scope=workspace.scope();auto image=workspace.alloc(DType::FP16,{2048,x.ne[1]});auto metadata=workspace.alloc(DType::I32,{3,x.ne[1]});auto lost=workspace.alloc(DType::I32,{2048,x.ne[1]});
 prepare_input<<<x.ne[1],256,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),static_cast<__half*>(image.data),static_cast<int*>(metadata.data),static_cast<int*>(lost.data),2048);
 ContextKvBanks banks;
 for(int i=0;i<10;++i){banks.codes[i]=static_cast<const std::uint8_t*>(weights[i].qdata);banks.scales[i]=static_cast<const __nv_bfloat16*>(weights[i].scales);banks.output[i]=static_cast<__nv_bfloat16*>(output[i].data);}
 narrow_projection<16,false,false,false,true><<<dim3(80,(x.ne[1]+7)/8),512,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),static_cast<const __half*>(image.data),static_cast<const int*>(metadata.data),static_cast<const int*>(lost.data),nullptr,nullptr,nullptr,256,2048,x.ne[1],nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,{},banks);
 CUDA_CHECK(cudaGetLastError());
}
void launch_fp8_dflash_down_partial_sm70(const Tensor& x,const Weight& weight,
 std::span<const DeviceSpan> partial,WorkspaceArena& workspace,cudaStream_t stream){
 PartialPlanes planes{};
 for(int i=0;i<int(partial.size());++i)planes.data[i]=static_cast<double*>(partial[i].data);
 auto scope=workspace.scope();auto image=workspace.alloc(DType::FP16,{weight.k,x.ne[1]});auto metadata=workspace.alloc(DType::I32,{3,x.ne[1]});auto lost=workspace.alloc(DType::I32,{weight.k,x.ne[1]});
 prepare_input<<<x.ne[1],256,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),static_cast<__half*>(image.data),static_cast<int*>(metadata.data),static_cast<int*>(lost.data),weight.k);
 narrow_projection<8,false,false,true><<<dim3(weight.n/32,(x.ne[1]+7)/8),256,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),static_cast<const __half*>(image.data),static_cast<const int*>(metadata.data),static_cast<const int*>(lost.data),static_cast<const std::uint8_t*>(weight.qdata),static_cast<const __nv_bfloat16*>(weight.scales),nullptr,weight.n,weight.k,x.ne[1],nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,planes);
 CUDA_CHECK(cudaGetLastError());
}
void launch_fp8_dflash_gate_up_sm70(const Tensor& x,const Weight& gate,const Weight& up,
 Tensor& go,Tensor& uo,WorkspaceArena& workspace,cudaStream_t stream){
 auto scope=workspace.scope();auto image=workspace.alloc(DType::FP16,{gate.k,x.ne[1]});auto metadata=workspace.alloc(DType::I32,{3,x.ne[1]});auto lost=workspace.alloc(DType::I32,{gate.k,x.ne[1]});
 prepare_input<<<x.ne[1],256,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),static_cast<__half*>(image.data),static_cast<int*>(metadata.data),static_cast<int*>(lost.data),gate.k);
 if(gate.k==2048 && x.ne[1]<=8)narrow_projection<16,false,true><<<dim3(2*gate.n/32,(x.ne[1]+7)/8),512,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),static_cast<const __half*>(image.data),static_cast<const int*>(metadata.data),static_cast<const int*>(lost.data),static_cast<const std::uint8_t*>(gate.qdata),static_cast<const __nv_bfloat16*>(gate.scales),static_cast<__nv_bfloat16*>(go.data),gate.n,gate.k,x.ne[1],static_cast<const std::uint8_t*>(up.qdata),static_cast<const __nv_bfloat16*>(up.scales),static_cast<__nv_bfloat16*>(uo.data));
 else narrow_projection<8,false,true><<<dim3(2*gate.n/32,(x.ne[1]+7)/8),256,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),static_cast<const __half*>(image.data),static_cast<const int*>(metadata.data),static_cast<const int*>(lost.data),static_cast<const std::uint8_t*>(gate.qdata),static_cast<const __nv_bfloat16*>(gate.scales),static_cast<__nv_bfloat16*>(go.data),gate.n,gate.k,x.ne[1],static_cast<const std::uint8_t*>(up.qdata),static_cast<const __nv_bfloat16*>(up.scales),static_cast<__nv_bfloat16*>(uo.data));
 CUDA_CHECK(cudaGetLastError());
}
void launch_fp8_dflash_qkv_sm70(const Tensor& x,const Weight& q,const Weight& key,const Weight& value,Tensor& qo,Tensor& ko,Tensor& vo,WorkspaceArena& workspace,cudaStream_t stream){
 auto scope=workspace.scope();auto image=workspace.alloc(DType::FP16,{q.k,x.ne[1]});auto metadata=workspace.alloc(DType::I32,{3,x.ne[1]});auto lost=workspace.alloc(DType::I32,{q.k,x.ne[1]});
 prepare_input<<<x.ne[1],256,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),static_cast<__half*>(image.data),static_cast<int*>(metadata.data),static_cast<int*>(lost.data),q.k);
 if(q.k==2048 && x.ne[1]<=8)narrow_projection<16,true><<<dim3(80,(x.ne[1]+7)/8),512,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),static_cast<const __half*>(image.data),static_cast<const int*>(metadata.data),static_cast<const int*>(lost.data),static_cast<const std::uint8_t*>(q.qdata),static_cast<const __nv_bfloat16*>(q.scales),static_cast<__nv_bfloat16*>(qo.data),q.n,q.k,x.ne[1],static_cast<const std::uint8_t*>(key.qdata),static_cast<const __nv_bfloat16*>(key.scales),static_cast<__nv_bfloat16*>(ko.data),static_cast<const std::uint8_t*>(value.qdata),static_cast<const __nv_bfloat16*>(value.scales),static_cast<__nv_bfloat16*>(vo.data));
 else narrow_projection<8,true><<<dim3(80,(x.ne[1]+7)/8),256,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),static_cast<const __half*>(image.data),static_cast<const int*>(metadata.data),static_cast<const int*>(lost.data),static_cast<const std::uint8_t*>(q.qdata),static_cast<const __nv_bfloat16*>(q.scales),static_cast<__nv_bfloat16*>(qo.data),q.n,q.k,x.ne[1],static_cast<const std::uint8_t*>(key.qdata),static_cast<const __nv_bfloat16*>(key.scales),static_cast<__nv_bfloat16*>(ko.data),static_cast<const std::uint8_t*>(value.qdata),static_cast<const __nv_bfloat16*>(value.scales),static_cast<__nv_bfloat16*>(vo.data));
 CUDA_CHECK(cudaGetLastError());
}
}
