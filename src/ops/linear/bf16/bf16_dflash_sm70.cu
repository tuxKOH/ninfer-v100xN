#include "ops/linear/bf16/bf16_launch.h"
#include "core/device.h"
#include "ops/common/volta_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {
// Original-unit metadata: ||represented instruction row||, conservative
// conversion/FP16-subnormal loss, exact power-of-two instruction exponent.
// No weight-sized instruction image is created by preparation or projection.
__global__ void row_statistics(const __nv_bfloat16* source,float* statistics,int k){
 const int row=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid/32;
 const auto* input=source+static_cast<std::int64_t>(row)*k;
 float maximum=0;
 for(int col=tid;col<k;col+=128)maximum=fmaxf(maximum,fabsf(__bfloat162float(input[col])));
 for(int delta=16;delta;delta/=2)maximum=fmaxf(maximum,__shfl_down_sync(0xffffffffU,maximum,delta));
 __shared__ float maxima[4];__shared__ int exponent;
 if(!lane)maxima[warp]=maximum;
 __syncthreads();
 if(!tid){maximum=fmaxf(fmaxf(maxima[0],maxima[1]),fmaxf(maxima[2],maxima[3]));exponent=maximum>0 && isfinite(maximum)?15-ilogbf(maximum):0;}
 __syncthreads();
 double norm2=0,error2=0;
 for(int col=tid;col<k;col+=128){
  const double value=__bfloat162float(input[col]);
  // Scale in FP64 so even an extreme finite BF16 row cannot overflow a
  // private FP32 intermediate before its representable FP16 image is formed.
  const float scaled=static_cast<float>(ldexp(value,exponent));
  const float converted=__half2float(__float2half_rn(scaled));
  const double represented=ldexp(static_cast<double>(converted),-exponent);
  if(!isfinite(value) || !isfinite(converted)){norm2=CUDART_INF;error2=CUDART_INF;continue;}
  const double bound=fmax(fabs(value),fabs(represented));
  const double error=fabs(value-represented)+(fabsf(converted)<0x1p-14F?fabs(represented):0.);
  norm2+=bound*bound;error2+=error*error;
 }
 for(int delta=16;delta;delta/=2){norm2+=__shfl_down_sync(0xffffffffU,norm2,delta);error2+=__shfl_down_sync(0xffffffffU,error2,delta);}
 __shared__ double partial[2][4];
 if(!lane){partial[0][warp]=norm2;partial[1][warp]=error2;}
 __syncthreads();
 if(!warp){
  norm2=lane<4?partial[0][lane]:0.;error2=lane<4?partial[1][lane]:0.;
  for(int delta=16;delta;delta/=2){norm2+=__shfl_down_sync(0xffffffffU,norm2,delta);error2+=__shfl_down_sync(0xffffffffU,error2,delta);}
  if(!lane){statistics[row*3]=nextafterf(static_cast<float>(sqrt(norm2)*(1.+0x1p-30)),CUDART_INF_F);statistics[row*3+1]=error2==0?0.F:nextafterf(static_cast<float>(sqrt(error2)*(1.+0x1p-30)),CUDART_INF_F);statistics[row*3+2]=static_cast<float>(exponent);}
 }
}

// Production token metadata needs only a binary scale and exact instruction
// representability/FTZ flag. The immutable weight statistics retain their
// full norm/error contract. One original-word pass computes all token facts.
__global__ void token_statistics(const __nv_bfloat16* source,float* statistics,int k){
 const int token=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid/32;
 float maximum=0,minimum=CUDART_INF_F;unsigned nonfinite=0;
 const auto* input=source+static_cast<std::int64_t>(token)*k;
 for(int col=tid;col<k;col+=128){const float value=fabsf(__bfloat162float(input[col]));
  maximum=fmaxf(maximum,value);if(value>0)minimum=fminf(minimum,value);nonfinite|=!isfinite(value);
 }
 for(int d=16;d;d/=2){maximum=fmaxf(maximum,__shfl_down_sync(0xffffffffU,maximum,d));minimum=fminf(minimum,__shfl_down_sync(0xffffffffU,minimum,d));nonfinite|=__shfl_down_sync(0xffffffffU,nonfinite,d);}
 __shared__ float maxima[4],minima[4];__shared__ unsigned flags[4];
 if(!lane){maxima[warp]=maximum;minima[warp]=minimum;flags[warp]=nonfinite;}__syncthreads();
 if(!tid){maximum=fmaxf(fmaxf(maxima[0],maxima[1]),fmaxf(maxima[2],maxima[3]));minimum=fminf(fminf(minima[0],minima[1]),fminf(minima[2],minima[3]));
  const int exponent=maximum>0 && isfinite(maximum)?15-ilogbf(maximum):0;
  const bool loss=flags[0]|flags[1]|flags[2]|flags[3] || (minimum<CUDART_INF_F && ilogbf(minimum)+exponent< -14);
  statistics[token*3]=0;statistics[token*3+1]=loss?1.F:0.F;statistics[token*3+2]=static_cast<float>(exponent);
 }
}

__device__ __forceinline__ unsigned scaled_pair(unsigned words,int exponent){
 const float a=__uint_as_float((words&0xffffU)<<16),b=__uint_as_float(words&0xffff0000U);
 const __half2 image=__floats2half2_rn(ldexpf(a,exponent),ldexpf(b,exponent));
 return *reinterpret_cast<const unsigned*>(&image);
}
__device__ __forceinline__ void load_instruction(const __nv_bfloat16* source,int exponent,unsigned (&pairs)[8]){
 const uint4 first=__ldg(reinterpret_cast<const uint4*>(source));
 const uint4 second=__ldg(reinterpret_cast<const uint4*>(source+8));
 pairs[0]=scaled_pair(first.x,exponent);pairs[1]=scaled_pair(first.y,exponent);
 pairs[2]=scaled_pair(first.z,exponent);pairs[3]=scaled_pair(first.w,exponent);
 pairs[4]=scaled_pair(second.x,exponent);pairs[5]=scaled_pair(second.y,exponent);
 pairs[6]=scaled_pair(second.z,exponent);pairs[7]=scaled_pair(second.w,exponent);
}

// Four quadpairs own independent eight-output tiles. K128 FP32 products
// and ordered FP32 partition joins round once at the public BF16 output.
// Conversion/FTZ loss and nonfinite values repair from original BF16 words
// in FP64. N8 grids occupy narrow projections without a weight-sized image.
template<int Parts,bool Partial=false>
__global__ __launch_bounds__(Parts*8,2) void direct_projection(
 const __nv_bfloat16* input,const __nv_bfloat16* weight,const float* x_statistics,
 const float* w_statistics,__nv_bfloat16* output,int n,int k,int tokens,double* partial_output=nullptr){
 const int tid=threadIdx.x,lane=tid&31,part=(tid/32)*4+((lane>>2)&3);
 const int r=(lane&3)+((lane&16)?4:0),out_row=blockIdx.x*8+r;
 const int first_token=blockIdx.y*8;
 const int k16=k/16,begin=part*(k16/Parts)+min(part,k16%Parts),end=begin+k16/Parts+(part<k16%Parts);
 const int xe=first_token+r<tokens?static_cast<int>(x_statistics[(first_token+r)*3+2]):0;
 const int we=static_cast<int>(w_statistics[out_row*3+2]);
 using Sum=float;Sum sums[8]={};
 for(int first=begin;first<end;first+=8){
  float product[8]={};
  const int stop=min(first+8,end);
  for(int group=first;group<stop;++group){
   unsigned a[8]={},b[8];
   if(first_token+r<tokens)load_instruction(input+static_cast<std::int64_t>(first_token+r)*k+group*16,xe,a);
   load_instruction(weight+static_cast<std::int64_t>(out_row)*k+group*16,we,b);
#pragma unroll
   for(int step=0;step<4;++step)volta_mma_qp_n(product,a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
  }
#pragma unroll
  for(int i=0;i<8;++i){
   const int token=first_token+(i&2)+((lane&16)?4:0)+(lane&1);
   if(token<tokens)sums[i]+=static_cast<Sum>(product[i]);
  }
 }
 __shared__ Sum partial[Parts][8][8];
#pragma unroll
 for(int i=0;i<8;++i){
  const int token=(i&2)|((lane&16)?4:0)|(lane&1),row=(i&1)+(((lane>>1)&1)<<1)+((i>>2)<<2);
  partial[part][token][row]=sums[i];
 }
 __syncthreads();
 __shared__ int fallback_count;__shared__ unsigned short fallback[64];
 if(!tid)fallback_count=0;
 __syncthreads();
 for(int at=tid;at<64;at+=Parts*8){
  const int token=first_token+at/8,row=blockIdx.x*8+at%8;
  if(token>=tokens)continue;
  Sum total=0;
#pragma unroll
  for(int p=0;p<Parts;++p)total+=partial[p][at/8][at%8];
  const double value=ldexp(static_cast<double>(total),-static_cast<int>(x_statistics[token*3+2]+w_statistics[row*3+2]));
  if constexpr(Partial)partial_output[static_cast<std::int64_t>(token)*n+row]=value;
  else output[static_cast<std::int64_t>(token)*n+row]=__float2bfloat16_rn(static_cast<float>(value));
  if(!isfinite(value) || x_statistics[token*3+1]>0 || w_statistics[row*3+1]>0)fallback[atomicAdd(&fallback_count,1)]=static_cast<unsigned short>(at);
 }
 __syncthreads();
 for(int item=tid/32;item<fallback_count;item+=Parts/4){
  const int at=fallback[item],token=first_token+at/8,row=blockIdx.x*8+at%8;
  double value=0;
  for(int col=lane;col<k;col+=32)value+=static_cast<double>(__bfloat162float(input[static_cast<std::int64_t>(token)*k+col]))*__bfloat162float(weight[static_cast<std::int64_t>(row)*k+col]);
  for(int delta=16;delta;delta/=2)value+=__shfl_down_sync(0xffffffffU,value,delta);
  if(!lane){if constexpr(Partial)partial_output[static_cast<std::int64_t>(token)*n+row]=value;
   else output[static_cast<std::int64_t>(token)*n+row]=__float2bfloat16_rn(static_cast<float>(value));}
 }
}
}
void prepare_bf16_dflash_sm70(const Weight& weight,Tensor& statistics,cudaStream_t stream){
 row_statistics<<<weight.n,128,0,stream>>>(static_cast<const __nv_bfloat16*>(weight.qdata),static_cast<float*>(statistics.data),weight.k);
 CUDA_CHECK(cudaGetLastError());
}
void launch_bf16_dflash_down_partial_sm70(const Tensor& x,const Weight& weight,
 const Tensor& w_statistics,DeviceSpan partial,WorkspaceArena& workspace,cudaStream_t stream){
 auto scope=workspace.scope();auto statistics=workspace.alloc(DType::FP32,{3,x.ne[1]});
 token_statistics<<<x.ne[1],128,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),static_cast<float*>(statistics.data),weight.k);
 direct_projection<16,true><<<dim3(weight.n/8,(x.ne[1]+7)/8),128,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),static_cast<const __nv_bfloat16*>(weight.qdata),static_cast<const float*>(statistics.data),static_cast<const float*>(w_statistics.data),nullptr,weight.n,weight.k,x.ne[1],static_cast<double*>(partial.data));
 CUDA_CHECK(cudaGetLastError());
}
void launch_bf16_dflash_sm70(const Tensor& x,const Weight& weight,const Tensor& w_statistics,
 Tensor& y,WorkspaceArena& workspace,cudaStream_t stream){
 auto scope=workspace.scope();auto statistics=workspace.alloc(DType::FP32,{3,x.ne[1]});
 token_statistics<<<x.ne[1],128,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),static_cast<float*>(statistics.data),weight.k);
 direct_projection<16><<<dim3(weight.n/8,(x.ne[1]+7)/8),128,0,stream>>>(
  static_cast<const __nv_bfloat16*>(x.data),static_cast<const __nv_bfloat16*>(weight.qdata),
  static_cast<const float*>(statistics.data),static_cast<const float*>(w_statistics.data),
  static_cast<__nv_bfloat16*>(y.data),weight.n,weight.k,x.ne[1]);
 CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
