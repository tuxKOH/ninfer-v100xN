#include "ninfer/ops/dflash2_state.h"
#include "core/device.h"
#include "ops/common/warp.cuh"
#include "ops/kernel/rope.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {
bool shaped(const Tensor& t,DType type,int a,int b=1,int c=1){
 return t.data && t.dtype==type && t.is_contiguous() && t.ne[0]==a && t.ne[1]==b && t.ne[2]==c && t.ne[3]==1;
}
__global__ void image(const __half* source,__nv_bfloat16* out,int count){
 int i=blockIdx.x*256+threadIdx.x;if(i<count)out[i]=__float2bfloat16_rn(__half2float(source[i]));
}
struct FeatureBatch {
    const __half* source[8];
    int *positions[8],*length[8];
    int start[8],offset[9];
};
__global__ void pack_features(FeatureBatch batch,__nv_bfloat16* output){
    const int lane=blockIdx.y;
    const int count=batch.offset[lane+1]-batch.offset[lane];
    const int i=blockIdx.x*256+threadIdx.x;
    if(i<count*10240)
        output[batch.offset[lane]*10240+i]=__float2bfloat16_rn(__half2float(batch.source[lane][i]));
    if(i<count)batch.positions[lane][i]=batch.start[lane]+i;
    if(i==0)*batch.length[lane]=batch.start[lane]+count;
}
struct ContextCommit {
 const __nv_bfloat16 *key[5], *value[5], *weight[5];
 __nv_bfloat16 *ring_key[5], *ring_value[5];
};

// A warp owns one head. Match the D128 pair reduction and the scalar
// rotation, including the BF16 image between the two operations.
__device__ __forceinline__ void normalize_rotate(const __nv_bfloat16* x,const __nv_bfloat16* w,
                                                 const int* positions,int token,__nv_bfloat16* out){
 const int lane=threadIdx.x%32;
 const int d=2*lane;
 float a=__bfloat162float(x[d]), b=__bfloat162float(x[d+1]);
 float c=__bfloat162float(x[d+64]), e=__bfloat162float(x[d+65]);
 const float sum=warp_reduce_sum(a*a+b*b+c*c+e*e);
 float inv=lane==0?rsqrtf(sum*(1.F/128.F)+1.e-6F):0.F;
 inv=__shfl_sync(kFullWarpMask,inv,0);
#pragma unroll
 for(int i=0;i<2;++i){
  const int j=d+i;
  const float first=__bfloat162float(__float2bfloat16_rn((i?b:a)*inv*__bfloat162float(w[j])));
  const float second=__bfloat162float(__float2bfloat16_rn((i?e:c)*inv*__bfloat162float(w[j+64])));
  float sine,cosine;
  fixed_sincos<RopeKernelMode::DflashText1D>(positions,gridDim.x,token,j,&sine,&cosine);
  out[j]=__float2bfloat16_rn(first*cosine-second*sine);
  out[j+64]=__float2bfloat16_rn(second*cosine+first*sine);
 }
}

// Two independent heads per block. Each lane consumes both halves
// of its own rotary pairs before replacing either half in place.
struct ProposalPositions {const int* lane[8];};
__global__ void proposal_qk(__nv_bfloat16* q,__nv_bfloat16* k,const __nv_bfloat16* qw,
                            const __nv_bfloat16* kw,ProposalPositions positions){
 const int token=blockIdx.x, head=blockIdx.y*2+threadIdx.x/32;
 const int at=blockIdx.z*8+token;
 auto* row=head<16?q+(at*16+head)*128:k+(at*2+head-16)*128;
 normalize_rotate(row,head<16?qw:kw,positions.lane[blockIdx.z],token,row);
}

__global__ void commit_context(ContextCommit banks,const int* positions){
 const int layer=blockIdx.y, token=blockIdx.x, head=threadIdx.x/32, lane=threadIdx.x%32;
 const int src=(token*2+head)*128;
 const int dst=(head*2048+(positions[token]&2047))*128;
 normalize_rotate(banks.key[layer]+src,banks.weight[layer],positions,token,banks.ring_key[layer]+dst);
#pragma unroll
 for(int i=lane;i<128;i+=32)banks.ring_value[layer][dst+i]=banks.value[layer][src+i];
}
__global__ void append(const uint4* key,const uint4* value,const int* positions,int count,uint4* ring_key,uint4* ring_value){
 int pack=blockIdx.x*256+threadIdx.x;
 if(pack>=count*32)return;
 int token=pack/32,head=(pack%32)/16,d=pack%16;
 int slot=positions[token]&2047;
 int destination=(head*2048+slot)*16+d;
 ring_key[destination]=key[pack];ring_value[destination]=value[pack];
}
__device__ __forceinline__ __nv_bfloat16 joined(const double* partial,int at,int count){
 double sum=partial[at];
 for(int rank=1;rank<4;++rank)sum+=partial[rank*count+at];
 return __float2bfloat16_rn(float(sum));
}
struct DownPlanes {const double* lane[8];};
template<bool AddResidual=false,bool Join=false,bool Batch=false>
__global__ void convolution(const __nv_bfloat16* x,const __nv_bfloat16* dynamic,const __nv_bfloat16* base,int side,__nv_bfloat16* out,const double* partial=nullptr,DownPlanes planes={}){
 const int offset=blockIdx.z*8;
 if constexpr(Batch)partial=planes.lane[blockIdx.z];
 if constexpr(!Join)x+=offset*2048;
 dynamic+=offset*512;
 out+=offset*2048;
 int d=blockIdx.x*256+threadIdx.x,t=blockIdx.y;
 if(d>=2048)return;
 float sum=0;
 for(int tap=0;tap<2;++tap){
  if(t<tap)continue;
  int coefficient=d/16+tap*128+side*256+t*512;
  float c=__bfloat162float(__float2bfloat16_rn(__bfloat162float(base[d+tap*2048+side*4096])+__bfloat162float(dynamic[coefficient])));
  const int at=(t-tap)*2048+d;
  const auto value=Join?joined(partial,at,8*2048):x[at];
  float product=__bfloat162float(__float2bfloat16_rn(c*__bfloat162float(value)));
  sum=__bfloat162float(__float2bfloat16_rn(sum+product));
 }
 if constexpr(AddResidual)sum+=__bfloat162float(out[t*2048+d]);
 out[t*2048+d]=__float2bfloat16_rn(sum);
}
__global__ void join_down(const double* partial,__nv_bfloat16* output,int count){
 const int at=blockIdx.x*256+threadIdx.x;if(at>=count)return;
 output[at]=joined(partial,at,count);
}
__device__ int key_id(std::uint64_t key){return ~static_cast<std::uint32_t>(key);}
__device__ float key_score(std::uint64_t key){
 auto ordered=static_cast<std::uint32_t>(key>>32);
 return __uint_as_float((ordered&0x80000000U)?ordered^0x80000000U:~ordered);
}
template<int Width>
__global__ void merge(const std::uint64_t* source,std::uint64_t* out){
 const int slot=blockIdx.x,index=threadIdx.x;
 __shared__ std::uint64_t keys[Width];
 if(index<Width)keys[index]=source[slot*Width+index];
 __syncthreads();
 if(index>=Width)return;
 const auto key=keys[index];int rank=0;
#pragma unroll
 for(int other=0;other<Width;++other)
  rank+=keys[other]>key || (keys[other]==key && other<index);
 if(rank<16)out[slot*16+rank]=key;
}
// Given a predecessor, the next winner is independent of the path
// reaching it. Evaluate the root and all six 16-way successor tables
// concurrently, retaining the exact staged products and warp reduction.
__global__ void transitions(const std::uint64_t* keys,const __nv_bfloat16* gate,
 const __nv_bfloat16* pred,const __nv_bfloat16* succ,const int* anchor,int* winners){
 const int edge=blockIdx.x;
 const int slot=(edge+15)/16;
 const int previous=edge?key_id(keys[edge-1]):*anchor;
 const int lane=threadIdx.x&31,candidate=threadIdx.x>>5;
 const auto key=keys[slot*16+candidate];
 const int id=key_id(key);
 float sum=0;
#pragma unroll
 for(int r=lane;r<256;r+=32){
  const float product=__bfloat162float(__float2bfloat16_rn(__bfloat162float(pred[previous*256+r])*__bfloat162float(gate[slot*256+r])));
  sum=fmaf(product,__bfloat162float(succ[id*256+r]),sum);
 }
 for(int n=16;n;n/=2)sum+=__shfl_down_sync(0xffffffffU,sum,n);
 __shared__ float scores[16];
 __shared__ int ids[16];
 if(!lane){
  scores[candidate]=key_score(key)+__bfloat162float(__float2bfloat16_rn(sum));
  ids[candidate]=id;
 }
 __syncthreads();
 if(!threadIdx.x){
  int best=0;
#pragma unroll
  for(int i=1;i<16;++i)
   if(scores[i]>scores[best] || (scores[i]==scores[best] && ids[i]<ids[best]))best=i;
  winners[edge]=best;
 }
}
__global__ void follow_transitions(const std::uint64_t* keys,const int* winners,int* out){
 __shared__ int table[97];
 const int tid=threadIdx.x;
 if(tid<97)table[tid]=winners[tid];
 __syncthreads();
 if(tid<7){
  int index=table[0];
  for(int i=0;i<tid;++i)index=table[1+16*i+index];
  out[tid]=key_id(keys[16*tid+index]);
 }
}
}
void dflash2_pack_features(const std::array<DFlash2FeatureLane,8>& lanes,Tensor& output,cudaStream_t stream){
    FeatureBatch batch{};
    int longest=0;
    for(int i=0;i<8;++i){
        const auto& l=lanes[i];
        if(!shaped(l.features,DType::FP16,2048,5,8) || !shaped(l.positions,DType::I32,8) ||
           !shaped(l.length,DType::I32,1) || l.count<1 || l.count>8 || l.start<0 || l.start>1048576-l.count)
            throw std::invalid_argument("invalid DF2 feature prefix");
        batch.source[i]=static_cast<const __half*>(l.features.data);
        batch.positions[i]=static_cast<int*>(l.positions.data);
        batch.length[i]=static_cast<int*>(l.length.data);
        batch.start[i]=l.start;
        batch.offset[i+1]=batch.offset[i]+l.count;
        if(longest<l.count)longest=l.count;
    }
    if(!shaped(output,DType::BF16,10240,batch.offset[8]))
        throw std::invalid_argument("invalid DF2 feature destination");
    pack_features<<<dim3(longest*40,8),256,0,stream>>>(batch,static_cast<__nv_bfloat16*>(output.data));
    CUDA_CHECK(cudaGetLastError());
}
void dflash2_bf16_image(const Tensor& source,Tensor& out,cudaStream_t stream){
 if(!source.data || !out.data || !source.is_contiguous() || !out.is_contiguous() || out.dtype!=DType::BF16 || (source.dtype!=DType::BF16 && source.dtype!=DType::FP16) || source.numel()!=out.numel() || source.data==out.data)throw std::invalid_argument("dflash2_bf16_image: expected disjoint FP16/BF16 image");
 if(source.dtype==DType::BF16)CUDA_CHECK(cudaMemcpyAsync(out.data,source.data,source.bytes(),cudaMemcpyDeviceToDevice,stream));
 else image<<<(source.numel()+255)/256,256,0,stream>>>(static_cast<const __half*>(source.data),static_cast<__nv_bfloat16*>(out.data),source.numel());
 CUDA_CHECK(cudaGetLastError());
}
void dflash2_normalize_rotate(Tensor& query,Tensor& key,const Tensor& query_norm,
                               const Tensor& key_norm,const Tensor& positions,cudaStream_t stream){
 if(!shaped(query,DType::BF16,128,16,8) || !shaped(key,DType::BF16,128,2,8) ||
    !shaped(query_norm,DType::BF16,128) || !shaped(key_norm,DType::BF16,128) ||
    !shaped(positions,DType::I32,8) || query.data==key.data)
  throw std::invalid_argument("DF2 proposal normalization expects disjoint D128 Q16/KV2 W8");
 proposal_qk<<<dim3(8,9),64,0,stream>>>(static_cast<__nv_bfloat16*>(query.data),
  static_cast<__nv_bfloat16*>(key.data),static_cast<const __nv_bfloat16*>(query_norm.data),
  static_cast<const __nv_bfloat16*>(key_norm.data),ProposalPositions{{static_cast<const int*>(positions.data)}});
 CUDA_CHECK(cudaGetLastError());
}
void dflash2_normalize_rotate_batch(Tensor& query,Tensor& key,const Tensor& query_norm,
    const Tensor& key_norm,const std::array<Tensor,8>& positions,cudaStream_t stream){
 if(!shaped(query,DType::BF16,2048,64) || !shaped(key,DType::BF16,256,64) ||
    !shaped(query_norm,DType::BF16,128) || !shaped(key_norm,DType::BF16,128) || query.data==key.data)
  throw std::invalid_argument("DF2 proposal batch expects Q2048/K256 T64");
 ProposalPositions offsets{};
 for(int i=0;i<8;++i){
  if(!shaped(positions[i],DType::I32,8))throw std::invalid_argument("DF2 proposal batch expects eight W8 positions");
  offsets.lane[i]=static_cast<const int*>(positions[i].data);
 }
 proposal_qk<<<dim3(8,9,8),64,0,stream>>>(static_cast<__nv_bfloat16*>(query.data),
  static_cast<__nv_bfloat16*>(key.data),static_cast<const __nv_bfloat16*>(query_norm.data),
  static_cast<const __nv_bfloat16*>(key_norm.data),offsets);
 CUDA_CHECK(cudaGetLastError());
}
void dflash2_commit_context(const std::array<Tensor,10>& kv,const std::array<Tensor,5>& norms,
                            const Tensor& positions,const std::array<CyclicKVCacheLayerView,5>& rings,
                            cudaStream_t stream){
 const int t=positions.ne[0];
 if(t<1 || t>8 || !shaped(positions,DType::I32,t))
  throw std::invalid_argument("DF2 commit expects 1..8 absolute positions");
 ContextCommit banks{};
 for(int i=0;i<5;++i){
  const auto& ring=rings[i];
  if(!shaped(kv[2*i],DType::BF16,256,t) || !shaped(kv[2*i+1],DType::BF16,256,t) ||
     !shaped(norms[i],DType::BF16,128) || !shaped(ring.k,DType::BF16,128,2048,2) ||
     !shaped(ring.v,DType::BF16,128,2048,2) || ring.capacity!=2048 || ring.lane_capacity!=1)
   throw std::invalid_argument("DF2 commit expects D128 KV2 and five independent rings");
  banks.key[i]=static_cast<const __nv_bfloat16*>(kv[2*i].data);
  banks.value[i]=static_cast<const __nv_bfloat16*>(kv[2*i+1].data);
  banks.weight[i]=static_cast<const __nv_bfloat16*>(norms[i].data);
  banks.ring_key[i]=static_cast<__nv_bfloat16*>(ring.k.data);
  banks.ring_value[i]=static_cast<__nv_bfloat16*>(ring.v.data);
 }
 commit_context<<<dim3(t,5),64,0,stream>>>(banks,static_cast<const int*>(positions.data));
 CUDA_CHECK(cudaGetLastError());
}
void dflash2_append_context(const Tensor& key,const Tensor& value,const Tensor& positions,int count,CyclicKVCacheLayerView ring,cudaStream_t stream){
 int width=key.ne[2];
 if(!shaped(key,DType::BF16,128,2,width) || !shaped(value,DType::BF16,128,2,width) || !shaped(positions,DType::I32,width) || count<0 || count>width || count>2048 || !shaped(ring.k,DType::BF16,128,2048,2) || !shaped(ring.v,DType::BF16,128,2048,2) || ring.lane_capacity!=1 || ring.capacity!=2048)throw std::invalid_argument("dflash2_append_context: expected contiguous D128/KV2 cyclic prefix");
 if(count)append<<<(count*32+255)/256,256,0,stream>>>(static_cast<const uint4*>(key.data),static_cast<const uint4*>(value.data),static_cast<const int*>(positions.data),count,static_cast<uint4*>(ring.k.data),static_cast<uint4*>(ring.v.data));
 CUDA_CHECK(cudaGetLastError());
}
void dflash2_conv_bf16_stages(const Tensor& hidden,const Tensor& dynamic,const Tensor& base,int side,Tensor& out,cudaStream_t stream){
 const int rows=hidden.ne[1];
 if((rows!=8 && rows!=64) || !shaped(hidden,DType::BF16,2048,rows) || !shaped(dynamic,DType::BF16,512,rows) || !shaped(base,DType::BF16,2048,2,2) || !shaped(out,DType::BF16,2048,rows) || side<0 || side>1 || hidden.data==out.data)throw std::invalid_argument("dflash2_conv_bf16_stages: expected disjoint H2048/W8 block");
 convolution<false><<<dim3(8,8,rows/8),256,0,stream>>>(static_cast<const __nv_bfloat16*>(hidden.data),static_cast<const __nv_bfloat16*>(dynamic.data),static_cast<const __nv_bfloat16*>(base.data),side,static_cast<__nv_bfloat16*>(out.data));
 CUDA_CHECK(cudaGetLastError());
}
void dflash2_conv_bf16_stages_add(const Tensor& hidden,const Tensor& dynamic,
 const Tensor& base,Tensor& residual,cudaStream_t stream){
 const int rows=hidden.ne[1];
 if((rows!=8 && rows!=64) || !shaped(hidden,DType::BF16,2048,rows) || !shaped(dynamic,DType::BF16,512,rows) ||
    !shaped(base,DType::BF16,2048,2,2) || !shaped(residual,DType::BF16,2048,rows) ||
    hidden.data==residual.data)
  throw std::invalid_argument("dflash2_conv_bf16_stages_add: expected disjoint H2048/W8 block");
 convolution<true><<<dim3(8,8,rows/8),256,0,stream>>>(static_cast<const __nv_bfloat16*>(hidden.data),
  static_cast<const __nv_bfloat16*>(dynamic.data),static_cast<const __nv_bfloat16*>(base.data),
  1,static_cast<__nv_bfloat16*>(residual.data));
 CUDA_CHECK(cudaGetLastError());
}
void dflash2_down_join_conv_batch(const std::array<DeviceSpan,8>& gathered,const Tensor& dynamic,
    const Tensor& base,Tensor& residual,cudaStream_t stream){
 if(!shaped(dynamic,DType::BF16,512,64) || !shaped(base,DType::BF16,2048,2,2) ||
    !shaped(residual,DType::BF16,2048,64))throw std::invalid_argument("invalid DF2 convolution batch");
 DownPlanes planes;
 for(int i=0;i<8;++i){
  const auto& span=gathered[i];
  if(!span.data || span.bytes!=4*2048*8*sizeof(double) || (reinterpret_cast<std::uintptr_t>(span.data)&7U))
   throw std::invalid_argument("invalid DF2 down plane");
  planes.lane[i]=static_cast<const double*>(span.data);
 }
 convolution<true,true,true><<<dim3(8,8,8),256,0,stream>>>(nullptr,static_cast<const __nv_bfloat16*>(dynamic.data),
  static_cast<const __nv_bfloat16*>(base.data),1,static_cast<__nv_bfloat16*>(residual.data),nullptr,planes);
 CUDA_CHECK(cudaGetLastError());
}
void dflash2_down_join_conv_add(DeviceSpan gathered,const Tensor& dynamic,const Tensor& base,
                                Tensor& residual,cudaStream_t stream){
 if(!shaped(dynamic,DType::BF16,512,8) || !shaped(base,DType::BF16,2048,2,2) ||
    !shaped(residual,DType::BF16,2048,8) || !gathered.data ||
    gathered.bytes!=4*2048*8*sizeof(double) || (reinterpret_cast<std::uintptr_t>(gathered.data)&7U))
  throw std::invalid_argument("DF2 joined convolution requires four aligned FP64 planes and BF16 H2048 T8");
 convolution<true,true><<<dim3(8,8),256,0,stream>>>(nullptr,static_cast<const __nv_bfloat16*>(dynamic.data),
  static_cast<const __nv_bfloat16*>(base.data),1,static_cast<__nv_bfloat16*>(residual.data),
  static_cast<const double*>(gathered.data));
 CUDA_CHECK(cudaGetLastError());
}
void dflash2_down_join(DeviceSpan partial,Tensor& out,cudaStream_t stream){
 if(!shaped(out,DType::BF16,2048,out.ne[1]) || out.ne[1]<1 || out.ne[1]>8 || !partial.data || partial.bytes!=4*out.numel()*sizeof(double) || (reinterpret_cast<std::uintptr_t>(partial.data)&7U))throw std::invalid_argument("DF2 down join requires four ordered FP64 planes and BF16 N2048 T1..8 output");
 join_down<<<(out.numel()+255)/256,256,0,stream>>>(static_cast<const double*>(partial.data),static_cast<__nv_bfloat16*>(out.data),out.numel());CUDA_CHECK(cudaGetLastError());
}
void dflash2_select_candidates(const Tensor& keys,const Tensor& gate,const Tensor& pred,const Tensor& succ,const Tensor& anchor,Tensor& global,Tensor& winners,Tensor& out,cudaStream_t stream){
 int width=keys.ne[0];
 if((width!=16 && width!=32 && width!=64) || !shaped(keys,DType::I64,width,7) || !shaped(gate,DType::BF16,256,7) || !shaped(pred,DType::BF16,256,248320) || !shaped(succ,DType::BF16,256,248320) || !shaped(anchor,DType::I32,1) || !shaped(winners,DType::I32,97) || !shaped(global,DType::I64,16,7) || !shaped(out,DType::I32,7))throw std::invalid_argument("dflash2_select_candidates: expected seven original-ID candidate lists and row-major codebooks");
 const auto launch=[&]<int Width>(){merge<Width><<<7,64,0,stream>>>(static_cast<const std::uint64_t*>(keys.data),static_cast<std::uint64_t*>(global.data));};
 switch(width){case 16:launch.template operator()<16>();break;case 32:launch.template operator()<32>();break;case 64:launch.template operator()<64>();break;}
 transitions<<<97,512,0,stream>>>(static_cast<const std::uint64_t*>(global.data),static_cast<const __nv_bfloat16*>(gate.data),static_cast<const __nv_bfloat16*>(pred.data),static_cast<const __nv_bfloat16*>(succ.data),static_cast<const int*>(anchor.data),static_cast<int*>(winners.data));
 follow_transitions<<<1,128,0,stream>>>(static_cast<const std::uint64_t*>(global.data),static_cast<const int*>(winners.data),static_cast<int*>(out.data));
 CUDA_CHECK(cudaGetLastError());
}
}
