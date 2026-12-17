#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/allreduce.h"

#include "core/device.h"
#include "core/layout.h"
#include "ops/common/math.cuh"
#include "ops/common/a16.cuh"
#include "ops/common/a16_instruction.cuh"
#include "ops/common/volta_mma.cuh"
#include "ops/linear/bf16/bf16_layout.cuh"
#include <type_traits>

#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <optional>

namespace ninfer::ops {
namespace {
template<class A16>
__global__ void normalize_streams(const A16* input, const __nv_bfloat16* weight,
                                   A16* normalized, float eps, unsigned* completion=nullptr) {
    const int stream = blockIdx.x, token = blockIdx.y, tid = threadIdx.x;
    if(completion && stream==0 && token==0 && tid<8)completion[tid]=0;
    const auto base = static_cast<std::int64_t>(token) * 8192 + stream * 2048;
    using Acc=std::conditional_t<std::is_same_v<A16,__half>,float,double>;
    Acc sum = 0;
    for (int d = tid; d < 2048; d += 256) {
        const Acc value = detail::a16_value(input[base + d]);
        sum += value*value;
    }
    for(int delta=16;delta;delta/=2)sum+=__shfl_down_sync(0xffffffffU,sum,delta);
    __shared__ Acc partial[8], inverse;
    if ((tid & 31) == 0) partial[tid / 32] = sum;
    __syncthreads();
    if (tid < 32) {
        sum = tid < 8 ? partial[tid] : 0.;
        for(int delta=16;delta;delta/=2)sum+=__shfl_down_sync(0xffffffffU,sum,delta);
        if (tid == 0){
            if constexpr(std::is_same_v<Acc,float>)inverse=1.F/sqrtf(sum/2048.F+eps);
            else inverse=1./sqrt(sum/2048.+static_cast<double>(eps));
        }
    }
    __syncthreads();
    for (int d = tid; d < 2048; d += 256) {
        normalized[base + d] = detail::a16_round<A16>(
            static_cast<Acc>(detail::a16_value(input[base + d])) * inverse *
            (Acc{1} + static_cast<Acc>(detail::a16_value(weight[stream * 2048 + d]))));
    }
}

template<class A16>
__global__ void add_normalize_streams(const A16* branch,const A16* gates,A16* residual,
    const __nv_bfloat16* weight,A16* normalized,float eps,int first,int tokens,unsigned* completion){
    using Acc=std::conditional_t<std::is_same_v<A16,__half>,float,double>;
    const int s=blockIdx.x,t=blockIdx.y,tid=threadIdx.x;
    const auto base=static_cast<std::int64_t>(t)*8192+s*2048;
    const auto factor=gates[t*4+s];
    A16 values[8];
#pragma unroll
    for(int j=0;j<8;++j){
        const int d=tid+j*256;
        const auto injection=detail::a16_round<A16>(detail::a16_value(branch[static_cast<std::int64_t>(t)*2048+d])*detail::a16_value(factor));
        values[j]=detail::a16_round<A16>(detail::a16_value(residual[base+d])+detail::a16_value(injection));
        residual[base+d]=values[j];
    }
    if(t<first || t>=first+tokens)return;
    if(completion && s==0 && t==first && tid<8)completion[tid]=0;
    Acc sum=0;
#pragma unroll
    for(int j=0;j<8;++j){const Acc value=detail::a16_value(values[j]);sum+=value*value;}
    for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffffU,sum,d);
    __shared__ Acc partial[8],inverse;
    if((tid&31)==0)partial[tid/32]=sum;
    __syncthreads();
    if(tid<32){
        sum=tid<8?partial[tid]:0.;
        for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffffU,sum,d);
        if(tid==0){
            if constexpr(std::is_same_v<Acc,float>)inverse=1.F/sqrtf(sum/2048.F+eps);
            else inverse=1./sqrt(sum/2048.+static_cast<double>(eps));
        }
    }
    __syncthreads();
    const auto out=static_cast<std::int64_t>(t-first)*8192+s*2048;
#pragma unroll
    for(int j=0;j<8;++j){
        const int d=tid+j*256;
        normalized[out+d]=detail::a16_round<A16>(static_cast<Acc>(detail::a16_value(values[j]))*inverse*
            (Acc{1}+static_cast<Acc>(detail::a16_value(weight[s*2048+d]))));
    }
}

enum class Epilogue { Bottleneck, Injection };
__device__ void store_projection(double dot,__nv_bfloat16* output,std::int64_t at,Epilogue kind){
    double value=__bfloat162float(__float2bfloat16_rn(static_cast<float>(dot)));
    if(kind==Epilogue::Bottleneck){
        value=__bfloat162float(__float2bfloat16_rn(static_cast<float>(value*.25)));
        value=value/(1.+exp(-value));
    }
    else if(kind==Epilogue::Injection){
        value=__bfloat162float(__float2bfloat16_rn(static_cast<float>(value*.25)));
        value=2.*__bfloat162float(__float2bfloat16_rn(static_cast<float>(1./(1.+exp(-value)))));
    }
    output[at]=__float2bfloat16_rn(static_cast<float>(value));
}
template<int N,Epilogue Output>
__global__ void narrow_projection(const __nv_bfloat16* input,const __nv_bfloat16* weights,__nv_bfloat16* output){
    const int row=blockIdx.x,token=blockIdx.y,tid=threadIdx.x,lane=tid&31,warp=tid/32;
    double sum=0;
    for(int k=tid;k<8192;k+=256)sum+=static_cast<double>(__bfloat162float(input[static_cast<std::int64_t>(token)*8192+k]))*
        static_cast<double>(__bfloat162float(weights[static_cast<std::int64_t>(row)*8192+k]));
    for(int delta=16;delta;delta/=2)sum+=__shfl_down_sync(0xffffffffU,sum,delta);
    __shared__ double partial[8];
    if(lane==0)partial[warp]=sum;__syncthreads();
    if(tid<32){
        sum=tid<8?partial[tid]:0.;
        for(int delta=16;delta;delta/=2)sum+=__shfl_down_sync(0xffffffffU,sum,delta);
        if(tid==0)store_projection(sum,output,static_cast<std::int64_t>(token)*N+row,Output);
    }
}
// HC bottleneck and injection read the same normalized streams. Distinct
// rows retain their original weights and BF16 epilogues in one launch.
__global__ void narrow_projection_pair(const __nv_bfloat16* input,const __nv_bfloat16* down,
    const __nv_bfloat16* injection,__nv_bfloat16* bottleneck,__nv_bfloat16* gates){
    const int row=blockIdx.x,token=blockIdx.y,tid=threadIdx.x,lane=tid&31;
    const auto* weight=row<256?down+row*8192:injection+(row-256)*8192;
    double sum=0;
    for(int k=tid;k<8192;k+=256)sum+=static_cast<double>(__bfloat162float(input[token*8192+k]))*
        static_cast<double>(__bfloat162float(weight[k]));
    for(int delta=16;delta;delta/=2)sum+=__shfl_down_sync(0xffffffffU,sum,delta);
    __shared__ double partial[8];
    if(lane==0)partial[tid/32]=sum;
    __syncthreads();
    if(tid<32){
        sum=tid<8?partial[tid]:0.;
        for(int delta=16;delta;delta/=2)sum+=__shfl_down_sync(0xffffffffU,sum,delta);
        if(tid==0){
            if(row<256)store_projection(sum,bottleneck,static_cast<std::int64_t>(token)*256+row,Epilogue::Bottleneck);
            else store_projection(sum,gates,static_cast<std::int64_t>(token)*4+row-256,Epilogue::Injection);
        }
    }
}
// A short verifier has the same HC weight rows for every token. Eight split-K
// warps read each original row once and contract all columns before the BF16
// epilogue. Injection rows share the same launch and reduction.
template<int T>
__global__ __launch_bounds__(256,2) void short_projection_pair(const __nv_bfloat16* input,
    const __nv_bfloat16* down,const __nv_bfloat16* injection,
    __nv_bfloat16* bottleneck,__nv_bfloat16* gates){
    const int row=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const auto* weight=row<256?down+row*8192:injection+(row-256)*8192;
    double sums[T]={};
    for(int k=tid;k<8192;k+=256){
        const double w=__bfloat162float(weight[k]);
#pragma unroll
        for(int t=0;t<T;++t)sums[t]+=w*static_cast<double>(__bfloat162float(input[t*8192+k]));
    }
    __shared__ double partial[T][8];
#pragma unroll
    for(int t=0;t<T;++t){
        for(int d=16;d;d/=2)sums[t]+=__shfl_down_sync(0xffffffffU,sums[t],d);
        if(lane==0)partial[t][warp]=sums[t];
    }
    __syncthreads();
    if(warp<T){
        double sum=lane<8?partial[warp][lane]:0.;
        for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffffU,sum,d);
        if(lane==0){
            if(row<256)store_projection(sum,bottleneck,warp*256+row,Epilogue::Bottleneck);
            else store_projection(sum,gates,warp*4+row-256,Epilogue::Injection);
        }
    }
}
template <int K, int N, Epilogue Output>
__global__ void project(const __nv_bfloat16* input, const __nv_bfloat16* weight,
                         __nv_bfloat16* output) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32, token = blockIdx.y;
    if (row >= N) return;
    double dot = 0;
    for (int k = lane; k < K; k += 32) {
        dot += static_cast<double>(__bfloat162float(input[static_cast<std::int64_t>(token) * K + k])) *
                   static_cast<double>(__bfloat162float(weight[static_cast<std::int64_t>(row) * K + k]));
    }
    for(int delta=16;delta;delta/=2)dot+=__shfl_down_sync(0xffffffffU,dot,delta);
    if (lane == 0) {
        store_projection(dot,output,static_cast<std::int64_t>(token)*N+row,Output);
    }
}

// The four warps own the four stream gates of one output coordinate. Retain
// projection, sigmoid and product BF16 boundaries in registers, and publish
// only the complete mixed output. No materialized 8192-wide gate image.
__global__ void project_mix(const __nv_bfloat16* bottleneck,const __nv_bfloat16* weight,
                           const __nv_bfloat16* norm,__nv_bfloat16* mixed){
    const int d=blockIdx.x,token=blockIdx.y,lane=threadIdx.x&31,s=threadIdx.x/32;
    const int row=s*2048+d;
    double dot=0;
    for(int k=lane;k<256;k+=32)dot+=static_cast<double>(__bfloat162float(bottleneck[token*256+k]))*
        static_cast<double>(__bfloat162float(weight[detail::bf16_hc_up_offset(row,k)]));
    for(int delta=16;delta;delta/=2)dot+=__shfl_down_sync(0xffffffffU,dot,delta);
    __shared__ float product[4];
    if(lane==0){
        const double projected=__bfloat162float(__float2bfloat16_rn(static_cast<float>(dot)));
        const float gate=__bfloat162float(__float2bfloat16_rn(static_cast<float>(1./(1.+exp(-projected)))));
        product[s]=__bfloat162float(__float2bfloat16_rn(gate*__bfloat162float(norm[token*8192+row])));
    }
    __syncthreads();
    if(threadIdx.x==0){
        float sum=0;for(int stream=0;stream<4;++stream)sum+=product[stream];
        mixed[token*2048+d]=__float2bfloat16_rn(sum*.25F);
    }
}

// A warp reads one unchanged stream's projection row once for the entire
// short block. Token lanes perform the nonlinear epilogue concurrently.
template<int T>
__global__ void project_mix_short(const __nv_bfloat16* bottleneck,const __nv_bfloat16* weight,
                                  const __nv_bfloat16* norm,__nv_bfloat16* mixed){
    const int d=blockIdx.x,lane=threadIdx.x&31,stream=threadIdx.x/32;
    const int row=stream*2048+d;
    double sums[T]={};
    for(int k=lane*4;k<256;k+=128){
        const uint2 raw_weight=__ldg(reinterpret_cast<const uint2*>(weight+detail::bf16_hc_up_offset(row,k)));
        const auto* weights=reinterpret_cast<const __nv_bfloat16*>(&raw_weight);
#pragma unroll
        for(int t=0;t<T;++t){
            const uint2 raw_input=__ldg(reinterpret_cast<const uint2*>(bottleneck+t*256+k));
            const auto* values=reinterpret_cast<const __nv_bfloat16*>(&raw_input);
#pragma unroll
            for(int j=0;j<4;++j)sums[t]+=static_cast<double>(__bfloat162float(weights[j]))*
                static_cast<double>(__bfloat162float(values[j]));
        }
    }
    double projected=0;
#pragma unroll
    for(int t=0;t<T;++t){
        for(int delta=16;delta;delta/=2)sums[t]+=__shfl_down_sync(0xffffffffU,sums[t],delta);
        const double value=__shfl_sync(0xffffffffU,sums[t],0);
        if(lane==t)projected=value;
    }
    __shared__ float products[T][4];
    if(lane<T){
        const double rounded=__bfloat162float(__float2bfloat16_rn(static_cast<float>(projected)));
        const float gate=__bfloat162float(__float2bfloat16_rn(static_cast<float>(1./(1.+exp(-rounded)))));
        products[lane][stream]=__bfloat162float(__float2bfloat16_rn(gate*__bfloat162float(norm[lane*8192+row])));
    }
    __syncthreads();
    if(threadIdx.x<T){
        const int token=threadIdx.x;
        float sum=0;for(int s=0;s<4;++s)sum+=products[token][s];
        mixed[token*2048+d]=__float2bfloat16_rn(sum*.25F);
    }
}

template<class A16>
__global__ void inject(const A16* branch, const A16* gates,
                        A16* residual) {
    const int d = blockIdx.x * 256 + threadIdx.x, s = blockIdx.y, token = blockIdx.z;
    if (d >= 2048) return;
    const auto at = static_cast<std::int64_t>(token) * 8192 + s * 2048 + d;
    const auto injection = detail::a16_round<A16>(
        detail::a16_value(branch[static_cast<std::int64_t>(token) * 2048 + d]) *
        detail::a16_value(gates[token * 4 + s]));
    residual[at] = detail::a16_round<A16>(detail::a16_value(residual[at]) + detail::a16_value(injection));
}

template<class A16>
__global__ void bottleneck_epilogue(A16* values,int count){
    const int i=blockIdx.x*256+threadIdx.x;
    if(i<count){
        const auto x=detail::a16_value(detail::a16_round<A16>(detail::a16_value(values[i])*.25F));
        if constexpr(std::is_same_v<A16,__half>)values[i]=__float2half_rn(x/(1.F+expf(-x)));
        else values[i]=detail::a16_round<A16>(static_cast<double>(x)/(1.+exp(-static_cast<double>(x))));
    }
}
template<class A16>
__global__ void mix_projected(const A16* projection,const A16* norm,
                              A16* mixed,int tokens){
    const int d=blockIdx.x*256+threadIdx.x,token=blockIdx.y;
    if(d>=2048 || token>=tokens)return;
    float sum=0;
    for(int s=0;s<4;++s){
        const int at=token*8192+s*2048+d;
        const float projected=detail::a16_value(projection[at]);
        float gate;
        if constexpr(std::is_same_v<A16,__half>)gate=__half2float(__float2half_rn(1.F/(1.F+expf(-projected))));
        else gate=detail::a16_value(detail::a16_round<A16>(1./(1.+exp(-static_cast<double>(projected)))));
        sum+=detail::a16_value(detail::a16_round<A16>(gate*detail::a16_value(norm[at])));
    }
    mixed[token*2048+d]=detail::a16_round<A16>(sum*.25F);
}
__global__ void fp16_injection(const __half* input,const __nv_bfloat16* weights,__half* output){
    const int row=blockIdx.x,token=blockIdx.y,lane=threadIdx.x&31,warp=threadIdx.x/32;
    double sum=0;
    for(int k=threadIdx.x;k<8192;k+=128)sum+=static_cast<double>(__half2float(input[static_cast<std::int64_t>(token)*8192+k]))*
        __bfloat162float(weights[row*8192+k]);
    for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffffU,sum,d);
    __shared__ double partial[4];if(lane==0)partial[warp]=sum;__syncthreads();
    if(warp==0){
        sum=lane<4?partial[lane]:0.;for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffffU,sum,d);
        if(lane==0){const float value=__half2float(__float2half_rn(__half2float(__double2half(sum))*.25F));
            output[token*4+row]=__float2half_rn(2.F*__half2float(__float2half_rn(1.F/(1.F+expf(-value)))));}
    }
}
// Four stream warps share one output tile. The original FP16 projection,
// sigmoid, gated product and four-stream mean boundaries stay in registers.
// K64 FP32 products join in the same order as the standalone projection.


// Independent K64 producers retain the standalone Linear contraction and
// chronological join. The final producer for each N32 tile applies the
// bottleneck epilogue; no CTA waits for another resident CTA. The preceding
// normalization clears the eight caller-owned counters before this launch.
struct HcDownPackets {unsigned long long* rank[4];};
__device__ __forceinline__ void hc_packet_store(unsigned long long* to,unsigned long long word){
    asm volatile("st.volatile.global.u64 [%0], %1;"::"l"(to),"l"(word):"memory");
}
__device__ __forceinline__ unsigned long long hc_packet_read(const unsigned long long* from){
    unsigned long long word;
    asm volatile("ld.volatile.global.u64 %0, [%1];":"=l"(word):"l"(from));return word;
}
__device__ void hc_down_publish(HcDownPackets boxes,int rank,unsigned phase,int pack,uint4 payload){
    const unsigned words[4]{payload.x,payload.y,payload.z,payload.w};
#pragma unroll
    for(int peer=0;peer<4;++peer){
        auto* destination=boxes.rank[peer]+((phase*4+rank)*kGatedResidualTp4PacketPacks+pack)*4;
#pragma unroll
        for(int j=0;j<4;++j)hc_packet_store(destination+j,words[j]);
    }
}

__device__ __forceinline__ uint4 hc_load_cg(const void* address){
    uint4 v;asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(address):"memory");return v;
}
__device__ __forceinline__ void hc_load_input(const __half* p,unsigned (&v)[8]){
#pragma unroll
    for(int j=0;j<2;++j){const auto raw=detail::volta_scaled_fp16_pack8(hc_load_cg(p+j*8));
        v[j*4]=raw.x;v[j*4+1]=raw.y;v[j*4+2]=raw.z;v[j*4+3]=raw.w;}
}
__device__ __forceinline__ void hc_load_image(const __half* p,unsigned (&v)[8]){
#pragma unroll
    for(int j=0;j<2;++j){const auto raw=hc_load_cg(p+j*8);
        v[j*4]=raw.x;v[j*4+1]=raw.y;v[j*4+2]=raw.z;v[j*4+3]=raw.w;}
}
__device__ __forceinline__ float hc_read_half(const __half* p){
    unsigned short v;asm volatile("ld.global.cg.u16 %0, [%1];":"=h"(v):"l"(p):"memory");return __half2float(*reinterpret_cast<__half*>(&v));
}
template<int Tokens,bool Distributed,bool Coherent=false,bool UseImage=false,bool StageWeights=false>
__device__ __forceinline__ void hc_down_body(
    const __half* input,const __nv_bfloat16* down,const __nv_bfloat16* injection,
    __half* bottleneck,__half* gates,float* partial,unsigned* completion,
    int rank,HcDownPackets boxes,unsigned phase,int assigned_task=-1,
    const __half* normalized_instruction=nullptr,const uint4* staged=nullptr){
    const int task=assigned_task<0?int(blockIdx.x):assigned_task,tid=threadIdx.x,lane=tid&31,warp=tid/32;
    constexpr bool Narrow=Distributed && (Tokens>1 || Coherent);
    constexpr int Threads=Narrow?256:128,Rows=Narrow?8:32;
    constexpr int Groups=Narrow?32:4,Producers=128/Groups;
    constexpr int Tasks=(Distributed?64:256)/Rows*Producers;
    if(task>=Tasks+4 || (task>=Tasks && !injection))return;
    if(task>=Tasks){
        const int row=task-Tasks;
        double sums[Tokens]={};
        for(int k=tid;k<8192;k+=Threads){
            const double weight=__bfloat162float(injection[row*8192+k]);
#pragma unroll
            for(int t=0;t<Tokens;++t)sums[t]+=static_cast<double>((Coherent?hc_read_half(input+t*8192+k):__half2float(input[t*8192+k])))*weight;
        }
        __shared__ double reduction[Tokens][Threads/32];
#pragma unroll
        for(int t=0;t<Tokens;++t){
            for(int d=16;d;d/=2)sums[t]+=__shfl_down_sync(0xffffffffU,sums[t],d);
            if(lane==0)reduction[t][warp]=sums[t];
        }
        __syncthreads();
        if(warp==0){
#pragma unroll
            for(int t=0;t<Tokens;++t){
                double sum=lane<Threads/32?reduction[t][lane]:0.;
                for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffffU,sum,d);
                if(lane==0){
                    const float value=__half2float(__float2half_rn(__half2float(__double2half(sum))*.25F));
                    gates[t*4+row]=__float2half_rn(2.F*__half2float(__float2half_rn(1.F/(1.F+expf(-value)))));
                }
            }
        }
        return;
    }
    const int qp=(lane>>2)&3,tile=task/Producers,group=(task%Producers)*Groups+(Narrow?warp*4+qp:warp);
    const int first=Distributed?rank*64:0;
    const int r=(lane&3)+((lane&16)?4:0),row=first+tile*Rows+(Narrow?0:qp*8)+r;
    float product[8]={};
#pragma unroll
    for(int part=0;part<4;++part){
        unsigned a[8]={},b[8];
        if(r<Tokens){
            if constexpr(UseImage)hc_load_image(normalized_instruction+r*8192+group*64+part*16,a);
            else if constexpr(Coherent)hc_load_input(input+r*8192+group*64+part*16,a);
            else detail::volta_scaled_a16_load16(input+r*8192+group*64+part*16,a);
        }
        if constexpr(StageWeights){
            const uint4 lo=staged[(2*part)*256+tid],hi=staged[(2*part+1)*256+tid];
            b[0]=lo.x;b[1]=lo.y;b[2]=lo.z;b[3]=lo.w;
            b[4]=hi.x;b[5]=hi.y;b[6]=hi.z;b[7]=hi.w;
        }else detail::volta_scaled_a16_load16(down+row*8192+group*64+part*16,b);
#pragma unroll
        for(int step=0;step<4;++step)volta_mma_qp_n(product,a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
    }
#pragma unroll
    for(int j=0;j<8;++j){
        const int token=(j&2)+((lane&16)?4:0)+(lane&1);
        const int col=first+tile*Rows+(Narrow?0:qp*8)+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(token<Tokens)partial[(group*Tokens+token)*256+col]=product[j];
    }
    __threadfence();
    __syncthreads();
    __shared__ int last;
    if(tid==0)last=atomicAdd(completion+tile,1U)==Producers-1;
    __syncthreads();
    if(!last)return;
    const volatile float* ready=partial;
    __shared__ __align__(16) __half published[Tokens][Rows];
    for(int at=tid;at<((Tokens*Rows+31)/32)*32;at+=Threads){
        const int token=at/Rows,col=first+tile*Rows+at%Rows;
        const bool valid=token<Tokens;
        float sum=0;
        if(valid)for(int k=0;k<128;++k)sum+=ready[(k*Tokens+token)*256+col];
        sum*=0x1p-16F;
        __half projected=__float2half_rn(sum);
        if constexpr(Narrow){
            unsigned mask=__ballot_sync(0xffffffffU,valid && !isfinite(sum));
            // A scaled-input overflow affects all eight output rows for its
            // token. Share the input read across their independent FP64 dots;
            // each row keeps its original lane-strided products and shuffle join.
            while(mask){
                const int owner=__ffs(mask)-1;
                const int selected_token=__shfl_sync(0xffffffffU,token,owner);
                const unsigned retired=__ballot_sync(0xffffffffU,token==selected_token);
                double exact[8]={};
#pragma unroll 1
                for(int k=lane;k<8192;k+=32){
                    const double x=Coherent?hc_read_half(input+selected_token*8192+k):__half2float(input[selected_token*8192+k]);
#pragma unroll
                    for(int j=0;j<8;++j)exact[j]+=x*__bfloat162float(down[(first+tile*Rows+j)*8192+k]);
                }
#pragma unroll
                for(int j=0;j<8;++j){
                    for(int d=16;d;d>>=1)exact[j]+=__shfl_down_sync(0xffffffffU,exact[j],d);
                    exact[j]=__shfl_sync(0xffffffffU,exact[j],0);
                }
#pragma unroll
                for(int j=0;j<8;++j)if(((mask>>lane)&1U) && token==selected_token && at%Rows==j)
                    projected=__double2half(exact[j]);
                mask&=~retired;
            }
        }else if(!isfinite(sum)){
            double exact=0;
            for(int k=0;k<8192;++k)exact+=static_cast<double>((Coherent?hc_read_half(input+token*8192+k):__half2float(input[token*8192+k])))*
                __bfloat162float(down[col*8192+k]);
            projected=__double2half(exact);
        }
        const float value=__half2float(__float2half_rn(__half2float(projected)*.25F));
        const auto result=__float2half_rn(value/(1.F+expf(-value)));
        if(valid){
            if constexpr(Distributed)published[token][at%Rows]=result;
            else bottleneck[token*256+col]=result;
        }
    }
    if constexpr(Distributed){
        __syncthreads();
        constexpr int Packs=Rows/8;
        if(tid<Tokens*Packs){
            const int token=tid/Packs,pack=token*8+tile*Packs+tid%Packs;
            hc_down_publish(boxes,rank,phase,pack,
                *reinterpret_cast<const uint4*>(&published[token][(tid%Packs)*8]));
        }
    }
}

template<int Tokens,bool Distributed=false>
__global__ __launch_bounds__((Distributed && Tokens>1)?256:128,2) void fp16_down_injection_short(
    const __half* input,const __nv_bfloat16* down,const __nv_bfloat16* injection,
    __half* bottleneck,__half* gates,float* partial,unsigned* completion,
    int rank=0,HcDownPackets boxes={},const unsigned* epoch=nullptr){
    hc_down_body<Tokens,Distributed>(input,down,injection,bottleneck,gates,partial,completion,rank,boxes,epoch?*epoch&1U:0U);
}

__device__ __forceinline__ void hc_receive_down(HcDownPackets boxes,int rank,unsigned phase,__half* output,
                               __half* instruction_image,int tokens){
    const int item=threadIdx.x;
    if(item<tokens*32){
        const int token=item/32,source=(item%32)/8,pack=token*8+item%8;
        auto* address=boxes.rank[rank]+((phase*4+source)*kGatedResidualTp4PacketPacks+pack)*4;
        unsigned words[4];
#pragma unroll
        for(int j=0;j<4;++j){
            unsigned long long word;
            do{word=hc_packet_read(address+j);}while(word==~0ULL);
            words[j]=static_cast<unsigned>(word);
        }
        const uint4 raw=make_uint4(words[0],words[1],words[2],words[3]);
        const int offset=token*256+source*64+(item%8)*8;
        *reinterpret_cast<uint4*>(output+offset)=raw;
        *reinterpret_cast<uint4*>(instruction_image+offset)=detail::volta_scaled_fp16_pack8(raw);
#pragma unroll
        for(int j=0;j<4;++j)hc_packet_store(address+j,~0ULL);
    }
    __syncthreads();
}

__global__ void hc_down_receive(HcDownPackets boxes,int rank,unsigned* epoch,__half* output,
                               __half* instruction_image,int tokens){
    const unsigned generation=*epoch;
    hc_receive_down(boxes,rank,generation&1U,output,instruction_image,tokens);
    // A materialized call invalidates compound-call tags on this page. This
    // keeps generation wrap valid even across a long run of materialized calls.
    // No peer can publish the same page two calls ahead before our up exchange.
    if(threadIdx.x<4){
        const unsigned phase=generation&1U;
        hc_packet_store(boxes.rank[rank]+((phase*4+threadIdx.x)*kGatedResidualTp4PacketPacks+432)*4,~0ULL);
        hc_packet_store(boxes.rank[rank]+((phase*4+rank)*kGatedResidualTp4PacketPacks+433)*4+threadIdx.x,~0ULL);
    }
    __syncthreads();
    if(threadIdx.x==0)*epoch=generation+1U;
}

// Four K64 producer warps per stream expose the HC up projection and its
// nonlinear epilogue concurrently. The ordered four-term join retains the
// original FP16 projection/sigmoid/product boundaries and final stream mean.
// A warp's quadpairs cover two streams and sixteen output columns. This halves
// the block and doubles the independent column tiles without changing any dot.
__global__ __launch_bounds__(256,2) void fp16_project_mix_short(const __half* input,
    const __nv_bfloat16* weight,const __half* normalized,__half* output,int tokens){
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,k64=warp%4,qp=(lane>>2)&3;
    const int stream=(warp/4)*2+qp/2;
    const int r=(lane&3)+((lane&16)?4:0),row=stream*2048+blockIdx.x*16+(qp%2)*8+r;
    float partial[8]={};
#pragma unroll
    for(int group=0;group<4;++group){
        unsigned a[8]={},b[8];
        if(r<tokens)detail::volta_scaled_a16_load16(input+r*256+k64*64+group*16,a);
        detail::volta_scaled_a16_load16(weight+detail::bf16_hc_up_offset(row,k64*64+group*16),b);
#pragma unroll
        for(int step=0;step<4;++step)volta_mma_qp_n(partial,a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
    }
    __shared__ float contractions[4][8][4][16],products[8][4][16];
#pragma unroll
    for(int i=0;i<8;++i){
        const int token=(i&2)|((lane&16)?4:0)|(lane&1);
        const int col=(qp%2)*8+(i&1)+(((lane>>1)&1)<<1)+((i>>2)<<2);
        contractions[k64][token][stream][col]=partial[i];
    }
    __syncthreads();
    for(int at=threadIdx.x;at<tokens*4*16;at+=256){
        const int col=at%16,s=(at/16)%4,token=at/64;
        const int output_row=s*2048+blockIdx.x*16+col;
        float value=0;
#pragma unroll
        for(int k=0;k<4;++k)value+=contractions[k][token][s][col];
        value*=0x1p-16F;
        __half projection;
        if(isfinite(value))projection=__float2half_rn(value);
        else{
            double exact=0;
            for(int k=0;k<256;++k)exact+=static_cast<double>(__half2float(input[token*256+k]))*
                __bfloat162float(weight[detail::bf16_hc_up_offset(output_row,k)]);
            projection=__double2half(exact);
        }
        const float gate=__half2float(__float2half_rn(1.F/(1.F+expf(-__half2float(projection)))));
        products[token][s][col]=__half2float(__float2half_rn(gate*__half2float(normalized[token*8192+output_row])));
    }
    __syncthreads();
    for(int at=threadIdx.x;at<tokens*16;at+=256){
        const int token=at/16,col=at%16;
        float value=0;
#pragma unroll
        for(int s=0;s<4;++s)value+=products[token][s][col];
        output[token*2048+blockIdx.x*16+col]=__float2half_rn(value*.25F);
    }
}

constexpr int HC_UP_RECEIVER_THREAD = 128;
constexpr int HC_UP_RECEIVER_BLOCK = 60;

// A K64 up warp consumes just one rank's bottleneck slice. Four otherwise idle
// CTA half-blocks translate arrived slices and publish independently. This
// retains both the FP16 carrier and its scaled Volta instruction image.
__device__ __forceinline__ unsigned long long* hc_slice_ready(
    HcDownPackets boxes, int rank, unsigned phase, int source) {
    return boxes.rank[rank] + ((phase * 4 + source) * kGatedResidualTp4PacketPacks + 433) * 4 + 2;
}

__device__ __forceinline__ void hc_receive_down_slice(
    HcDownPackets boxes, int rank, int source, unsigned phase, unsigned long long generation,
    __half* output, __half* instruction_image, int tokens) {
    const int pack = int(threadIdx.x) - HC_UP_RECEIVER_THREAD;
    if (pack < tokens * 8) {
        auto* address = boxes.rank[rank] + ((phase * 4 + source) * kGatedResidualTp4PacketPacks + pack) * 4;
        unsigned long long a, b, c, d;
        do {
            asm volatile(
                "ld.volatile.global.v2.u64 {%0,%1}, [%4];\n"
                "ld.volatile.global.v2.u64 {%2,%3}, [%4+16];"
                : "=l"(a), "=l"(b), "=l"(c), "=l"(d) : "l"(address) : "memory");
        } while ((a | b | c | d) >> 32);
        const auto raw = make_uint4(static_cast<unsigned>(a), static_cast<unsigned>(b),
                                    static_cast<unsigned>(c), static_cast<unsigned>(d));
        const int offset = (pack / 8) * 256 + source * 64 + (pack % 8) * 8;
        *reinterpret_cast<uint4*>(output + offset) = raw;
        *reinterpret_cast<uint4*>(instruction_image + offset) = detail::volta_scaled_fp16_pack8(raw);
        asm volatile(
            "st.volatile.global.v2.u64 [%0], {%1,%1};\n"
            "st.volatile.global.v2.u64 [%0+16], {%1,%1};"
            :: "l"(address), "l"(~0ULL) : "memory");
    }
    // Exactly warps 4..7 participate. Collect their stores before publishing.
    asm volatile("bar.sync 1, 128;" ::: "memory");
    if (pack == 0) {
        auto* ready = hc_slice_ready(boxes, rank, phase, source);
        asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ready), "l"(generation) : "memory");
    }
}

__device__ __forceinline__ void hc_wait_down_slice(const unsigned long long* ready,
                                                   unsigned long long generation) {
    if ((threadIdx.x & 31) == 0) {
        unsigned long long seen;
        do {
            asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(seen) : "l"(ready) : "memory");
        } while (seen != generation);
    }
    __syncwarp();
}

template<int Threads,bool Coherent=false,bool WarpUp=false,bool Overlap=false,bool Receive=true>
__device__ __forceinline__ void hc_up_body(
    __half* input,const __nv_bfloat16* weight,const __half* normalized,
    __half* image,int tokens,int rank,HcDownPackets boxes,unsigned phase,
    unsigned long long generation=0){
    const int tid=threadIdx.x,lane=tid&31,k64=tid/32,stream=(lane>>2)&3;
    const int r=(lane&3)+((lane&16)?4:0),row=stream*2048+rank*512+blockIdx.x*8+r;
    __shared__ float contractions[4][8][4][8];
    if constexpr (Overlap && Receive) {
        if (tid >= HC_UP_RECEIVER_THREAD && blockIdx.x >= HC_UP_RECEIVER_BLOCK) {
            hc_receive_down_slice(boxes, rank, blockIdx.x - HC_UP_RECEIVER_BLOCK, phase, generation,
                input, image, tokens);
        }
    }
    if(tid<128){
        float partial[8]={};
        unsigned weights[4][8];
        if constexpr (Overlap) {
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                auto& b = weights[group];
                detail::volta_scaled_a16_load16(weight+detail::bf16_hc_up_offset(row,k64*64+group*16),b);
                asm volatile("" :: "r"(b[0]),"r"(b[1]),"r"(b[2]),"r"(b[3]),
                    "r"(b[4]),"r"(b[5]),"r"(b[6]),"r"(b[7]) : "memory");
            }
            hc_wait_down_slice(hc_slice_ready(boxes, rank, phase, k64), generation);
        }
#pragma unroll
        for(int group=0;group<4;++group){
            unsigned a[8]={};
            auto& b=weights[group];
            if(r<tokens){
                if constexpr(Coherent)hc_load_image(image+r*256+k64*64+group*16,a);
                else detail::volta_instruction_load16(image+r*256+k64*64+group*16,a);
            }
            if constexpr (!Overlap)
                detail::volta_scaled_a16_load16(weight+detail::bf16_hc_up_offset(row,k64*64+group*16),b);
#pragma unroll
            for(int step=0;step<4;++step)volta_mma_qp_n(partial,a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
        }
#pragma unroll
        for(int j=0;j<8;++j){
            const int token=(j&2)|((lane&16)?4:0)|(lane&1);
            const int col=(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
            contractions[k64][token][stream][col]=partial[j];
        }
    }
    __syncthreads();
    if constexpr (WarpUp) {
        // One warp combines the four streams for one token and publishes
        // the same FP16 mixed outputs to all ranks.
        const int token = tid / 32;
        if (token < tokens) {
            const int col = lane & 7, stream_index = lane / 8;
            const int out_row = stream_index * 2048 + rank * 512 + blockIdx.x * 8 + col;
            float projection = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k)
                projection += contractions[k][token][stream_index][col];
            projection *= 0x1p-16F;
            __half projected;
            if (isfinite(projection)) projected = __float2half_rn(projection);
            else {
                double exact = 0;
                for (int k = 0; k < 256; ++k)
                    exact += static_cast<double>(hc_read_half(input + token * 256 + k)) *
                        __bfloat162float(weight[detail::bf16_hc_up_offset(out_row, k)]);
                projected = __double2half(exact);
            }
            const float gate = __half2float(__float2half_rn(1.F / (1.F + expf(-__half2float(projected)))));
            const float norm = hc_read_half(normalized + token * 8192 + out_row);
            const float product = __half2float(__float2half_rn(gate * norm));
            float mixed = 0;
#pragma unroll
            for (int stream = 0; stream < 4; ++stream)
                mixed += __shfl_sync(0xffffffffU, product, stream * 8 + col);
            const unsigned bits = __half_as_ushort(__float2half_rn(mixed * .25F));
            const unsigned packed = bits | (__shfl_down_sync(0xffffffffU, bits, 1) << 16);
            if (lane < 8 && !(lane & 1)) {
                const int word = lane / 2, pack = token * 64 + blockIdx.x;
#pragma unroll
                for (int peer = 0; peer < 4; ++peer)
                    hc_packet_store(boxes.rank[peer] +
                        ((phase * 4 + rank) * kGatedResidualTp4PacketPacks + 48 + pack) * 4 + word,
                        packed);
            }
        }
    } else {
        __shared__ float products[8][4][8];
        __shared__ __align__(16) __half published[8][8];
        for(int at=tid;at<tokens*4*8;at+=Threads){
            const int col=at%8,s=(at/8)%4,token=at/32;
            const int output_row=s*2048+rank*512+blockIdx.x*8+col;
            float value=0;
#pragma unroll
            for(int k=0;k<4;++k)value+=contractions[k][token][s][col];
            value*=0x1p-16F;
            __half projection;
            if(isfinite(value))projection=__float2half_rn(value);
            else{
                double exact=0;for(int k=0;k<256;++k)exact+=double((Coherent?hc_read_half(input+token*256+k):__half2float(input[token*256+k])))*
                    __bfloat162float(weight[detail::bf16_hc_up_offset(output_row,k)]);
                projection=__double2half(exact);
            }
            const float gate=__half2float(__float2half_rn(1.F/(1.F+expf(-__half2float(projection)))));
            products[token][s][col]=__half2float(__float2half_rn(gate*(Coherent?hc_read_half(normalized+token*8192+output_row):__half2float(normalized[token*8192+output_row]))));
        }
        __syncthreads();
        for(int at=tid;at<tokens*8;at+=Threads){
            const int token=at/8,col=at%8;float sum=0;
#pragma unroll
            for(int s=0;s<4;++s)sum+=products[token][s][col];
            published[token][col]=__float2half_rn(sum*.25F);
        }
        __syncthreads();
        if(tid<tokens*4){
            const int token=tid/4,word=tid%4,pack=token*64+blockIdx.x;
            const unsigned value=reinterpret_cast<const unsigned*>(&published[token][0])[word];
#pragma unroll
            for(int peer=0;peer<4;++peer)
                hc_packet_store(boxes.rank[peer]+((phase*4+rank)*kGatedResidualTp4PacketPacks+48+pack)*4+word,value);
        }
    }
}
__global__ __launch_bounds__(128,2) void hc_up_shards(
    __half* input,const __nv_bfloat16* weight,const __half* normalized,
    __half* image,int tokens,int rank,HcDownPackets boxes,const unsigned* epoch){
    hc_up_body<128>(input,weight,normalized,image,tokens,rank,boxes,(*epoch^1U)&1U);
}
__global__ void hc_up_receive(HcDownPackets boxes,int rank,const unsigned* epoch,int tokens,__half* output){
    const unsigned phase=(*epoch^1U)&1U;
    const int at=blockIdx.x*blockDim.x+threadIdx.x;
    if(at>=tokens*4*64*4)return;
    const int source=at/(tokens*64*4),pack=(at/4)%(tokens*64),word=at%4;
    const int token=pack/64,col=pack%64;
    auto* address=boxes.rank[rank]+((phase*4+source)*kGatedResidualTp4PacketPacks+48+pack)*4+word;
    unsigned long long value;do{value=hc_packet_read(address);}while(value==~0ULL);
    *reinterpret_cast<unsigned*>(output+token*2048+source*512+col*8+word*2)=unsigned(value);
    hc_packet_store(address,~0ULL);
}


struct HcBranchSources {const __half* rank[4];};
// A normalized row starts as soon as its own token's reduced branch is
// complete. The second counter joins only the CTAs that wrote norm rows.
__device__ __forceinline__ void hc_wait_reduced(const unsigned* ready, unsigned required) {
    if (threadIdx.x == 0) {
        unsigned seen;
        do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                         : "=r"(seen) : "l"(ready) : "memory");
        } while ((seen & required) != required);
    }
    __syncthreads();
}

__device__ __forceinline__ void hc_wait_normalized(const unsigned* ready, unsigned required) {
    if (threadIdx.x == 0) {
        unsigned seen;
        do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                         : "=r"(seen) : "l"(ready) : "memory");
        } while (seen != required);
    }
    __syncthreads();
}
template<int Tokens,bool Add>
__device__ __forceinline__ void hc_sum_normalize(const __half* reduced,const __half* gates,__half* residual,
    const __nv_bfloat16* weight,__half* normalized,float eps,int assigned_row=-1){
    const int row=assigned_row<0?int(blockIdx.x):assigned_row;
    if(row>=4*Tokens)return;
    const int tid=threadIdx.x,s=row%4,t=row/4;
    const int base=t*8192+s*2048;
    __half values[8];float sum=0;
#pragma unroll
    for(int j=0;j<8;++j){
        const int d=tid+j*256;float value=__half2float(residual[base+d]);
        if constexpr(Add){
            const __half product=__float2half_rn(hc_read_half(reduced+t*2048+d)*__half2float(gates[t*4+s]));
            values[j]=__float2half_rn(value+__half2float(product));residual[base+d]=values[j];
        }else values[j]=residual[base+d];
        const float x=__half2float(values[j]);sum+=x*x;
    }
    for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffffU,sum,d);
    __shared__ float partial[8],inverse;
    if((tid&31)==0)partial[tid/32]=sum;
    __syncthreads();
    if(tid<32){sum=tid<8?partial[tid]:0.F;
        for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffffU,sum,d);
        if(tid==0)inverse=1.F/sqrtf(sum/2048.F+eps);}
    __syncthreads();
#pragma unroll
    for(int j=0;j<8;++j){const int d=tid+j*256;
        normalized[base+d]=__float2half_rn(__half2float(values[j])*inverse*(1.F+__bfloat162float(weight[s*2048+d])));}
}

template<int Tokens>
__global__ __launch_bounds__(256,1) void hc_sum_mix(HcBranchSources branch,const __half* old_gates,__half* residual,
    const __nv_bfloat16* norm_weight,const __nv_bfloat16* down_weight,const __nv_bfloat16* up_weight,
    const __nv_bfloat16* injection,float eps,__half* normalized,__half* bottleneck,__half* image,
    __half* gates,__half* mixed,float* partial,unsigned* completion,int rank,HcDownPackets boxes,unsigned* epoch){
    const int tid = threadIdx.x;
    unsigned generation;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(generation) : "l"(epoch) : "memory");
    const unsigned phase = generation & 1U;
    const unsigned long long ready_tag = static_cast<unsigned long long>(generation) << 32;
    auto* metadata = boxes.rank[rank] + ((phase * 4 + rank) * kGatedResidualTp4PacketPacks + 433) * 4;
    auto* reduced_ready = reinterpret_cast<unsigned*>(metadata + 1);
    auto* normalized_ready = reduced_ready + 1;
    if (blockIdx.x == 0) {
        if (tid < 8) completion[tid] = 0;
        __syncthreads();
        if (tid == 0) {
            *reduced_ready = 0;
            *normalized_ready = 0;
#pragma unroll
            for (int source = 0; source < 4; ++source)
                hc_packet_store(hc_slice_ready(boxes, rank, phase, source), ~0ULL);
            __threadfence_system();
            for (int peer = 0; peer < 4; ++peer) {
                hc_packet_store(boxes.rank[peer] + ((phase * 4 + rank) * kGatedResidualTp4PacketPacks + 432) * 4,
                                ready_tag);
            }
        }
    }
    constexpr int Producers = 4;
    constexpr int ProducerBase = 64 - 6 * Producers;
    constexpr int PacksPerProducer = 256 / Producers;
    const int producer = int(blockIdx.x) - ProducerBase;
    const bool owns_branch = producer >= 0 && producer < Tokens * Producers;
    if (owns_branch) {
        if (tid < 4) {
            const auto* tag = boxes.rank[rank] + ((phase * 4 + tid) * kGatedResidualTp4PacketPacks + 432) * 4;
            while (hc_packet_read(tag) != ready_tag) {}
        }
        __syncthreads();
    } else if (tid == 0) {
        // Only branch producers read peer activation data. Consumers wait
        // for their rank's counter reset before observing the local counter.
        const auto* tag = boxes.rank[rank] + ((phase * 4 + rank) * kGatedResidualTp4PacketPacks + 432) * 4;
        while (hc_packet_read(tag) != ready_tag) {}
    }

    // Reduced branch storage retires before any projection uses its alias.
    auto* reduced = reinterpret_cast<__half*>(partial);
    if (owns_branch) {
        if (tid < PacksPerProducer) {
            const int token = producer / Producers;
            const int col = (producer % Producers * PacksPerProducer + tid) * 8;
            const uint4 words[4]{
                hc_load_cg(branch.rank[0] + token * 2048 + col),
                hc_load_cg(branch.rank[1] + token * 2048 + col),
                hc_load_cg(branch.rank[2] + token * 2048 + col),
                hc_load_cg(branch.rank[3] + token * 2048 + col)};
            __align__(16) __half result[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                double total = __half2float(reinterpret_cast<const __half*>(&words[0])[j]);
#pragma unroll
                for (int r = 1; r < 4; ++r) {
                    total += __half2float(reinterpret_cast<const __half*>(&words[r])[j]);
                }
                result[j] = __double2half(total);
            }
            *reinterpret_cast<uint4*>(reduced + token * 2048 + col) =
                *reinterpret_cast<const uint4*>(result);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned unused;
            asm volatile("atom.acq_rel.gpu.global.or.b32 %0, [%1], %2;"
                         : "=r"(unused) : "l"(reduced_ready), "r"(1U << producer) : "memory");
        }
    }

    if (blockIdx.x < 4 * Tokens) {
        const unsigned token_mask = ((1U << Producers) - 1U) << ((blockIdx.x / 4) * Producers);
        hc_wait_reduced(reduced_ready, token_mask);
        hc_sum_normalize<Tokens, true>(reduced, old_gates, residual, norm_weight, normalized, eps);
        __syncthreads();
        if (tid == 0) {
            unsigned unused;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                         : "=r"(unused) : "l"(normalized_ready) : "memory");
        }
    }
    hc_wait_normalized(normalized_ready, 4 * Tokens);
    hc_down_body<Tokens,true,true>(normalized,down_weight,injection,
        bottleneck,gates,partial,completion,rank,boxes,phase);
    __syncthreads();
    hc_up_body<256,true,true,true>(bottleneck,up_weight,normalized,image,Tokens,rank,boxes,phase,ready_tag|3U);
    __syncthreads();
    for(int at=tid;at<Tokens*4*4;at+=256){
        const int word=at%4,token=(at/4)%Tokens,source=at/(4*Tokens),pack=token*64+blockIdx.x;
        auto* address=boxes.rank[rank]+((phase*4+source)*kGatedResidualTp4PacketPacks+48+pack)*4+word;
        unsigned long long value;do{value=hc_packet_read(address);}while(value==~0ULL);
        *reinterpret_cast<unsigned*>(mixed+token*2048+source*512+blockIdx.x*8+word*2)=unsigned(value);
        hc_packet_store(address,~0ULL);
    }
    __syncthreads();
    if(blockIdx.x==0 && tid==0)*epoch=generation+1U;
}
constexpr int hc_cooperative_max_tokens = 5;
constexpr int hc_stage_bytes = 4 * 2 * 256 * sizeof(uint4);

template<int Tokens>
struct HcGeometry {
    static constexpr int norm = 4 * Tokens;
    static constexpr int down = 8 * Tokens;
    static constexpr int inject = down + 32;
    static constexpr int receive = inject + 4;
    static constexpr int blocks = receive + 4;
    static constexpr unsigned full_norm = (1U << (4 * Tokens)) - 1U;
    static constexpr unsigned norm_stream = full_norm & 0x11111111U;
};

__device__ __forceinline__ void hc_stage_down_weights(
    const __nv_bfloat16* weight, int task, int rank, uint4* stage) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int group = (task % 4) * 32 + (tid / 32) * 4 + ((lane >> 2) & 3);
    const int row = rank * 64 + (task / 4) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        unsigned words[8];
        detail::volta_scaled_a16_load16(weight + row * 8192 + group * 64 + k * 16, words);
        stage[(2 * k) * 256 + tid] = make_uint4(words[0], words[1], words[2], words[3]);
        stage[(2 * k + 1) * 256 + tid] = make_uint4(words[4], words[5], words[6], words[7]);
    }
}

__device__ __forceinline__ void hc_arrive_bit(unsigned* ready, unsigned bits) {
    if (threadIdx.x == 0) {
        [[maybe_unused]] unsigned unused;
        asm volatile("atom.acq_rel.gpu.global.or.b32 %0, [%1], %2;"
                     : "=r"(unused) : "l"(ready), "r"(bits) : "memory");
    }
}

template<int Tokens>
__global__ __launch_bounds__(256, 1) void hc_cooperative(
    HcBranchSources branch, const __half* old_gates, __half* residual,
    const __nv_bfloat16* norm_weight, const __nv_bfloat16* down_weight,
    const __nv_bfloat16* up_weight, const __nv_bfloat16* injection, float eps,
    __half* normalized, __half* normalized_instruction, __half* reduced,
    __half* bottleneck, __half* image, __half* gates, __half* mixed,
    float* partial, unsigned* completion, int rank, HcDownPackets boxes, unsigned* epoch) {
    extern __shared__ __align__(16) uint4 staged[];
    const int block = blockIdx.x, tid = threadIdx.x;
    unsigned generation;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(generation) : "l"(epoch) : "memory");
    const unsigned phase = generation & 1U;
    const unsigned long long rank_tag = static_cast<unsigned long long>(generation) << 32;
    const auto ready_for = [&](int source, int destination) {
        return boxes.rank[destination] +
            ((phase * 4 + source) * kGatedResidualTp4PacketPacks + 432) * 4;
    };
    auto* metadata = boxes.rank[rank] + ((phase * 4 + rank) * kGatedResidualTp4PacketPacks + 433) * 4;
    auto* reduced_ready = reinterpret_cast<unsigned*>(metadata + 1);
    auto* normalized_ready = reduced_ready + 1;
    if (block == 0) {
        if (tid < 9) completion[tid] = 0;
        __syncthreads();
        if (tid == 0) {
            *reduced_ready = 0;
            *normalized_ready = 0;
            for (int source = 0; source < 4; ++source)
                hc_packet_store(hc_slice_ready(boxes, rank, phase, source), ~0ULL);
            __threadfence_system();
            for (int peer = 0; peer < 4; ++peer)
                hc_packet_store(ready_for(rank, peer), rank_tag);
        }
    }

    if (block < HcGeometry<Tokens>::norm) {
        if (tid < 4) while (hc_packet_read(ready_for(tid, rank)) != rank_tag) {}
        __syncthreads();
        const int token = block / 4, shard = block % 4;
        if (tid < 64) {
            const int column = token * 2048 + (shard * 64 + tid) * 8;
            const uint4 words[4]{hc_load_cg(branch.rank[0] + column),
                                 hc_load_cg(branch.rank[1] + column),
                                 hc_load_cg(branch.rank[2] + column),
                                 hc_load_cg(branch.rank[3] + column)};
            __align__(16) __half value[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                double sum = __half2float(reinterpret_cast<const __half*>(&words[0])[j]);
#pragma unroll
                for (int source = 1; source < 4; ++source)
                    sum += __half2float(reinterpret_cast<const __half*>(&words[source])[j]);
                value[j] = __double2half(sum);
            }
            *reinterpret_cast<uint4*>(reduced + column) = *reinterpret_cast<const uint4*>(value);
        }
        __syncthreads();
        hc_arrive_bit(reduced_ready, 1U << block);
    } else {
        const int task = block - HcGeometry<Tokens>::down;
        if (block >= HcGeometry<Tokens>::down && block < HcGeometry<Tokens>::inject)
            hc_stage_down_weights(down_weight, task, rank, staged);
        if (tid == 0)
            while (hc_packet_read(ready_for(rank, rank)) != rank_tag) {}
        __syncthreads();

        if (block < HcGeometry<Tokens>::down) {
            const int row = block - HcGeometry<Tokens>::norm;
            hc_wait_reduced(reduced_ready, 15U << ((row / 4) * 4));
            hc_sum_normalize<Tokens, true>(
                reduced, old_gates, residual, norm_weight, normalized, eps, row);
            __syncthreads();
            const int offset = (row / 4) * 8192 + (row % 4) * 2048 + tid * 8;
            const auto raw = hc_load_cg(normalized + offset);
            *reinterpret_cast<uint4*>(normalized_instruction + offset) =
                detail::volta_scaled_fp16_pack8(raw);
            __syncthreads();
            hc_arrive_bit(normalized_ready, 1U << row);
        } else if (block < HcGeometry<Tokens>::inject) {
            constexpr unsigned stream_rows = HcGeometry<Tokens>::norm_stream;
            hc_wait_reduced(normalized_ready, stream_rows << (task % 4));
            hc_down_body<Tokens, true, true, true, true>(
                normalized, down_weight, injection, bottleneck, gates, partial, completion,
                rank, boxes, phase, task, normalized_instruction, staged);
        } else if (block < HcGeometry<Tokens>::receive) {
            if (injection) {
                hc_wait_reduced(normalized_ready, HcGeometry<Tokens>::full_norm);
                hc_down_body<Tokens, true, true>(
                    normalized, down_weight, injection, bottleneck, gates, partial, completion,
                    rank, boxes, phase, task);
            }
        } else if (tid >= HC_UP_RECEIVER_THREAD) {
            hc_receive_down_slice(
                boxes, rank, block - HcGeometry<Tokens>::receive, phase, rank_tag | 3U,
                bottleneck, image, Tokens);
        }
    }
    if (block < 64) {
        // The local K64 shard is required by each up tile. It is
        // published only after all four local normalized streams.
        hc_up_body<256, true, true, true, false>(
            bottleneck, up_weight, normalized, image, Tokens, rank, boxes, phase, rank_tag | 3U);
        __syncthreads();
        if (tid < Tokens * 16) {
            const int word = tid % 4, token = (tid / 4) % Tokens, source = tid / (4 * Tokens);
            const int pack = token * 64 + block;
            auto* addr = boxes.rank[rank] +
                ((phase * 4 + source) * kGatedResidualTp4PacketPacks + 48 + pack) * 4 + word;
            unsigned long long value;
            do { value = hc_packet_read(addr); } while (value == ~0ULL);
            *reinterpret_cast<unsigned*>(mixed + token * 2048 + source * 512 + block * 8 + word * 2) =
                static_cast<unsigned>(value);
            hc_packet_store(addr, ~0ULL);
        }
    }
    __syncthreads();
    if (tid == 0) {
        unsigned previous;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(previous) : "l"(completion + 8) : "memory");
        if (previous == HcGeometry<Tokens>::blocks - 1) *epoch = generation + 1U;
    }
}

Weight bf16_matrix(const Tensor& tensor,int rows,int columns,QuantLayout layout){
    Weight w;w.payload=tensor.data;w.payload_bytes=tensor.bytes();w.qdata=tensor.data;
    w.qtype=QType::BF16_CTRL;w.layout=layout;w.n=rows;w.k=columns;
    return w;
}
bool shape(const Tensor& tensor, int a, int b, int c = 1,DType dtype=DType::BF16) {
    return tensor.data && tensor.dtype == dtype && tensor.is_contiguous() &&
        tensor.ne[0] == a && tensor.ne[1] == b && tensor.ne[2] == c && tensor.ne[3] == 1;
}
bool hc_up_shape(const Tensor& tensor){
    return tensor.data && tensor.dtype==DType::BF16 && tensor.is_contiguous() &&
        tensor.ne[0]==16 && tensor.ne[1]==16 && tensor.ne[2]==4 && tensor.ne[3]==2048;
}
} // namespace

std::size_t gated_residual_workspace_bytes(int tokens) {
    if (tokens <= 0) throw std::invalid_argument("gated residual requires positive T");
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {8192, tokens});
    (void)layout.alloc(DType::BF16, {256, tokens});
    {
        {
            auto down=layout.scope();
            (void)layout.alloc_bytes(ops::linear_workspace_capacity_bytes(QType::BF16_CTRL,256,8192,
                ops::LinearPolicy::A16Only,1,tokens));
        }
        (void)layout.alloc(DType::BF16,{8192,tokens});
        (void)layout.alloc_bytes(ops::linear_workspace_capacity_bytes(QType::BF16_CTRL,8192,256,
            ops::LinearPolicy::A16Only,tokens,tokens));
    }
    WorkspaceLayoutBuilder short_layout;
    const int short_tokens=std::min(tokens,6);
    (void)short_layout.alloc(DType::FP16,{8192,short_tokens});
    (void)short_layout.alloc(DType::FP16,{256,short_tokens});
    (void)short_layout.alloc(DType::FP16,{256,short_tokens});
    (void)short_layout.alloc(DType::FP32,{256,short_tokens,128});
    (void)short_layout.alloc(DType::I32,{8});
    if (tokens < 4)
        return std::max(layout.peak_bytes(1),short_layout.peak_bytes(1));
    const int cooperative_tokens = std::min(tokens, hc_cooperative_max_tokens);
    WorkspaceLayoutBuilder cooperative;
    (void)cooperative.alloc(DType::FP16, {8192, cooperative_tokens});
    (void)cooperative.alloc(DType::FP16, {256, cooperative_tokens});
    (void)cooperative.alloc(DType::FP16, {256, cooperative_tokens});
    (void)cooperative.alloc(DType::FP32, {256, cooperative_tokens, 128});
    (void)cooperative.alloc(DType::I32,{9});
    (void)cooperative.alloc(DType::FP16, {8192, cooperative_tokens});
    (void)cooperative.alloc(DType::FP16, {2048, cooperative_tokens});
    return std::max({layout.peak_bytes(1),short_layout.peak_bytes(1),cooperative.peak_bytes(1)});
}

static void gated_residual_mix_impl(const Tensor& input, const GatedResidualWeights& weights,
                        float eps, Tensor& mixed, Tensor& gates,
                        WorkspaceArena& workspace, cudaStream_t stream,
                        const Tensor* branch=nullptr,const Tensor* old_gates=nullptr,Tensor* residual=nullptr,int first=0) {
    const int tokens = input.ne[2];
    if(input.dtype==DType::FP16){
        if(tokens<=0 || !shape(input,2048,4,tokens,DType::FP16) ||
            !shape(mixed,2048,tokens,1,DType::FP16) || !shape(weights.norm,2048,4) ||
            !shape(weights.down,8192,256) || !hc_up_shape(weights.up) ||
            !(eps>0) || !std::isfinite(eps) ||
            (weights.injection.data?(!shape(weights.injection,8192,4) || !shape(gates,4,tokens,1,DType::FP16)):gates.data!=nullptr))
            throw std::invalid_argument("FP16 HC requires original BF16 weights and four represented FP16 streams");
        auto scope=workspace.scope();
        auto normalized=workspace.alloc(DType::FP16,{8192,tokens});
        auto down=workspace.alloc(DType::FP16,{256,tokens});
        Tensor partial,completion;
        if(tokens<=6){
            partial=workspace.alloc(DType::FP32,{256,tokens,128});
            completion=workspace.alloc(DType::I32,{8});
        }
        if(branch)add_normalize_streams<__half><<<dim3(4,residual->ne[2]),256,0,stream>>>(
            static_cast<const __half*>(branch->data),static_cast<const __half*>(old_gates->data),static_cast<__half*>(residual->data),
            static_cast<const __nv_bfloat16*>(weights.norm.data),static_cast<__half*>(normalized.data),eps,first,tokens,static_cast<unsigned*>(completion.data));
        else normalize_streams<__half><<<dim3(4,tokens),256,0,stream>>>(static_cast<const __half*>(input.data),
                static_cast<const __nv_bfloat16*>(weights.norm.data),static_cast<__half*>(normalized.data),eps,static_cast<unsigned*>(completion.data));
        if(tokens<=6){
            const auto issue=[&]<int Tokens>(){
                fp16_down_injection_short<Tokens><<<weights.injection.data?260:256,128,0,stream>>>(
                    static_cast<const __half*>(normalized.data),static_cast<const __nv_bfloat16*>(weights.down.data),
                    static_cast<const __nv_bfloat16*>(weights.injection.data),static_cast<__half*>(down.data),
                    static_cast<__half*>(gates.data),static_cast<float*>(partial.data),static_cast<unsigned*>(completion.data));
            };
            switch(tokens){case 1:issue.template operator()<1>();break;case 2:issue.template operator()<2>();break;
                case 3:issue.template operator()<3>();break;case 4:issue.template operator()<4>();break;
                case 5:issue.template operator()<5>();break;case 6:issue.template operator()<6>();break;}
        }else{
            ops::linear(normalized,bf16_matrix(weights.down,256,8192,QuantLayout::Contiguous),down,ops::LinearPolicy::A16Only,workspace,stream);
            bottleneck_epilogue<__half><<<(256*tokens+255)/256,256,0,stream>>>(static_cast<__half*>(down.data),256*tokens);
        }
        if(tokens<=6)fp16_project_mix_short<<<128,256,0,stream>>>(static_cast<const __half*>(down.data),
            static_cast<const __nv_bfloat16*>(weights.up.data),static_cast<const __half*>(normalized.data),
            static_cast<__half*>(mixed.data),tokens);
        else{
            auto projected=workspace.alloc(DType::FP16,{8192,tokens});
            ops::linear(down,bf16_matrix(weights.up,8192,256,QuantLayout::Bf16HcUp16),projected,ops::LinearPolicy::A16Only,workspace,stream);
            mix_projected<__half><<<dim3(8,tokens),256,0,stream>>>(static_cast<const __half*>(projected.data),
                static_cast<const __half*>(normalized.data),static_cast<__half*>(mixed.data),tokens);
        }
        if(weights.injection.data && tokens>6){
            fp16_injection<<<dim3(4,tokens),128,0,stream>>>(static_cast<const __half*>(normalized.data),
                static_cast<const __nv_bfloat16*>(weights.injection.data),static_cast<__half*>(gates.data));
        }
        CUDA_CHECK(cudaGetLastError());return;
    }
    if (tokens <= 0 || !shape(input, 2048, 4, tokens) || !shape(mixed, 2048, tokens) ||
        !shape(weights.norm, 2048, 4) || !shape(weights.down, 8192, 256) ||
        !hc_up_shape(weights.up) || !(eps > 0) || !std::isfinite(eps) ||
        (weights.injection.data ? (!shape(weights.injection, 8192, 4) || !shape(gates, 4, tokens))
                                : gates.data != nullptr)) {
        throw std::invalid_argument("gated residual requires four D2048 BF16 streams and rank-256 weights");
    }
    auto scope = workspace.scope();
    const auto normalized = workspace.alloc(DType::BF16, {8192, tokens});
    const auto bottleneck = workspace.alloc(DType::BF16, {256, tokens});
    if(branch)add_normalize_streams<__nv_bfloat16><<<dim3(4,residual->ne[2]),256,0,stream>>>(
        static_cast<const __nv_bfloat16*>(branch->data),static_cast<const __nv_bfloat16*>(old_gates->data),static_cast<__nv_bfloat16*>(residual->data),
        static_cast<const __nv_bfloat16*>(weights.norm.data),static_cast<__nv_bfloat16*>(normalized.data),eps,first,tokens,nullptr);
    else normalize_streams<<<dim3(4, tokens), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input.data), static_cast<const __nv_bfloat16*>(weights.norm.data),
        static_cast<__nv_bfloat16*>(normalized.data), eps);
    if(tokens>64){
        auto down=bottleneck;
        ops::linear(normalized,bf16_matrix(weights.down,256,8192,QuantLayout::Contiguous),down,ops::LinearPolicy::A16Only,workspace,stream);
        bottleneck_epilogue<<<(256*tokens+255)/256,256,0,stream>>>(static_cast<__nv_bfloat16*>(down.data),256*tokens);
        auto projected=workspace.alloc(DType::BF16,{8192,tokens});
        ops::linear(down,bf16_matrix(weights.up,8192,256,QuantLayout::Bf16HcUp16),projected,ops::LinearPolicy::A16Only,workspace,stream);
        mix_projected<<<dim3(8,tokens),256,0,stream>>>(static_cast<const __nv_bfloat16*>(projected.data),
            static_cast<const __nv_bfloat16*>(normalized.data),static_cast<__nv_bfloat16*>(mixed.data),tokens);
        if(weights.injection.data)project<8192,4,Epilogue::Injection><<<dim3(1,tokens),128,0,stream>>>(
            static_cast<const __nv_bfloat16*>(normalized.data),static_cast<const __nv_bfloat16*>(weights.injection.data),
            static_cast<__nv_bfloat16*>(gates.data));
        CUDA_CHECK(cudaGetLastError());return;
    }
    if(tokens<=6){
        const auto pair=[&]<int T>(){
            short_projection_pair<T><<<weights.injection.data?260:256,256,0,stream>>>(
                static_cast<const __nv_bfloat16*>(normalized.data),static_cast<const __nv_bfloat16*>(weights.down.data),
                static_cast<const __nv_bfloat16*>(weights.injection.data),static_cast<__nv_bfloat16*>(bottleneck.data),
                static_cast<__nv_bfloat16*>(gates.data));
        };
        switch(tokens){
        case 1:pair.template operator()<1>();break;case 2:pair.template operator()<2>();break;
        case 3:pair.template operator()<3>();break;case 4:pair.template operator()<4>();break;
        case 5:pair.template operator()<5>();break;case 6:pair.template operator()<6>();break;
        }
    }
    else if(tokens<=32 && weights.injection.data)narrow_projection_pair<<<dim3(260,tokens),256,0,stream>>>(
        static_cast<const __nv_bfloat16*>(normalized.data),static_cast<const __nv_bfloat16*>(weights.down.data),
        static_cast<const __nv_bfloat16*>(weights.injection.data),static_cast<__nv_bfloat16*>(bottleneck.data),
        static_cast<__nv_bfloat16*>(gates.data));
    else if(tokens<=32)narrow_projection<256,Epilogue::Bottleneck><<<dim3(256,tokens),256,0,stream>>>(
        static_cast<const __nv_bfloat16*>(normalized.data),static_cast<const __nv_bfloat16*>(weights.down.data),
        static_cast<__nv_bfloat16*>(bottleneck.data));
    else project<8192, 256, Epilogue::Bottleneck><<<dim3(64, tokens), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(normalized.data), static_cast<const __nv_bfloat16*>(weights.down.data),
            static_cast<__nv_bfloat16*>(bottleneck.data));
    const auto short_mix=[&]<int T>(){
        project_mix_short<T><<<2048,128,0,stream>>>(static_cast<const __nv_bfloat16*>(bottleneck.data),
            static_cast<const __nv_bfloat16*>(weights.up.data),static_cast<const __nv_bfloat16*>(normalized.data),
            static_cast<__nv_bfloat16*>(mixed.data));
    };
    switch(tokens){
    case 1:short_mix.template operator()<1>();break;
    case 2:short_mix.template operator()<2>();break;
    case 3:short_mix.template operator()<3>();break;
    case 4:short_mix.template operator()<4>();break;
    case 5:short_mix.template operator()<5>();break;
    case 6:short_mix.template operator()<6>();break;
    default:project_mix<<<dim3(2048,tokens),128,0,stream>>>(
        static_cast<const __nv_bfloat16*>(bottleneck.data),static_cast<const __nv_bfloat16*>(weights.up.data),
        static_cast<const __nv_bfloat16*>(normalized.data),static_cast<__nv_bfloat16*>(mixed.data));break;
    }
    if (weights.injection.data && tokens>32) {
        project<8192, 4, Epilogue::Injection><<<dim3(1, tokens), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(normalized.data),
            static_cast<const __nv_bfloat16*>(weights.injection.data),
            static_cast<__nv_bfloat16*>(gates.data));
    }
    CUDA_CHECK(cudaGetLastError());
}

void gated_residual_mix(const Tensor& input,const GatedResidualWeights& weights,float eps,
    Tensor& mixed,Tensor& gates,WorkspaceArena& workspace,cudaStream_t stream){
    gated_residual_mix_impl(input,weights,eps,mixed,gates,workspace,stream);
}
static HcDownPackets validate_hc_tp4(std::span<const Tensor> input,std::span<const GatedResidualWeights> weights,
    float eps,std::span<const Tensor> mixed,std::span<const Tensor> gates,
    std::span<const Tensor> packets,std::span<const Tensor> epochs,
    std::span<WorkspaceArena* const> workspace,const ExecutionContext& execution,
    const PeerEvents& events,std::span<const Tensor> branch,std::span<const Tensor> old_gates){
    const bool add=!branch.empty();
    if(execution.device_count!=4 || !events.live() || events.ranks()!=4 || !events.packet_storage(0) ||
       input.size()!=4 || weights.size()!=4 || mixed.size()!=4 || gates.size()!=4 ||
       packets.size()!=4 || epochs.size()!=4 || workspace.size()!=4 ||
       (add?(branch.size()!=4 || old_gates.size()!=4):!old_gates.empty()) || !(eps>0) || !std::isfinite(eps))
        throw std::invalid_argument("distributed HC requires qualified fixed TP4 inputs and private packets");
    const int tokens=input[0].ne[2];
    HcDownPackets boxes;
    for(int r=0;r<4;++r){
        if(tokens<1 || tokens>6 || !workspace[r] || !shape(input[r],2048,4,tokens,DType::FP16) ||
           !shape(mixed[r],2048,tokens,1,DType::FP16) || !shape(weights[r].norm,2048,4) ||
           !shape(weights[r].down,8192,256) || !hc_up_shape(weights[r].up) ||
           (weights[r].injection.data?(!shape(weights[r].injection,8192,4) || !shape(gates[r],4,tokens,1,DType::FP16)):gates[r].data!=nullptr) ||
           packets[r].dtype!=DType::I64 || !packets[r].data || !packets[r].is_contiguous() ||
           packets[r].ne[0]!=4 || packets[r].ne[1]!=kGatedResidualTp4PacketPacks || packets[r].ne[2]!=4 || packets[r].ne[3]!=2 ||
           !shape(epochs[r],1,1,1,DType::I32) ||
           (add && (!shape(branch[r],2048,tokens,1,DType::FP16) || !shape(old_gates[r],4,tokens,1,DType::FP16))))
            throw std::invalid_argument("distributed HC requires original BF16 weights and FP16 T1..6");
        boxes.rank[r]=static_cast<unsigned long long*>(packets[r].data);
    }
    return boxes;
}

void gated_residual_mix_tp4(std::span<const Tensor> input,std::span<const GatedResidualWeights> weights,
    float eps,std::span<const Tensor> mixed,std::span<const Tensor> gates,
    std::span<const Tensor> packets,std::span<const Tensor> epochs,
    std::span<WorkspaceArena* const> workspace,const ExecutionContext& execution,
    const PeerEvents& events,std::span<const Tensor> branch,std::span<const Tensor> old_gates){
    const auto boxes=validate_hc_tp4(input,weights,eps,mixed,gates,packets,epochs,workspace,execution,events,branch,old_gates);
    const bool add=!branch.empty();const int tokens=input[0].ne[2];
    std::array<std::optional<WorkspaceArena::Scope>,4> scopes;
    std::array<Tensor,4> normalized,down,down_instruction,partial,completion;
    for(int r=0;r<4;++r){
        CUDA_CHECK(cudaSetDevice(execution.dev[r]->device));const auto stream=execution.dev[r]->stream;
        scopes[r].emplace(workspace[r]->scope());
        normalized[r]=workspace[r]->alloc(DType::FP16,{8192,tokens});
        down[r]=workspace[r]->alloc(DType::FP16,{256,tokens});
        down_instruction[r]=workspace[r]->alloc(DType::FP16,{256,tokens});
        partial[r]=workspace[r]->alloc(DType::FP32,{256,tokens,128});
        completion[r]=workspace[r]->alloc(DType::I32,{8});
        if(add)add_normalize_streams<__half><<<dim3(4,tokens),256,0,stream>>>(
            static_cast<const __half*>(branch[r].data),static_cast<const __half*>(old_gates[r].data),static_cast<__half*>(input[r].data),
            static_cast<const __nv_bfloat16*>(weights[r].norm.data),static_cast<__half*>(normalized[r].data),eps,0,tokens,
            static_cast<unsigned*>(completion[r].data));
        else normalize_streams<__half><<<dim3(4,tokens),256,0,stream>>>(static_cast<const __half*>(input[r].data),
            static_cast<const __nv_bfloat16*>(weights[r].norm.data),static_cast<__half*>(normalized[r].data),eps,
            static_cast<unsigned*>(completion[r].data));
    }
    for(int r=0;r<4;++r){
        CUDA_CHECK(cudaSetDevice(execution.dev[r]->device));const auto stream=execution.dev[r]->stream;
        const auto issue=[&]<int T>(){
            fp16_down_injection_short<T,true><<<(T>1?(weights[r].injection.data?36:32):(weights[r].injection.data?68:64)),T>1?256:128,0,stream>>>(
                static_cast<const __half*>(normalized[r].data),static_cast<const __nv_bfloat16*>(weights[r].down.data),
                static_cast<const __nv_bfloat16*>(weights[r].injection.data),static_cast<__half*>(down[r].data),
                static_cast<__half*>(gates[r].data),static_cast<float*>(partial[r].data),static_cast<unsigned*>(completion[r].data),
                r,boxes,static_cast<const unsigned*>(epochs[r].data));
        };
        switch(tokens){case 1:issue.template operator()<1>();break;case 2:issue.template operator()<2>();break;
        case 3:issue.template operator()<3>();break;case 4:issue.template operator()<4>();break;
        case 5:issue.template operator()<5>();break;case 6:issue.template operator()<6>();break;}
        hc_down_receive<<<1,256,0,stream>>>(boxes,r,static_cast<unsigned*>(epochs[r].data),static_cast<__half*>(down[r].data),
            static_cast<__half*>(down_instruction[r].data),tokens);
        hc_up_shards<<<64,128,0,stream>>>(static_cast<__half*>(down[r].data),
            static_cast<const __nv_bfloat16*>(weights[r].up.data),static_cast<const __half*>(normalized[r].data),
            static_cast<__half*>(down_instruction[r].data),tokens,r,boxes,static_cast<const unsigned*>(epochs[r].data));
        hc_up_receive<<<(tokens*4*64*4+127)/128,128,0,stream>>>(boxes,r,static_cast<const unsigned*>(epochs[r].data),tokens,
            static_cast<__half*>(mixed[r].data));
        CUDA_CHECK(cudaGetLastError());
    }
}
void gated_residual_add_mix(const Tensor& branch,const Tensor& gates,Tensor& residual,int first,
    const GatedResidualWeights& weights,float eps,Tensor& mixed,Tensor& next_gates,
    WorkspaceArena& workspace,cudaStream_t stream){
    const int tokens=branch.ne[1],owned=mixed.ne[1];
    if(tokens<1 || owned<1 || first<0 || first>tokens-owned || !detail::is_a16(branch.dtype) ||
       !shape(branch,2048,tokens,1,branch.dtype) || !shape(gates,4,tokens,1,branch.dtype) ||
       !shape(residual,2048,4,tokens,branch.dtype))
        throw std::invalid_argument("HC add/mix requires complete A16 residual and a consecutive owned token range");
    Tensor selected(static_cast<std::byte*>(residual.data)+static_cast<std::int64_t>(first)*8192*2,
        residual.dtype,{2048,4,owned});
    gated_residual_mix_impl(selected,weights,eps,mixed,next_gates,workspace,stream,&branch,&gates,&residual,first);
}

void gated_residual_add(const Tensor& branch, const Tensor& gates,
                        Tensor& residual, cudaStream_t stream) {
    const int tokens = branch.ne[1];
    if (tokens <= 0 || !detail::is_a16(branch.dtype) || !shape(branch,2048,tokens,1,branch.dtype) || !shape(gates,4,tokens,1,branch.dtype) ||
        !shape(residual,2048,4,tokens,branch.dtype)) {
        throw std::invalid_argument("gated residual add requires BF16 D2048 branch and four streams");
    }
    if(branch.dtype==DType::FP16){
        inject<__half><<<dim3(8,4,tokens),256,0,stream>>>(static_cast<const __half*>(branch.data),
            static_cast<const __half*>(gates.data),static_cast<__half*>(residual.data));
        CUDA_CHECK(cudaGetLastError());return;
    }
    inject<<<dim3(8, 4, tokens), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(branch.data), static_cast<const __nv_bfloat16*>(gates.data),
        static_cast<__nv_bfloat16*>(residual.data));
    CUDA_CHECK(cudaGetLastError());
}

template<int Tokens>
static bool supports_cooperative_hc(const ExecutionContext& execution, const PeerEvents& events) {
    if (!events.direct_peer_access()) return false;
    for (int rank = 0; rank < 4; ++rank) {
        const auto& device = *execution.dev[rank];
        const auto& props = device.props;
        if (device.sm() != 70 || !props.cooperativeLaunch) return false;
        CUDA_CHECK(cudaSetDevice(device.device));
        int active_ctas = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_ctas,hc_cooperative<Tokens>,256,hc_stage_bytes));
        if (active_ctas * props.multiProcessorCount < HcGeometry<Tokens>::blocks) return false;
    }
    return true;
}

template<int Tokens>
static void gated_residual_cooperative(std::span<const Tensor> input,
    std::span<const GatedResidualWeights> weights,float eps,std::span<const Tensor> mixed,
    std::span<const Tensor> gates,const HcDownPackets& boxes,std::span<const Tensor> epochs,
    std::span<WorkspaceArena* const> workspace,const ExecutionContext& execution,
    HcBranchSources sources,std::span<const Tensor> old_gates) {
    for (int rank = 0; rank < 4; ++rank) {
        CUDA_CHECK(cudaSetDevice(execution.dev[rank]->device));
        auto scope = workspace[rank]->scope();
        auto normalized = workspace[rank]->alloc(DType::FP16,{8192,Tokens});
        auto down = workspace[rank]->alloc(DType::FP16,{256,Tokens});
        auto image = workspace[rank]->alloc(DType::FP16,{256,Tokens});
        auto partial = workspace[rank]->alloc(DType::FP32,{256,Tokens,128});
        auto completion = workspace[rank]->alloc(DType::I32,{9});
        auto norm_image = workspace[rank]->alloc(DType::FP16,{8192,Tokens});
        auto reduced = workspace[rank]->alloc(DType::FP16,{2048,Tokens});
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeCooperative;
        attribute.val.cooperative = 1;
        cudaLaunchConfig_t config{};
        config.gridDim = HcGeometry<Tokens>::blocks;
        config.blockDim = 256;
        config.dynamicSmemBytes = hc_stage_bytes;
        config.stream = execution.dev[rank]->stream;
        config.attrs = &attribute;
        config.numAttrs = 1;
        CUDA_CHECK(cudaLaunchKernelEx(&config,hc_cooperative<Tokens>,
            sources,static_cast<const __half*>(old_gates[rank].data),static_cast<__half*>(input[rank].data),
            static_cast<const __nv_bfloat16*>(weights[rank].norm.data),
            static_cast<const __nv_bfloat16*>(weights[rank].down.data),
            static_cast<const __nv_bfloat16*>(weights[rank].up.data),
            static_cast<const __nv_bfloat16*>(weights[rank].injection.data),eps,
            static_cast<__half*>(normalized.data),static_cast<__half*>(norm_image.data),
            static_cast<__half*>(reduced.data),static_cast<__half*>(down.data),static_cast<__half*>(image.data),
            static_cast<__half*>(gates[rank].data),static_cast<__half*>(mixed[rank].data),
            static_cast<float*>(partial.data),static_cast<unsigned*>(completion.data),rank,boxes,
            static_cast<unsigned*>(epochs[rank].data)));
    }
}

void gated_residual_sum_mix_tp4(std::span<const Tensor> input,std::span<const GatedResidualWeights> weights,
    float eps,std::span<const Tensor> mixed,std::span<const Tensor> gates,
    std::span<const Tensor> packets,std::span<const Tensor> epochs,
    std::span<WorkspaceArena* const> workspace,const ExecutionContext& execution,const PeerEvents& events,
    std::span<const Tensor> branch,std::span<const Tensor> old_gates){
    const auto boxes=validate_hc_tp4(input,weights,eps,mixed,gates,packets,epochs,workspace,execution,events,branch,old_gates);
    if(branch.empty())throw std::invalid_argument("sum HC requires the four original branch shards");
    const int tokens=input[0].ne[2];HcBranchSources sources{};
    for(int r=0;r<4;++r)sources.rank[r]=static_cast<const __half*>(branch[r].data);
    if (tokens==hc_cooperative_max_tokens && supports_cooperative_hc<5>(execution,events)) {
        gated_residual_cooperative<5>(input,weights,eps,mixed,gates,boxes,epochs,workspace,execution,sources,old_gates);
        return;
    }
    if (tokens==4 && supports_cooperative_hc<4>(execution,events)) {
        gated_residual_cooperative<4>(input,weights,eps,mixed,gates,boxes,epochs,workspace,execution,sources,old_gates);
        return;
    }
    for(int r=0;r<4;++r){CUDA_CHECK(cudaSetDevice(execution.dev[r]->device));const auto stream=execution.dev[r]->stream;
        auto scope=workspace[r]->scope();
        auto normal=workspace[r]->alloc(DType::FP16,{8192,tokens});auto down=workspace[r]->alloc(DType::FP16,{256,tokens});
        auto image=workspace[r]->alloc(DType::FP16,{256,tokens});auto partial=workspace[r]->alloc(DType::FP32,{256,tokens,128});auto completion=workspace[r]->alloc(DType::I32,{8});
        const auto issue=[&]<int T>(){
            int resident=0,sm=0;CUDA_CHECK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,execution.dev[r]->device));
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,hc_sum_mix<T>,256,0));
            if(resident*sm<64)throw std::runtime_error("full HC requires 64 simultaneously resident CTAs");
            hc_sum_mix<T><<<64,256,0,stream>>>(sources,static_cast<const __half*>(old_gates[r].data),static_cast<__half*>(input[r].data),
                static_cast<const __nv_bfloat16*>(weights[r].norm.data),static_cast<const __nv_bfloat16*>(weights[r].down.data),
                static_cast<const __nv_bfloat16*>(weights[r].up.data),static_cast<const __nv_bfloat16*>(weights[r].injection.data),eps,
                static_cast<__half*>(normal.data),static_cast<__half*>(down.data),static_cast<__half*>(image.data),static_cast<__half*>(gates[r].data),
                static_cast<__half*>(mixed[r].data),static_cast<float*>(partial.data),static_cast<unsigned*>(completion.data),r,boxes,static_cast<unsigned*>(epochs[r].data));
        };
        switch(tokens){case 1:issue.template operator()<1>();break;case 2:issue.template operator()<2>();break;case 3:issue.template operator()<3>();break;
        case 4:issue.template operator()<4>();break;case 5:issue.template operator()<5>();break;case 6:issue.template operator()<6>();break;}
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops
