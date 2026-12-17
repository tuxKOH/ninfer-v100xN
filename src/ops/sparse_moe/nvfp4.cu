#include "ninfer/ops/sparse_moe.h"

#include "core/device.h"
#include "core/layout.h"
#include "ops/common/math.cuh"
#include "ops/common/a16.cuh"
#include "ops/common/a16_instruction.cuh"
#include <math_constants.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "ops/sparse_moe/nvfp4_layout.cuh"
#include <stdexcept>
#include <type_traits>
#include <algorithm>
#ifdef NINFER_VOLTA_BUILD
#include "ops/sparse_moe/nvfp4_qpn.cuh"
#endif

namespace ninfer::ops {
namespace {

__device__ double warp_sum(double x) {
    for (int d = 16; d; d /= 2) x += __shfl_down_sync(0xffffffffU, x, d);
    return x;
}

__device__ float decode_scale(unsigned code) {
    const unsigned exponent = code >> 3, fraction = code & 7;
    return exponent == 0 ? static_cast<float>(fraction) * 0.001953125F
                         : __uint_as_float(((exponent + 120) << 23) | (fraction << 20));
}

template<class A16>
__global__ void router_scores(const A16* x, const __nv_bfloat16* router,
                               const __nv_bfloat16* shared, double* scores) {
    const int row = blockIdx.x, token = blockIdx.y, tid = threadIdx.x;
    const auto* weight = row == 256 ? shared : router + row * 2048;
    double dot = 0;
    for (int k = tid; k < 2048; k += 256) {
        dot += static_cast<double>(detail::a16_value(x[static_cast<std::int64_t>(token) * 2048 + k])) *
                   static_cast<double>(__bfloat162float(weight[k]));
    }
    __shared__ double sums[8];
    dot = warp_sum(dot);
    if ((tid & 31) == 0) sums[tid / 32] = dot;
    __syncthreads();
    if (tid < 32) {
        dot = warp_sum(tid < 8 ? sums[tid] : 0.F);
        if (tid == 0) scores[token * 257 + row] = dot;
    }
}

// Wide BF16 router/shared projections use an M32/N32 matrix tile. The
// represented BF16 inputs are exactly stored as FP32 in shared memory; their
// contractions remain FP64. Reuse replaces one CTA per token/output dot.
template<bool Shared,int I,class A16>
__global__ __launch_bounds__(128,3) void prefill_controls(const A16* input,
    const __nv_bfloat16* first_weight,const __nv_bfloat16* second_weight,double* output,int tokens){
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
    constexpr int rows=Shared?I:257;
    __shared__ float x_tile[32][33],first_tile[32][33],second_tile[Shared?32:1][33];
    double sums[8]={},other[Shared?8:1]={};
    for(int first=0;first<2048;first+=32){
        const int row=tid/4,col=(tid%4)*8,token=blockIdx.y*32+row,out_row=blockIdx.x*32+row;
        uint4 raw=token<tokens?__ldg(reinterpret_cast<const uint4*>(input+static_cast<std::int64_t>(token)*2048+first+col)):
            make_uint4(0,0,0,0);
        const __nv_bfloat16* w=nullptr;
        if(out_row<rows){
            if constexpr(Shared)w=first_weight+static_cast<std::int64_t>(out_row)*2048+first+col;
            else w=out_row==256?second_weight+first+col:first_weight+static_cast<std::int64_t>(out_row)*2048+first+col;
        }
        uint4 raw_w=w?__ldg(reinterpret_cast<const uint4*>(w)):make_uint4(0,0,0,0);
        uint4 raw_second=make_uint4(0,0,0,0);
        if constexpr(Shared)if(out_row<rows)raw_second=__ldg(reinterpret_cast<const uint4*>(second_weight+static_cast<std::int64_t>(out_row)*2048+first+col));
        const auto* x=reinterpret_cast<const A16*>(&raw);
        const auto* weights=reinterpret_cast<const __nv_bfloat16*>(&raw_w);
        const auto* up=reinterpret_cast<const __nv_bfloat16*>(&raw_second);
#pragma unroll
        for(int j=0;j<8;++j){
            x_tile[row][col+j]=detail::a16_value(x[j]);first_tile[col+j][row]=__bfloat162float(weights[j]);
            if constexpr(Shared)second_tile[col+j][row]=__bfloat162float(up[j]);
        }
        __syncthreads();
#pragma unroll
        for(int k=0;k<32;++k){
            const double weight=first_tile[k][lane];
            const double second=Shared?second_tile[k][lane]:0.;
#pragma unroll
            for(int t=0;t<8;++t){
                const double value=x_tile[warp*8+t][k];sums[t]+=value*weight;
                if constexpr(Shared)other[t]+=value*second;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int t=0;t<8;++t){
        const int token=blockIdx.y*32+warp*8+t,row=blockIdx.x*32+lane;
        if(token<tokens && row<rows){
            double value=sums[t];
            if constexpr(Shared)value=(value/(1.+exp(-value)))*other[t];
            output[static_cast<std::int64_t>(token)*rows+row]=value;
        }
    }
}

__global__ void select_experts(const double* scores,int* ids,double* alpha,double* shared){
    const int token=blockIdx.x,lane=threadIdx.x&31;
    double values[8];
    for(int i=0;i<8;++i)values[i]=scores[token*257+lane+i*32];
    __shared__ double selected[8];
    for(int route=0;route<8;++route){
        double best=-CUDART_INF;int id=0x7fffffff;
        for(int i=0;i<8;++i){const int candidate=lane+i*32;
            if(values[i]>best || (values[i]==best && candidate<id)){best=values[i];id=candidate;}}
        for(int delta=16;delta;delta/=2){
            const double other=__shfl_down_sync(0xffffffffU,best,delta);
            const int other_id=__shfl_down_sync(0xffffffffU,id,delta);
            if(other>best || (other==best && other_id<id)){best=other;id=other_id;}
        }
        id=__shfl_sync(0xffffffffU,id,0);
        if(lane==0){ids[token*8+route]=id;selected[route]=best;}
        if(lane==id%32)values[id/32]=-CUDART_INF;
        __syncwarp();
    }
    double exponential=lane<8?exp(selected[lane]-selected[0]):0.;
    double denominator=warp_sum(exponential);denominator=__shfl_sync(0xffffffffU,denominator,0);
    if(lane<8)alpha[token*8+lane]=exponential/denominator;
    if(lane==0)shared[token]=1./(1.+exp(-scores[token*257+256]));
}

template <int N, int K, class Activation>
__device__ double expert_dot(const unsigned char* codes, const unsigned char* scales,
                             int bank, int row, float multiplier, const Activation* x) {
    const int lane = threadIdx.x & 31;
    double sum = 0;
    for (int k = lane * 8; k < K; k += 256) {
        const auto group = detail::nvfp4_qpn_group<N,K>(bank,row,k/16);
        const auto word = __ldg(reinterpret_cast<const unsigned*>(codes + group*8 + (k%16)/2));
        // The 27B Volta QPN bit decoder represents pairs (j,j+4) as exact
        // FP16 values scaled by 2^-14. Convert those original code values to
        // FP32 and move the exact power-of-two correction into the FP64 scale.
        // No activation cast or scale/product rounding is introduced here.
        const unsigned bits[4]{
            ((word<<12)&0x80008000U)|((word<<9)&0x0e000e00U),
            ((word<<8)&0x80008000U)|((word<<5)&0x0e000e00U),
            ((word<<4)&0x80008000U)|((word<<1)&0x0e000e00U),
            (word&0x80008000U)|((word>>3)&0x0e000e00U)};
        float2 decoded[4];
#pragma unroll
        for(int j=0;j<4;++j)decoded[j]=__half22float2(*reinterpret_cast<const __half2*>(&bits[j]));
        const double scale = (static_cast<double>(decode_scale(scales[group])) * multiplier)*16384.;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            double activation;
            if constexpr (std::is_same_v<Activation, double>) activation = x[k + i];
            else activation = __bfloat162float(x[k + i]);
            const float code=i<4?decoded[i&3].x:decoded[i&3].y;
            sum += static_cast<double>(code) * scale * activation;
        }
    }
    return warp_sum(sum);
}

template<int I>
__global__ void routed_swiglu(const __nv_bfloat16* x, const int* ids,
    const unsigned char* codes, const unsigned char* scales, const float* multipliers,
    double* hidden) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32, route = blockIdx.y, token = blockIdx.z;
    const int expert = ids[token * 8 + route];
    const double gate = expert_dot<I,2048>(codes,scales,expert*2,row,
        multipliers[expert * 2], x + static_cast<std::int64_t>(token) * 2048);
    const double up = expert_dot<I,2048>(codes,scales,expert*2+1,row,
        multipliers[expert * 2 + 1], x + static_cast<std::int64_t>(token) * 2048);
    if ((threadIdx.x & 31) == 0) hidden[(token * 8 + route) * I + row] = (gate/(1.+exp(-gate))) * up;
}

template<int K,class Activation>
__device__ double bf16_dot(const __nv_bfloat16* weights,const Activation* x){
    double sum=0;
    for(int k=threadIdx.x&31;k<K;k+=32){
        double value;
        if constexpr(std::is_same_v<Activation,double>)value=x[k];
        else value=detail::a16_value(x[k]);
        sum+=value*static_cast<double>(__bfloat162float(weights[k]));
    }
    return warp_sum(sum);
}
template<int I>
__global__ void bf16_routed_swiglu(const __nv_bfloat16* x,const int* ids,
    const __nv_bfloat16* weights,double* hidden){
    const int row=blockIdx.x*4+threadIdx.x/32,route=blockIdx.y,token=blockIdx.z;
    const int expert=ids[token*8+route];
    const auto base=static_cast<std::int64_t>(expert)*(2*I)+row;
    const double gate=bf16_dot<2048>(weights+base*2048,x+static_cast<std::int64_t>(token)*2048);
    const double up=bf16_dot<2048>(weights+(base+I)*2048,x+static_cast<std::int64_t>(token)*2048);
    if((threadIdx.x&31)==0)hidden[(token*8+route)*I+row]=(gate/(1.+exp(-gate)))*up;
}

template<int I,class A16>
__global__ void shared_swiglu(const A16* x, const __nv_bfloat16* gate_weight,
                               const __nv_bfloat16* up_weight, double* hidden) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32, token = blockIdx.y;
    const auto* input=x+static_cast<std::int64_t>(token)*2048;
    const double gate=bf16_dot<2048>(gate_weight+row*2048,input);
    const double up=bf16_dot<2048>(up_weight+row*2048,input);
    if ((threadIdx.x&31) == 0) hidden[token * I + row] = (gate/(1.+exp(-gate))) * up;
}

template<int I,bool Quantized>
__global__ void down_merge(const double* shared_hidden,const __nv_bfloat16* shared_weight,
    const double* shared_scale,const double* hidden,const int* ids,const double* alpha,
    const void* weights,const unsigned char* scales,const float* multipliers,
    __nv_bfloat16* out){
    const int row = blockIdx.x * 4 + threadIdx.x / 32, token = blockIdx.y, lane = threadIdx.x & 31;
    double dot = bf16_dot<I>(shared_weight+row*I,shared_hidden+token*I)*shared_scale[token];
    // Each rank evaluates every selected expert over its local intermediate.
    // Merge in the shared-first, original-route order before the BF16 boundary.
    for(int route=0;route<8;++route){
        const int expert=ids[token*8+route];
        const auto index=static_cast<std::int64_t>(expert)*2048+row;
        double value;
        if constexpr(Quantized)value=expert_dot<2048,I>(static_cast<const unsigned char*>(weights),
            scales,expert,row,multipliers[expert],hidden+(token*8+route)*I);
        else value=bf16_dot<I>(static_cast<const __nv_bfloat16*>(weights)+index*I,hidden+(token*8+route)*I);
        if(lane==0)dot=__dadd_rn(dot,__dmul_rn(value,alpha[token*8+route]));
    }
    if (lane == 0) out[static_cast<std::int64_t>(token) * 2048 + row] = __float2bfloat16_rn(static_cast<float>(dot));
}

// For TP4's K128, four lanes own an output row and nine warps
// evaluate eight rows for all routes plus the shared expert concurrently. Only the final
// ordered FP64 weighted sum is serialized; no private activation cast is added.
template<bool Quantized,int Rows=8>
__global__ __launch_bounds__(288) void down_merge_parallel128(
    const double* shared_hidden,const __nv_bfloat16* shared_weight,const double* shared_scale,
    const double* hidden,const int* ids,const double* alpha,const void* weights,
    const unsigned char* scales,const float* multipliers,__nv_bfloat16* output){
    constexpr int Lanes=32/Rows;
    const int lane=threadIdx.x&(Lanes-1),local_row=(threadIdx.x%32)/Lanes,route=threadIdx.x/32;
    const int row=blockIdx.x*Rows+local_row,token=blockIdx.y;
    double value=0;
    if(route==8){
        for(int k=lane;k<128;k+=Lanes)value+=shared_hidden[token*128+k]*
            static_cast<double>(__bfloat162float(shared_weight[row*128+k]));
    }else{
        const int expert=ids[token*8+route];
        const auto index=static_cast<std::int64_t>(expert)*2048+row;
        const auto* x=hidden+(token*8+route)*128;
        if constexpr(Quantized){
            for(int first=lane*4;first<64;first+=Lanes*4){
            const auto group=detail::nvfp4_qpn_group<2048,128>(expert,row,first/8);
            const auto* code=static_cast<const unsigned char*>(weights)+group*8+(first%8);
            const auto word=__ldg(reinterpret_cast<const unsigned*>(code));
            const unsigned bits[4]{((word<<12)&0x80008000U)|((word<<9)&0x0e000e00U),
                ((word<<8)&0x80008000U)|((word<<5)&0x0e000e00U),
                ((word<<4)&0x80008000U)|((word<<1)&0x0e000e00U),
                (word&0x80008000U)|((word>>3)&0x0e000e00U)};
            float2 decoded[4];
#pragma unroll
            for(int j=0;j<4;++j)decoded[j]=__half22float2(*reinterpret_cast<const __half2*>(&bits[j]));
            const double factor=(static_cast<double>(decode_scale(scales[group]))*multipliers[expert])*16384.;
#pragma unroll
            for(int i=0;i<8;++i)value+=static_cast<double>(i<4?decoded[i&3].x:decoded[i&3].y)*factor*x[first*2+i];
            }
        }else{
            const auto* w=static_cast<const __nv_bfloat16*>(weights)+index*128;
            for(int k=lane;k<128;k+=Lanes)value+=x[k]*static_cast<double>(__bfloat162float(w[k]));
        }
    }
    for(int d=Lanes/2;d;d/=2)value+=__shfl_down_sync(0xffffffffU,value,d,Lanes);
    __shared__ double partial[9][Rows];
    if(lane==0)partial[route][local_row]=value;
    __syncthreads();
    if(threadIdx.x<Rows){
        const int local=threadIdx.x;
        double sum=partial[8][local]*shared_scale[token];
#pragma unroll
        for(int r=0;r<8;++r)sum=__dadd_rn(sum,__dmul_rn(partial[r][local],alpha[token*8+r]));
        output[token*2048+blockIdx.x*Rows+local]=__float2bfloat16_rn(static_cast<float>(sum));
    }
}

#ifdef NINFER_VOLTA_BUILD
// M32/N32 blocked down projection. Convert each original group-scaled code
// once into CTA-local FP64 values and reuse it for every routed token. Hidden
// values retain their full private precision; no FP16 activation cast or
// persistent repacking is introduced.
template<int I,int OutputRows>
__global__ __launch_bounds__(128,3) void prefill_shared_down(const double* hidden,const __nv_bfloat16* weight,
    double* output,int tokens,int first_row){
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const int tile_row=blockIdx.x*32;
    const int weight_row=OutputRows==2048?tile_row:first_row+tile_row;
    __shared__ double x_tile[32][33];
    __shared__ float w_tile[32][33];
    double sums[8]={};
    for(int first=0;first<I;first+=32){
        for(int index=tid;index<32*32;index+=128){
            const int token=blockIdx.y*32+index/32,col=index%32;
            x_tile[index/32][col]=token<tokens?hidden[static_cast<std::int64_t>(token)*I+first+col]:0.;
        }
        const int row=tid/4,col=(tid%4)*8;
        const uint4 raw=__ldg(reinterpret_cast<const uint4*>(weight+(weight_row+row)*I+first+col));
        const auto* values=reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
        for(int j=0;j<8;++j)w_tile[col+j][row]=__bfloat162float(values[j]);
        __syncthreads();
#pragma unroll
        for(int k=0;k<32;++k){
            const double w=w_tile[k][lane];
#pragma unroll
            for(int token=0;token<8;++token)sums[token]+=x_tile[warp*8+token][k]*w;
        }
        __syncthreads();
    }
#pragma unroll
    for(int i=0;i<8;++i){
        const int token=blockIdx.y*32+warp*8+i;
        if(token<tokens)output[static_cast<std::int64_t>(token)*OutputRows+tile_row+lane]=sums[i];
    }
}

__device__ float down_code_value(unsigned code){
    return __half2float(__ushort_as_half(static_cast<unsigned short>(((code&8)<<12)|((code&7)<<9))))*16384.F;
}

// Bound the instruction image against the original, unrounded SwiGLU values.
// These images and bounds are call-owned scratch, never a second weight bank.
__device__ __forceinline__ double down_power_two(int exponent){
    return __longlong_as_double(static_cast<long long>(exponent+1023)<<52);
}

// Integer high/residual digits are exact FP16 instruction operands. Each K16
// dot with an E2M1 code is an exact FP32 half-integer contraction: its absolute
// sum is at most 16*2048*6 < 2^18. The interval therefore needs no MMA-error term.
template<int I>
__global__ void down_hidden_image(const double* hidden,__half* high,__half* low,float* bounds){
    const int lane=threadIdx.x&31,row=blockIdx.x*4+threadIdx.x/32;
    double maximum=0;
    for(int k=lane;k<I;k+=32)maximum=fmax(maximum,fabs(hidden[static_cast<std::int64_t>(row)*I+k]));
    for(int d=16;d;d/=2)maximum=fmax(maximum,__shfl_xor_sync(0xffffffffU,maximum,d));
    int exponent=lane==0 && maximum>0?ilogb(maximum)-10:0;
    exponent=__shfl_sync(0xffffffffU,exponent,0);
    const double scale=down_power_two(exponent),inverse=down_power_two(-exponent);
    double norm2=0,error2=0;
    for(int k=lane;k<I;k+=32){
        const auto at=static_cast<std::int64_t>(row)*I+k;
        const double value=hidden[at],scaled=value*inverse;
        const int upper=__double2int_rn(scaled),lower=__double2int_rn((scaled-upper)*2048.);
        high[at]=__int2half_rn(upper);low[at]=__int2half_rn(lower);
        const double magnitude=(fabs(static_cast<double>(upper))+fabs(static_cast<double>(lower))*0x1p-11)*scale;
        const double error=fabs(value-(static_cast<double>(upper)+static_cast<double>(lower)*0x1p-11)*scale);
        norm2+=magnitude*magnitude;error2+=error*error;
    }
    for(int d=16;d;d/=2){norm2+=__shfl_down_sync(0xffffffffU,norm2,d);error2+=__shfl_down_sync(0xffffffffU,error2,d);}
    if(lane==0){
        bounds[row*3]=nextafterf(static_cast<float>(sqrt(norm2)*(1.+0x1p-30)),CUDART_INF_F);
        bounds[row*3+1]=nextafterf(static_cast<float>(sqrt(error2)*(1.+0x1p-30)),CUDART_INF_F);
        bounds[row*3+2]=static_cast<float>(exponent);
    }
}

template<int I>
__global__ void down_weight_norms(const unsigned char* codes,const unsigned char* scales,
    const float* multipliers,float* bounds){
    const int row=blockIdx.x*64+threadIdx.x/4,expert=blockIdx.y,lane=threadIdx.x&3;
    const auto index=static_cast<std::int64_t>(expert)*2048+row;
    double sum=0;
    for(int k=lane;k<I;k+=4){
        const auto group=detail::nvfp4_qpn_group<2048,I>(expert,row,k/16);
        const unsigned code=(codes[group*8+(k%16)/2]>>(4*(k&1)))&15;
        const double magnitude=static_cast<double>(down_code_value(code))*
            static_cast<double>(decode_scale(scales[group]))*multipliers[expert];
        sum+=magnitude*magnitude;
    }
    for(int d=2;d;d/=2)sum+=__shfl_down_sync(0xffffffffU,sum,d,4);
    if(lane==0)bounds[index]=nextafterf(static_cast<float>(sqrt(sum)*(1.+0x1p-30)),CUDART_INF_F);
}

template<int I,int Rows>
__global__ __launch_bounds__(Rows*4,2) void prefill_down_qpn(const int* groups,const int* group_count,
    const unsigned char* codes,const unsigned char* scales,const float* multipliers,
    const __half* high,const __half* low,const float* bounds,double* contributions){
    const int group_slot=blockIdx.y;
    if(group_slot>=*group_count)return;
    const auto* group=groups+group_slot*(Rows+2);
    const int count=group[0],expert=group[1],tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0);
    __shared__ __align__(16) __half activation[2][Rows][72];
    __shared__ __align__(16) unsigned weight_fragments[4][32][8];
    __shared__ float group_scales[4][32];
    double sums[8]={},row_scales[8];
#pragma unroll
    for(int i=0;i<8;++i){
        const int token=warp*8+((i&2)|((lane&16)?4:0)|(lane&1));
        row_scales[i]=token<count?down_power_two(static_cast<int>(bounds[group[token+2]*3+2])):1.;
    }
    for(int first=0;first<I;first+=64){
        for(int pack=tid;pack<Rows*8;pack+=Rows*4){
            const int token=pack/8,col=(pack%8)*8;
            const auto offset=token<count?static_cast<std::int64_t>(group[token+2])*I+first+col:0;
            *reinterpret_cast<uint4*>(&activation[0][token][col])=token<count?
                __ldg(reinterpret_cast<const uint4*>(high+offset)):make_uint4(0,0,0,0);
            *reinterpret_cast<uint4*>(&activation[1][token][col])=token<count?
                __ldg(reinterpret_cast<const uint4*>(low+offset)):make_uint4(0,0,0,0);
        }
        if(warp<4){
            const int row=blockIdx.x*32+qp*8+r;
            const auto group_index=detail::nvfp4_qpn_group<2048,I>(expert,row,first/16+warp);
            const uint2 raw=__ldg(reinterpret_cast<const uint2*>(codes+group_index*8));
            __half2 decoded[8];
            code_pairs(raw.x,*reinterpret_cast<__half2(*)[4]>(&decoded[0]));
            code_pairs(raw.y,*reinterpret_cast<__half2(*)[4]>(&decoded[4]));
            *reinterpret_cast<uint4*>(weight_fragments[warp][lane])=*reinterpret_cast<const uint4*>(&decoded[0]);
            *reinterpret_cast<uint4*>(weight_fragments[warp][lane]+4)=*reinterpret_cast<const uint4*>(&decoded[4]);
            group_scales[warp][lane]=qpn_scale(scales[group_index]);
        }
        __syncthreads();
#pragma unroll
        for(int g=0;g<4;++g){
            unsigned a[8],al[8];
            shared_activation_pairs(&activation[0][warp*8+r][g*16],a);
            shared_activation_pairs(&activation[1][warp*8+r][g*16],al);
            const auto* b=weight_fragments[g][lane];
            float product[8]={},correction[8]={};
#pragma unroll
            for(int step=0;step<4;++step){
                volta_mma_qp_n(product,a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
                volta_mma_qp_n(correction,al[step*2],al[step*2+1],b[step*2],b[step*2+1]);
            }
            const float scale=group_scales[g][lane];
#pragma unroll
            for(int i=0;i<8;++i){
                const int col=(i&1)|(((lane>>1)&1)<<1)|((i>>2)<<2);
                const int owner=(lane&12)|(col&3)|((col&4)<<2);
                const double factor=static_cast<double>(__shfl_sync(0xffffffffU,scale,owner))*
                    static_cast<double>(multipliers[expert])*row_scales[i];
                sums[i]+=(static_cast<double>(product[i])+static_cast<double>(correction[i])*0x1p-11)*factor;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int i=0;i<8;++i){
        const int token=warp*8+((i&2)|((lane&16)?4:0)|(lane&1));
        const int col=qp*8+(i&1)+(((lane>>1)&1)<<1)+((i>>2)<<2);
        if(token<count)contributions[static_cast<std::int64_t>(group[token+2])*2048+blockIdx.x*32+col]=sums[i];
    }
}

template<int I>
__global__ void prefill_merge_bounded(const double* shared_output,const double* shared_scale,
    const double* contributions,const double* alpha,const int* ids,const double* hidden,
    const float* hidden_bounds,const float* weight_norms,const unsigned char* codes,
    const unsigned char* scales,const float* multipliers,__nv_bfloat16* output){
    const int row=blockIdx.x*256+threadIdx.x,token=blockIdx.y,lane=threadIdx.x&31,warp=threadIdx.x/32;
    const double shared=shared_output[static_cast<std::int64_t>(token)*2048+row]*shared_scale[token];
    double sum=shared,error=fabs(shared)*0x1p-38;
    __shared__ int fallback_count,fallback[256];
    if(threadIdx.x==0)fallback_count=0;
    __syncthreads();
    for(int route=0;route<8;++route){
        const int slot=token*8+route,expert=ids[slot];
        const double norm=hidden_bounds[slot*3],image_error=hidden_bounds[slot*3+1];
        const double bound=weight_norms[expert*2048+row];
        error+=(image_error+norm*0x1p-38)*bound*alpha[slot];
        sum=__dadd_rn(sum,__dmul_rn(contributions[static_cast<std::int64_t>(slot)*2048+row],alpha[slot]));
    }
    const auto lower=__float2bfloat16_rn(static_cast<float>(sum-error));
    const auto upper=__float2bfloat16_rn(static_cast<float>(sum+error));
    output[static_cast<std::int64_t>(token)*2048+row]=__float2bfloat16_rn(static_cast<float>(sum));
    if(!isfinite(error) || !isfinite(sum) || __bfloat16_as_ushort(lower)!=__bfloat16_as_ushort(upper)){
        const int slot=atomicAdd(&fallback_count,1);fallback[slot]=row;
    }
    __syncthreads();
    for(int item=warp;item<fallback_count;item+=8){
        const int target=fallback[item];
        double result=shared_output[static_cast<std::int64_t>(token)*2048+target]*shared_scale[token];
        for(int route=0;route<8;++route){
            const int slot=token*8+route,expert=ids[slot];
            double dot=0;
            for(int k=lane;k<I;k+=32){
                const auto group=detail::nvfp4_qpn_group<2048,I>(expert,target,k/16);
                const unsigned code=(codes[group*8+(k%16)/2]>>(4*(k&1)))&15;
                const double w=static_cast<double>(down_code_value(code))*
                    static_cast<double>(decode_scale(scales[group]))*multipliers[expert];
                dot+=hidden[static_cast<std::int64_t>(slot)*I+k]*w;
            }
            dot=warp_sum(dot);
            if(lane==0)result=__dadd_rn(result,__dmul_rn(dot,alpha[slot]));
        }
        if(lane==0)output[static_cast<std::int64_t>(token)*2048+target]=__float2bfloat16_rn(static_cast<float>(result));
    }
}
#endif

bool tensor(const Tensor& x, DType dtype, int a, int b = 1, int c = 1, int d = 1) {
    return x.data && x.dtype == dtype && x.is_contiguous() && x.ne[0] == a &&
        x.ne[1] == b && x.ne[2] == c && x.ne[3] == d;
}

#ifdef NINFER_VOLTA_BUILD
#include "ops/sparse_moe/nvfp4_fp16.cuh"
#endif

template<int I,class Weights>
void execute(const Tensor& x,const Weights& w,Tensor& destination,
              WorkspaceArena& workspace,cudaStream_t stream){
    const int tokens=x.ne[1];
    auto scope = workspace.scope();
    auto scores = workspace.alloc_bytes(257ULL*tokens*sizeof(double));
    auto ids = workspace.alloc(DType::I32, {8, tokens});
    auto alpha = workspace.alloc_bytes(8ULL*tokens*sizeof(double));
    auto shared = workspace.alloc_bytes(tokens*sizeof(double));
    auto hidden = workspace.alloc_bytes(I*8ULL*tokens*sizeof(double));
    auto shared_hidden = workspace.alloc_bytes(I*1ULL*tokens*sizeof(double));
    Tensor groups,counts,slots,group_count;DeviceSpan contributions{},shared_output{};
    Tensor down_high,down_low,hidden_bounds;
    if constexpr(std::is_same_v<Weights,Nvfp4SparseMoeWeights>){
        if(tokens<=6)groups=workspace.alloc(DType::I32,{8,8*tokens});
#ifdef NINFER_VOLTA_BUILD
        else{
            counts=workspace.alloc(DType::I32,{256});slots=workspace.alloc(DType::I32,{tokens,256});
            const int rows=prefill_expert_rows(tokens);
            groups=workspace.alloc(DType::I32,{rows+2,(tokens*8+rows-1)/rows+256});
            group_count=workspace.alloc(DType::I32,{1});
            contributions=workspace.alloc_bytes(8ULL*tokens*2048*sizeof(double));
            shared_output=workspace.alloc_bytes(static_cast<std::size_t>(tokens)*2048*sizeof(double));
            down_high=workspace.alloc(DType::FP16,{I,8*tokens});
            down_low=workspace.alloc(DType::FP16,{I,8*tokens});
            hidden_bounds=workspace.alloc(DType::FP32,{3,8*tokens});
        }
#endif
    }
    const auto* input = static_cast<const __nv_bfloat16*>(x.data);
    if(tokens>=64)prefill_controls<false,I><<<dim3(9,(tokens+31)/32),128,0,stream>>>(input,
        static_cast<const __nv_bfloat16*>(w.router.data),static_cast<const __nv_bfloat16*>(w.shared_gate.data),
        static_cast<double*>(scores.data),tokens);
    else router_scores<<<dim3(257, tokens), 256, 0, stream>>>(input,
        static_cast<const __nv_bfloat16*>(w.router.data), static_cast<const __nv_bfloat16*>(w.shared_gate.data),
        static_cast<double*>(scores.data));
    select_experts<<<tokens, 32, 0, stream>>>(static_cast<const double*>(scores.data),
        static_cast<int*>(ids.data), static_cast<double*>(alpha.data), static_cast<double*>(shared.data));
    if constexpr(std::is_same_v<Weights,Nvfp4SparseMoeWeights>){
#ifdef NINFER_VOLTA_BUILD
        if(tokens<=6){
            expert_groups<<<(tokens*8+31)/32,32,0,stream>>>(static_cast<const int*>(ids.data),
                static_cast<int*>(groups.data),tokens);
            grouped_swiglu_qpn<I,16><<<dim3(I/32,tokens*8),512,0,stream>>>(input,static_cast<const int*>(groups.data),
                static_cast<const unsigned char*>(w.gate_up_codes.data),static_cast<const unsigned char*>(w.gate_up_scales.data),
                static_cast<const float*>(w.gate_up_multipliers.data),static_cast<double*>(hidden.data));
        }else{
            CUDA_CHECK(cudaMemsetAsync(counts.data,0,256*sizeof(int),stream));
            prefill_expert_scatter<<<(tokens*8+255)/256,256,0,stream>>>(static_cast<const int*>(ids.data),
                static_cast<int*>(counts.data),static_cast<int*>(slots.data),tokens);
            const auto project=[&]<int Rows>(){
                prefill_expert_plan<Rows><<<1,256,0,stream>>>(static_cast<const int*>(counts.data),static_cast<const int*>(slots.data),
                    static_cast<int*>(groups.data),static_cast<int*>(group_count.data),tokens);
                prefill_swiglu_qpn<I,Rows><<<dim3(I/32,(tokens*8+Rows-1)/Rows+256),Rows*4,0,stream>>>(input,static_cast<const int*>(groups.data),
                    static_cast<const unsigned char*>(w.gate_up_codes.data),static_cast<const unsigned char*>(w.gate_up_scales.data),
                    static_cast<const float*>(w.gate_up_multipliers.data),static_cast<double*>(hidden.data),static_cast<const int*>(group_count.data));
            };
            if(prefill_expert_rows(tokens)==64)project.template operator()<64>();
            else project.template operator()<32>();
        }
#else
        {
            routed_swiglu<I><<<dim3(I/4, 8, tokens), 128, 0, stream>>>(input, static_cast<const int*>(ids.data),
                static_cast<const unsigned char*>(w.gate_up_codes.data), static_cast<const unsigned char*>(w.gate_up_scales.data),
                static_cast<const float*>(w.gate_up_multipliers.data), static_cast<double*>(hidden.data));
        }
#endif
    }else{
        bf16_routed_swiglu<I><<<dim3(I/4,8,tokens),128,0,stream>>>(input,static_cast<const int*>(ids.data),
            static_cast<const __nv_bfloat16*>(w.gate_up.data),static_cast<double*>(hidden.data));
    }
    if(tokens>=64)prefill_controls<true,I><<<dim3(I/32,(tokens+31)/32),128,0,stream>>>(input,
        static_cast<const __nv_bfloat16*>(w.shared_gate_projection.data),
        static_cast<const __nv_bfloat16*>(w.shared_up_projection.data),static_cast<double*>(shared_hidden.data),tokens);
    else shared_swiglu<I><<<dim3(I/4, tokens), 128, 0, stream>>>(input,
        static_cast<const __nv_bfloat16*>(w.shared_gate_projection.data),
        static_cast<const __nv_bfloat16*>(w.shared_up_projection.data), static_cast<double*>(shared_hidden.data));
    const void* down=nullptr;const unsigned char* scales=nullptr;const float* multipliers=nullptr;
    if constexpr(std::is_same_v<Weights,Nvfp4SparseMoeWeights>){
        down=w.down_codes.data;scales=static_cast<const unsigned char*>(w.down_scales.data);multipliers=static_cast<const float*>(w.down_multipliers.data);
    }else down=w.down.data;
#ifdef NINFER_VOLTA_BUILD
    if constexpr(std::is_same_v<Weights,Nvfp4SparseMoeWeights>){
        if(tokens>6){
            down_hidden_image<I><<<tokens*2,128,0,stream>>>(static_cast<const double*>(hidden.data),
                static_cast<__half*>(down_high.data),static_cast<__half*>(down_low.data),static_cast<float*>(hidden_bounds.data));
            const auto contract=[&]<int Rows>(){
                prefill_down_qpn<I,Rows><<<dim3(64,(tokens*8+Rows-1)/Rows+256),Rows*4,0,stream>>>(static_cast<const int*>(groups.data),
                    static_cast<const int*>(group_count.data),static_cast<const unsigned char*>(down),scales,multipliers,
                    static_cast<const __half*>(down_high.data),static_cast<const __half*>(down_low.data),
                    static_cast<const float*>(hidden_bounds.data),static_cast<double*>(contributions.data));
            };
            if(prefill_expert_rows(tokens)==64)contract.template operator()<64>();
            else contract.template operator()<32>();
            prefill_shared_down<I,2048><<<dim3(64,(tokens+31)/32),128,0,stream>>>(static_cast<const double*>(shared_hidden.data),
                static_cast<const __nv_bfloat16*>(w.shared_down.data),static_cast<double*>(shared_output.data),tokens,0);
            prefill_merge_bounded<I><<<dim3(8,tokens),256,0,stream>>>(static_cast<const double*>(shared_output.data),static_cast<const double*>(shared.data),
                static_cast<const double*>(contributions.data),static_cast<const double*>(alpha.data),static_cast<const int*>(ids.data),
                static_cast<const double*>(hidden.data),static_cast<const float*>(hidden_bounds.data),static_cast<const float*>(w.down_l2_bounds.data),
                static_cast<const unsigned char*>(down),scales,multipliers,static_cast<__nv_bfloat16*>(destination.data));
            CUDA_CHECK(cudaGetLastError());return;
        }
    }
#endif
    if constexpr(I==128){
        if(tokens<=6){
            down_merge_parallel128<std::is_same_v<Weights,Nvfp4SparseMoeWeights>><<<dim3(256,tokens),288,0,stream>>>(
                static_cast<const double*>(shared_hidden.data),static_cast<const __nv_bfloat16*>(w.shared_down.data),
                static_cast<const double*>(shared.data),static_cast<const double*>(hidden.data),
                static_cast<const int*>(ids.data),static_cast<const double*>(alpha.data),down,scales,multipliers,
                static_cast<__nv_bfloat16*>(destination.data));
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    down_merge<I,std::is_same_v<Weights,Nvfp4SparseMoeWeights>><<<dim3(512,tokens),128,0,stream>>>(
        static_cast<const double*>(shared_hidden.data),static_cast<const __nv_bfloat16*>(w.shared_down.data),
        static_cast<const double*>(shared.data),static_cast<const double*>(hidden.data),
        static_cast<const int*>(ids.data),static_cast<const double*>(alpha.data),down,scales,multipliers,
        static_cast<__nv_bfloat16*>(destination.data));
    CUDA_CHECK(cudaGetLastError());
}

template<class Weights>
void dispatch(const Tensor& x,const Weights& w,Tensor& destination,WorkspaceArena& workspace,
              cudaStream_t stream,bool fp16_compute,unsigned* control_counter,
              const void* prepared_input=nullptr){
#ifdef NINFER_VOLTA_BUILD
    if(fp16_compute){
        switch(w.intermediate){
        case 128:execute_fast_moe<128>(x,w,destination,workspace,stream,control_counter,prepared_input);break;
        case 256:execute_fast_moe<256>(x,w,destination,workspace,stream,control_counter);break;
        case 512:execute_fast_moe<512>(x,w,destination,workspace,stream,control_counter);break;
        default:throw std::invalid_argument("native MoE intermediate must be 128, 256 or 512");
        }
        return;
    }
#else
    (void)prepared_input;
    if(fp16_compute)throw std::invalid_argument("FP16 native MoE requires the SM70 build");
#endif
    switch(w.intermediate){
    case 128:execute<128>(x,w,destination,workspace,stream);break;
    case 256:execute<256>(x,w,destination,workspace,stream);break;
    case 512:execute<512>(x,w,destination,workspace,stream);break;
    default:throw std::invalid_argument("native MoE intermediate must be 128, 256 or 512");
    }
}
} // namespace

std::size_t sparse_moe_nvfp4_workspace_bytes(int tokens,int intermediate,bool fp16_compute) {
    if (tokens <= 0 || (intermediate!=128 && intermediate!=256 && intermediate!=512))
        throw std::invalid_argument("native MoE requires positive T and intermediate 128/256/512");
#ifdef NINFER_VOLTA_BUILD
    if(fp16_compute){
        WorkspaceLayoutBuilder fast;(void)allocate_fast_moe(fast,tokens,intermediate);
        // The public query covers both A16 dtypes and both weight families.
        // Only original NVFP4 I128/FP16 verifier rows use the compact route;
        // retain the larger existing envelope for the other admitted callers.
        if(intermediate==128 && tokens==64){
            WorkspaceLayoutBuilder batch;
            (void)allocate_fast_moe(batch,tokens,intermediate,true,false,false,false,true);
            return std::max(fast.peak_bytes(1),batch.peak_bytes(1));
        }
        if(intermediate==128 && tokens>=7 && tokens<=8){
            WorkspaceLayoutBuilder verifier;(void)allocate_fast_moe(verifier,tokens,intermediate,true,false,false,true);
            return std::max(fast.peak_bytes(1),verifier.peak_bytes(1));
        }
        return fast.peak_bytes(1);
    }
#else
    if(fp16_compute)throw std::invalid_argument("FP16 native MoE requires an SM70 build");
#endif
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(257ULL*tokens*sizeof(double));
    (void)layout.alloc(DType::I32, {8, tokens});
    (void)layout.alloc_bytes(8ULL*tokens*sizeof(double));
    (void)layout.alloc_bytes(tokens*sizeof(double));
    (void)layout.alloc_bytes(intermediate*8ULL*tokens*sizeof(double));
    (void)layout.alloc_bytes(intermediate*1ULL*tokens*sizeof(double));
    if(tokens<=6)(void)layout.alloc(DType::I32,{8,8*tokens});
#ifdef NINFER_VOLTA_BUILD
    else{
        (void)layout.alloc(DType::I32,{256});(void)layout.alloc(DType::I32,{tokens,256});
        const int rows=prefill_expert_rows(tokens);
        (void)layout.alloc(DType::I32,{rows+2,(tokens*8+rows-1)/rows+256});
        (void)layout.alloc(DType::I32,{1});
        (void)layout.alloc_bytes(8ULL*tokens*2048*sizeof(double));
        (void)layout.alloc_bytes(static_cast<std::size_t>(tokens)*2048*sizeof(double));
        (void)layout.alloc(DType::FP16,{intermediate,8*tokens});
        (void)layout.alloc(DType::FP16,{intermediate,8*tokens});
        (void)layout.alloc(DType::FP32,{3,8*tokens});
    }
#endif
    return layout.peak_bytes(1);
}

void nvfp4_moe_down_l2_bounds(const Tensor& codes,const Tensor& scales,
                            const Tensor& multipliers,Tensor& bounds,cudaStream_t stream){
    const int width=codes.ne[2]*16;
    if((width!=128 && width!=256 && width!=512) ||
        !tensor(codes,DType::U8,8,32,width/16,256*64) ||
        !tensor(scales,DType::FP8_E4M3FN,32,width/16,64,256) ||
        !tensor(multipliers,DType::FP32,256) || !tensor(bounds,DType::FP32,2048,256))
        throw std::invalid_argument("invalid immutable NVFP4 down norm geometry");
#ifdef NINFER_VOLTA_BUILD
    const auto prepare=[&]<int I>(){
        down_weight_norms<I><<<dim3(32,256),256,0,stream>>>(static_cast<const unsigned char*>(codes.data),
            static_cast<const unsigned char*>(scales.data),static_cast<const float*>(multipliers.data),
            static_cast<float*>(bounds.data));
    };
    switch(width){case 128:prepare.template operator()<128>();break;
        case 256:prepare.template operator()<256>();break;
        case 512:prepare.template operator()<512>();break;}
    CUDA_CHECK(cudaGetLastError());
#else
    throw std::invalid_argument("NVFP4 down bounds require the SM70 profile");
#endif
}

namespace {
void sparse_moe_impl(const Tensor& x, const Nvfp4SparseMoeWeights& w,
                Tensor& destination, WorkspaceArena& workspace, cudaStream_t stream,bool fp16_compute,
                const Tensor* control_counter,const Tensor* prepared_input=nullptr) {
    const int tokens = x.ne[1], width = w.intermediate;
    if(w.control_instruction.data && (!fp16_compute || !tensor(w.control_instruction,DType::FP16,16,8,128,33+2*(width/8))))
        throw std::invalid_argument("offline MoE controls require complete FP16 Volta instruction operands");
    const bool packed_w13 = w.gate_up_layout == Nvfp4GateUpLayout::VoltaN8K32;
    const bool gate_up_shape = packed_w13
        ? (width == 128 || width == 256) && fp16_compute &&
            tensor(w.gate_up_codes,DType::U8,16,32,8,256*(width/8)*4) &&
            tensor(w.gate_up_scales,DType::FP8_E4M3FN,16,32,4*(width/8),256)
        : w.gate_up_layout == Nvfp4GateUpLayout::QpnN32K16 &&
            tensor(w.gate_up_codes,DType::U8,8,32,128,256*2*(width/32)) &&
            tensor(w.gate_up_scales,DType::FP8_E4M3FN,32,128,2*(width/32),256);
    if (tokens <= 0 || (width!=128 && width!=256 && width!=512) ||
        !(x.dtype==DType::BF16 || (fp16_compute && x.dtype==DType::FP16)) ||
        !tensor(x,x.dtype,2048,tokens) || !tensor(destination,x.dtype,2048,tokens) ||
        (!w.control_instruction.data && (!tensor(w.router, DType::BF16, 2048, 256) || !tensor(w.shared_gate, DType::BF16, 2048))) ||
        !gate_up_shape ||
        !tensor(w.gate_up_multipliers, DType::FP32, 2, 256) ||
        !tensor(w.gate_up_input_scales, DType::FP32, 2, 256) ||
        !tensor(w.down_codes, DType::U8,8,32,width/16,256*64) ||
        !tensor(w.down_scales, DType::FP8_E4M3FN,32,width/16,64,256) ||
        !tensor(w.down_multipliers, DType::FP32, 256) ||
        !tensor(w.down_input_scales, DType::FP32, 256) ||
        !tensor(w.down_l2_bounds,DType::FP32,2048,256) ||
        (!w.control_instruction.data && (!tensor(w.shared_gate_projection, DType::BF16, 2048, width) ||
        !tensor(w.shared_up_projection, DType::BF16, 2048, width))) ||
        !tensor(w.shared_down, DType::BF16, width, 2048)) {
        throw std::invalid_argument("invalid native NVFP4 MoE intermediate shards or controls");
    }
    if(control_counter && (!tensor(*control_counter, DType::I32, 1) ||
                            (reinterpret_cast<std::uintptr_t>(control_counter->data) & 3U))) {
        throw std::invalid_argument("native MoE control counter requires aligned I32[1]");
    }
    if(prepared_input && (!packed_w13 || width!=128 || x.dtype!=DType::FP16 || (tokens!=4 && tokens!=5) ||
           !tensor(*prepared_input,DType::FP16,2048,tokens) ||
           (reinterpret_cast<std::uintptr_t>(prepared_input->data)&15U))) {
        throw std::invalid_argument("prepared MoE controls require aligned FP16 T4/T5 I128 packed W13");
    }
    dispatch(x,w,destination,workspace,stream,fp16_compute,
             control_counter ? static_cast<unsigned*>(control_counter->data) : nullptr,
             prepared_input ? prepared_input->data : nullptr);
}

void sparse_moe_impl(const Tensor& x,const Bf16SparseMoeWeights& w,Tensor& destination,
                WorkspaceArena& workspace,cudaStream_t stream,bool fp16_compute, const Tensor* control_counter){
    const int tokens=x.ne[1],width=w.intermediate;
    if(w.control_instruction.data && (!fp16_compute || !tensor(w.control_instruction,DType::FP16,16,8,128,33+2*(width/8))))
        throw std::invalid_argument("offline draft controls require complete FP16 Volta instruction operands");
    const bool packed_down=w.down_layout==DraftMoeDownLayout::VoltaFp16K4Pairs;
    if(fp16_compute && x.dtype==DType::FP16 && tokens==1 && width==128 &&
       (reinterpret_cast<std::uintptr_t>(x.data)&15U))
        throw std::invalid_argument("native draft fast MoE expects 16-byte aligned FP16 input");
    if(packed_down && (!fp16_compute || x.dtype!=DType::FP16 || tokens!=1 || (width!=128 && width!=256) ||
                       (reinterpret_cast<std::uintptr_t>(w.down.data)&15U)))
        throw std::invalid_argument("packed native draft W2 requires aligned FP16 one-token I128/I256 fast MoE");
    if(tokens<=0 || (width!=128 && width!=256 && width!=512) ||
        !(x.dtype==DType::BF16 || (fp16_compute && x.dtype==DType::FP16)) ||
        !tensor(x,x.dtype,2048,tokens) || !tensor(destination,x.dtype,2048,tokens) ||
        (!w.control_instruction.data && (!tensor(w.router,DType::BF16,2048,256) || !tensor(w.shared_gate,DType::BF16,2048))) ||
        !tensor(w.gate_up,DType::BF16,2048,2*width,256) ||
        !tensor(w.down,packed_down?DType::FP16:DType::BF16,width,2048,256) ||
        (!w.control_instruction.data && (!tensor(w.shared_gate_projection,DType::BF16,2048,width) ||
        !tensor(w.shared_up_projection,DType::BF16,2048,width))) || !tensor(w.shared_down,DType::BF16,width,2048))
        throw std::invalid_argument("invalid native BF16 MoE intermediate shards");
    if(control_counter && (!tensor(*control_counter, DType::I32, 1) ||
                            (reinterpret_cast<std::uintptr_t>(control_counter->data) & 3U))) {
        throw std::invalid_argument("native MoE control counter requires aligned I32[1]");
    }
    dispatch(x,w,destination,workspace,stream,fp16_compute,
             control_counter ? static_cast<unsigned*>(control_counter->data) : nullptr);
}

} // namespace

void sparse_moe(const Tensor& x, const Nvfp4SparseMoeWeights& weights,
                Tensor& destination, WorkspaceArena& workspace, cudaStream_t stream,
                bool fp16_compute) {
    sparse_moe_impl(x,weights,destination,workspace,stream,fp16_compute,nullptr);
}
void sparse_moe(const Tensor& x, const Nvfp4SparseMoeWeights& weights,
                Tensor& destination, WorkspaceArena& workspace, cudaStream_t stream,
                bool fp16_compute, const Tensor& control_counter,const Tensor& control_image) {
    sparse_moe_impl(x,weights,destination,workspace,stream,fp16_compute,&control_counter,
                    control_image.data ? &control_image : nullptr);
}

void sparse_moe(const Tensor& x, const Bf16SparseMoeWeights& weights,
                Tensor& destination, WorkspaceArena& workspace, cudaStream_t stream,
                bool fp16_compute) {
    sparse_moe_impl(x,weights,destination,workspace,stream,fp16_compute,nullptr);
}
void sparse_moe(const Tensor& x, const Bf16SparseMoeWeights& weights,
                Tensor& destination, WorkspaceArena& workspace, cudaStream_t stream,
                bool fp16_compute, const Tensor& control_counter) {
    sparse_moe_impl(x,weights,destination,workspace,stream,fp16_compute,&control_counter);
}
} // namespace ninfer::ops
