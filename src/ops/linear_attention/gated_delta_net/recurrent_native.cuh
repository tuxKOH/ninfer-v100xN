#pragma once

#include "ops/linear_attention/gated_delta_net/common.cuh"
#include "ninfer/ops/gated_delta_net.h"
#include <cuda_bf16.h>
#include "ops/common/a16.cuh"
#include <type_traits>

namespace ninfer::ops::detail::gated_delta_net {

// Native two-value-head groups retain FP32 persistent state. Normalization
// and decay preparation use FP64. BF16 contractions/update expressions use
// FP64; the experimental FP16 profile uses FP32 before each FP32 transition.
// Direct prefill and speculative snapshots share this kernel.
template<bool Snapshot,int Values=2,class A16=__nv_bfloat16>
__global__ void recurrent_native_kernel(const A16* q,const A16* k,
    const A16* v,const float* g,const float* beta,const float* state_in,
    float* state_out,A16* output,int tokens,int query_heads,int value_heads,
    float scale,const int* initial,const int* base){
    using Acc=std::conditional_t<std::is_same_v<A16,__half>,float,double>;
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,head=blockIdx.x;
    const int first_value=blockIdx.z*(4*Values)+warp*Values;
    const auto stride=static_cast<std::int64_t>(value_heads)*128*128;
    const auto offset=static_cast<std::int64_t>(head)*128*128+first_value*128+lane*4;
    const float* source=state_in+offset+(Snapshot?static_cast<std::int64_t>(*initial)*stride:0);
    float state[Values][4];
#pragma unroll
    for(int r=0;r<Values;++r)for(int c=0;c<4;++c)state[r][c]=source[r*128+c];
    __shared__ Acc normalized_query[128],normalized_key[128],token_decay;
    for(int token=0;token<tokens;++token){
        const auto qk_at=(static_cast<std::int64_t>(token)*query_heads+head/2)*128+lane*4;
        if(warp==0){
            double query[4],key[4],qs=0,ks=0;
#pragma unroll
            for(int c=0;c<4;++c){
                query[c]=detail::a16_value(q[qk_at+c]);key[c]=detail::a16_value(k[qk_at+c]);
                qs+=query[c]*query[c];ks+=key[c]*key[c];
            }
            for(int d=16;d;d/=2){qs+=__shfl_xor_sync(0xffffffffU,qs,d);ks+=__shfl_xor_sync(0xffffffffU,ks,d);}
            const double qi=1./sqrt(qs+1e-6),ki=1./sqrt(ks+1e-6);
#pragma unroll
            for(int c=0;c<4;++c){normalized_query[lane*4+c]=query[c]*qi;normalized_key[lane*4+c]=key[c]*ki;}
            if(lane==0)token_decay=exp(static_cast<double>(g[static_cast<std::int64_t>(token)*value_heads+head]));
        }
        __syncthreads();
        Acc query[4],key[4];
#pragma unroll
        for(int c=0;c<4;++c){query[c]=normalized_query[lane*4+c];key[c]=normalized_key[lane*4+c];}
        const auto gate_at=static_cast<std::int64_t>(token)*value_heads+head;
        const Acc decay=token_decay,blend=beta[gate_at];
#pragma unroll
        for(int r=0;r<Values;++r){
            Acc predicted=0;
#pragma unroll
            for(int c=0;c<4;++c){
                if constexpr(std::is_same_v<Acc,float>)predicted=__fmaf_rn(__fmul_rn(state[r][c],decay),key[c],predicted);
                else predicted+=(static_cast<Acc>(state[r][c])*decay)*key[c];
            }
            for(int d=16;d;d/=2)predicted+=__shfl_xor_sync(0xffffffffU,predicted,d);
            const Acc value=detail::a16_value(v[gate_at*128+first_value+r]);
            const Acc delta=[&](){
                if constexpr(std::is_same_v<Acc,float>)return __fmul_rn(__fsub_rn(value,predicted),blend);
                else return (value-predicted)*blend;
            }();
            Acc result=0;
#pragma unroll
            for(int c=0;c<4;++c){
                if constexpr(std::is_same_v<Acc,float>){
                    state[r][c]=__fmaf_rn(delta,key[c],__fmul_rn(state[r][c],decay));
                    result=__fmaf_rn(state[r][c],query[c],result);
                }else{
                    state[r][c]=static_cast<float>(static_cast<Acc>(state[r][c])*decay+delta*key[c]);
                    result+=static_cast<Acc>(state[r][c])*query[c];
                }
            }
            for(int d=16;d;d/=2)result+=__shfl_xor_sync(0xffffffffU,result,d);
            if(lane==0)output[gate_at*128+first_value+r]=detail::a16_round<A16>(result*scale);
        }
        if constexpr(Snapshot){
            float* destination=state_out+offset+(static_cast<std::int64_t>(*base)+token)*stride;
#pragma unroll
            for(int r=0;r<Values;++r)for(int c=0;c<4;++c)destination[r*128+c]=state[r][c];
        }
        // Every warp must retire its shared input reads before the next
        // chronological token replaces the common Q/K and decay image.
        __syncthreads();
    }
    if constexpr(!Snapshot){
#pragma unroll
        for(int r=0;r<Values;++r)for(int c=0;c<4;++c)state_out[offset+r*128+c]=state[r][c];
    }
}

__device__ __forceinline__ float short_fp16_state_update(float state,float key,float delta,float decay){
    return __fmaf_rn(delta,key,__fmul_rn(state,decay));
}

template<bool PairedRows>
__device__ __forceinline__ float short_fp16_value_sum(float lower,float upper=0.F){
    if constexpr(PairedRows)lower=__fadd_rn(lower,upper);
    for(int d=PairedRows?8:16;d;d/=2)
        lower=__fadd_rn(lower,__shfl_xor_sync(0xffffffffU,lower,d));
    return lower;
}

// A recorded verifier uses two D128 value rows per warp. Each physical
// lane retains two former lane slices and performs the original distance-16
// sum locally before the remaining shuffle steps.
template<bool Snapshot,int FixedTokens=0,int Warps=4,bool Record=false,bool PairedRows=false,bool StageValues=false>
__device__ __forceinline__ void recurrent_short_body(const __half* q,const __half* k,
    const __half* v,const float* g,const float* beta,const float* state_in,
    float* state_out,__half* output,int tokens,int query_heads,int value_heads,
    float scale,const int* initial,const int* base,float* records=nullptr){
    static_assert(!Record || (!Snapshot && FixedTokens>=kGdnShortReplayMinTokens &&
                              FixedTokens<=kGdnShortReplayCapacity));
    static_assert(!PairedRows || Record || Snapshot);
    static_assert(!StageValues || (Record && PairedRows));
    constexpr int fragments=PairedRows?2:1;
    constexpr int lanes_per_value=32/fragments;
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,head=blockIdx.x;
    const int value_lane=lane%lanes_per_value;
    const int value_row=(blockIdx.z*Warps+warp)*fragments+lane/lanes_per_value;
    const int width=FixedTokens==0?tokens:FixedTokens;
    constexpr int Capacity=FixedTokens==0?6:FixedTokens;
    const auto stride=static_cast<std::int64_t>(value_heads)*128*128;
    const auto offset=static_cast<std::int64_t>(head)*128*128+value_row*128+value_lane*4;
    const float* source=state_in+offset+((Snapshot || Record)?static_cast<std::int64_t>(*initial)*stride:0);
    // D128 state rows and four-key lane slices are naturally 16-byte aligned.
    float state[fragments][4];
#pragma unroll
    for(int fragment=0;fragment<fragments;++fragment){
        const auto* state_limb=reinterpret_cast<const float4*>(source+fragment*lanes_per_value*4);
        const auto image=StageValues?__ldcs(state_limb):*state_limb;
        state[fragment][0]=image.x;state[fragment][1]=image.y;
        state[fragment][2]=image.z;state[fragment][3]=image.w;
    }
    __shared__ float normalized_query[Capacity][128],normalized_key[Capacity][128],token_decay[Capacity];
    float value_register[Capacity],blend_register[Capacity];
    if constexpr(StageValues) {
        // Stage the chronological V and beta before Q/K normalization.
#pragma unroll
        for(int token=0;token<FixedTokens;++token) {
            const int at=token*value_heads+head;
            value_register[token]=__half2float(__ldg(v+at*128+value_row));
            blend_register[token]=__ldg(beta+at);
        }
    }
    for(int token=warp;token<width;token+=Warps){
        const auto at=(static_cast<std::int64_t>(token)*query_heads+head/2)*128+lane*4;
        double query[4],key[4],qs=0,ks=0;
        const uint2 raw_q=*reinterpret_cast<const uint2*>(q+at);
        const uint2 raw_k=*reinterpret_cast<const uint2*>(k+at);
#pragma unroll
        for(int c=0;c<4;++c){
            query[c]=__half2float(reinterpret_cast<const __half*>(&raw_q)[c]);
            key[c]=__half2float(reinterpret_cast<const __half*>(&raw_k)[c]);
            qs+=query[c]*query[c];ks+=key[c]*key[c];
        }
        for(int d=16;d;d/=2){qs+=__shfl_xor_sync(0xffffffffU,qs,d);ks+=__shfl_xor_sync(0xffffffffU,ks,d);}
        const double qi=1./sqrt(qs+1e-6),ki=1./sqrt(ks+1e-6);
#pragma unroll
        for(int c=0;c<4;++c){normalized_query[token][lane*4+c]=query[c]*qi;normalized_key[token][lane*4+c]=key[c]*ki;}
        if(lane==0)token_decay[token]=exp(static_cast<double>(g[static_cast<std::int64_t>(token)*value_heads+head]));
        if constexpr(Record){
            if(blockIdx.z==0){
                auto* row=records+(token*value_heads+head)*kGdnShortReplayRowWords;
                const auto* key_out=normalized_key[token]+lane*4;
                *reinterpret_cast<float4*>(row+lane*4)=make_float4(key_out[0],key_out[1],key_out[2],key_out[3]);
                if(lane==0)row[256]=token_decay[token];
            }
        }
    }
    __syncthreads();
    if constexpr(StageValues) {
        float key[2][4],decayed[2][4],prediction[2]{},previous_readout[2]{};
#pragma unroll
        for(int fragment=0;fragment<2;++fragment){
            const int element=(value_lane+fragment*lanes_per_value)*4;
#pragma unroll
            for(int c=0;c<4;++c){
                key[fragment][c]=normalized_key[0][element+c];
                decayed[fragment][c]=__fmul_rn(state[fragment][c],token_decay[0]);
                prediction[fragment]=__fmaf_rn(decayed[fragment][c],key[fragment][c],prediction[fragment]);
            }
        }
#pragma unroll
        for(int token=0;token<FixedTokens;++token){
            const int at=token*value_heads+head;
            float predicted=__fadd_rn(prediction[0],prediction[1]);
            float previous_result=__fadd_rn(previous_readout[0],previous_readout[1]);
            // Once the state update has completed, the previous readout and
            // current prediction can advance their original sums together.
#pragma unroll
            for(int distance=8;distance;distance/=2){
                const float peer_prediction=__shfl_xor_sync(0xffffffffU,predicted,distance);
                const float peer_readout=token>0?__shfl_xor_sync(0xffffffffU,previous_result,distance):0.F;
                predicted=__fadd_rn(predicted,peer_prediction);
                if(token>0)previous_result=__fadd_rn(previous_result,peer_readout);
            }
            if(token>0 && value_lane==0)
                output[(at-value_heads)*128+value_row]=__float2half_rn(previous_result*scale);
            const float delta=__fmul_rn(__fsub_rn(value_register[token],predicted),blend_register[token]);
            if(value_lane==0)records[at*kGdnShortReplayRowWords+128+value_row]=delta;
#pragma unroll
            for(int fragment=0;fragment<2;++fragment){
                const int element=(value_lane+fragment*lanes_per_value)*4;
                float local_readout=0.F,local_prediction=0.F;
#pragma unroll
                for(int c=0;c<4;++c){
                    const float updated=__fmaf_rn(delta,key[fragment][c],decayed[fragment][c]);
                    local_readout=__fmaf_rn(updated,normalized_query[token][element+c],local_readout);
                    if(token+1<FixedTokens){
                        key[fragment][c]=normalized_key[token+1][element+c];
                        decayed[fragment][c]=__fmul_rn(updated,token_decay[token+1]);
                        local_prediction=__fmaf_rn(decayed[fragment][c],key[fragment][c],local_prediction);
                    }
                }
                previous_readout[fragment]=local_readout;
                prediction[fragment]=local_prediction;
            }
        }
        const float result=short_fp16_value_sum<true>(previous_readout[0],previous_readout[1]);
        if(value_lane==0)
            output[((FixedTokens-1)*value_heads+head)*128+value_row]=__float2half_rn(result*scale);
    }else{
#pragma unroll (FixedTokens == 0 ? 1 : FixedTokens)
        for(int token=0;token<width;++token){
            const auto at=static_cast<std::int64_t>(token)*value_heads+head;
            const float decay=token_decay[token],blend=beta[at];
            float prediction[fragments]{},key[fragments][4],decayed[fragments][4];
#pragma unroll
            for(int fragment=0;fragment<fragments;++fragment){
                const int element=(value_lane+fragment*lanes_per_value)*4;
#pragma unroll
                for(int c=0;c<4;++c){
                    key[fragment][c]=normalized_key[token][element+c];
                    decayed[fragment][c]=__fmul_rn(state[fragment][c],decay);
                    prediction[fragment]=__fmaf_rn(decayed[fragment][c],key[fragment][c],prediction[fragment]);
                }
            }
            float predicted;
            if constexpr(PairedRows)predicted=short_fp16_value_sum<true>(prediction[0],prediction[1]);
            else predicted=short_fp16_value_sum<false>(prediction[0]);
            const float value=__half2float(v[at*128+value_row]);
            const float delta=__fmul_rn(__fsub_rn(value,predicted),blend);
            float readout[fragments]{};
#pragma unroll
            for(int fragment=0;fragment<fragments;++fragment){
                const int element=(value_lane+fragment*lanes_per_value)*4;
#pragma unroll
                for(int c=0;c<4;++c){
                    state[fragment][c]=__fmaf_rn(delta,key[fragment][c],decayed[fragment][c]);
                    readout[fragment]=__fmaf_rn(state[fragment][c],normalized_query[token][element+c],readout[fragment]);
                }
            }
            float result;
            if constexpr(PairedRows)result=short_fp16_value_sum<true>(readout[0],readout[1]);
            else result=short_fp16_value_sum<false>(readout[0]);
            if(value_lane==0){
                output[at*128+value_row]=__float2half_rn(result*scale);
                if constexpr(Record)records[at*kGdnShortReplayRowWords+128+value_row]=delta;
            }
            if constexpr(Snapshot){
                float* destination=state_out+offset+(static_cast<std::int64_t>(*base)+token)*stride;
                // Keep the complete lane image in one transaction. A C++ float4
                // assignment is scalarized by NVCC across this chronological loop.
#pragma unroll
                for(int fragment=0;fragment<fragments;++fragment){
                    auto* limb=destination+fragment*lanes_per_value*4;
                    asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                        ::"l"(limb),"f"(state[fragment][0]),"f"(state[fragment][1]),
                          "f"(state[fragment][2]),"f"(state[fragment][3]):"memory");
                }
            }
        }
        if constexpr(!Snapshot && !Record){
            asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                ::"l"(state_out+offset),"f"(state[0][0]),"f"(state[0][1]),"f"(state[0][2]),"f"(state[0][3]):"memory");
        }
    }
}

template<bool Snapshot,int FixedTokens=0,int Warps=4,bool Record=false,bool PairedRows=false,bool StageValues=false>
__global__ void recurrent_native_short_fp16(const __half* q,const __half* k,
    const __half* v,const float* g,const float* beta,const float* state_in,
    float* state_out,__half* output,int tokens,int query_heads,int value_heads,
    float scale,const int* initial,const int* base,float* records=nullptr){
    recurrent_short_body<Snapshot,FixedTokens,Warps,Record,PairedRows,StageValues>(
        q,k,v,g,beta,state_in,state_out,output,tokens,query_heads,value_heads,scale,initial,base,records);
}

} // namespace ninfer::ops::detail::gated_delta_net
