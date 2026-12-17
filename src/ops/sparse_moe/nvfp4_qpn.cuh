#pragma once

// Lossless packed-weight adaptation of 1Cat-vLLM v1.6.0's grouped skinny MoE QPN dataflow:
// csrc/sm70_turbomind/ops/skinny_moe_qpn_sm70.cu (Apache-2.0, vLLM contributors),
// derived from dnv2003/v100-skinny (MIT; third_party/licenses/v100-skinny.txt).
// NInfer stores the original codes/scales in N32/K16 lane order offline,
// retaining parent multipliers and one resident image without runtime repacking.

#include "ops/common/volta_mma.cuh"

namespace ninfer::ops {
namespace {
__device__ float qpn_scale(unsigned code){
    const unsigned exponent=code>>3,fraction=code&7;
    return exponent==0?static_cast<float>(fraction)*.001953125F:
        __uint_as_float(((exponent+120)<<23)|(fraction<<20));
}
__global__ void expert_groups(const int* ids,int* groups,int tokens){
    const int slot=blockIdx.x*32+threadIdx.x;
    if(slot>=tokens*8)return;
    auto* group=groups+slot*8;
    const int expert=ids[slot];
    group[0]=0;group[1]=expert;
    for(int previous=0;previous<slot;++previous)if(ids[previous]==ids[slot])return;
    int n=0;
    for(int next=slot;next<tokens*8;++next)if(ids[next]==ids[slot])group[2+n++]=next;
    group[0]=n;
}

inline constexpr int prefill_expert_rows(int tokens){return tokens>=2048?64:32;}
// Dense prefill sorts route slots by expert. Gate/up and down share a tile plan.
// One expert occurs at most once in each token's selected top eight.
__global__ void prefill_expert_scatter(const int* ids,int* counts,int* slots,int tokens){
    const int slot=blockIdx.x*256+threadIdx.x;
    if(slot>=tokens*8)return;
    const int expert=ids[slot],row=atomicAdd(counts+expert,1);
    slots[expert*tokens+row]=slot;
}
template<int Rows>
__global__ void prefill_expert_plan(const int* counts,const int* slots,int* groups,int* group_count,int tokens){
    const int expert=threadIdx.x,lane=expert&31,warp=expert/32;
    const int count=counts[expert],tiles=(count+Rows-1)/Rows;
    int scan=tiles;
    for(int d=1;d<32;d*=2){
        const int previous=__shfl_up_sync(0xffffffffU,scan,d);
        if(lane>=d)scan+=previous;
    }
    __shared__ int warp_ends[8];
    if(lane==31)warp_ends[warp]=scan;
    __syncthreads();
    if(warp==0){
        int sum=lane<8?warp_ends[lane]:0;
        for(int d=1;d<8;d*=2){
            const int previous=__shfl_up_sync(0xffffffffU,sum,d);
            if(lane>=d)sum+=previous;
        }
        if(lane<8)warp_ends[lane]=sum;
    }
    __syncthreads();
    const int begin=(warp?warp_ends[warp-1]:0)+scan-tiles;
    for(int tile=0;tile<tiles;++tile){
        int* group=groups+(begin+tile)*(Rows+2);
        const int rows=min(Rows,count-tile*Rows);group[0]=rows;group[1]=expert;
        for(int row=0;row<rows;++row)group[row+2]=slots[expert*tokens+tile*Rows+row];
    }
    if(expert==255)*group_count=begin+tiles;
}

// Publish the existing fixed-size groups with one warp per M tile.
// The scan records each tile's source interval. The next CTA copies
// contiguous route slots with one lane per row instead of one expert thread.
template<int Rows>
__global__ void prefill_expert_plan_tiles(const int* counts,int* groups,int* group_count){
    const int expert=threadIdx.x,lane=expert&31,warp=expert/32;
    const int count=counts[expert],tiles=(count+Rows-1)/Rows;
    int scan=tiles;
    for(int d=1;d<32;d*=2){
        const int previous=__shfl_up_sync(0xffffffffU,scan,d);
        if(lane>=d)scan+=previous;
    }
    __shared__ int warp_ends[8];
    if(lane==31)warp_ends[warp]=scan;
    __syncthreads();
    if(warp==0){
        int sum=lane<8?warp_ends[lane]:0;
        for(int d=1;d<8;d*=2){
            const int previous=__shfl_up_sync(0xffffffffU,sum,d);
            if(lane>=d)sum+=previous;
        }
        if(lane<8)warp_ends[lane]=sum;
    }
    __syncthreads();
    const int begin=(warp?warp_ends[warp-1]:0)+scan-tiles;
    for(int tile=0;tile<tiles;++tile){
        int* group=groups+(begin+tile)*(Rows+2);
        group[0]=min(Rows,count-tile*Rows);
        group[1]=expert;
        group[2]=tile*Rows;
    }
    if(expert==255)*group_count=begin+tiles;
}

template<int Rows>
__global__ void prefill_expert_gather_tiles(const int* slots,int* groups,const int* group_count,int tokens){
    // The offset temporarily occupies the first output slot. Broadcast it
    // before any lane overwrites that slot, then copy both halves of M64.
    const int lane=threadIdx.x&31;
    const int tile=blockIdx.x*4+threadIdx.x/32;
    if(tile>=*group_count)return;
    int* group=groups+tile*(Rows+2);
    const int count=group[0];
    const int expert=group[1];
    int offset=lane==0?group[2]:0;
    offset=__shfl_sync(0xffffffffU,offset,0);
    const int* source=slots+expert*tokens+offset;
    for(int row=lane;row<count;row+=32)group[row+2]=source[row];
}

// The four interleaved pairs encode the exact signed E2M1 values divided by 2^14.
__device__ __forceinline__ void qpn_scale_code_pairs(unsigned q, __half2 scale, __half2 (&out)[4]) {
    const unsigned bits[4]{((q<<12)&0x80008000U)|((q<<9)&0x0e000e00U),
        ((q<<8)&0x80008000U)|((q<<5)&0x0e000e00U),
        ((q<<4)&0x80008000U)|((q<<1)&0x0e000e00U),
        (q&0x80008000U)|((q>>3)&0x0e000e00U)};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i] = __hmul2(*reinterpret_cast<const __half2*>(&bits[i]), scale);
    }
}

__device__ void code_pairs(unsigned q, __half2 (&out)[4]) {
    qpn_scale_code_pairs(q, __float2half2_rn(0x1p14F), out);
}

// Exact power-of-two normalization protects small BF16 operands from the
// FP16 subnormal range; the inverse is applied to each FP64 group scale.
__device__ void activation_pairs(const __nv_bfloat16* source,int offset,__half2 (&pairs)[4],__half2 (&low)[4]){
    __half sequential[8],residual[8];
    const uint4 raw=*reinterpret_cast<const uint4*>(source+offset);
    const auto* words=reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for(int i=0;i<8;++i){
        const float value=__bfloat162float(words[i])*256.F;
        sequential[i]=__float2half_rn(value);
        residual[i]=__float2half_rn(value-__half2float(sequential[i]));
    }
    const auto* r=reinterpret_cast<const unsigned*>(sequential);
    const unsigned packed[4]{__byte_perm(r[0],r[2],0x5410),__byte_perm(r[0],r[2],0x7632),
        __byte_perm(r[1],r[3],0x5410),__byte_perm(r[1],r[3],0x7632)};
#pragma unroll
    for(int i=0;i<4;++i)pairs[i]=*reinterpret_cast<const __half2*>(&packed[i]);
    const auto* lo=reinterpret_cast<const unsigned*>(residual);
    const unsigned low_bits[4]{__byte_perm(lo[0],lo[2],0x5410),__byte_perm(lo[0],lo[2],0x7632),
        __byte_perm(lo[1],lo[3],0x5410),__byte_perm(lo[1],lo[3],0x7632)};
#pragma unroll
    for(int i=0;i<4;++i)low[i]=*reinterpret_cast<const __half2*>(&low_bits[i]);
}

__device__ __forceinline__ void shared_activation_pairs(const __half* source,unsigned (&out)[8]){
#pragma unroll
    for(int pack=0;pack<2;++pack){
        const uint4 raw=*reinterpret_cast<const uint4*>(source+pack*8);
        out[pack*4]=__byte_perm(raw.x,raw.z,0x5410);
        out[pack*4+1]=__byte_perm(raw.x,raw.z,0x7632);
        out[pack*4+2]=__byte_perm(raw.y,raw.w,0x5410);
        out[pack*4+3]=__byte_perm(raw.y,raw.w,0x7632);
    }
}

// Prefill is a full matrix contraction over K, rather than a decode Split-K
// reduction. Four warps share a BK64 input tile and one decode of both weight
// parents for 32 or 64 routed tokens. Original codes/scales remain resident as stored.
// The K16 products, FP64 scale accumulation and unrounded SwiGLU are unchanged.
template<int I,int Rows>
__global__ __launch_bounds__(Rows*4,2) void prefill_swiglu_qpn(const __nv_bfloat16* input,const int* groups,
    const unsigned char* codes,const unsigned char* scales,const float* multipliers,double* hidden,const int* group_count){
    const int group_slot=blockIdx.y;
    if(group_slot>=*group_count)return;
    const auto* group=groups+group_slot*(Rows+2);
    const int count=group[0],expert=group[1],tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0);
    __shared__ __align__(16) __half activation[2][Rows][72];
    __shared__ __align__(16) unsigned weight_fragments[2][4][32][8];
    __shared__ float group_scales[2][4][32];
    __shared__ unsigned low_present;
    double accum[2][8]={};
    for(int first=0;first<2048;first+=64){
        if(tid==0)low_present=0;
        __syncthreads();
        unsigned residual=0;
        for(int pack=tid;pack<Rows*8;pack+=Rows*4){
            const int token=pack/8,col=(pack%8)*8;
            const auto* source=token<count?input+static_cast<std::int64_t>(group[token+2]/8)*2048+first+col:nullptr;
            const uint4 raw=source?__ldg(reinterpret_cast<const uint4*>(source)):make_uint4(0,0,0,0);
            const auto* values=reinterpret_cast<const __nv_bfloat16*>(&raw);
            __align__(16) __half high[8],low[8];
#pragma unroll
            for(int j=0;j<8;++j){
                const float value=__bfloat162float(values[j])*256.F;
                high[j]=__float2half_rn(value);low[j]=__float2half_rn(value-__half2float(high[j]));
                residual|=__half_as_ushort(low[j])&0x7fffU;
            }
            *reinterpret_cast<uint4*>(&activation[0][token][col])=*reinterpret_cast<const uint4*>(high);
            *reinterpret_cast<uint4*>(&activation[1][token][col])=*reinterpret_cast<const uint4*>(low);
        }
        if(residual)atomicOr(&low_present,residual);
        if(warp<4){
            const int g=warp,row=blockIdx.x*32+qp*8+r;
#pragma unroll
            for(int parent=0;parent<2;++parent){
                const auto at=detail::nvfp4_qpn_group<I,2048>(expert*2+parent,row,first/16+g);
                const uint2 raw=__ldg(reinterpret_cast<const uint2*>(codes+at*8));
                __half2 decoded[8];
                code_pairs(raw.x,*reinterpret_cast<__half2(*)[4]>(&decoded[0]));
                code_pairs(raw.y,*reinterpret_cast<__half2(*)[4]>(&decoded[4]));
                auto* destination=weight_fragments[parent][g][lane];
                *reinterpret_cast<uint4*>(destination)=*reinterpret_cast<const uint4*>(&decoded[0]);
                *reinterpret_cast<uint4*>(destination+4)=*reinterpret_cast<const uint4*>(&decoded[4]);
                group_scales[parent][g][lane]=qpn_scale(scales[at]);
            }
        }
        __syncthreads();
        const bool correction=low_present!=0;
#pragma unroll
        for(int group_k=0;group_k<4;++group_k){
            unsigned a[8],low[8]={};
            shared_activation_pairs(&activation[0][warp*8+r][group_k*16],a);
            if(correction)shared_activation_pairs(&activation[1][warp*8+r][group_k*16],low);
#pragma unroll
            for(int parent=0;parent<2;++parent){
                const auto* b=weight_fragments[parent][group_k][lane];
                float product[8]={},low_product[8]={};
#pragma unroll
                for(int j=0;j<4;++j)volta_mma_qp_n(product,a[j*2],a[j*2+1],b[j*2],b[j*2+1]);
                if(correction)for(int j=0;j<4;++j)volta_mma_qp_n(low_product,low[j*2],low[j*2+1],b[j*2],b[j*2+1]);
                const float scale=group_scales[parent][group_k][lane];
#pragma unroll
                for(int i=0;i<8;++i){
                    const int col=(i&1)|(((lane>>1)&1)<<1)|((i>>2)<<2);
                    const int owner=(lane&12)|(col&3)|((col&4)<<2);
                    const double factor=static_cast<double>(__shfl_sync(0xffffffffU,scale,owner))*0x1p-8;
                    accum[parent][i]+=(static_cast<double>(product[i])+static_cast<double>(low_product[i]))*factor;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int i=0;i<8;++i){
        const int token=warp*8+((i&2)|((lane&16)?4:0)|(lane&1));
        if(token>=count)continue;
        const int col=qp*8+(i&1)+(((lane>>1)&1)<<1)+((i>>2)<<2);
        const double gate=accum[0][i]*multipliers[expert*2],up=accum[1][i]*multipliers[expert*2+1];
        hidden[static_cast<std::int64_t>(group[token+2])*I+blockIdx.x*32+col]=(gate/(1.+exp(-gate)))*up;
    }
}

template<int I,int Split>
__global__ __launch_bounds__(Split*32) void grouped_swiglu_qpn(const __nv_bfloat16* input,const int* groups,
    const unsigned char* codes,const unsigned char* scales,const float* multipliers,double* hidden){
    const int group_slot=blockIdx.y;
    constexpr int MaxTokens=6;
    constexpr int stride=MaxTokens+2;
    const int count=groups[group_slot*stride];
    if(!count)return;
    const int expert=groups[group_slot*stride+1];
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,qp=(lane>>2)&3;
    const int r=(lane&3)+((lane&16)?4:0),row=blockIdx.x*32+qp*8+r;
    const int activation_slot=r<count?groups[group_slot*stride+2+r]:-1;
    const auto* x=activation_slot>=0?input+(activation_slot/8)*2048:nullptr;
    double accum[2][8]={};
    for(int chunk=warp*(32/Split);chunk<(warp+1)*(32/Split);++chunk){
        uint2 raw[2][4];unsigned scale_words[2][4];
#pragma unroll
        for(int parent=0;parent<2;++parent){
            for(int g=0;g<4;++g){
                const auto at=detail::nvfp4_qpn_group<I,2048>(expert*2+parent,row,chunk*4+g);
                raw[parent][g]=__ldg(reinterpret_cast<const uint2*>(codes+at*8));
                scale_words[parent][g]=scales[at];
            }
        }
#pragma unroll
        for(int g=0;g<4;++g){
            __half2 a[8],lo[8];
            if(x){activation_pairs(x,chunk*64+g*16,*reinterpret_cast<__half2(*)[4]>(&a[0]),*reinterpret_cast<__half2(*)[4]>(&lo[0]));
                  activation_pairs(x,chunk*64+g*16+8,*reinterpret_cast<__half2(*)[4]>(&a[4]),*reinterpret_cast<__half2(*)[4]>(&lo[4]));}
            else for(int i=0;i<8;++i){a[i]=__float2half2_rn(0);lo[i]=__float2half2_rn(0);}
            const auto* aa=reinterpret_cast<const unsigned*>(a);
            const auto* al=reinterpret_cast<const unsigned*>(lo);
            unsigned residual=0;for(int i=0;i<8;++i)residual|=al[i];
            const bool correction=__any_sync(0xffffffffU,(residual&0x7fff7fffU)!=0);
#pragma unroll
            for(int parent=0;parent<2;++parent){
                const auto* words=reinterpret_cast<const unsigned*>(&raw[parent][0]);
                const float scale=qpn_scale(scale_words[parent][g]);
                __half2 b[8];
                code_pairs(words[g*2],*reinterpret_cast<__half2(*)[4]>(&b[0]));
                code_pairs(words[g*2+1],*reinterpret_cast<__half2(*)[4]>(&b[4]));
                const auto* bb=reinterpret_cast<const unsigned*>(b);
                float part[8]={},low_part[8]={};
#pragma unroll
                for(int i=0;i<4;++i)volta_mma_qp_n(part,aa[i*2],aa[i*2+1],bb[i*2],bb[i*2+1]);
                if(correction)for(int i=0;i<4;++i)volta_mma_qp_n(low_part,al[i*2],al[i*2+1],bb[i*2],bb[i*2+1]);
#pragma unroll
                for(int i=0;i<8;++i){
                    const int token=(i&2)|((lane&16)?4:0)|(lane&1);
                    const int col=(i&1)|(((lane>>1)&1)<<1)|((i>>2)<<2);
                    const int owner=(lane&12)|(col&3)|((col&4)<<2);
                    const double group_scale=static_cast<double>(__shfl_sync(0xffffffffU,scale,owner))*0x1p-8;
                    if(token<count)accum[parent][i]+=(static_cast<double>(part[i])+static_cast<double>(low_part[i]))*group_scale;
                }
            }
        }
    }
    __shared__ double partial[2][Split][MaxTokens*32];
#pragma unroll
    for(int parent=0;parent<2;++parent)for(int i=0;i<8;++i){
        const int token=(i&2)|((lane&16)?4:0)|(lane&1);
        const int col=(i&1)|(((lane>>1)&1)<<1)|((i>>2)<<2);
        if(token<MaxTokens)partial[parent][warp][token*32+qp*8+col]=accum[parent][i];
    }
    __syncthreads();
    for(int index=threadIdx.x;index<MaxTokens*32;index+=Split*32){
        const int token=index/32,col=index%32;
        if(token>=count)continue;
        double gate=0,up=0;
#pragma unroll
        for(int split=0;split<Split;++split){gate+=partial[0][split][index];up+=partial[1][split][index];}
        const double g=static_cast<double>(gate)*multipliers[expert*2];
        const double u=static_cast<double>(up)*multipliers[expert*2+1];
        const int slot=groups[group_slot*stride+2+token];
        hidden[slot*I+blockIdx.x*32+col]=(g/(1.+exp(-g)))*u;
    }
}
}
} // namespace ninfer::ops
