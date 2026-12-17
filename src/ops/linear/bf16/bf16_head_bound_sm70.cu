#include "ninfer/ops/bf16_head_bound.h"
#include "core/device.h"
#include "ops/common/volta_mma.cuh"
#include "ops/common/a16_instruction.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <initializer_list>

namespace ninfer::ops {
namespace {
constexpr int hidden=2048,group_width=32,groups=hidden/group_width,rows=62080,tiles=rows/32;

struct ActivationGroup {float scale,norm,rounding;};
struct Partial {float score,radius;};
struct Candidate {float score;int row;};

__device__ Candidate maximum(Candidate left,Candidate right) {
    return right.score>left.score || (right.score==left.score && right.row<left.row)?right:left;
}

template<bool Factor=false>
__global__ void prepare_activation(const __half* input,__half* image,ActivationGroup* metadata,unsigned* queue_count) {
    const int group=blockIdx.x,token=blockIdx.y,lane=threadIdx.x;
    if(queue_count && token==0 && group==0 && lane==0)*queue_count=0;
    const int at=token*hidden+group*group_width+lane;
    const float value=__half2float(input[at]);
    const bool valid=__all_sync(0xffffffffU,isfinite(value));
    float largest=valid?fabsf(value):0.F;
    for(int step=16;step;step>>=1)
        largest=fmaxf(largest,__shfl_xor_sync(0xffffffffU,largest,step));
    const auto represented=__float2half_rn(fmaxf(largest/127.F,0x1p-24F));
    const float scale=__half2float(represented);
    const int code=valid?max(-127,min(127,__float2int_rn(value/scale))):0;
    const int permuted=(lane&~7)+((lane&3)<<1)+((lane>>2)&1);
    image[at-lane+permuted]=__int2half_rn(code);
    const double x=valid?static_cast<double>(value):0.;
    const double error=x-static_cast<double>(code)*scale;
    double square=x*x,delta=error*error;
    for(int step=16;step;step>>=1){
        square+=__shfl_down_sync(0xffffffffU,square,step);
        delta+=__shfl_down_sync(0xffffffffU,delta,step);
    }
    if(lane==0){
        const float xnorm=__double2float_ru(sqrt(square)*0x1.000000000001p0);
        const float error=__double2float_ru(sqrt(delta)*0x1.000000000001p0);
        auto& group_info=metadata[token*(groups+1)+group];
        if constexpr(Factor){
            // One factor multiplies the stored residual norm. The other
            // multiplies the stored scale and includes the bounded code norm.
            // Bound the restored integer contraction by the operand norms,
            // with headroom for its two round-to-nearest multiplications.
            const float original=__fmul_ru(0x1p-17F,xnorm);
            const float approximate=__fmul_ru(0x1.000010p-16F,__fadd_ru(xnorm,error));
            group_info={valid?scale:-1.F,__fadd_ru(xnorm,original),
                        __fmul_ru(40.F,__fadd_ru(error,__fadd_ru(original,approximate)))};
        }else group_info={valid?scale:-1.F,xnorm,error};
    }
}

__global__ void combine_input_factors(ActivationGroup* metadata){
    const int token=blockIdx.x,lane=threadIdx.x;
    double square=0.,delta=0.;bool valid=true;
    for(int group=lane;group<groups;group+=32){
        const auto x=metadata[token*(groups+1)+group];
        square+=static_cast<double>(x.norm)*x.norm;
        delta+=static_cast<double>(x.rounding)*x.rounding;
        valid&=x.scale>=0.F;
    }
    const bool all_valid=__all_sync(0xffffffffU,valid);
    for(int step=16;step;step>>=1){square+=__shfl_down_sync(0xffffffffU,square,step);delta+=__shfl_down_sync(0xffffffffU,delta,step);}
    if(lane==0){auto& global=metadata[token*(groups+1)+groups];global.scale=all_valid?1.F:-1.F;
        global.norm=__double2float_ru(sqrt(square)*0x1.000000000001p0);
        global.rounding=__double2float_ru(sqrt(delta)*0x1.000000000001p0);}
}

__device__ __forceinline__ void decode16(uint2 packed,unsigned (&pairs)[8]) {
    const unsigned two[2]{packed.x,packed.y};
    constexpr unsigned mask=0x0f0f0f0fU;
    const auto bias=__half2half2(__ushort_as_half(0x6408));
#pragma unroll
    for(int word=0;word<2;++word) {
        const unsigned codes=two[word];
        const unsigned pair01=__byte_perm(codes,codes>>4,0x5140)&mask;
        const unsigned pair23=__byte_perm(codes,codes>>4,0x7362)&mask;
        const unsigned all[4]{
            __byte_perm(pair01,0x64646464U,0x4140),
            __byte_perm(pair01,0x64646464U,0x4342),
            __byte_perm(pair23,0x64646464U,0x4140),
            __byte_perm(pair23,0x64646464U,0x4342)};
#pragma unroll
        for(int i=0;i<4;++i) {
            const auto pair=__hsub2(*reinterpret_cast<const __half2*>(&all[i]),bias);
            pairs[word*4+i]=*reinterpret_cast<const unsigned*>(&pair);
        }
    }
}

template<int T,int Warps,bool Factor=false>
__global__ __launch_bounds__(Warps*32,2) void compressed_head(const __half* operands,
    const ActivationGroup* input,const uint2* codes,const __half2* scales,
    float* upper,Candidate* tile_winners,const float2* row_norms=nullptr) {
    constexpr int portion=groups/Warps;
    const int tile=blockIdx.x,lane=threadIdx.x%32,warp=threadIdx.x/32;
    const int qp=(lane>>2)&3;
    const int row_fragment=(lane&3)+((lane&16)?4:0);
    const auto* source=codes+tile*(hidden/16)*32+lane;
    __shared__ Partial partial[Warps][T][32];
    Partial totals[8]{};
    for(int step=0;step<portion;++step){
        const int group=warp*portion+step;
        float dot[8]{};
#pragma unroll
        for(int part=0;part<2;++part) {
            const int k16=group*2+part;
            unsigned a[8]{},w[8];
            if(row_fragment<T)detail::volta_instruction_load16(operands+row_fragment*hidden+k16*16,a);
            decode16(__ldg(source+k16*32),w);
#pragma unroll
            for(int i=0;i<4;++i)
                volta_mma_qp_n(dot,a[2*i],a[2*i+1],w[2*i],w[2*i+1]);
        }
        __half2 weight[4];
#pragma unroll
        for(int n=0;n<4;++n){
            const int column=qp*8+(((lane>>1)&1)<<1)+(n&1)+((n>>1)*4);
            weight[n]=__ldg(scales+(tile*groups+group)*32+column);
        }
#pragma unroll
        for(int j=0;j<8;++j){
            const int token=(j&2)+((lane&16)?4:0)+(lane&1);
            if(token<T){
                const auto x=input[token*(groups+1)+group];
                const auto w=weight[(j&1)|((j&4)>>1)];
                const float scale=__half2float(__low2half(w));
                const float error=__half2float(__high2half(w));
                // The MMA products are small exact integers. Only the
                // restoration of the scale and the FP32 joins can round.
                const float product=__fmul_rn(__fmul_rn(x.scale,scale),dot[j]);
                if constexpr(Factor){
                    totals[j].score=__fadd_rn(totals[j].score,product);
                }else{
                    const float wq_norm=__fmul_ru(scale,40.F);
                    const float represented_norm=__fadd_ru(wq_norm,error);
                    const float quant=__fadd_ru(__fmul_ru(error,x.norm),__fmul_ru(wq_norm,x.rounding));
                    const float original_error=__fmul_ru(0x1p-17F,__fmul_ru(represented_norm,x.norm));
                    const float approximate_error=__fmul_ru(0x1p-16F,fabsf(product));
                    const float uncertainty=__fadd_ru(quant,__fadd_ru(original_error,approximate_error));
                    totals[j].score=__fadd_rn(totals[j].score,product);
                    totals[j].radius=__fadd_ru(totals[j].radius,x.scale<0.F?CUDART_INF_F:uncertainty);
                }
            }
        }
    }
#pragma unroll
    for(int j=0;j<8;++j){
        const int token=(j&2)+((lane&16)?4:0)+(lane&1);
        const int column=qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(token<T)partial[warp][token][column]=totals[j];
    }
    __syncthreads();
    for(int at=threadIdx.x;at<T*32;at+=Warps*32){
        const int token=at/32,column=at%32;
        float dot=0.F,uncertainty=0.F;
#pragma unroll
        for(int k=0;k<Warps;++k){
            dot=__fadd_rn(dot,partial[k][token][column].score);
            uncertainty=__fadd_ru(uncertainty,partial[k][token][column].radius);
        }
        const int row=tile*32+column;
        if constexpr(Factor){
            const auto global=input[token*(groups+1)+groups];
            const auto bank=__ldg(row_norms+row);
            uncertainty=__fmul_ru(0x1.0004p0F,__fmaf_ru(bank.x,global.norm,__fmul_ru(bank.y,global.rounding)));
            if(global.scale<0.F)uncertainty=CUDART_INF_F;
        }
        const float bound=__fadd_ru(dot,uncertainty);
        upper[token*rows+row]=isfinite(bound)?__bfloat162float(__float2bfloat16_rn(bound)):CUDART_INF_F;
        Candidate best{isfinite(dot)?dot:-CUDART_INF_F,row};
        for(int delta=16;delta;delta>>=1)
            best=maximum(best,{__shfl_down_sync(0xffffffffU,best.score,delta),__shfl_down_sync(0xffffffffU,best.row,delta)});
        if(lane==0)tile_winners[token*tiles+tile]=best;
    }
}

__device__ float repair(const __half* input,const __nv_bfloat16* weights) {
    double sum=0.;
    for(int k=0;k<hidden;++k)
        sum+=static_cast<double>(__half2float(input[k]))*__bfloat162float(weights[k]);
    return __bfloat162float(__double2bfloat16(sum));
}

__global__ void exact_seed(const __half* input,const __nv_bfloat16* weights,
    const Candidate* coarse,float* threshold,int* threshold_ids) {
    const int token=blockIdx.x,lane=threadIdx.x%32,warp=threadIdx.x/32;
    Candidate best{-CUDART_INF_F,rows};
    for(int index=threadIdx.x;index<tiles;index+=blockDim.x)
        best=maximum(best,coarse[token*tiles+index]);
    for(int delta=16;delta;delta>>=1)
        best=maximum(best,{__shfl_down_sync(0xffffffffU,best.score,delta),__shfl_down_sync(0xffffffffU,best.row,delta)});
    __shared__ Candidate seeds[8];
    if(lane==0)seeds[warp]=best;
    __syncthreads();
    if(warp!=0)return;
    best=lane<8?seeds[lane]:Candidate{-CUDART_INF_F,rows};
    for(int delta=16;delta;delta>>=1)
        best=maximum(best,{__shfl_down_sync(0xffffffffU,best.score,delta),__shfl_down_sync(0xffffffffU,best.row,delta)});
    const int row=__shfl_sync(0xffffffffU,best.row,0);
    if(row>=rows){
        if(lane==0){
            threshold[token]=-CUDART_INF_F;
            if(threshold_ids)threshold_ids[token]=__float_as_int(-CUDART_INF_F);
        }
        return;
    }
    float sum=0.F;
    const auto* w=weights+row*hidden;
    const auto* x=input+token*hidden;
    for(int column=lane*4;column<hidden;column+=128){
        const auto wp=__ldg(reinterpret_cast<const uint2*>(w+column));
        const auto xp=__ldg(reinterpret_cast<const uint2*>(x+column));
#pragma unroll
        for(int i=0;i<4;++i)
            sum=__fmaf_rn(__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&wp)[i]),
                          __half2float(reinterpret_cast<const __half*>(&xp)[i]),sum);
    }
    for(int delta=16;delta;delta>>=1)sum+=__shfl_down_sync(0xffffffffU,sum,delta);
    if(lane==0){
        const float value=isfinite(sum)?__bfloat162float(__float2bfloat16_rn(sum)):repair(x,w);
        const float observed=isfinite(value)?value:-CUDART_INF_F;
        threshold[token]=observed;
        if(threshold_ids)threshold_ids[token]=__float_as_int(observed);
    }
}

template<int T>
__global__ __launch_bounds__(128,4) void complete_exact(const __half* input,
    const __nv_bfloat16* weights,const float* upper,const float* threshold,__nv_bfloat16* output) {
    const int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    bool selected[T];
    unsigned any=0;
#pragma unroll
    for(int token=0;token<T;++token){
        selected[token]=upper[token*rows+row]>=threshold[token];
        any|=selected[token]?1U:0U;
    }
    float sum[T]{};
    const auto* w=weights+row*hidden;
    if(any){
        for(int column=lane*4;column<hidden;column+=128){
            const uint2 wp=__ldg(reinterpret_cast<const uint2*>(w+column));
            const auto* weight=reinterpret_cast<const __nv_bfloat16*>(&wp);
#pragma unroll
            for(int token=0;token<T;++token)if(selected[token]){
                const uint2 xp=__ldg(reinterpret_cast<const uint2*>(input+token*hidden+column));
                const auto* x=reinterpret_cast<const __half*>(&xp);
#pragma unroll
                for(int i=0;i<4;++i)
                    sum[token]=__fmaf_rn(__bfloat162float(weight[i]),__half2float(x[i]),sum[token]);
            }
        }
    }
#pragma unroll
    for(int token=0;token<T;++token){
        if(selected[token]){
            for(int delta=16;delta;delta>>=1)
                sum[token]+=__shfl_down_sync(0xffffffffU,sum[token],delta);
            if(lane==0)output[token*rows+row]=isfinite(sum[token])?__float2bfloat16_rn(sum[token]):
                __float2bfloat16_rn(repair(input+token*hidden,w));
        }else if(lane==0){
            output[token*rows+row]=__float2bfloat16_rn(-CUDART_INF_F);
        }
    }
}
template<int T>
__global__ void select_active_rows(const float* bound,const float* threshold,
    __nv_bfloat16* output,unsigned* candidates,unsigned* count) {
    const int row=blockIdx.x*256+threadIdx.x,lane=threadIdx.x%32,warp=threadIdx.x/32;
    unsigned mask=0;
    if(row<rows){
#pragma unroll
        for(int token=0;token<T;++token){
            if(bound[token*rows+row]>=threshold[token])mask|=1U<<token;
            else output[token*rows+row]=__float2bfloat16_rn(-CUDART_INF_F);
        }
    }
    const unsigned active=__ballot_sync(0xffffffffU,mask!=0);
    __shared__ unsigned lengths[8],offsets[8],first;
    if(lane==0)lengths[warp]=__popc(active);
    __syncthreads();
    if(threadIdx.x==0){
        unsigned sum=0;
#pragma unroll
        for(int i=0;i<8;++i){offsets[i]=sum;sum+=lengths[i];}
        first=sum?atomicAdd(count,sum):0;
    }
    __syncthreads();
    if(mask)
        candidates[first+offsets[warp]+__popc(active&((1U<<lane)-1U))]=static_cast<unsigned>(row)|(mask<<17);
}

template<int T,int Warps>
__global__ __launch_bounds__(Warps*32,4) void complete_active_rows(const __half* input,
    const __nv_bfloat16* weights,const unsigned* candidates,const unsigned* count,__nv_bfloat16* output) {
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const unsigned total=__ldg(count);
    for(unsigned index=blockIdx.x*Warps+warp;index<total;index+=gridDim.x*Warps){
        const auto entry=__ldg(candidates+index);
        const int row=entry&0x1ffff;
        const unsigned mask=entry>>17;
        float sum[T]{};
        const auto* w=weights+row*hidden;
        for(int column=lane*4;column<hidden;column+=128){
            const uint2 wp=__ldg(reinterpret_cast<const uint2*>(w+column));
            const auto* weight=reinterpret_cast<const __nv_bfloat16*>(&wp);
#pragma unroll
            for(int token=0;token<T;++token)if(mask&(1U<<token)){
                const uint2 xp=__ldg(reinterpret_cast<const uint2*>(input+token*hidden+column));
                const auto* x=reinterpret_cast<const __half*>(&xp);
#pragma unroll
                for(int i=0;i<4;++i)
                    sum[token]=__fmaf_rn(__bfloat162float(weight[i]),__half2float(x[i]),sum[token]);
            }
        }
#pragma unroll
        for(int token=0;token<T;++token)if(mask&(1U<<token)){
            for(int delta=16;delta;delta>>=1)
                sum[token]+=__shfl_down_sync(0xffffffffU,sum[token],delta);
            if(lane==0)output[token*rows+row]=isfinite(sum[token])?__float2bfloat16_rn(sum[token]):
                __float2bfloat16_rn(repair(input+token*hidden,w));
        }
    }
}
}

static void publish_seed(const void* input,int tokens,const void* original,const void* compressed,
    const void* scales,void* activation,void* metadata,float* upper,void* winners,
    float* threshold,int* threshold_ids,unsigned* queue,bool factor,const void* row_norms,cudaStream_t stream) {
    const auto* x=static_cast<const __half*>(input);
    const auto* weight=static_cast<const __nv_bfloat16*>(original);
    auto* operands=static_cast<__half*>(activation);
    auto* groups_image=static_cast<ActivationGroup*>(metadata);
    auto* seed=static_cast<Candidate*>(winners);
    const auto* codes=static_cast<const uint2*>(compressed);
    const auto* factors=static_cast<const __half2*>(scales);
    if(factor)prepare_activation<true><<<dim3(groups,tokens),32,0,stream>>>(x,operands,groups_image,queue+rows);
    else prepare_activation<false><<<dim3(groups,tokens),32,0,stream>>>(x,operands,groups_image,queue+rows);
    if(factor)combine_input_factors<<<tokens,32,0,stream>>>(groups_image);
    const auto issue=[&]<int T>() {
        if(factor)compressed_head<T,4,true><<<tiles,128,0,stream>>>(operands,groups_image,codes,factors,upper,seed,static_cast<const float2*>(row_norms));
        else compressed_head<T,4><<<tiles,128,0,stream>>>(operands,groups_image,codes,factors,upper,seed,static_cast<const float2*>(row_norms));
    };
    switch(tokens){
        case 1:issue.template operator()<1>();break;
        case 2:issue.template operator()<2>();break;
        case 3:issue.template operator()<3>();break;
        case 4:issue.template operator()<4>();break;
        case 5:issue.template operator()<5>();break;
        case 6:issue.template operator()<6>();break;
        case 7:issue.template operator()<7>();break;
        case 8:issue.template operator()<8>();break;
    }
    exact_seed<<<tokens,256,0,stream>>>(x,weight,seed,threshold,threshold_ids);
    CUDA_CHECK(cudaGetLastError());
}

static void complete_head(const void* input,int tokens,const void* original,const float* upper,
    const float* threshold,unsigned* queue,void* output,cudaStream_t stream) {
    const auto* x=static_cast<const __half*>(input);
    const auto* weight=static_cast<const __nv_bfloat16*>(original);
    auto* logits=static_cast<__nv_bfloat16*>(output);
    const auto issue=[&]<int T>(){
        select_active_rows<T><<<(rows+255)/256,256,0,stream>>>(upper,threshold,logits,queue,queue+rows);
        complete_active_rows<T,4><<<160,128,0,stream>>>(x,weight,queue,queue+rows,logits);
    };
    switch(tokens){
        case 1:issue.template operator()<1>();break;
        case 2:issue.template operator()<2>();break;
        case 3:issue.template operator()<3>();break;
        case 4:issue.template operator()<4>();break;
        case 5:issue.template operator()<5>();break;
        case 6:issue.template operator()<6>();break;
        case 7:issue.template operator()<7>();break;
        case 8:issue.template operator()<8>();break;
    }
    CUDA_CHECK(cudaGetLastError());
}
namespace {
bool shape(const Tensor& t,DType type,std::initializer_list<int> dims){
    if(!t.data || t.dtype!=type || !t.is_contiguous())return false;
    int axis=0;for(int n:dims)if(t.ne[axis++]!=n)return false;
    while(axis<4)if(t.ne[axis++]!=1)return false;
    return true;
}
void check(const Tensor& input,const Weight& weight){
    if(input.ne[1]<1 || input.ne[1]>8 || !shape(input,DType::FP16,{2048,int(input.ne[1])}) ||
       weight.qtype!=QType::BF16_CTRL || weight.n!=62080 || weight.k!=2048 || !weight.qdata)
        throw std::invalid_argument("BF16 bound head requires FP16 K2048/T1..8 and original BF16 N62080");
}
}
void bf16_head_bound_publish(const Tensor& input,const Weight& original,
    const Tensor& codes,const Tensor& factors,const Tensor& row_norms,
    Tensor& activation,Tensor& metadata,Tensor& upper,Tensor& tile_winners,
    Tensor& seed_values,Tensor& seed_bits,Tensor& queue,cudaStream_t stream){
    check(input,original);const int t=input.ne[1];
    if(!shape(codes,DType::U8,{8,32,128,1940}) || !shape(factors,DType::FP16,{2,32,64,1940}) ||
       !shape(row_norms,DType::FP32,{2,62080}) || !shape(activation,DType::FP16,{2048,t}) ||
       !shape(metadata,DType::FP32,{3,65,t}) || !shape(upper,DType::FP32,{62080,t}) ||
       !shape(tile_winners,DType::I32,{2,1940,t}) || !shape(seed_values,DType::FP32,{1,t}) ||
       !shape(seed_bits,DType::I32,{1,t}) || !shape(queue,DType::I32,{62081}))
        throw std::invalid_argument("BF16 bound head index/scratch shape differs");
    publish_seed(input.data,t,original.qdata,codes.data,factors.data,activation.data,metadata.data,
        static_cast<float*>(upper.data),tile_winners.data,static_cast<float*>(seed_values.data),
        static_cast<int*>(seed_bits.data),static_cast<unsigned*>(queue.data),true,row_norms.data,stream);
}
void bf16_head_bound_complete(const Tensor& input,const Weight& original,const Tensor& upper,
    const Tensor& threshold_bits,Tensor& queue,Tensor& logits,cudaStream_t stream){
    check(input,original);const int t=input.ne[1];
    if(!shape(upper,DType::FP32,{62080,t}) || !shape(threshold_bits,DType::I32,{t}) ||
       !shape(queue,DType::I32,{62081}) || !shape(logits,DType::BF16,{62080,t}))
        throw std::invalid_argument("BF16 bound head completion shape differs");
    complete_head(input.data,t,original.qdata,static_cast<const float*>(upper.data),
        static_cast<const float*>(threshold_bits.data),static_cast<unsigned*>(queue.data),logits.data,stream);
}

}
