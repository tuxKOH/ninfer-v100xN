#include "ops/linear/bf16/bf16_launch.h"
#include "core/device.h"
#include "ops/linear/bf16/bf16_layout.cuh"
#include "ops/common/volta_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <math_constants.h>
#include <stdexcept>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {
// Caller-owned high instruction images are prepared once for each
// represented row. K16 Tensor Core products retain FP64 combination, with
// explicit bounds for operand loss and FP32 MMA reduction. Ambiguous BF16
// outputs recompute the original dot; weights keep their original resident image.
template<QuantLayout Layout>
__global__ void operand_norms(const __nv_bfloat16* source,__half* high_image,
    float* norms,int k){
    const int row=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid/32;
    double norm2=0,error2=0;
    for(int col=tid;col<k;col+=128){
        const auto at=bf16_weight_offset<Layout>(row,col,k);
        const double value=__bfloat162float(source[at]);
        const float scaled=static_cast<float>(value)*256.F;
        const auto upper=__float2half_rn(scaled);
        high_image[at]=upper;
        const float hi=__half2float(upper);
        if(!isfinite(hi)){norm2=CUDART_INF;error2=CUDART_INF;continue;}
        const double maximum=fmax(fabs(value),fabs(static_cast<double>(hi))*0x1p-8);
        const double error=fabs(value-static_cast<double>(hi)*0x1p-8)+
            (fabsf(hi)<0x1p-14F?fabs(static_cast<double>(hi)):0.)*0x1p-8;
        norm2+=maximum*maximum;error2+=error*error;
    }
    for(int delta=16;delta;delta/=2){norm2+=__shfl_down_sync(0xffffffffU,norm2,delta);error2+=__shfl_down_sync(0xffffffffU,error2,delta);}
    __shared__ double partial[2][4];
    if(lane==0){partial[0][warp]=norm2;partial[1][warp]=error2;}
    __syncthreads();
    if(warp==0){
        norm2=lane<4?partial[0][lane]:0.;error2=lane<4?partial[1][lane]:0.;
        for(int delta=16;delta;delta/=2){norm2+=__shfl_down_sync(0xffffffffU,norm2,delta);error2+=__shfl_down_sync(0xffffffffU,error2,delta);}
        if(lane==0){
            norms[row*2]=nextafterf(static_cast<float>(sqrt(norm2)*(1.+0x1p-30)),CUDART_INF_F);
            norms[row*2+1]=nextafterf(static_cast<float>(sqrt(error2)*(1.+0x1p-30)),CUDART_INF_F);
        }
    }
}
__device__ __forceinline__ void load_fragment(const __half* source,unsigned (&values)[8]){
    const uint4 first=*reinterpret_cast<const uint4*>(source);
    const uint4 second=*reinterpret_cast<const uint4*>(source+8);
    values[0]=first.x;values[1]=first.y;values[2]=first.z;values[3]=first.w;
    values[4]=second.x;values[5]=second.y;values[6]=second.z;values[7]=second.w;
}

template<int Tile,QuantLayout Layout>
__global__ __launch_bounds__(Tile*4,2) void bf16_prefill(
    const __nv_bfloat16* input,const __nv_bfloat16* weight,
    const __half* x_image,const __half* w_image,
    __nv_bfloat16* output,
    const float* x_norms,const float* w_norms,int n,int k,int tokens){
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,qp=(lane>>2)&3;
    const int wm=Tile==32?warp:warp/2,wn=Tile==32?0:warp%2,r=(lane&3)+((lane&16)?4:0);
    __shared__ __align__(16) __half activations[Tile][72],weights[Tile][72];
    __shared__ int fallback_count;
    __shared__ unsigned short fallback[Tile*Tile];
    if(threadIdx.x==0)fallback_count=0;
    __syncthreads();
    double sums[Tile/32][8]={};
    for(int first=0;first<k;first+=64){
        for(int pack=threadIdx.x;pack<Tile*16;pack+=Tile*4){
            const bool is_weight=pack>=Tile*8;
            const int local=pack%(Tile*8),row=local/8,col=(local%8)*8;
            const int global=(is_weight?blockIdx.x:blockIdx.y)*Tile+row;
            const auto* source=is_weight?w_image:x_image;
            const bool valid=global<(is_weight?n:tokens);
            const auto offset=is_weight?bf16_weight_offset<Layout>(global,first+col,k):
                static_cast<std::int64_t>(global)*k+first+col;
            const uint4 raw=valid?__ldg(reinterpret_cast<const uint4*>(source+offset)):make_uint4(0,0,0,0);
            auto* destination=is_weight?&weights[row][col]:&activations[row][col];
            *reinterpret_cast<uint4*>(destination)=raw;
        }
        __syncthreads();
#pragma unroll
        for(int group=0;group<4;++group){
            unsigned b[8];
            load_fragment(&weights[wn*32+qp*8+r][group*16],b);
#pragma unroll
            for(int mt=0;mt<Tile/32;++mt){
                unsigned a[8];
                load_fragment(&activations[wm*(Tile/4)+mt*8+r][group*16],a);
                float product[8]={};
#pragma unroll
                for(int step=0;step<4;++step)
                    volta_mma_qp_n(product,a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
#pragma unroll
                for(int i=0;i<8;++i)sums[mt][i]+=static_cast<double>(product[i])*0x1p-16;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int mt=0;mt<Tile/32;++mt){
#pragma unroll
        for(int i=0;i<8;++i){
            const int row=wm*(Tile/4)+mt*8+(i&2)+((lane&16)?4:0)+(lane&1);
            const int col=wn*32+qp*8+(i&1)+(((lane>>1)&1)<<1)+((i>>2)<<2);
            const int token=blockIdx.y*Tile+row,out_row=blockIdx.x*Tile+col;
            if(token>=tokens || out_row>=n)continue;
            const double value=sums[mt][i],xn=x_norms[token*2],xe=x_norms[token*2+1],
                norm=w_norms[out_row*2],we=w_norms[out_row*2+1];
            const double error=xe*norm+we*xn+xe*we+(xn+xe)*(norm+we)*0x1p-19;
            const auto lower=__float2bfloat16_rn(static_cast<float>(value-error));
            const auto upper=__float2bfloat16_rn(static_cast<float>(value+error));
            output[static_cast<std::int64_t>(token)*n+out_row]=__float2bfloat16_rn(static_cast<float>(value));
            if(!isfinite(error) || !isfinite(value) || __bfloat16_as_ushort(lower)!=__bfloat16_as_ushort(upper)){
                const int slot=atomicAdd(&fallback_count,1);fallback[slot]=row*Tile+col;
            }
        }
    }
    __syncthreads();
    for(int item=warp;item<fallback_count;item+=Tile/8){
        const int index=fallback[item],token=blockIdx.y*Tile+index/Tile,out_row=blockIdx.x*Tile+index%Tile;
        double sum=0;
        for(int j=lane;j<k;j+=32)sum+=static_cast<double>(__bfloat162float(input[static_cast<std::int64_t>(token)*k+j]))*
            static_cast<double>(__bfloat162float(weight[bf16_weight_offset<Layout>(out_row,j,k)]));
        for(int delta=16;delta;delta/=2)sum+=__shfl_down_sync(0xffffffffU,sum,delta);
        if(lane==0)output[static_cast<std::int64_t>(token)*n+out_row]=__float2bfloat16_rn(static_cast<float>(sum));
    }
}
}
void launch_bf16_prefill_sm70(const Tensor& input,const Weight& weight,Tensor& output,
                            WorkspaceArena* workspace,cudaStream_t stream){
    if(!workspace)throw std::invalid_argument("BF16 bounded prefill requires caller-owned workspace");
    const auto storage=[&]<QuantLayout Layout>(){
    auto scope=workspace->scope();
    auto x_norms=workspace->alloc(DType::FP32,{2,input.ne[1]});
    auto w_norms=workspace->alloc(DType::FP32,{2,weight.n});
    auto x_image=workspace->alloc(DType::FP16,{weight.k,input.ne[1]});
    auto w_image=workspace->alloc(DType::FP16,{weight.k,weight.n});
    operand_norms<QuantLayout::Contiguous><<<input.ne[1],128,0,stream>>>(static_cast<const __nv_bfloat16*>(input.data),
        static_cast<__half*>(x_image.data),
        static_cast<float*>(x_norms.data),weight.k);
    operand_norms<Layout><<<weight.n,128,0,stream>>>(static_cast<const __nv_bfloat16*>(weight.qdata),
        static_cast<__half*>(w_image.data),
        static_cast<float*>(w_norms.data),weight.k);
    const auto contract=[&]<int Tile>(){
        bf16_prefill<Tile,Layout><<<dim3((weight.n+Tile-1)/Tile,(input.ne[1]+Tile-1)/Tile),Tile*4,0,stream>>>(
        static_cast<const __nv_bfloat16*>(input.data),static_cast<const __nv_bfloat16*>(weight.qdata),
        static_cast<const __half*>(x_image.data),static_cast<const __half*>(w_image.data),
        static_cast<__nv_bfloat16*>(output.data),static_cast<const float*>(x_norms.data),
        static_cast<const float*>(w_norms.data),weight.n,weight.k,input.ne[1]);
    };
    // Small output grids need more independent CTAs, particularly HC's
    // 256x8192 contraction over rank-owned token rows.
    if(weight.n<=256)contract.template operator()<32>();
    else contract.template operator()<64>();
    };
    if(weight.layout==QuantLayout::Bf16HcUp16)storage.template operator()<QuantLayout::Bf16HcUp16>();
    else storage.template operator()<QuantLayout::Contiguous>();
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
