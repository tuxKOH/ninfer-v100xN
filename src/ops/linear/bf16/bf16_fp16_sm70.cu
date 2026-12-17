#include "ops/linear/bf16/bf16_launch.h"
#include "core/device.h"
#include "ops/linear/bf16/bf16_layout.cuh"
#include "ops/common/a16_instruction.cuh"
#include "ops/common/volta_mma.cuh"

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
template<class Output>__device__ Output rounded(float value);
template<>__device__ __half rounded<__half>(float value){return __float2half_rn(value);}
template<>__device__ __nv_bfloat16 rounded<__nv_bfloat16>(float value){return __float2bfloat16_rn(value);}
template<class Output>__device__ Output rounded(double value);
template<>__device__ __half rounded<__half>(double value){return __double2half(value);}
template<>__device__ __nv_bfloat16 rounded<__nv_bfloat16>(double value){return __double2bfloat16(value);}

// K64 products share their instruction/reduction order at every request width.
// Scaling protects the original small operands from the instruction's FP16
// subnormal range. It is reversed exactly before the final public rounding.

template<QuantLayout Layout>
__device__ double exact_dot(const __half* x,const __nv_bfloat16* w,int row,int k){
    double sum=0;
    for(int j=0;j<k;++j)sum+=static_cast<double>(__half2float(x[j]))*__bfloat162float(w[bf16_weight_offset<Layout>(row,j,k)]);
    return sum;
}

template<class Output,QuantLayout Layout>
__global__ void narrow(const __half* input,const __nv_bfloat16* weight,Output* out,int n,int k){
    const int row=blockIdx.x,token=blockIdx.y,lane=threadIdx.x&31,warp=threadIdx.x/32;
    double sum=0;
    for(int col=threadIdx.x;col<k;col+=128)sum+=static_cast<double>(__half2float(input[static_cast<std::int64_t>(token)*k+col]))*
        static_cast<double>(__bfloat162float(weight[bf16_weight_offset<Layout>(row,col,k)]));
    for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffffU,sum,d);
    __shared__ double partial[4];if(lane==0)partial[warp]=sum;__syncthreads();
    if(warp==0){sum=lane<4?partial[lane]:0;for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffffU,sum,d);
        if(lane==0)out[static_cast<std::int64_t>(token)*n+row]=rounded<Output>(sum);}
}

// Short interior projections write independent K64 products in parallel.
// The second kernel joins them in chronological order, matching wide prefill.
// HC N256/K8192 now exposes 1024 warp tasks rather than eight long CTAs.
template<QuantLayout Layout>
__global__ __launch_bounds__(128,2) void projection_partials(const __half* input,
    const __nv_bfloat16* weights,float* partial,int n,int k,int tokens){
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,qp=(lane>>2)&3;
    const int r=(lane&3)+((lane&16)?4:0),group=blockIdx.z*4+warp;
    if(group>=k/64)return;
    const int row=blockIdx.x*32+qp*8+r,first_token=blockIdx.y*8;
    float product[8]={};
#pragma unroll
    for(int part=0;part<4;++part){
        unsigned a[8],b[8];
        if(first_token+r<tokens)volta_scaled_a16_load16(input+static_cast<std::int64_t>(first_token+r)*k+group*64+part*16,a);
        else {
#pragma unroll
            for(int j=0;j<8;++j)a[j]=0;
        }
        volta_scaled_a16_load16(weights+bf16_weight_offset<Layout>(row,group*64+part*16,k),b);
#pragma unroll
        for(int step=0;step<4;++step)volta_mma_qp_n(product,a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
    }
#pragma unroll
    for(int j=0;j<8;++j){
        const int token=first_token+(j&2)+((lane&16)?4:0)+(lane&1);
        const int col=blockIdx.x*32+qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(token<tokens)partial[(static_cast<std::int64_t>(group)*tokens+token)*n+col]=product[j];
    }
}
template<class Output,QuantLayout Layout>
__global__ void projection_reduce(const float* partial,const __half* input,
    const __nv_bfloat16* weights,Output* output,int n,int k,int tokens){
    const auto at=static_cast<std::int64_t>(blockIdx.x)*256+threadIdx.x;
    if(at>=static_cast<std::int64_t>(n)*tokens)return;
    float sum=0;
    for(int group=0;group<k/64;++group)sum+=partial[static_cast<std::int64_t>(group)*tokens*n+at];
    sum*=0x1p-16F;
    if(isfinite(sum))output[at]=rounded<Output>(sum);
    else output[at]=rounded<Output>(exact_dot<Layout>(input+(at/n)*k,weights,at%n,k));
}

// Each eight-row CTA owns every K64 product of a measured interior shape.
// Quadpairs split K; the original chronological FP32 join stays in shared
// memory before the original A16 output and nonfinite FP64 repair boundaries.
template<class Output,int Groups,QuantLayout Layout>
__global__ __launch_bounds__(Groups*8,2) void n8_projection(
    const __half* input,const __nv_bfloat16* weights,Output* output,int n,int k,int tokens){
    const int tid=threadIdx.x,lane=tid&31,qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0);
    const int group=tid/32*4+qp,row=blockIdx.x*8+r,first_token=blockIdx.y*8;
    float product[8]={};
#pragma unroll
    for(int part=0;part<4;++part){
        unsigned a[8]={},b[8];
        if(first_token+r<tokens)volta_scaled_a16_load16(input+static_cast<std::int64_t>(first_token+r)*k+group*64+part*16,a);
        volta_scaled_a16_load16(weights+bf16_weight_offset<Layout>(row,group*64+part*16,k),b);
#pragma unroll
        for(int step=0;step<4;++step)volta_mma_qp_n(product,a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
    }
    __shared__ float partial[Groups][8][8];
#pragma unroll
    for(int j=0;j<8;++j){
        const int token=(j&2)|((lane&16)?4:0)|(lane&1),col=(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        partial[group][token][col]=product[j];
    }
    __syncthreads();
    for(int at=tid;at<64;at+=Groups*8){
        const int token=first_token+at/8,col=blockIdx.x*8+at%8;
        if(token>=tokens)continue;
        float sum=0;
#pragma unroll
        for(int group=0;group<Groups;++group)sum+=partial[group][at/8][at%8];
        sum*=0x1p-16F;
        output[static_cast<std::int64_t>(token)*n+col]=isfinite(sum)?rounded<Output>(sum):
            rounded<Output>(exact_dot<Layout>(input+static_cast<std::int64_t>(token)*k,weights,col,k));
    }
}


// Vocabulary and HC-up rows expose many independent tiles. Keep all K64 products
// in one warp and write the final result directly, avoiding a large partial
// image and a second launch for vocabulary and HC-up projections.
template<class Output,QuantLayout Layout>
__global__ __launch_bounds__(32,8) void direct_projection(const __half* input,
    const __nv_bfloat16* weight,Output* output,int n,int k,int tokens){
    const int lane=threadIdx.x,qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0);
    const int row=blockIdx.x*32+qp*8+r,first_token=blockIdx.y*8;
    float total[8]={};
    for(int first=0;first<k;first+=64){
        float product[8]={};
#pragma unroll
        for(int group=0;group<4;++group){
            unsigned a[8],b[8];
            if(first_token+r<tokens)volta_scaled_a16_load16(input+static_cast<std::int64_t>(first_token+r)*k+first+group*16,a);
            else {
#pragma unroll
                for(int j=0;j<8;++j)a[j]=0;
            }
            volta_scaled_a16_load16(weight+bf16_weight_offset<Layout>(row,first+group*16,k),b);
#pragma unroll
            for(int step=0;step<4;++step)volta_mma_qp_n(product,a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
        }
#pragma unroll
        for(int j=0;j<8;++j)total[j]+=product[j];
    }
#pragma unroll
    for(int j=0;j<8;++j){
        const int token=first_token+(j&2)+((lane&16)?4:0)+(lane&1);
        const int col=blockIdx.x*32+qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(token>=tokens)continue;
        const float sum=total[j]*0x1p-16F;
        output[static_cast<std::int64_t>(token)*n+col]=isfinite(sum)?rounded<Output>(sum):
            rounded<Output>(exact_dot<Layout>(input+static_cast<std::int64_t>(token)*k,weight,col,k));
    }
}

// Short blocks stream each original BF16 row through coalesced vector loads.
// A warp shares those exact weights across all active FP16 input columns;
// FP32 contractions avoid padded query rows and a separate partial reduction.
// Overflow repairs still read the represented original operands in FP64.
template<class Output,int Tokens,QuantLayout Layout>
__global__ __launch_bounds__(128,4) void short_projection(const __half* input,
    const __nv_bfloat16* weight,Output* output,int n,int k){
    const int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    if(row>=n)return;
    float sums[Tokens]={};
    for(int col=lane*4;col<k;col+=128){
        const uint2 raw=__ldg(reinterpret_cast<const uint2*>(weight+bf16_weight_offset<Layout>(row,col,k)));
        const auto* w=reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
        for(int token=0;token<Tokens;++token){
            const uint2 words=__ldg(reinterpret_cast<const uint2*>(input+static_cast<std::int64_t>(token)*k+col));
            const auto* x=reinterpret_cast<const __half*>(&words);
#pragma unroll
            for(int j=0;j<4;++j)sums[token]=__fmaf_rn(__bfloat162float(w[j]),__half2float(x[j]),sums[token]);
        }
    }
#pragma unroll
    for(int token=0;token<Tokens;++token){
        for(int d=16;d;d/=2)sums[token]+=__shfl_down_sync(0xffffffffU,sums[token],d);
        if(lane==0)output[static_cast<std::int64_t>(token)*n+row]=isfinite(sums[token])?rounded<Output>(sums[token]):
            rounded<Output>(exact_dot<Layout>(input+static_cast<std::int64_t>(token)*k,weight,row,k));
    }
}

// Materialize the same scaled FP16 instruction operands and K8 register-pair
// order once for this call. Wide tiles consume the prepared pairs directly.
// These images are caller-owned transient scratch; the original BF16 weights
// remain the only resident weight image and the overflow fallback's operands.
__global__ void prepare_instruction_images(const __half* input,const __nv_bfloat16* weight,
    __half* input_image,__half* weight_image,std::int64_t input_packs,std::int64_t weight_packs){
    const auto pack=static_cast<std::int64_t>(blockIdx.x)*256+threadIdx.x;
    if(pack>=input_packs+weight_packs)return;
    const bool is_weight=pack>=input_packs;
    const auto offset=(is_weight?pack-input_packs:pack)*8;
    const uint4 raw=is_weight?__ldg(reinterpret_cast<const uint4*>(weight+offset)):
        __ldg(reinterpret_cast<const uint4*>(input+offset));
    __align__(16) __half image[8];
#pragma unroll
    for(int j=0;j<8;++j){
        const float value=is_weight?__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&raw)[j]):
            __half2float(reinterpret_cast<const __half*>(&raw)[j]);
        image[j]=__float2half_rn(value*256.F);
    }
    auto* out=(is_weight?weight_image:input_image)+offset;
    *reinterpret_cast<uint4*>(out)=volta_instruction_pack8(*reinterpret_cast<const uint4*>(image));
}

template<class Output,int Tile,bool KTiles=false,int TokenTile=Tile,QuantLayout Layout=QuantLayout::Contiguous>
__global__ __launch_bounds__(Tile==128?512:TokenTile==128?256:128,TokenTile==128?1:2) void wide_projection(const __half* input,
    const __nv_bfloat16* weight,Output* output,int n,int k,int tokens,
    const __half* input_image,const __half* weight_image,float* partial=nullptr){
    const int lane=threadIdx.x&31,warp=threadIdx.x/32,qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0);
    static_assert(Tile==32 || Tile==64 || Tile==128);
    constexpr int Threads=Tile==128?512:TokenTile==128?256:128;
    constexpr int M=Tile>=64?4:1;
    constexpr int NW=Tile/32;
    const int wm=warp/NW,wn=warp%NW;
    __shared__ __align__(16) __half activation[TokenTile][72],weights[Tile][72];
    float total[M][8]={};
    const int begin=KTiles?blockIdx.z*256:0,end=KTiles?begin+256:k;
    constexpr int Packs=(TokenTile+Tile)*8/Threads;
    uint4 pending[Packs];
    const auto prefetch=[&](int first){
#pragma unroll
        for(int i=0;i<Packs;++i){
            const int pack=threadIdx.x+i*Threads;
            const bool is_weight=pack>=TokenTile*8;
            const int local=pack-(is_weight?TokenTile*8:0),row=local/8,col=(local%8)*8;
            const int global=(is_weight?blockIdx.x*Tile:blockIdx.y*TokenTile)+row;
            const auto offset=is_weight?bf16_weight_offset<Layout>(global,first+col,k):
                static_cast<std::int64_t>(global)*k+first+col;
            pending[i]=is_weight?__ldg(reinterpret_cast<const uint4*>(weight_image+offset)):
                (global<tokens?__ldg(reinterpret_cast<const uint4*>(input_image+offset)):make_uint4(0,0,0,0));
        }
    };
    const auto stage=[&]{
#pragma unroll
        for(int i=0;i<Packs;++i){
            const int pack=threadIdx.x+i*Threads;
            const bool is_weight=pack>=TokenTile*8;
            const int local=pack-(is_weight?TokenTile*8:0),row=local/8,col=(local%8)*8;
            auto* destination=is_weight?&weights[row][col]:&activation[row][col];
            *reinterpret_cast<uint4*>(destination)=pending[i];
        }
    };
    prefetch(begin);stage();__syncthreads();
    for(int first=begin;first<end;first+=64){
        // Global loads for the next K64 tile overlap this tile's shared
        // fragment reads and Tensor Core work. The barrier retires every
        // shared reader before those prefetched words replace its operands.
        if(first+64<end)prefetch(first+64);
        float product[M][8]={};
#pragma unroll
        for(int group=0;group<4;++group){
            // Shared values already carry the exact power-of-two scale.
            unsigned a[M][8],b[8];
#pragma unroll
            for(int part=0;part<2;++part){
                const uint4 w=*reinterpret_cast<const uint4*>(&weights[wn*32+qp*8+r][group*16+part*8]);
#pragma unroll
                for(int m=0;m<M;++m){
                    const uint4 x=*reinterpret_cast<const uint4*>(&activation[wm*M*8+m*8+r][group*16+part*8]);
                    a[m][part*4]=x.x;a[m][part*4+1]=x.y;
                    a[m][part*4+2]=x.z;a[m][part*4+3]=x.w;
                }
                b[part*4]=w.x;b[part*4+1]=w.y;
                b[part*4+2]=w.z;b[part*4+3]=w.w;
            }
#pragma unroll
            for(int m=0;m<M;++m)for(int step=0;step<4;++step)
                volta_mma_qp_n(product[m],a[m][step*2],a[m][step*2+1],b[step*2],b[step*2+1]);
        }
#pragma unroll
        for(int m=0;m<M;++m)for(int j=0;j<8;++j){
            if constexpr(KTiles){
                const int token=blockIdx.y*TokenTile+wm*M*8+m*8+(j&2)+((lane&16)?4:0)+(lane&1);
                const int col=blockIdx.x*Tile+wn*32+qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
                if(token<tokens)partial[(static_cast<std::int64_t>(first/64)*tokens+token)*n+col]=product[m][j];
            }else total[m][j]+=product[m][j];
        }
        if(first+64<end){__syncthreads();stage();__syncthreads();}
    }
#pragma unroll
    for(int m=0;m<(KTiles?0:M);++m)for(int j=0;j<8;++j){
        const int token=blockIdx.y*TokenTile+wm*M*8+m*8+(j&2)+((lane&16)?4:0)+(lane&1);
        const int col=blockIdx.x*Tile+wn*32+qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(token>=tokens)continue;
        const float sum=total[m][j]*0x1p-16F;
        if(isfinite(sum))output[static_cast<std::int64_t>(token)*n+col]=rounded<Output>(sum);
        else output[static_cast<std::int64_t>(token)*n+col]=rounded<Output>(exact_dot<Layout>(input+static_cast<std::int64_t>(token)*k,weight,col,k));
    }
}
}
void launch_bf16_fp16_sm70(const Tensor& input,const Weight& weight,Tensor& output,
    WorkspaceArena* workspace,cudaStream_t stream){
    const auto storage=[&]<QuantLayout Layout>(){
    const auto launch=[&]<class Output>(){
        const auto* x=static_cast<const __half*>(input.data);const auto* w=static_cast<const __nv_bfloat16*>(weight.qdata);
        auto* out=static_cast<Output*>(output.data);const int t=input.ne[1];
        if(weight.n<32)narrow<Output,Layout><<<dim3(weight.n,t),128,0,stream>>>(x,w,out,weight.n,weight.k);
        else if(t<=6 && weight.k==2048 && (weight.n==62080 || weight.n==124160 || weight.n==248320)){
            const auto short_block=[&]<int Tokens>(){
                short_projection<Output,Tokens,Layout><<<(weight.n+3)/4,128,0,stream>>>(x,w,out,weight.n,weight.k);
            };
            switch(t){
            case 1:short_block.template operator()<1>();break;
            case 2:short_block.template operator()<2>();break;
            case 3:short_block.template operator()<3>();break;
            case 4:short_block.template operator()<4>();break;
            case 5:short_block.template operator()<5>();break;
            case 6:short_block.template operator()<6>();break;
            }
        }
        else if(t>64){
            if(!workspace)throw std::invalid_argument("FP16 wide projection requires caller-owned instruction images");
            auto wide_scope=workspace->scope();
            auto input_image=workspace->alloc(DType::FP16,{weight.k,t});
            auto weight_image=workspace->alloc(DType::FP16,{weight.k,weight.n});
            auto* xi=static_cast<__half*>(input_image.data);auto* wi=static_cast<__half*>(weight_image.data);
            const auto input_packs=static_cast<std::int64_t>(weight.k)*t/8;
            const auto weight_packs=static_cast<std::int64_t>(weight.k)*weight.n/8;
            prepare_instruction_images<<<(input_packs+weight_packs+255)/256,256,0,stream>>>(x,w,xi,wi,input_packs,weight_packs);
            if(weight.n==256 && weight.k==8192 && t<=512){
                auto scope=workspace->scope();auto partial=workspace->alloc(DType::FP32,{weight.n,t,weight.k/64});
                auto* products=static_cast<float*>(partial.data);
                wide_projection<Output,64,true,64,Layout><<<dim3(weight.n/64,(t+63)/64,weight.k/256),128,0,stream>>>(x,w,out,weight.n,weight.k,t,xi,wi,products);
                projection_reduce<Output,Layout><<<(static_cast<std::int64_t>(weight.n)*t+255)/256,256,0,stream>>>(products,x,w,out,weight.n,weight.k,t);
            }
            else if(weight.n>=512 && weight.n%128==0 && t>512)
                wide_projection<Output,128,false,128,Layout><<<dim3(weight.n/128,(t+127)/128),512,0,stream>>>(x,w,out,weight.n,weight.k,t,xi,wi);
            else if(weight.n>=512 && weight.n%64==0 && t>512)
                wide_projection<Output,64,false,128,Layout><<<dim3(weight.n/64,(t+127)/128),256,0,stream>>>(x,w,out,weight.n,weight.k,t,xi,wi);
            else if(weight.n%64==0)wide_projection<Output,64,false,64,Layout><<<dim3(weight.n/64,(t+63)/64),128,0,stream>>>(x,w,out,weight.n,weight.k,t,xi,wi);
            else wide_projection<Output,32,false,32,Layout><<<dim3(weight.n/32,(t+31)/32),128,0,stream>>>(x,w,out,weight.n,weight.k,t,xi,wi);
        }
        else if(t<=64 && weight.k==1024 && weight.n==2048)
            n8_projection<Output,16,Layout><<<dim3(weight.n/8,(t+7)/8),128,0,stream>>>(x,w,out,weight.n,weight.k,t);
        else if(t<=6 && weight.k==2048 &&
                (weight.n==256 || weight.n==512 || weight.n==640 || weight.n==1024 || (weight.n==2048 && t>1)))
            n8_projection<Output,32,Layout><<<dim3(weight.n/8,(t+7)/8),256,0,stream>>>(x,w,out,weight.n,weight.k,t);
        else if(weight.n>=4096)direct_projection<Output,Layout><<<dim3(weight.n/32,(t+7)/8),32,0,stream>>>(x,w,out,weight.n,weight.k,t);
        else {
            if(!workspace)throw std::invalid_argument("FP16 short projection requires caller-owned K64 workspace");
            auto scope=workspace->scope();auto partial=workspace->alloc(DType::FP32,{weight.n,t,weight.k/64});
            projection_partials<Layout><<<dim3(weight.n/32,(t+7)/8,(weight.k/64+3)/4),128,0,stream>>>(x,w,static_cast<float*>(partial.data),weight.n,weight.k,t);
            projection_reduce<Output,Layout><<<(static_cast<std::int64_t>(weight.n)*t+255)/256,256,0,stream>>>(static_cast<const float*>(partial.data),x,w,out,weight.n,weight.k,t);
        }
    };
    if(output.dtype==DType::FP16)launch.template operator()<__half>();else launch.template operator()<__nv_bfloat16>();
    };
    if(weight.layout==QuantLayout::Bf16HcUp16)storage.template operator()<QuantLayout::Bf16HcUp16>();
    else storage.template operator()<QuantLayout::Contiguous>();
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
