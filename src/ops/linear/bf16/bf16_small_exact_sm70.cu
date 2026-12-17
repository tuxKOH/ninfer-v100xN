#include "ops/linear/bf16/bf16_launch.h"
#include "core/device.h"
#include "ops/linear/bf16/bf16_layout.cuh"

#include <cuda_bf16.h>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
template<QuantLayout Layout>
__global__ void bf16_narrow_exact(const __nv_bfloat16* x,const __nv_bfloat16* weight,
    __nv_bfloat16* output,int n,int k){
    const int row=blockIdx.x,token=blockIdx.y,tid=threadIdx.x,lane=tid&31;
    double dot=0;
    for(int col=tid;col<k;col+=256)dot+=static_cast<double>(__bfloat162float(x[static_cast<std::int64_t>(token)*k+col]))*
        static_cast<double>(__bfloat162float(weight[bf16_weight_offset<Layout>(row,col,k)]));
    for(int d=16;d;d/=2)dot+=__shfl_down_sync(0xffffffffU,dot,d);
    __shared__ double partial[8];
    if(lane==0)partial[tid/32]=dot;
    __syncthreads();
    if(tid<32){
        dot=tid<8?partial[tid]:0.;
        for(int d=16;d;d/=2)dot+=__shfl_down_sync(0xffffffffU,dot,d);
        if(tid==0)output[static_cast<std::int64_t>(token)*n+row]=__float2bfloat16_rn(static_cast<float>(dot));
    }
}
// Small contractions stream each original BF16 row once for all active
// columns. FP64 sums avoid BF16 midpoint crossings from long FP32 SIMT sums;
// there is no FP16 operand image, so subnormal/range source words survive.
template<int T,QuantLayout Layout>
__global__ void bf16_small_exact(const __nv_bfloat16* x,const __nv_bfloat16* weight,
                                __nv_bfloat16* output,int n,int k,int tokens){
    const int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    if(row>=n)return;
    double sums[T]={};
    for(int col=lane;col<k;col+=32){
        const double w=__bfloat162float(weight[bf16_weight_offset<Layout>(row,col,k)]);
#pragma unroll
        for(int t=0;t<T;++t){
            const int token=blockIdx.y*T+t;
            if(token<tokens)sums[t]+=w*static_cast<double>(__bfloat162float(x[static_cast<std::int64_t>(token)*k+col]));
        }
    }
#pragma unroll
    for(int t=0;t<T;++t){
        for(int offset=16;offset;offset>>=1)sums[t]+=__shfl_down_sync(0xffffffffU,sums[t],offset);
        const int token=blockIdx.y*T+t;
        if(lane==0 && token<tokens)output[static_cast<std::int64_t>(token)*n+row]=__float2bfloat16_rn(static_cast<float>(sums[t]));
    }
}
}
void launch_bf16_small_exact_sm70(const Tensor& x,const Weight& weight,Tensor& out,WorkspaceArena*, cudaStream_t stream){
    const auto storage=[&]<QuantLayout Layout>(){
    if(weight.n<=32){
        bf16_narrow_exact<Layout><<<dim3(weight.n,x.ne[1]),256,0,stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),static_cast<const __nv_bfloat16*>(weight.qdata),
            static_cast<__nv_bfloat16*>(out.data),weight.n,weight.k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const auto launch=[&]<int T>(){
        bf16_small_exact<T,Layout><<<dim3((weight.n+3)/4,(x.ne[1]+T-1)/T),128,0,stream>>>(static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.qdata),static_cast<__nv_bfloat16*>(out.data),weight.n,weight.k,x.ne[1]);
    };
    switch(x.ne[1]){
    case 1:launch.template operator()<1>();break;
    case 2:launch.template operator()<2>();break;
    case 3:launch.template operator()<3>();break;
    case 4:launch.template operator()<4>();break;
    case 5:launch.template operator()<5>();break;
    case 6:launch.template operator()<6>();break;
    default:
        if(x.ne[1]<1 || x.ne[1]>64)throw std::invalid_argument("BF16 exact small contraction requires T1..64");
        launch.template operator()<6>();break;
    }
    };
    if(weight.layout==QuantLayout::Bf16HcUp16)storage.template operator()<QuantLayout::Bf16HcUp16>();
    else storage.template operator()<QuantLayout::Contiguous>();
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
