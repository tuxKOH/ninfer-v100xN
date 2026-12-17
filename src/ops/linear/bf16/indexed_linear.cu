#include "ninfer/ops/indexed_linear.h"
#include "core/device.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdexcept>
namespace ninfer::ops {
namespace {
__device__ float represented(__nv_bfloat16 value){return __bfloat162float(value);}
__device__ float represented(__half value){return __half2float(value);}
template<class A16,int T>
__global__ __launch_bounds__(128,4) void indexed_projection(const A16* input,
    const __nv_bfloat16* weight,const int* rows,__nv_bfloat16* output,int count){
    const int slot=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    if(slot>=count)return;
    const int row=rows[slot];
    if(row<0){if(lane==0)for(int t=0;t<T;++t)output[t*count+slot]=__float2bfloat16_rn(-CUDART_INF_F);return;}
    double sums[T]={};
    for(int k=lane*8;k<2048;k+=256){
        const uint4 w=__ldg(reinterpret_cast<const uint4*>(weight+static_cast<std::int64_t>(row)*2048+k));
        const auto* values=reinterpret_cast<const __nv_bfloat16*>(&w);
#pragma unroll
        for(int t=0;t<T;++t){
            const uint4 x=__ldg(reinterpret_cast<const uint4*>(input+t*2048+k));
            const auto* activation=reinterpret_cast<const A16*>(&x);
#pragma unroll
            for(int j=0;j<8;++j)sums[t]+=static_cast<double>(__bfloat162float(values[j]))*represented(activation[j]);
        }
    }
#pragma unroll
    for(int t=0;t<T;++t){
        for(int delta=16;delta;delta/=2)sums[t]+=__shfl_down_sync(0xffffffffU,sums[t],delta);
        if(lane==0)output[t*count+slot]=__float2bfloat16_rn(static_cast<float>(sums[t]));
    }
}
}
void indexed_linear(const Tensor& input,const Weight& weight,const Tensor& rows,Tensor& output,cudaStream_t stream){
    const int t=input.ne[1],count=rows.ne[0];
    if((input.dtype!=DType::BF16 && input.dtype!=DType::FP16) || !input.data || !input.is_contiguous() ||
       input.ne[0]!=2048 || t<1 || t>6 || input.ne[2]!=1 || input.ne[3]!=1 ||
       weight.qtype!=QType::BF16_CTRL || weight.layout!=QuantLayout::Contiguous || !weight.qdata || weight.k!=2048 ||
       rows.dtype!=DType::I32 || !rows.data || !rows.is_contiguous() || count<1 || rows.ne[1]!=1 || rows.ne[2]!=1 || rows.ne[3]!=1 ||
       output.dtype!=DType::BF16 || !output.data || !output.is_contiguous() || output.ne[0]!=count || output.ne[1]!=t || output.ne[2]!=1 || output.ne[3]!=1)
        throw std::invalid_argument("indexed Linear requires original H2048 BF16 rows and T1..6 A16 input");
    const auto issue=[&]<class A16,int T>(){indexed_projection<A16,T><<<(count+3)/4,128,0,stream>>>(static_cast<const A16*>(input.data),
        static_cast<const __nv_bfloat16*>(weight.qdata),static_cast<const int*>(rows.data),static_cast<__nv_bfloat16*>(output.data),count);};
    const auto launch=[&]<class A16>(){switch(t){case 1:issue.template operator()<A16,1>();break;case 2:issue.template operator()<A16,2>();break;
        case 3:issue.template operator()<A16,3>();break;case 4:issue.template operator()<A16,4>();break;case 5:issue.template operator()<A16,5>();break;
        case 6:issue.template operator()<A16,6>();break;}};
    if(input.dtype==DType::FP16)launch.template operator()<__half>();else launch.template operator()<__nv_bfloat16>();
    CUDA_CHECK(cudaGetLastError());
}
}
