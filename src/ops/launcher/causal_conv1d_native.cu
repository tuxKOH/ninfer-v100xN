#include "ops/launcher/causal_conv1d.h"
#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/a16.cuh"
#include <type_traits>

namespace ninfer::ops::detail {
namespace {
template<class A16>
__global__ void native_conv_prefill(const A16* input,const __nv_bfloat16* weights,
    const A16* state,A16* output,int channels,int tokens){
    const int channel_blocks=(channels+255)/256;
    const int c=(blockIdx.x%channel_blocks)*256+threadIdx.x,t=blockIdx.x/channel_blocks;
    if(c>=channels || t>=tokens)return;
    using Sum=double;
    Sum sum=0;
#pragma unroll
    for(int tap=0;tap<4;++tap){
        const int source=t+tap-3;
        const auto value=source<0?state[(source+3)*channels+c]:input[static_cast<std::int64_t>(source)*channels+c];
        sum+=static_cast<Sum>(a16_value(weights[c*4+tap]))*a16_value(value);
    }
    output[static_cast<std::int64_t>(t)*channels+c]=a16_round<A16>(sum/(1.+exp(-sum)));
}
template<class A16>
__global__ void native_conv_prefill_history(const A16* input,A16* state,int channels,int tokens){
    const int index=blockIdx.x*256+threadIdx.x;
    if(index<channels*3)state[index]=input[static_cast<std::int64_t>(tokens-3)*channels+index];
}
template<class A16,bool Snapshot>
__global__ void native_conv(const A16* input,const __nv_bfloat16* weights,
    const A16* state_in,A16* state_out,const int* valid,
    const int* initial,const int* bases,A16* output,int channels,int tokens){
    const int c=blockIdx.x*256+threadIdx.x,batch=blockIdx.y;
    if(c>=channels)return;
    const auto stride=static_cast<std::int64_t>(channels)*3;
    const auto first=Snapshot?static_cast<std::int64_t>(initial[batch])*stride:0;
    A16 x0=state_in[first+c],x1=state_in[first+channels+c],x2=state_in[first+2*channels+c];
    using Sum=double;
    const Sum w0=a16_value(weights[c*4]),w1=a16_value(weights[c*4+1]),
        w2=a16_value(weights[c*4+2]),w3=a16_value(weights[c*4+3]);
    const int count=valid?valid[batch]:tokens;
    for(int t=0;t<tokens;++t){
        const auto at=(static_cast<std::int64_t>(batch)*tokens+t)*channels+c;
        if(t>=count){output[at]=a16_round<A16>(0.F);continue;}
        const auto x3=input[at];
        Sum sum=0;
        sum+=w0*static_cast<Sum>(a16_value(x0));sum+=w1*static_cast<Sum>(a16_value(x1));
        sum+=w2*static_cast<Sum>(a16_value(x2));sum+=w3*static_cast<Sum>(a16_value(x3));
        output[at]=a16_round<A16>(sum/(1.+exp(-sum)));
        x0=x1;x1=x2;x2=x3;
        if constexpr(Snapshot){
            const auto slot=(static_cast<std::int64_t>(bases[batch])+t)*stride+c;
            state_out[slot]=x0;state_out[slot+channels]=x1;state_out[slot+2*channels]=x2;
        }
    }
    if constexpr(!Snapshot){state_out[c]=x0;state_out[channels+c]=x1;state_out[2*channels+c]=x2;}
}
}
void causal_conv1d_native_launch(const Tensor& x,const Tensor& weight,const Tensor& state_in,
    Tensor& state_out,Tensor& out,cudaStream_t stream){
    const auto launch=[&]<class A16>(){
    if(x.ne[1]>=32){
        const auto blocks=static_cast<unsigned>(static_cast<std::int64_t>((x.ne[0]+255)/256)*x.ne[1]);
        native_conv_prefill<A16><<<blocks,256,0,stream>>>(
            static_cast<const A16*>(x.data),static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<const A16*>(state_in.data),static_cast<A16*>(out.data),x.ne[0],x.ne[1]);
        // A separate stream-ordered publication retires every old-history
        // read before in-place state reuse, including CUDA Graph replay.
        native_conv_prefill_history<A16><<<(x.ne[0]*3+255)/256,256,0,stream>>>(static_cast<const A16*>(x.data),
            static_cast<A16*>(state_out.data),x.ne[0],x.ne[1]);
        CUDA_CHECK(cudaGetLastError());return;
    }
    native_conv<A16,false><<<dim3((x.ne[0]+255)/256),256,0,stream>>>(
        static_cast<const A16*>(x.data),static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<const A16*>(state_in.data),static_cast<A16*>(state_out.data),
        nullptr,nullptr,nullptr,static_cast<A16*>(out.data),x.ne[0],x.ne[1]);
    CUDA_CHECK(cudaGetLastError());
    };
    if(x.dtype==DType::FP16)launch.template operator()<__half>();else launch.template operator()<__nv_bfloat16>();
}
void causal_conv1d_native_snapshot_launch(const Tensor& x,const Tensor& weight,Tensor& states,
    const Tensor& valid,const Tensor& initial,const Tensor& bases,Tensor& out,cudaStream_t stream){
    const auto launch=[&]<class A16>(){
    native_conv<A16,true><<<dim3((x.ne[0]+255)/256,x.ne[2]),256,0,stream>>>(
        static_cast<const A16*>(x.data),static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<const A16*>(states.data),static_cast<A16*>(states.data),
        static_cast<const int*>(valid.data),static_cast<const int*>(initial.data),static_cast<const int*>(bases.data),
        static_cast<A16*>(out.data),x.ne[0],x.ne[1]);
    CUDA_CHECK(cudaGetLastError());
    };
    if(x.dtype==DType::FP16)launch.template operator()<__half>();else launch.template operator()<__nv_bfloat16>();
}
} // namespace ninfer::ops::detail
