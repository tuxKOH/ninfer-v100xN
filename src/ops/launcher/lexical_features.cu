#include "ninfer/ops/lexical_features.h"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/a16.cuh"

#include <cuda_bf16.h>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops {
namespace {
bool shape(const Tensor& x, DType dtype, int a, int b=1, int c=1) {
    return x.data && x.dtype==dtype && x.is_contiguous() && x.ne[0]==a &&
        x.ne[1]==b && x.ne[2]==c && x.ne[3]==1;
}
__device__ float decode_fp8(unsigned code) {
    const unsigned magnitude=code&127, exponent=magnitude>>3, fraction=magnitude&7;
    const float value=magnitude==127 ? __int_as_float(0x7fffffff) : exponent==0
        ? fraction*0.001953125F : __uint_as_float(((exponent+120)<<23)|(fraction<<20));
    return code&128 ? -value : value;
}
template<class A16>
__global__ void gather(const std::int64_t* pointers, int shard_rows, const float* multiplier,
                        const std::int64_t* rows, A16* output) {
    const int d=blockIdx.x*256+threadIdx.x, token=blockIdx.y;
    const auto row=rows[token*16+d/128];
    const auto* table=reinterpret_cast<const unsigned char*>(pointers[row/shard_rows]);
    output[static_cast<std::int64_t>(token)*2048+d]=detail::a16_round<A16>(
        decode_fp8(table[(row%shard_rows)*128+d%128])*multiplier[0]);
}
__device__ float sum_warp(float x) {
    for(int d=16;d;d/=2)x+=__shfl_down_sync(0xffffffffU,x,d);
    return x;
}
__device__ double sum_warp(double x) {
    for(int d=16;d;d/=2)x+=__shfl_down_sync(0xffffffffU,x,d);
    return x;
}
template<class A16>
__global__ void gate(const A16* key, const A16* query,
                      const A16* value, A16* output, std::int64_t key_stream,
                      std::int64_t key_token) {
    const int s=blockIdx.x,t=blockIdx.y,tid=threadIdx.x;
    const auto base=static_cast<std::int64_t>(t)*8192+s*2048;
    const auto key_base=t*key_token+s*key_stream;
    using Sum=std::conditional_t<std::is_same_v<A16,__half>,double,float>;
    Sum dot=0;
    for(int d=tid;d<2048;d+=256){
        if constexpr(std::is_same_v<A16,__half>)dot+=static_cast<double>(detail::a16_value(key[key_base+d]))*detail::a16_value(query[base+d]);
        else dot=fmaf(detail::a16_value(key[key_base+d]),detail::a16_value(query[base+d]),dot);
    }
    dot=sum_warp(dot);
    __shared__ Sum sums[8], factor;
    if((tid&31)==0)sums[tid/32]=dot;
    __syncthreads();
    if(tid<32){
        dot=sum_warp(tid<8?sums[tid]:Sum{0});
        if(tid==0){
            if constexpr(std::is_same_v<A16,__half>){
                const double a=dot*.02209708691207961;
                const double z=a==0?0.:copysign(sqrt(fmax(fabs(a),1e-6)),a);
                factor=1./(1.+exp(-z));
            }else{
            const float a=dot*0.02209708691207961F;
            const float z=a==0?0.F:copysignf(sqrtf(fmaxf(fabsf(a),1e-6F)),a);
            factor=sigmoid(z);
            }
        }
    }
    __syncthreads();
    for(int d=tid;d<2048;d+=256)
        output[base+d]=detail::a16_round<A16>(factor*detail::a16_value(value[static_cast<std::int64_t>(t)*2048+d]));
}
template<class A16>
__global__ void conv(const A16* input,const A16* history,
                      const __nv_bfloat16* weights,const A16* gated,
                      A16* output) {
    const int c=blockIdx.x*256+threadIdx.x,t=blockIdx.y;
    using Sum=std::conditional_t<std::is_same_v<A16,__half>,double,float>;
    Sum sum=0;
#pragma unroll
    for(int j=0;j<4;++j){
        const int position=t-9+3*j;
        const auto x=position<0?history[static_cast<std::int64_t>(position+9)*8192+c]
                                :input[static_cast<std::int64_t>(position)*8192+c];
        if constexpr(std::is_same_v<A16,__half>)sum+=static_cast<double>(detail::a16_value(x))*detail::a16_value(weights[c*4+j]);
        else sum=fmaf(detail::a16_value(x),detail::a16_value(weights[c*4+j]),sum);
    }
    const auto at=static_cast<std::int64_t>(t)*8192+c;
    float activated;
    if constexpr(std::is_same_v<A16,__half>)activated=detail::a16_value(detail::a16_round<A16>(sum/(1.+exp(-sum))));
    else activated=detail::a16_value(detail::a16_round<A16>(silu(sum)));
    output[at]=detail::a16_round<A16>(detail::a16_value(gated[at])+activated);
}
__global__ void commit_history(const std::uint16_t* input, const int* accepted,
                                std::uint16_t* history) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int count = *accepted;
    if (count == 0) return;
    // One thread owns a complete channel. A retained old row always lies
    // ahead of its destination, so the chronological write order is safe.
#pragma unroll
    for (int slot = 0; slot < 9; ++slot) {
        const int position = count - 9 + slot;
        history[slot * 8192 + c] = position < 0 ? history[(position + 9) * 8192 + c]
            : input[static_cast<std::int64_t>(position) * 8192 + c];
    }
}
} // namespace

void lexical_embedding(const Tensor& pointers,int shard_rows,const Tensor& multiplier,const Tensor& rows,
                       Tensor& output,cudaStream_t stream) {
    const int tokens=rows.ne[1];
    if(tokens<=0 || shard_rows<=0 || !shape(pointers,DType::I64,128) ||
        !shape(multiplier,DType::FP32,1) || !shape(rows,DType::I64,16,tokens) ||
        (!detail::is_a16(output.dtype) || !shape(output,output.dtype,2048,tokens)))
        throw std::invalid_argument("lexical embedding requires native FP8 rows of width 128 and 16 heads");
    const auto launch=[&]<class A16>(){
    gather<A16><<<dim3(8,tokens),256,0,stream>>>(static_cast<const std::int64_t*>(pointers.data),shard_rows,
        static_cast<const float*>(multiplier.data),static_cast<const std::int64_t*>(rows.data),
        static_cast<A16*>(output.data));
    };
    if(output.dtype==DType::FP16)launch.template operator()<__half>();else launch.template operator()<__nv_bfloat16>();
    CUDA_CHECK(cudaGetLastError());
}
void lexical_gate(const Tensor& key,const Tensor& query,const Tensor& value,
                  Tensor& output,cudaStream_t stream) {
    const int tokens=key.ne[2];
    const bool stream_major=key.data && key.ne[0]==2048 && key.ne[1]==4 && key.ne[3]==1 &&
        key.nb[0]==2 && key.nb[1]==4096LL*tokens && key.nb[2]==4096;
    if(tokens<=0 || !detail::is_a16(key.dtype) ||
        (!shape(key,key.dtype,2048,4,tokens) && !stream_major) ||
        !shape(query,key.dtype,2048,4,tokens) || !shape(value,key.dtype,2048,tokens) ||
        !shape(output,key.dtype,2048,4,tokens))
        throw std::invalid_argument("lexical gate requires four D2048 streams");
    const auto launch=[&]<class A16>(){
    gate<A16><<<dim3(4,tokens),256,0,stream>>>(static_cast<const A16*>(key.data),
        static_cast<const A16*>(query.data),static_cast<const A16*>(value.data),
        static_cast<A16*>(output.data),key.nb[1]/2,key.nb[2]/2);
    };
    if(key.dtype==DType::FP16)launch.template operator()<__half>();else launch.template operator()<__nv_bfloat16>();
    CUDA_CHECK(cudaGetLastError());
}
void lexical_dilated_conv(const Tensor& input,const Tensor& history,const Tensor& weights,
                          const Tensor& gated,Tensor& output,cudaStream_t stream) {
    const int tokens=input.ne[1];
    if(tokens<=0 || !detail::is_a16(input.dtype) || !shape(input,input.dtype,8192,tokens) ||
        !shape(history,input.dtype,8192,9) || !shape(weights,DType::BF16,4,8192) ||
        !shape(gated,input.dtype,8192,tokens) || !shape(output,input.dtype,8192,tokens))
        throw std::invalid_argument("lexical convolution requires C8192, four taps and nine history columns");
    const auto launch=[&]<class A16>(){
    conv<A16><<<dim3(32,tokens),256,0,stream>>>(static_cast<const A16*>(input.data),
        static_cast<const A16*>(history.data),static_cast<const __nv_bfloat16*>(weights.data),
        static_cast<const A16*>(gated.data),static_cast<A16*>(output.data));
    };
    if(input.dtype==DType::FP16)launch.template operator()<__half>();else launch.template operator()<__nv_bfloat16>();
    CUDA_CHECK(cudaGetLastError());
}
void lexical_conv_history(const Tensor& input, const Tensor& accepted,
                          Tensor& history, cudaStream_t stream) {
    const int tokens=input.ne[1];
    if(tokens<=0 || !detail::is_a16(input.dtype) || !shape(input,input.dtype,8192,tokens) ||
        !shape(history,input.dtype,8192,9) || !shape(accepted,DType::I32,1) || input.data==history.data)
        throw std::invalid_argument("lexical convolution requires A16 input and its nine-column history");
    commit_history<<<32,256,0,stream>>>(static_cast<const std::uint16_t*>(input.data),
        static_cast<const int*>(accepted.data), static_cast<std::uint16_t*>(history.data));
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops
