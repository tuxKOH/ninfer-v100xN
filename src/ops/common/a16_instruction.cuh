#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace ninfer::ops::detail {

// Eight already represented FP16 operands in Volta's K4 register-pair order:
// (0,4), (1,5), (2,6), (3,7). This changes only the private image's lane order.
__device__ __forceinline__ uint4 volta_instruction_pack8(uint4 value) {
    return make_uint4(__byte_perm(value.x,value.z,0x5410),
                      __byte_perm(value.x,value.z,0x7632),
                      __byte_perm(value.y,value.w,0x5410),
                      __byte_perm(value.y,value.w,0x7632));
}

// Scaling an already represented FP16 pair by the exact power of two retains
// the scalar FP32 multiply -> FP16 rounding, including subnormals and overflow.
__device__ __forceinline__ unsigned volta_scale_fp16_pair(unsigned word) {
    const __half2 product=__hmul2(*reinterpret_cast<const __half2*>(&word),
                                 __float2half2_rn(256.F));
    return *reinterpret_cast<const unsigned*>(&product);
}

__device__ __forceinline__ uint4 volta_scaled_fp16_pack8(uint4 value) {
    return volta_instruction_pack8(make_uint4(volta_scale_fp16_pair(value.x),
        volta_scale_fp16_pair(value.y),volta_scale_fp16_pair(value.z),
        volta_scale_fp16_pair(value.w)));
}

__device__ __forceinline__ void volta_scaled_fp16_load16(
    const __half* source,unsigned (&pairs)[8]) {
#pragma unroll
    for(int part=0;part<2;++part){
        const uint4 value=volta_scaled_fp16_pack8(
            __ldg(reinterpret_cast<const uint4*>(source+part*8)));
        pairs[part*4]=value.x;pairs[part*4+1]=value.y;
        pairs[part*4+2]=value.z;pairs[part*4+3]=value.w;
    }
}

// Shared private operand conversion for native A16 contractions. Source words
// stay in their original format; only the transient instruction image scales.
template<class A16>
__device__ __forceinline__ void volta_scaled_a16_load16(
    const A16* source,unsigned (&pairs)[8]) {
    static_assert(std::is_same_v<A16,__half> || std::is_same_v<A16,__nv_bfloat16>);
    if constexpr(std::is_same_v<A16,__half>){
        volta_scaled_fp16_load16(source,pairs);
    }else{
        const uint4 raw[2]{__ldg(reinterpret_cast<const uint4*>(source)),
                          __ldg(reinterpret_cast<const uint4*>(source+8))};
        const auto* values=reinterpret_cast<const __nv_bfloat16*>(raw);
        __align__(16) __half image[16];
#pragma unroll
        for(int j=0;j<16;++j)image[j]=__float2half_rn(__bfloat162float(values[j])*256.F);
#pragma unroll
        for(int part=0;part<2;++part){
            const uint4 word=volta_instruction_pack8(*reinterpret_cast<const uint4*>(image+part*8));
            pairs[part*4]=word.x;pairs[part*4+1]=word.y;
            pairs[part*4+2]=word.z;pairs[part*4+3]=word.w;
        }
    }
}

__device__ __forceinline__ void volta_instruction_load16(
    const __half* image,unsigned (&pairs)[8]) {
#pragma unroll
    for(int part=0;part<2;++part){
        const uint4 value=*reinterpret_cast<const uint4*>(image+part*8);
        pairs[part*4]=value.x;pairs[part*4+1]=value.y;
        pairs[part*4+2]=value.z;pairs[part*4+3]=value.w;
    }
}

} // namespace ninfer::ops::detail
