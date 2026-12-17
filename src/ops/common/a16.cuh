#pragma once

#include "core/dtype.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace ninfer::ops::detail {
inline bool is_a16(DType dtype){return dtype==DType::BF16 || dtype==DType::FP16;}
__device__ __forceinline__ float a16_value(__nv_bfloat16 value){return __bfloat162float(value);}
__device__ __forceinline__ float a16_value(__half value){return __half2float(value);}
template<class T>__device__ __forceinline__ T a16_round(float value);
template<>__device__ __forceinline__ __nv_bfloat16 a16_round<__nv_bfloat16>(float value){return __float2bfloat16_rn(value);}
template<>__device__ __forceinline__ __half a16_round<__half>(float value){return __float2half_rn(value);}
// Preserve the native output rounding of a double contraction. In particular,
// FP64 -> FP32 -> FP16 can move a value across an FP16 midpoint.
template<class T>__device__ __forceinline__ T a16_round(double value);
template<>__device__ __forceinline__ __half a16_round<__half>(double value){return __double2half(value);}
template<>__device__ __forceinline__ __nv_bfloat16 a16_round<__nv_bfloat16>(double value){return __float2bfloat16_rn(static_cast<float>(value));}
} // namespace ninfer::ops::detail
