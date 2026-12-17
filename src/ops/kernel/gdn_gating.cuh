#pragma once

// Elementwise GDN gate preparation; the projection Op also uses FP32 input and TP2 heads.
// Transcendentals use fp32 CUDA math functions, not polynomial approximations.

#include "ops/common/math.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops {

template <class Input, class Control = float>
__global__ void gdn_gating_kernel(const Input* a, const Input* b,
                                  const Control* A_log, const Control* dt_bias, float* g, float* beta,
                                  std::int64_t n, int heads) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        const int h    = static_cast<int>(i % heads);
        const float av = static_cast<float>(a[i]);
        const float bv = static_cast<float>(b[i]);
        if constexpr(std::is_same_v<Control,__nv_bfloat16>){
            const double value=static_cast<double>(av)+static_cast<double>(static_cast<float>(dt_bias[h]));
            const double sp=value>0?value+log1p(exp(-value)):log1p(exp(value));
            g[i]=static_cast<float>(-exp(static_cast<double>(static_cast<float>(A_log[h])))*sp);
            beta[i]=static_cast<float>(1./(1.+exp(-static_cast<double>(bv))));
            continue;
        }
        const float sp = softplus(av + static_cast<float>(dt_bias[h]));
        g[i]           = -expf(static_cast<float>(A_log[h])) * sp;
        beta[i]        = sigmoid(bv);
    }
}

} // namespace ninfer::ops
