#pragma once

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"

namespace ninfer::ops::detail {

// Each logical split spans 512 input channels. Both launch shapes preserve
// the in-warp accumulation and the final sum in logical split order.
template <int Heads, int Tokens = 1, int PhysicalWarps = 10>
__device__ __forceinline__ void bf16_gdn_control_exact(
    int head, int first_token, const __nv_bfloat16* x, const __nv_bfloat16* a_weight,
    const __nv_bfloat16* b_weight, const float* A_log, const float* dt_bias,
    float* g, float* beta) {
    constexpr int kK = 5120;
    constexpr int kSmallTKSlice = 512;
    constexpr int kSmallTSplits = kK / kSmallTKSlice;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, physical = tid >> 5;
    __shared__ float partial[2][Tokens][kSmallTSplits];
#pragma unroll
    for (int split = physical; split < kSmallTSplits; split += PhysicalWarps) {
        float a[Tokens]{}, b[Tokens]{};
#pragma unroll
        for (int vec = lane; vec < 64; vec += 32) {
            const int k = split * kSmallTKSlice + vec * 8;
            const uint4 av = load_vec<uint4>(a_weight + head * kK + k);
            const uint4 bv = load_vec<uint4>(b_weight + head * kK + k);
            const auto* ap = reinterpret_cast<const unsigned*>(&av);
            const auto* bp = reinterpret_cast<const unsigned*>(&bv);
#pragma unroll
            for (int token = 0; token < Tokens; ++token) {
                const uint4 xv = load_vec<uint4>(x + (first_token + token) * kK + k);
                const auto* xp = reinterpret_cast<const unsigned*>(&xv);
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const auto xf = bf16x2_bits_to_float2(xp[pair]);
                    const auto af = bf16x2_bits_to_float2(ap[pair]);
                    const auto bf = bf16x2_bits_to_float2(bp[pair]);
                    a[token] = fmaf(af.x, xf.x, a[token]);
                    a[token] = fmaf(af.y, xf.y, a[token]);
                    b[token] = fmaf(bf.x, xf.x, b[token]);
                    b[token] = fmaf(bf.y, xf.y, b[token]);
                }
            }
        }
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            const float sum_a = warp_reduce_sum(a[token]);
            const float sum_b = warp_reduce_sum(b[token]);
            if (lane == 0) {
                partial[0][token][split] = sum_a;
                partial[1][token][split] = sum_b;
            }
        }
    }
    __syncthreads();
    if (tid < Tokens) {
        float sum_a = 0.0F, sum_b = 0.0F;
#pragma unroll
        for (int s = 0; s < kSmallTSplits; ++s) {
            sum_a += partial[0][tid][s];
            sum_b += partial[1][tid][s];
        }
        const int index = (first_token + tid) * Heads + head;
        g[index] = -expf(A_log[head]) * softplus(sum_a + dt_bias[head]);
        beta[index] = sigmoid(sum_b);
    }
}

} // namespace ninfer::ops::detail
