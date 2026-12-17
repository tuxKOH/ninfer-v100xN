#pragma once

// Implements: include/ninfer/ops/rope.h
// Fixed matches: BF16 Qwen3.6 Text 24Q/4K and 16Q/2K at D/R=256/64, DFlash 32Q/8K and 16Q/2K at
// D/R=128/128, plus packed Vision 16Q/16K at D/R=72/72. One CTA owns one token and shares its
// rotary coefficients across heads.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

#ifdef NINFER_VOLTA_BUILD
#include "ops/kernel/rmsnorm.cuh"
#endif

namespace ninfer::ops {

__device__ __forceinline__ double2 rope_r64_coefficients(int position, int pair, float theta) {
    const double phase = static_cast<double>(position) *
        pow(static_cast<double>(theta), -static_cast<double>(pair * 2) / 64.);
    return make_double2(cos(phase), sin(phase));
}

// One logical lane per coefficient for the position and its four-token group.
__device__ __forceinline__ void stage_short_r64_position(int position, int lane, float theta,
    int* position_out, double2* coefficients) {
    if (lane == 0) *position_out = position;
    const int rotary_position = lane < 32 ? position : position & ~3;
    coefficients[lane] = rope_r64_coefficients(rotary_position, lane & 31, theta);
}

__device__ __forceinline__ void rope_fp16_r64_pair(double2 coefficients, __half low, __half high,
                                                   __half& low_out, __half& high_out) {
    const double cosine = coefficients.x, sine = coefficients.y;
    const double lo = __half2float(low), hi = __half2float(high);
    low_out = __double2half(lo * cosine - hi * sine);
    high_out = __double2half(lo * sine + hi * cosine);
}

enum class RopeKernelMode : std::int32_t {
    Text1D,
    DflashText1D,
    TextMrope,
    Vision2D,
};

inline constexpr int kRopeMaxHalf = 128;

static __device__ __constant__ float kTextRopeInvFrequency[32] = {
    1.000000000e+00F, 6.042963902e-01F, 3.651741273e-01F, 2.206734069e-01F, 1.333521432e-01F,
    8.058421878e-02F, 4.869675252e-02F, 2.942727176e-02F, 1.778279410e-02F, 1.074607828e-02F,
    6.493816316e-03F, 3.924189758e-03F, 2.371373706e-03F, 1.433012570e-03F, 8.659643234e-04F,
    5.232991147e-04F, 3.162277660e-04F, 1.910952975e-04F, 1.154781985e-04F, 6.978305849e-05F,
    4.216965034e-05F, 2.548296748e-05F, 1.539926526e-05F, 9.305720409e-06F, 5.623413252e-06F,
    3.398208329e-06F, 2.053525026e-06F, 1.240937761e-06F, 7.498942093e-07F, 4.531583638e-07F,
    2.738419634e-07F, 1.654817100e-07F,
};

static __device__ __constant__ double kDflashRopeInvFrequency[64] = {
    1.00000000000000000e+00, 7.77365030238775789e-01, 6.04296390238132863e-01,
    4.69758881670649164e-01, 3.65174127254837722e-01, 2.83873596475875456e-01,
    2.20673406908458991e-01, 1.71543789634287902e-01, 1.33352143216332403e-01,
    1.03663292843769794e-01, 8.05842187761481865e-02, 6.26433536656885587e-02,
    4.86967525165863113e-02, 3.78551524925863012e-02, 2.94272717620928173e-02,
    2.28757320031839559e-02, 1.77827941003892293e-02, 1.38237222735789964e-02,
    1.07460782832131743e-02, 8.35362546957826163e-03, 6.49381631576211298e-03,
    5.04806571666747105e-03, 3.92418975848453627e-03, 3.05052789026702539e-03,
    2.37137370566165538e-03, 1.84342299240911056e-03, 1.43301257023696268e-03,
    1.11397385999480246e-03, 8.65964323360065387e-04, 6.73170382414498242e-04,
    5.23299114681494734e-04, 4.06794432108304740e-04, 3.16227766016837939e-04,
    2.45824406892019762e-04, 1.91095297497044048e-04, 1.48550801717277505e-04,
    1.15478198468945822e-04, 8.97687132447314224e-05, 6.97830584859866353e-05,
    5.42469093701132573e-05, 4.21696503428582224e-05, 3.27812115139345850e-05,
    2.54829674797934641e-05, 1.98095677855033870e-05, 1.53992652605949185e-05,
    1.19708503049572999e-05, 9.30572040929699043e-06, 7.23394162736674728e-06,
    5.62341325190349121e-06, 4.37144481261108992e-06, 3.39820832894255927e-06,
    2.64164832038609264e-06, 2.05352502645714607e-06, 1.59633854428794220e-06,
    1.24093776075171953e-06, 9.64661619911199141e-07, 7.49894209332455848e-07,
    5.82941534713607427e-07, 4.53158363760081793e-07, 3.52269465147310129e-07,
    2.73841963426436139e-07, 2.12875166179637264e-07, 1.65481709994318135e-07,
    1.28639694493697462e-07,
};

static __device__ __constant__ float kVisionRopeInvFrequency[18] = {
    1.000000000e+00F, 5.994842503e-01F, 3.593813664e-01F, 2.154434690e-01F, 1.291549665e-01F,
    7.742636827e-02F, 4.641588834e-02F, 2.782559402e-02F, 1.668100537e-02F, 1.000000000e-02F,
    5.994842503e-03F, 3.593813664e-03F, 2.154434690e-03F, 1.291549665e-03F, 7.742636827e-04F,
    4.641588834e-04F, 2.782559402e-04F, 1.668100537e-04F,
};

template <RopeKernelMode Mode>
__device__ __forceinline__ void fixed_axis_frequency(int pair, int* axis, float* frequency) {
    if constexpr (Mode == RopeKernelMode::Vision2D) {
        *axis      = pair / 18;
        *frequency = kVisionRopeInvFrequency[pair % 18];
    } else if constexpr (Mode == RopeKernelMode::DflashText1D) {
        *axis      = 0;
        *frequency = static_cast<float>(kDflashRopeInvFrequency[pair]);
    } else {
        *axis      = Mode == RopeKernelMode::TextMrope ? pair % 3 : 0;
        *frequency = kTextRopeInvFrequency[pair];
    }
}

template <RopeKernelMode Mode>
__device__ __forceinline__ void fixed_sincos(const std::int32_t* positions, int tokens, int token,
                                             int pair, float* sine, float* cosine) {
    if constexpr (Mode == RopeKernelMode::DflashText1D) {
        constexpr double kInvTwoPi = 1.59154943091895336e-01;
        constexpr double kTwoPi    = 6.28318530717958648e+00;
        const double angle  = static_cast<double>(positions[token]) * kDflashRopeInvFrequency[pair];
        const double turns  = angle * kInvTwoPi;
        const float reduced = static_cast<float>(angle - nearbyint(turns) * kTwoPi);
        sincosf(reduced, sine, cosine);
    } else {
        int axis = 0;
        float frequency;
        fixed_axis_frequency<Mode>(pair, &axis, &frequency);
        const int position=positions[static_cast<std::int64_t>(axis)*tokens+token];
        if constexpr(Mode==RopeKernelMode::Text1D || Mode==RopeKernelMode::TextMrope){
            if(position>=262144){
                constexpr double inv_two_pi=1.59154943091895336e-01,two_pi=6.28318530717958648e+00;
                const double angle=static_cast<double>(position)*kDflashRopeInvFrequency[pair*2];
                sincosf(static_cast<float>(angle-nearbyint(angle*inv_two_pi)*two_pi),sine,cosine);
                return;
            }
        }
        const float angle =
            static_cast<float>(position) *
            frequency;
        sincosf(angle, sine, cosine);
    }
}

template <int HeadDim, int Half>
__device__ __forceinline__ void apply_rope_head(__nv_bfloat16* data, std::int64_t token_stride,
                                                int head, int token, int lane, float c0, float c1,
                                                float s0, float s1) {
    constexpr int kHalfPair = Half / 2;
    if (lane >= kHalfPair) { return; }
    const std::int64_t base =
        static_cast<std::int64_t>(token) * token_stride + static_cast<std::int64_t>(head) * HeadDim;
    auto* data2         = reinterpret_cast<__nv_bfloat162*>(data + base);
    const float2 first  = __bfloat1622float2(data2[lane]);
    const float2 second = __bfloat1622float2(data2[lane + kHalfPair]);
    data2[lane] = __floats2bfloat162_rn(first.x * c0 - second.x * s0, first.y * c1 - second.y * s1);
    data2[lane + kHalfPair] =
        __floats2bfloat162_rn(second.x * c0 + first.x * s0, second.y * c1 + first.y * s1);
}

// YaRN text rope. Deliberately a separate kernel rather than a mode/flag inside
// rope_fixed_kernel: the constant-table path above must keep emitting exactly the instructions it
// emits today (the tp1 gate is a bit-identity gate), and the only way to guarantee that is to
// leave its source, its parameter list, and therefore its codegen alone.
//
// Differences from rope_fixed_kernel's Text1D/TextMrope instantiations, and only these:
//   * the per-pair inverse frequency comes from `inv_frequency` (a device buffer of Half floats)
//     instead of kTextRopeInvFrequency;
//   * cos and sin are both multiplied by `mscale` before the rotation. That is where vLLM puts it
//     (`YaRNScalingRotaryEmbedding._compute_cos_sin_cache`: `cos = freqs.cos() * mscale;
//     sin = freqs.sin() * mscale`), and because the same shared cache serves every q and k head
//     (`MRotaryEmbedding.forward` applies one (cos, sin) pair to query_rot and key_rot alike),
//     the rotary subspace of q.k picks up mscale^2 while the 192 pass-through dimensions of the
//     256-wide head are untouched;
//   * head counts are runtime arguments, so one instantiation serves both the whole-model
//     geometries (24Q/4K, 16Q/2K) and the tp2 head-local shards (12Q/2K, 8Q/1K) as well as every
//     single-tensor head count. The loop bound is the only thing that was compile-time above.
template <RopeKernelMode Mode>
__global__ void rope_yarn_text_kernel(const std::int32_t* positions, __nv_bfloat16* q,
                                      __nv_bfloat16* k, std::int32_t q_heads, std::int32_t k_heads,
                                      std::int32_t tokens, std::int64_t q_token_stride,
                                      std::int64_t k_token_stride, const float* inv_frequency,
                                      float mscale) {
    static_assert(Mode == RopeKernelMode::Text1D || Mode == RopeKernelMode::TextMrope);
    constexpr int kHeadDim = 256;
    constexpr int kHalf    = 32;
    const int token        = static_cast<int>(blockIdx.x);
    if (token >= tokens) { return; }

    __shared__ float cos_cache[kHalf];
    __shared__ float sin_cache[kHalf];
    if (threadIdx.x < kHalf) {
        const int pair    = static_cast<int>(threadIdx.x);
        const int axis    = Mode == RopeKernelMode::TextMrope ? pair % 3 : 0;
        const float angle =
            static_cast<float>(positions[static_cast<std::int64_t>(axis) * tokens + token]) *
            inv_frequency[pair];
        float sine   = 0.0F;
        float cosine = 0.0F;
        sincosf(angle, &sine, &cosine);
        sin_cache[pair] = sine * mscale;
        cos_cache[pair] = cosine * mscale;
    }
    __syncthreads();

    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int warp        = static_cast<int>(threadIdx.x) >> 5;
    const int block_warps = static_cast<int>(blockDim.x) >> 5;
    float c0 = 0.0F, c1 = 0.0F, s0 = 0.0F, s1 = 0.0F;
    if (lane < kHalf / 2) {
        const int pair = lane * 2;
        c0             = cos_cache[pair];
        c1             = cos_cache[pair + 1];
        s0             = sin_cache[pair];
        s1             = sin_cache[pair + 1];
    }
    for (int combined_head = warp; combined_head < q_heads + k_heads;
         combined_head += block_warps) {
        if (combined_head < q_heads) {
            apply_rope_head<kHeadDim, kHalf>(q, q_token_stride, combined_head, token, lane, c0, c1,
                                             s0, s1);
        } else {
            apply_rope_head<kHeadDim, kHalf>(k, k_token_stride, combined_head - q_heads, token,
                                             lane, c0, c1, s0, s1);
        }
    }
}

template <RopeKernelMode Mode, int QHeads, int KHeads>
__global__ void rope_fixed_kernel(const std::int32_t* positions, __nv_bfloat16* q, __nv_bfloat16* k,
                                  std::int32_t tokens, std::int64_t q_token_stride,
                                  std::int64_t k_token_stride) {
    constexpr int kHeadDim = Mode == RopeKernelMode::Vision2D       ? 72
                             : Mode == RopeKernelMode::DflashText1D ? 128
                                                                    : 256;
    constexpr int kHalf    = Mode == RopeKernelMode::Vision2D       ? 36
                             : Mode == RopeKernelMode::DflashText1D ? 64
                                                                    : 32;
    const int token        = static_cast<int>(blockIdx.x);
    if (token >= tokens) { return; }

    __shared__ float cos_cache[kHalf];
    __shared__ float sin_cache[kHalf];
    if (threadIdx.x < kHalf) {
        const int pair = static_cast<int>(threadIdx.x);
        fixed_sincos<Mode>(positions, tokens, token, pair, &sin_cache[pair], &cos_cache[pair]);
    }
    __syncthreads();

    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int warp        = static_cast<int>(threadIdx.x) >> 5;
    const int block_warps = static_cast<int>(blockDim.x) >> 5;
    float c0 = 0.0F, c1 = 0.0F, s0 = 0.0F, s1 = 0.0F;
    if (lane < kHalf / 2) {
        const int pair = lane * 2;
        c0             = cos_cache[pair];
        c1             = cos_cache[pair + 1];
        s0             = sin_cache[pair];
        s1             = sin_cache[pair + 1];
    }
    for (int combined_head = warp; combined_head < QHeads + KHeads; combined_head += block_warps) {
        if (combined_head < QHeads) {
            apply_rope_head<kHeadDim, kHalf>(q, q_token_stride, combined_head, token, lane, c0, c1,
                                             s0, s1);
        } else {
            apply_rope_head<kHeadDim, kHalf>(k, k_token_stride, combined_head - QHeads, token, lane,
                                             c0, c1, s0, s1);
        }
    }
}

template <RopeKernelMode Mode, int QHeads, int KHeads, int HeadsPerBlock, bool ScalarPairs = false>
__global__ void rope_fixed_split_kernel(const std::int32_t* positions, __nv_bfloat16* q,
                                        __nv_bfloat16* k, std::int32_t tokens,
                                        std::int64_t q_token_stride, std::int64_t k_token_stride) {
    static_assert(Mode == RopeKernelMode::DflashText1D);
    constexpr int kHeadDim       = 128;
    constexpr int kHalf          = 64;
    constexpr int kCombinedHeads = QHeads + KHeads;
    constexpr int kHeadGroups    = (kCombinedHeads + HeadsPerBlock - 1) / HeadsPerBlock;
    const int token              = static_cast<int>(blockIdx.x) / kHeadGroups;
    const int head_group         = static_cast<int>(blockIdx.x) % kHeadGroups;
    if (token >= tokens) { return; }

    __shared__ float cos_cache[kHalf];
    __shared__ float sin_cache[kHalf];
    if (threadIdx.x < kHalf) {
        const int pair = static_cast<int>(threadIdx.x);
        fixed_sincos<Mode>(positions, tokens, token, pair, &sin_cache[pair], &cos_cache[pair]);
    }
    __syncthreads();

    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int local_head    = static_cast<int>(threadIdx.x) >> 5;
    const int combined_head = head_group * HeadsPerBlock + local_head;
    if (local_head >= HeadsPerBlock || combined_head >= kCombinedHeads) { return; }
    if constexpr (ScalarPairs) {
        // Preserve the generic scalar rotation's instruction association for
        // Qwen4's existing BF16 draft/context images while splitting heads.
        auto* data = combined_head < QHeads
            ? q + static_cast<std::int64_t>(token) * q_token_stride + combined_head * kHeadDim
            : k + static_cast<std::int64_t>(token) * k_token_stride +
                  (combined_head - QHeads) * kHeadDim;
        for (int pair = lane; pair < kHalf; pair += 32) {
            const float first = __bfloat162float(data[pair]);
            const float second = __bfloat162float(data[pair + kHalf]);
            const float c = cos_cache[pair], s = sin_cache[pair];
            data[pair] = __float2bfloat16_rn(first * c - second * s);
            data[pair + kHalf] = __float2bfloat16_rn(second * c + first * s);
        }
        return;
    }
    const int pair = lane * 2;
    const float c0 = cos_cache[pair];
    const float c1 = cos_cache[pair + 1];
    const float s0 = sin_cache[pair];
    const float s1 = sin_cache[pair + 1];
    if (combined_head < QHeads) {
        apply_rope_head<kHeadDim, kHalf>(q, q_token_stride, combined_head, token, lane, c0, c1, s0,
                                         s1);
    } else {
        apply_rope_head<kHeadDim, kHalf>(k, k_token_stride, combined_head - QHeads, token, lane, c0,
                                         c1, s0, s1);
    }
}

__device__ __forceinline__ void generic_axis_frequency(int axes, int head_dim, int rotary_dim,
                                                       int pair, int* axis, float* exponent) {
    if (axes == 2 && head_dim == 72 && rotary_dim == 72) {
        *axis           = pair / 18;
        const int local = pair % 18;
        *exponent       = -2.0F * static_cast<float>(local) / 36.0F;
    } else {
        *axis     = axes == 3 ? pair % 3 : 0;
        *exponent = -2.0F * static_cast<float>(pair) / static_cast<float>(rotary_dim);
    }
}

static __global__ void rope_generic_kernel(const std::int32_t* positions, std::int32_t axes,
                                           __nv_bfloat16* q, __nv_bfloat16* k,
                                           std::int32_t head_dim, std::int32_t rotary_dim,
                                           float theta, std::int32_t q_heads, std::int32_t k_heads,
                                           std::int32_t tokens, std::int64_t q_token_stride,
                                           std::int64_t k_token_stride) {
    const int token = static_cast<int>(blockIdx.x);
    if (token >= tokens) { return; }
    const int half = rotary_dim / 2;
    __shared__ float cos_cache[kRopeMaxHalf];
    __shared__ float sin_cache[kRopeMaxHalf];
    if (threadIdx.x < static_cast<unsigned>(half)) {
        const int pair = static_cast<int>(threadIdx.x);
        if (axes == 1 && head_dim == 128 && rotary_dim == 128 && theta == 1.0e7F) {
            fixed_sincos<RopeKernelMode::DflashText1D>(positions, tokens, token, pair,
                                                       &sin_cache[pair], &cos_cache[pair]);
        } else if(axes==1 && rotary_dim==64 && theta==1.0e7F &&
                   (head_dim==128 || positions[token]>=262144)){
            fixed_sincos<RopeKernelMode::DflashText1D>(positions,tokens,token,pair*2,
                &sin_cache[pair],&cos_cache[pair]);
        } else if(axes==3 && rotary_dim==64 && theta==1.0e7F){
            fixed_sincos<RopeKernelMode::TextMrope>(positions,tokens,token,pair,
                &sin_cache[pair],&cos_cache[pair]);
        } else {
            int axis       = 0;
            float exponent = 0.0F;
            generic_axis_frequency(axes, head_dim, rotary_dim, pair, &axis, &exponent);
            const float frequency = powf(theta, exponent);
            const float angle =
                static_cast<float>(positions[static_cast<std::int64_t>(axis) * tokens + token]) *
                frequency;
            sincosf(angle, &sin_cache[pair], &cos_cache[pair]);
        }
    }
    __syncthreads();

    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const int warp        = static_cast<int>(threadIdx.x) >> 5;
    const int block_warps = static_cast<int>(blockDim.x) >> 5;
    for (int combined_head = warp; combined_head < q_heads + k_heads;
         combined_head += block_warps) {
        const bool is_q             = combined_head < q_heads;
        const int head              = is_q ? combined_head : combined_head - q_heads;
        __nv_bfloat16* data         = is_q ? q : k;
        const std::int64_t stride_t = is_q ? q_token_stride : k_token_stride;
        const std::int64_t base     = static_cast<std::int64_t>(token) * stride_t +
                                  static_cast<std::int64_t>(head) * head_dim;
        for (int pair = lane; pair < half; pair += 32) {
            const float first        = __bfloat162float(data[base + pair]);
            const float second       = __bfloat162float(data[base + pair + half]);
            const float c            = cos_cache[pair];
            const float s            = sin_cache[pair];
            data[base + pair]        = __float2bfloat16_rn(first * c - second * s);
            data[base + pair + half] = __float2bfloat16_rn(second * c + first * s);
        }
    }
}

#ifdef NINFER_VOLTA_BUILD
__device__ __forceinline__ void rope_r64_sincos(int position, int pair, float theta,
                                                float* sine, float* cosine) {
    if(position>=262144 && theta==1e7F){
        constexpr double inv_two_pi=1.59154943091895336e-01,two_pi=6.28318530717958648e+00;
        const double angle=static_cast<double>(position)*kDflashRopeInvFrequency[pair*2];
        sincosf(static_cast<float>(angle-nearbyint(angle*inv_two_pi)*two_pi),sine,cosine);
        return;
    }
    const float frequency = powf(theta, -2.0F * static_cast<float>(pair) / 64.0F);
    sincosf(static_cast<float>(position) * frequency, sine, cosine);
}

static __global__ void prepare_rope_r64_image_kernel(const std::int32_t* positions,
                                                     float theta, float2* image) {
    const int token = blockIdx.x, pair = threadIdx.x;
    float2 value;
    rope_r64_sincos(positions[token], pair, theta, &value.x, &value.y);
    image[token * 32 + pair] = value;
}

// One warp owns a complete D256 head. The rotary halves occupy opposite half-warps,
// so the rounded BF16 norm can pass directly between the lanes that rotate it.
template <bool ReuseImage, int QHeads = 6, int KHeads = 1>
static __global__ void qk_rmsnorm_rope_tp4_kernel(
    const __nv_bfloat162* q, const __nv_bfloat162* k, const __nv_bfloat162* q_weight,
    const __nv_bfloat162* k_weight, const std::int32_t* positions, float theta, float eps,
    const float2* image, __nv_bfloat162* q_out, __nv_bfloat162* k_out) {
    constexpr int q_heads = QHeads, k_heads = KHeads, pairs = 128, rotary_pairs = 32;
    const int token = blockIdx.x / (q_heads + k_heads);
    const int head = blockIdx.x % (q_heads + k_heads);
    const int lane = threadIdx.x;
    const bool query = head < q_heads;
    const int row = query ? token * q_heads + head : token * k_heads + head - q_heads;
    const auto* input = (query ? q : k) + row * pairs;
    const auto* weight = query ? q_weight : k_weight;
    auto* output = (query ? q_out : k_out) + row * pairs;

    __shared__ float sines[rotary_pairs], cosines[rotary_pairs];
    if constexpr (!ReuseImage) {
        rope_r64_sincos(positions[token], lane, theta, &sines[lane], &cosines[lane]);
        __syncwarp();
    }

    float2 values[4];
    float sum = 0.0F;
#pragma unroll
    for (int item = 0; item < 4; ++item) {
        const float2 v = __bfloat1622float2(input[lane + item * 32]);
        values[item] = v;
        sum += v.x * v.x + v.y * v.y;
    }
    sum = warp_reduce_sum(sum);
    float inverse = lane == 0 ? rsqrtf(sum / 256.0F + eps) : 0.0F;
    inverse = __shfl_sync(kFullWarpMask, inverse, 0);
#pragma unroll
    for (int item = 0; item < 4; ++item) {
        const int pair = lane + item * 32;
        const float2 w = __bfloat1622float2(weight[pair]);
        const auto normalized = rmsnorm_output_pair<false>(
            rmsnorm_epilogue<RmsEpilogue::Offset>(values[item].x, inverse, w.x, 0.0F),
            rmsnorm_epilogue<RmsEpilogue::Offset>(values[item].y, inverse, w.y, 0.0F));
        if (item == 0) {
            const unsigned bits = *reinterpret_cast<const unsigned*>(&normalized);
            const unsigned peer = __shfl_xor_sync(kFullWarpMask, bits, 16);
            const auto a = __bfloat1622float2(normalized);
            const auto b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&peer));
            const int rotary = 2 * (lane & 15);
            const auto coefficients = [&](int pair) {
                if constexpr (ReuseImage) { return image[token * rotary_pairs + pair]; }
                else { return make_float2(sines[pair], cosines[pair]); }
            };
            const auto [s0, c0] = coefficients(rotary);
            const auto [s1, c1] = coefficients(rotary + 1);
            // Keep the cosine product fused in both halves, as in the
            // SM70 generic RoPE kernel after instruction selection.
            if (lane < 16) {
                output[pair] = __floats2bfloat162_rn(
                    __fmaf_rn(a.x, c0, -__fmul_rn(b.x, s0)),
                    __fmaf_rn(a.y, c1, -__fmul_rn(b.y, s1)));
            } else {
                output[pair] = __floats2bfloat162_rn(
                    __fmaf_rn(a.x, c0, __fmul_rn(b.x, s0)),
                    __fmaf_rn(a.y, c1, __fmul_rn(b.y, s1)));
            }
        } else {
            output[pair] = normalized;
        }
    }
}
#endif

} // namespace ninfer::ops
