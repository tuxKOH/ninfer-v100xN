#include "ops/linear_attention/gated_delta_net/launch.h"
#include "core/device.h"
#include "core/layout.h"

#include <cuda_bf16.h>
#include "ops/common/a16.cuh"
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::detail::gated_delta_net {
namespace {
template<class A16>using NativeAcc=std::conditional_t<std::is_same_v<A16,__half>,float,double>;
struct Scratch {DeviceSpan q,k,control;};
template<class Allocator>Scratch allocate(Allocator& arena,int qh,int vh,int tokens){
    Scratch out;
    out.q=arena.alloc_bytes(static_cast<std::size_t>(tokens)*qh*128*sizeof(double));
    out.k=arena.alloc_bytes(static_cast<std::size_t>(tokens)*qh*128*sizeof(double));
    out.control=arena.alloc_bytes(static_cast<std::size_t>(tokens)*vh*2*sizeof(double));
    return out;
}

// All value rows share normalized Q/K and gate controls. Prepare them once
// across tokens, preserving the direct recurrence's FP64 reduction/normalization.
template<class A16>
__global__ void prepare_native_qk(const A16* q,const A16* k,
    NativeAcc<A16>* normalized_q,NativeAcc<A16>* normalized_k,int rows){
    const int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    if(row>=rows)return;
    const auto offset=static_cast<std::int64_t>(row)*128+lane*4;
    double query[4],key[4],qs=0,ks=0;
#pragma unroll
    for(int c=0;c<4;++c){
        query[c]=detail::a16_value(q[offset+c]);key[c]=detail::a16_value(k[offset+c]);
        qs+=query[c]*query[c];ks+=key[c]*key[c];
    }
    for(int d=16;d;d/=2){qs+=__shfl_xor_sync(0xffffffffU,qs,d);ks+=__shfl_xor_sync(0xffffffffU,ks,d);}
    const double qi=1./sqrt(qs+1e-6),ki=1./sqrt(ks+1e-6);
#pragma unroll
    for(int c=0;c<4;++c){normalized_q[offset+c]=query[c]*qi;normalized_k[offset+c]=key[c]*ki;}
}

template<class Acc>
__global__ void prepare_native_controls(const float* g,const float* beta,Acc* controls,int count){
    const int index=blockIdx.x*128+threadIdx.x;
    if(index<count){controls[index*2]=exp(static_cast<double>(g[index]));controls[index*2+1]=beta[index];}
}

// BF16 input retains the original FP64 contractions and FP32 state casts.
template<int Values>
__global__ __launch_bounds__(128,4) void recurrent_native_prefill_bf16(
    const double* q, const double* k, const __nv_bfloat16* v, const double* control,
    const float* state_in, float* state_out, __nv_bfloat16* out,
    int tokens, int query_heads, int value_heads, float scale) {
    const int head = blockIdx.x;
    const int first_row = (blockIdx.y * 4 + threadIdx.x / 32) * Values;
    const int lane = threadIdx.x & 31;
    const auto offset = (static_cast<std::int64_t>(head) * 128 + first_row) * 128 + lane * 4;
    float state[Values][4];
#pragma unroll
    for (int row = 0; row < Values; ++row) {
        const auto initial = __ldg(reinterpret_cast<const float4*>(state_in + offset + row * 128));
        state[row][0] = initial.x;
        state[row][1] = initial.y;
        state[row][2] = initial.z;
        state[row][3] = initial.w;
    }
    for (int token = 0; token < tokens; ++token) {
        const auto qk = (static_cast<std::int64_t>(token) * query_heads + head / 2) * 128 + lane * 4;
        const auto gate = static_cast<std::int64_t>(token) * value_heads + head;
        const auto q0 = __ldg(reinterpret_cast<const double2*>(q + qk));
        const auto q1 = __ldg(reinterpret_cast<const double2*>(q + qk + 2));
        const auto k0 = __ldg(reinterpret_cast<const double2*>(k + qk));
        const auto k1 = __ldg(reinterpret_cast<const double2*>(k + qk + 2));
        const double query[4]{q0.x, q0.y, q1.x, q1.y};
        const double key[4]{k0.x, k0.y, k1.x, k1.y};
        const double decay = control[gate * 2], blend = control[gate * 2 + 1];
        double predicted[Values]{}, delta[Values], result[Values]{};
#pragma unroll
        for (int col = 0; col < 4; ++col) {
#pragma unroll
            for (int row = 0; row < Values; ++row) {
                predicted[row] += (static_cast<double>(state[row][col]) * decay) * key[col];
            }
        }
        for (int d = 16; d; d /= 2) {
#pragma unroll
            for (int row = 0; row < Values; ++row) {
                predicted[row] += __shfl_xor_sync(0xffffffffU, predicted[row], d);
            }
        }
#pragma unroll
        for (int row = 0; row < Values; ++row) {
            const double value = detail::a16_value(v[gate * 128 + first_row + row]);
            delta[row] = (value - predicted[row]) * blend;
        }
#pragma unroll
        for (int col = 0; col < 4; ++col) {
#pragma unroll
            for (int row = 0; row < Values; ++row) {
                state[row][col] = static_cast<float>(
                    static_cast<double>(state[row][col]) * decay + delta[row] * key[col]);
                result[row] += static_cast<double>(state[row][col]) * query[col];
            }
        }
        for (int d = 16; d; d /= 2) {
#pragma unroll
            for (int row = 0; row < Values; ++row) {
                result[row] += __shfl_xor_sync(0xffffffffU, result[row], d);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int row = 0; row < Values; ++row) {
                out[gate * 128 + first_row + row] = detail::a16_round<__nv_bfloat16>(result[row] * scale);
            }
        }
    }
#pragma unroll
    for (int row = 0; row < Values; ++row) {
        *reinterpret_cast<float4*>(state_out + offset + row * 128) =
            make_float4(state[row][0], state[row][1], state[row][2], state[row][3]);
    }
}

// FP16 prefill assigns each half warp one value row. A CTA shares the
// prepared Q/K, value and gate words across eight value rows at a time.
__global__ __launch_bounds__(128,3) void recurrent_native_prefill_fp16(
    const float* q, const float* k, const __half* v, const float* controls,
    const float* state_in, float* state_out, __half* output, int tokens,
    int query_heads, int value_heads, float scale) {
    constexpr int threads = 128, rows = 8, stage = 32;
    __shared__ __align__(16) float query_tile[stage][128], key_tile[stage][128];
    __shared__ __align__(8) float2 control_tile[stage];
    __shared__ __half value_tile[stage][rows];
    const int head = blockIdx.x;
    const int subgroup = threadIdx.x / 16;
    const int owned_row = blockIdx.y * rows + subgroup;
    const int column = (threadIdx.x % 16) * 4;
    const auto state_offset = (head * 128 + owned_row) * 128 + column;
    float state[2][4];
    for (int limb = 0; limb < 2; ++limb) {
        const auto initial = __ldg(reinterpret_cast<const float4*>(state_in + state_offset + 64 * limb));
        state[limb][0] = initial.x;
        state[limb][1] = initial.y;
        state[limb][2] = initial.z;
        state[limb][3] = initial.w;
    }
    for (int token = 0; token < tokens; token += stage) {
        __syncthreads();
        for (int vector = threadIdx.x; vector < stage * 32; vector += threads) {
            const int staged = vector / 32;
            const int d = vector % 32 * 4;
            if (token + staged < tokens) {
                const auto address = ((token + staged) * query_heads + head / 2) * 128 + d;
                *reinterpret_cast<float4*>(query_tile[staged] + d) =
                    __ldg(reinterpret_cast<const float4*>(q + address));
                *reinterpret_cast<float4*>(key_tile[staged] + d) =
                    __ldg(reinterpret_cast<const float4*>(k + address));
            }
        }
        if (threadIdx.x < stage && token + threadIdx.x < tokens) {
            const auto address = ((token + threadIdx.x) * value_heads + head) * 2;
            control_tile[threadIdx.x] = __ldg(reinterpret_cast<const float2*>(controls + address));
        }
        for (int item = threadIdx.x; item < stage * rows; item += threads) {
            const int staged = item / rows;
            const int row = item % rows;
            if (token + staged < tokens) {
                const auto address = ((token + staged) * value_heads + head) * 128 + blockIdx.y * rows + row;
                value_tile[staged][row] = __ldg(v + address);
            }
        }
        __syncthreads();
        const int count=min(stage,tokens-token);
#pragma unroll 4
        for (int local=0;local<count;++local) {
            float key[2][4];
            float partial[2]{};
            const float2 control = control_tile[local];
    #pragma unroll
            for (int limb = 0; limb < 2; ++limb) {
                const auto value = *reinterpret_cast<const float4*>(key_tile[local] + column + limb * 64);
                key[limb][0] = value.x;
                key[limb][1] = value.y;
                key[limb][2] = value.z;
                key[limb][3] = value.w;
    #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    state[limb][d] = __fmul_rn(state[limb][d], control.x);
                    partial[limb] = __fmaf_rn(state[limb][d], key[limb][d], partial[limb]);
                }
            }
            // The two private FP32 dot partials are the original XOR16 pair.
            // Complete its original reduction tree within the half warp.
            float predicted = partial[0] + partial[1];
    #pragma unroll
            for (int delta = 8; delta; delta /= 2) {
                predicted += __shfl_xor_sync(0xffffffffU, predicted, delta, 16);
            }
            const float update = __fmul_rn(
                __fsub_rn(__half2float(value_tile[local][subgroup]), predicted), control.y);
            float readout[2]{};
    #pragma unroll
            for (int limb = 0; limb < 2; ++limb) {
                const auto point = *reinterpret_cast<const float4*>(query_tile[local] + column + limb * 64);
                const float query[4]{point.x, point.y, point.z, point.w};
    #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    state[limb][d] = __fmaf_rn(update, key[limb][d], state[limb][d]);
                    readout[limb] = __fmaf_rn(state[limb][d], query[d], readout[limb]);
                }
            }
            float result = readout[0] + readout[1];
    #pragma unroll
            for (int delta = 8; delta; delta /= 2) {
                result += __shfl_xor_sync(0xffffffffU, result, delta, 16);
            }
            if (column == 0) {
                output[((token+local) * value_heads + head) * 128 + owned_row] = __float2half_rn(result * scale);
            }
        }
    }
#pragma unroll
    for (int limb = 0; limb < 2; ++limb) {
        *reinterpret_cast<float4*>(state_out + state_offset + 64 * limb) =
            make_float4(state[limb][0], state[limb][1], state[limb][2], state[limb][3]);
    }
}

} // namespace

std::size_t native_prefill_workspace_bytes(int qh,int vh,int tokens){
    WorkspaceLayoutBuilder layout;(void)allocate(layout,qh,vh,tokens);return layout.peak_bytes(1);
}

void launch_native_prefill(const Tensor& q,const Tensor& k,const Tensor& v,const Tensor& g,const Tensor& beta,
    float scale,const Tensor& state_in,Tensor& state_out,Tensor& out,void* workspace,std::size_t bytes,cudaStream_t stream){
    WorkspaceArena arena(DeviceSpan{workspace,bytes});
    const int qh=q.ne[1],vh=v.ne[1],tokens=q.ne[2];
    const auto scratch=allocate(arena,qh,vh,tokens);
    const auto launch=[&]<class A16>(){
    using Acc=NativeAcc<A16>;
    auto* nq=static_cast<Acc*>(scratch.q.data);auto* nk=static_cast<Acc*>(scratch.k.data);
    auto* controls=static_cast<Acc*>(scratch.control.data);
    prepare_native_qk<<<(tokens*qh+3)/4,128,0,stream>>>(static_cast<const A16*>(q.data),
        static_cast<const A16*>(k.data),nq,nk,tokens*qh);
    prepare_native_controls<<<(tokens*vh+127)/128,128,0,stream>>>(static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),controls,tokens*vh);
    if constexpr (std::is_same_v<A16,__half>) {
        recurrent_native_prefill_fp16<<<dim3(vh,16),128,0,stream>>>(
            nq,nk,static_cast<const A16*>(v.data),controls,static_cast<const float*>(state_in.data),
            static_cast<float*>(state_out.data),static_cast<A16*>(out.data),tokens,qh,vh,scale);
    } else {
        recurrent_native_prefill_bf16<2><<<dim3(vh,16),128,0,stream>>>(
            nq,nk,static_cast<const A16*>(v.data),controls,static_cast<const float*>(state_in.data),
            static_cast<float*>(state_out.data),static_cast<A16*>(out.data),tokens,qh,vh,scale);
    }
    };
    if(q.dtype==DType::FP16)launch.template operator()<__half>();else launch.template operator()<__nv_bfloat16>();
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail::gated_delta_net
