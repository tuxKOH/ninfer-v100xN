// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "ninfer/ops/gated_residual_w16_tp2.h"
#include "core/device.h"

#include <cuda_fp16.h>
#include <cmath>
#include <stdexcept>

#if defined(NINFER_VOLTA_BUILD)
namespace ninfer::ops {
namespace {
using Scratch        = GatedResidualW16Tp2Scratch;
constexpr int hidden = 2048, streams = 4, max_rows = Scratch::rows, tiles = Scratch::tiles;
constexpr int latent_width = 256, local_parents = 2, packet_pages = Scratch::pages;
constexpr int branch_page               = tiles * max_rows * 4;
constexpr int latent_page               = max_rows * 32 + 4;
constexpr int mixed_page                = tiles * max_rows * local_parents;
constexpr int down_partial_packets      = Scratch::down_packets;
constexpr int injection_partial_packets = max_rows * tiles;
constexpr int parent_weight_packets     = 524288 * sizeof(half) / sizeof(uint4);
constexpr unsigned sentinel             = 0x7f7f7f7fU;

struct Args {
    const half* branch;
    half* residual;
    half* mixed;
    const half* prior;
    half* next;
    const half* norm;
    const uint4* down;
    const uint4* up;
    const half* injection;
    float4* squares;
    float* down_partials;
    float4* injection_partials;
    unsigned* state;
    uint4* local_branch;
    uint4* peer_branch;
    uint4* local_latent;
    uint4* peer_latent;
    uint4* local_mixed;
    uint4* peer_mixed;
    int rank, rows;
    float eps;
    bool multiplier;
};

__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0,
                                    uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
                   "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void push(uint4* p, uint4 value) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(value.x),
                 "r"(value.y), "r"(value.z), "r"(value.w)
                 : "memory");
}

// All finite FP16 words pass unchanged. Canonicalize this one NaN payload
// before publication so a complete packet can never be mistaken for an empty one.
__device__ __forceinline__ unsigned escape_nan(unsigned bits) {
    const unsigned match = __vcmpeq2(bits, sentinel);
    return (bits & ~match) | (0x7e007e00U & match);
}

__device__ __forceinline__ uint4 peer_packet(uint4 bits) {
    return make_uint4(escape_nan(bits.x), escape_nan(bits.y), escape_nan(bits.z),
                      escape_nan(bits.w));
}

__device__ __forceinline__ uint4 wait_packet(const uint4* p) {
    uint4 value;
    const auto start = clock64();
    unsigned polls   = 0;
    do {
        asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                     : "l"(p)
                     : "memory");
        if (((++polls & 0xffffu) == 0) && clock64() - start > 4000000000LL) __trap();
    } while ((__vcmpeq2(value.x, sentinel) | __vcmpeq2(value.y, sentinel) |
              __vcmpeq2(value.z, sentinel) | __vcmpeq2(value.w, sentinel)) != 0);
    return value;
}

__device__ __forceinline__ unsigned epoch(const unsigned* p) {
    unsigned value;
    asm volatile("ld.global.cg.u32 %0,[%1];" : "=r"(value) : "l"(p) : "memory");
    return value;
}

__device__ __forceinline__ void publish_partials(unsigned* p, unsigned expected) {
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned value;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0,[%1],1;"
                     : "=r"(value)
                     : "l"(p)
                     : "memory");
        if (static_cast<int>((value + 1) - expected) < 0) {
            const auto start = clock64();
            unsigned polls   = 0;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0,[%1];"
                             : "=r"(value)
                             : "l"(p)
                             : "memory");
                if (((++polls & 0xffffu) == 0) && clock64() - start > 4000000000LL) __trap();
            } while (static_cast<int>(value - expected) < 0);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ half finite_half(float x) {
    return __float2half_rn(fminf(fmaxf(x, -65504.F), 65504.F));
}

__device__ __forceinline__ float sigmoid(float x) { return 1.F / (1.F + __expf(-x)); }

__device__ __forceinline__ float quarter(half x) {
    return __half2float(__float2half_rn(__half2float(x) * .25F));
}

__device__ __forceinline__ int swizzle(int pair, int row, int stream) {
    return pair ^ ((row & 1) << 1) ^ ((row & 4) << 2) ^ ((stream << 3) & 0x1c);
}

__device__ __forceinline__ void contract(const half* activation, int first, const uint4* weights,
                                         float (&acc)[8]) {
#    pragma unroll
    for (int s = 0; s < 2; ++s) {
        const auto* input = reinterpret_cast<const uint4*>(activation + first + s * 16);
        const uint4 x0 = input[0], x1 = input[1];
        const uint4 w0 = __ldcs(weights + 64 * s), w1 = __ldcs(weights + 64 * s + 32);
        mma(acc, x0.x, x0.y, w0.x, w0.y);
        mma(acc, x0.z, x0.w, w0.z, w0.w);
        mma(acc, x1.x, x1.y, w1.x, w1.y);
        mma(acc, x1.z, x1.w, w1.z, w1.w);
    }
}

__device__ __forceinline__ void contract_loaded(const half* activation, int first,
                                                const uint4 (&weights)[4], float (&acc)[8]) {
#    pragma unroll
    for (int s = 0; s < 2; ++s) {
        const auto* input = reinterpret_cast<const uint4*>(activation + first + s * 16);
        const uint4 x0 = input[0], x1 = input[1];
        const uint4 w0 = weights[2 * s], w1 = weights[2 * s + 1];
        mma(acc, x0.x, x0.y, w0.x, w0.y);
        mma(acc, x0.z, x0.w, w0.z, w0.w);
        mma(acc, x1.x, x1.y, w1.x, w1.y);
        mma(acc, x1.z, x1.w, w1.z, w1.w);
    }
}

__device__ __forceinline__ void preload(const uint4* source, uint4 (&destination)[4]) {
#    pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4* weight = source + i * 32;
        auto& v             = destination[i];
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(weight)
                     : "memory");
    }
}

__device__ __forceinline__ void reduce_four(float (&values)[4]) {
#    pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
#    pragma unroll
        for (int stream = 0; stream < 4; ++stream)
            values[stream] += __shfl_xor_sync(0xffffffffU, values[stream], delta);
    }
}

__device__ __forceinline__ void global_inverse(const float4* squares, int row, float eps,
                                               float (&inverse)[4]) {
    const int lane  = threadIdx.x & 31;
    const float4 lo = __ldcg(squares + row * tiles + lane),
                 hi = __ldcg(squares + row * tiles + lane + 32);
    float sums[4]{lo.x + hi.x, lo.y + hi.y, lo.z + hi.z, lo.w + hi.w};
    reduce_four(sums);
    const float part = lane < 4 ? rsqrtf(sums[lane] * (1.F / hidden) + eps) : 0.F;
#    pragma unroll
    for (int stream = 0; stream < 4; ++stream)
        inverse[stream] = __shfl_sync(0xffffffffU, part, stream);
}

__device__ __forceinline__ uint4 eight_halves(unsigned bits) {
    const unsigned pair = bits | (__shfl_down_sync(0xffffffffU, bits, 1) << 16);
    return make_uint4(__shfl_sync(0xffffffffU, pair, 0), __shfl_sync(0xffffffffU, pair, 2),
                      __shfl_sync(0xffffffffU, pair, 4), __shfl_sync(0xffffffffU, pair, 6));
}

__global__ __launch_bounds__(512, 1) void mix_hc(Args a) {
    const int tile = blockIdx.x, thread = threadIdx.x, warp = thread >> 5, lane = thread & 31;
    const int channel = tile * 32 + lane, rows = a.rows;
    const unsigned sequence = epoch(a.state + 1) + 1;
    const int page          = sequence & (packet_pages - 1);
    // Every rank receives all preceding mixed packets before entering this
    // sequence. The peer therefore retired the page two sequences behind.
    const int reclaim     = (page + 2) & (packet_pages - 1);
    const unsigned target = sequence * 2 * tiles;
    constexpr uint4 empty{sentinel, sentinel, sentinel, sentinel};
    auto* incoming_branch = a.local_branch + page * branch_page + tile * max_rows * 4;
    auto* outgoing_branch = a.peer_branch + page * branch_page + tile * max_rows * 4;
    auto* latent          = a.local_latent + page * latent_page;
    auto* peer_latent     = a.peer_latent + page * latent_page;
    auto* incoming_mixed  = a.local_mixed + page * mixed_page + tile * max_rows * 2;
    auto* outgoing_mixed  = a.peer_mixed + page * mixed_page + tile * max_rows * 2;

    __shared__ alignas(16) half peer_branch[max_rows][32];
    __shared__ alignas(16) half image[max_rows][136];

    __shared__ union {
        struct {
            alignas(16) float2 down[2][4][max_rows][32];
            alignas(16) float injection[2][max_rows][4];
        } partial;

        alignas(16) float join[8][4][8];

        struct {
            alignas(16) half input[max_rows][latent_width + 8];
            alignas(16) float up[8][max_rows][33];
        } activation;
    } shared;

    // Load the first parent as the receiving warps exchange branch packets.
    uint4 early[4];
    if (warp >= 8) preload(a.down + (tile * 8 + warp - 8) * 128 + lane, early);
    const auto own_branch =
        a.branch && warp < rows ? __half2float(__ldg(a.branch + warp * hidden + channel)) : 0.F;
    if (a.branch && warp < rows && lane < 4) {
        const auto* input = reinterpret_cast<const uint4*>(a.branch + warp * hidden + tile * 32);
        push(outgoing_branch + warp * 4 + lane, peer_packet(__ldg(input + lane)));
    }
    if (a.branch && thread < rows * 4)
        reinterpret_cast<uint4*>(peer_branch)[thread] = wait_packet(incoming_branch + thread);

    half updated[4], norm[4];
    float normalized[4]{};
    uint2 old{};
    if (warp < rows) {
        if (a.branch) old = __ldg(reinterpret_cast<const uint2*>(a.prior + warp * 4));
#    pragma unroll
        for (int part = 0; part < 4; ++part) {
            updated[part] = a.residual[(warp * streams + part) * hidden + channel];
            norm[part]    = __ldg(a.norm + part * hidden + channel);
        }
    }
    __syncthreads();
    if (warp < max_rows) {
        if (warp < rows) {
            float gain = 0.F;
            if (a.branch && lane < 4) {
                const unsigned packed = (lane & 2) ? old.y : old.x;
                const auto logit =
                    __ushort_as_half(static_cast<unsigned short>(packed >> ((lane & 1) * 16)));
                gain = a.multiplier ? __half2float(logit)
                                    : 2.F * __half2float(__float2half_rn(sigmoid(quarter(logit))));
            }
            const float other  = a.branch ? __half2float(peer_branch[warp][lane]) : 0.F;
            const float branch = __half2float(finite_half(own_branch + other));
            float squares[4];
#    pragma unroll
            for (int part = 0; part < 4; ++part) {
                if (a.branch) {
                    const float multiplier = __shfl_sync(0xffffffffU, gain, part);
                    const half delta       = finite_half(branch * multiplier);
                    updated[part] = finite_half(__half2float(updated[part]) + __half2float(delta));
                    a.residual[(warp * streams + part) * hidden + channel] = updated[part];
                }
                const float value = __half2float(updated[part]);
                squares[part]     = value * value;
            }
            reduce_four(squares);
            if (lane == 0)
                a.squares[warp * tiles + tile] =
                    make_float4(squares[0], squares[1], squares[2], squares[3]);
        }
    }
    // Publish every complete residual tile before taking the full-stream RMS.
    // The second barrier below publishes FP32 down/injection partials.
    publish_partials(a.state,target-tiles);
    if(warp<max_rows){
        float inverse=0.F;
        if(warp<rows){
            float values[4];global_inverse(a.squares,warp,a.eps,values);
            if(lane<4)inverse=values[lane];
        }
#    pragma unroll
        for (int part = 0; part < 4; ++part) {
            const float rms = __shfl_sync(0xffffffffU, inverse, part);
            half word       = __float2half_rn(0.F);
            if (warp < rows) {
                const float scaled = __half2float(updated[part]) * rms;
                word               = finite_half(fmaf(scaled, __half2float(norm[part]), scaled));
            }
            if(warp<rows)normalized[part]=__half2float(word);
            image[warp][part * 32 + lane] = word;
        }
    }
    __syncthreads();

    const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0), quad = (lane >> 2) & 3;
    if (warp >= 8) {
        const int worker = warp - 8, part = worker & 3;
        const int even = ((lane & 16) ? 4 : 0) | (lane & 1), odd = even | 2;
        const int lo = (worker >> 2) * 16 + quad * 4 + ((lane >> 1) & 1), hi = lo + 2;
#    pragma unroll
        for (int parent = 0; parent < local_parents; ++parent) {
            const auto* weights =
                a.down + parent * parent_weight_packets + (tile * 8 + worker) * 128 + lane;
            float acc[8]{};
            if (parent == 0)
                contract_loaded(image[r8], part * 32, early, acc);
            else
                contract(image[r8], part * 32, weights, acc);
            if (even < rows) {
                shared.partial.down[parent][part][even][swizzle(lo, even, part)] =
                    make_float2(acc[0], acc[1]);
                shared.partial.down[parent][part][even][swizzle(hi, even, part)] =
                    make_float2(acc[4], acc[5]);
            }
            if (odd < rows) {
                shared.partial.down[parent][part][odd][swizzle(lo, odd, part)] =
                    make_float2(acc[2], acc[3]);
                shared.partial.down[parent][part][odd][swizzle(hi, odd, part)] =
                    make_float2(acc[6], acc[7]);
            }
        }
    } else {
        const int part = warp & 3, first = (warp >> 2) * 4;
#    pragma unroll
        for (int parent = 0; parent < local_parents; ++parent) {
            const float weight =
                __half2float(__ldg(a.injection + parent * 8192 + (tile * 4 + part) * 32 + lane));
            for (int row = first; row < min(rows, first + 4); ++row) {
                float dot = __half2float(image[row][part * 32 + lane]) * weight;
#    pragma unroll
                for (int delta = 16; delta > 0; delta >>= 1)
                    dot += __shfl_xor_sync(0xffffffffU, dot, delta);
                if (lane == 0)
                    shared.partial.injection[parent][row][part] =
                        dot;
            }
        }
    }
    __syncthreads();
    if (warp < rows) {
        const int block = lane >> 2, stream = lane & 3, slot = warp * 8 + block;
        const int swizzled = block ^ (warp & 4) ^ ((stream << 1) & 7);
#    pragma unroll
        for (int parent = 0; parent < local_parents; ++parent) {
            const auto* value=reinterpret_cast<const float4*>(
                &shared.partial.down[parent][stream][warp][swizzled*4]);
            auto* destination=reinterpret_cast<float4*>(a.down_partials+
                (parent*down_partial_packets+(slot*tiles+(tile^slot))*4+stream)*8);
            destination[0]=value[(warp&1)?1:0];
            destination[1]=value[(warp&1)?0:1];
        }
    }
    if (thread < rows) {
#    pragma unroll
        for (int parent = 0; parent < local_parents; ++parent)
            a.injection_partials[parent * injection_partial_packets + thread * tiles + tile] =
                *reinterpret_cast<const float4*>(&shared.partial.injection[parent][thread][0]);
    }
    publish_partials(a.state, target);

    // Overlap the next packed weight image with the latent reduction/exchange.
    if (warp >= 8) preload(a.up + (tile * 8 + warp - 8) * 128 + lane, early);

    // Each CTA finishes two existing eight-coordinate latent packets. Both
    // consume the original Stage-4 association over 64 partials and 4 streams.
    const int latent_row = tile >> 3, block = tile & 7;
#    pragma unroll
    for (int parent = 0; parent < local_parents; ++parent) {
        if (warp < 8 && latent_row < rows) {
            const auto* source=reinterpret_cast<const float4*>(a.down_partials+
                (parent*down_partial_packets+tile*tiles*4+(thread^(latent_row*8*4)))*8);
            const float4 packed[2]={__ldcg(source),__ldcg(source+1)};
            const auto* values=reinterpret_cast<const float*>(packed);
            float part[8];
#    pragma unroll
            for(int k=0;k<8;++k)part[k]=values[k];
#    pragma unroll
            for (int delta = 4; delta <= 16; delta <<= 1) {
#    pragma unroll
                for (int k = 0; k < 8; ++k) part[k] += __shfl_xor_sync(0xffffffffU, part[k], delta);
            }
            if (lane < 4) {
                *reinterpret_cast<float4*>(&shared.join[warp][lane][0]) =
                    make_float4(part[0], part[1], part[2], part[3]);
                *reinterpret_cast<float4*>(&shared.join[warp][lane][4]) =
                    make_float4(part[4], part[5], part[6], part[7]);
            }
        }
        __syncthreads();
        if (warp == 0 && latent_row < rows) {
            unsigned bits = 0;
            if (lane < 8) {
                float total = 0.F;
#    pragma unroll
                for (int stream = 0; stream < 4; ++stream) {
                    const float partial =
                        (shared.join[0][stream][lane] + shared.join[1][stream][lane]) +
                        (shared.join[2][stream][lane] + shared.join[3][stream][lane]) +
                        (shared.join[4][stream][lane] + shared.join[5][stream][lane]) +
                        (shared.join[6][stream][lane] + shared.join[7][stream][lane]);
                    total += partial;
                }
                const float x = quarter(finite_half(total));
                bits          = __half_as_ushort(__float2half_rn(x * sigmoid(x)));
            }
            const auto packet = peer_packet(eight_halves(bits));
            if (lane == 0) {
                const int offset = latent_row * 32 + (a.rank * 2 + parent) * 8 + block;
                push(latent + offset, packet);
                push(peer_latent + offset, packet);
            }
        }
        __syncthreads();
    }

    if (warp < rows) {
        if (tile == tiles - 1) {
#    pragma unroll
            for (int parent = 0; parent < local_parents; ++parent) {
                const auto* partial =
                    a.injection_partials + parent * injection_partial_packets + warp * tiles;
                const float4 lo = __ldcg(partial + lane), hi = __ldcg(partial + lane + 32);
                const auto* x = reinterpret_cast<const float*>(&lo);
                const auto* y = reinterpret_cast<const float*>(&hi);
                float sums[4];
#    pragma unroll
                for (int stream = 0; stream < 4; ++stream)
                    sums[stream] = x[stream]+y[stream];
                reduce_four(sums);
                float score = 0.F;
#    pragma unroll
                for (int stream = 0; stream < 4; ++stream)
                    score += sums[stream];
                // A separate packet per parent contains up to eight token logits.
                if (lane == 0) image[parent][warp] = finite_half(score);
            }
        }
        const uint4 row = wait_packet(latent + warp * 32 + lane);
        *reinterpret_cast<uint4*>(&shared.activation.input[warp][lane * 8]) = row;
    } else if (warp < max_rows) {
        *reinterpret_cast<uint4*>(&shared.activation.input[warp][lane * 8]) =
            make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    if (tile == tiles - 1 && warp == 8 && lane < local_parents) {
        const int id = a.rank * 2 + lane;
        if (rows < max_rows)
            for (int row = rows; row < max_rows; ++row) image[lane][row] = __float2half_rn(0.F);
        const auto packet = peer_packet(*reinterpret_cast<const uint4*>(&image[lane][0]));
        push(latent + max_rows * 32 + id, packet);
        push(peer_latent + max_rows * 32 + id, packet);
    }

#    pragma unroll
    for (int parent = 0; parent < local_parents; ++parent) {
        if (warp >= 8) {
            const int worker = warp - 8;
            const auto* weight =
                a.up + parent * parent_weight_packets + (tile * 8 + worker) * 128 + lane;
            float acc[8]{};
            if (parent == 0)
                contract_loaded(shared.activation.input[r8], worker * 32, early, acc);
            else
                contract(shared.activation.input[r8], worker * 32, weight, acc);
#    pragma unroll
            for (int element = 0; element < 8; ++element) {
                const int row = (element & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
                const int col =
                    quad * 8 + (element & 1) + (((lane >> 1) & 1) << 1) + ((element >> 2) << 2);
                shared.activation.up[worker][row][col] = acc[element];
            }
        }
        __syncthreads();
        if (warp < rows) {
            const auto& p = shared.activation.up;
            const float logit =
                (p[0][warp][lane] + p[1][warp][lane]) + (p[2][warp][lane] + p[3][warp][lane]) +
                (p[4][warp][lane] + p[5][warp][lane]) + (p[6][warp][lane] + p[7][warp][lane]);
            const float gate =
                __half2float(__float2half_rn(sigmoid(__half2float(finite_half(logit)))));
            const int id = a.rank * 2 + parent, sub = lane & 7;
            float value = 0.F;
#    pragma unroll
            for (int stream = 0; stream < 4; ++stream) {
                const float factor = __shfl_sync(0xffffffffU, gate, stream * 8 + sub);
                if ((lane >> 3) == id)
                    value += __half2float(__float2half_rn(factor * normalized[stream]));
            }
            // Broadcast our eight selected columns to lanes [0,8), then
            // publish complete FP16 packets. No additional cast or sum.
            const unsigned bits = __half_as_ushort(__float2half_rn(value * .25F));
            const auto packet =
                peer_packet(eight_halves(__shfl_sync(0xffffffffU, bits, id * 8 + sub)));
            if (lane == 0) {
                reinterpret_cast<uint4*>(a.mixed)[warp * (hidden / 8) + tile * 4 + id] = packet;
                push(outgoing_mixed + warp * 2 + parent, packet);
            }
        }
        __syncthreads();
    }
    if (thread < rows * 2) {
        const int row = thread / 2, parent = thread & 1, id = (a.rank ^ 1) * 2 + parent;
        const auto packet = wait_packet(incoming_mixed + thread);
        reinterpret_cast<uint4*>(a.mixed)[row * (hidden / 8) + tile * 4 + id] = packet;
    }
    if (tile == tiles - 1 && warp == 8 && lane < 4) {
        const auto gates   = wait_packet(latent + max_rows * 32 + lane);
        const auto* values = reinterpret_cast<const half*>(&gates);
        for (int row = 0; row < rows; ++row) a.next[row * 4 + lane] = values[row];
    }
    if (thread < max_rows * 4)
        push(a.local_branch + reclaim * branch_page + tile * max_rows * 4 + thread, empty);
    if (thread < max_rows * 2)
        push(a.local_mixed + reclaim * mixed_page + tile * max_rows * 2 + thread, empty);
    const int latent_word = tile + thread * tiles;
    if (latent_word < latent_page)
        push(a.local_latent + reclaim * latent_page + latent_word, empty);

    if (tile == 0 && thread == 0) a.state[1] = sequence;
}

bool tensor_shape(const Tensor& tensor, int width, int rows = 1, std::size_t alignment = 16) {
    return tensor.data && tensor.dtype == DType::FP16 && tensor.is_contiguous() &&
           tensor.ne[0] == width && tensor.ne[1] == rows && tensor.ne[2] == 1 &&
           tensor.ne[3] == 1 && reinterpret_cast<std::uintptr_t>(tensor.data) % alignment == 0;
}

bool scratch_span(const DeviceSpan& span, std::size_t bytes, std::size_t alignment = 16) {
    return span.data && span.bytes >= bytes &&
           reinterpret_cast<std::uintptr_t>(span.data) % alignment == 0;
}

bool scratch_valid(const Scratch& scratch) {
    return scratch_span(scratch.squares, Scratch::square_bytes) &&
           scratch_span(scratch.partials, Scratch::partial_bytes) &&
           scratch_span(scratch.state, Scratch::state_bytes, alignof(unsigned)) &&
           scratch_span(scratch.branch_packets, Scratch::branch_bytes) &&
           scratch_span(scratch.latent_packets, Scratch::latent_bytes) &&
           scratch_span(scratch.mixed_packets, Scratch::mixed_bytes);
}

void validate_batch(const GatedResidualW16Tp2Batch& batch, int rows, bool has_branch) {
    if (!batch.weights || !batch.scratch || !scratch_valid(*batch.scratch))
        throw std::invalid_argument("TP2 W16 requires bound weights and per-rank packet scratch");
    const auto& weights = *batch.weights;
    if (!tensor_shape(weights.norm, 8192) || !tensor_shape(weights.down, 524288, 2) ||
        !tensor_shape(weights.up, 524288, 2) || !tensor_shape(weights.injection, 8192, 2) ||
        !tensor_shape(batch.residual, 8192, rows) || !tensor_shape(batch.mixed, 2048, rows) ||
        !tensor_shape(batch.next_injection, 4, rows, 8) || has_branch != bool(batch.branch.data) ||
        (has_branch && (!tensor_shape(batch.branch, 2048, rows) ||
                        !tensor_shape(batch.previous_injection, 4, rows, 8))))
        throw std::invalid_argument(
            "TP2 W16 requires matching FP16 rows and two adjacent packed shards");
}
} // namespace

void require_gated_residual_w16_tp2(const ExecutionContext& execution) {
    if (execution.device_count != 2)
        throw std::invalid_argument("W16 HC requires two physical SM70 ranks");
    for (int r = 0; r < 2; ++r) {
        const auto& device = *execution.dev[r];
        int blocks = 0, reachable = 0;
        CUDA_CHECK(cudaSetDevice(device.device));
        CUDA_CHECK(
            cudaDeviceCanAccessPeer(&reachable, device.device, execution.dev[r ^ 1]->device));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, mix_hc, 512, 0));
        if (device.sm() != 70 || !reachable || device.props.multiProcessorCount * blocks < tiles)
            throw std::invalid_argument(
                "W16 HC requires peer access and 64 simultaneously resident CTAs");
    }
}

void reset_gated_residual_w16_tp2_packets(const GatedResidualW16Tp2Scratch& scratch,
                                          cudaStream_t stream) {
    if (!scratch_valid(scratch)) throw std::invalid_argument("invalid TP2 W16 packet scratch");
    CUDA_CHECK(cudaMemsetAsync(scratch.state.data, 0, scratch.state.bytes, stream));
    for (const auto packet :
         {scratch.branch_packets, scratch.latent_packets, scratch.mixed_packets})
        CUDA_CHECK(cudaMemsetAsync(packet.data, 0x7f, packet.bytes, stream));
}

void gated_residual_mix_w16_tp2(const std::array<GatedResidualW16Tp2Batch, 2>& ranks,
                                bool input_is_multiplier, float epsilon,
                                const ExecutionContext& execution) {
    const int rows = ranks[0].residual.ne[1];
    if (execution.device_count != 2 || rows < 1 || rows > max_rows ||
        !(epsilon > 0 && std::isfinite(epsilon)))
        throw std::invalid_argument("W16 TP2 HC has invalid rank or row extent");
    const bool has_branch = ranks[0].branch.data != nullptr;
    for (const auto& batch : ranks) validate_batch(batch, rows, has_branch);
    for (int rank = 0; rank < 2; ++rank) {
        const auto& device  = *execution.dev[rank];
        const auto& batch   = ranks[rank];
        const auto& weights = *batch.weights;
        const auto& local   = *batch.scratch;
        const auto& peer    = *ranks[rank ^ 1].scratch;
        CUDA_CHECK(cudaSetDevice(device.device));
        mix_hc<<<tiles, 512, 0, device.stream>>>(
            Args{static_cast<const half*>(batch.branch.data),
                 static_cast<half*>(batch.residual.data),
                 static_cast<half*>(batch.mixed.data),
                 static_cast<const half*>(batch.previous_injection.data),
                 static_cast<half*>(batch.next_injection.data),
                 static_cast<const half*>(weights.norm.data),
                 static_cast<const uint4*>(weights.down.data),
                 static_cast<const uint4*>(weights.up.data),
                 static_cast<const half*>(weights.injection.data),
                 static_cast<float4*>(local.squares.data),
                 static_cast<float*>(local.partials.data),
                 reinterpret_cast<float4*>(static_cast<float*>(local.partials.data) +
                                          local_parents * down_partial_packets * 8),
                 static_cast<unsigned*>(local.state.data),
                 static_cast<uint4*>(local.branch_packets.data),
                 static_cast<uint4*>(peer.branch_packets.data),
                 static_cast<uint4*>(local.latent_packets.data),
                 static_cast<uint4*>(peer.latent_packets.data),
                 static_cast<uint4*>(local.mixed_packets.data),
                 static_cast<uint4*>(peer.mixed_packets.data),
                 rank,
                 rows,
                 epsilon,
                 input_is_multiplier});
        CUDA_CHECK(cudaGetLastError());
    }
}
} // namespace ninfer::ops
#else
namespace ninfer::ops {
void require_gated_residual_w16_tp2(const ExecutionContext&) {
    throw std::invalid_argument("TP2 W16 requires an SM70 build");
}

void reset_gated_residual_w16_tp2_packets(const GatedResidualW16Tp2Scratch&, cudaStream_t) {
    throw std::invalid_argument("TP2 W16 requires an SM70 build");
}

void gated_residual_mix_w16_tp2(const std::array<GatedResidualW16Tp2Batch, 2>&, bool, float,
                                const ExecutionContext&) {
    throw std::invalid_argument("TP2 W16 requires an SM70 build");
}
} // namespace ninfer::ops
#endif
