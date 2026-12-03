#pragma once

#include "ops/common/memory.cuh"
#include "ops/kernel/allreduce_packet_io.cuh"
#include "ops/kernel/rmsnorm.cuh"
#include "ops/launcher/allreduce.h"

#include <cuda/atomic>

namespace ninfer::ops::detail {

// Poll all inbound ranks together to avoid serial mailbox load latency.
// The transport slot and reset match the published TP4 packet route.
template <int Rank>
__device__ __forceinline__ Bf16x8Pack tp4_packet_row_parallel_receive(
    const Bf16x8Pack* input, Bf16x8Pack* local, int index, unsigned epoch, int channel_packs) {
    constexpr int First = Rank == 0 ? 1 : 0;
    constexpr int Second = Rank < 2 ? 2 : 1;
    constexpr int Third = Rank < 3 ? 3 : 2;
    auto* base = local + epoch * 4 * channel_packs + index;
    auto* first = base + First * channel_packs;
    auto* second = base + Second * channel_packs;
    auto* third = base + Third * channel_packs;
    auto own = load_vec<Bf16x8Pack>(input + index);
    auto* bits = reinterpret_cast<unsigned short*>(&own);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (bits[i] == 0xffffU) bits[i] = 0x7fc0U;
    }
    Bf16x8Pack a, b, c;
    bool ready;
    do {
        a = allreduce_packet_load(first);
        b = allreduce_packet_load(second);
        c = allreduce_packet_load(third);
        ready = allreduce_packet_ready(a) & allreduce_packet_ready(b) & allreduce_packet_ready(c);
    } while (!ready);

    const Bf16x8Pack rank0 = Rank == 0 ? own : a;
    const Bf16x8Pack rank1 = Rank == 1 ? own : (Rank == 0 ? a : b);
    const Bf16x8Pack rank2 = Rank == 2 ? own : (Rank < 2 ? b : c);
    const Bf16x8Pack rank3 = Rank == 3 ? own : c;
    Bf16x8Pack result;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const auto r0 = __bfloat1622float2(rank0.pair[pair]);
        const auto r1 = __bfloat1622float2(rank1.pair[pair]);
        const auto r2 = __bfloat1622float2(rank2.pair[pair]);
        const auto r3 = __bfloat1622float2(rank3.pair[pair]);
        result.pair[pair] = __floats2bfloat162_rn(
            __fadd_rn(__fadd_rn(__fadd_rn(r0.x, r1.x), r2.x), r3.x),
            __fadd_rn(__fadd_rn(__fadd_rn(r0.y, r1.y), r2.y), r3.y));
    }
    const uint4 sentinel{0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU};
    const auto empty = *reinterpret_cast<const Bf16x8Pack*>(&sentinel);
    allreduce_packet_store(first, empty);
    allreduce_packet_store(second, empty);
    allreduce_packet_store(third, empty);
    return result;
}

// Cooperative launch keeps all row partitions resident. The last one
// publishes the ordered RMS statistic while each partition keeps its own BF16 sums.
template <int Rank, RmsEpilogue Epilogue, bool Fp16Only, bool DualOutput, bool WideBlock = false>
__device__ __forceinline__ void tp4_packet_row_norm_part(
    Bf16x8Pack* buffer, const Bf16x8Pack* weight, Bf16x8Pack* normalized,
    Bf16x8Pack* fp16_image, Bf16x8Pack* inbox, unsigned* epochs,
    Tp4PacketRowNormScratch* scratch, int channel_packs, float eps, int part, int row) {
    static_assert(!Fp16Only || !DualOutput);
    constexpr int Parts = Tp4PacketRowNormScratch::kParts;
    constexpr int Threads = Tp4PacketRowNormScratch::kThreads;
    constexpr int PacksPerRow = Parts * Threads;
    const int tid = threadIdx.x;
    const bool live = !WideBlock || tid < Threads;
    const int pack = part * Threads + tid, index = row * PacksPerRow + pack;
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> ready(scratch->ready[row]);
    __shared__ unsigned generation;
    if (tid == 0) generation = ready.load(cuda::memory_order_relaxed) + 1;
    Bf16x8Pack w, value;
    auto* warp_squares = scratch->warp_squares[row];
    if (live) {
        // Issue the norm-weight load before waiting for the incoming packets.
        w = load_vec<Bf16x8Pack>(weight + pack);
        value = tp4_packet_row_parallel_receive<Rank>(
            buffer, inbox, index, epochs[index / 64] & 1U, channel_packs);
        store_vec(buffer + index, value);

        float sum = 0.0F;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const auto fp32 = __bfloat1622float2(value.pair[pair]);
            sum += fp32.x * fp32.x + fp32.y * fp32.y;
        }
#pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            sum += __shfl_xor_sync(0xffffffffU, sum, delta);
        }
        if ((tid & 31) == 0) warp_squares[pack / 32] = sum;
    }
    __shared__ bool last;
    __syncthreads();
    if (tid == 0) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrived(scratch->arrived[row]);
        last = arrived.fetch_add(1, cuda::memory_order_acq_rel) + 1 == Parts;
    }
    __syncthreads();

    __shared__ float inverse;
    if (last) {
        if (tid < 32) {
            float total = tid < Tp4PacketRowNormScratch::kWarpsPerRow ? warp_squares[tid] : 0.0F;
#pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                total += __shfl_down_sync(0xffffffffU, total, delta);
            }
            if (tid == 0) {
                inverse = rsqrtf(total / 5120.0F + eps);
                scratch->inverse[row] = inverse;
                cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrived(scratch->arrived[row]);
                arrived.store(0, cuda::memory_order_relaxed);
            }
        }
        if (tid < PacksPerRow / 64) epochs[row * (PacksPerRow / 64) + tid] ^= 1U;
        __syncthreads();
        if (tid == 0) ready.store(generation, cuda::memory_order_release);
    } else {
        if (tid == 0) {
            while (ready.load(cuda::memory_order_acquire) != generation) {}
            inverse = scratch->inverse[row];
        }
        __syncthreads();
    }

    if (live) {
        Bf16x8Pack rounded, image;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const auto fp32 = __bfloat1622float2(value.pair[pair]);
            const auto weights = __bfloat1622float2(w.pair[pair]);
            rounded.pair[pair] = __floats2bfloat162_rn(
                rmsnorm_epilogue<Epilogue>(fp32.x, inverse, weights.x, 0.0F),
                rmsnorm_epilogue<Epilogue>(fp32.y, inverse, weights.y, 0.0F));
            if constexpr (Fp16Only || DualOutput) {
                const auto represented = __bfloat1622float2(rounded.pair[pair]);
                const auto cast = __floats2half2_rn(represented.x, represented.y);
                image.pair[pair] = *reinterpret_cast<const __nv_bfloat162*>(&cast);
            }
        }
        store_vec(normalized + index, Fp16Only ? image : rounded);
        if constexpr (DualOutput) store_vec(fp16_image + index, image);
    }
}

// TP2 single-peer 128-bit receive + exact BF16 sum matching allreduce_packet_rmsnorm.
__device__ __forceinline__ Bf16x8Pack tp2_packet_row_parallel_receive(
    const Bf16x8Pack* input, Bf16x8Pack* local, int index, unsigned epoch, int channel_packs) {
    auto* peer_slot = local + epoch * channel_packs + index;
    const auto own = load_vec<Bf16x8Pack>(input + index);
    Bf16x8Pack peer;
    do {
        peer = allreduce_packet_load(peer_slot);
    } while (!allreduce_packet_ready(peer));
    Bf16x8Pack result;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const auto r0 = __bfloat1622float2(own.pair[pair]);
        const auto r1 = __bfloat1622float2(peer.pair[pair]);
        result.pair[pair] = __floats2bfloat162_rn(__fadd_rn(r0.x, r1.x), __fadd_rn(r0.y, r1.y));
    }
    const uint4 sentinel{0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU};
    const auto empty = *reinterpret_cast<const Bf16x8Pack*>(&sentinel);
    allreduce_packet_store(peer_slot, empty);
    return result;
}

template <RmsEpilogue Epilogue, bool Fp16Only, bool DualOutput, bool WideBlock = false>
__device__ __forceinline__ void tp2_packet_row_norm_part(
    Bf16x8Pack* buffer, const Bf16x8Pack* weight, Bf16x8Pack* normalized,
    Bf16x8Pack* fp16_image, Bf16x8Pack* inbox, unsigned* epochs,
    Tp4PacketRowNormScratch* scratch, int channel_packs, float eps, int part, int row) {
    static_assert(!Fp16Only || !DualOutput);
    constexpr int Parts = Tp4PacketRowNormScratch::kParts;
    constexpr int Threads = Tp4PacketRowNormScratch::kThreads;
    constexpr int PacksPerRow = Parts * Threads;
    const int tid = threadIdx.x;
    const bool live = !WideBlock || tid < Threads;
    const int pack = part * Threads + tid, index = row * PacksPerRow + pack;
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> ready(scratch->ready[row]);
    __shared__ unsigned generation;
    if (tid == 0) generation = ready.load(cuda::memory_order_relaxed) + 1;
    Bf16x8Pack w, value;
    if (live) {
        w = load_vec<Bf16x8Pack>(weight + pack);
        value = tp2_packet_row_parallel_receive(
            buffer, inbox, index, epochs[index / 64] & 1U, channel_packs);
        store_vec(buffer + index, value);

    }
    __shared__ bool last;
    __syncthreads();
    if (tid == 0) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrived(scratch->arrived[row]);
        last = arrived.fetch_add(1, cuda::memory_order_acq_rel) + 1 == Parts;
    }
    __syncthreads();

    __shared__ float inverse;
    if (last) {
        // All represented BF16 sums are visible after the acq_rel arrival chain.
        // Reproduce RMSNorm's 512 logical lanes even in a 128/256-thread CTA;
        // the published BF16->FP16 image then retains the same rounding result.
        __shared__ float norm_warps[16];
        if (tid < 128) {
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                const int logical = tid + group * 128;
                float sum = 0.0F;
#pragma unroll
                for (int k = 0; k < 5; ++k) {
                    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(buffer);
                    const auto v = __bfloat1622float2(pairs[row * 2560 + logical + k * 512]);
                    sum += v.x * v.x + v.y * v.y;
                }
                sum = ops::warp_reduce_sum(sum);
                if ((tid & 31) == 0) norm_warps[logical / 32] = sum;
            }
        }
        __syncthreads();
        if (tid < 32) {
            const float partial = tid < 16 ? norm_warps[tid] : 0.0F;
            const float total = ops::warp_reduce_sum<16>(partial);
            if (tid == 0) {
                inverse = rsqrtf(total / 5120.0F + eps);
                scratch->inverse[row] = inverse;
                cuda::atomic_ref<unsigned, cuda::thread_scope_device> arrived(scratch->arrived[row]);
                arrived.store(0, cuda::memory_order_relaxed);
            }
        }
        if (tid < PacksPerRow / 64) epochs[row * (PacksPerRow / 64) + tid] ^= 1U;
        __syncthreads();
        if (tid == 0) ready.store(generation, cuda::memory_order_release);
    } else {
        if (tid == 0) {
            while (ready.load(cuda::memory_order_acquire) != generation) {}
            inverse = scratch->inverse[row];
        }
        __syncthreads();
    }

    if (live) {
        Bf16x8Pack rounded, image;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const auto fp32 = __bfloat1622float2(value.pair[pair]);
            const auto weights = __bfloat1622float2(w.pair[pair]);
            rounded.pair[pair] = __floats2bfloat162_rn(
                rmsnorm_epilogue<Epilogue>(fp32.x, inverse, weights.x, 0.0F),
                rmsnorm_epilogue<Epilogue>(fp32.y, inverse, weights.y, 0.0F));
            if constexpr (Fp16Only || DualOutput) {
                const auto represented = __bfloat1622float2(rounded.pair[pair]);
                const auto cast = __floats2half2_rn(represented.x, represented.y);
                image.pair[pair] = *reinterpret_cast<const __nv_bfloat162*>(&cast);
            }
        }
        store_vec(normalized + index, Fp16Only ? image : rounded);
        if constexpr (DualOutput) store_vec(fp16_image + index, image);
    }
}

} // namespace ninfer::ops::detail
