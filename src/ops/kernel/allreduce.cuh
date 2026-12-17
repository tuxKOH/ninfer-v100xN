#pragma once

// Implements the sum stage of include/ninfer/ops/allreduce.h. SM70 packets use
// qualified device P2P or WSL2 mapped host memory; direct peer-read variants
// keep both operands immutable until the caller's cross-device completion edge.
#include "ops/common/bf16_vector.cuh"
#include "ops/common/memory.cuh"
#include "ops/kernel/allreduce_packet_io.cuh"
#include "ops/kernel/tp4_packet_row_norm.cuh"
#include "ops/kernel/rmsnorm.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops {

// Packet carriers contain raw 16-bit words. Decode/round according to the
// public tensor dtype; the transport and epoch protocol are shared.
template<bool Fp16>__device__ __forceinline__ float2 packet_pair_values(__nv_bfloat162 value){
    if constexpr(Fp16)return __half22float2(*reinterpret_cast<const __half2*>(&value));
    else return __bfloat1622float2(value);
}
template<bool Fp16>__device__ __forceinline__ __nv_bfloat162 packet_pair_round(float low,float high){
    if constexpr(Fp16){const auto value=__floats2half2_rn(low,high);return *reinterpret_cast<const __nv_bfloat162*>(&value);}
    else return __floats2bfloat162_rn(low,high);
}
template<bool Fp16>__device__ __forceinline__ __nv_bfloat162 packet_pair_round(double low,double high){
    if constexpr(Fp16){
        const auto value=__halves2half2(__double2half(low),__double2half(high));
        return *reinterpret_cast<const __nv_bfloat162*>(&value);
    }else return packet_pair_round<false>(static_cast<float>(low),static_cast<float>(high));
}
template<bool Fp16>__device__ __forceinline__ float packet_scalar_value(__nv_bfloat16 value){
    if constexpr(Fp16)return __half2float(*reinterpret_cast<const __half*>(&value));
    else return __bfloat162float(value);
}
template<bool Fp16>__device__ __forceinline__ __nv_bfloat16 packet_scalar_round(float value){
    if constexpr(Fp16){const auto rounded=__float2half_rn(value);return *reinterpret_cast<const __nv_bfloat16*>(&rounded);}
    else return __float2bfloat16_rn(value);
}
template<bool Fp16>__device__ __forceinline__ __nv_bfloat16 packet_scalar_round(double value){
    if constexpr(Fp16){const auto rounded=__double2half(value);return *reinterpret_cast<const __nv_bfloat16*>(&rounded);}
    else return packet_scalar_round<false>(static_cast<float>(value));
}

// A small metadata image is published by one origin kernel after joining every
// destination's prior consumer. Completion is joined before any source/output reuse.
__global__ void broadcast_i32_tp4_kernel(const int* source, int* first, int* second,
                                         int* third, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const int value = source[i];
    first[i] = value;
    second[i] = value;
    third[i] = value;
    __threadfence_system();
}

// Aligned raw words preserve every BF16 payload, including signed zeros/NaNs.
// Event joins retire all previous destination consumers before this push.
__global__ void broadcast_vector_tp4_kernel(const uint4* source,uint4* first,
    uint4* second,uint4* third,int packs){
    const int at=blockIdx.x*blockDim.x+threadIdx.x;
    if(at>=packs)return;
    const uint4 value=source[at];
    first[at]=value;second[at]=value;third[at]=value;
    __threadfence_system();
}

__global__ void allreduce_argmax_tp2_kernel(const float* first_values, const float* second_values,
    const int* first_indices, const int* second_indices, int* first_output, int* second_output,
    int columns, int shard_rows, const int* id_map) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= columns) { return; }
    const float a = first_values[t], b = second_values[t];
    const int ia = first_indices[t], ib = second_indices[t] + shard_rows;
    const int winner = b > a || (b == a && ib < ia) ? ib : ia;
    const int token = id_map == nullptr ? winner : id_map[winner];
    first_output[t] = token;
    second_output[t] = token;
    __threadfence_system();
}

// Rank zero reads immutable peer shards and publishes the selected ID to all ranks.
// The caller joins each producer and orders every next source/output reuse after completion.
__global__ void allreduce_argmax_tp4_kernel(
    const float* v0, const float* v1, const float* v2, const float* v3,
    const int* i0, const int* i1, const int* i2, const int* i3,
    int* o0, int* o1, int* o2, int* o3, int columns, int shard_rows, const int* id_map) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= columns) { return; }
    float best = v0[t];
    int winner = i0[t];
    const float scores[3] = {v1[t], v2[t], v3[t]};
    const int indices[3] = {i1[t] + shard_rows, i2[t] + 2 * shard_rows,
                            i3[t] + 3 * shard_rows};
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (scores[r] > best || (scores[r] == best && indices[r] < winner)) {
            best = scores[r];
            winner = indices[r];
        }
    }
    const int token = id_map == nullptr ? winner : id_map[winner];
    o0[t] = token;
    o1[t] = token;
    o2[t] = token;
    o3[t] = token;
    __threadfence_system();
}

// TP2 specialization of 1Cat's two-epoch push mechanism: retain the local
// contribution in registers and send only the remote copy. A reserved BF16 NaN
// marks each empty lane; every finite bit pattern (including signed zero) passes
// unchanged. Incoming NaNs remain NaNs. Each offset has one producer/consumer.
// Completing epoch e requires the peer to have produced e, so neither rank can
// recycle e+2 before the peer has consumed/cleared e. The pitch and block-to-offset
// mapping are fixed across calls, including different message sizes.
template <bool HostMapped = false,bool Fp16 = false>
__global__ void allreduce_packet_sum_kernel(const Bf16x8Pack* source, Bf16x8Pack* output,
                                            Bf16x8Pack* local, Bf16x8Pack* peer,
                                            unsigned* epochs, int packs, int epoch_packs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned epoch = epochs[blockIdx.x] & 1U;
    if (i < packs) {
        auto a = load_vec<Bf16x8Pack>(source + i);
        Bf16x8Pack empty;
        auto* a_bits = reinterpret_cast<std::uint16_t*>(&a);
        auto* empty_bits = reinterpret_cast<std::uint16_t*>(&empty);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (a_bits[j] == 0xffffU) { a_bits[j] = 0x7fc0U; }
            empty_bits[j] = 0xffffU;
        }
        const auto offset = epoch * epoch_packs + i;
        allreduce_packet_store(peer + offset, a);
        // Mapped RAM has two GPU writers and no CPU participant. Complete our
        // posted system writes before polling, and retire the empty marker
        // before advancing this block's epoch. Device P2P keeps its qualified path.
        if constexpr (HostMapped) { __threadfence_system(); }
        Bf16x8Pack b;
        unsigned long long started = 0;
        if constexpr (HostMapped) { started = clock64(); }
        while (true) {
            b = allreduce_packet_load(local + offset);
            const auto* bits = reinterpret_cast<const std::uint16_t*>(&b);
            bool missing = false;
#pragma unroll
            for (int j = 0; j < 8; ++j) { missing |= bits[j] == 0xffffU; }
            if (!missing) { break; }
            // Fail a lost peer rather than leaving a GPU kernel polling forever.
            if constexpr (HostMapped) {
                if (clock64() - started > 1000000000ULL) { __trap(); }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            a.pair[j] = packet_pair_round<Fp16>(packet_pair_values<Fp16>(a.pair[j]).x + packet_pair_values<Fp16>(b.pair[j]).x,
                                            packet_pair_values<Fp16>(a.pair[j]).y + packet_pair_values<Fp16>(b.pair[j]).y);
        }
        store_vec(output + i, a);
        allreduce_packet_store(local + offset, empty);
        if constexpr (HostMapped) { __threadfence_system(); }
    }
    __syncthreads();
    if (threadIdx.x == 0) { epochs[blockIdx.x] = epoch ^ 1U; }
}

// Adapted from 1Cat's TP4 two-epoch push. Each destination owns a mailbox
// channel per source rank. Keep our own input in registers, publish to the
// other three ranks, then reduce in global rank order with one BF16 rounding.
// Offsets and epoch domains are independent of message size. A rank cannot
// produce e+2 until every peer has produced e+1, which in turn requires those
// peers to have consumed/cleared e. No peer reads the source being overwritten.
__device__ __forceinline__ Bf16x8Pack allreduce_packet_wait(const Bf16x8Pack* address) {
    while (true) {
        const auto value = allreduce_packet_load(address);
        if (allreduce_packet_ready(value)) { return value; }
    }
}

template <int Rank, int Source>
__device__ __forceinline__ Bf16x8Pack allreduce_packet_sum4_receive(
    Bf16x8Pack value, const Bf16x8Pack* local_storage, int base, int channel_packs) {
    if constexpr (Rank == Source) { return value; }
    else { return allreduce_packet_wait(local_storage + base + Source * channel_packs); }
}

inline constexpr int kAllreduceTp4PacketThreads = 64;
inline constexpr int kTp4PublishedNormPacksPerRow = 640;

__device__ __forceinline__ int tp4_norm_row_owner(int pack) {
    return pack % kTp4PublishedNormPacksPerRow / (kTp4PublishedNormPacksPerRow / 4);
}

template<int Rank>
__device__ __forceinline__ void allreduce_packet_sum4_publish(
    Bf16x8Pack value, Bf16x8Pack* storage0, Bf16x8Pack* storage1,
    Bf16x8Pack* storage2, Bf16x8Pack* storage3, int i, unsigned epoch, int channel_packs) {
    auto* bits = reinterpret_cast<std::uint16_t*>(&value);
#pragma unroll
    for (int j = 0; j < 8; ++j) if (bits[j] == 0xffffU) bits[j] = 0x7fc0U;
    const int base = epoch * 4 * channel_packs + i;
    if constexpr (Rank != 0) {
        allreduce_packet_store(storage0 + base + Rank * channel_packs, value);
    }
    if constexpr (Rank != 1) {
        allreduce_packet_store(storage1 + base + Rank * channel_packs, value);
    }
    if constexpr (Rank != 2) {
        allreduce_packet_store(storage2 + base + Rank * channel_packs, value);
    }
    if constexpr (Rank != 3) {
        allreduce_packet_store(storage3 + base + Rank * channel_packs, value);
    }
}

template <int Rank, bool Published = false, bool AddResidual = false, bool KeepFp32 = false,bool Fp16 = false>
__device__ __forceinline__ Bf16x8Pack allreduce_packet_sum4_value(
    const Bf16x8Pack* buffer, Bf16x8Pack* storage0, Bf16x8Pack* storage1,
    Bf16x8Pack* storage2, Bf16x8Pack* storage3, Bf16x8Pack* local_storage,
    int i, unsigned epoch, int channel_packs,
    const Bf16x8Pack* residual = nullptr, float* owned = nullptr,
    bool initialize_owned_residual = false) {
    static_assert(!KeepFp32 || AddResidual);

    Bf16x8Pack empty;
    auto value = load_vec<Bf16x8Pack>(buffer + i);
    auto* bits = reinterpret_cast<std::uint16_t*>(&value);
    auto* empty_bits = reinterpret_cast<std::uint16_t*>(&empty);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (bits[j] == 0xffffU) { bits[j] = 0x7fc0U; }
        empty_bits[j] = 0xffffU;
    }
    const int base = epoch * 4 * channel_packs + i;
    if constexpr (!Published) {
        allreduce_packet_sum4_publish<Rank>(value, storage0, storage1, storage2, storage3,
                                          i, epoch, channel_packs);
    }
    // Consume ranks in the public 0,1,2,3 order while retaining only one
    // incoming pack. BF16 keeps the qualified FP32 association. FP16 retains
    // every finite contribution in an exact double sum before rounding once.
    const Bf16x8Pack first =
        allreduce_packet_sum4_receive<Rank, 0>(value, local_storage, base, channel_packs);
    using Sum=std::conditional_t<Fp16,double,float>;
    Sum sums[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sums[2 * j] = packet_pair_values<Fp16>(first.pair[j]).x;
        sums[2 * j + 1] = packet_pair_values<Fp16>(first.pair[j]).y;
    }
    const auto add_source = [&](const Bf16x8Pack next) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr(Fp16){
                sums[2*j]+=static_cast<double>(packet_pair_values<true>(next.pair[j]).x);
                sums[2*j+1]+=static_cast<double>(packet_pair_values<true>(next.pair[j]).y);
            }else{
                sums[2*j]=__fadd_rn(sums[2*j],packet_pair_values<false>(next.pair[j]).x);
                sums[2*j+1]=__fadd_rn(sums[2*j+1],packet_pair_values<false>(next.pair[j]).y);
            }
        }
    };
    add_source(allreduce_packet_sum4_receive<Rank, 1>(value, local_storage, base, channel_packs));
    add_source(allreduce_packet_sum4_receive<Rank, 2>(value, local_storage, base, channel_packs));
    add_source(allreduce_packet_sum4_receive<Rank, 3>(value, local_storage, base, channel_packs));
    if constexpr (KeepFp32) {
        if (initialize_owned_residual) {
            add_source(load_vec<Bf16x8Pack>(residual + i));
        } else {
            const float4 a = load_vec<float4>(owned), b = load_vec<float4>(owned + 4);
            sums[0] = __fadd_rn(sums[0], a.x);
            sums[1] = __fadd_rn(sums[1], a.y);
            sums[2] = __fadd_rn(sums[2], a.z);
            sums[3] = __fadd_rn(sums[3], a.w);
            sums[4] = __fadd_rn(sums[4], b.x);
            sums[5] = __fadd_rn(sums[5], b.y);
            sums[6] = __fadd_rn(sums[6], b.z);
            sums[7] = __fadd_rn(sums[7], b.w);
        }
        store_vec(owned, make_float4(sums[0], sums[1], sums[2], sums[3]));
        store_vec(owned + 4, make_float4(sums[4], sums[5], sums[6], sums[7]));
    } else if constexpr (AddResidual) {
        add_source(load_vec<Bf16x8Pack>(residual + i));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        value.pair[j] = packet_pair_round<Fp16>(sums[2 * j], sums[2 * j + 1]);
    }
    if constexpr (Rank != 0) {
        allreduce_packet_store(local_storage + base, empty);
    }
    if constexpr (Rank != 1) {
        allreduce_packet_store(local_storage + base + channel_packs, empty);
    }
    if constexpr (Rank != 2) {
        allreduce_packet_store(local_storage + base + 2 * channel_packs, empty);
    }
    if constexpr (Rank != 3) {
        allreduce_packet_store(local_storage + base + 3 * channel_packs, empty);
    }
    return value;
}

template <int Rank, bool AddResidual, bool KeepFp32>
__device__ __forceinline__ Bf16x8Pack allreduce_packet_sum4_scattered(
    const Bf16x8Pack* buffer, Bf16x8Pack* storage0, Bf16x8Pack* storage1,
    Bf16x8Pack* storage2, Bf16x8Pack* storage3, Bf16x8Pack* local_storage,
    int i, int owner, unsigned epoch, int channel_packs, const Bf16x8Pack* residual,
    float* owned_residual, bool initialize_owned_residual) {
    if (owner == Rank) {
        float* owned = nullptr;
        if constexpr (KeepFp32) {
            const int local_pack = i % kTp4PublishedNormPacksPerRow -
                                   Rank * (kTp4PublishedNormPacksPerRow / 4);
            owned = owned_residual + (i / kTp4PublishedNormPacksPerRow) * 1280 + local_pack * 8;
        }
        const auto value = allreduce_packet_sum4_value<Rank, true, AddResidual, KeepFp32>(
            buffer, storage0, storage1, storage2, storage3, local_storage, i, epoch, channel_packs,
            residual, owned, initialize_owned_residual);
        allreduce_packet_sum4_publish<Rank>(
            value, storage0, storage1, storage2, storage3, i, epoch, channel_packs);
        return value;
    }
    const int base = epoch * 4 * channel_packs + i;
    auto* source = local_storage + base + owner * channel_packs;
    const auto value = allreduce_packet_wait(source);
    const uint4 empty{0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU};
    allreduce_packet_store(source, *reinterpret_cast<const Bf16x8Pack*>(&empty));
    return value;
}

template <int Rank, bool Published = false,bool Fp16 = false>
__global__ __launch_bounds__(kAllreduceTp4PacketThreads, 2)
void allreduce_packet_sum4_kernel(Bf16x8Pack* buffer,
    Bf16x8Pack* storage0, Bf16x8Pack* storage1, Bf16x8Pack* storage2,
    Bf16x8Pack* storage3, unsigned* epochs, int packs, int channel_packs) {
    static_assert(Rank >= 0 && Rank < 4);
    Bf16x8Pack* const local_storage = Rank == 0 ? storage0 :
                                      Rank == 1 ? storage1 :
                                      Rank == 2 ? storage2 : storage3;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned epoch = epochs[blockIdx.x] & 1U;
    if (i < packs) {
        const auto value = allreduce_packet_sum4_value<Rank, Published,false,false,Fp16>(buffer, storage0, storage1,
            storage2, storage3, local_storage, i, epoch, channel_packs);
        store_vec(buffer + i, value);
    }
    __syncthreads();
    if (threadIdx.x == 0) { epochs[blockIdx.x] = epoch ^ 1U; }
}

// One complete D5120 row owns ten 64-pack epoch domains.
template <int Rank, RmsEpilogue Epilogue, bool Published, bool Fp16Image, int Threads = 640,
          bool Reduced = false, bool PackedOutput = false, bool Scatter = false,
          bool AddResidual = false, bool KeepFp32 = false, bool DualOutput = false,
          bool ParallelReceive = false>
__global__ __launch_bounds__(Threads, 1) void allreduce_packet_sum4_rmsnorm_kernel(
    Bf16x8Pack* buffer, const Bf16x8Pack* weight, Bf16x8Pack* normalized,
    Bf16x8Pack* storage0, Bf16x8Pack* storage1, Bf16x8Pack* storage2,
    Bf16x8Pack* storage3, unsigned* epochs, int rows, int channel_packs, float eps,
    const Bf16x8Pack* contribution, float* owned_residual, bool initialize_owned_residual,
    Bf16x8Pack* fp16_image = nullptr) {
    constexpr int PacksPerRow = 640;
    static_assert(!DualOutput || (!Fp16Image && !Scatter && !Reduced && !PackedOutput));
    static_assert(Threads == 128 || Threads == 320 || Threads == PacksPerRow);
    static_assert(!PackedOutput || ((Reduced || Scatter) && Fp16Image));
    static_assert(!Scatter || (Published && !Reduced));
    static_assert(!AddResidual || Scatter);
    static_assert(!ParallelReceive || (Published && !Reduced && !Scatter));
    constexpr int Passes = PacksPerRow / Threads;
    const int tid = threadIdx.x, row = blockIdx.x;
    Bf16x8Pack* const local_storage = Rank == 0 ? storage0 : Rank == 1 ? storage1 :
                                      Rank == 2 ? storage2 : storage3;
    Bf16x8Pack values[Passes];
    __shared__ float warp_sums[20], inverse;
    // Reuse the CTA across pack panels while preserving all twenty logical
    // warp sums and the fixed global-rank reduction order.
#pragma unroll
    for (int pass = 0; pass < Passes; ++pass) {
        const int pack = tid + pass * Threads, i = row * PacksPerRow + pack;
        if constexpr (Scatter) {
            values[pass] = allreduce_packet_sum4_scattered<Rank, AddResidual, KeepFp32>(
                AddResidual ? contribution : buffer, storage0, storage1, storage2,
                storage3, local_storage, i, tp4_norm_row_owner(pack),
                epochs[i / 64] & 1U, channel_packs, buffer, owned_residual,
                initialize_owned_residual);
            store_vec(buffer + i, values[pass]);
        } else if constexpr (Reduced) {
            values[pass] = load_vec<Bf16x8Pack>(buffer + i);
        } else if constexpr (ParallelReceive) {
            values[pass] = detail::tp4_packet_row_parallel_receive<Rank>(
                buffer, local_storage, i, epochs[i / 64] & 1U, channel_packs);
            store_vec(buffer + i, values[pass]);
        } else {
            values[pass] = allreduce_packet_sum4_value<Rank, Published>(buffer, storage0, storage1,
                storage2, storage3, local_storage, i, epochs[i / 64] & 1U, channel_packs);
            store_vec(buffer + i, values[pass]);
        }
        float square_sum = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto v = __bfloat1622float2(values[pass].pair[j]);
            square_sum += v.x * v.x + v.y * v.y;
        }
#pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1)
            square_sum += __shfl_xor_sync(0xffffffffU, square_sum, delta);
        if ((tid & 31) == 0) warp_sums[pack / 32] = square_sum;
    }
    __syncthreads();
    if (tid < 32) {
        float sum = tid < 20 ? warp_sums[tid] : 0.f;
#pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1)
            sum += __shfl_down_sync(0xffffffffU, sum, delta);
        if (tid == 0) inverse = rsqrtf(sum / 5120.f + eps);
    }
    if constexpr (!Reduced) {
        if (tid < 10) epochs[row * 10 + tid] ^= 1U;
    }
    __syncthreads();
#pragma unroll
    for (int pass = 0; pass < Passes; ++pass) {
        const int pack = tid + pass * Threads;
        const auto w = load_vec<Bf16x8Pack>(weight + pack);
        auto value = values[pass];
        Bf16x8Pack image;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto v = __bfloat1622float2(value.pair[j]);
            const auto ww = __bfloat1622float2(w.pair[j]);
            const auto rounded = __floats2bfloat162_rn(
                rmsnorm_epilogue<Epilogue>(v.x, inverse, ww.x, 0.f),
                rmsnorm_epilogue<Epilogue>(v.y, inverse, ww.y, 0.f));
            value.pair[j] = rounded;
            if constexpr (Fp16Image || DualOutput) {
                const auto represented = __bfloat1622float2(rounded);
                const auto pair = __floats2half2_rn(represented.x, represented.y);
                image.pair[j] = *reinterpret_cast<const __nv_bfloat162*>(&pair);
            }
        }
        if constexpr (Fp16Image) { value = image; }
        if constexpr (DualOutput) {
            store_vec(fp16_image + row * PacksPerRow + pack, image);
        }
        if constexpr (PackedOutput) {
            // One normalized pack covers eight consecutive channels. Two
            // become the K16 input group for a single token.
            store_vec(normalized + (pack / 2 * rows + row) * 2 + pack % 2, value);
        } else {
            store_vec(normalized + row * PacksPerRow + pack, value);
        }
    }
}

// MTP retains the standalone 512-thread RMSNorm reduction and both BF16
// boundaries. Stage one updated residual row to redistribute the 16-byte
// mailbox packs into the norm's non-overlapping pairs.
template <int Rank, RmsEpilogue Epilogue, bool AddResidual = true>
__global__ __launch_bounds__(640, 1) void allreduce_packet_sum4_residual_norm_kernel(
    Bf16x8Pack* partial, Bf16x8Pack* residual, const Bf16x8Pack* weight,
    Bf16x8Pack* normalized, Bf16x8Pack* storage0, Bf16x8Pack* storage1,
    Bf16x8Pack* storage2, Bf16x8Pack* storage3, unsigned* epochs,
    int channel_packs, float eps) {
    constexpr int Packs = 640, NormThreads = 512, Pairs = Packs * 4;
    const int tid = threadIdx.x, row = blockIdx.x;
    const int i = row * Packs + tid;
    Bf16x8Pack* const local = Rank == 0 ? storage0 : Rank == 1 ? storage1
                                    : Rank == 2 ? storage2 : storage3;
    const auto sum = allreduce_packet_sum4_value<Rank>(
        partial, storage0, storage1, storage2, storage3, local, i,
        epochs[i / 64] & 1U, channel_packs);
    auto updated = sum;
    if constexpr (AddResidual) {
        const auto previous = load_vec<Bf16x8Pack>(residual + i);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const auto a = __bfloat1622float2(previous.pair[pair]);
            const auto b = __bfloat1622float2(sum.pair[pair]);
            updated.pair[pair] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
        }
    }
    store_vec(residual + i, updated);
    __shared__ __align__(16) Bf16x8Pack represented[Packs];
    represented[tid] = updated;
    __syncthreads();
    if (tid < 10) epochs[row * 10 + tid] ^= 1U;

    __shared__ float warp_sums[16], inverse;
    __nv_bfloat162 values[5];
    if (tid < NormThreads) {
        const auto* image = reinterpret_cast<const __nv_bfloat162*>(represented);
        float squares = 0.0F;
#pragma unroll
        for (int part = 0; part < 5; ++part) {
            values[part] = image[tid + part * NormThreads];
            const auto v = __bfloat1622float2(values[part]);
            squares += v.x * v.x + v.y * v.y;
        }
        squares = warp_reduce_sum(squares);
        if ((tid & 31) == 0) warp_sums[tid / 32] = squares;
    }
    __syncthreads();
    if (tid < 32) {
        const float total = warp_reduce_sum<16>(tid < 16 ? warp_sums[tid] : 0.0F);
        if (tid == 0) inverse = rsqrtf(total / 5120.0F + eps);
    }
    __syncthreads();
    if (tid < NormThreads) {
        const auto* weights = reinterpret_cast<const __nv_bfloat162*>(weight);
        auto* output = reinterpret_cast<__nv_bfloat162*>(normalized) + row * Pairs;
#pragma unroll
        for (int part = 0; part < 5; ++part) {
            const int pair = tid + part * NormThreads;
            const auto v = __bfloat1622float2(values[part]);
            const auto w = __bfloat1622float2(weights[pair]);
            output[pair] = rmsnorm_output_pair<false>(
                rmsnorm_epilogue<Epilogue>(v.x, inverse, w.x, 0.0F),
                rmsnorm_epilogue<Epilogue>(v.y, inverse, w.y, 0.0F));
        }
    }
}

// Shares the packet route's fixed 64-pack (256-pair) epoch domains. Each complete D5120
// row owns 640 Bf16x8Packs across ten domains, so 640 threads handle one entire row with
// zero loop iterations and 128-bit vectorized PCIe polling/clearing + optional direct FP16
// or dual BF16+FP16 output.
template <RmsEpilogue Epilogue, bool Published = false, bool Fp16Only = false,
          bool DualOutput = false>
__global__ __launch_bounds__(640, 2) void allreduce_packet_rmsnorm_5120_kernel(
    const Bf16x8Pack* source, Bf16x8Pack* sum_output,
    const Bf16x8Pack* weight, Bf16x8Pack* norm_output, Bf16x8Pack* fp16_image,
    Bf16x8Pack* local, Bf16x8Pack* peer, unsigned* epochs, int epoch_packs, float eps) {
    static_assert(!Fp16Only || !DualOutput);
    constexpr int PacksPerRow = 640;
    constexpr int Width       = 5120;
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int idx  = row * PacksPerRow + tid;
    const unsigned epoch = epochs[idx / 64] & 1U;
    const int offset = static_cast<int>(epoch) * epoch_packs + idx;

    // Issue norm-weight and local-input loads before waiting on peer PCIe packet.
    const Bf16x8Pack w = load_vec<Bf16x8Pack>(weight + tid);
    Bf16x8Pack own     = load_vec<Bf16x8Pack>(source + idx);
    if constexpr (!Published) {
        Bf16x8Pack pub = own;
        auto* pub_bits = reinterpret_cast<std::uint16_t*>(&pub);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (pub_bits[j] == 0xffffU) { pub_bits[j] = 0x7fc0U; }
        }
        allreduce_packet_store(peer + offset, pub);
    }

    const Bf16x8Pack incoming = allreduce_packet_wait(local + offset);
    const uint4 sentinel{0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU};
    allreduce_packet_store(local + offset, *reinterpret_cast<const Bf16x8Pack*>(&sentinel));

    __shared__ __nv_bfloat162 shared_sum[2560];
    __shared__ float warp_sums[16], inv_shared;
    Bf16x8Pack summed;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const auto a = __bfloat1622float2(own.pair[pair]);
        const auto b = __bfloat1622float2(incoming.pair[pair]);
        summed.pair[pair] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
        shared_sum[tid * 4 + pair] = summed.pair[pair];
    }
    store_vec(sum_output + idx, summed);
    __syncthreads();

    // Preserve exact 512-thread strided FP32 reduction order matching ops::rmsnorm(5120).
    if (tid < 512) {
        float sq = 0.0F;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const auto v = __bfloat1622float2(shared_sum[tid + k * 512]);
            sq += v.x * v.x + v.y * v.y;
        }
        sq = ops::warp_reduce_sum(sq);
        if (lane == 0) { warp_sums[warp] = sq; }
    }
    __syncthreads();
    if (warp == 0) {
        const float x = tid < 16 ? warp_sums[lane] : 0.0F;
        const float reduced = ops::warp_reduce_sum<16>(x);
        if (tid == 0) { inv_shared = rsqrtf(reduced / static_cast<float>(Width) + eps); }
    }
    if (tid < 10) { epochs[row * 10 + tid] ^= 1U; }
    __syncthreads();

    const float inv = inv_shared;
    Bf16x8Pack rounded, image;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const auto v  = __bfloat1622float2(summed.pair[pair]);
        const auto wt = __bfloat1622float2(w.pair[pair]);
        rounded.pair[pair] = __floats2bfloat162_rn(
            rmsnorm_epilogue<Epilogue>(v.x, inv, wt.x, 0.0F),
            rmsnorm_epilogue<Epilogue>(v.y, inv, wt.y, 0.0F));
        if constexpr (Fp16Only || DualOutput) {
            const auto rep = __bfloat1622float2(rounded.pair[pair]);
            const auto h2  = __floats2half2_rn(rep.x, rep.y);
            image.pair[pair] = *reinterpret_cast<const __nv_bfloat162*>(&h2);
        }
    }
    store_vec(norm_output + idx, Fp16Only ? image : rounded);
    if constexpr (DualOutput) { store_vec(fp16_image + idx, image); }
}

template<bool Fp16 = false>
__global__ void allreduce_peer_sum_scalar_kernel(const __nv_bfloat16* local,
                                                const __nv_bfloat16* peer,
                                                __nv_bfloat16* output, std::int64_t count) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        output[i] = packet_scalar_round<Fp16>(packet_scalar_value<Fp16>(local[i]) + packet_scalar_value<Fp16>(peer[i]));
    }
}

template<bool Fp16 = false>
__global__ void allreduce_peer_sum_packed_kernel(const Bf16x8Pack* local,
                                                const Bf16x8Pack* peer,
                                                Bf16x8Pack* output, std::int64_t packs) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= packs) { return; }
    auto a = load_vec<Bf16x8Pack>(local + i);
    const auto b = load_vec<Bf16x8Pack>(peer + i);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        a.pair[j] = packet_pair_round<Fp16>(packet_pair_values<Fp16>(a.pair[j]).x + packet_pair_values<Fp16>(b.pair[j]).x,
                                        packet_pair_values<Fp16>(a.pair[j]).y + packet_pair_values<Fp16>(b.pair[j]).y);
    }
    store_vec(output + i, a);
}

// Fixed global rank order is essential: rotating the association per destination
// would produce different replicated residuals once there are more than two ranks.
template<bool Fp16 = false>
__global__ void allreduce_sum4_scalar_kernel(const __nv_bfloat16* a,
                                            const __nv_bfloat16* b,
                                            const __nv_bfloat16* c,
                                            const __nv_bfloat16* d,
                                            __nv_bfloat16* output, std::int64_t count) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        using Sum=std::conditional_t<Fp16,double,float>;
        Sum sum = static_cast<Sum>(packet_scalar_value<Fp16>(a[i])) + packet_scalar_value<Fp16>(b[i]);
        sum += packet_scalar_value<Fp16>(c[i]);
        sum += packet_scalar_value<Fp16>(d[i]);
        output[i] = packet_scalar_round<Fp16>(sum);
    }
}

template<bool Fp16 = false>
__global__ void allreduce_sum4_packed_kernel(const Bf16x8Pack* a, const Bf16x8Pack* b,
                                            const Bf16x8Pack* c, const Bf16x8Pack* d,
                                            Bf16x8Pack* output, std::int64_t packs) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= packs) { return; }
    auto av = load_vec<Bf16x8Pack>(a + i);
    const auto bv = load_vec<Bf16x8Pack>(b + i);
    const auto cv = load_vec<Bf16x8Pack>(c + i);
    const auto dv = load_vec<Bf16x8Pack>(d + i);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        using Sum=std::conditional_t<Fp16,double,float>;
        Sum low = static_cast<Sum>(packet_pair_values<Fp16>(av.pair[j]).x) + packet_pair_values<Fp16>(bv.pair[j]).x;
        Sum high = static_cast<Sum>(packet_pair_values<Fp16>(av.pair[j]).y) + packet_pair_values<Fp16>(bv.pair[j]).y;
        low += packet_pair_values<Fp16>(cv.pair[j]).x;
        high += packet_pair_values<Fp16>(cv.pair[j]).y;
        low += packet_pair_values<Fp16>(dv.pair[j]).x;
        high += packet_pair_values<Fp16>(dv.pair[j]).y;
        av.pair[j] = packet_pair_round<Fp16>(low, high);
    }
    store_vec(output + i, av);
}

} // namespace ninfer::ops
