#pragma once

#include "ops/common/argmax.cuh"
#include "ops/launcher/allreduce.h"

namespace ninfer::ops::detail {

template <int Rank, bool Proposal>
struct Tp4ExchangeWinner {
    static constexpr int kLanes = 4;
    static constexpr int kRows = Proposal ? 32768 : 62080;
    Tp4WinnerMailboxes* votes[4];
    const int* id_map;
    int* token;

    __device__ __forceinline__ void operator()(float score, int index) const {
        constexpr unsigned Mask = 0xf;
        const int lane = threadIdx.x;
        const int column = Proposal ? 0 : static_cast<int>(blockIdx.x);
        const unsigned bits = __shfl_sync(Mask, __float_as_uint(score), 0);
        index = __shfl_sync(Mask, index, 0);
        const int row = index < kRows ? Rank * kRows + index : INT32_MAX;
        int mapped = row;
        if constexpr (Proposal) {
            mapped = __shfl_sync(Mask, lane == 0 && row < INT32_MAX ? id_map[row] : 0, 0);
        }
        const auto inbox = [&](int rank) -> Tp4WinnerMailbox& {
            if constexpr (Proposal) return votes[rank]->proposal;
            else return votes[rank]->target[column];
        };
        auto& local = inbox(Rank);
        const unsigned epoch = local.epoch & 1U;
        uint4 vote{bits, static_cast<unsigned>(row), static_cast<unsigned>(mapped), 0U};
        if (lane != Rank) {
            auto* destination = &inbox(lane).incoming[epoch][Rank];
            auto* source = &local.incoming[epoch][lane];
            asm volatile("st.volatile.global.v4.b32 [%0],{%1,%2,%3,%4};"
                         : : "l"(destination), "r"(vote.x), "r"(vote.y), "r"(vote.z), "r"(vote.w)
                         : "memory");
            __syncwarp(Mask & ~(1U << Rank));
            const auto started = clock64();
            do {
                asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3},[%4];"
                             : "=r"(vote.x), "=r"(vote.y), "=r"(vote.z), "=r"(vote.w)
                             : "l"(source) : "memory");
                if (clock64() - started > 500000000ULL) __trap();
            } while ((vote.x == 0xffffffffU) | (vote.y == 0xffffffffU) | (vote.z == 0xffffffffU));
            constexpr unsigned Empty = 0xffffffffU;
            asm volatile("st.volatile.global.v4.b32 [%0],{%1,%1,%1,%1};"
                         : : "l"(source), "r"(Empty) : "memory");
        }
        // The epoch at this rank advances only after reading all other votes.
        // A peer cannot start epoch e+2 until we've joined e+1, so a slot can
        // never be reused while a receiver is clearing the same slot.
        float winner_score = __uint_as_float(vote.x);
        int winner_row = static_cast<int>(vote.y);
        int winner_token = static_cast<int>(vote.z);
#pragma unroll
        for (int shift = 2; shift > 0; shift >>= 1) {
            const float peer_score = __shfl_xor_sync(Mask, winner_score, shift);
            const int peer_row = __shfl_xor_sync(Mask, winner_row, shift);
            const int peer_token = __shfl_xor_sync(Mask, winner_token, shift);
            if (argmax_better(peer_score, peer_row, winner_score, winner_row)) {
                winner_score = peer_score;
                winner_row = peer_row;
                winner_token = peer_token;
            }
        }
        if (lane == 0) {
            token[column] = winner_token;
            local.epoch = epoch ^ 1U;
        }
    }
};

template <int Rank, bool Proposal>
struct Tp2ExchangeWinner {
    static constexpr int kLanes = 2;
    Tp4WinnerMailboxes* votes[2];
    const int* id_map;
    int* token;
    int shard_rows;

    __device__ __forceinline__ void operator()(float score, int index) const {
        constexpr unsigned Mask = 0x3U;
        const int lane = threadIdx.x;
        const int column = Proposal ? 0 : static_cast<int>(blockIdx.x);
        const unsigned bits = __shfl_sync(Mask, __float_as_uint(score), 0);
        index = __shfl_sync(Mask, index, 0);
        const int row = index < shard_rows ? Rank * shard_rows + index : INT32_MAX;
        int mapped = row;
        if constexpr (Proposal) {
            mapped = __shfl_sync(Mask, lane == 0 && row < INT32_MAX ? id_map[row] : 0, 0);
        }
        const auto inbox = [&](int rank) -> Tp4WinnerMailbox& {
            if constexpr (Proposal) return votes[rank]->proposal;
            else return votes[rank]->target[column];
        };
        auto& local = inbox(Rank);
        const unsigned epoch = local.epoch & 1U;
        uint4 vote{bits, static_cast<unsigned>(row), static_cast<unsigned>(mapped), 0U};
        if (lane != Rank) {
            constexpr int Peer = 1 - Rank;
            auto* destination = &inbox(Peer).incoming[epoch][Rank];
            auto* source = &local.incoming[epoch][Peer];
            asm volatile("st.volatile.global.v4.b32 [%0],{%1,%2,%3,%4};"
                         : : "l"(destination), "r"(vote.x), "r"(vote.y), "r"(vote.z), "r"(vote.w)
                         : "memory");
            const auto started = clock64();
            do {
                asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3},[%4];"
                             : "=r"(vote.x), "=r"(vote.y), "=r"(vote.z), "=r"(vote.w)
                             : "l"(source) : "memory");
                if (clock64() - started > 500000000ULL) __trap();
            } while ((vote.x == 0xffffffffU) | (vote.y == 0xffffffffU) | (vote.z == 0xffffffffU));
            constexpr unsigned Empty = 0xffffffffU;
            asm volatile("st.volatile.global.v4.b32 [%0],{%1,%1,%1,%1};"
                         : : "l"(source), "r"(Empty) : "memory");
        }
        float winner_score = __uint_as_float(vote.x);
        int winner_row = static_cast<int>(vote.y);
        int winner_token = static_cast<int>(vote.z);
        const float peer_score = __shfl_xor_sync(Mask, winner_score, 1);
        const int peer_row = __shfl_xor_sync(Mask, winner_row, 1);
        const int peer_token = __shfl_xor_sync(Mask, winner_token, 1);
        if (argmax_better(peer_score, peer_row, winner_score, winner_row)) {
            winner_score = peer_score;
            winner_row = peer_row;
            winner_token = peer_token;
        }
        if (lane == 0) {
            token[column] = winner_token;
            local.epoch = epoch ^ 1U;
        }
    }
};

} // namespace ninfer::ops::detail
