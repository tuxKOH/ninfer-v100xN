#pragma once

// Included in the private SM70 MoE implementation namespace.

__device__ __forceinline__ unsigned short_router_key(float score, int expert) {
    const unsigned bits = score == 0.F ? 0U : __float_as_uint(score);
    const unsigned ordered = bits ^ ((bits >> 31) ? 0xffffffffU : 0x80000000U);
    return (ordered & 0xffffff00U) | (255U - expert);
}

template<int Lanes>
__device__ __forceinline__ unsigned sort_short_router_keys(unsigned key, int lane, unsigned mask) {
#pragma unroll
    for (int width = 2; width <= Lanes; width *= 2) {
#pragma unroll
        for (int distance = width / 2; distance; distance /= 2) {
            const auto peer = __shfl_xor_sync(mask, key, distance);
            const bool take_high = ((lane & width) == 0 || width == Lanes) == ((lane & distance) == 0);
            key = take_high ? max(key, peer) : min(key, peer);
        }
    }
    return key;
}

__device__ __forceinline__ void publish_short_router_tile(float score, int tile, int token,
    int column, uint4* tiles) {
    const int lane = threadIdx.x & 31;
    const int first_lane = lane & ~7;
    const unsigned mask = 0xffU << first_lane;
    const bool nonfinite = __any_sync(mask, !isfinite(score));
    const auto sorted = sort_short_router_keys<8>(short_router_key(score, tile * 8 + column), column, mask);
    const auto first = __shfl_sync(mask, sorted, first_lane);
    const auto second = __shfl_sync(mask, sorted, first_lane + 1);
    const auto third = __shfl_sync(mask, sorted, first_lane + 2);
    const auto fourth = __shfl_sync(mask, sorted, first_lane + 3);
    if (column == 0) tiles[token * 32 + tile] = make_uint4(first, second, third, nonfinite ? ~0U : fourth);
}

__device__ __forceinline__ bool select_short_router_tiles(const uint4* tiles, const volatile double* scores,
    int lane, int* ids, int* route_ids, float* chosen, unsigned* candidates) {
    constexpr unsigned mask = 0xffffffffU;
    uint4 local;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" :
        "=r"(local.x), "=r"(local.y), "=r"(local.z), "=r"(local.w) : "l"(tiles + lane) : "memory");
    if (__any_sync(mask, local.w == ~0U)) return false;

    unsigned key = sort_short_router_keys<32>(local.x, lane, mask);
    // Eight distinct tile maxima bound the true eighth score from below.
    const unsigned lower_bin = __shfl_sync(mask, key, 7) >> 8;
    if (__any_sync(mask, (local.y >> 8) >= lower_bin)) {
        unsigned count = 0;
        const unsigned words[3]{local.x, local.y, local.z};
        const unsigned earlier = (1U << lane) - 1U;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const bool present = (words[i] >> 8) >= lower_bin;
            const unsigned active = __ballot_sync(mask, present);
            const auto at = count + __popc(active & earlier);
            if (present && at < 32) candidates[at] = words[i];
            count += __popc(active);
        }
        if (count > 32) return false;
        __syncwarp(mask);
        key = sort_short_router_keys<32>(lane < count ? candidates[lane] : 0, lane, mask);
    }

    // Distinct score bins determine exact order. The fourth entry in every
    // tile bounds all omitted keys. Ambiguous rows use the full score scan.
    const auto right = __shfl_down_sync(mask, key, 1);
    const auto eighth_bin = __shfl_sync(mask, key, 7) >> 8;
    if (__any_sync(mask, (lane < 8 && (key >> 8) == (right >> 8)) || (local.w >> 8) >= eighth_bin))
        return false;
    if (lane < 8) {
        const auto expert = 255 - (key & 255U);
        ids[lane] = expert;
        route_ids[lane] = expert;
        chosen[lane] = scores[expert];
    }
    __syncwarp(mask);
    return true;
}
