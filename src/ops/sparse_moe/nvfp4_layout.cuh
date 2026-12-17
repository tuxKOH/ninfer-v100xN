#pragma once

#include <cstdint>

namespace ninfer::ops::detail {
// Each N32/K16 tile stores its original eight code bytes and one E4M3
// scale per row in Volta QPN lane order. Parent and TP slices own whole tiles.
template<int N, int K>
__host__ __device__ constexpr std::int64_t nvfp4_qpn_group(int bank, int row, int group) {
    const int r = row & 31;
    const int lane = (r & 3) | ((r & 4) << 2) | (((r >> 3) & 3) << 2);
    return ((static_cast<std::int64_t>(bank) * (N / 32) + row / 32) *
            (K / 16) + group) * 32 + lane;
}

// Position of one original W13 K16 in consecutive rank-local N8 tiles.
// Each N8 tile contains both parents. A rank owns I/8 tiles per expert.
struct PackedW13Position {
    std::int64_t code_word;
    std::int64_t scale_byte;
};

template<int I>
__host__ __device__ constexpr PackedW13Position packed_w13_group(int expert, int parent, int row, int group) {
    static_assert(I == 128 || I == 256);
    const int split = group / 16;
    const int part = group % 16;
    const int quadpair = parent * 2 + split % 2;
    const int lane_row = row % 8;
    const int lane = (lane_row / 4) * 16 + quadpair * 4 + lane_row % 4;
    const auto warp = (static_cast<std::int64_t>(expert) * (I / 8) + row / 8) * 4 + split / 2;
    return {((warp * 8 + part / 2) * 32 + lane) * 2 + part % 2,
            (warp * 32 + lane) * 16 + part};
}

} // namespace ninfer::ops::detail
