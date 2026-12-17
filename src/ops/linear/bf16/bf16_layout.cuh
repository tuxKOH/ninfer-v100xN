#pragma once

#include "core/tensor.h"

#include <cstdint>

namespace ninfer::ops::detail {

// Original BF16 words for the fixed N8192/K256 HC projection. Physical order
// is [hidden_tile_16, k_tile_16, stream_4, hidden_in_tile_16, k_in_tile_16].
// The artifact stores this as [128,16,4,256]; the Op's Tensor is [16,16,4,2048].
// The complete bank has 2^21 words; keep fixed-shape index arithmetic in I32.
__host__ __device__ constexpr std::int32_t bf16_hc_up_offset(int row,int k) {
    const int hidden=row&2047;
    return (hidden>>4)*16384+(k>>4)*1024+
           (row>>11)*256+(hidden&15)*16+(k&15);
}

template<QuantLayout Layout>
__host__ __device__ constexpr std::int64_t bf16_weight_offset(int row,int col,int k) {
    if constexpr(Layout==QuantLayout::Bf16HcUp16)return bf16_hc_up_offset(row,col);
    else return static_cast<std::int64_t>(row)*k+col;
}

} // namespace ninfer::ops::detail
