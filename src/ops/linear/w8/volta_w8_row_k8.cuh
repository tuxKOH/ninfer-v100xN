#pragma once

#include "core/tensor.h"

#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer::ops::detail {

struct VoltaW8RowBank {
    const unsigned char* codes;
    const __half* scales;
};

inline bool volta_w8_projection_weight(const Weight& weight, int n, int k, QuantLayout layout) {
    const bool supported_layout = layout == QuantLayout::VoltaW8RowK8 ||
        (layout == QuantLayout::VoltaW8N8K16 && n % 8 == 0);
    return weight.qtype == QType::W8G128_F16S &&
        supported_layout && weight.layout == layout && weight.group == 128 &&
        weight.scale_dtype == DType::FP16 && weight.n == n && weight.k == k &&
        weight.qdata && weight.scales &&
        reinterpret_cast<std::uintptr_t>(weight.qdata) % alignof(uint4) == 0;
}

inline bool volta_w8_row_weight(const Weight& weight, int n, int k) {
    return volta_w8_projection_weight(weight, n, k, QuantLayout::VoltaW8RowK8);
}

inline VoltaW8RowBank volta_w8_row_bank(const Weight& weight) {
    return {static_cast<const unsigned char*>(weight.qdata),
            static_cast<const __half*>(weight.scales)};
}

template<int K, bool Tiled = false>
__device__ __forceinline__ std::int64_t w8_code_offset(int row, int column) {
    if constexpr (Tiled) {
        return ((static_cast<std::int64_t>(row / 8) * (K / 16) + column / 16) * 8 + row % 8) * 16;
    } else {
        return static_cast<std::int64_t>(row) * K + (column & ~15);
    }
}

template<int K, bool Tiled = false>
__device__ __forceinline__ double w8_value(VoltaW8RowBank bank, int row, int column) {
    const int encoded = (column & 8) + (column & 3) * 2 + (column & 4) / 4;
    const int code = int(bank.codes[w8_code_offset<K,Tiled>(row, column) + encoded]) - 128;
    return double(code) * __half2float(bank.scales[row * (K / 128) + column / 128]);
}

template<int K, bool Tiled = false, bool Streaming = false>
__device__ __forceinline__ void w8_codes16(VoltaW8RowBank bank, int row, int first, unsigned (&out)[8]) {
    const auto offset = w8_code_offset<K,Tiled>(row, first);
    const auto* codes = reinterpret_cast<const uint4*>(bank.codes + offset);
    const uint4 raw = Streaming ? __ldcs(codes) : __ldg(codes);
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
    const auto bias = __half2half2(__ushort_as_half(0x6480));
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        const unsigned bits = __byte_perm(words[pair / 2], 0x64646464U,
                                          (pair & 1) ? 0x4342U : 0x4140U);
        const auto decoded = __hsub2(*reinterpret_cast<const __half2*>(&bits), bias);
        out[pair] = *reinterpret_cast<const unsigned*>(&decoded);
    }
}

}  // namespace ninfer::ops::detail
