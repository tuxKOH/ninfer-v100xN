#include "ninfer/ops/mtp_draft_input.h"

#include "core/device.h"
#include "ninfer/ops/grouped_sparse_index.h"
#include "ops/kernel/rmsnorm_fp16_packed.cuh"
#include "ops/kernel/rope.cuh"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {
constexpr int embedding_dim = 2048;
constexpr int carrier_dim = 8192;
constexpr int threads = 512;

__global__ __launch_bounds__(threads) void mtp_draft_input(const int* token, const int* start,
    int offset, float theta, const __nv_bfloat16* table, const __nv_bfloat16* embedding_gain,
    const __half* carrier, const __nv_bfloat16* carrier_gain, float eps,
    __half* embedding_out, __half* carrier_out, int* position, double2* coefficients) {
    if (blockIdx.x == 0) {
        const auto* embedding = table + static_cast<std::int64_t>(*token) * embedding_dim;
        detail::rmsnorm_fp16_offset_packed_row<embedding_dim, threads, true>(
            nullptr, embedding_gain, embedding_out, eps, 0, embedding);
    } else if (blockIdx.x == 1) {
        detail::rmsnorm_fp16_offset_packed_row<carrier_dim, threads>(
            carrier, carrier_gain, carrier_out, eps, 0);
    } else if (threadIdx.x < 64) {
        stage_short_r64_position(*start + offset, threadIdx.x, theta, position, coefficients);
    }
}

bool row(const Tensor& tensor, DType type, int columns, std::size_t alignment) {
    return tensor.data && tensor.dtype == type && tensor.is_contiguous() &&
        tensor.ne[0] == columns && tensor.ne[1] == 1 && tensor.ne[2] == 1 && tensor.ne[3] == 1 &&
        reinterpret_cast<std::uintptr_t>(tensor.data) % alignment == 0;
}
} // namespace

void prepare_mtp_draft_input(const Tensor& token, const Weight& table, const Tensor& start,
    int offset, float theta, const Tensor& embedding_gain, const Tensor& carrier,
    const Tensor& carrier_gain, float eps, Tensor& embedding_out, Tensor& carrier_out,
    Tensor& position, DeviceSpan rope, cudaStream_t stream) {
    if (!row(token, DType::I32, 1, alignof(int)) || !row(start, DType::I32, 1, alignof(int)) ||
        !row(position, DType::I32, 1, alignof(int)) ||
        table.qtype != QType::BF16_CTRL || table.layout != QuantLayout::Contiguous ||
        table.k != embedding_dim || table.n <= 0 || !table.qdata ||
        reinterpret_cast<std::uintptr_t>(table.qdata) % alignof(uint4) != 0 ||
        !row(embedding_gain, DType::BF16, embedding_dim, alignof(uint4)) ||
        !row(carrier_gain, DType::BF16, carrier_dim, alignof(uint4)) ||
        !row(carrier, DType::FP16, carrier_dim, alignof(uint4)) ||
        !row(embedding_out, DType::FP16, embedding_dim, alignof(uint4)) ||
        !row(carrier_out, DType::FP16, carrier_dim, alignof(uint4)) ||
        !rope.data || rope.bytes < short_indexed_attention_rope_bytes(1) ||
        reinterpret_cast<std::uintptr_t>(rope.data) % alignof(double2) != 0 ||
        offset < 0 || !(theta > 0 && std::isfinite(theta)) || !(eps > 0 && std::isfinite(eps))) {
        throw std::invalid_argument("MTP draft input requires one token, native BF16 weights and FP16 rows");
    }
    mtp_draft_input<<<3, threads, 0, stream>>>(
        static_cast<const int*>(token.data), static_cast<const int*>(start.data), offset, theta,
        static_cast<const __nv_bfloat16*>(table.qdata),
        static_cast<const __nv_bfloat16*>(embedding_gain.data), static_cast<const __half*>(carrier.data),
        static_cast<const __nv_bfloat16*>(carrier_gain.data), eps, static_cast<__half*>(embedding_out.data),
        static_cast<__half*>(carrier_out.data), static_cast<int*>(position.data), static_cast<double2*>(rope.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
