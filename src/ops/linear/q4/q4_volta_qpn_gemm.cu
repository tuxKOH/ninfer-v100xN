#include "core/device.h"
#include "ops/linear/q4/q4_launch.h"
#include "ops/linear/q4/q4_volta_qpn_gemm.cuh"

#include <cuda_bf16.h>
#include <stdexcept>

namespace ninfer::ops::detail {

#ifdef NINFER_VOLTA_BUILD

namespace {
using S = Q4VoltaQpnSchedule;

__global__ void q4_input_image(const __nv_bfloat16* input, half* image, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { image[i] = __float2half_rn(__bfloat162float(input[i])); }
}

__global__ void pack_proposal_head(const uint4* codes, const std::uint16_t* scales,
    uint4* packed_codes, std::uint16_t* packed_scales, int groups, int entries) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= entries) { return; }
    const int lane = index & 31;
    const int group = index / 32 % groups;
    const int tile = index / (32 * groups);
    const int row = tile * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
    const int source = row * groups + group;
    const int destination = (index - lane) * 2 + lane;
    packed_codes[destination] = codes[source * 2];
    packed_codes[destination + 32] = codes[source * 2 + 1];
    packed_scales[index] = scales[source];
}
} // namespace

void q4_prepack_proposal_sm70(Weight& weight, cudaStream_t stream) {
    if (weight.layout != QuantLayout::RowSplit || weight.qtype != QType::Q4G64_F16S ||
        (weight.n != 32768 && weight.n != 65536) || weight.k != 5120 || weight.padded_shape[1] != weight.k ||
        !weight.qdata || !weight.scales) {
        throw std::invalid_argument("Q4 proposal prepack requires the TP2/TP4 sharded head");
    }
    const int groups = weight.k / 64;
    const int entries = weight.n * groups;
    const auto code_bytes = static_cast<std::size_t>(entries) * 32;
    const auto scale_bytes = static_cast<std::size_t>(entries) * sizeof(std::uint16_t);
    DeviceBuffer scratch(code_bytes + scale_bytes);
    auto* codes = static_cast<uint4*>(scratch.p);
    auto* scales = reinterpret_cast<std::uint16_t*>(static_cast<std::uint8_t*>(scratch.p) + code_bytes);
    pack_proposal_head<<<(entries + 255) / 256, 256, 0, stream>>>(
        static_cast<const uint4*>(weight.qdata), static_cast<const std::uint16_t*>(weight.scales),
        codes, scales, groups, entries);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(weight.qdata), codes, code_bytes,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(weight.scales), scales, scale_bytes,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    weight.layout = QuantLayout::VoltaQpnPrepacked;
}

bool q4_volta_qpn_supported(std::int32_t n, std::int32_t k, std::int32_t t) noexcept {
    if (n <= 0 || t <= 0) { return false; }
    // Whole Q4 groups per lane (the scale is per group and held across it), and one uint4 of
    // activations per mma pair.
    if (k % Q4RowSplitStorage::kGroupK != 0 || k % 8 != 0) { return false; }
    // The CTA's four warps split K by whole groups, so every warp needs at least one.
    if (k / Q4RowSplitStorage::kGroupK < S::kWarps) { return false; }
    return t <= 2 * S::kRowsPerTile;
}

void launch_q4_volta_qpn(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                         std::int32_t weight_row_offset, WorkspaceArena* workspace) {
    const std::int32_t n      = out.ne[0];
    const std::int32_t k      = x.ne[0];
    const std::int32_t t      = x.ne[1];
    const std::int32_t out_ld = static_cast<std::int32_t>(out.nb[1] / sizeof(__nv_bfloat16));
    const std::int32_t padded_groups = w.padded_shape[1] / Q4RowSplitStorage::kGroupK;

    const std::int64_t roff = static_cast<std::int64_t>(weight_row_offset) * padded_groups;
    const auto* codes =
        static_cast<const std::uint8_t*>(w.qdata) + roff * Q4RowSplitStorage::kCodeBytesPerGroup;
    const auto* scales =
        static_cast<const std::uint8_t*>(w.scales) + roff * Q4RowSplitStorage::kScaleBytesPerGroup;

    const dim3 grid(static_cast<unsigned>((n + S::kColsPerCta - 1) / S::kColsPerCta));
    // kBlk = 4 groups = 128 B, one cache line per lane per iteration; measured best at every
    // shape (see q4_volta_qpn_gemm.cuh and the V100 implementation).
#define NINFER_QPN_LAUNCH(TILES, BLK)                                                             \
    q4_volta_qpn_gemm_kernel<TILES, BLK><<<grid, S::kThreads, 0, stream>>>(                       \
        codes, scales, static_cast<const __nv_bfloat16*>(x.data),                                 \
        static_cast<__nv_bfloat16*>(out.data), n, k, t, padded_groups, out_ld)
    const auto image_bytes = q4_qpn_input_image_bytes(n, k, t);
    if (w.layout == QuantLayout::VoltaQpnPrepacked &&
        (image_bytes == 0 || weight_row_offset != 0)) {
        throw std::invalid_argument("Q4 proposal projection outside its packed geometry");
    }
    if (w.layout == QuantLayout::VoltaQpnPrepacked && workspace != nullptr && image_bytes != 0 &&
        workspace->capacity() - workspace->used() >= image_bytes) {
        auto scope = workspace->scope();
        const Tensor packed = workspace->alloc(DType::FP16, {k, t});
        auto* image = static_cast<half*>(packed.data);
        q4_input_image<<<(k * t + 255) / 256, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), image, k * t);
        q4_volta_qpn_gemm_kernel<1, 2, half, true><<<grid, S::kThreads, 0, stream>>>(
            codes, scales, image, static_cast<__nv_bfloat16*>(out.data), n, k, t,
            padded_groups, out_ld);
    } else if (w.layout == QuantLayout::VoltaQpnPrepacked) {
        q4_volta_qpn_gemm_kernel<1, 2, __nv_bfloat16, true><<<grid, S::kThreads, 0, stream>>>(
            codes, scales, static_cast<const __nv_bfloat16*>(x.data),
            static_cast<__nv_bfloat16*>(out.data), n, k, t, padded_groups, out_ld);
    } else if (t <= S::kRowsPerTile) {
        NINFER_QPN_LAUNCH(1, 4);
    } else {
        NINFER_QPN_LAUNCH(2, 4);
    }
#undef NINFER_QPN_LAUNCH
    CUDA_CHECK(cudaGetLastError());
}

#endif // NINFER_VOLTA_BUILD

} // namespace ninfer::ops::detail
