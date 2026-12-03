#include "ops/proposal_argmax/launch.h"

#include "core/device.h"
#include "ops/linear/q4/q4_rowsplit_gemv.cuh"
#include "ops/kernel/tp4_argmax_packet.cuh"

#ifdef NINFER_VOLTA_BUILD
namespace ninfer::ops::detail {
namespace {

__global__ __launch_bounds__(256, 4) void q4_proposal_fp32_partial(
    const std::uint8_t* __restrict__ codes, const std::uint16_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ y, int* __restrict__ indices) {
    constexpr int K = 5120;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const auto* code_row = codes + static_cast<std::int64_t>(row) * (K / 2);
    const auto* scale_row = scales + static_cast<std::int64_t>(row) * (K / 64);
    float accumulator = 0.0F;
#pragma unroll 4
    for (int phase = 0; phase < K / 256; ++phase) {
        const int kk = phase * 256 + lane * 8;
        const auto packed = __ldg(reinterpret_cast<const std::uint32_t*>(code_row + kk / 2));
        const auto scale = scale_row[kk / 64];
        float weights[8];
        Q4SimtDecodeAtom::decode_eight(packed, scale, weights);
        const uint4 raw = *reinterpret_cast<const uint4*>(x + kk);
        const auto* activation = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            accumulator = fmaf(weights[j], __bfloat162float(activation[j]), accumulator);
        }
    }
    accumulator = warp_reduce_sum(accumulator);
    __shared__ float scores[8];
    if (lane == 0) { scores[threadIdx.x >> 5] = accumulator; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float best = scores[0];
        int index = blockIdx.x * 8;
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (scores[w] > best) {
                best = scores[w];
                index = blockIdx.x * 8 + w;
            }
        }
        y[blockIdx.x] = best;
        indices[blockIdx.x] = index;
    }
}

// One CTA owns one prepacked 32-row tile. The four warps each
// cover one 64-channel group in a phase, reading aligned 16-byte vectors
// across rows. Preserve the original 32 logical lane accumulators per dot.
__global__ __launch_bounds__(128, 8) void q4_proposal_prepacked_fp32_partial(
    const std::uint8_t* __restrict__ codes, const std::uint16_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ y, int* __restrict__ indices) {
    constexpr int K = 5120, Rows = 32;
    const int code_lane = threadIdx.x % Rows;
    const int group_lane = threadIdx.x / Rows;
    const int row = blockIdx.x * Rows + (code_lane / 16) * 4 +
                    ((code_lane % 16) / 4) * 8 + code_lane % 4;
    float accumulated[8] = {};
#pragma unroll 2
    for (int phase = 0; phase < K / 256; ++phase) {
        const int group = blockIdx.x * (K / 64) + phase * 4 + group_lane;
        const auto scale = __ldcs(scales + group * Rows + code_lane);
        const auto* packed = reinterpret_cast<const uint4*>(codes) + group * (2 * Rows) + code_lane;
        const auto* activation = x + phase * 256 + group_lane * 64;
#pragma unroll
        for (int half_group = 0; half_group < 2; ++half_group) {
            const auto word = __ldcs(packed + half_group * Rows);
            const auto* fragments = reinterpret_cast<const unsigned*>(&word);
#pragma unroll
            for (int block = 0; block < 4; ++block) {
                float weights[8];
                Q4SimtDecodeAtom::decode_eight(fragments[block], scale, weights);
                const int fragment = half_group * 4 + block;
                const auto raw = __ldg(reinterpret_cast<const uint4*>(activation + fragment * 8));
                const auto* values = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    accumulated[fragment] = fmaf(weights[i], __bfloat162float(values[i]),
                                                 accumulated[fragment]);
                }
            }
        }
    }
    __shared__ float lane_scores[4][8][Rows];
#pragma unroll
    for (int fragment = 0; fragment < 8; ++fragment) {
        lane_scores[group_lane][fragment][code_lane] = accumulated[fragment];
    }
    __syncthreads();
    if (group_lane != 0) { return; }

    // Match the original 16-, 8-, 4-, 2- and 1-lane reduction tree.
#pragma unroll
    for (int fragment = 0; fragment < 8; ++fragment) {
        accumulated[fragment] = (accumulated[fragment] + lane_scores[2][fragment][code_lane]) +
            (lane_scores[1][fragment][code_lane] + lane_scores[3][fragment][code_lane]);
    }
#pragma unroll
    for (int offset = 4; offset > 0; offset /= 2) {
#pragma unroll
        for (int i = 0; i < offset; ++i) {
            accumulated[i] += accumulated[i + offset];
        }
    }
    float score = accumulated[0];
    int id = row;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        const float peer_score = __shfl_down_sync(0xffffffffu, score, offset);
        const int peer_id = __shfl_down_sync(0xffffffffu, id, offset);
        if (peer_score > score || (peer_score == score && peer_id < id)) {
            score = peer_score;
            id = peer_id;
        }
    }
    if (code_lane == 0) {
        y[blockIdx.x] = score;
        indices[blockIdx.x] = id;
    }
}

struct StoreProposalWinner {
    static constexpr int kLanes = 1;
    float* value;
    int* row;

    __device__ __forceinline__ void operator()(float best, int index) const {
        *value = best;
        *row = index;
    }
};

template <class Publish>
__global__ void q4_proposal_fp32_reduce(const float* values, const int* indices,
                                       int tiles, Publish publish) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float v = __int_as_float(0xff800000);
    int idx = 2147483647;
    for (int i = tid; i < tiles; i += 256) {
        const float x = values[i];
        const int j = indices[i];
        if (x > v || (x == v && j < idx)) { v = x; idx = j; }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        const float x = __shfl_down_sync(0xffffffff, v, d);
        const int j = __shfl_down_sync(0xffffffff, idx, d);
        if (x > v || (x == v && j < idx)) { v = x; idx = j; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp] = v; si[warp] = idx; }
    __syncthreads();
    if (tid == 0) {
        v = sv[0];
        idx = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > v || (sv[w] == v && si[w] < idx)) { v = sv[w]; idx = si[w]; }
        }
    }
    if (tid < Publish::kLanes) publish(v, idx);
}

} // namespace

void proposal_q4_sm70_launch(const Tensor& x, const Weight& w, Tensor& scratch,
                             Tensor& value, Tensor& index, cudaStream_t stream) {
    auto* scores = static_cast<float*>(scratch.data);
    const bool prepacked = w.layout == QuantLayout::VoltaQpnPrepacked;
    const int tiles = w.n / (prepacked ? 32 : 8);
    auto* indices = reinterpret_cast<int*>(scores + tiles);
    const auto* codes = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(w.scales);
    const auto* input = static_cast<const __nv_bfloat16*>(x.data);
    if (prepacked) {
        q4_proposal_prepacked_fp32_partial<<<tiles, 128, 0, stream>>>(
            codes, scales, input, scores, indices);
    } else {
        q4_proposal_fp32_partial<<<tiles, 256, 0, stream>>>(
            codes, scales, input, scores, indices);
    }
    q4_proposal_fp32_reduce<<<1, 256, 0, stream>>>(scores, indices, tiles,
        StoreProposalWinner{static_cast<float*>(value.data), static_cast<int*>(index.data)});
    CUDA_CHECK(cudaGetLastError());
}

void proposal_q4_tp4_packet_sm70_launch(const Tensor& x, const Weight& w,
    const Tensor& scratch, const Tensor& token, const std::int32_t* id_map,
    const std::array<void*, 4>& votes, int rank, cudaStream_t stream) {
    constexpr int Tiles = 32768 / 32;
    auto* scores = static_cast<float*>(scratch.data);
    auto* indices = reinterpret_cast<int*>(scores + Tiles);
    q4_proposal_prepacked_fp32_partial<<<Tiles, 128, 0, stream>>>(
        static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint16_t*>(w.scales),
        static_cast<const __nv_bfloat16*>(x.data), scores, indices);
    const auto publish = [&]<int Rank>() {
        q4_proposal_fp32_reduce<<<1, 256, 0, stream>>>(scores, indices, Tiles,
            Tp4ExchangeWinner<Rank, true>{{static_cast<Tp4WinnerMailboxes*>(votes[0]),
                                          static_cast<Tp4WinnerMailboxes*>(votes[1]),
                                          static_cast<Tp4WinnerMailboxes*>(votes[2]),
                                          static_cast<Tp4WinnerMailboxes*>(votes[3])},
                                         id_map, static_cast<int*>(token.data)});
    };
    switch (rank) {
    case 0: publish.template operator()<0>(); break;
    case 1: publish.template operator()<1>(); break;
    case 2: publish.template operator()<2>(); break;
    case 3: publish.template operator()<3>(); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void proposal_q4_tp2_packet_sm70_launch(const Tensor& x, const Weight& w,
    const Tensor& scratch, const Tensor& token, const std::int32_t* id_map,
    const std::array<void*, 2>& votes, int rank, cudaStream_t stream) {
    const int tiles = w.n / 32;
    auto* scores = static_cast<float*>(scratch.data);
    auto* indices = reinterpret_cast<int*>(scores + tiles);
    q4_proposal_prepacked_fp32_partial<<<tiles, 128, 0, stream>>>(
        static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint16_t*>(w.scales),
        static_cast<const __nv_bfloat16*>(x.data), scores, indices);
    const auto publish = [&]<int Rank>() {
        q4_proposal_fp32_reduce<<<1, 256, 0, stream>>>(scores, indices, tiles,
            Tp2ExchangeWinner<Rank, true>{{static_cast<Tp4WinnerMailboxes*>(votes[0]),
                                          static_cast<Tp4WinnerMailboxes*>(votes[1])},
                                         id_map, static_cast<int*>(token.data), w.n});
    };
    switch (rank) {
    case 0: publish.template operator()<0>(); break;
    case 1: publish.template operator()<1>(); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
#endif
