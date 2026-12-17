#include "ninfer/ops/causal_swa.h"

#include "core/device.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int HeadDim = 128;
constexpr int QueryHeads = 16;
constexpr int KvHeads = 2;
constexpr int Group = QueryHeads / KvHeads;
constexpr int Window = 2048;
constexpr int TileKeys = 32;
constexpr int Splits = Window / TileKeys;
constexpr int Record = HeadDim + 4;
constexpr float Scale = 0.08838834764831845F;

__device__ __forceinline__ float sum_warp(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        x += __shfl_xor_sync(0xffffffffU, x, offset);
    return x;
}

// All eight heads in the group share staged original BF16 keys and values.
// Eight lanes evaluate one score so a warp evaluates four keys at once.
// The exact window mask is applied before a slot or temporary row is read.
__global__ __launch_bounds__(256, 2)
void causal_swa_partial(const __nv_bfloat16* __restrict__ q,
                        const __nv_bfloat16* __restrict__ query_k,
                        const __nv_bfloat16* __restrict__ query_v,
                        const std::int32_t* __restrict__ committed_length,
                        const __nv_bfloat16* __restrict__ ring_k,
                        const __nv_bfloat16* __restrict__ ring_v,
                        float* __restrict__ partial) {
    constexpr int Stride = HeadDim + 8;
    constexpr int LanesPerScore = 8;
    constexpr int KeysPerWarp = 32 / LanesPerScore;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid & 31;
    const int kv_head = blockIdx.x;
    const int token = blockIdx.y;
    const int split = blockIdx.z;
    const int length = *committed_length;
    if (length < 0 || length > 2147483647 - (token + 1)) return;
    const int position = length + token;
    const int valid = min(position + 1, Window) - split * TileKeys;
    if (valid <= 0) return;
    const int count = min(valid, TileKeys);
    const int first = max(0, position - (Window - 1)) + split * TileKeys;
    const int head = kv_head * Group + warp;
    const int row = token * QueryHeads + head;

    __shared__ __align__(16) __nv_bfloat16 keys[TileKeys][Stride];
    __shared__ __align__(16) __nv_bfloat16 values[TileKeys][Stride];
    __shared__ float scores[Group][TileKeys];
    for (int pack = tid; pack < count * (HeadDim / 8); pack += blockDim.x) {
        const int tile_row = pack / (HeadDim / 8);
        const int d = (pack % (HeadDim / 8)) * 8;
        const int key_position = first + tile_row;
        const bool from_ring = key_position < length;
        const int source = from_ring
            ? ((kv_head * Window + (key_position & (Window - 1))) * HeadDim + d)
            : (((key_position - length) * KvHeads + kv_head) * HeadDim + d);
        *reinterpret_cast<uint4*>(&keys[tile_row][d]) =
            *reinterpret_cast<const uint4*>((from_ring ? ring_k : query_k) + source);
        *reinterpret_cast<uint4*>(&values[tile_row][d]) =
            *reinterpret_cast<const uint4*>((from_ring ? ring_v : query_v) + source);
    }
    __syncthreads();

    float query[HeadDim / LanesPerScore];
    const int d0 = lane % LanesPerScore;
#pragma unroll
    for (int i = 0; i < HeadDim / LanesPerScore; ++i)
        query[i] = __bfloat162float(q[row * HeadDim + d0 + i * LanesPerScore]);

    for (int tile_row = lane / LanesPerScore; tile_row < TileKeys; tile_row += KeysPerWarp) {
        float dot = 0.F;
        if (tile_row < count) {
#pragma unroll
            for (int i = 0; i < HeadDim / LanesPerScore; ++i)
                dot = fmaf(query[i], __bfloat162float(keys[tile_row][d0 + i * LanesPerScore]), dot);
        }
        for (int stride = LanesPerScore / 2; stride > 0; stride /= 2)
            dot += __shfl_xor_sync(0xffffffffU, dot, stride);
        if (d0 == 0) scores[warp][tile_row] = tile_row < count ? dot * Scale : -CUDART_INF_F;
    }
    __syncwarp();
    const float score = scores[warp][lane];
    float maximum = score;
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, offset));
    const float probability = lane < count ? expf(score - maximum) : 0.F;
    const float denominator = sum_warp(probability);
    scores[warp][lane] = probability;
    __syncwarp();

    float result[4]{};
    for (int key = 0; key < count; ++key) {
        const float weight = scores[warp][key];
        const auto* pairs=reinterpret_cast<const __nv_bfloat162*>(values[key]);
        const auto low=__bfloat1622float2(pairs[lane]);
        const auto high=__bfloat1622float2(pairs[lane+32]);
        result[0]=fmaf(weight,low.x,result[0]);result[1]=fmaf(weight,low.y,result[1]);
        result[2]=fmaf(weight,high.x,result[2]);result[3]=fmaf(weight,high.y,result[3]);
    }

    float* output = partial + (row * Splits + split) * Record;
    output[lane*2]=result[0];output[lane*2+1]=result[1];
    output[lane*2+64]=result[2];output[lane*2+65]=result[3];
    if (lane == 0) {
        output[HeadDim] = maximum;
        output[HeadDim + 1] = denominator;
    }
}

__global__ __launch_bounds__(128, 2)
void causal_swa_merge(const std::int32_t* __restrict__ committed_length,
                      const float* __restrict__ partial,
                      __nv_bfloat16* __restrict__ out) {
    const int token = blockIdx.y;
    const int row = token * QueryHeads + blockIdx.x;
    const int d = threadIdx.x;
    const int length = *committed_length;
    if (length < 0 || length > 2147483647 - (token + 1)) {
        out[row * HeadDim + d] = __float2bfloat16(0.F);
        return;
    }
    const int count = min(length + token + 1, Window);
    const int splits = (count + TileKeys - 1) / TileKeys;
    const float* input = partial + row * Splits * Record;
    __shared__ float weights[Splits];
    __shared__ float denominator;
    if (d < 32) {
        const float first = d < splits ? input[d * Record + HeadDim] : -CUDART_INF_F;
        const int second_index = d + 32;
        const float second = second_index < splits ? input[second_index * Record + HeadDim] : -CUDART_INF_F;
        float maximum = fmaxf(first, second);
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, offset));
        const float a = d < splits ? expf(first - maximum) : 0.F;
        const float b = second_index < splits ? expf(second - maximum) : 0.F;
        weights[d] = a;
        weights[second_index] = b;
        const float s0 = d < splits ? input[d * Record + HeadDim + 1] * a : 0.F;
        const float s1 = second_index < splits ? input[second_index * Record + HeadDim + 1] * b : 0.F;
        const float total = sum_warp(s0 + s1);
        if (d == 0) denominator = total;
    }
    __syncthreads();
    float numerator = 0.F;
    for (int split = 0; split < splits; ++split)
        numerator = fmaf(weights[split], input[split * Record + d], numerator);
    out[row * HeadDim + d] = __float2bfloat16(numerator / denominator);
}

bool matches(const Tensor& t, DType dtype, int a, int b = 1, int c = 1) {
    return t.data && t.dtype == dtype && t.is_contiguous() && t.ne[0] == a &&
        t.ne[1] == b && t.ne[2] == c && t.ne[3] == 1;
}

bool aligned_16(const Tensor& t) {
    return reinterpret_cast<std::uintptr_t>(t.data) % alignof(uint4) == 0;
}

} // namespace

std::size_t causal_swa_workspace_bytes(int tokens) {
    if (tokens < 1 || tokens > 8) throw std::invalid_argument("causal_swa requires 1..8 queries");
    return sizeof(float) * Record * Splits * QueryHeads * tokens;
}

void causal_swa(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                const Tensor& committed_length, const CyclicKVCacheLayerView& context,
                WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    const int tokens = q.ne[2];
    const auto bytes = causal_swa_workspace_bytes(tokens);
    if (!matches(q, DType::BF16, HeadDim, QueryHeads, tokens) ||
        !matches(out, DType::BF16, HeadDim, QueryHeads, tokens) ||
        !matches(query_k, DType::BF16, HeadDim, KvHeads, tokens) ||
        !matches(query_v, DType::BF16, HeadDim, KvHeads, tokens) ||
        !matches(committed_length, DType::I32, 1) ||
        context.capacity != Window || context.padded_capacity != Window ||
        context.num_kv_heads != KvHeads || context.head_dim != HeadDim || context.lane_capacity != 1 ||
        !matches(context.k, DType::BF16, HeadDim, Window, KvHeads) ||
        !matches(context.v, DType::BF16, HeadDim, Window, KvHeads) ||
        !aligned_16(query_k) || !aligned_16(query_v) || !aligned_16(context.k) || !aligned_16(context.v))
        throw std::invalid_argument("causal_swa expects contiguous D128/Q16/KV2 BF16 and a 2048-slot cyclic context");
    auto scope = workspace.scope();
    auto* partial = static_cast<float*>(workspace.alloc_bytes(bytes).data);
    const auto* length = static_cast<const std::int32_t*>(committed_length.data);
    causal_swa_partial<<<dim3(KvHeads, tokens, Splits), Group * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(query_k.data),
        static_cast<const __nv_bfloat16*>(query_v.data), length,
        static_cast<const __nv_bfloat16*>(context.k.data), static_cast<const __nv_bfloat16*>(context.v.data), partial);
    causal_swa_merge<<<dim3(QueryHeads, tokens), HeadDim, 0, stream>>>(
        length, partial, static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
