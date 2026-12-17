#include "ninfer/ops/grouped_sparse_index.h"
#include "ninfer/ops/gqa_attention.h"

#include "core/device.h"
#include "core/tensor.h"
#include "ops/common/a16.cuh"
#include "ops/kernel/gqa_attention_kv_quant.cuh"
#include "ops/kernel/rmsnorm.cuh"
#include "ops/kernel/rope.cuh"
#include <type_traits>

#include <cuda_bf16.h>
#include <cmath>
#include <stdexcept>

namespace ninfer::ops {
namespace {
bool shape(const Tensor& x,DType dtype,int a,int b=1){
    return x.data && x.dtype==dtype && x.is_contiguous() && x.ne[0]==a &&
        x.ne[1]==b && x.ne[2]==1 && x.ne[3]==1;
}
template<class A16>
__device__ A16 key_mean(const A16* keys, int stride, const A16* history, int token, int d) {
    using Sum = std::conditional_t<std::is_same_v<A16, __half>, double, float>;
    Sum sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = token - 3 + j;
        sum += detail::a16_value(p < 0 ? history[(p + 3) * 128 + d] : keys[p * stride + d]);
    }
    return detail::a16_round<A16>(sum * .25F);
}

template<class A16>
__global__ void mean(const A16* keys,const A16* history,A16* out){
    const int d=threadIdx.x,t=blockIdx.x;
    out[t*128+d] = key_mean(keys, 128, history, t, d);
}

template<int Dimension>
__device__ __forceinline__ void normalize_rotate(const __half (&input)[Dimension / 128],
                                                  const __nv_bfloat16* weight, float eps,
                                                  const double2* coefficients, __half* output) {
    const int tid = threadIdx.x;
    double values[Dimension / 128], sum = 0;
#pragma unroll
    for (int i = 0; i < Dimension / 128; ++i) {
        values[i] = __half2float(input[i]);
        sum += values[i] * values[i];
    }
    const double inverse = rmsnorm_fp16_inverse(sum, Dimension, eps);
    __shared__ __half rotary_input[64];
#pragma unroll
    for (int i = 0; i < Dimension / 128; ++i) {
        const int d = tid + i * 128;
        const auto normalized = __double2half(values[i] * inverse *
            (1. + static_cast<double>(__bfloat162float(weight[d]))));
        if (d < 64) rotary_input[d] = normalized;
        else output[d] = normalized;
    }
    // Each pair's upper half was produced by warp 1.
    __syncthreads();
    if (tid < 32) {
        rope_fp16_r64_pair(coefficients[tid], rotary_input[tid], rotary_input[tid + 32],
                           output[tid], output[tid + 32]);
    }
}

struct ShortIndexInputPointers {
    const __half* query_gate;
    const __half* key;
    const __half* index;
    const __half* history;
    const int* positions;
    const double2* rope;
};
struct ShortIndexNormPointers {
    const __nv_bfloat16* query;
    const __nv_bfloat16* key;
    const __nv_bfloat16* index_query;
    const __nv_bfloat16* index_key;
};
struct ShortIndexOutputPointers {
    __half* query;
    __half* gate;
    __half* key;
    __half* index_query;
    __half* index_records;
    __half* index_cache;
    __half* next_history;
};

struct ShortKvAppend {
    const __half* value;
    const int* table;
    std::int8_t* keys;
    std::int8_t* values;
    __half* key_scale;
    __half* value_scale;
    __half* dense_kv;
};

template<bool DenseKv>
__device__ __forceinline__ void append_short_group(const __half* input, int page, int row,
                                                  std::int8_t* codes, __half* scales, int position, __half* dense) {
    const int lane = threadIdx.x & 31;
    const int group = threadIdx.x / 32;
    const int dim = group * kGqaKvQuantGroup;
    const auto quantized = gqa_kv_quant_pair(__half2float(input[dim + lane]),
                                           __half2float(input[dim + lane + 32]));
    const auto offset = paged_kv_element_offset<256, 1>(page, 0, row, dim);
    codes[offset + lane] = quantized.low;
    codes[offset + lane + 32] = quantized.high;
    if (lane == 0) scales[paged_kv_element_offset<4, 1>(page, 0, row, group)] = quantized.scale;
    if constexpr (DenseKv) {
        if (position < kGqaShortDensePositionLimit) {
            const float represented_scale = __half2float(quantized.scale);
            auto* image = dense + position * 256 + dim + lane;
            image[0] = __float2half_rn(static_cast<float>(quantized.low) * represented_scale);
            image[32] = __float2half_rn(static_cast<float>(quantized.high) * represented_scale);
        }
    }
}

struct ShortIndexArgs {
    ShortIndexInputPointers input;
    ShortIndexNormPointers norm;
    ShortIndexOutputPointers output;
    ShortKvAppend append;
};

template<int QueryHeads, bool AdvanceHistory, bool AppendKv, bool DenseKv>
__device__ __forceinline__ void prepare_short_body(const ShortIndexArgs& args, float eps) {
    const auto& input = args.input;
    const auto& norm = args.norm;
    const auto& out = args.output;
    const auto& append = args.append;
    const int token = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const int position = input.positions[token];
    const auto* coefficients = input.rope + token * 64;
    if (row <= QueryHeads) {
        const int head = token * QueryHeads + row;
        const bool query = row < QueryHeads;
        const auto* source = query ? input.query_gate + head * 512 : input.key + token * 256;
        auto* destination = query ? out.query + head * 256 : out.key + token * 256;
        if (query) {
            auto* gate = out.gate + head * 256;
            gate[tid] = source[256 + tid];
            gate[128 + tid] = source[384 + tid];
        }
        const __half values[2]{source[tid], source[128 + tid]};
        normalize_rotate<256>(values, query ? norm.query : norm.key, eps, coefficients, destination);
        if constexpr (AppendKv) {
            if (!query) {
                // Warp 0 writes both rotated halves. Join before reading
                // the complete rounded key for the group-64 quantizer.
                __syncthreads();
                int page = (tid & 31) == 0 ? paged_kv_physical_page(append.table, position) : 0;
                page = __shfl_sync(0xffffffffU, page, 0);
                const int row = position & kPagedKVPageMask;
                auto* dense_values = append.dense_kv;
                if constexpr (DenseKv) dense_values += 256 * kGqaShortDensePositionLimit;
                append_short_group<DenseKv>(destination, page, row, append.keys, append.key_scale,
                                            position, append.dense_kv);
                append_short_group<DenseKv>(append.value + token * 256, page, row, append.values,
                                            append.value_scale, position, dense_values);
            }
        }
    } else if (row <= QueryHeads + 4 && out.index_query) {
        const int head = row - (QueryHeads + 1);
        const __half values[1]{input.index[token * 640 + head * 128 + tid]};
        normalize_rotate<128>(values, norm.index_query, eps, coefficients,
                              out.index_query + (token * 4 + head) * 128);
    } else {
        const auto* raw_keys = input.index + 512;
        out.index_records[token * 128 + tid] = raw_keys[token * 640 + tid];
        if ((position & 3) == 3) {
            const __half values[1]{key_mean(raw_keys, 640, input.history, token, tid)};
            normalize_rotate<128>(values, norm.index_key, eps, coefficients + 32,
                                  out.index_cache + (position / 4) * 128);
        }
        if constexpr (AdvanceHistory) {
            const auto previous = input.history[tid + 128];
            const auto latest = input.history[tid + 256];
            out.next_history[tid] = previous;
            out.next_history[tid + 128] = latest;
            out.next_history[tid + 256] = raw_keys[tid];
        }
    }
}

template<int QueryHeads, bool AdvanceHistory, bool AppendKv, bool DenseKv>
__global__ void prepare_short_indexed(const __grid_constant__ ShortIndexArgs args, float eps) {
    prepare_short_body<QueryHeads,AdvanceHistory,AppendKv,DenseKv>(args,eps);
}

struct ShortIndexBatch { ShortIndexArgs lane[8]; };
template<bool DenseKv>
__global__ void prepare_short_batch(const __grid_constant__ ShortIndexBatch args, float eps) {
    prepare_short_body<4,false,true,DenseKv>(args.lane[blockIdx.z],eps);
}

__global__ void stage_short_positions(const int* start, int offset, float theta,
                                      int* positions, double2* rope) {
    const int token = blockIdx.x;
    const int position = *start + offset + token;
    stage_short_r64_position(position, threadIdx.x, theta, positions + token, rope + token * 64);
}

__device__ int prompt_axis(const int* axes, int length, int delta, int logical, int axis) {
    return logical < length ? axes[logical * 3 + axis] : logical + delta;
}

__global__ void stage_multimodal_positions(const int* start, int offset, const int* axes,
    const int* extent, int tokens, int* positions, int* rotary, int* grouped) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens) return;
    const int logical = *start + offset + t;
    positions[t] = logical;
#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        rotary[axis * tokens + t] = prompt_axis(axes, extent[0], extent[1], logical, axis);
        grouped[axis * tokens + t] = prompt_axis(axes, extent[0], extent[1], logical & ~3, axis);
    }
}

__global__ void stage_short_multimodal_positions(const int* start, int offset, const int* axes,
    const int* extent, float theta, int* positions, double2* rope) {
    const int t = blockIdx.x, lane = threadIdx.x;
    const int logical = *start + offset + t;
    if (lane == 0) positions[t] = logical;
    const int pair = lane & 31;
    const int anchor = lane < 32 ? logical : logical & ~3;
    const int rotary = prompt_axis(axes, extent[0], extent[1], anchor, pair % 3);
    rope[t * 64 + lane] = rope_r64_coefficients(rotary, pair, theta);
}

bool valid_rope_image(DeviceSpan rope, int tokens) {
    return rope.data && rope.bytes >= short_indexed_attention_rope_bytes(tokens) &&
        reinterpret_cast<std::uintptr_t>(rope.data) % alignof(double2) == 0;
}
template<class A16>
__global__ void store(const A16* keys,const int* positions,A16* cache){
    const int d=threadIdx.x,t=blockIdx.x,p=positions[t];
    if((p&3)==3)cache[static_cast<std::int64_t>(p/4)*128+d]=keys[t*128+d];
}
__global__ void commit_raw_keys(const std::uint16_t* keys, const int* accepted,
                                std::uint16_t* history, int tokens) {
    const int count = *accepted;
    if (count == 0) return;
    const auto layer = static_cast<std::int64_t>(blockIdx.x);
    const auto* candidate = keys + layer * tokens * 128 + threadIdx.x;
    auto* current = history + layer * 3 * 128 + threadIdx.x;
    std::uint16_t next[3];
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
        const int token = count - 3 + slot;
        next[slot] = token < 0 ? current[(token + 3) * 128] : candidate[token * 128];
    }
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) current[slot * 128] = next[slot];
}
__global__ void group_positions(const int* positions,int* output,int tokens){
    const int t=blockIdx.x*256+threadIdx.x;if(t<tokens)output[t]=positions[t]&~3;
}
} // namespace

void stage_short_indexed_attention_positions(const Tensor& start, int offset, float theta,
                                             Tensor& positions, DeviceSpan rope,
                                             cudaStream_t stream) {
    const int tokens = positions.ne[0];
    if (tokens < 1 || tokens > 8 || !shape(start, DType::I32, 1) ||
        !shape(positions, DType::I32, tokens) || !valid_rope_image(rope, tokens) ||
        offset < 0 || !(theta > 0 && std::isfinite(theta))) {
        throw std::invalid_argument("short indexed attention positions require an I32 start and a writable RoPE image");
    }
    stage_short_positions<<<tokens, 64, 0, stream>>>(static_cast<const int*>(start.data), offset,
        theta, static_cast<int*>(positions.data), static_cast<double2*>(rope.data));
    CUDA_CHECK(cudaGetLastError());
}

void stage_multimodal_indexed_attention_positions(
    const Tensor& start, int offset, const Tensor& prompt_axes, const Tensor& prompt_extent,
    float theta, Tensor& positions, Tensor& rope_positions, Tensor& group_rope_positions,
    DeviceSpan short_rope, cudaStream_t stream) {
    const int tokens = positions.ne[0];
    if (tokens <= 0 || offset < 0 || !shape(start, DType::I32, 1) ||
        !shape(prompt_extent, DType::I32, 2) || prompt_axes.ne[1] <= 0 ||
        !shape(prompt_axes, DType::I32, 3, prompt_axes.ne[1]) ||
        !shape(positions, DType::I32, tokens) || !(theta > 0 && std::isfinite(theta))) {
        throw std::invalid_argument("multimodal QSA positions require I32 logical and prompt axes");
    }
    const auto* first = static_cast<const int*>(start.data);
    const auto* axes = static_cast<const int*>(prompt_axes.data);
    const auto* extent = static_cast<const int*>(prompt_extent.data);
    auto* logical = static_cast<int*>(positions.data);
    if (short_rope.data) {
        if (tokens > 8 || !valid_rope_image(short_rope, tokens) ||
            rope_positions.data || group_rope_positions.data) {
            throw std::invalid_argument("multimodal QSA short positions require a bounded RoPE image");
        }
        stage_short_multimodal_positions<<<tokens, 64, 0, stream>>>(
            first, offset, axes, extent, theta, logical, static_cast<double2*>(short_rope.data));
    } else {
        if (!shape(rope_positions, DType::I32, tokens, 3) ||
            !shape(group_rope_positions, DType::I32, tokens, 3)) {
            throw std::invalid_argument("multimodal QSA positions require two I32 [T,3] outputs");
        }
        stage_multimodal_positions<<<(tokens + 255) / 256, 256, 0, stream>>>(
            first, offset, axes, extent, tokens, logical, static_cast<int*>(rope_positions.data),
            static_cast<int*>(group_rope_positions.data));
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {
ShortIndexArgs short_index_args(const ShortIndexedAttentionInput& input,
                                const ShortIndexedAttentionNorms& norms, float eps,
                                const ShortIndexedAttentionOutput& output, ShortKvAppend append) {
    const int tokens = input.positions.ne[0];
    const bool history_only = append.value && !input.query_gate.data && !output.query.data &&
        !output.gate.data && !output.index_query.data && !output.next_history.data;
    const int query_heads = input.query_gate.ne[1];
    const auto heads = [tokens](const Tensor& x, int dim, int count) {
        return x.data && x.dtype == DType::FP16 && x.is_contiguous() &&
            x.ne[0] == dim && x.ne[1] == count && x.ne[2] == tokens && x.ne[3] == 1;
    };
    if (tokens < 1 || tokens > 8 || !shape(input.positions, DType::I32, tokens) ||
        !valid_rope_image(input.rope, tokens) ||
        (!history_only && query_heads != 4 && query_heads != 8) ||
        (!history_only && !heads(input.query_gate, 512, query_heads)) || !heads(input.key, 256, 1) ||
        !shape(input.index, DType::FP16, 640, tokens) || !shape(input.history, DType::FP16, 128, 3) ||
        !shape(norms.query, DType::BF16, 256) || !shape(norms.key, DType::BF16, 256) ||
        !shape(norms.index_query, DType::BF16, 128) || !shape(norms.index_key, DType::BF16, 128) ||
        (!history_only && (!heads(output.query, 256, query_heads) || !heads(output.gate, 256, query_heads))) ||
        !heads(output.key, 256, 1) || (output.index_query.data && !heads(output.index_query, 128, 4)) ||
        !shape(output.index_records, DType::FP16, 128, tokens) || output.index_cache.ne[1] < 1 ||
        !shape(output.index_cache, DType::FP16, 128, output.index_cache.ne[1]) ||
        !(eps > 0 && std::isfinite(eps))) {
        throw std::invalid_argument("short indexed attention requires contiguous FP16 H4/H8 inputs and BF16 norm weights");
    }
    if (output.next_history.data &&
        (tokens != 1 || !shape(output.next_history, DType::FP16, 128, 3))) {
        throw std::invalid_argument("proposal history requires one indexed attention token");
    }
    const ShortIndexInputPointers source{
        static_cast<const __half*>(input.query_gate.data), static_cast<const __half*>(input.key.data),
        static_cast<const __half*>(input.index.data), static_cast<const __half*>(input.history.data),
        static_cast<const int*>(input.positions.data), static_cast<const double2*>(input.rope.data)};
    const ShortIndexNormPointers weights{
        static_cast<const __nv_bfloat16*>(norms.query.data), static_cast<const __nv_bfloat16*>(norms.key.data),
        static_cast<const __nv_bfloat16*>(norms.index_query.data), static_cast<const __nv_bfloat16*>(norms.index_key.data)};
    const ShortIndexOutputPointers destination{
        static_cast<__half*>(output.query.data), static_cast<__half*>(output.gate.data),
        static_cast<__half*>(output.key.data), static_cast<__half*>(output.index_query.data),
        static_cast<__half*>(output.index_records.data), static_cast<__half*>(output.index_cache.data),
        static_cast<__half*>(output.next_history.data)};
    return {source, weights, destination, append};
}

template<bool AppendKv, bool DenseKv = false>
void launch_short_indexed_attention(const ShortIndexArgs& args, float eps, int tokens,
                                     int query_heads, cudaStream_t stream) {
    const auto launch=[&]<int QueryHeads>(){
        const int rows = QueryHeads + (args.output.index_query ? 6 : 2);
        if (args.output.next_history)
            prepare_short_indexed<QueryHeads,true,AppendKv,DenseKv><<<dim3(1,rows),128,0,stream>>>(args,eps);
        else
            prepare_short_indexed<QueryHeads,false,AppendKv,DenseKv><<<dim3(tokens,rows),128,0,stream>>>(args,eps);
    };
    if (!args.input.query_gate) launch.template operator()<0>();
    else if constexpr (DenseKv) launch.template operator()<4>();
    else if (query_heads == 8) launch.template operator()<8>();
    else launch.template operator()<4>();
    CUDA_CHECK(cudaGetLastError());
}

ShortKvAppend short_kv_append(const ShortIndexedAttentionInput& input, const Tensor& value,
                              const PagedKVLayerView& cache, const Tensor& dense_kv) {
    const int pages = cache.k_pages.ne[3];
    const int logical_pages = cache.block_table.ne[0];
    const bool ram = cache.read_indices.data || cache.read_table.data || cache.read_capacity;
    const auto plane = [pages](const Tensor& tensor, DType dtype, int leading) {
        return tensor.data && tensor.dtype == dtype && tensor.is_contiguous() &&
            tensor.ne[0] == leading && tensor.ne[1] == kPagedKVPageSize &&
            tensor.ne[2] == 1 && tensor.ne[3] == pages;
    };
    if (!value.data || value.dtype != DType::FP16 || !value.is_contiguous() ||
        value.ne[0] != 256 || value.ne[1] != 1 || value.ne[2] != input.positions.ne[0] || value.ne[3] != 1 ||
        pages <= 0 || cache.dtype != DType::I8 || cache.head_dim != 256 ||
        cache.num_kv_heads != 1 || cache.quant_group != kGqaKvQuantGroup ||
        !plane(cache.k_pages, DType::I8, 256) || !plane(cache.v_pages, DType::I8, 256) ||
        !plane(cache.k_scale_pages, DType::FP16, 4) || !plane(cache.v_scale_pages, DType::FP16, 4) ||
        logical_pages <= 0 || !shape(cache.block_table, DType::I32, logical_pages) ||
        (ram && (cache.read_capacity == 0 || cache.read_capacity > static_cast<std::uint32_t>(pages) * kPagedKVPageSize ||
                 !shape(cache.read_indices,DType::I32,logical_pages) ||
                 !shape(cache.read_table,DType::I32,logical_pages)))) {
        throw std::invalid_argument("short indexed attention append requires single-head INT8-G64 KV and FP16 values");
    }
    if (dense_kv.data && (ram || input.query_gate.ne[1] != 4 || !dense_kv.is_contiguous() ||
        dense_kv.dtype != DType::FP16 ||
        dense_kv.ne[0] != 256 || dense_kv.ne[1] != kGqaShortDensePositionLimit ||
        dense_kv.ne[2] != 2 || dense_kv.ne[3] != 1)) {
        throw std::invalid_argument("short indexed attention dense dequantization requires FP16 [256,2560,2]");
    }
    return {
        static_cast<const __half*>(value.data), static_cast<const int*>(cache.block_table.data),
        static_cast<std::int8_t*>(cache.k_pages.data), static_cast<std::int8_t*>(cache.v_pages.data),
        static_cast<__half*>(cache.k_scale_pages.data), static_cast<__half*>(cache.v_scale_pages.data),
        static_cast<__half*>(dense_kv.data)};
}
} // namespace

void prepare_short_indexed_attention(const ShortIndexedAttentionInput& input,
                                     const ShortIndexedAttentionNorms& norms, float eps,
                                     const ShortIndexedAttentionOutput& output, cudaStream_t stream) {
    const auto args = short_index_args(input, norms, eps, output, {});
    launch_short_indexed_attention<false>(args, eps, input.positions.ne[0], input.query_gate.ne[1], stream);
}

void prepare_short_indexed_attention(const ShortIndexedAttentionInput& input,
                                     const ShortIndexedAttentionNorms& norms, float eps,
                                     const ShortIndexedAttentionOutput& output, const Tensor& value,
                                     const PagedKVLayerView& cache, cudaStream_t stream, const Tensor& dense_kv) {
    const auto args = short_index_args(input, norms, eps, output, short_kv_append(input,value,cache,dense_kv));
    const int tokens = input.positions.ne[0], heads = input.query_gate.ne[1];
    if (dense_kv.data) launch_short_indexed_attention<true, true>(args,eps,tokens,heads,stream);
    else launch_short_indexed_attention<true>(args,eps,tokens,heads,stream);
}

void prepare_short_indexed_attention_batch(const std::array<ShortIndexedAttentionLane,8>& lanes,
                                           const ShortIndexedAttentionNorms& norms, float eps,
                                           cudaStream_t stream) {
    const bool dense = lanes.front().dense_kv.data != nullptr;
    ShortIndexBatch batch;
    for (int i = 0; i < 8; ++i) {
        const auto& a = lanes[i];
        if (a.input.positions.ne[0] != 8 || a.input.query_gate.ne[1] != 4 || !a.input.query_gate.data ||
            (a.dense_kv.data != nullptr) != dense || (a.output.index_query.data != nullptr) == dense)
            throw std::invalid_argument("short indexed attention batch requires uniform H4 T8 verifier lanes");
        batch.lane[i] = short_index_args(a.input, norms, eps, a.output,
            short_kv_append(a.input, a.value, a.cache, a.dense_kv));
    }
    if (dense) prepare_short_batch<true><<<dim3(8,6,8),128,0,stream>>>(batch,eps);
    else prepare_short_batch<false><<<dim3(8,10,8),128,0,stream>>>(batch,eps);
    CUDA_CHECK(cudaGetLastError());
}

void four_key_mean(const Tensor& keys,const Tensor& previous,Tensor& means,cudaStream_t stream){
    const int tokens=keys.ne[1];
    if(tokens<=0 || !detail::is_a16(keys.dtype) || !shape(keys,keys.dtype,128,tokens) || !shape(previous,keys.dtype,128,3) ||
        !shape(means,keys.dtype,128,tokens))
        throw std::invalid_argument("QSA compression requires raw D128 keys and three history columns");
    const auto launch=[&]<class A16>(){
    mean<A16><<<tokens,128,0,stream>>>(static_cast<const A16*>(keys.data),
        static_cast<const A16*>(previous.data),static_cast<A16*>(means.data));
    };
    if(keys.dtype==DType::FP16)launch.template operator()<__half>();else launch.template operator()<__nv_bfloat16>();
    CUDA_CHECK(cudaGetLastError());
}
void compressed_key_store(const Tensor& keys,const Tensor& positions,Tensor& cache,cudaStream_t stream){
    const int tokens=keys.ne[1],groups=cache.ne[1];
    if(tokens<=0 || !detail::is_a16(keys.dtype) || groups<=0 || !shape(keys,keys.dtype,128,tokens) ||
        !shape(positions,DType::I32,tokens) || !shape(cache,keys.dtype,128,groups))
        throw std::invalid_argument("QSA store requires normalized/rotated D128 keys and a compressed bank");
    const auto launch=[&]<class A16>(){
    store<A16><<<tokens,128,0,stream>>>(static_cast<const A16*>(keys.data),
        static_cast<const int*>(positions.data),static_cast<A16*>(cache.data));
    };
    if(keys.dtype==DType::FP16)launch.template operator()<__half>();else launch.template operator()<__nv_bfloat16>();
    CUDA_CHECK(cudaGetLastError());
}
void indexer_key_history(const Tensor& keys, const Tensor& accepted,
                         Tensor& history, cudaStream_t stream) {
    const int tokens = keys.ne[1], layers = keys.ne[2];
    if (tokens <= 0 || layers <= 0 || !detail::is_a16(keys.dtype) || !keys.data || !history.data ||
        !keys.is_contiguous() || !history.is_contiguous() || keys.ne[0] != 128 || keys.ne[3] != 1 ||
        history.dtype != keys.dtype || history.ne[0] != 128 || history.ne[1] != 3 ||
        history.ne[2] != layers || history.ne[3] != 1 || !shape(accepted, DType::I32, 1) ||
        keys.data == history.data) {
        throw std::invalid_argument("QSA history requires matching A16 D128 layer banks");
    }
    commit_raw_keys<<<layers,128,0,stream>>>(static_cast<const std::uint16_t*>(keys.data),
        static_cast<const int*>(accepted.data), static_cast<std::uint16_t*>(history.data), tokens);
    CUDA_CHECK(cudaGetLastError());
}
void four_key_group_positions(const Tensor& positions,Tensor& output,cudaStream_t stream){
    const int tokens=positions.ne[0];
    if(tokens<=0 || !shape(positions,DType::I32,tokens) || !shape(output,DType::I32,tokens))
        throw std::invalid_argument("QSA group positions require nonnegative I32 vectors");
    group_positions<<<(tokens+255)/256,256,0,stream>>>(static_cast<const int*>(positions.data),static_cast<int*>(output.data),tokens);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops
