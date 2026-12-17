#include "ninfer/ops/ngram_hash.h"

#include "core/device.h"
#include "core/tensor.h"

#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

__global__ void hash_rows(const std::int32_t* tokens, const std::int32_t* history,
                          NgramHashTables tables, std::int32_t eos,
                          std::int64_t* rows, int count) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= count) return;
    const auto current = static_cast<std::uint64_t>(tokens[token]);
    const auto previous = static_cast<std::uint64_t>(token == 0 ? history[1] : tokens[token - 1]);
    const auto before_previous = static_cast<std::uint64_t>(previous == eos ? eos
        : token == 0 ? history[0] : token == 1 ? history[1] : tokens[token - 2]);
    const auto bigram = current * tables.multipliers[0] ^ previous * tables.multipliers[1];
    const auto trigram = bigram ^ before_previous * tables.multipliers[2];
#pragma unroll
    for (int head = 0; head < 16; ++head) {
        const auto hash = head < 8 ? bigram : trigram;
        rows[static_cast<std::int64_t>(token) * 16 + head] =
            tables.offsets[head] + hash % static_cast<std::uint64_t>(tables.vocabulary_sizes[head]);
    }
}

bool vector(const Tensor& value, DType dtype, int length) {
    return value.data && value.dtype == dtype && value.is_contiguous() &&
           value.ne[0] == length && value.ne[1] == 1 && value.ne[2] == 1 && value.ne[3] == 1;
}
__global__ void accepted_history(const int* tokens, const int* accepted, int* history) {
    const int count = *accepted;
    if (count == 0) return;
    const int previous = count == 1 ? history[1] : tokens[count - 2];
    history[0] = previous;
    history[1] = tokens[count - 1];
}

} // namespace

void ngram_hash_rows(const Tensor& tokens, const Tensor& history,
                     const NgramHashTables& tables, std::int32_t eos,
                     Tensor& rows, cudaStream_t stream) {
    constexpr int vocabulary = 248320;
    const int count = tokens.ne[0];
    if (count <= 0 || !vector(tokens, DType::I32, count) ||
        !vector(history, DType::I32, 2) || eos < 0 || eos >= vocabulary ||
        !rows.data || rows.dtype != DType::I64 || !rows.is_contiguous() ||
        rows.ne[0] != 16 || rows.ne[1] != count || rows.ne[2] != 1 || rows.ne[3] != 1) {
        throw std::invalid_argument("ngram_hash_rows requires I32 [T], I32 [2], and I64 [16,T]");
    }
    constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
    for (const auto multiplier : tables.multipliers) {
        if (multiplier <= 0 || multiplier > maximum / (vocabulary - 1)) {
            throw std::invalid_argument("ngram_hash_rows multiplier exceeds the I64 token-product domain");
        }
    }
    for (int head = 0; head < 16; ++head) {
        if (tables.vocabulary_sizes[head] <= 0 || tables.offsets[head] < 0 ||
            tables.offsets[head] > maximum - (tables.vocabulary_sizes[head] - 1)) {
            throw std::invalid_argument("ngram_hash_rows has invalid vocabulary intervals");
        }
    }
    hash_rows<<<(count + 127) / 128, 128, 0, stream>>>(
        static_cast<const std::int32_t*>(tokens.data),
        static_cast<const std::int32_t*>(history.data), tables, eos,
        static_cast<std::int64_t*>(rows.data), count);
    CUDA_CHECK(cudaGetLastError());
}

void ngram_history(const Tensor& tokens, const Tensor& accepted,
                    Tensor& history, cudaStream_t stream){
    const int count=tokens.ne[0];
    if(count<=0 || !vector(tokens,DType::I32,count) || !vector(history,DType::I32,2) ||
        !vector(accepted,DType::I32,1) || tokens.data==history.data)
        throw std::invalid_argument("ngram history requires original I32 tokens, history and acceptance scalar");
    accepted_history<<<1,1,0,stream>>>(static_cast<const int*>(tokens.data),
        static_cast<const int*>(accepted.data),static_cast<int*>(history.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
