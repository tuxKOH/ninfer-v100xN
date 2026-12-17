#include "ninfer/ops/volta_bf16_qsa.h"

#include <stdexcept>

#ifdef NINFER_VOLTA_BUILD
#include "core/device.h"
#include "ops/common/a16_instruction.cuh"
#include "ops/common/volta_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

namespace ninfer::ops {
#ifdef NINFER_VOLTA_BUILD
namespace {

constexpr int kHidden = 2048;
constexpr int kGroups = kHidden / 64;
constexpr int kThreads = 128;
constexpr int kInputPacks = kHidden / 8;
constexpr std::array kRows{2048, 256, 256, 640};
constexpr int kTiles = (kRows[0] + kRows[1] + kRows[2] + kRows[3]) / 8;

struct Bank {
    const __nv_bfloat16* weight;
    __half* output;
};
struct Banks { Bank values[4]; };

__global__ void prepare(const __half* input, uint4* image) {
    const int at = blockIdx.x * kInputPacks + threadIdx.x;
    image[at] = detail::volta_scaled_fp16_pack8(reinterpret_cast<const uint4*>(input)[at]);
}

template<int Tokens>
__global__ __launch_bounds__(kThreads, 2) void project(const __half* input, const __half* image, Banks banks, bool index_queries) {
    constexpr int key_first = 2048 / 8;
    constexpr int value_first = key_first + 256 / 8;
    constexpr int index_first = value_first + 256 / 8;
    constexpr int groups_per_step = kThreads / 8;
    const int tile = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const int bank_index = (tile >= key_first) + (tile >= value_first) + (tile >= index_first);
    const int rows = bank_index == 0 ? kRows[0] : (bank_index == 3 ? kRows[3] : kRows[1]);
    const int first_tile = bank_index == 0 ? 0 : (bank_index == 1 ? key_first :
        (bank_index == 2 ? value_first : index_first));
    const int first_row = (tile - first_tile) * 8 + (!index_queries && bank_index == 3 ? 512 : 0);
    const Bank bank = banks.values[bank_index];
    const int operand = (lane & 3) + ((lane & 16) ? 4 : 0);
    const auto* weight = bank.weight + (first_row + operand) * kHidden;
    // Each quadpair computes a full dot product for its original K64 group.
    // The output owner joins those partials in the existing Linear order.
    __shared__ float partial[kGroups][8][8];
#pragma unroll
    for (int base = 0; base < kGroups; base += groups_per_step) {
        const int group = base + (tid / 32) * 4 + ((lane >> 2) & 3);
        float sum[8]{};
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int column = group * 64 + part * 16;
            unsigned a[8]{}, b[8];
            if (operand < Tokens)
                detail::volta_instruction_load16(image + operand * kHidden + column, a);
            detail::volta_scaled_a16_load16(weight + column, b);
#pragma unroll
            for (int step = 0; step < 4; ++step)
                volta_mma_qp_n(sum, a[step*2], a[step*2+1], b[step*2], b[step*2+1]);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int token = (j & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int column = (j & 1) + (((lane >> 1) & 1) << 1) + ((j >> 2) << 2);
            partial[group][token][column] = sum[j];
        }
    }
    __syncthreads();
    if (tid < Tokens * 8) {
        const int token = tid / 8, column = tid % 8, row = first_row + column;
        float total = 0.F;
#pragma unroll
        for (int group = 0; group < kGroups; ++group) total = __fadd_rn(total, partial[group][token][column]);
        total *= 0x1p-16F;
        if (isfinite(total)) {
            bank.output[token * rows + row] = __float2half_rn(total);
        } else {
            double original = 0.;
            for (int k = 0; k < kHidden; ++k)
                original += double(__half2float(input[token * kHidden + k])) * __bfloat162float(bank.weight[row * kHidden + k]);
            bank.output[token * rows + row] = __double2half(original);
        }
    }
}

bool matrix(const Tensor& t, int rows, int tokens) {
    return t.data && t.dtype == DType::FP16 && t.is_contiguous() && t.ne[0] == rows &&
        t.ne[1] == tokens && t.ne[2] == 1 && t.ne[3] == 1 &&
        reinterpret_cast<std::uintptr_t>(t.data) % 16 == 0;
}

}  // namespace
#endif

void volta_bf16_qsa_projection(const Tensor& input, const std::array<const Weight*, 4>& weights,
                              const std::array<Tensor, 4>& output, WorkspaceArena& workspace,
                              cudaStream_t stream, bool index_queries) {
#ifdef NINFER_VOLTA_BUILD
    const int tokens = input.ne[1];
    if (tokens < 1 || tokens > 8 || !matrix(input, kHidden, tokens))
        throw std::invalid_argument("original BF16 short QSA requires FP16 [2048,T1..8]");
    Banks banks;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const auto* w = weights[i];
        if (!w || w->qtype != QType::BF16_CTRL || w->layout != QuantLayout::Contiguous || !w->qdata ||
            reinterpret_cast<std::uintptr_t>(w->qdata) % 16 != 0 || w->n != kRows[i] || w->k != kHidden ||
            !matrix(output[i], kRows[i], tokens))
            throw std::invalid_argument("original BF16 short QSA requires four contiguous TP4 banks");
        banks.values[i] = {static_cast<const __nv_bfloat16*>(w->qdata),static_cast<__half*>(output[i].data)};
    }
    const auto* x = static_cast<const __half*>(input.data);
    auto scope = workspace.scope();
    auto* packed = static_cast<uint4*>(workspace.alloc_bytes(input.bytes(), alignof(uint4)).data);
    prepare<<<tokens, kInputPacks, 0, stream>>>(x, packed);
    const auto* image = reinterpret_cast<const __half*>(packed);
    const auto issue = [&]<int T>() {
        const int tiles = index_queries ? kTiles : kTiles - 512 / 8;
        project<T><<<tiles, kThreads, 0, stream>>>(x, image, banks, index_queries);
    };
    switch (tokens) {
        case 1: issue.template operator()<1>(); break;
        case 2: issue.template operator()<2>(); break;
        case 3: issue.template operator()<3>(); break;
        case 4: issue.template operator()<4>(); break;
        case 5: issue.template operator()<5>(); break;
        case 6: issue.template operator()<6>(); break;
        case 7: issue.template operator()<7>(); break;
        case 8: issue.template operator()<8>(); break;
    }
    CUDA_CHECK(cudaGetLastError());
#else
    (void)input;
    (void)weights;
    (void)output;
    (void)workspace;
    (void)stream;
    (void)index_queries;
    throw std::invalid_argument("Volta BF16 QSA requires an sm_70 build");
#endif
}

}  // namespace ninfer::ops
