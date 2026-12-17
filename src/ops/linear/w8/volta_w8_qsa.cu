#include "ninfer/ops/volta_w8_qsa_batch.h"
#include "ninfer/ops/volta_w8_linear.h"

#include <cstdint>
#include <stdexcept>

#ifdef NINFER_VOLTA_BUILD
#include "core/device.h"
#include "ops/common/a16_instruction.cuh"
#include "ops/common/volta_mma.cuh"
#include "ops/linear/w8/volta_w8_n8k16_short.cuh"
#endif

#ifdef NINFER_VOLTA_BUILD
namespace ninfer::ops {
namespace {
constexpr int kHidden = 2048;
constexpr int kGroups = kHidden / 128;

struct Projection {
    detail::VoltaW8RowBank weights;
    __half* output;
};
struct Projections {
    Projection bank[4];
};

template<int Tokens,bool Tiled,int QueryRows = 2048,bool GroupedWarps = false,bool Prepared = false>
__device__ __forceinline__ void project_body(
    const __half* input, const __half* instruction,
    const Projections& projections, bool index_queries, int tile) {
    constexpr int kTile = Tiled ? detail::kW8PairWidth : 8;
    constexpr int key_first = QueryRows / kTile;
    constexpr int value_first = key_first + 256 / kTile;
    constexpr int index_first = value_first + 256 / kTile;
    const int bank = (tile >= key_first) + (tile >= value_first) + (tile >= index_first);
    const int rows = bank == 0 ? QueryRows : (bank == 3 ? 640 : 256);
    const int first_tile = bank == 0 ? 0 : (bank == 1 ? key_first :
        (bank == 2 ? value_first : index_first));
    const int first_row = (tile - first_tile) * kTile + (!index_queries && bank == 3 ? 512 : 0);
    const auto selected = projections.bank[bank];
    if constexpr (GroupedWarps) {
        static_assert(Tiled);
        __shared__ float partial[kGroups * Tokens * detail::kW8PairPitch];
        __shared__ float scales[kGroups * kTile];
        const int token = threadIdx.x % kGroups, col = threadIdx.x / kGroups;
        detail::w8_n8k16_grouped_pair<Tokens,Prepared>(Prepared ? instruction : input,
            selected.weights,first_row,partial,scales);
        if (token < Tokens) {
            selected.output[token * rows + first_row + col] = detail::w8_n8k16_grouped_join<Tokens>(
                input,selected.weights,first_row,partial,scales,token,col);
        }
    } else if constexpr (Tiled) {
        __shared__ float partial[kGroups * Tokens * detail::kW8PairPitch];
        detail::w8_n8k16_pair<kHidden,Tokens>(instruction,selected.weights,first_row,partial);
        const int token = threadIdx.x / kTile, col = threadIdx.x % kTile;
        if (token < Tokens) {
            const auto result = detail::w8_n8k16_join<kHidden,Tokens>(
                input,selected.weights,partial,first_row,token,col);
            selected.output[token * rows + first_row + col] = result;
        }
    } else {
        const auto* scales = selected.weights.scales;

        const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
        const int group = warp * 4 + ((lane >> 2) & 3);
        const int operand_row = (lane & 3) + ((lane & 16) ? 4 : 0);
        const int weight_row = first_row + operand_row;
        float product[8]{};
#pragma unroll
        for (int part = 0; part < 8; ++part) {
            const int input_column = group * 128 + part * 16;
            unsigned a[8]{}, b[8];
            if (operand_row < Tokens)
                detail::volta_scaled_a16_load16(input + operand_row * kHidden + input_column, a);
            detail::w8_codes16<kHidden>(selected.weights, weight_row, input_column, b);
#pragma unroll
            for (int step = 0; step < 4; ++step)
                volta_mma_qp_n(product, a[step*2], a[step*2+1], b[step*2], b[step*2+1]);
        }

        __shared__ float partial[kGroups][kTile][kTile];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int token = (j & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int column = (j & 1) + (((lane >> 1) & 1) << 1) + ((j >> 2) << 2);
            const float scale = __half2float(scales[(first_row + column) * kGroups + group]) * 0x1p-8F;
            partial[group][token][column] = __fmul_rn(product[j], scale);
        }
        __syncthreads();
        if (tid < Tokens * kTile) {
            const int token = tid / kTile, col = tid % kTile, row = first_row + col;
            float total = 0;
#pragma unroll
            for (int group_index = 0; group_index < kGroups; ++group_index)
                total = __fadd_rn(total, partial[group_index][token][col]);
            auto result = __float2half_rn(total);
            if (!isfinite(total)) {
                double repaired = 0;
                for (int k = 0; k < kHidden; ++k)
                    repaired += double(__half2float(input[token * kHidden + k])) *
                        detail::w8_value<kHidden>(selected.weights, row, k);
                result = __double2half(repaired);
            }
            selected.output[token * rows + row] = result;
        }
    }
}

template<int Tokens,bool Tiled,int QueryRows = 2048,bool GroupedWarps = false,bool Prepared = false>
__global__ __launch_bounds__(GroupedWarps ? 256 : kGroups * 8, 4) void project_qsa(
    const __half* input, const __half* instruction,
    const __grid_constant__ Projections projections, bool index_queries) {
    project_body<Tokens,Tiled,QueryRows,GroupedWarps,Prepared>(input,instruction,projections,index_queries,blockIdx.x);
}

struct QsaBatch {
    const __half* input[8];
    const __half* instruction[8];
    Projections projections[8];
};

template<bool IndexQueries>
__global__ __launch_bounds__(128,4) void project_batch(const __grid_constant__ QsaBatch batch) {
    const int i=blockIdx.x;
    project_body<8,true>(batch.input[i],batch.instruction[i],batch.projections[i],IndexQueries,blockIdx.y);
}

bool matrix(const Tensor& t, int rows, int tokens) {
    return t.data && t.dtype == DType::FP16 && t.is_contiguous() &&
        t.ne[0] == rows && t.ne[1] == tokens && t.ne[2] == 1 && t.ne[3] == 1;
}
}  // namespace
}  // namespace ninfer::ops
#endif

namespace ninfer::ops {
void volta_w8_qsa_batch(const std::array<W8QsaLane,8>& lanes,
    const std::array<const Weight*,4>& weights,bool index_queries,cudaStream_t stream) {
#ifdef NINFER_VOLTA_BUILD
    QsaBatch batch;
    constexpr std::array rows{2048,256,256,640};
    for(int b=0;b<4;++b){
        if(!weights[b] || !detail::volta_w8_projection_weight(*weights[b],rows[b],kHidden,QuantLayout::VoltaW8N8K16))
            throw std::invalid_argument("invalid TP4 W8 sparse projection bank");
    }
    for(int i=0;i<8;++i){
        const auto& lane=lanes[i];
        if(!matrix(lane.input,kHidden,8) || !matrix(lane.instruction,kHidden,8) ||
           reinterpret_cast<std::uintptr_t>(lane.instruction.data)%16)
            throw std::invalid_argument("invalid T8 W8 sparse projection input");
        batch.input[i]=static_cast<const __half*>(lane.input.data);
        batch.instruction[i]=static_cast<const __half*>(lane.instruction.data);
        for(int b=0;b<4;++b){
            if(!matrix(lane.output[b],rows[b],8))
                throw std::invalid_argument("invalid T8 W8 sparse projection output");
            batch.projections[i].bank[b]={detail::volta_w8_row_bank(*weights[b]),
                static_cast<__half*>(lane.output[b].data)};
        }
    }
    if(index_queries)project_batch<true><<<dim3(8,3200/detail::kW8PairWidth),128,0,stream>>>(batch);
    else project_batch<false><<<dim3(8,2688/detail::kW8PairWidth),128,0,stream>>>(batch);
    CUDA_CHECK(cudaGetLastError());
#else
    (void)lanes; (void)weights; (void)index_queries; (void)stream;
    throw std::invalid_argument("Volta W8 QSA requires an sm_70 build");
#endif
}

void volta_w8_qsa_projection(const Tensor& input,const std::array<const Weight*,4>& weights,
                             const std::array<Tensor,4>& output,WorkspaceArena& workspace,
                             cudaStream_t stream,bool index_queries,bool grouped_warps,
                             const Tensor& instruction_image) {
#ifdef NINFER_VOLTA_BUILD
    const int tokens = input.ne[1];
    if (tokens < 1 || tokens > 8 || !matrix(input, kHidden, tokens))
        throw std::invalid_argument("short fused W8 QSA requires T1..8 FP16 activation");
    if (!weights[0]) throw std::invalid_argument("short fused W8 QSA requires four projection banks");
    const int query_rows = weights[0]->n;
    if (query_rows != 2048 && query_rows != 4096)
        throw std::invalid_argument("short fused W8 QSA requires 2048 or 4096 local query/gate rows");
    const auto layout = weights[0]->layout;
    const bool tiled = layout == QuantLayout::VoltaW8N8K16;
    if (grouped_warps && (query_rows != 2048 || !tiled || (tokens != 4 && tokens != 5 && tokens != 7 && tokens != 8)))
        throw std::invalid_argument("grouped W8 QSA requires T4/T5/T7/T8 N8/K16 banks");
    if (instruction_image.data && (!grouped_warps || !matrix(instruction_image,kHidden,tokens) ||
            reinterpret_cast<std::uintptr_t>(instruction_image.data) % 16 != 0))
        throw std::invalid_argument("W8 QSA instruction image requires an aligned T4/T5/T7/T8 grouped input");
    Projections projections;
    const std::array rows_by_bank{query_rows, 256, 256, 640};
    for (std::size_t bank = 0; bank < weights.size(); ++bank) {
        const int rows = rows_by_bank[bank];
        if (!weights[bank] || !detail::volta_w8_projection_weight(*weights[bank], rows, kHidden, layout) ||
            (!(bank==0 && !output[0].data && !index_queries && !grouped_warps) && !matrix(output[bank], rows, tokens)))
            throw std::invalid_argument("short fused W8 QSA requires four projection banks with one W8G128 layout");
        projections.bank[bank] = {detail::volta_w8_row_bank(*weights[bank]),
                                  static_cast<__half*>(output[bank].data)};
    }
    const int rows = (output[0].data ? query_rows : 0) + 256 + 256 + (index_queries ? 640 : 128);
    const auto* x = static_cast<const __half*>(input.data);
    if (grouped_warps) {
        const int blocks = rows / detail::kW8PairWidth;
        const auto* image = static_cast<const __half*>(instruction_image.data);
        const auto issue = [&]<int T>() {
            if (image) project_qsa<T,true,2048,true,true><<<blocks,256,0,stream>>>(x,image,projections,index_queries);
            else project_qsa<T,true,2048,true><<<blocks,256,0,stream>>>(x,nullptr,projections,index_queries);
        };
        switch(tokens) {
            case 4: issue.template operator()<4>(); break;
            case 5: issue.template operator()<5>(); break;
            case 7: issue.template operator()<7>(); break;
            case 8: issue.template operator()<8>(); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto scope = workspace.scope();
    const __half* image = nullptr;
    if (tiled) {
        auto activation = workspace.alloc(DType::FP16, {kHidden, tokens});
        detail::prepare_volta_w8_activation(input, activation, stream);
        image = static_cast<const __half*>(activation.data);
    }
    const auto launch = [&]<int QueryRows>() {
        const auto issue = [&]<int T>() {
            if (tiled)
                project_qsa<T,true,QueryRows><<<rows/detail::kW8PairWidth,kGroups*8,0,stream>>>(x,image,projections,index_queries);
            else
                project_qsa<T,false,QueryRows><<<rows/8,kGroups*8,0,stream>>>(x,image,projections,index_queries);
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
    };
    if (!output[0].data) launch.template operator()<0>();
    else if (query_rows == 4096) launch.template operator()<4096>();
    else launch.template operator()<2048>();
    CUDA_CHECK(cudaGetLastError());
#else
    (void)input; (void)weights; (void)output; (void)workspace; (void)stream; (void)index_queries; (void)grouped_warps; (void)instruction_image;
    throw std::invalid_argument("Volta W8 QSA requires an sm_70 build");
#endif
}
}  // namespace ninfer::ops
