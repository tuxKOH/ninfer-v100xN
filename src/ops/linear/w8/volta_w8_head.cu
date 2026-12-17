#include "ninfer/ops/volta_w8_head.h"
#include "core/device.h"
#include <stdexcept>

#ifdef NINFER_VOLTA_BUILD
#include "ops/common/a16_instruction.cuh"
#include "ops/common/volta_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cmath>

namespace ninfer::ops {
namespace {
constexpr int Hidden = 2048;
using ninfer::ops::detail::volta_scaled_fp16_pack8;
using ninfer::ops::volta_mma_qp_n;

template<class A16>
__global__ void prepare_operand(const A16* input, uint4* image, int tokens) {
    constexpr int Packs = Hidden / 8;
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if(at<tokens*Packs){
        if constexpr(std::is_same_v<A16,__half>)
            image[at]=volta_scaled_fp16_pack8(reinterpret_cast<const uint4*>(input)[at]);
        else{
            __align__(16) __half operands[8];
            for(int j=0;j<8;++j)operands[j]=__float2half_rn(__bfloat162float(input[at*8+j])*256.F);
            image[at]=detail::volta_instruction_pack8(*reinterpret_cast<const uint4*>(operands));
        }
    }
}

__device__ __forceinline__ void decode_codes(uint4 raw, unsigned (&out)[8]) {
    const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
    const auto bias = __half2half2(__ushort_as_half(0x6480));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned bits = __byte_perm(words[j / 2], 0x64646464U, (j & 1) ? 0x4342U : 0x4140U);
        const auto decoded = __hsub2(*reinterpret_cast<const __half2*>(&bits), bias);
        out[j] = *reinterpret_cast<const unsigned*>(&decoded);
    }
}

__device__ __forceinline__ int lane_for_row(int row) {
    return (row & 3) | ((row & 4) << 2) | ((row & 24) >> 1);
}

template<class A16>
__device__ double dot_fallback(const A16* x, const unsigned char* packed,
                               const __half* scales, int row) {
    const int lane = lane_for_row(row);
    const auto* tile = packed + static_cast<std::int64_t>(row / 32) * 32 * Hidden;
    double result = 0;
    for (int k = 0; k < Hidden; ++k) {
        const int interleaved = (k & 8) + (k & 3) * 2 + ((k & 4) >> 2);
        const int code = int(tile[(k / 16 * 32 + lane) * 16 + interleaved]) - 128;
        const float scale = __half2float(scales[row * 16 + k / 128]);
        const float value=static_cast<float>(x[k]);
        result+=double(value)*double(code)*scale;
    }
    return result;
}

template<int Tokens,bool Indexed,class A16=__half>
__global__ __launch_bounds__(128, 4) void project(
    const A16* input, const uint4* image, const unsigned char* packed,
    const __half* scales, __nv_bfloat16* output, int rows,
    const int* indices, int bank_rows) {
    const int tile = blockIdx.x * 4 + threadIdx.x / 32;
    if (tile >= rows / 32) return;
    const int lane = threadIdx.x % 32;
    const int token_fragment = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int lane_row = tile * 32 + ((lane >> 2) & 3) * 8 + token_fragment;
    int weight_row = lane_row;
    if constexpr (Indexed) weight_row = __ldg(indices + lane_row);
    const bool valid_row = static_cast<unsigned>(weight_row) < static_cast<unsigned>(bank_rows);
    const int weight_tile = Indexed ? (valid_row ? weight_row / 32 : 0) : tile;
    const int weight_lane = Indexed ? (valid_row ? lane_for_row(weight_row) : 0) : lane;
    const auto* w = reinterpret_cast<const uint4*>(packed) +
                    (static_cast<std::int64_t>(weight_tile) * Hidden / 16) * 32 + weight_lane;
    int output_rows[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = tile * 32 + ((lane >> 2) & 3) * 8 + (((lane >> 1) & 1) << 1) +
                        (j & 1) + (j / 2) * 4;
        output_rows[j] = Indexed ? __ldg(indices + row) : row;
    }
    float total[8]{};
    for (int block = 0; block < Hidden / 128; ++block) {
        float group[8]{};
#pragma unroll 4
        for (int part = 0; part < 8; ++part) {
            const int k16 = block * 8 + part;
            uint4 a0{}, a1{};
            if (token_fragment < Tokens) {
                const auto* a = image + token_fragment * (Hidden / 8) + k16 * 2;
                a0 = __ldg(a);
                a1 = __ldg(a + 1);
            }
            const unsigned activations[8] = {a0.x,a0.y,a0.z,a0.w,a1.x,a1.y,a1.z,a1.w};
            unsigned weights[8]{};
            if (!Indexed || valid_row) decode_codes(__ldg(w + k16 * 32), weights);
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                volta_mma_qp_n(group, activations[step*2], activations[step*2+1], weights[step*2], weights[step*2+1]);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = output_rows[(j & 1) | ((j & 4) >> 1)];
            float factor = 0;
            if (!Indexed || static_cast<unsigned>(row) < static_cast<unsigned>(bank_rows))
                factor = __half2float(__ldg(scales + row * 16 + block)) * 0x1p-8F;
            total[j] = __fadd_rn(total[j], __fmul_rn(group[j], factor));
        }
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int token = (j & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int row = tile * 32 + ((lane >> 2) & 3) * 8 +
                        (j & 1) + (((lane >> 1) & 1) << 1) + ((j >> 2) << 2);
        if (token < Tokens) {
            const int source = output_rows[(j & 1) | ((j & 4) >> 1)];
            if (Indexed && static_cast<unsigned>(source) >= static_cast<unsigned>(bank_rows)) {
                output[token * rows + row] = __float2bfloat16_rn(-CUDART_INF_F);
            } else {
                const float value = total[j];
                output[token * rows + row] = isfinite(value) ? __float2bfloat16_rn(value) :
                    __double2bfloat16(dot_fallback(input + token * Hidden, packed, scales, source));
            }
        }
    }
}
template<class A16> struct HeadBatch {
    const A16* x[8];
    __nv_bfloat16* y[8];
};

template<class A16>
__global__ void prepare_batch(const __grid_constant__ HeadBatch<A16> batch,uint4* image){
    const int i=blockIdx.x/8,at=(blockIdx.x%8)*256+threadIdx.x;
    if constexpr(std::is_same_v<A16,__half>){
        image[i*2048+at]=volta_scaled_fp16_pack8(reinterpret_cast<const uint4*>(batch.x[i])[at]);
    }else if(at<7*256){
        __align__(16) __half values[8];
        for(int j=0;j<8;++j)values[j]=__float2half_rn(__bfloat162float(batch.x[i][at*8+j])*256.F);
        image[i*2048+at]=detail::volta_instruction_pack8(*reinterpret_cast<const uint4*>(values));
    }else image[i*2048+at]=make_uint4(0,0,0,0);
}

template<int Lanes,class A16>
__global__ void project_batch(const __grid_constant__ HeadBatch<A16> batch,const uint4* image,
    const unsigned char* packed,const __half* scales,int rows){
    const int tile=blockIdx.y*4+threadIdx.x/32;
    if(tile>=rows/32)return;
    const int lane=threadIdx.x%32,base=blockIdx.x*Lanes;
    const int fragment=(lane&3)+((lane&16)?4:0);
    const auto* w=reinterpret_cast<const uint4*>(packed)+tile*(Hidden/16)*32+lane;
    float total[Lanes][8]{};
#pragma unroll 1
    for(int block=0;block<16;++block){
        float group[Lanes][8]{};
#pragma unroll 2
        for(int part=0;part<8;++part){
            const int k=block*8+part;
            unsigned codes[8];
            decode_codes(__ldg(w+k*32),codes);
#pragma unroll
            for(int l=0;l<Lanes;++l){
                const auto* x=image+((base+l)*8+fragment)*256+k*2;
                const auto a=__ldg(x),b=__ldg(x+1);
                const unsigned values[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
#pragma unroll
                for(int j=0;j<8;j+=2)
                    volta_mma_qp_n(group[l],values[j],values[j+1],codes[j],codes[j+1]);
            }
        }
#pragma unroll
        for(int j=0;j<8;++j){
            const int row=tile*32+((lane>>2)&3)*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
            const float factor=__half2float(__ldg(scales+row*16+block))*0x1p-8F;
#pragma unroll
            for(int l=0;l<Lanes;++l)
                total[l][j]=__fadd_rn(total[l][j],__fmul_rn(group[l][j],factor));
        }
    }
#pragma unroll
    for(int l=0;l<Lanes;++l)for(int j=0;j<8;++j){
        const int token=(j&2)+((lane&16)?4:0)+(lane&1);
        const int row=tile*32+((lane>>2)&3)*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        const float value=total[l][j];
        if constexpr(std::is_same_v<A16,__nv_bfloat16>)if(token==7)continue;
        batch.y[base+l][token*rows+row]=isfinite(value)?__float2bfloat16_rn(value):
            __double2bfloat16(dot_fallback(batch.x[base+l]+token*Hidden,packed,scales,row));
    }
}

// The four producer warps read disjoint K128 spans of the same output
// tile. Each column merges the original sixteen scaled groups in order.
template<int Tokens,bool Indexed=false,class A16=__half>
__global__ __launch_bounds__(128,4) void project_split_k(
    const A16* input,const uint4* image,const unsigned char* packed,
    const __half* scales,__nv_bfloat16* output,int rows,const int* indices,int bank_rows) {
    constexpr int Groups=Hidden/128;
    const int tile=blockIdx.x,tid=threadIdx.x,lane=tid%32,warp=tid/32;
    const int token_fragment=(lane&3)+((lane&16)?4:0);
    const int indexed_row=tile*32+((lane>>2)&3)*8+token_fragment;
    const int source_row=Indexed?__ldg(indices+indexed_row):indexed_row;
    const bool valid=!Indexed || static_cast<unsigned>(source_row)<static_cast<unsigned>(bank_rows);
    const int source_tile=Indexed?(valid?source_row/32:0):tile;
    const int source_lane=Indexed?(valid?lane_for_row(source_row):0):lane;
    const auto* weights=reinterpret_cast<const uint4*>(packed)+
        static_cast<std::int64_t>(source_tile)*(Hidden/16)*32+source_lane;
    int source_rows[4];
    if constexpr(Indexed){
#pragma unroll
        for(int j=0;j<4;++j){
            const int row=tile*32+((lane>>2)&3)*8+(((lane>>1)&1)<<1)+(j&1)+(j/2)*4;
            source_rows[j]=__ldg(indices+row);
        }
    }
    __shared__ float partial[Groups][Tokens][32];
#pragma unroll
    for (int local=0;local<Groups/4;++local) {
        const int block=warp*(Groups/4)+local;
        float group[8]{};
#pragma unroll 4
        for (int part=0;part<8;++part) {
            const int k16=block*8+part;
            uint4 a0{},a1{};
            if (token_fragment<Tokens) {
                const auto* source=image+token_fragment*(Hidden/8)+k16*2;
                a0=__ldg(source);
                a1=__ldg(source+1);
            }
            const unsigned activations[8]{a0.x,a0.y,a0.z,a0.w,a1.x,a1.y,a1.z,a1.w};
            unsigned decoded[8]{};
            // Each split streams its own K groups of immutable packed codes.
            if(valid)decode_codes(__ldcs(weights+k16*32),decoded);
#pragma unroll
            for (int step=0;step<4;++step)
                volta_mma_qp_n(group,activations[step*2],activations[step*2+1],decoded[step*2],decoded[step*2+1]);
        }
#pragma unroll
        for (int j=0;j<8;++j) {
            const int token=(j&2)+((lane&16)?4:0)+(lane&1);
            const int column=((lane>>2)&3)*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
            if (token<Tokens) {
                const int row=Indexed?source_rows[(j&1)|((j&4)>>1)]:tile*32+column;
                float factor=0.F;
                if(!Indexed || static_cast<unsigned>(row)<static_cast<unsigned>(bank_rows))
                    factor=__half2float(__ldg(scales+row*Groups+block))*0x1p-8F;
                partial[block][token][column]=__fmul_rn(group[j],factor);
            }
        }
    }
    __syncthreads();
    for (int at=tid;at<Tokens*32;at+=128) {
        const int token=at/32,column=at%32,row=tile*32+column;
        float total=0.F;
#pragma unroll
        for (int group=0;group<Groups;++group)
            total=__fadd_rn(total,partial[group][token][column]);
        const int source=Indexed?__ldg(indices+row):row;
        if(Indexed && static_cast<unsigned>(source)>=static_cast<unsigned>(bank_rows))
            output[token*rows+row]=__float2bfloat16_rn(-CUDART_INF_F);
        else output[token*rows+row]=isfinite(total)?__float2bfloat16_rn(total)
            :__double2bfloat16(dot_fallback(input+token*Hidden,packed,scales,source));
    }
}
}

}  // namespace ninfer::ops
#endif

namespace ninfer::ops {
void volta_w8_head_batch(const std::array<Tensor,8>& inputs,const Weight& bank,
    const std::array<Tensor,8>& outputs,WorkspaceArena& workspace,cudaStream_t stream){
#ifdef NINFER_VOLTA_BUILD
    if(bank.qtype!=QType::W8G128_F16S || bank.layout!=QuantLayout::VoltaW8N32K16 ||
       bank.k!=Hidden || bank.n!=62080 || bank.group!=128 || !bank.qdata || !bank.scales)
        throw std::invalid_argument("invalid TP4 vocabulary shard");
    const auto issue=[&]<class A16>(){
    constexpr bool draft=std::is_same_v<A16,__nv_bfloat16>;
    HeadBatch<A16> batch;
    const auto valid=[&](const Tensor& t,int n,DType type){
        return t.data && t.dtype==type && t.ne[0]==n && t.ne[1]==(draft?7:8) && t.ne[2]==1 &&
            t.ne[3]==1 && t.is_contiguous() && reinterpret_cast<std::uintptr_t>(t.data)%16==0;
    };
    for(int i=0;i<8;++i){
        if(!valid(inputs[i],Hidden,draft?DType::BF16:DType::FP16) || !valid(outputs[i],bank.n,DType::BF16))
            throw std::invalid_argument("invalid T7/T8 vocabulary batch");
        batch.x[i]=static_cast<const A16*>(inputs[i].data);
        batch.y[i]=static_cast<__nv_bfloat16*>(outputs[i].data);
    }
    auto scope=workspace.scope();
    auto* image=static_cast<uint4*>(workspace.alloc_bytes(8*kVoltaW8HeadWorkspaceBytes,16).data);
    prepare_batch<<<64,256,0,stream>>>(batch,image);
    project_batch<4><<<dim3(2,(bank.n+127)/128),128,0,stream>>>(batch,image,
        static_cast<const unsigned char*>(bank.qdata),static_cast<const __half*>(bank.scales),bank.n);
    CUDA_CHECK(cudaGetLastError());
    };
    if(inputs[0].dtype==DType::FP16)issue.template operator()<__half>();
    else issue.template operator()<__nv_bfloat16>();
#else
    (void)inputs;(void)bank;(void)outputs;(void)workspace;(void)stream;
    throw std::invalid_argument("requires SM70");
#endif
}

void volta_w8_head(const Tensor& input, const Weight& bank, const Tensor* rows, Tensor& output,
                   WorkspaceArena& workspace, cudaStream_t stream) {
#ifdef NINFER_VOLTA_BUILD
    const int tokens = input.ne[1];
    const int count = rows ? rows->ne[0] : bank.n;
    if (!input.data || (input.dtype!=DType::FP16 && input.dtype!=DType::BF16) || input.ne[0] != Hidden ||
        tokens < 1 || tokens > 8 || input.ne[2] != 1 || input.ne[3] != 1 || !input.is_contiguous() ||
        bank.qtype != QType::W8G128_F16S || bank.layout != QuantLayout::VoltaW8N32K16 ||
        bank.n <= 0 || bank.n % 32 || bank.k != Hidden || bank.group != 128 || !bank.qdata || !bank.scales ||
        count <= 0 || count % 32 || !output.data || output.dtype != DType::BF16 ||
        output.ne[0] != count || output.ne[1] != tokens || output.ne[2] != 1 || output.ne[3] != 1 ||
        !output.is_contiguous() || (rows && (!rows->data || rows->dtype != DType::I32 ||
        rows->ne[1] != 1 || rows->ne[2] != 1 || rows->ne[3] != 1 || !rows->is_contiguous()))) {
        throw std::invalid_argument("Volta W8 head requires A16 H2048 T1..8, W8G128 N32 weights and BF16 output");
    }
    auto scope = workspace.scope();
    auto* image = static_cast<uint4*>(workspace.alloc_bytes(input.bytes(), alignof(uint4)).data);
    const auto run=[&]<class A16>(){
    const auto* x=static_cast<const A16*>(input.data);
    prepare_operand<<<tokens,256,0,stream>>>(x,image,tokens);
    const auto issue = [&]<int Tokens>() {
        const int blocks = (count + 127) / 128;
        auto* y = static_cast<__nv_bfloat16*>(output.data);
        const auto* packed = static_cast<const unsigned char*>(bank.qdata);
        const auto* scale = static_cast<const __half*>(bank.scales);
        if (rows) {
            const auto* indices = static_cast<const int*>(rows->data);
            if constexpr(Tokens == 1) {
                project_split_k<Tokens,true,A16><<<count / 32, 128, 0, stream>>>(
                    x, image, packed, scale, y, count, indices, bank.n);
            } else {
                project<Tokens,true,A16><<<blocks, 128, 0, stream>>>(
                    x, image, packed, scale, y, count, indices, bank.n);
            }
        } else if (count == 62080) {
            // The complete TP4 vocabulary shard uses four K producers.
            project_split_k<Tokens,false,A16><<<count / 32, 128, 0, stream>>>(
                x, image, packed, scale, y, count, nullptr, bank.n);
        } else {
            project<Tokens,false,A16><<<blocks, 128, 0, stream>>>(
                x, image, packed, scale, y, count, nullptr, bank.n);
        }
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
    if(input.dtype==DType::FP16)run.template operator()<__half>();
    else run.template operator()<__nv_bfloat16>();
    CUDA_CHECK(cudaGetLastError());
#else
    (void)input; (void)bank; (void)rows; (void)output; (void)workspace; (void)stream;
    throw std::invalid_argument("Volta W8 head requires an sm_70 build");
#endif
}
}  // namespace ninfer::ops
