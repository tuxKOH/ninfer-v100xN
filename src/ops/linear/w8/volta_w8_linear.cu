#include "ninfer/ops/volta_w8_linear.h"

#include <stdexcept>

#ifdef NINFER_VOLTA_BUILD
#include "core/device.h"
#include "ops/launcher/rmsnorm.h"
#include "ops/common/a16_instruction.cuh"
#include "ops/common/volta_mma.cuh"
#include "ops/linear/w8/volta_w8_n8k16_short.cuh"

#include <cmath>

namespace ninfer::ops {
namespace {
using detail::VoltaW8RowBank;
using detail::w8_codes16;
using detail::w8_value;

template<int K,int T,bool Tiled>
__global__ __launch_bounds__((K/128)*8,4) void short_projection(
    const __half* input,VoltaW8RowBank bank,__half* output,int n){
    constexpr int Groups=K/128;
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0),group=warp*4+qp;
    const int row=blockIdx.x*8+r;
    float product[8]={};
#pragma unroll
    for(int part=0;part<8;++part){
        unsigned a[8]={},b[8];
        if(r<T)detail::volta_scaled_a16_load16(input+r*K+group*128+part*16,a);
        w8_codes16<K,Tiled>(bank,row,group*128+part*16,b);
#pragma unroll
        for(int step=0;step<4;++step)volta_mma_qp_n(product,a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
    }
    __shared__ float partial[Groups][8][8];
    const auto* scales=bank.scales;
#pragma unroll
    for(int j=0;j<8;++j){
        const int token=(j&2)|((lane&16)?4:0)|(lane&1);
        const int col=(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        const float factor=__half2float(scales[(blockIdx.x*8+col)*Groups+group])*0x1p-8F;
        partial[group][token][col]=__fmul_rn(product[j],factor);
    }
    __syncthreads();
    if(tid<T*8){
        const int token=tid/8,col=tid%8,output_row=blockIdx.x*8+col;
        float sum=0;
#pragma unroll
        for(int g=0;g<Groups;++g)sum=__fadd_rn(sum,partial[g][token][col]);
        __half result=__float2half_rn(sum);
        if(!isfinite(sum)){
            double exact=0;
            for(int k=0;k<K;++k)exact+=double(__half2float(input[token*K+k]))*w8_value<K,Tiled>(bank,output_row,k);
            result=__double2half(exact);
        }
        output[token*n+output_row]=result;
    }
}

constexpr int kNormHidden = 1024;
constexpr int kNormOutput = 2048;
constexpr int kNormGroups = kNormHidden / 128;
constexpr int kNormPitch = 9;

template<int Tokens>
__device__ __forceinline__ void norm_output_group(const __half* input, detail::VoltaW8RowBank bank,
    int group, int first_row, float* partial) {
    const int lane = threadIdx.x & 31;
    const int operand_lane = (lane & 3) + ((lane & 16) ? 4 : 0);
    float product[8]{};
#pragma unroll
    for (int part = 0; part < 8; ++part) {
        const int column = group * 128 + part * 16;
        unsigned activation[8]{}, weight[8];
        if (operand_lane < Tokens)
            detail::volta_instruction_load16(input + operand_lane * kNormHidden + column, activation);
        detail::w8_codes16<kNormHidden,true>(bank, first_row + operand_lane, column, weight);
#pragma unroll
        for (int step = 0; step < 4; ++step)
            volta_mma_qp_n(product, activation[step * 2], activation[step * 2 + 1],
                           weight[step * 2], weight[step * 2 + 1]);
    }
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int token = (item & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col = (item & 1) + (((lane >> 1) & 1) << 1) + ((item >> 2) << 2);
        if (token < Tokens) {
            const float scale = __half2float(bank.scales[(first_row + col) * kNormGroups + group]) * 0x1p-8F;
            partial[(group * Tokens + token) * kNormPitch + col] = __fmul_rn(product[item], scale);
        }
    }
}

template<int Tokens>
__device__ __forceinline__ void norm_output_join(const __half* input, detail::VoltaW8RowBank bank,
    const float* partial, int first_row, int at, __half* output) {
    const int token = at / 8, col = at % 8;
    const int row = first_row + col;
    float sum = 0.F;
    // Preserve the scalar K128 join after the same group-local MMA order.
#pragma unroll
    for (int group = 0; group < kNormGroups; ++group)
        sum = __fadd_rn(sum, partial[(group * Tokens + token) * kNormPitch + col]);
    __half value = __float2half_rn(sum);
    if (!isfinite(sum)) {
        // Scaling FP16 by 256 can overflow. Repair from the original
        // rounded normalization output and represented W8 weights.
        double exact = 0.;
        for (int k = 0; k < kNormHidden; ++k)
            exact += double(__half2float(input[token * kNormHidden + k])) * detail::w8_value<kNormHidden,true>(bank,row,k);
        value = __double2half(exact);
    }
    output[token * kNormOutput + row] = value;
}

template<int Tokens>
__global__ __launch_bounds__(128, 4) void short_norm_output(
    const __half* raw, const __half* instruction, VoltaW8RowBank bank, __half* output) {
    // Each warp pair owns a disjoint N8 tile and its eight FP32 partials.
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int tile = warp / 2;
    const int first_row = blockIdx.x * 16 + tile * 8;
    const int group = (warp % 2) * 4 + ((lane >> 2) & 3);
    __shared__ float partial[2][kNormGroups * Tokens * kNormPitch];
    norm_output_group<Tokens>(instruction,bank,group,first_row,partial[tile]);
    __syncthreads();
    const int at = threadIdx.x % 64;
    if (at < Tokens * 8) norm_output_join<Tokens>(raw,bank,partial[tile],first_row,at,output);
}

template<int Tokens>
__global__ __launch_bounds__(256, 2) void short_norm_output_k2048(
    const __half* raw, const __half* instruction, VoltaW8RowBank bank, __half* output) {
    constexpr int groups = 16;
    constexpr int columns = detail::kW8PairWidth;
    const int first_row = blockIdx.x * columns;
    const int token = threadIdx.x / columns;
    const int column = threadIdx.x % columns;
    __shared__ float partial[groups * Tokens * detail::kW8PairPitch];
    __shared__ float scales[groups * columns];
    // Consume the prepared image once per K128 group. Join the same
    // represented W8 products in increasing group order.
    detail::w8_n8k16_grouped_pair<Tokens, true>(instruction, bank, first_row, partial, scales);
    if (token < Tokens) {
        output[token * kNormOutput + first_row + column] =
            detail::w8_n8k16_grouped_join<Tokens>(raw, bank, first_row, partial, scales, token, column);
    }
}

template<int K,int M,int N>
__global__ __launch_bounds__(M==128?256:128,1) void wide_projection(
    const __half* input,VoltaW8RowBank bank,__half* output,int n,int tokens){
    constexpr int Threads=M==128?256:128,Rows=M==128?4:1,NWarps=N/32;
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0),wm=warp/NWarps,wn=warp%NWarps;
    __shared__ __align__(16) __half xs[M][72],ws[N][72];
    float total[Rows][8]={},product[Rows][8]={};
    for(int first=0;first<K;first+=64){
        for(int pack=tid;pack<(M+N)*8;pack+=Threads){
            const bool weight=pack>=M*8;
            const int local=pack-(weight?M*8:0),row=local/8,col=(local%8)*8;
            if(weight){
                const int weight_row=blockIdx.x*N+row;
                unsigned raw[8];w8_codes16<K>(bank,weight_row,first+(col&~15),raw);
                const auto* pair=reinterpret_cast<const __half*>(raw);
                __align__(16) __half image[8];
#pragma unroll
                for(int j=0;j<8;++j){const int x=(col&15)+j;image[j]=pair[(x&~7)+(x%4)*2+(x%8)/4];}
                *reinterpret_cast<uint4*>(&ws[row][col])=*reinterpret_cast<const uint4*>(image);
            }else{
                const int token=blockIdx.y*M+row;
                const uint4 raw=token<tokens?__ldg(reinterpret_cast<const uint4*>(input+token*K+first+col)):make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&xs[row][col])=raw;
            }
        }
        __syncthreads();
        if((first&127)==0){
#pragma unroll
            for(int m=0;m<Rows;++m)for(int j=0;j<8;++j)product[m][j]=0.F;
        }
#pragma unroll
        for(int part=0;part<4;++part){
            const auto w0=detail::volta_instruction_pack8(*reinterpret_cast<const uint4*>(&ws[wn*32+qp*8+r][part*16]));
            const auto w1=detail::volta_instruction_pack8(*reinterpret_cast<const uint4*>(&ws[wn*32+qp*8+r][part*16+8]));
            const unsigned weights[8]{w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w};
#pragma unroll
            for(int m=0;m<Rows;++m){
                const auto a0=detail::volta_scaled_fp16_pack8(*reinterpret_cast<const uint4*>(&xs[wm*Rows*8+m*8+r][part*16]));
                const auto a1=detail::volta_scaled_fp16_pack8(*reinterpret_cast<const uint4*>(&xs[wm*Rows*8+m*8+r][part*16+8]));
                const unsigned values[8]{a0.x,a0.y,a0.z,a0.w,a1.x,a1.y,a1.z,a1.w};
#pragma unroll
                for(int step=0;step<4;++step)volta_mma_qp_n(product[m],values[step*2],values[step*2+1],weights[step*2],weights[step*2+1]);
            }
        }
        if((first&127)==64){
#pragma unroll
            for(int m=0;m<Rows;++m)for(int j=0;j<8;++j){
                const int row=blockIdx.x*N+wn*32+qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
                const auto* scales=bank.scales;
                const float factor=__half2float(scales[row*(K/128)+first/128])*0x1p-8F;
                total[m][j]=__fadd_rn(total[m][j],__fmul_rn(product[m][j],factor));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int m=0;m<Rows;++m)for(int j=0;j<8;++j){
        const int token=blockIdx.y*M+wm*Rows*8+m*8+((j&2)|((lane&16)?4:0)|(lane&1));
        const int row=blockIdx.x*N+wn*32+qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(token>=tokens)continue;
        const float value=total[m][j];
        __half image=__float2half_rn(value);
        if(!isfinite(value)){
            double exact=0;for(int k=0;k<K;++k)exact+=double(__half2float(input[token*K+k]))*w8_value<K>(bank,row,k);
            image=__double2half(exact);
        }
        output[token*n+row]=image;
    }
}

template<int K,int M,int N,bool Tiled>
__global__ __launch_bounds__(M == 32 ? 128 : 256, 1) void wide_projection_prepared(
    const __half* input,VoltaW8RowBank bank,__half* output,int n,int tokens){
    constexpr int Threads = M == 32 ? 128 : 256, NWarps = N / 32;
    constexpr int Rows = M * NWarps / (Threads / 32 * 8);
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0),wm=warp/NWarps,wn=warp%NWarps;
    __shared__ uint4 activation_image[M][9], weight_image[N][9];
    float total[Rows][8]={},product[Rows][8]={};
    for(int first=0;first<K;first+=64){
        for (int pack = tid; pack < M * 8; pack += Threads) {
            const int row = pack / 8;
            const int column_pack = pack % 8;
            const int token = blockIdx.y * M + row;
            const uint4 raw = token < tokens ? __ldg(reinterpret_cast<const uint4*>(
                input + token * K + first + column_pack * 8)) : make_uint4(0, 0, 0, 0);
            activation_image[row][column_pack] = detail::volta_scaled_fp16_pack8(raw);
        }
        for (int pack = tid; pack < N * 4; pack += Threads) {
            const int row = Tiled ? pack / 32 * 8 + pack % 8 : pack / 4;
            const int column_pack = Tiled ? (pack % 32) / 8 : pack % 4;
            const int weight_row = blockIdx.x * N + row;
            unsigned decoded[8];
            w8_codes16<K,Tiled>(bank, weight_row, first + column_pack * 16, decoded);
            weight_image[row][column_pack * 2] = make_uint4(
                decoded[0], decoded[1], decoded[2], decoded[3]);
            weight_image[row][column_pack * 2 + 1] = make_uint4(
                decoded[4], decoded[5], decoded[6], decoded[7]);
        }
        __syncthreads();
        if((first&127)==0){
#pragma unroll
            for(int m=0;m<Rows;++m)for(int j=0;j<8;++j)product[m][j]=0.F;
        }
#pragma unroll
        for(int part=0;part<4;++part){
            const auto w0=weight_image[wn * 32 + qp * 8 + r][part * 2];
            const auto w1=weight_image[wn * 32 + qp * 8 + r][part * 2 + 1];
            const unsigned weights[8]{w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w};
#pragma unroll
            for(int m=0;m<Rows;++m){
                const auto a0=activation_image[wm * Rows * 8 + m * 8 + r][part * 2];
                const auto a1=activation_image[wm * Rows * 8 + m * 8 + r][part * 2 + 1];
                const unsigned values[8]{a0.x,a0.y,a0.z,a0.w,a1.x,a1.y,a1.z,a1.w};
#pragma unroll
                for(int step=0;step<4;++step)volta_mma_qp_n(product[m],values[step*2],values[step*2+1],weights[step*2],weights[step*2+1]);
            }
        }
        if((first&127)==64){
#pragma unroll
            for(int m=0;m<Rows;++m)for(int j=0;j<8;++j){
                const int row=blockIdx.x*N+wn*32+qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
                const auto* scales=bank.scales;
                const float factor=__half2float(scales[row*(K/128)+first/128])*0x1p-8F;
                total[m][j]=__fadd_rn(total[m][j],__fmul_rn(product[m][j],factor));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int m=0;m<Rows;++m)for(int j=0;j<8;++j){
        const int token=blockIdx.y*M+wm*Rows*8+m*8+((j&2)|((lane&16)?4:0)|(lane&1));
        const int row=blockIdx.x*N+wn*32+qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(token>=tokens)continue;
        const float value=total[m][j];
        __half image=__float2half_rn(value);
        if(!isfinite(value)){
            double exact=0;for(int k=0;k<K;++k)exact+=double(__half2float(input[token*K+k]))*w8_value<K,Tiled>(bank,row,k);
            image=__double2half(exact);
        }
        output[token*n+row]=image;
    }
}

constexpr int hidden_width = 2048;
constexpr int columns_per_mma = 8;
constexpr int groups = hidden_width / 128;
constexpr int threads = groups * 8;

struct MtpProjection {
    const __half* input;
    detail::VoltaW8RowBank bank;
    __half* output;
    int tokens;
};

template<int CarrierTiles>
__global__ __launch_bounds__(threads, 4) void project_mtp_pair(MtpProjection embedding, MtpProjection carrier) {
    // The first CTA row projects token embeddings. The other rows share
    // each carrier bank load across up to 16 columns.
    const bool is_embedding = blockIdx.y == 0;
    const auto flow = is_embedding ? embedding : carrier;
    const int first = is_embedding ? 0 : (blockIdx.y - 1) * columns_per_mma * CarrierTiles;
    const int tokens = min(flow.tokens - first, columns_per_mma * CarrierTiles);
    const bool second_tile = CarrierTiles == 2 && tokens > columns_per_mma;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int quadpair = (lane >> 2) & 3;
    const int group = (tid / 32) * 4 + quadpair;
    const int row_in_mma = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int output_block = blockIdx.x * 8;
    const int row = output_block + row_in_mma;
    const auto* input = flow.input + first * hidden_width;
    auto* output = flow.output + first * hidden_width;

    float products[CarrierTiles][8]{};
#pragma unroll
    for (int part = 0; part < 8; ++part) {
        const int k = group * 128 + part * 16;
        unsigned weight[8];
        detail::w8_codes16<hidden_width>(flow.bank, row, k, weight);

        unsigned a[8]{};
        if (row_in_mma < tokens) {
            detail::volta_scaled_a16_load16(input + row_in_mma * hidden_width + k, a);
        }
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            volta_mma_qp_n(products[0], a[step * 2], a[step * 2 + 1],
                           weight[step * 2], weight[step * 2 + 1]);
        }
        if (second_tile) {
            unsigned b[8]{};
            const int other = row_in_mma + columns_per_mma;
            if (other < tokens) {
                detail::volta_scaled_a16_load16(input + other * hidden_width + k, b);
            }
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                volta_mma_qp_n(products[CarrierTiles - 1], b[step * 2], b[step * 2 + 1],
                               weight[step * 2], weight[step * 2 + 1]);
            }
        }
    }

    __shared__ float partial[groups][CarrierTiles][8][8];
#pragma unroll
    for (int item = 0; item < 8; ++item) {
        const int token = (item & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col = (item & 1) + (((lane >> 1) & 1) << 1) + ((item >> 2) << 2);
        const float scale = __half2float(flow.bank.scales[(output_block + col) * groups + group]) * 0x1p-8F;
        partial[group][0][token][col] = __fmul_rn(products[0][item], scale);
        if (second_tile) {
            partial[group][CarrierTiles - 1][token][col] =
                __fmul_rn(products[CarrierTiles - 1][item], scale);
        }
    }
    __syncthreads();

    if (tid < tokens * 8) {
        const int token = tid / 8;
        const int col = tid % 8;
        const int output_row = output_block + col;
        float sum = 0;
#pragma unroll
        for (int group_index = 0; group_index < groups; ++group_index) {
            sum = __fadd_rn(sum, partial[group_index][token / 8][token % 8][col]);
        }
        __half value = __float2half_rn(sum);
        if (!isfinite(sum)) {
            double exact = 0;
            for (int k = 0; k < hidden_width; ++k) {
                exact += double(__half2float(input[token * hidden_width + k])) *
                         detail::w8_value<hidden_width>(flow.bank, output_row, k);
            }
            value = __double2half(exact);
        }
        output[token * hidden_width + output_row] = value;
    }
}

__global__ void pack_w8_activation(const uint4* input, uint4* output, int count) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at < count) output[at] = detail::volta_scaled_fp16_pack8(__ldg(input + at));
}

bool matrix(const Tensor& x, int rows, int tokens) {
    return x.data && x.dtype == DType::FP16 && x.is_contiguous() &&
        x.ne[0] == rows && x.ne[1] == tokens && x.ne[2] == 1 && x.ne[3] == 1;
}
}  // namespace

void detail::prepare_volta_w8_activation(const Tensor& input, Tensor& instruction_image, cudaStream_t stream) {
    constexpr int threads = 128;
    const int count = input.numel() / 8;
    pack_w8_activation<<<(count + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<const uint4*>(input.data), static_cast<uint4*>(instruction_image.data), count);
    CUDA_CHECK(cudaGetLastError());
}
}  // namespace ninfer::ops
#endif

namespace ninfer::ops {
void volta_w8_linear(const Tensor& input,const Weight& weight,Tensor& output,cudaStream_t stream) {
#ifdef NINFER_VOLTA_BUILD
    const int k=input.ne[0],n=output.ne[0];
    const int tokens = input.ne[1];
    const bool supported = (k == 1024 && n == 2048) ||
        (k == 2048 && (n == 256 || n == 640 || n == 2048 || n == 4096));
    if (!supported || tokens < 1 || tokens > kVoltaW8MaxProjectionColumns || !matrix(input, k, tokens) ||
        !matrix(output, n, tokens) || !detail::volta_w8_projection_weight(weight, n, k, weight.layout)) {
        throw std::invalid_argument("unsupported Volta W8G128 FP16 projection geometry");
    }
    const auto* x = static_cast<const __half*>(input.data);
    const auto bank = detail::volta_w8_row_bank(weight);
    auto* y = static_cast<__half*>(output.data);
    const auto launch = [&]<int K, bool Tiled>() {
        if (tokens <= 8) {
            const auto issue = [&]<int T>() {
                short_projection<K,T,Tiled><<<n/8,(K/128)*8,0,stream>>>(x,bank,y,n);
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
        } else if (tokens > 64) {
            wide_projection_prepared<K,64,64,Tiled><<<dim3(n/64,(tokens+63)/64),256,0,stream>>>(x,bank,y,n,tokens);
        } else if constexpr (Tiled) {
            wide_projection_prepared<K,32,32,true><<<dim3(n/32,(tokens+31)/32),128,0,stream>>>(x,bank,y,n,tokens);
        } else {
            wide_projection<K,32,32><<<dim3(n/32,(tokens+31)/32),128,0,stream>>>(x,bank,y,n,tokens);
        }
    };
    const auto dispatch = [&]<int K>() {
        if (weight.layout == QuantLayout::VoltaW8N8K16) launch.template operator()<K,true>();
        else launch.template operator()<K,false>();
    };
    if (k == 1024) dispatch.template operator()<1024>();
    else dispatch.template operator()<2048>();
    CUDA_CHECK(cudaGetLastError());
#else
    (void)input; (void)weight; (void)output; (void)stream;
    throw std::invalid_argument("Volta W8 Linear requires an sm_70 build");
#endif
}

void volta_w8_gated_norm_projection(const Tensor& input, const Tensor& gain, const Tensor& gate,
    float eps, const Weight& weight, Tensor& normalized, Tensor& output,
    WorkspaceArena& workspace, cudaStream_t stream) {
#ifdef NINFER_VOLTA_BUILD
    const int tokens = input.ne[2];
    const int heads = input.ne[1];
    if (heads != 8 && heads != 16) {
        throw std::invalid_argument("Volta W8 gated norm projection requires H8 or H16");
    }
    const int hidden = 128 * heads;
    const auto d128 = [tokens, heads](const Tensor& tensor) {
        return tensor.data && tensor.dtype == DType::FP16 && tensor.is_contiguous() &&
            tensor.ne[0] == 128 && tensor.ne[1] == heads && tensor.ne[2] == tokens && tensor.ne[3] == 1;
    };
    if (tokens < 1 || tokens > 8 || !std::isfinite(eps) || eps <= 0.F ||
        !d128(input) || !d128(gate) || !d128(normalized) ||
        !gain.data || gain.dtype != DType::BF16 || !gain.is_contiguous() ||
        gain.ne[0] != 128 || gain.ne[1] != 1 || gain.ne[2] != 1 || gain.ne[3] != 1 ||
        !matrix(output,kNormOutput,tokens) ||
        !detail::volta_w8_projection_weight(weight,kNormOutput,hidden,QuantLayout::VoltaW8N8K16)) {
        throw std::invalid_argument("Volta W8 gated norm projection requires D128 FP16 H8/H16 T1..8 and N8/K16 W8G128");
    }
    auto scope = workspace.scope();
    auto image = workspace.alloc(DType::FP16, {hidden,tokens});
    detail::rmsnorm_sigmoid_d128_instruction_launch(input,gain,gate,eps,normalized,image,stream);
    const auto bank = detail::volta_w8_row_bank(weight);
    const auto* raw = static_cast<const __half*>(normalized.data);
    const auto* instruction = static_cast<const __half*>(image.data);
    auto* result = static_cast<__half*>(output.data);
    const auto issue = [&]<int T>() {
        if (heads == 8) {
            short_norm_output<T><<<kNormOutput / 16, 128, 0, stream>>>(raw, instruction, bank, result);
        } else {
            short_norm_output_k2048<T><<<kNormOutput / 16, 256, 0, stream>>>(
                raw, instruction, bank, result);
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
    CUDA_CHECK(cudaGetLastError());
#else
    (void)input; (void)gain; (void)gate; (void)eps; (void)weight;
    (void)normalized; (void)output; (void)workspace; (void)stream;
    throw std::invalid_argument("Volta W8 gated norm projection requires an sm_70 build");
#endif
}

void volta_w8_mtp_projection(const Tensor& embedding, const Weight& embedding_weight,
                            Tensor& embedding_output, const Tensor& carrier,
                            const Weight& carrier_weight, Tensor& carrier_output,
                            cudaStream_t stream) {
#ifdef NINFER_VOLTA_BUILD
    const int tokens = embedding.ne[1];
    const int carrier_columns = 4 * tokens;
    if (tokens < 2 || tokens > 8 ||
        !matrix(embedding, hidden_width, tokens) || !matrix(embedding_output, hidden_width, tokens) ||
        !matrix(carrier, hidden_width, carrier_columns) ||
        !matrix(carrier_output, hidden_width, carrier_columns) ||
        !detail::volta_w8_row_weight(embedding_weight, hidden_width, hidden_width) ||
        !detail::volta_w8_row_weight(carrier_weight, hidden_width, hidden_width)) {
        throw std::invalid_argument("paired Volta W8 MTP projection requires FP16 H2048 T2..8");
    }
    const MtpProjection left{static_cast<const __half*>(embedding.data),
        detail::volta_w8_row_bank(embedding_weight), static_cast<__half*>(embedding_output.data), tokens};
    const MtpProjection right{static_cast<const __half*>(carrier.data),
        detail::volta_w8_row_bank(carrier_weight), static_cast<__half*>(carrier_output.data), carrier_columns};
    const auto issue = [&]<int Tiles>() {
        constexpr int columns = columns_per_mma * Tiles;
        const dim3 grid(hidden_width / 8, 1 + (carrier_columns + columns - 1) / columns);
        project_mtp_pair<Tiles><<<grid, threads, 0, stream>>>(left, right);
    };
    if (carrier_columns > columns_per_mma) issue.template operator()<2>();
    else issue.template operator()<1>();
    CUDA_CHECK(cudaGetLastError());
#else
    (void)embedding; (void)embedding_weight; (void)embedding_output;
    (void)carrier; (void)carrier_weight; (void)carrier_output; (void)stream;
    throw std::invalid_argument("Volta W8 MTP projection requires an sm_70 build");
#endif
}
}  // namespace ninfer::ops
