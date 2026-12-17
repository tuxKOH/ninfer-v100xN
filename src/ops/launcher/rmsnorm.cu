#include "ninfer/ops/gdn_record_batch.h"
// ninfer::ops - RMSNorm launcher: finite semantic dispatch over general row geometries.
#include "ops/launcher/rmsnorm.h"

#include "ops/kernel/rmsnorm.cuh"
#include "ops/kernel/rmsnorm_fp16_packed.cuh"
#include "ops/common/a16.cuh"
#include "core/device.h"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// FP16 is a distinct represented activation profile. Original norm weights
// stay BF16; the independent oracle consumes these actual public operands.
__device__ __forceinline__ void rmsnorm_fp16_row(const __half* input,const __nv_bfloat16* weight,
    const __half* gate,__half* output,int d,float eps,bool offset,bool sigmoid_gate){
    const int tid=threadIdx.x;
    double sum=0;
    for(int i=tid;i<d;i+=128){const double value=__half2float(input[i]);sum+=value*value;}
    const double inverse = rmsnorm_fp16_inverse(sum, d, eps);
    for(int i=tid;i<d;i+=128){
        double value=static_cast<double>(__half2float(input[i]))*inverse*((offset?1.:0.)+static_cast<double>(__bfloat162float(weight[i])));
        if(gate){const double z=__half2float(gate[i]),s=1./(1.+exp(-z));value*=sigmoid_gate?s:z*s;}
        output[i]=__double2half(value);
    }
}

__global__ void rmsnorm_fp16(const __half* input,const __nv_bfloat16* weight,
    const __half* gate,__half* output,int d,float eps,bool offset,bool sigmoid_gate){
    const auto row=static_cast<std::int64_t>(blockIdx.x)*d;
    rmsnorm_fp16_row(input+row,weight,gate?gate+row:nullptr,output+row,d,eps,offset,sigmoid_gate);
}

// The sigmoid-gated D128 row assigns one scalar element to each lane.
// Keep the generic FP16 path's FP64 norm tree, gain and final rounding.
template<bool InstructionImage>
__device__ __forceinline__ void sigmoid_body(
    const __half* input, const __nv_bfloat16* weight, const __half* gate,
    __half* output, float eps, __half* image) {
    constexpr int dimension = 128;
    const int column = threadIdx.x;
    const auto at = static_cast<std::int64_t>(blockIdx.x) * dimension + column;
    const double value = __half2float(input[at]);
    const double gain = 0. + static_cast<double>(__bfloat162float(weight[column]));
    const double z = __half2float(gate[at]);
    const double gate_scale = 1. / (1. + exp(-z));
    const double inverse = rmsnorm_fp16_inverse(value * value, dimension, eps);
    const auto rounded = __double2half((value * inverse * gain) * gate_scale);
    output[at] = rounded;
    if constexpr (InstructionImage) {
        // Volta K4 pairs have order (0,4), (1,5), (2,6), (3,7).
        // Scale only after the same public FP16 rounding.
        const int lane = column & 31;
        const unsigned scaled = __half_as_ushort(__hmul(rounded, __float2half_rn(256.F)));
        const int source = (lane & ~7) + ((lane & 7) >> 1) + ((lane & 1) << 2);
        image[at] = __ushort_as_half(__shfl_sync(0xffffffffU, scaled, source));
    }
}

template<bool InstructionImage>
__global__ __launch_bounds__(128) void rmsnorm_sigmoid_d128_fp16(
    const __half* input, const __nv_bfloat16* weight, const __half* gate,
    __half* output, float eps, __half* image) {
    sigmoid_body<InstructionImage>(input,weight,gate,output,eps,image);
}

struct NormBatch {
    const __half *input[8],*gate[8];
    __half* output[8];
};
__global__ __launch_bounds__(128) void sigmoid_batch(const __grid_constant__ NormBatch batch,
    const __nv_bfloat16* gain,float eps){
    const int i=blockIdx.y;
    sigmoid_body<false>(batch.input[i],gain,batch.gate[i],batch.output[i],eps,nullptr);
}

struct FourGains { const __nv_bfloat16* values[4]; };

__global__ void rmsnorm_four_streams_fp16(const __half* input, FourGains gains, float eps, __half* output) {
    constexpr int dimension = 2048;
    const auto row = static_cast<std::int64_t>(blockIdx.x) * dimension;
    rmsnorm_fp16_row(input + row, gains.values[blockIdx.x % 4], nullptr, output + row, dimension, eps, true, false);
}

template <RmsEpilogue Epilogue, bool Fp16Image = false>
void launch_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor* z, Tensor& out,
                    std::int32_t d, std::int64_t rows, float eps, bool aligned2,
                    cudaStream_t stream) {
    const auto* x_bf16 = static_cast<const __nv_bfloat16*>(x.data);
    const auto* w_bf16 = static_cast<const __nv_bfloat16*>(weight.data);
    const auto* z_bf16 = z != nullptr ? static_cast<const __nv_bfloat16*>(z->data) : nullptr;
    auto* out_bf16     = static_cast<__nv_bfloat16*>(out.data);
    auto* output_pairs = static_cast<RmsOutputPair<Fp16Image>*>(out.data);

    if (d == 128 && Epilogue == RmsEpilogue::SigmoidGated) {
        rmsnorm_sigmoid_d128<Fp16Image><<<(rows+3)/4,128,0,stream>>>(
            x_bf16,w_bf16,z_bf16,out.data,rows,eps);
    } else if (aligned2 && d == 128 && Epilogue == RmsEpilogue::Plain) {
        // Plain per-head D128 is latency-bound for Q32/KV8 rows. Four rows per CTA follows the
        // measured lower envelope from T=1 through the 1024-token prefill point.
        constexpr int kBlock         = 128;
        constexpr int kWarpsPerBlock = kBlock / kWarpSize;
        const auto blocks = static_cast<unsigned int>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
        rmsnorm_d128_bf16x2_kernel<Epilogue, kBlock>
            <<<blocks, kBlock, 0, stream>>>(reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                                            reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                                            reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                                            reinterpret_cast<__nv_bfloat162*>(out_bf16), rows, eps);
    } else if (aligned2 && d >= 64 && d <= 256 && d % 64 == 0) {
        constexpr int kBlock         = 512;
        constexpr int kWarpsPerBlock = kBlock / kWarpSize;
        const auto blocks = static_cast<unsigned int>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
        rmsnorm_warp_bf16x2_kernel<Epilogue, kBlock, Fp16Image><<<blocks, kBlock, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(x_bf16),
            reinterpret_cast<const __nv_bfloat162*>(w_bf16),
            reinterpret_cast<const __nv_bfloat162*>(z_bf16),
            output_pairs, d, rows, eps);
    } else if (aligned2 && d == 2048 && Epilogue == RmsEpilogue::Plain) {
        // The 512-thread CTA is faster than 128/256-thread alternatives at every measured DFlash
        // extent and reaches the same-topology payload floor at the prefill endpoint.
        rmsnorm_d2048_bf16x2_kernel<Epilogue><<<static_cast<unsigned int>(rows), 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(x_bf16),
            reinterpret_cast<const __nv_bfloat162*>(w_bf16),
            reinterpret_cast<const __nv_bfloat162*>(z_bf16),
            reinterpret_cast<__nv_bfloat162*>(out_bf16), rows, eps);
    } else if (aligned2 && d >= 512 && d <= 3072 && d % 512 == 0) {
        rmsnorm_cta_bf16x2_kernel<Epilogue, 256, 6, Fp16Image>
            <<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                output_pairs, d, rows, eps);
    } else if (aligned2 && d > 3072 && d <= 8192 && d % 1024 == 0) {
        rmsnorm_cta_bf16x2_kernel<Epilogue, 512, 8, Fp16Image>
            <<<static_cast<unsigned int>(rows), 512, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                output_pairs, d, rows, eps);
    } else {
        rmsnorm_generic_kernel<Epilogue, Fp16Image><<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
            x_bf16, w_bf16, z_bf16, static_cast<RmsOutput<Fp16Image>*>(out.data), d, rows, eps);
    }
}

} // namespace

void rmsnorm_sigmoid_d128_instruction_launch(const Tensor& input, const Tensor& gain,
    const Tensor& gate, float eps, Tensor& normalized, Tensor& image, cudaStream_t stream) {
    const auto rows = static_cast<unsigned>(input.numel() / 128);
    rmsnorm_sigmoid_d128_fp16<true><<<rows,128,0,stream>>>(
        static_cast<const __half*>(input.data), static_cast<const __nv_bfloat16*>(gain.data),
        static_cast<const __half*>(gate.data), static_cast<__half*>(normalized.data), eps,
        static_cast<__half*>(image.data));
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_fp16_pair_launch(const Tensor& embedding, const Tensor& embedding_gain, Tensor& embedding_out,
                       const Tensor& hidden, const Tensor& hidden_gain, Tensor& hidden_out,
                       float eps, cudaStream_t stream) {
    constexpr int threads = 512;
    rmsnorm_fp16_offset_packed_pair<threads><<<2 * embedding.ne[1], threads, 0, stream>>>(
        static_cast<const __half*>(embedding.data), static_cast<const __nv_bfloat16*>(embedding_gain.data),
        static_cast<__half*>(embedding_out.data), static_cast<const __half*>(hidden.data),
        static_cast<const __nv_bfloat16*>(hidden_gain.data), static_cast<__half*>(hidden_out.data), eps);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_four_streams_launch(const Tensor& x, const std::array<Tensor, 4>& weights, float eps,
                                Tensor& out, cudaStream_t stream) {
    FourGains gains;
    for (int s = 0; s < 4; ++s) gains.values[s] = static_cast<const __nv_bfloat16*>(weights[s].data);
    rmsnorm_four_streams_fp16<<<4U * x.ne[2], 128, 0, stream>>>(static_cast<const __half*>(x.data),
        gains, eps, static_cast<__half*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                    const Tensor* z, Tensor& out, cudaStream_t stream,bool sigmoid_gate) {
    if (x.dtype == DType::FP16) {
        const auto rows = static_cast<unsigned>(x.numel() / x.ne[0]);
        const auto* input = static_cast<const __half*>(x.data);
        const auto* gain = static_cast<const __nv_bfloat16*>(weight.data);
        const auto* gate = z ? static_cast<const __half*>(z->data) : nullptr;
        auto* output = static_cast<__half*>(out.data);
        if (gate && sigmoid_gate && !unit_offset && x.ne[0] == 128) {
            rmsnorm_sigmoid_d128_fp16<false><<<rows, 128, 0, stream>>>(input, gain, gate, output, eps, nullptr);
        } else {
            rmsnorm_fp16<<<rows, 128, 0, stream>>>(input, gain, gate, output, x.ne[0], eps, unit_offset, sigmoid_gate);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int32_t d = x.ne[0];
    if (d <= 0) { throw std::invalid_argument("rmsnorm: ne[0] must be positive"); }
    const std::int64_t rows = out.numel() / d;
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm: row count exceeds CUDA grid limit");
    }

    const auto x_addr = reinterpret_cast<std::uintptr_t>(x.data);
    const auto w_addr = reinterpret_cast<std::uintptr_t>(weight.data);
    const auto z_addr = z != nullptr ? reinterpret_cast<std::uintptr_t>(z->data) : 0;
    const auto o_addr = reinterpret_cast<std::uintptr_t>(out.data);
    const bool aligned2 =
        ((x_addr | w_addr | z_addr | o_addr) & (alignof(__nv_bfloat162) - 1)) == 0;

    if (z != nullptr) {
        if(sigmoid_gate){
            if(out.dtype==DType::FP16)launch_rmsnorm<RmsEpilogue::SigmoidGated,true>(x,weight,z,out,d,rows,eps,aligned2,stream);
            else launch_rmsnorm<RmsEpilogue::SigmoidGated>(x,weight,z,out,d,rows,eps,aligned2,stream);
        }else if (out.dtype == DType::FP16) {
            launch_rmsnorm<RmsEpilogue::Gated, true>(x, weight, z, out, d, rows, eps, aligned2, stream);
        } else {
            launch_rmsnorm<RmsEpilogue::Gated>(x, weight, z, out, d, rows, eps, aligned2, stream);
        }
    } else if (unit_offset) {
        launch_rmsnorm<RmsEpilogue::Offset>(x, weight, nullptr, out, d, rows, eps, aligned2,
                                            stream);
    } else {
        launch_rmsnorm<RmsEpilogue::Plain>(x, weight, nullptr, out, d, rows, eps, aligned2, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_norm_batch(const GdnRecordBatch& lanes,const Tensor& gain,float eps,cudaStream_t stream){
    NormBatch batch;
    for(int i=0;i<8;++i){
        batch.input[i]=static_cast<const __half*>(lanes[i].out.data);
        batch.gate[i]=static_cast<const __half*>(lanes[i].gate.data);
        batch.output[i]=static_cast<__half*>(lanes[i].norm.data);
    }
    sigmoid_batch<<<dim3(64,8),128,0,stream>>>(batch,static_cast<const __nv_bfloat16*>(gain.data),eps);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
