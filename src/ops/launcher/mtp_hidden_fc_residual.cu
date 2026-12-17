#include "ninfer/ops/mtp_draft_input.h"

#include "core/device.h"

#include <cuda_fp16.h>

#include <cmath>
#include <stdexcept>

namespace ninfer::ops {
namespace {
constexpr int width = 2048;
constexpr int rank = kMtpHiddenFcResidualRank;
constexpr int streams = 4;
constexpr int threads = 128;
constexpr int tiles = width / threads;
constexpr float cap = 0.08F;
static_assert((streams * rank + streams * width + 2 * tiles * streams) * sizeof(float) ==
              kMtpHiddenFcResidualWorkspaceBytes);

__device__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__global__ void project_down(const half* input, const float* weights, float* latent) {
    const int stream = blockIdx.y;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float sum = 0;
    for (int first = tid * 4; first < width; first += threads * 4) {
        const auto weight = reinterpret_cast<const float4*>(weights + row * width)[first / 4];
        const auto* pair = reinterpret_cast<const half2*>(input + stream * width + first);
        const auto a = __half22float2(pair[0]);
        const auto b = __half22float2(pair[1]);
        sum = fmaf(weight.x, a.x, sum);
        sum = fmaf(weight.y, a.y, sum);
        sum = fmaf(weight.z, b.x, sum);
        sum = fmaf(weight.w, b.y, sum);
    }
    __shared__ float partial[threads / 32];
    sum = warp_sum(sum);
    if ((tid & 31) == 0) partial[tid / 32] = sum;
    __syncthreads();
    if (tid == 0) latent[stream * rank + row] = (partial[0] + partial[1]) + (partial[2] + partial[3]);
}

__global__ void project_up(const float* latent, const float* weights, const half* carrier, float gain,
                           float* residual, float2* norms) {
    const int stream = blockIdx.y;
    const int tid = threadIdx.x;
    const int index = blockIdx.x * threads + tid;
    const int word = stream * width + index;
    float update = 0;
    for (int k = 0; k < rank; ++k) {
        update = fmaf(latent[stream * rank + k], weights[k * width + index], update);
    }
    update *= gain;
    residual[word] = update;
    const float original = __half2float(carrier[word]);
    const float original_norm = warp_sum(original * original);
    const float residual_norm = warp_sum(update * update);
    __shared__ float2 partial[threads / 32];
    if ((tid & 31) == 0) partial[tid / 32] = make_float2(original_norm, residual_norm);
    __syncthreads();
    if (tid == 0) {
        norms[stream * tiles + blockIdx.x] = make_float2(
            (partial[0].x + partial[1].x) + (partial[2].x + partial[3].x),
            (partial[0].y + partial[1].y) + (partial[2].y + partial[3].y));
    }
}

__global__ void publish(const half* embedding, const float* residual, const float2* norms, half* carrier) {
    const int stream = blockIdx.y;
    const int tid = threadIdx.x;
    const int index = blockIdx.x * threads + tid;
    const int word = stream * width + index;
    __shared__ float scale;
    if (tid < 32) {
        const auto norm = tid < tiles ? norms[stream * tiles + tid] : make_float2(0, 0);
        const float base_norm = warp_sum(norm.x);
        const float delta_norm = warp_sum(norm.y);
        if (tid == 0) scale = fminf(1.F, cap * sqrtf(base_norm) / fmaxf(1e-10F, sqrtf(delta_norm)));
    }
    __syncthreads();
    half value = carrier[word];
    const float delta = residual[word] * scale;
    if (delta != 0) value = __double2half(double(__half2float(value)) + delta);
    carrier[word] = __float2half(__half2float(value) + __half2float(embedding[index]));
}

bool matrix(const Tensor& tensor, DType type, int columns) {
    return tensor.data && tensor.dtype == type && tensor.is_contiguous() &&
           tensor.ne[0] == width && tensor.ne[1] == columns && tensor.ne[2] == 1 && tensor.ne[3] == 1;
}
}  // namespace

void mtp_hidden_fc_residual(const Tensor& normalized, const Tensor& embedding,
    const Tensor& down, const Tensor& up_transposed, float gain,
    Tensor& carrier, WorkspaceArena& workspace, cudaStream_t stream) {
    if (!matrix(normalized, DType::FP16, streams) || !matrix(embedding, DType::FP16, 1) ||
        !matrix(carrier, DType::FP16, streams) || !matrix(down, DType::FP32, rank) ||
        !matrix(up_transposed, DType::FP32, rank) || !std::isfinite(gain)) {
        throw std::invalid_argument("MTP hidden FC residual requires H2048 FP16 rows and rank-32 FP32 factors");
    }
    auto scope = workspace.scope();
    auto* latent = static_cast<float*>(workspace.alloc(DType::FP32, {rank, streams}).data);
    auto* residual = static_cast<float*>(workspace.alloc(DType::FP32, {width, streams}).data);
    auto* norms = static_cast<float2*>(workspace.alloc(DType::FP32, {2, tiles, streams}).data);
    const auto* input = static_cast<const half*>(normalized.data);
    auto* output = static_cast<half*>(carrier.data);
    const dim3 epilogue(tiles, streams);
    project_down<<<dim3(rank, streams), threads, 0, stream>>>(input, static_cast<const float*>(down.data), latent);
    project_up<<<epilogue, threads, 0, stream>>>(latent, static_cast<const float*>(up_transposed.data), output, gain,
        residual, norms);
    publish<<<epilogue, threads, 0, stream>>>(static_cast<const half*>(embedding.data), residual, norms, output);
    CUDA_CHECK(cudaGetLastError());
}
}  // namespace ninfer::ops
