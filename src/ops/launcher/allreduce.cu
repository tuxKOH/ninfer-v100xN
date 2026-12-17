#include "ops/launcher/allreduce.h"
#include "ops/kernel/allreduce.cuh"
#include "ops/kernel/tp4_packet_row_norm.cuh"
#include "core/device.h"
#include "ops/common/math.h"

#include <cuda/atomic>

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

__global__ void gather_equal_columns_rank0_kernel(const uint4* first, const uint4* second,
    const uint4* third, const uint4* fourth, uint4* destination, int ranks, int packs_per_shard) {
    const int rank = blockIdx.y;
    const int column = blockIdx.z;
    const int pack = blockIdx.x * blockDim.x + threadIdx.x;
    if (pack >= packs_per_shard) { return; }
    const uint4* shard = rank == 0 ? first : rank == 1 ? second : rank == 2 ? third : fourth;
    destination[(column * ranks + rank) * packs_per_shard + pack] =
        shard[column * packs_per_shard + pack];
}

} // namespace

void gather_equal_columns_rank0_launch(const Tensor& destination, std::span<const Tensor> parts,
                                       int packs_per_shard, cudaStream_t stream) {
    constexpr int threads = 128;
    const int ranks = static_cast<int>(parts.size());
    const dim3 grid(div_up(packs_per_shard, threads), ranks, destination.ne[1]);
    gather_equal_columns_rank0_kernel<<<grid, threads, 0, stream>>>(
        static_cast<const uint4*>(parts[0].data),
        ranks > 1 ? static_cast<const uint4*>(parts[1].data) : nullptr,
        ranks > 2 ? static_cast<const uint4*>(parts[2].data) : nullptr,
        ranks > 3 ? static_cast<const uint4*>(parts[3].data) : nullptr,
        static_cast<uint4*>(destination.data), ranks, packs_per_shard);
    CUDA_CHECK(cudaGetLastError());
}

void broadcast_vector_tp4_launch(const Tensor& source,std::span<const Tensor> destinations,
                                 cudaStream_t stream){
    const int packs=static_cast<int>(source.bytes()/sizeof(uint4));
    broadcast_vector_tp4_kernel<<<div_up(packs,128),128,0,stream>>>(
        static_cast<const uint4*>(source.data),static_cast<uint4*>(destinations[0].data),
        static_cast<uint4*>(destinations[1].data),static_cast<uint4*>(destinations[2].data),packs);
    CUDA_CHECK(cudaGetLastError());
}

void broadcast_i32_tp4_launch(const Tensor& source, std::span<const Tensor> destinations,
                              cudaStream_t stream) {
    const int count = static_cast<int>(source.numel());
    broadcast_i32_tp4_kernel<<<div_up(count, 128), 128, 0, stream>>>(
        static_cast<const int*>(source.data), static_cast<int*>(destinations[0].data),
        static_cast<int*>(destinations[1].data), static_cast<int*>(destinations[2].data), count);
    CUDA_CHECK(cudaGetLastError());
}

void allreduce_argmax_tp2_launch(std::span<const Tensor> values, std::span<const Tensor> indices,
    std::span<const Tensor> output, std::int32_t shard_rows, const std::int32_t* id_map, cudaStream_t stream) {
    const int columns = output[0].ne[0];
    allreduce_argmax_tp2_kernel<<<div_up(columns, 128), 128, 0, stream>>>(
        static_cast<const float*>(values[0].data), static_cast<const float*>(values[1].data),
        static_cast<const int*>(indices[0].data), static_cast<const int*>(indices[1].data),
        static_cast<int*>(output[0].data), static_cast<int*>(output[1].data), columns, shard_rows, id_map);
    CUDA_CHECK(cudaGetLastError());
}

void allreduce_argmax_tp4_launch(std::span<const Tensor> values, std::span<const Tensor> indices,
    std::span<const Tensor> output, std::int32_t shard_rows, const std::int32_t* id_map, cudaStream_t stream) {
    const int columns = output[0].ne[0];
    allreduce_argmax_tp4_kernel<<<div_up(columns, 128), 128, 0, stream>>>(
        static_cast<const float*>(values[0].data), static_cast<const float*>(values[1].data),
        static_cast<const float*>(values[2].data), static_cast<const float*>(values[3].data),
        static_cast<const int*>(indices[0].data), static_cast<const int*>(indices[1].data),
        static_cast<const int*>(indices[2].data), static_cast<const int*>(indices[3].data),
        static_cast<int*>(output[0].data), static_cast<int*>(output[1].data),
        static_cast<int*>(output[2].data), static_cast<int*>(output[3].data), columns, shard_rows, id_map);
    CUDA_CHECK(cudaGetLastError());
}

void allreduce_packet_sum_launch(const Tensor& local, const Tensor& output,
                                 void* local_storage, void* peer_storage,
                                 std::size_t epoch_bytes, cudaStream_t stream) {
    const int packs = static_cast<int>(local.numel() / 8);
    auto* epochs = reinterpret_cast<unsigned*>(static_cast<std::uint8_t*>(local_storage) +
                                                2 * epoch_bytes);
    const auto launch=[&]<bool Fp16>(){
    allreduce_packet_sum_kernel<false,Fp16><<<div_up(packs, 64), 64, 0, stream>>>(
        static_cast<const Bf16x8Pack*>(local.data), static_cast<Bf16x8Pack*>(output.data),
        static_cast<Bf16x8Pack*>(local_storage), static_cast<Bf16x8Pack*>(peer_storage),
        epochs, packs, static_cast<int>(epoch_bytes / sizeof(Bf16x8Pack)));
    };
    if(local.dtype==DType::FP16)launch.template operator()<true>();else launch.template operator()<false>();
    CUDA_CHECK(cudaGetLastError());
}

void allreduce_host_packet_sum_launch(const Tensor& local, const Tensor& output,
    void* local_storage, void* peer_storage, unsigned* epochs,
    std::size_t epoch_bytes, cudaStream_t stream) {
    const int packs = static_cast<int>(local.numel() / 8);
    const auto launch=[&]<bool Fp16>(){
    allreduce_packet_sum_kernel<true,Fp16><<<div_up(packs, 64), 64, 0, stream>>>(
        static_cast<const Bf16x8Pack*>(local.data), static_cast<Bf16x8Pack*>(output.data),
        static_cast<Bf16x8Pack*>(local_storage), static_cast<Bf16x8Pack*>(peer_storage),
        epochs, packs, static_cast<int>(epoch_bytes / sizeof(Bf16x8Pack)));
    };
    if(local.dtype==DType::FP16)launch.template operator()<true>();else launch.template operator()<false>();
    CUDA_CHECK(cudaGetLastError());
}

void allreduce_packet_sum4_launch(const Tensor& buffer, const std::array<void*, 4>& storage,
                                  int rank, std::size_t channel_bytes, cudaStream_t stream,
                                  bool published) {
    const int packs = static_cast<int>(buffer.numel() / 8);
    auto* epochs = reinterpret_cast<unsigned*>(static_cast<std::uint8_t*>(storage[rank]) +
                                              8 * channel_bytes);
    const auto launch = [&]<int Rank, bool Published,bool Fp16>() {
        allreduce_packet_sum4_kernel<Rank, Published,Fp16>
            <<<div_up(packs, kAllreduceTp4PacketThreads), kAllreduceTp4PacketThreads, 0, stream>>>(
            static_cast<Bf16x8Pack*>(buffer.data),
            static_cast<Bf16x8Pack*>(storage[0]), static_cast<Bf16x8Pack*>(storage[1]),
            static_cast<Bf16x8Pack*>(storage[2]), static_cast<Bf16x8Pack*>(storage[3]),
            epochs, packs, static_cast<int>(channel_bytes / sizeof(Bf16x8Pack)));
    };
    const auto by_rank = [&]<int Rank>() {
        if(buffer.dtype==DType::FP16){
            if(published)launch.template operator()<Rank,true,true>();else launch.template operator()<Rank,false,true>();
        }else{
            if(published)launch.template operator()<Rank,true,false>();else launch.template operator()<Rank,false,false>();
        }
    };
    switch (rank) {
    case 0: by_rank.template operator()<0>(); break;
    case 1: by_rank.template operator()<1>(); break;
    case 2: by_rank.template operator()<2>(); break;
    case 3: by_rank.template operator()<3>(); break;
    default: throw std::invalid_argument("TP4 packet all-reduce rank must be in [0, 3]");
    }
    CUDA_CHECK(cudaGetLastError());
}


namespace {

template <int Rank, RmsEpilogue Epilogue, bool Fp16Only, bool DualOutput>
__global__ __launch_bounds__(Tp4PacketRowNormScratch::kThreads, 2)
void tp4_packet_row_parallel_norm(
    Bf16x8Pack* buffer, const Bf16x8Pack* weight, Bf16x8Pack* normalized,
    Bf16x8Pack* fp16_image, Bf16x8Pack* inbox, unsigned* epochs,
    Tp4PacketRowNormScratch* scratch, int channel_packs, float eps) {
    tp4_packet_row_norm_part<Rank, Epilogue, Fp16Only, DualOutput>(
        buffer, weight, normalized, fp16_image, inbox, epochs, scratch, channel_packs, eps,
        blockIdx.x, blockIdx.y);
}

} // namespace

void allreduce_packet_sum4_rmsnorm_launch(const Tensor& buffer, const Tensor& weight,
    const Tensor& normalized, float eps, bool unit_offset, const std::array<void*, 4>& storage,
    int rank, std::size_t channel_bytes, cudaStream_t stream, bool published,
    const void* contribution, float* owned_residual, bool initialize_owned_residual, void* fp16_image,
    bool parallel_row_norm) {
    auto* epochs = reinterpret_cast<unsigned*>(static_cast<std::uint8_t*>(storage[rank]) +
                                              8 * channel_bytes);
    const auto launch = [&]<int Rank, RmsEpilogue Epilogue, bool Published, bool Fp16Image>() {
        if constexpr (Published) {
            if (parallel_row_norm && !Fp16Image) {
                constexpr int Threads = Tp4PacketRowNormScratch::kThreads;
                constexpr int Parts = Tp4PacketRowNormScratch::kParts;
                const int channel_packs = static_cast<int>(channel_bytes / sizeof(Bf16x8Pack));
                auto* scratch = reinterpret_cast<Tp4PacketRowNormScratch*>(epochs + channel_packs / 64);
                const auto partition = [&]<bool DualOutput>() {
                    cudaLaunchAttribute attribute{};
                    attribute.id = cudaLaunchAttributeCooperative;
                    attribute.val.cooperative = 1;
                    cudaLaunchConfig_t config{};
                    config.gridDim = dim3(Parts, buffer.ne[1]);
                    config.blockDim = dim3(Threads);
                    config.stream = stream;
                    config.attrs = &attribute;
                    config.numAttrs = 1;
                    CUDA_CHECK(cudaLaunchKernelEx(
                        &config, tp4_packet_row_parallel_norm<Rank, Epilogue, Fp16Image, DualOutput>,
                        static_cast<Bf16x8Pack*>(buffer.data),
                        static_cast<const Bf16x8Pack*>(weight.data),
                        static_cast<Bf16x8Pack*>(normalized.data),
                        static_cast<Bf16x8Pack*>(fp16_image),
                        static_cast<Bf16x8Pack*>(storage[Rank]),
                        epochs, scratch, channel_packs, eps));
                };
                if constexpr (!Fp16Image) {
                    if (fp16_image != nullptr) {
                        partition.template operator()<true>();
                        return;
                    }
                }
                partition.template operator()<false>();
                return;
            }
        }
        const auto issue = [&]<int Threads, bool Reduced = false, bool PackedOutput = false,
                                bool Scatter = false, bool AddResidual = false, bool KeepFp32 = false,
                                bool DualOutput = false, bool ParallelReceive = false>() {
            allreduce_packet_sum4_rmsnorm_kernel<Rank, Epilogue, Published, Fp16Image, Threads,
                                                Reduced, PackedOutput, Scatter, AddResidual, KeepFp32,
                                                DualOutput, ParallelReceive>
            <<<buffer.ne[1], Threads, 0, stream>>>(
            static_cast<Bf16x8Pack*>(buffer.data), static_cast<const Bf16x8Pack*>(weight.data),
            static_cast<Bf16x8Pack*>(normalized.data), static_cast<Bf16x8Pack*>(storage[0]),
            static_cast<Bf16x8Pack*>(storage[1]), static_cast<Bf16x8Pack*>(storage[2]),
            static_cast<Bf16x8Pack*>(storage[3]), epochs, buffer.ne[1],
            static_cast<int>(channel_bytes / sizeof(Bf16x8Pack)), eps,
            static_cast<const Bf16x8Pack*>(contribution), owned_residual, initialize_owned_residual,
            static_cast<Bf16x8Pack*>(fp16_image));
        };
        if constexpr (Published && Fp16Image) {
            if (buffer.ne[1] == 5) {
                // Poll all three peer packs together and keep the original rank order.
                issue.template operator()<640, false, false, false, false, false, false, true>();
                return;
            }
        }
        if constexpr (!Fp16Image) {
            if (fp16_image != nullptr) {
                issue.template operator()<640, false, false, false, false, false, true>();
                return;
            }
        }
        if constexpr (Published) {
            if (buffer.ne[1] == 40) {
                if (owned_residual) {
                    issue.template operator()<640, false, Fp16Image, true, true, true>();
                } else if (contribution) {
                    issue.template operator()<640, false, Fp16Image, true, true>();
                }
                else issue.template operator()<640, false, Fp16Image, true>();
                return;
            }
        }
        if constexpr (Published && !Fp16Image) {
            if (buffer.ne[1] >= 32) {
                allreduce_packet_sum4_launch(buffer, storage, rank, channel_bytes, stream, true);
                issue.template operator()<320, true>();
                return;
            }
        }
        if (buffer.ne[1] > 8) issue.template operator()<128>();
        else issue.template operator()<640>();
    };
    const auto rank_launch = [&]<int Rank>() {
        const auto profile = [&]<bool Published, bool Fp16Image>() {
            if (unit_offset) launch.template operator()<Rank, RmsEpilogue::Offset, Published, Fp16Image>();
            else launch.template operator()<Rank, RmsEpilogue::Plain, Published, Fp16Image>();
        };
        if (published) {
            if (normalized.dtype == DType::FP16) profile.template operator()<true, true>();
            else profile.template operator()<true, false>();
        } else profile.template operator()<false, false>();
    };
    switch (rank) {
    case 0: rank_launch.template operator()<0>(); break;
    case 1: rank_launch.template operator()<1>(); break;
    case 2: rank_launch.template operator()<2>(); break;
    case 3: rank_launch.template operator()<3>(); break;
    default: throw std::invalid_argument("TP4 packet norm rank must be in [0, 3]");
    }
    CUDA_CHECK(cudaGetLastError());
}

void allreduce_packet_sum4_residual_norm_launch(
    const Tensor& partial, const Tensor& residual, const Tensor& weight, const Tensor& normalized,
    float eps, bool unit_offset, const std::array<void*, 4>& storage, int rank,
    std::size_t channel_bytes, cudaStream_t stream, bool add_residual) {
    auto* epochs = reinterpret_cast<unsigned*>(static_cast<std::uint8_t*>(storage[rank]) +
                                               8 * channel_bytes);
    const auto launch = [&]<int Rank, RmsEpilogue Epilogue, bool AddResidual> {
        allreduce_packet_sum4_residual_norm_kernel<Rank, Epilogue, AddResidual>
            <<<partial.ne[1], 640, 0, stream>>>(
                static_cast<Bf16x8Pack*>(partial.data), static_cast<Bf16x8Pack*>(residual.data),
                static_cast<const Bf16x8Pack*>(weight.data), static_cast<Bf16x8Pack*>(normalized.data),
                static_cast<Bf16x8Pack*>(storage[0]), static_cast<Bf16x8Pack*>(storage[1]),
                static_cast<Bf16x8Pack*>(storage[2]), static_cast<Bf16x8Pack*>(storage[3]),
                epochs, static_cast<int>(channel_bytes / sizeof(Bf16x8Pack)), eps);
    };
    const auto issue = [&]<int Rank> {
        const auto profile = [&]<RmsEpilogue Epilogue> {
            if (add_residual) launch.template operator()<Rank, Epilogue, true>();
            else launch.template operator()<Rank, Epilogue, false>();
        };
        if (unit_offset) profile.template operator()<RmsEpilogue::Offset>();
        else profile.template operator()<RmsEpilogue::Plain>();
    };
    switch (rank) {
    case 0: issue.template operator()<0>(); break;
    case 1: issue.template operator()<1>(); break;
    case 2: issue.template operator()<2>(); break;
    case 3: issue.template operator()<3>(); break;
    default: throw std::invalid_argument("TP4 packet residual norm rank must be in [0, 3]");
    }
    CUDA_CHECK(cudaGetLastError());
}

void allreduce_packet_rmsnorm_launch(const Tensor& input, const Tensor& output,
    const Tensor& weight, const Tensor& normalized, float eps, bool unit_offset,
    void* local_storage, void* peer_storage, std::size_t epoch_bytes, cudaStream_t stream,
    bool published, void* fp16_image) {
    auto* epochs = reinterpret_cast<unsigned*>(static_cast<std::uint8_t*>(local_storage) + 2 * epoch_bytes);
    const int epoch_packs = static_cast<int>(epoch_bytes / sizeof(Bf16x8Pack));
    const auto launch = [&]<RmsEpilogue Epilogue, bool Published, bool Fp16Only, bool DualOutput>() {
        allreduce_packet_rmsnorm_5120_kernel<Epilogue, Published, Fp16Only, DualOutput>
            <<<input.ne[1], 640, 0, stream>>>(
            static_cast<const Bf16x8Pack*>(input.data), static_cast<Bf16x8Pack*>(output.data),
            static_cast<const Bf16x8Pack*>(weight.data), static_cast<Bf16x8Pack*>(normalized.data),
            static_cast<Bf16x8Pack*>(fp16_image),
            static_cast<Bf16x8Pack*>(local_storage), static_cast<Bf16x8Pack*>(peer_storage),
            epochs, epoch_packs, eps);
    };
    const auto by_dtype = [&]<RmsEpilogue Epilogue, bool Published>() {
        if (normalized.dtype == DType::FP16) {
            launch.template operator()<Epilogue, Published, true, false>();
        } else if (fp16_image != nullptr) {
            launch.template operator()<Epilogue, Published, false, true>();
        } else {
            launch.template operator()<Epilogue, Published, false, false>();
        }
    };
    if (published) {
        if (unit_offset) { by_dtype.template operator()<RmsEpilogue::Offset, true>(); }
        else { by_dtype.template operator()<RmsEpilogue::Plain, true>(); }
    } else {
        if (unit_offset) { by_dtype.template operator()<RmsEpilogue::Offset, false>(); }
        else { by_dtype.template operator()<RmsEpilogue::Plain, false>(); }
    }
    CUDA_CHECK(cudaGetLastError());
}

void allreduce_peer_sum_launch(const Tensor& local, const Tensor& peer, const Tensor& output,
                               cudaStream_t stream) {
    const auto count = local.numel();
    const auto addresses = reinterpret_cast<std::uintptr_t>(local.data) |
                           reinterpret_cast<std::uintptr_t>(peer.data) |
                           reinterpret_cast<std::uintptr_t>(output.data);
    const auto launch=[&]<bool Fp16>(){
    if ((addresses & (alignof(Bf16x8Pack) - 1)) == 0 && count % 8 == 0) {
        const auto packs = count / 8;
        allreduce_peer_sum_packed_kernel<Fp16><<<div_up(packs, std::int64_t{64}), 64, 0, stream>>>(
            static_cast<const Bf16x8Pack*>(local.data), static_cast<const Bf16x8Pack*>(peer.data),
            static_cast<Bf16x8Pack*>(output.data), packs);
    } else {
        allreduce_peer_sum_scalar_kernel<Fp16><<<div_up(count, std::int64_t{128}), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(local.data), static_cast<const __nv_bfloat16*>(peer.data),
            static_cast<__nv_bfloat16*>(output.data), count);
    }
    };
    if(output.dtype==DType::FP16)launch.template operator()<true>();else launch.template operator()<false>();
    CUDA_CHECK(cudaGetLastError());
}

void allreduce_sum4_launch(const std::array<Tensor, 4>& inputs, const Tensor& output,
                          cudaStream_t stream) {
    const auto count = output.numel();
    auto addresses = reinterpret_cast<std::uintptr_t>(output.data);
    for (const auto& input : inputs) {
        addresses |= reinterpret_cast<std::uintptr_t>(input.data);
    }
    const auto launch=[&]<bool Fp16>(){
    if ((addresses & (alignof(Bf16x8Pack) - 1)) == 0 && count % 8 == 0) {
        const auto packs = count / 8;
        allreduce_sum4_packed_kernel<Fp16><<<div_up(packs, std::int64_t{64}), 64, 0, stream>>>(
            static_cast<const Bf16x8Pack*>(inputs[0].data),
            static_cast<const Bf16x8Pack*>(inputs[1].data),
            static_cast<const Bf16x8Pack*>(inputs[2].data),
            static_cast<const Bf16x8Pack*>(inputs[3].data),
            static_cast<Bf16x8Pack*>(output.data), packs);
    } else {
        allreduce_sum4_scalar_kernel<Fp16><<<div_up(count, std::int64_t{128}), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(inputs[0].data),
            static_cast<const __nv_bfloat16*>(inputs[1].data),
            static_cast<const __nv_bfloat16*>(inputs[2].data),
            static_cast<const __nv_bfloat16*>(inputs[3].data),
            static_cast<__nv_bfloat16*>(output.data), count);
    }
    };
    if(output.dtype==DType::FP16)launch.template operator()<true>();else launch.template operator()<false>();
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
