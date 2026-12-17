#include "ops/launcher/dflash_selector.h"
#include "core/device.h"
#include "ops/kernel/sampling_device.cuh"

#include <cub/block/block_radix_sort.cuh>
#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kTop = kDFlashSelectorCandidates;
constexpr int kThreads = 256;
constexpr int kItems = 8;
constexpr int kTile = kDFlashSelectorTile;
using Sort = cub::BlockRadixSort<std::uint64_t, kThreads, kItems>;
using FinishSort = cub::BlockRadixSort<std::uint64_t, kThreads, kTop>;
using MergeSort = cub::BlockRadixSort<std::uint64_t, kThreads, 1>;

__device__ __forceinline__ std::uint64_t logit_key(float value, int id) {
    const std::uint32_t raw = __float_as_uint(value);
    const std::uint32_t ordered = (raw & 0x80000000u) ? ~raw : raw ^ 0x80000000u;
    return (static_cast<std::uint64_t>(ordered) << 32) |
           static_cast<std::uint32_t>(~id);
}

__global__ void dflash2_partial_topk(const __nv_bfloat16* logits, std::uint64_t* partial,
                                      int vocab, int parts) {
    const int part = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y);
    const int first = part * kTile;
    std::uint64_t keys[kItems];
#pragma unroll
    for (int item = 0; item < kItems; ++item) {
        const int id = first + item * kThreads + static_cast<int>(threadIdx.x);
        keys[item] = id < vocab
                         ? logit_key(__bfloat162float(logits[static_cast<std::size_t>(col) * vocab + id]), id)
                         : 0ULL;
    }
    __shared__ Sort::TempStorage storage;
    Sort(storage).SortDescending(keys);
#pragma unroll
    for (int item = 0; item < kItems; ++item) {
        const int rank = static_cast<int>(threadIdx.x) * kItems + item;
        if (rank < kTop) {
            partial[(static_cast<std::size_t>(col) * parts + part) * kTop + rank] = keys[item];
        }
    }
}

__global__ void dflash2_local_partial_topk(const __nv_bfloat16* logits, std::uint64_t* partial,
                                           int vocab, int parts, int id_offset,const int* original_ids=nullptr) {
    const int part = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y);
    const int first = part * kTile;
    std::uint64_t keys[kItems];
#pragma unroll
    for (int item = 0; item < kItems; ++item) {
        const int local_id = first + item * kThreads + static_cast<int>(threadIdx.x);
        const int global_id = original_ids && local_id<vocab?original_ids[local_id]:id_offset+local_id;
        keys[item] = local_id < vocab
                         ? logit_key(__bfloat162float(logits[static_cast<std::size_t>(col) * vocab + local_id]),
                                     global_id)
                         : 0ULL;
    }
    // A discarded lane has at least 16 other lane maxima no smaller
    // than any of its keys. Keep all eight keys of each winning lane,
    // including duplicates, and sort just those 128 keys.
    __shared__ std::uint64_t maxima[kThreads];
    __shared__ std::uint64_t finalists[kItems*kTop];
    const int tid=threadIdx.x;
    auto high=keys[0];
#pragma unroll
    for(int i=1;i<kItems;++i)if(keys[i]>high)high=keys[i];
    maxima[tid]=high;
    __syncthreads();
    // Only the top sixteen owners need a rank. Exit uniformly once
    // every lane of this warp is outside the surviving set.
    int rank=0;
    for(int base=0;base<kThreads;base+=32){
#pragma unroll
        for(int j=0;j<32;++j){
            const auto other=maxima[base+j];
            rank+=other>high || (other==high && base+j<tid);
        }
        if(!__any_sync(0xffffffffU,rank<kTop))break;
    }
    if(rank<kTop){
#pragma unroll
        for(int i=0;i<kItems;++i)finalists[i*kTop+rank]=keys[i];
    }
    __syncthreads();
    // Each warp sorts 32 keys, then the block merges four sorted runs.
    if(tid>=kItems*kTop)return;
    auto value=finalists[tid];
#pragma unroll
    for(int width=2;width<=kItems*kTop;width*=2){
#pragma unroll
        for(int step=width/2;step;step/=2){
            std::uint64_t other;
            if(step>=32){
                finalists[tid]=value;
                __syncthreads();
                other=finalists[tid^step];
                __syncthreads();
            }else{
                other=__shfl_xor_sync(0xffffffffU,static_cast<unsigned long long>(value),step);
            }
            const bool take_max=((tid&width)==0)==((tid&step)==0);
            if(take_max?(other>value):(other<value))value=other;
        }
    }
    if(tid<kTop)partial[(static_cast<std::size_t>(col)*parts+part)*kTop+tid]=value;
}

__global__ void dflash2_finish_topk(const std::uint64_t* partial, int* topk, int parts) {
    const int col = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    std::uint64_t winners[kTop];
#pragma unroll
    for (int i = 0; i < kTop; ++i) { winners[i] = 0ULL; }
    // A global top-16 member must belong to its thread's local top-16. Keep those local
    // winners, then merge them collectively; no floating arithmetic or tie policy changes.
    for (int item = tid; item < parts * kTop; item += kThreads) {
        const std::uint64_t key = partial[static_cast<std::size_t>(col) * parts * kTop + item];
        int insertion = kTop;
#pragma unroll
        for (int i = 0; i < kTop; ++i) {
            if (key > winners[i]) { insertion = i; break; }
        }
        if (insertion == kTop) { continue; }
        for (int i = kTop - 1; i > insertion; --i) { winners[i] = winners[i - 1]; }
        winners[insertion] = key;
    }
    __shared__ FinishSort::TempStorage storage;
    FinishSort(storage).SortDescending(winners);
#pragma unroll
    for (int i = 0; i < kTop; ++i) {
        const int rank = tid * kTop + i;
        if (rank < kTop) {
            topk[col * kTop + rank] = static_cast<int>(~static_cast<std::uint32_t>(winners[i]));
        }
    }
}

__global__ void dflash2_finish_topk_keys(const std::uint64_t* partial, std::uint64_t* topk,
                                         int parts) {
    const int col = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    std::uint64_t winners[kTop];
#pragma unroll
    for (int i = 0; i < kTop; ++i) { winners[i] = 0ULL; }
    for (int item = tid; item < parts * kTop; item += kThreads) {
        const std::uint64_t key = partial[static_cast<std::size_t>(col) * parts * kTop + item];
        int insertion = kTop;
#pragma unroll
        for (int i = 0; i < kTop; ++i) {
            if (key > winners[i]) { insertion = i; break; }
        }
        if (insertion == kTop) { continue; }
        for (int i = kTop - 1; i > insertion; --i) { winners[i] = winners[i - 1]; }
        winners[insertion] = key;
    }
    __shared__ FinishSort::TempStorage storage;
    FinishSort(storage).SortDescending(winners);
#pragma unroll
    for (int i = 0; i < kTop; ++i) {
        const int rank = tid * kTop + i;
        if (rank < kTop) { topk[col * kTop + rank] = winners[i]; }
    }
}

// Up to32 parts contribute at most512 already selected candidates. Sort
// precisely two keys per thread instead of filling the generic4096-key merge.
__global__ void dflash2_finish_small_topk_keys(const std::uint64_t* partial,
                                               std::uint64_t* topk,int parts){
 const int col=blockIdx.x,tid=threadIdx.x;
 std::uint64_t keys[2];
#pragma unroll
 for(int item=0;item<2;++item){const int at=tid+item*kThreads;
  keys[item]=at<parts*kTop?partial[static_cast<std::size_t>(col)*parts*kTop+at]:0ULL;}
 using SmallSort=cub::BlockRadixSort<std::uint64_t,kThreads,2>;
 __shared__ SmallSort::TempStorage storage;
 SmallSort(storage).SortDescending(keys);
#pragma unroll
 for(int item=0;item<2;++item)if(tid*2+item<kTop)topk[col*kTop+tid*2+item]=keys[item];
}

__device__ __forceinline__ float key_value(std::uint64_t key) {
    const std::uint32_t ordered = static_cast<std::uint32_t>(key >> 32);
    const std::uint32_t raw = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(raw);
}

__device__ __forceinline__ int key_id(std::uint64_t key) {
    return static_cast<int>(~static_cast<std::uint32_t>(key));
}

__global__ void dflash2_merge_sharded_keys(const std::uint64_t* local, std::uint64_t* global,
                                           int gathered_width) {
    const int col = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    std::uint64_t key[1] = {0ULL};
    if (tid < gathered_width) {
        key[0] = local[col * gathered_width + tid];
    }
    __shared__ MergeSort::TempStorage storage;
    MergeSort(storage).SortDescending(key);
    if (tid < kTop) { global[col * kTop + tid] = key[0]; }
}

__global__ void dflash2_walk(const __nv_bfloat16* logits, const __nv_bfloat16* gate,
                             const __nv_bfloat16* predecessor,
                             const __nv_bfloat16* successor, const int* anchors,
                             const int* topk, int* out, int vocab, int steps, int rank) {
    const int batch = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float scores[kTop];
    __shared__ int selected;
    if (tid == 0) { selected = anchors[batch]; }
    __syncthreads();
    for (int step = 0; step < steps; ++step) {
        const int col = batch * steps + step;
        const int* candidates = topk + col * kTop;
        const __nv_bfloat16* g = gate + static_cast<std::size_t>(col) * rank;
        for (int pass = 0; pass < 2; ++pass) {
            const int candidate = warp + pass * 8;
            const int id = candidates[candidate];
            float subtotal = 0.0f;
            for (int r = lane; r < rank; r += 32) {
                const float pred = __bfloat162float(predecessor[
                    static_cast<std::size_t>(selected) * rank + r]);
                const float factor = __bfloat162float(g[r]);
                const float succ = __bfloat162float(successor[
                    static_cast<std::size_t>(id) * rank + r]);
                subtotal += pred * factor * succ;
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                subtotal += __shfl_down_sync(0xffffffffu, subtotal, offset);
            }
            if (lane == 0) {
                scores[candidate] = __bfloat162float(logits[
                    static_cast<std::size_t>(col) * vocab + id]) + subtotal;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int best = 0;
            for (int candidate = 1; candidate < kTop; ++candidate) {
                if (scores[candidate] > scores[best]) { best = candidate; }
            }
            selected = candidates[best];
            out[col] = selected;
        }
        __syncthreads();
    }
}

__global__ void dflash2_walk_keys(const std::uint64_t* global_keys, const __nv_bfloat16* gate,
                                  const __nv_bfloat16* predecessor,
                                  const __nv_bfloat16* successor, const int* anchors,
                                  int* out, int steps, int rank, const int* positions,
                                  const SamplingConfig* configs, int token_domain,
                                  int* proposal_ids, float* proposal_probabilities) {
    const int batch = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float scores[kTop];
    __shared__ int selected;
    const float temperature = configs == nullptr ? 0.0f : configs[batch].temperature;
    if (tid == 0) { selected = anchors[batch]; }
    __syncthreads();
    for (int step = 0; step < steps; ++step) {
        const int col = batch * steps + step;
        const __nv_bfloat16* g = gate + static_cast<std::size_t>(col) * rank;
        for (int pass = 0; pass < 2; ++pass) {
            const int candidate = warp + pass * 8;
            const std::uint64_t key = global_keys[col * kTop + candidate];
            const int id = key_id(key);
            float subtotal = 0.0f;
            for (int r = lane; r < rank; r += 32) {
                const float pred = __bfloat162float(predecessor[static_cast<std::size_t>(selected) * rank + r]);
                const float factor = __bfloat162float(g[r]);
                const float succ = __bfloat162float(successor[static_cast<std::size_t>(id) * rank + r]);
                subtotal += pred * factor * succ;
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                subtotal += __shfl_down_sync(0xffffffffu, subtotal, offset);
            }
            if (lane == 0) {
                scores[candidate] = key_value(key) + subtotal;
                if (temperature > 0.0f && (id >= token_domain || !isfinite(scores[candidate]))) {
                    scores[candidate] = -CUDART_INF_F;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int best = 0;
            for (int candidate = 1; candidate < kTop; ++candidate) {
                if (scores[candidate] > scores[best]) { best = candidate; }
            }
            const auto* keys = global_keys + col * kTop;
            if (temperature > 0.0f) {
                auto* ids = proposal_ids + col * kTop;
                auto* probability = proposal_probabilities + col * kTop;
                float mass = 0.0f;
                for (int candidate = 0; candidate < kTop; ++candidate) {
                    ids[candidate] = key_id(keys[candidate]);
                    const float value = isfinite(scores[candidate])
                        ? expf((scores[candidate] - scores[best]) / temperature) : 0.0f;
                    probability[candidate] = value;
                    mass += value;
                }
                if (mass > 0.0f) {
                    const float draw = sampling_uniform(configs[batch].seed, positions[batch] + step + 1,
                                                        kSamplePurposeDraftProposal, 0u);
                    float cumulative = 0.0f;
                    for (int candidate = 0; candidate < kTop; ++candidate) {
                        probability[candidate] /= mass;
                        const float previous = cumulative;
                        cumulative += probability[candidate];
                        if (draw >= previous && probability[candidate] > 0.0f) {
                            best = candidate;
                        }
                    }
                    selected = ids[best];
                } else {
                    ids[0] = selected;
                    probability[0] = 1.0f;
                }
            } else {
                selected = key_id(keys[best]);
            }
            out[col] = selected;
        }
        __syncthreads();
    }
}

} // namespace

void dflash2_select_launch(const Tensor& logits, const Tensor& gate, const Tensor& predecessor,
                           const Tensor& successor, const Tensor& anchors,
                           const Tensor& partial, Tensor& topk, Tensor& out, cudaStream_t stream) {
    const int vocab = logits.ne[0];
    const int steps = logits.ne[1];
    const int batch = logits.ne[2];
    const int parts = (vocab + kTile - 1) / kTile;
    dflash2_partial_topk<<<dim3(parts, steps * batch), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data),
        static_cast<std::uint64_t*>(partial.data), vocab, parts);
    CUDA_CHECK(cudaGetLastError());
    dflash2_finish_topk<<<steps * batch, kThreads, 0, stream>>>(
        static_cast<const std::uint64_t*>(partial.data), static_cast<int*>(topk.data), parts);
    CUDA_CHECK(cudaGetLastError());
    dflash2_walk<<<batch, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data),
        static_cast<const __nv_bfloat16*>(gate.data),
        static_cast<const __nv_bfloat16*>(predecessor.data),
        static_cast<const __nv_bfloat16*>(successor.data),
        static_cast<const int*>(anchors.data),
        static_cast<const int*>(topk.data), static_cast<int*>(out.data), vocab, steps, gate.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_local_topk_launch(const Tensor& logits, Tensor& partial, Tensor& keys,
                               std::int32_t global_id_offset, cudaStream_t stream) {
    const int vocab = logits.ne[0];
    const int columns = logits.ne[1];
    const int parts = (vocab + kTile - 1) / kTile;
    dflash2_local_partial_topk<<<dim3(parts, columns), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), static_cast<std::uint64_t*>(partial.data),
        vocab, parts, global_id_offset);
    CUDA_CHECK(cudaGetLastError());
    dflash2_finish_topk_keys<<<columns, kThreads, 0, stream>>>(
        static_cast<const std::uint64_t*>(partial.data), static_cast<std::uint64_t*>(keys.data),
        parts);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_local_topk_mapped_launch(const Tensor& logits,const Tensor& ids,
                                      Tensor& partial,Tensor& keys,cudaStream_t stream){
    const int rows=logits.ne[0],columns=logits.ne[1],parts=(rows+kTile-1)/kTile;
    dflash2_local_partial_topk<<<dim3(parts,columns),kThreads,0,stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data),static_cast<std::uint64_t*>(partial.data),
        rows,parts,0,static_cast<const int*>(ids.data));
    CUDA_CHECK(cudaGetLastError());
    if(parts<=32)dflash2_finish_small_topk_keys<<<columns,kThreads,0,stream>>>(
        static_cast<const std::uint64_t*>(partial.data),static_cast<std::uint64_t*>(keys.data),parts);
    else dflash2_finish_topk_keys<<<columns,kThreads,0,stream>>>(
        static_cast<const std::uint64_t*>(partial.data),static_cast<std::uint64_t*>(keys.data),parts);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_finish_topk_keys_launch(const Tensor& partial, Tensor& keys, int parts,
                                     cudaStream_t stream) {
    const int columns = keys.ne[1];
    dflash2_finish_topk_keys<<<columns, kThreads, 0, stream>>>(
        static_cast<const std::uint64_t*>(partial.data), static_cast<std::uint64_t*>(keys.data),
        parts);
    CUDA_CHECK(cudaGetLastError());
}

void dflash2_select_sharded_launch(const Tensor& keys, const Tensor& gate,
                                   const Tensor& predecessor, const Tensor& successor,
                                   const Tensor& anchors, Tensor& global_keys, Tensor& out,
                                   cudaStream_t stream, const DFlashSelectorSampling& sampling) {
    const int columns = gate.ne[1] * gate.ne[2];
    dflash2_merge_sharded_keys<<<columns, kThreads, 0, stream>>>(
        static_cast<const std::uint64_t*>(keys.data), static_cast<std::uint64_t*>(global_keys.data), keys.ne[0]);
    CUDA_CHECK(cudaGetLastError());
    dflash2_walk_keys<<<gate.ne[2], kThreads, 0, stream>>>(
        static_cast<const std::uint64_t*>(global_keys.data),
        static_cast<const __nv_bfloat16*>(gate.data),
        static_cast<const __nv_bfloat16*>(predecessor.data),
        static_cast<const __nv_bfloat16*>(successor.data), static_cast<const int*>(anchors.data),
        static_cast<int*>(out.data), gate.ne[1], gate.ne[0],
        static_cast<const int*>(sampling.positions.data), sampling.configs, sampling.token_domain,
        static_cast<int*>(sampling.distribution.ids.data),
        static_cast<float*>(sampling.distribution.probabilities.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
