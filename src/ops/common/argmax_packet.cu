#include "ninfer/ops/argmax_packet.h"
#include "ninfer/ops/allreduce.h"
#include "ops/common/argmax.cuh"
#include "ops/common/causal_proposal_device.cuh"
#include <cmath>
#include <stdexcept>

namespace ninfer::ops {
namespace {
using Word=unsigned long long;
constexpr Word empty_packet = ~0ULL;
constexpr int rank_count = 4;
constexpr int slots_per_rank = 8;
constexpr unsigned full_warp = 0xffffffffU;
constexpr unsigned row_mask = 0xffffU;
struct Mailboxes {Word* rank[4];};
__device__ __forceinline__ void publish(Word* destination,Word value){
    asm volatile("st.volatile.global.u64 [%0], %1;"::"l"(destination),"l"(value):"memory");
}
__device__ __forceinline__ Word read(const Word* source){
    Word value;asm volatile("ld.volatile.global.u64 %0, [%1];":"=l"(value):"l"(source):"memory");return value;
}
__device__ __forceinline__ Word* packet_slot(Mailboxes boxes, int destination,
    unsigned phase, int source, int slot) {
    return boxes.rank[destination] + (phase * rank_count + source) * slots_per_rank + slot;
}
template<int Rank,int Ranks>
__global__ void packet(const float* values,const int* indices,int* output,
                       Mailboxes boxes,unsigned* epoch,int columns,int rows,const int* map){
    constexpr int packet_slots=Ranks==4?8:6;
    const int column=threadIdx.x;const unsigned phase=*epoch;
    if(column<columns){
        const float value=values[column];const int index=indices[column]+Rank*rows;
        const Word own=(static_cast<Word>(__float_as_uint(value))<<32)|static_cast<unsigned>(index);
#pragma unroll
        for(int peer=0;peer<Ranks;++peer)if(peer!=Rank)
            publish(boxes.rank[peer]+(phase*Ranks+Rank)*packet_slots+column,own);
        Word incoming[Ranks];incoming[Rank]=own;
#pragma unroll
        for(int peer=0;peer<Ranks;++peer)if(peer!=Rank){
            const auto* address=boxes.rank[Rank]+(phase*Ranks+peer)*packet_slots+column;
            Word word;
            do{word=read(address);}while(word==~0ULL);
            incoming[peer]=word;
        }
        float best=__uint_as_float(static_cast<unsigned>(incoming[0]>>32));
        int winner=static_cast<int>(incoming[0]);
#pragma unroll
        for(int peer=1;peer<Ranks;++peer){
            const float candidate=__uint_as_float(static_cast<unsigned>(incoming[peer]>>32));
            const int id=static_cast<int>(incoming[peer]);
            if(argmax_better(candidate,id,best,winner)){best=candidate;winner=id;}
        }
        output[column]=map?map[winner]:winner;
#pragma unroll
        for(int peer=0;peer<Ranks;++peer)if(peer!=Rank)
            publish(boxes.rank[Rank]+(phase*Ranks+peer)*packet_slots+column,empty_packet);
    }
    __syncthreads();
    if(column==0)*epoch=phase^1U;
}

struct TopTwo {
    unsigned first;
    unsigned second;
};

__device__ __forceinline__ TopTwo merge_top_two(TopTwo a, TopTwo b) {
    return a.first >= b.first ? TopTwo{a.first, max(a.second, b.first)}
                              : TopTwo{b.first, max(b.second, a.first)};
}

__device__ __forceinline__ TopTwo warp_top_two(TopTwo pair, int lane) {
    for (int offset = 16; offset > 0; offset /= 2) {
        const TopTwo other{__shfl_down_sync(full_warp, pair.first, offset),
                           __shfl_down_sync(full_warp, pair.second, offset)};
        if (lane + offset < 32) pair = merge_top_two(pair, other);
    }
    return pair;
}

// Positive integer keys order BF16 scores, followed by lower local row.
// Canonicalize signed zero for comparison and leave all NaNs unranked.
__device__ __forceinline__ unsigned ordered_bf16(unsigned bits) {
    if ((bits & 0x7fffU) > 0x7f80U) return 0;
    if ((bits & 0x7fffU) == 0) bits = 0;
    return ((bits & 0x8000U) ? ~bits : (bits ^ 0x8000U)) & row_mask;
}

__device__ __forceinline__ unsigned bf16_bits(unsigned ordered) {
    return ((ordered & 0x8000U) ? (ordered ^ 0x8000U) : ~ordered) & row_mask;
}

__device__ __forceinline__ Word pack_score(unsigned key, const int* map, bool first) {
    if (key == 0) {
        // argmax_with_value emits INT_MAX with -inf for an all-NaN shard.
        // Its remap leaves the sentinel unchanged. An absent runner is empty.
        return first ? (static_cast<Word>(0xff80U) << 32) | 0x80000000U : 0;
    }
    const unsigned row = row_mask - (key & row_mask);
    return (static_cast<Word>(bf16_bits(key >> 16)) << 32) |
           (static_cast<unsigned>(map[row]) + 1U);
}

__device__ __forceinline__ float unpack_score(Word choice) {
    const auto ordered = static_cast<unsigned>(choice >> 33);
    return ordered ? __uint_as_float(bf16_bits(ordered) << 16) : -CUDART_INF_F;
}

__device__ __forceinline__ void finish_proposal_top_two(TopTwo local, const int* map,
    int rank, Mailboxes boxes, unsigned* epoch, int* output, float margin_threshold,
    Mtp4WidthPublication publication) {
    constexpr int candidates = rank_count * 2;
    const int lane = threadIdx.x & 31;
    const unsigned phase = *epoch;
    const Word first = __shfl_sync(full_warp, lane == 0 ? pack_score(local.first, map, true) : 0, 0);
    const Word second = __shfl_sync(full_warp, lane == 0 ? pack_score(local.second, map, false) : 0, 0);
    const Word own = (lane & 1) ? second : first;
    if (lane < candidates && lane / 2 != rank)
        publish(packet_slot(boxes, lane / 2, phase, rank, lane % 2), own);

    Word incoming = 0;
    if (lane < candidates) {
        if (lane / 2 == rank) {
            incoming = own;
        } else {
            auto* address = packet_slot(boxes, rank, phase, lane / 2, lane % 2);
            do { incoming = read(address); } while (incoming == empty_packet);
            publish(address, empty_packet);
        }
    }

    const unsigned id = static_cast<unsigned>(incoming);
    const auto bits = static_cast<unsigned>(incoming >> 32);
    // A tied runner cannot replace a shard's own lower-row winner after
    // remapping. The added bit keeps all first choices ahead at equal score.
    const auto score_order = (ordered_bf16(bits) << 1) | static_cast<unsigned>((lane & 1) == 0);
    const Word choice = id ? (static_cast<Word>(score_order) << 32) |
                             (0xffffffffU - id) : 0;
    Word winner = 0;
    Word runner_up = 0;
    for (int slot = 0; slot < candidates; ++slot) {
        const Word candidate = __shfl_sync(full_warp, choice, slot);
        if (lane == 0) {
            if (candidate > winner) {
                runner_up = winner;
                winner = candidate;
            } else if (candidate > runner_up) {
                runner_up = candidate;
            }
        }
    }
    if (lane == 0) {
        *output = static_cast<int>(0xffffffffU - static_cast<unsigned>(winner) - 1U);
        if (publication.mapped_word) {
            const float margin = unpack_score(winner) - unpack_score(runner_up);
            const unsigned round = *publication.device_epoch + 1U;
            *publication.device_epoch = round;
            const bool selects_five = !isfinite(margin) || margin > margin_threshold;
            const unsigned word = (round << 1U) | static_cast<unsigned>(selects_five);
            asm volatile("st.release.sys.global.u32 [%0], %1;" ::
                "l"(publication.mapped_word), "r"(word) : "memory");
        }
    }
    __syncwarp();
    if (lane == 0) *epoch = phase ^ 1U;
}

constexpr int proposal_threads = 256;
__global__ __launch_bounds__(proposal_threads) void proposal_top_two(
    const std::uint16_t* logits, const int* map, int rows, int rank, Mailboxes boxes,
    unsigned* epoch, int* output, float margin_threshold, Mtp4WidthPublication publication) {
    constexpr int warps = proposal_threads / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    TopTwo local{};
    for (unsigned row = threadIdx.x; row < static_cast<unsigned>(rows); row += proposal_threads) {
        const unsigned score = ordered_bf16(logits[row]);
        const unsigned key = score ? (score << 16) | (row_mask - row) : 0;
        local = merge_top_two(local, {key, 0});
    }
    local = warp_top_two(local, lane);
    __shared__ TopTwo partial[warps];
    if (lane == 0) partial[warp] = local;
    __syncthreads();
    if (warp != 0) return;
    local = warp_top_two(lane < warps ? partial[lane] : TopTwo{}, lane);

    finish_proposal_top_two(local,map,rank,boxes,epoch,output,margin_threshold,publication);
}

__device__ __forceinline__ void finish_proposal_top_one(unsigned local, const int* map,
    int rank, Mailboxes boxes, unsigned* epoch, int* output) {
    const int lane=threadIdx.x&31;
    const unsigned phase=*epoch;
    const Word own=__shfl_sync(full_warp,lane==0 ? pack_score(local,map,true) : 0,0);
    if (lane < rank_count && lane!=rank) publish(packet_slot(boxes,lane,phase,rank,0),own);
    Word remote=own;
    if (lane < rank_count && lane!=rank) {
        auto* address=packet_slot(boxes,rank,phase,lane,0);
        do { remote=read(address); } while(remote==empty_packet);
        publish(address,empty_packet);
    }
    const unsigned token=static_cast<unsigned>(remote);
    const auto order=ordered_bf16(static_cast<unsigned>(remote>>32));
    const Word candidate=lane<rank_count ? (static_cast<Word>(order)<<32)|(0xffffffffU-token) : 0;
    const Word peer_two=__shfl_down_sync(full_warp,candidate,2);
    const Word pair=max(candidate,peer_two);
    const Word peer_one=__shfl_down_sync(full_warp,pair,1);
    if (lane==0) *output=static_cast<int>(0xffffffffU-static_cast<unsigned>(max(pair,peer_one))-1U);
    __syncwarp();
    if (lane==0) *epoch=phase^1U;
}

template<bool Width>
__global__ __launch_bounds__(proposal_threads) void rerank_proposal_packet(
    std::uint16_t* logits, const int* map, int rows, detail::CausalRerankInput input,
    int rank, Mailboxes boxes, unsigned* epoch, int* output, float margin, Mtp4WidthPublication publication) {
    __shared__ int tokens[detail::causal_hash_slots];
    __shared__ unsigned weights[detail::causal_hash_slots];
    __shared__ detail::WeightedMatch matches[detail::maximum_compact_matches];
    __shared__ unsigned count;
    __shared__ int suffix[detail::causal_suffix_limit];
    const int lane=threadIdx.x&31;
    const int warp=threadIdx.x/32;
    detail::score_causal_proposals<true>(input,rows,logits,matches,&count,suffix,tokens,weights);
    __syncthreads();
    TopTwo local{};
    for(unsigned row=threadIdx.x;row<static_cast<unsigned>(rows);row+=proposal_threads){
        const unsigned score=ordered_bf16(logits[row]);
        const unsigned key=score ? (score<<16)|(row_mask-row) : 0;
        if constexpr (Width) local=merge_top_two(local,{key,0});
        else local.first=max(local.first,key);
    }
    if constexpr (Width) {
        local=warp_top_two(local,lane);
    } else {
        for(int offset=16;offset>0;offset/=2)
            local.first=max(local.first,__shfl_down_sync(full_warp,local.first,offset));
    }
    __shared__ TopTwo partial[proposal_threads/32];
    if(lane==0)partial[warp]=local;
    __syncthreads();
    if(warp!=0)return;
    local=lane<proposal_threads/32 ? partial[lane] : TopTwo{};
    if constexpr(Width) {
        local=warp_top_two(local,lane);
        finish_proposal_top_two(local,map,rank,boxes,epoch,output,margin,publication);
    } else {
        for(int offset=16;offset>0;offset/=2)
            local.first=max(local.first,__shfl_down_sync(full_warp,local.first,offset));
        finish_proposal_top_one(local.first,map,rank,boxes,epoch,output);
    }
}

bool shape(const Tensor& t,DType dtype,int a,int b=1,int c=1){
    return t.data && t.dtype==dtype && t.is_contiguous() && t.ne[0]==a && t.ne[1]==b && t.ne[2]==c && t.ne[3]==1;
}
}
template<int Ranks>
static void argmax_packet(std::span<const Tensor> values,std::span<const Tensor> indices,
    std::span<const Tensor> output,std::span<const Tensor> mailboxes,std::span<const Tensor> epochs,
    int rows,const ExecutionContext& execution,const PeerEvents& qualified,const int* map){
    if(execution.device_count!=Ranks || qualified.ranks()!=Ranks ||
       !qualified.direct_peer_access() || !qualified.packet_storage(0) ||
       values.size()!=Ranks || indices.size()!=Ranks || output.size()!=Ranks ||
       mailboxes.size()!=Ranks || epochs.size()!=Ranks || rows<0 || (rows==0 && map))
        throw std::invalid_argument("argmax packet requires a matching qualified SM70 stream domain");
    constexpr int packet_slots=Ranks==4?8:6;
    const int count=output[0].ne[0];Mailboxes boxes{};
    for(int r=0;r<Ranks;++r){
        if(count<1 || count>packet_slots || !shape(values[r],DType::FP32,1,count) || !shape(indices[r],DType::I32,1,count) ||
           !shape(output[r],DType::I32,count) || !shape(mailboxes[r],DType::I64,packet_slots,Ranks,2) || !shape(epochs[r],DType::I32,1))
            throw std::invalid_argument("argmax packet requires exact local shapes and distinct caller-owned channels");
        boxes.rank[r]=static_cast<Word*>(mailboxes[r].data);
    }
    int previous=0;CUDA_CHECK(cudaGetDevice(&previous));
    const auto issue=[&]<int Rank>(){
        CUDA_CHECK(cudaSetDevice(execution.dev[Rank]->device));
        packet<Rank,Ranks><<<1,32,0,execution.dev[Rank]->stream>>>(static_cast<const float*>(values[Rank].data),
            static_cast<const int*>(indices[Rank].data),static_cast<int*>(output[Rank].data),boxes,
            static_cast<unsigned*>(epochs[Rank].data),count,rows,map);
        CUDA_CHECK(cudaGetLastError());
    };
    try{
        issue.template operator()<0>();issue.template operator()<1>();
        if constexpr(Ranks==4){issue.template operator()<2>();issue.template operator()<3>();}
    }
    catch(...){(void)cudaSetDevice(previous);throw;}
    CUDA_CHECK(cudaSetDevice(previous));
}

void argmax_packet_tp2(std::span<const Tensor> values,std::span<const Tensor> indices,
    std::span<const Tensor> output,std::span<const Tensor> mailboxes,std::span<const Tensor> epochs,
    int rows,const ExecutionContext& execution,const PeerEvents& qualified,const int* map){
    argmax_packet<2>(values,indices,output,mailboxes,epochs,rows,execution,qualified,map);
}

void argmax_packet_tp4(std::span<const Tensor> values,std::span<const Tensor> indices,
    std::span<const Tensor> output,std::span<const Tensor> mailboxes,std::span<const Tensor> epochs,
    int rows,const ExecutionContext& execution,const PeerEvents& qualified,const int* map){
    argmax_packet<4>(values,indices,output,mailboxes,epochs,rows,execution,qualified,map);
}

void mtp4_proposal_width_tp4(std::span<const Tensor> logits, const Tensor& mapped,
    std::span<const Tensor> output, std::span<const Tensor> mailboxes,
    std::span<const Tensor> epochs, float margin_threshold, Mtp4WidthPublication publication,
    const ExecutionContext& execution, const PeerEvents& qualified) {
    if (execution.device_count != rank_count || qualified.ranks() != rank_count ||
        !qualified.direct_peer_access() || !qualified.packet_storage(0) ||
        logits.size() != rank_count || output.size() != rank_count ||
        mailboxes.size() != rank_count || epochs.size() != rank_count)
        throw std::invalid_argument("MTP4 width publication requires a qualified four-rank SM70 stream domain");
    if (!publication.device_epoch || !publication.mapped_word ||
        reinterpret_cast<std::uintptr_t>(publication.device_epoch) % alignof(unsigned) ||
        reinterpret_cast<std::uintptr_t>(publication.mapped_word) % alignof(unsigned) ||
        !std::isfinite(margin_threshold) || margin_threshold < 0.F)
        throw std::invalid_argument("MTP4 width publication requires aligned words and a finite nonnegative threshold");

    const int rows = logits[0].ne[0];
    if (rows < 1 || static_cast<unsigned>(rows) > row_mask + 1 ||
        !shape(mapped, DType::I32, mapped.ne[0]) || mapped.ne[0] < rank_count * rows)
        throw std::invalid_argument("MTP4 width publication requires a contiguous map covering four logit shards");
    Mailboxes boxes{};
    for (int rank = 0; rank < rank_count; ++rank) {
        if (!shape(logits[rank], DType::BF16, rows) || !shape(output[rank], DType::I32, 1) ||
            !shape(mailboxes[rank], DType::I64, slots_per_rank, rank_count, 2) ||
            !shape(epochs[rank], DType::I32, 1))
            throw std::invalid_argument("MTP4 width publication requires exact logit, winner and mailbox shapes");
        boxes.rank[rank] = static_cast<Word*>(mailboxes[rank].data);
    }

    int previous = 0;
    CUDA_CHECK(cudaGetDevice(&previous));
    try {
        for (int rank = 0; rank < rank_count; ++rank) {
            const auto& device = *execution.dev[rank];
            CUDA_CHECK(cudaSetDevice(device.device));
            proposal_top_two<<<1,proposal_threads,0,device.stream>>>(
                static_cast<const std::uint16_t*>(logits[rank].data),
                static_cast<const int*>(mapped.data) + rank * rows, rows, rank, boxes,
                static_cast<unsigned*>(epochs[rank].data), static_cast<int*>(output[rank].data),
                margin_threshold, rank == 0 ? publication : Mtp4WidthPublication{});
            CUDA_CHECK(cudaGetLastError());
        }
    } catch (...) {
        (void)cudaSetDevice(previous);
        throw;
    }
    CUDA_CHECK(cudaSetDevice(previous));
}
void fused_rerank_proposal_tp4(std::span<const Tensor> logits, const Tensor& mapped,
    std::span<const ProposalRerankShard> rerank, float strength,
    std::span<const Tensor> output, std::span<const Tensor> mailboxes,
    std::span<const Tensor> epochs, float margin_threshold, Mtp4WidthPublication publication,
    const ExecutionContext& execution, const PeerEvents& qualified) {
    if (execution.device_count!=rank_count || qualified.ranks()!=rank_count ||
        !qualified.direct_peer_access() || !qualified.packet_storage(0) ||
        logits.size()!=rank_count || output.size()!=rank_count || rerank.size()!=rank_count ||
        mailboxes.size()!=rank_count || epochs.size()!=rank_count)
        throw std::invalid_argument("fused proposal requires four qualified peer ranks");
    if (!std::isfinite(strength) || strength<0.F || !std::isfinite(margin_threshold) ||
        margin_threshold<0.F || bool(publication.mapped_word)!=bool(publication.device_epoch) ||
        reinterpret_cast<std::uintptr_t>(publication.device_epoch) % alignof(unsigned) ||
        reinterpret_cast<std::uintptr_t>(publication.mapped_word) % alignof(unsigned))
        throw std::invalid_argument("invalid fused proposal strength or width publication");
    const int rows=logits[0].ne[0];
    if (rows<1 || static_cast<unsigned>(rows)>row_mask+1 ||
        !shape(mapped,DType::I32,mapped.ne[0]) || mapped.ne[0]<rank_count*rows)
        throw std::invalid_argument("fused proposal map must cover four shards");
    Mailboxes boxes{};
    for(int rank=0;rank<rank_count;++rank){
        const auto& in=rerank[rank];
        if(!shape(logits[rank],DType::BF16,rows) || !shape(output[rank],DType::I32,1) ||
           !shape(mailboxes[rank],DType::I64,slots_per_rank,rank_count,2) ||
           !shape(epochs[rank],DType::I32,1) || !shape(in.frontier,DType::I32,1) ||
           !shape(in.query,DType::I32,in.query.ne[0]) || in.query.ne[0]<1 || in.query.ne[0]>detail::causal_suffix_limit ||
           !shape(in.history,DType::I32,in.history.ne[0]) || in.history.ne[0]<1 ||
           in.history.ne[0]>kCausalProposalMaxHistory ||
           !shape(in.frequency,DType::I32,in.frequency.ne[0]) || in.frequency.ne[0]<1 ||
           (in.valid_rows.data && !shape(in.valid_rows,DType::I32,1)) ||
           (in.local_map.data && !shape(in.local_map,DType::I32,rows)))
            throw std::invalid_argument("invalid fused proposal shard shape");
        boxes.rank[rank]=static_cast<Word*>(mailboxes[rank].data);
    }
    int previous=0;
    CUDA_CHECK(cudaGetDevice(&previous));
    try {
        for(int rank=0;rank<rank_count;++rank){
            const auto& device=*execution.dev[rank];
            CUDA_CHECK(cudaSetDevice(device.device));
            const auto& in=rerank[rank];
            const auto* map=static_cast<const int*>(mapped.data)+rank*rows;
            const detail::CausalRerankInput input{static_cast<const int*>(in.history.data),
                static_cast<const unsigned*>(in.frequency.data),static_cast<const int*>(in.frontier.data),
                static_cast<const int*>(in.query.data),static_cast<const int*>(in.valid_rows.data),
                in.local_map.data ? static_cast<const int*>(in.local_map.data) : map,
                int(in.history.ne[0]),int(in.query.ne[0]),strength};
            const auto launch=[&]<bool Width>(){
                rerank_proposal_packet<Width><<<1,proposal_threads,0,device.stream>>>(
                    static_cast<std::uint16_t*>(logits[rank].data),map,rows,input,rank,boxes,
                    static_cast<unsigned*>(epochs[rank].data),static_cast<int*>(output[rank].data),
                    margin_threshold,rank==0 ? publication : Mtp4WidthPublication{});
            };
            if(publication.mapped_word)launch.template operator()<true>();
            else launch.template operator()<false>();
            CUDA_CHECK(cudaGetLastError());
        }
    } catch(...) {
        (void)cudaSetDevice(previous);
        throw;
    }
    CUDA_CHECK(cudaSetDevice(previous));
}

}
