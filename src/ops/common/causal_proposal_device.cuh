#pragma once

#include "ninfer/ops/causal_proposal.h"

#include <cuda_bf16.h>

namespace ninfer::ops::detail {

inline constexpr int causal_rerank_threads = 256;
inline constexpr int causal_suffix_limit = 8;
inline constexpr int causal_hash_slots = 4096;
static_assert(causal_hash_slots >= kCausalProposalMaxHistory);

struct WeightedMatch {
    int token;
    unsigned weight;
};
constexpr int maximum_compact_matches=64;

__device__ inline void apply_boost(int token,unsigned weight,const unsigned* frequency,int anchor,
    const int* row_ids,int rows,float strength,std::uint16_t* scores) {
    int low=0,high=rows;
    while(low<high){
        const int middle=low+(high-low)/2;
        if(row_ids[middle]<token)low=middle+1;
        else high=middle;
    }
    if(low==rows || row_ids[low]!=token)return;
    const float raw=__bfloat162float(__ushort_as_bfloat16(scores[low]));
    if(!isfinite(raw))return;
    const float count=static_cast<float>(frequency[token]+static_cast<unsigned>(token==anchor));
    const float boost=strength*log1pf(static_cast<float>(weight)/sqrtf(1.F+count));
    scores[low]=__bfloat16_as_ushort(__float2bfloat16_rn(raw+boost));
}

__device__ inline bool compact_matches(const int* history,const unsigned* frequency,int start,int anchor,
    const int* suffix,int suffix_size,const int* row_ids,int rows,float strength,std::uint16_t* scores,
    WeightedMatch* matches,unsigned* count) {
    const int lane=threadIdx.x&31;
    // Every lane reaches the ballot even when the last run is partial.
    for(int base=2;base<=start;base+=causal_rerank_threads){
        const int position=base+static_cast<int>(threadIdx.x);
        const bool found=position<=start && history[position-1]==suffix[0] &&
            history[position-2]==suffix[1];
        const unsigned mask=__ballot_sync(0xffffffffU,found);
        if(!mask)continue;
        unsigned first;
        if(lane==0)first=atomicAdd(count,__popc(mask));
        first=__shfl_sync(0xffffffffU,first,0);
        const unsigned index=first+__popc(mask&((1U<<lane)-1));
        if(found && index<maximum_compact_matches){
            int length=2;
            while(length<suffix_size && length<position && history[position-length-1]==suffix[length])
                ++length;
            matches[index]={position==start?anchor:history[position],(1U<<(length-1))-1U};
        }
    }
    __syncthreads();
    const unsigned size=*count;
    if(size>maximum_compact_matches)return false;
    const unsigned index=threadIdx.x;
    if(index>=size)return true;
    const int token=matches[index].token;
    for(unsigned other=0;other<index;++other)
        if(matches[other].token==token)return true;
    unsigned weight=matches[index].weight;
    for(unsigned other=index+1;other<size;++other)
        if(matches[other].token==token)weight+=matches[other].weight;
    apply_boost(token,weight,frequency,anchor,row_ids,rows,strength,scores);
    return true;
}

struct CausalRerankInput {
    const int* history;
    const unsigned* frequency;
    const int* frontier;
    const int* query;
    const int* valid_rows;
    const int* row_ids;
    int capacity;
    int query_size;
    float strength;
};

template<bool Compact>
__device__ __forceinline__ void score_causal_proposals(CausalRerankInput input, int row_capacity, std::uint16_t* scores,
    WeightedMatch* matches, unsigned* count, int* suffix, int* tokens, unsigned* weights) {
    const int start = *input.frontier;
    const int rows = input.valid_rows ? min(*input.valid_rows,row_capacity) : row_capacity;
    if (start < 2 || start >= input.capacity || rows <= 0) return;
    const int suffix_size = min(causal_suffix_limit,start+input.query_size);
    if constexpr (Compact) {
        if (threadIdx.x == 0) *count=0;
    } else {
        for(int slot=threadIdx.x;slot<causal_hash_slots;slot+=causal_rerank_threads){
            tokens[slot]=-1;
            weights[slot]=0;
        }
    }
    if(threadIdx.x<suffix_size){
        const int offset = input.query_size-1-static_cast<int>(threadIdx.x);
        suffix[threadIdx.x] = offset>=0 ? input.query[offset] : input.history[start+offset];
    }
    __syncthreads();
    if constexpr (Compact) {
        if (compact_matches(input.history, input.frequency, start, input.query[0], suffix,
            suffix_size, input.row_ids, rows, input.strength, scores, matches, count)) return;
        for(int slot=threadIdx.x;slot<causal_hash_slots;slot+=causal_rerank_threads){
            tokens[slot]=-1;
            weights[slot]=0;
        }
        __syncthreads();
    }

    for(int position=2+static_cast<int>(threadIdx.x);position<=start;position+=causal_rerank_threads){
        if(input.history[position-1]!=suffix[0] || input.history[position-2]!=suffix[1]) continue;
        int length=2;
        while(length<suffix_size && length<position && input.history[position-length-1]==suffix[length])
            ++length;
        const int token=position==start ? input.query[0] : input.history[position];
        unsigned slot=(static_cast<unsigned>(token)*0x9e3779b9U)&(causal_hash_slots-1);
        for(;;){
            const int found=atomicCAS(tokens+slot,-1,token);
            if(found==-1 || found==token) break;
            slot=(slot+1)&(causal_hash_slots-1);
        }
        atomicAdd(weights+slot,(1U<<(length-1))-1U);
    }
    __syncthreads();
    for(int slot=threadIdx.x;slot<causal_hash_slots;slot+=causal_rerank_threads)
        if(tokens[slot]>=0)
            apply_boost(tokens[slot],weights[slot],input.frequency,input.query[0],
                input.row_ids,rows,input.strength,scores);
}

} // namespace ninfer::ops::detail
