#pragma once

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::long_page4 {

inline constexpr int threads=256, top=kGqaSelectedCompleteGroups, tile=1024, bins=256, staged=4096;
inline constexpr int query_group=8, splits=17, group_bits=18;
inline constexpr int plan_slots=query_group*(top+3), plan_header=splits+2;
inline constexpr int plan_stride=plan_slots+plan_header;

struct TileHistogram {
    unsigned minimum, maximum;
    unsigned short coarse[bins];
};

struct Range {
    unsigned minimum, maximum;
};
struct JoinRange {
    __device__ Range operator()(Range a, Range b) const {
        return {min(a.minimum,b.minimum),max(a.maximum,b.maximum)};
    }
};

__device__ unsigned word(float score) {
    return score==0.F?0U:__float_as_uint(score);
}

__device__ void bump(unsigned* histogram,int digit) {
    const unsigned peers=__match_any_sync(0xffffffffU,digit);
    const int lane=threadIdx.x&31;
    if(digit<bins && lane==__ffs(peers)-1)atomicAdd(histogram+digit,__popc(peers));
}

constexpr int sample_count=1024,pivot_capacity=2048,pivot_target=800;


// The sample estimates a threshold only. Include all score ties in
// compaction and resolve them with the complete score/ID keys below.
template<int Samples>
__global__ void sample_pivot(const float* scores,const int* positions,int groups,
                             unsigned long long* pivots,int* counts) {
    constexpr int items=Samples/threads;
    using Sort=cub::BlockRadixSort<unsigned,threads,items>;
    __shared__ typename Sort::TempStorage storage;
    const int row=blockIdx.x,tid=threadIdx.x;
    const int complete=min(groups,(positions[row]+1)/4);
    if(tid==0)counts[row]=0;
    if(complete<=top)return;
    const int samples=min(Samples,complete);
    const int chosen=min(samples-1,(samples*pivot_target+complete-1)/complete-1);
    const auto* source=scores+static_cast<std::int64_t>(row)*groups;
    unsigned keys[items];
#pragma unroll
    for(int i=0;i<items;++i) {
        const int sample=tid*items+i;
        const int group=sample*complete/samples;
        keys[i]=sample<samples?word(source[group]):0U;
    }
    Sort(storage).SortDescending(keys,0,31);
    if(tid==chosen/items)pivots[row]=static_cast<unsigned long long>(keys[chosen%items])<<group_bits;
}

template<int Items>
__device__ void pivot_sort(const unsigned long long* input,int count,int* output) {
    constexpr int items=Items;
    using KeySort=cub::BlockRadixSort<unsigned long long,threads,items>;
    using IdSort=cub::BlockRadixSort<unsigned,threads,top/threads>;
    __shared__ union {
        typename KeySort::TempStorage keys;
        typename IdSort::TempStorage ids;
        unsigned chosen_ids[top];
    } sort;
    const int tid=threadIdx.x;
    unsigned long long keys[items];
#pragma unroll
    for(int i=0;i<items;++i) {
        const int at=tid*items+i;
        keys[i]=at<count?input[at]:0ULL;
    }
    KeySort(sort.keys).SortDescending(keys,0,31+group_bits);
    __syncthreads();
#pragma unroll
    for(int i=0;i<items;++i){
        const int at=tid*items+i;
        if(at<top)sort.chosen_ids[at]=((1U<<group_bits)-1)^
            (static_cast<unsigned>(keys[i])&((1U<<group_bits)-1));
    }
    __syncthreads();
    unsigned ids[top/threads];
#pragma unroll
    for(int i=0;i<top/threads;++i)ids[i]=sort.chosen_ids[tid*(top/threads)+i];
    __syncthreads();
    IdSort(sort.ids).Sort(ids,0,group_bits);
#pragma unroll
    for(int i=0;i<top/threads;++i)output[tid*(top/threads)+i]=ids[i];
}
template<bool Pivot>
__global__ void coarse_histogram(const float* scores,const int* positions,int groups,
                                 TileHistogram* output,const unsigned long long* pivots,
                                 int* counts,unsigned long long* compacted) {
    using Reduce=cub::BlockReduce<Range,threads>;
    using Scan=cub::BlockScan<int,threads>;
    __shared__ union {
        typename Reduce::TempStorage reduction;
        typename Scan::TempStorage scan;
    } scratch;
    __shared__ int compact_base;
    __shared__ unsigned hist[bins];
    const int tid=threadIdx.x, row=blockIdx.y;
    const int begin=blockIdx.x*tile, complete=min(groups,(positions[row]+1)/4);
    if(begin>=complete || complete<=top)return;
    const auto* input=scores+static_cast<std::int64_t>(row)*groups;
    hist[tid]=0;
    __syncthreads();
    Range extrema{~0U,0};
    const auto pivot=Pivot?pivots[row]:0ULL;
    unsigned long long keys[tile/threads];
    int qualifies[tile/threads], offsets[tile/threads];
#pragma unroll
    for(int i=0;i<tile/threads;++i) {
        const int group=begin+i*threads+tid;
        unsigned score=0;
        if(group<complete) {
            score=word(input[group]);
            extrema.minimum=min(extrema.minimum,score);
            extrema.maximum=max(extrema.maximum,score);
        }
        bump(hist,group<complete?int(score>>24):bins);
        if constexpr(Pivot){
            keys[i]=(static_cast<unsigned long long>(score)<<group_bits) |
                ((1U<<group_bits)-1-static_cast<unsigned>(group));
            qualifies[i]=group<complete && keys[i]>=pivot;
        }
    }
    const auto combined=Reduce(scratch.reduction).Reduce(extrema,JoinRange{});
    __syncthreads();
    auto& out=output[row*gridDim.x+blockIdx.x];
    if(tid==0) {
        out.minimum=combined.minimum;
        out.maximum=combined.maximum;
    }
    out.coarse[tid]=static_cast<unsigned short>(hist[tid]);
    if constexpr(Pivot){
        __syncthreads();
        int reserved=0;
        Scan(scratch.scan).ExclusiveSum(qualifies,offsets,reserved);
        if(tid==0)compact_base=reserved?atomicAdd(counts+row,reserved):0;
        __syncthreads();
        auto* destination=compacted+row*pivot_capacity;
    #pragma unroll
        for(int i=0;i<tile/threads;++i) {
            const int slot=compact_base+offsets[i];
            if(qualifies[i] && slot<pivot_capacity)destination[slot]=keys[i];
        }
    }
}

template<bool Pivot>
__device__ __forceinline__ void select_row(const float* scores,const int* positions,int groups,
                                 const TileHistogram* histograms,int tiles,int* quads,
                                 const int* counts,const unsigned long long* compacted) {
    using Scan=cub::BlockScan<unsigned long long,threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ unsigned hist[bins], candidates[staged];
    __shared__ unsigned current_prefix, count_in_prefix, equal_goal;
    __shared__ int staged_count;
    const int tid=threadIdx.x,row=blockIdx.x;
    const int complete=min(groups,(positions[row]+1)/4);
    auto* output=quads+row*top;
    if(complete<=top){
        // The TP4 row gather moves the full record, including short-prefix padding.
        for(int group=tid;group<top;group+=threads)output[group]=group<complete?group:0;
        return;
    }
    const auto* input=scores+static_cast<std::int64_t>(row)*groups;
    if constexpr(Pivot){
        const int selected=counts[row];
        if(selected>=top && selected<=pivot_capacity){
            if(selected<=1024)pivot_sort<4>(compacted+row*pivot_capacity,selected,output);
            else pivot_sort<8>(compacted+row*pivot_capacity,selected,output);
            return;
        }
    }
    const auto* hist_row=histograms+row*tiles;
    const int valid_tiles=(complete+tile-1)/tile;
    if(tid==0) {
        Range total{~0U,0};
        for(int id=0;id<valid_tiles;++id) {
            total.minimum=min(total.minimum,hist_row[id].minimum);
            total.maximum=max(total.maximum,hist_row[id].maximum);
        }
        count_in_prefix=total.minimum==total.maximum?0U:static_cast<unsigned>(complete);
        equal_goal=top;
        current_prefix=0;
        staged_count=0;
    }
    __syncthreads();
    if(!count_in_prefix) {
        for(int group=tid;group<top;group+=threads)output[group]=group;
        return;
    }

    unsigned count=0;
    for(int id=0;id<valid_tiles;++id)count+=hist_row[id].coarse[tid];
    hist[tid]=count;
    __syncthreads();

    if(tid==0) {
        int digit=bins-1;
        unsigned higher=0;
        while(higher+hist[digit]<top)higher+=hist[digit--];
        equal_goal=top-higher;
        current_prefix=static_cast<unsigned>(digit)<<24;
        count_in_prefix=hist[digit];
    }
    __syncthreads();

    // Compact one coarse bin into shared memory when its full count fits.
    // Large valid plateaus exercise the same exact radix passes from global memory.
    const bool compact=count_in_prefix<=staged;
    if(compact) {
        const int lane=tid&31;
        for(int first=0;first<complete;first+=threads) {
            const int group=first+tid;
            const unsigned score=group<complete?word(input[group]):0;
            const bool eligible=group<complete && (score&0xff000000U)==current_prefix;
            const unsigned active=__ballot_sync(0xffffffffU,eligible);
            int before=0;
            if(lane==0 && active)before=atomicAdd(&staged_count,__popc(active));
            before=__shfl_sync(0xffffffffU,before,0);
            if(eligible) candidates[before+__popc(active&((1U<<lane)-1))]=score;
        }
    }
    __syncthreads();

    for(int shift=16;shift>=0;shift-=8) {
        hist[tid]=0;
        __syncthreads();
        const unsigned prefix=current_prefix;
        const unsigned mask=~0U<<(shift+8);
        const int size=compact?staged_count:complete;
        for(int first=0;first<size;first+=threads) {
            const int i=first+tid;
            const unsigned score=i<size?(compact?candidates[i]:word(input[i])):0;
            bump(hist,i<size && (score&mask)==prefix?int((score>>shift)&255U):bins);
        }
        __syncthreads();
        if(tid==0) {
            int digit=bins-1;
            unsigned higher=0;
            while(higher+hist[digit]<equal_goal)higher+=hist[digit--];
            equal_goal-=higher;
            current_prefix|=static_cast<unsigned>(digit)<<shift;
        }
        __syncthreads();
    }

    // The 64-bit scan packs disjoint counters for ties (high word) and winners
    // above the cutoff (low word). Neither counter can carry into the other.
    const unsigned threshold=current_prefix, take_ties=equal_goal;
    unsigned long long before_tiles=0;
    constexpr int items=tile/threads;
    for(int first=0;first<complete;first+=tile) {
        unsigned long long classification[items], before[items], total;
#pragma unroll
        for(int item=0;item<items;++item) {
            const int group=first+tid*items+item;
            const unsigned score=group<complete?word(input[group]):0;
            classification[item]=group>=complete?0:score>threshold?1ULL:
                score==threshold?1ULL<<32:0;
        }
        Scan(scan).ExclusiveSum(classification,before,total);
#pragma unroll
        for(int item=0;item<items;++item) {
            const auto prefix=before_tiles+before[item];
            const auto ties=static_cast<unsigned>(prefix>>32);
            const unsigned slot=static_cast<unsigned>(prefix)+min(ties,take_ties);
            if(classification[item]==1ULL || (classification[item] && ties<take_ties))
                output[slot]=first+tid*items+item;
        }
        before_tiles+=total;
        __syncthreads();
    }
}

template<bool Pivot>
__global__ void cutoff_and_quads(const float* scores,const int* positions,int groups,
                                 const TileHistogram* histograms,int tiles,int* quads,
                                 const int* counts,const unsigned long long* compacted) {
    select_row<Pivot>(scores,positions,groups,histograms,tiles,quads,counts,compacted);
}

// The source row list holds complete quad IDs, and the last incomplete quad
// comes from each query's logical position. Preserve Page4's exact split
// ownership and ascending order inside the split. No physical cache is read.
__global__ void plan_from_quads(const int* quads,const int* positions,int groups,
                                int tokens,unsigned long long* plan) {
    constexpr int items=17,capacity=threads*items,per_query=top+1;
    using Sort=cub::BlockRadixSort<unsigned long long,threads,items>;
    using Scan=cub::BlockScan<int,threads>;
    union Storage {
        typename Sort::TempStorage sort;
        unsigned long long sorted[capacity];
        typename Scan::TempStorage scan;
    };
    __shared__ Storage scratch;
    const int tid=threadIdx.x;
    const int first=blockIdx.x*query_group-(positions[0]&7);
    auto* result=plan+blockIdx.x*plan_stride;
    if(first>=tokens) {
        if(tid<plan_header)result[tid]=0;
        return;
    }
    unsigned long long keys[items];
#pragma unroll
    for(int i=0;i<items;++i) {
        const int index=tid*items+i;
        const int local=index/per_query,slot=index%per_query,token=first+local;
        keys[i]=~0ULL;
        if(local>=query_group || token<0 || token>=tokens)continue;
        const int position=positions[token]+1, complete=position/4;
        int quad=0;
        unsigned mask=0;
        if(slot<min(top,min(groups,complete))){
            quad=quads[token*top+slot];
            mask=15U;
        }else if(slot==top && (position&3)) {
            quad=complete;
            mask=(1U<<(position&3))-1U;
        }
        if(mask){
            const unsigned key=(static_cast<unsigned>(quad%splits)<<group_bits)|quad;
            keys[i]=(static_cast<unsigned long long>(key)<<32)|(mask<<(local*4));
        }
    }
    Sort(scratch.sort).Sort(keys,32,32+group_bits+5);
    __syncthreads();
#pragma unroll
    for(int i=0;i<items;++i)scratch.sorted[tid*items+i]=keys[i];
    __syncthreads();

    int count=0;
#pragma unroll
    for(int i=0;i<items;++i) {
        const int index=tid*items+i;
        const auto quad=static_cast<unsigned>(keys[i]>>32);
        if(quad==~0U || (index+1<capacity && (scratch.sorted[index+1]>>32)==quad))continue;
        unsigned mask=static_cast<unsigned>(keys[i]);
        for(int j=index-1;j>=0 && (scratch.sorted[j]>>32)==quad;--j)
            mask|=static_cast<unsigned>(scratch.sorted[j]);
        keys[count++]=(static_cast<unsigned long long>(quad)<<32)|mask;
    }
    __syncthreads();
    int base=0,total=0;
    Scan(scratch.scan).ExclusiveSum(count,base,total);
    if(tid<plan_header)result[tid]=0;
    for(int i=0;i<count;++i)result[plan_header+base+i]=keys[i];
    __syncthreads();
    for(int i=0;i<count;++i) {
        const int offset=base+i;
        const auto bucket=static_cast<unsigned>(keys[i]>>(32+group_bits));
        if(offset==0 || (result[plan_header+offset-1]>>(32+group_bits))!=bucket)
            result[1+bucket]=offset+1;
    }
    __syncthreads();
    if(tid==0) {
        result[0]=total;
        result[1+splits]=total;
        int next=total;
        for(int b=splits-1;b>=0;--b) {
            if(result[b+1])next=static_cast<int>(result[b+1])-1;
            result[b+1]=next;
        }
    }
}

template<bool SingleUnion, bool PerQuery = false>
__global__ void plan_from_one_row(const int* quads,const int* positions,int groups,
                                  unsigned long long* result) {
    if constexpr(PerQuery){
        quads+=blockIdx.x*top;positions+=blockIdx.x;result+=blockIdx.x*plan_stride;
    }
    __shared__ int selected[top+1], counts[splits];
    const int tid=threadIdx.x, lane=tid&31, warp=tid/32;
    const int position=positions[0]+1;
    const int complete=position/4, tail=position%4;
    const int ordinary=min(top,min(complete,groups));
    const int count=ordinary+(tail!=0);
    const int shift=SingleUnion ? 0 : (positions[0]&7)*4;
    for(int slot=tid;slot<count;slot+=threads)
        selected[slot]=slot<ordinary?quads[slot]:complete;
    __syncthreads();

    for(int bucket=warp;bucket<splits;bucket+=threads/32) {
        int active=0;
        for(int block=0;block<count;block+=32) {
            const int slot=block+lane;
            const bool belongs=slot<count && selected[slot]%splits==bucket;
            active+=__popc(__ballot_sync(0xffffffffU,belongs));
        }
        if(lane==0)counts[bucket]=active;
    }
    __syncthreads();
    if(tid==0) {
        int prefix=0;
        for(int bucket=0;bucket<splits;++bucket) {
            result[1+bucket]=prefix;
            prefix+=counts[bucket];
        }
        result[0]=prefix;
        result[1+splits]=prefix;
    }
    __syncthreads();
    for(int bucket=warp;bucket<splits;bucket+=threads/32) {
        int offset=result[1+bucket];
        for(int block=0;block<count;block+=32) {
            const int slot=block+lane;
            const int quad=slot<count?selected[slot]:-1;
            const bool belongs=quad>=0 && quad%splits==bucket;
            const auto active=__ballot_sync(0xffffffffU,belongs);
            if(belongs) {
                const unsigned key=(static_cast<unsigned>(bucket)<<group_bits)|quad;
                const unsigned mask=(slot<ordinary?15U:(1U<<tail)-1U)<<shift;
                const int index=offset+__popc(active&((1U<<lane)-1));
                result[plan_header+index]=(static_cast<unsigned long long>(key)<<32)|mask;
            }
            offset+=__popc(active);
        }
    }
}

template<int Items,bool SinglePlan>
__global__ void plan_from_narrow_quads(const int* quads,const int* positions,int groups,
                                       int tokens,unsigned long long* plan) {
    constexpr int capacity=threads*Items,per_query=top+1,row_bits=3;
    using Sort=cub::BlockRadixSort<unsigned,threads,Items>;
    using Scan=cub::BlockScan<int,threads>;
    union Storage {
        typename Sort::TempStorage sort;
        typename Scan::TempStorage scan;
        unsigned sorted[capacity];
    };
    __shared__ Storage scratch;
    __shared__ int complete[query_group], mask[query_group];
    const int tid=threadIdx.x;
    const int first=SinglePlan ? 0 : blockIdx.x*query_group-(positions[0]&(query_group-1));
    const int start=max(0,-first),end=min(query_group,tokens-first);
    auto* result=plan+blockIdx.x*plan_stride;
    if(start>=end) {
        if(tid<plan_header)result[tid]=0;
        return;
    }
    if(tid>=start && tid<end) {
        const int position=positions[first+tid]+1;
        complete[tid]=position/4;
        mask[tid]=(1U<<(position&3))-1U;
    }
    __syncthreads();

    unsigned keys[Items];
#pragma unroll
    for(int i=0;i<Items;++i) {
        const int index=tid*Items+i;
        const int local=start+index/per_query,slot=index%per_query;
        unsigned key=~0U;
        if(local<end) {
            const int ordinary=min(top,min(groups,complete[local]));
            const int quad=slot<ordinary?quads[(first+local)*top+slot]:complete[local];
            if(slot<ordinary || (slot==top && mask[local])) {
                const unsigned group=(static_cast<unsigned>(quad%splits)<<group_bits)|quad;
                key=(group<<row_bits)|local;
            }
        }
        keys[i]=key;
    }
    Sort(scratch.sort).Sort(keys,row_bits,row_bits+group_bits+5);
    __syncthreads();
#pragma unroll
    for(int i=0;i<Items;++i)scratch.sorted[tid*Items+i]=keys[i];
    __syncthreads();

    int count=0;
    unsigned masks[Items];
#pragma unroll
    for(int i=0;i<Items;++i) {
        const int at=tid*Items+i;
        const unsigned key=keys[i];
        if(key==~0U)continue;
        const unsigned group=key>>row_bits;
        if(at+1<capacity && (scratch.sorted[at+1]>>row_bits)==group)continue;
        const unsigned quad=group&((1U<<group_bits)-1);
        unsigned members=0;
        for(int in=at;in>=0;--in) {
            const unsigned sample=scratch.sorted[in];
            if((sample>>row_bits)!=group)break;
            const int local=sample&(query_group-1);
            const unsigned selected=quad==complete[local]?mask[local]:15U;
            members|=selected<<(local*4);
        }
        keys[count]=group;
        masks[count++]=members;
    }
    __syncthreads();
    int base=0,total=0;
    Scan(scratch.scan).ExclusiveSum(count,base,total);
    if(tid<plan_header)result[tid]=0;
    for(int i=0;i<count;++i)result[plan_header+base+i]=
        (static_cast<unsigned long long>(keys[i])<<32)|masks[i];
    __syncthreads();
    for(int i=0;i<count;++i) {
        const int offset=base+i;
        const unsigned bucket=keys[i]>>group_bits;
        if(offset==0 || (result[plan_header+offset-1]>>(32+group_bits))!=bucket)
            result[1+bucket]=offset+1;
    }
    __syncthreads();
    if(tid==0) {
        result[0]=result[1+splits]=total;
        int next=total;
        for(int bucket=splits-1;bucket>=0;--bucket) {
            if(result[1+bucket])next=static_cast<int>(result[1+bucket])-1;
            result[1+bucket]=next;
        }
    }
}

// In reuse order, the saved ascending shortlist comes first, followed
// by the chronological additions. H1's split association depends on it.
__global__ void plan_from_retained(const int* retained, const int* positions, int tokens,
                                   unsigned long long* plan) {
    const int frontier = retained[top];
    const int end = (positions[tokens - 1] + 4) / 4;
    const int retained_count = min(top, frontier);
    const int count = retained_count + end - frontier;
    if (frontier < 0 || frontier > (positions[0] + 1) / 4 || count > plan_slots) {
        if (threadIdx.x == 0) plan[0] = 0;
        return;
    }
    if (threadIdx.x == 0) plan[0] = count;
    for (int slot = threadIdx.x; slot < count; slot += blockDim.x) {
        const int group = slot < retained_count ? retained[slot] : frontier + slot - retained_count;
        unsigned mask = 0;
        for (int row = 0; row < tokens; ++row) {
            const int visible = max(0, min(4, positions[row] + 1 - group * 4));
            mask |= ((1U << visible) - 1U) << (row * 4);
        }
        plan[plan_header + slot] = (static_cast<unsigned long long>(group) << 32) | mask;
    }
}

__global__ void retain_first_row(const int* quads, const int* positions, int* retained) {
    const int frontier = (positions[0] + 1) / 4;
    const int count = min(top, frontier);
    for (int slot = threadIdx.x; slot < count; slot += blockDim.x) retained[slot] = quads[slot];
    if (threadIdx.x == 0) retained[top] = frontier;
}

// Per-query DF2 rows use a smaller pivot sample. This only estimates a
// compaction threshold: candidates still undergo exact score/ID sorting,
// and an underfilled/overflowed compact list uses the complete histogram path.
template<bool PerQuery=false>
inline void select_quads(const float* scores,const int* positions,int groups,int tokens,
                         TileHistogram* histograms,int* quads,cudaStream_t stream,
                         unsigned long long* pivots=nullptr,int* counts=nullptr,
                         unsigned long long* compacted=nullptr) {
    const int tiles=(groups+tile-1)/tile;
    if(pivots){
        sample_pivot<PerQuery?512:sample_count><<<tokens,threads,0,stream>>>(scores,positions,groups,pivots,counts);
        coarse_histogram<true><<<dim3(tiles,tokens),threads,0,stream>>>(
            scores,positions,groups,histograms,pivots,counts,compacted);
        cutoff_and_quads<true><<<tokens,threads,0,stream>>>(
            scores,positions,groups,histograms,tiles,quads,counts,compacted);
    }else{
        coarse_histogram<false><<<dim3(tiles,tokens),threads,0,stream>>>(
            scores,positions,groups,histograms,nullptr,nullptr,nullptr);
        cutoff_and_quads<false><<<tokens,threads,0,stream>>>(
            scores,positions,groups,histograms,tiles,quads,nullptr,nullptr);
    }
}

inline void plan_quads(const int* quads,const int* positions,int groups,int tokens,
                       unsigned long long* plan,cudaStream_t stream,bool single_union=false) {
    const int batches=(tokens+2*(query_group-1))/query_group;
    const auto narrow_plan = [&]<int Tokens> {
        constexpr int items = ((top + 1) * Tokens + threads - 1) / threads;
        if (single_union) plan_from_narrow_quads<items, true><<<1, threads, 0, stream>>>(
            quads, positions, groups, tokens, plan);
        else plan_from_narrow_quads<items, false><<<batches, threads, 0, stream>>>(
            quads, positions, groups, tokens, plan);
    };
    switch (tokens) {
        case 1:
            if (single_union) plan_from_one_row<true><<<1, threads, 0, stream>>>(quads, positions, groups, plan);
            else plan_from_one_row<false><<<1, threads, 0, stream>>>(quads, positions, groups, plan);
            break;
        case 2: narrow_plan.template operator()<2>(); break;
        case 3: narrow_plan.template operator()<3>(); break;
        case 4: narrow_plan.template operator()<4>(); break;
        case 5: narrow_plan.template operator()<5>(); break;
        case 6: narrow_plan.template operator()<6>(); break;
        case 7:
            if(single_union)narrow_plan.template operator()<7>();
            else plan_from_quads<<<batches,threads,0,stream>>>(quads,positions,groups,tokens,plan);
            break;
        case 8:
            if(single_union)narrow_plan.template operator()<8>();
            else plan_from_quads<<<batches,threads,0,stream>>>(quads,positions,groups,tokens,plan);
            break;
        default: plan_from_quads<<<batches, threads, 0, stream>>>(quads, positions, groups, tokens, plan); break;
    }
}

inline void launch(const float* scores,const int* positions,int groups,int tokens,
                   TileHistogram* histograms,int* quads,unsigned long long* plan,
                   unsigned long long* pivots,int* counts,unsigned long long* compacted,cudaStream_t stream,
                   bool single_union = false, int* retained = nullptr) {
    select_quads(scores,positions,groups,tokens,histograms,quads,stream,pivots,counts,compacted);
    plan_quads(quads,positions,groups,tokens,plan,stream,single_union);
    if (retained) retain_first_row<<<1, threads, 0, stream>>>(quads, positions, retained);
}
} // namespace ninfer::ops::long_page4
