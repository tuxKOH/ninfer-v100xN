#include "ninfer/ops/grouped_sparse_index.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/tensor.h"
#include "ops/common/a16.cuh"
#include "ops/common/volta_mma.cuh"
#include "ops/kernel/paged_kv_address.cuh"

#include <cub/device/device_radix_sort.cuh>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

__device__ bool resident_position(const int* table, int pages, int position) {
    const int page = position >> kPagedKVPageShift;
    return page < pages && table[page] >= 0;
}

#include "ops/kernel/resident_group_topk.cuh"

template<int Items, bool Resident>
__global__ void select_short_groups(const float* scores,const int* positions,int* output,int groups,
                                   const int* logical_table,int logical_pages){
    using Sort=cub::BlockRadixSort<unsigned,256,Items,int>;
    __shared__ typename Sort::TempStorage storage;
    const int token=blockIdx.x,tid=threadIdx.x,count=positions[token]+1;
    const int complete=count/4;
    unsigned keys[Items];int values[Items];
    for(int i=tid;i<2051;i+=256)output[token*2051+i]=-1;
#pragma unroll
    for(int i=0;i<Items;++i){
        const int group=tid*Items+i;
        keys[i]=0;values[i]=group;
        if(group<groups && group<complete){
            if constexpr (Resident) {
                if (!resident_position(logical_table, logical_pages, group * 4)) {
                    values[i] = -1;
                    continue;
                }
            }
            const float score=scores[static_cast<std::int64_t>(token)*groups+group];
            // Nonnegative finite scores sort by their IEEE words. Canonicalize
            // signed zero. Stable descending sort retains the original ascending
            // group order on equal scores, including zeros before padding.
            const unsigned word=score==0?0:__float_as_uint(score);
            keys[i]=word+static_cast<unsigned>(Resident);
        }
    }
    __syncthreads();
    Sort(storage).SortDescending(keys,values);
#pragma unroll
    for(int i=0;i<Items;++i){
        const int slot=tid*Items+i;
        if(slot<min(512,complete)){
            const int group=values[i];
            if constexpr (Resident) {
                if (keys[i] == 0) continue;
            }
            for(int j=0;j<4;++j)output[token*2051+slot*4+j]=group*4+j;
        }
    }
    if(tid<3 && tid<count%4){
        if constexpr (Resident) {
            if (!resident_position(logical_table, logical_pages, complete * 4)) return;
        }
        output[token*2051+2048+tid]=complete*4+tid;
    }
}

template<class A16>
__global__ void score_groups(const A16* query, const A16* keys,
                              float* scores, int groups) {
    const int group = blockIdx.x * 8 + threadIdx.x / 32;
    const int token = blockIdx.y;
    if (group >= groups) return;
    const int lane = threadIdx.x % 32;
    float key[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) key[i] = detail::a16_value(keys[group * 128 + lane + i * 32]);
    float total = 0;
#pragma unroll
    for (int head = 0; head < 4; ++head) {
        float dot = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot = fmaf(key[i], detail::a16_value(query[(token * 4 + head) * 128 + lane + i * 32]), dot);
        }
        for (int delta = 16; delta; delta /= 2) dot += __shfl_down_sync(0xffffffffU, dot, delta);
        total += fmaxf(dot, 0.0F);
    }
    if (lane == 0) scores[static_cast<std::int64_t>(token) * groups + group] =
        total * 0.08838834764831845F;
}

constexpr int groups_per_page=kPagedKVPageSize/4;
constexpr int page_score_warps=8;

template<class A16>
__global__ void score_residency_pages(const A16* queries,const std::int64_t* key_images,
                                     float* scores,int complete_groups,int layers){
    extern __shared__ float layer_maxima[];
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const int group=blockIdx.x*groups_per_page+warp;
    const bool first=group<complete_groups;
    const bool second=group+page_score_warps<complete_groups;
    for(int layer=0;layer<layers;++layer){
        float positive[2]={};
        if(first){
            const auto* keys=reinterpret_cast<const A16*>(key_images[layer]);
            const auto* key=keys+static_cast<std::int64_t>(group)*128+lane;
            float key_rows[2][4]={};
#pragma unroll
            for(int d=0;d<4;++d){
                key_rows[0][d]=detail::a16_value(key[d*32]);
                if(second)key_rows[1][d]=detail::a16_value(key[(page_score_warps*128)+d*32]);
            }
#pragma unroll
            for(int head=0;head<4;++head){
                const auto* query=queries+(layer*4+head)*128+lane;
                float dots[2]={};
#pragma unroll
                for(int d=0;d<4;++d){
                    const float value=detail::a16_value(query[d*32]);
                    dots[0]=fmaf(key_rows[0][d],value,dots[0]);
                    if(second)dots[1]=fmaf(key_rows[1][d],value,dots[1]);
                }
#pragma unroll
                for(int delta=16;delta>0;delta/=2){
                    dots[0]+=__shfl_down_sync(0xffffffffU,dots[0],delta);
                    if(second)dots[1]+=__shfl_down_sync(0xffffffffU,dots[1],delta);
                }
                positive[0]+=fmaxf(dots[0],0.F);
                positive[1]+=fmaxf(dots[1],0.F);
            }
        }
        if(lane==0)layer_maxima[warp*layers+layer]=fmaxf(positive[0],positive[1]);
    }
    __syncthreads();
    if(warp==0){
        float total=0.F;
        for(int layer=lane;layer<layers;layer+=32){
            float maximum=0.F;
#pragma unroll
            for(int group_warp=0;group_warp<page_score_warps;++group_warp){
                maximum=fmaxf(maximum,layer_maxima[group_warp*layers+layer]);
            }
            total+=maximum;
        }
        for(int delta=16;delta>0;delta/=2)total+=__shfl_down_sync(0xffffffffU,total,delta);
        if(lane==0)scores[blockIdx.x]=total*0.08838834764831845F;
    }
}

// Each warp owns one token with its four heads repeated into the same M8
// instruction rows, independent of call width or prefill partition. Four
// warps reuse a K128/N32 key tile. The original FP16 operands are scaled by
// 256 before MMA to protect small values, then scaled back once in FP32.
#ifdef NINFER_VOLTA_BUILD
template<int QueryWarps,bool Bounded>
__device__ __forceinline__ void score_body(
    const __half* query,const __half* keys,float* scores,int groups,int tokens,const int* positions){
    const int visible=Bounded?min(groups,(positions[tokens-1]+1)/4):groups;
    if(blockIdx.x*32>=visible)return;
    constexpr int query_rows=QueryWarps*4;
    constexpr int width=32*QueryWarps;
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32,qp=(lane>>2)&3;
    const int r=(lane&3)+((lane&16)?4:0),token=blockIdx.y*QueryWarps+warp;
    __shared__ __align__(16) __half x[QueryWarps][4][136],w[32][136];
    __shared__ float products[QueryWarps][4][32];
    for(int pack=tid;pack<(query_rows+32)*16;pack+=width){
        const int row=pack/16,col=(pack%16)*8;
        const bool key=row>=query_rows;
        const int group=blockIdx.x*32+row-query_rows;
        const int qt=blockIdx.y*QueryWarps+row/4;
        uint4 raw=make_uint4(0,0,0,0);
        if(key?group<visible:qt<tokens){
            const auto* source=key?keys+static_cast<std::int64_t>(group)*128+col:
                query+(static_cast<std::int64_t>(qt)*4+row%4)*128+col;
            raw=__ldg(reinterpret_cast<const uint4*>(source));
        }
        __align__(16) __half image[8];
#pragma unroll
        for(int j=0;j<8;++j)image[j]=__float2half_rn(__half2float(reinterpret_cast<const __half*>(&raw)[j])*256.F);
        auto* destination=key?&w[row-query_rows][col]:&x[row/4][row%4][col];
        *reinterpret_cast<uint4*>(destination)=*reinterpret_cast<const uint4*>(image);
    }
    __syncthreads();
    if(!Bounded || token<tokens){
    float dot[8]={};
#pragma unroll
    for(int first=0;first<128;first+=16){
        unsigned a[8],b[8];
#pragma unroll
        for(int part=0;part<2;++part){
            const uint4 q=*reinterpret_cast<const uint4*>(&x[warp][r%4][first+part*8]);
            const uint4 k=*reinterpret_cast<const uint4*>(&w[qp*8+r][first+part*8]);
            a[part*4]=__byte_perm(q.x,q.z,0x5410);a[part*4+1]=__byte_perm(q.x,q.z,0x7632);
            a[part*4+2]=__byte_perm(q.y,q.w,0x5410);a[part*4+3]=__byte_perm(q.y,q.w,0x7632);
            b[part*4]=__byte_perm(k.x,k.z,0x5410);b[part*4+1]=__byte_perm(k.x,k.z,0x7632);
            b[part*4+2]=__byte_perm(k.y,k.w,0x5410);b[part*4+3]=__byte_perm(k.y,k.w,0x7632);
        }
#pragma unroll
        for(int step=0;step<4;++step)volta_mma_qp_n(dot,a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
    }
#pragma unroll
    for(int j=0;j<8;++j){
        const int head=(j&2)+((lane&16)?4:0)+(lane&1);
        const int col=qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(head<4)products[warp][head][col]=dot[j]*0x1p-16F;
    }
    }
    __syncthreads();
    const int group=blockIdx.x*32+lane;
    if(token>=tokens || group>=visible)return;
    float total=0;
    bool fallback=false;
#pragma unroll
    for(int head=0;head<4;++head){const float value=products[warp][head][lane];fallback|=!isfinite(value);total+=fmaxf(value,0.F);}
    if(fallback){
        total=0;
        for(int head=0;head<4;++head){
            double value=0;
            for(int d=0;d<128;++d)value+=static_cast<double>(__half2float(query[(static_cast<std::int64_t>(token)*4+head)*128+d]))*
                __half2float(keys[static_cast<std::int64_t>(group)*128+d]);
            total+=fmaxf(static_cast<float>(value),0.F);
        }
    }
    scores[static_cast<std::int64_t>(token)*groups+group]=total*0.08838834764831845F;
}
template<int QueryWarps,bool Bounded>
__global__ __launch_bounds__(QueryWarps*32,2) void score_groups_fp16_mma(
    const __half* query,const __half* keys,float* scores,int groups,int tokens,const int* positions){
    score_body<QueryWarps,Bounded>(query,keys,scores,groups,tokens,positions);
}
struct ScoreBatch {
    const __half* query[8];
    const __half* keys[8];
    const int* positions[8];
    float* scores[8];
};
__global__ __launch_bounds__(128,2) void score_batch(const __grid_constant__ ScoreBatch batch,int groups){
    const int i=blockIdx.z;
    score_body<4,true>(batch.query[i],batch.keys[i],batch.scores[i],groups,8,batch.positions[i]);
}

#endif

template<bool Resident>
__global__ void prepare_groups(const float* scores, const int* positions, float* keys,
                               int* ids, int groups, const int* logical_table, int logical_pages) {
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= groups) return;
    const int token = blockIdx.y;
    const auto index = static_cast<std::int64_t>(token) * groups + group;
    bool eligible=group < (positions[token] + 1) / 4;
    if constexpr (Resident) {
        eligible=eligible && resident_position(logical_table,logical_pages,group*4);
    }
    keys[index] = eligible ? scores[index] : -CUDART_INF_F;
    ids[index] = (Resident && !eligible) ? -1 : group;
}

template<bool Resident>
__global__ void expand_groups(const int* selected, const int* positions, int* output, int groups,
                              const int* logical_table, int logical_pages) {
    const int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= 2051) return;
    const int token = blockIdx.y;
    const int count = positions[token] + 1;
    int result = -1;
    if (item < 2048) {
        const int group_slot = item / 4;
        if (group_slot < min(512, count / 4) && group_slot < groups) {
            const int group=selected[static_cast<std::int64_t>(token) * groups + group_slot];
            result = (Resident && group < 0) ? -1 : group * 4 + item % 4;
        }
    } else {
        const int position = (count / 4) * 4 + item - 2048;
        if (position < count) {
            if constexpr (Resident) {
                if (resident_position(logical_table,logical_pages,position)) result = position;
            } else {
                result = position;
            }
        }
    }
    output[static_cast<std::int64_t>(token) * 2051 + item] = result;
}

bool matrix(const Tensor& value, DType dtype, int first, int second) {
    return value.data && value.dtype == dtype && value.is_contiguous() &&
        value.ne[0] == first && value.ne[1] == second && value.ne[2] == 1 && value.ne[3] == 1;
}

std::size_t sort_bytes(int groups) {
    std::size_t bytes = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(nullptr, bytes,
        static_cast<const float*>(nullptr), static_cast<float*>(nullptr),
        static_cast<const int*>(nullptr), static_cast<int*>(nullptr), groups));
    return bytes;
}

} // namespace

void positive_multihead_scores(const Tensor& query, const Tensor& keys,
                               Tensor& scores, cudaStream_t stream) {
    const int groups = keys.ne[1], tokens = query.ne[2];
    if (groups <= 0 || tokens <= 0 || !detail::is_a16(query.dtype) || !query.data ||
        !query.is_contiguous() || query.ne[0] != 128 || query.ne[1] != 4 || query.ne[3] != 1 ||
        !matrix(keys, query.dtype, 128, groups) || !matrix(scores, DType::FP32, groups, tokens)) {
        throw std::invalid_argument("positive_multihead_scores requires same-dtype A16 [128,4,T], [128,G] and FP32 [G,T]");
    }
    const auto launch=[&]<class A16>(){
    score_groups<A16><<<dim3((groups + 7) / 8, tokens), 256, 0, stream>>>(
        static_cast<const A16*>(query.data), static_cast<const A16*>(keys.data),
        static_cast<float*>(scores.data), groups);
    };
    if(query.dtype==DType::FP16){
#ifdef NINFER_VOLTA_BUILD
        score_groups_fp16_mma<4,false><<<dim3((groups+31)/32,(tokens+3)/4),128,0,stream>>>(
            static_cast<const __half*>(query.data),static_cast<const __half*>(keys.data),
            static_cast<float*>(scores.data),groups,tokens,nullptr);
#else
        launch.template operator()<__half>();
#endif
    }
    else launch.template operator()<__nv_bfloat16>();
    CUDA_CHECK(cudaGetLastError());
}

void positive_multihead_visible_batch(const std::array<VisibleScoreLane,8>& lanes,cudaStream_t stream){
#ifdef NINFER_VOLTA_BUILD
    const int groups=lanes.front().keys.ne[1];
    ScoreBatch batch;
    for(int i=0;i<8;++i){
        const auto& l=lanes[i];
        if(!l.query.data || !l.query.is_contiguous() || l.query.dtype!=DType::FP16 || l.query.ne[0]!=128 ||
           l.query.ne[1]!=4 || l.query.ne[2]!=8 || l.query.ne[3]!=1 || groups<=0 ||
           !matrix(l.keys,DType::FP16,128,groups) || !matrix(l.positions,DType::I32,8,1) ||
           !matrix(l.scores,DType::FP32,groups,8))throw std::invalid_argument("invalid T8 score batch");
        batch.query[i]=static_cast<const __half*>(l.query.data);
        batch.keys[i]=static_cast<const __half*>(l.keys.data);
        batch.positions[i]=static_cast<const int*>(l.positions.data);
        batch.scores[i]=static_cast<float*>(l.scores.data);
    }
    score_batch<<<dim3((groups+31)/32,2,8),128,0,stream>>>(batch,groups);
    CUDA_CHECK(cudaGetLastError());
#else
    throw std::invalid_argument("visible batch scores require SM70");
#endif
}
template<int QueryWarps,bool Bounded>
__global__ __launch_bounds__(QueryWarps*32,2) void common_max_scorer(
    const __half* query,const __half* keys,float* scores,int groups,int tokens,const int* positions){
    const int visible=Bounded?min(groups,(positions[tokens-1]+1)/4):groups;
    if(blockIdx.x*32>=visible)return;
    constexpr int query_rows=QueryWarps*4;
    constexpr int width=32*QueryWarps;
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32,qp=(lane>>2)&3;
    const int r=(lane&3)+((lane&16)?4:0),token=blockIdx.y*QueryWarps+warp;
    __shared__ __align__(16) __half x[QueryWarps][4][136],w[32][136];
    __shared__ float products[QueryWarps][4][32];
    for(int pack=tid;pack<(query_rows+32)*16;pack+=width){
        const int row=pack/16,col=(pack%16)*8;
        const bool key=row>=query_rows;
        const int group=blockIdx.x*32+row-query_rows;
        const int qt=blockIdx.y*QueryWarps+row/4;
        uint4 raw=make_uint4(0,0,0,0);
        if(key?group<visible:qt<tokens){
            const auto* source=key?keys+static_cast<std::int64_t>(group)*128+col:
                query+(static_cast<std::int64_t>(qt)*4+row%4)*128+col;
            raw=__ldg(reinterpret_cast<const uint4*>(source));
        }
        __align__(16) __half image[8];
#pragma unroll
        for(int j=0;j<8;++j)image[j]=__float2half_rn(__half2float(reinterpret_cast<const __half*>(&raw)[j])*256.F);
        auto* destination=key?&w[row-query_rows][col]:&x[row/4][row%4][col];
        *reinterpret_cast<uint4*>(destination)=*reinterpret_cast<const uint4*>(image);
    }
    __syncthreads();
    if(!Bounded || token<tokens){
    float dot[8]={};
#pragma unroll
    for(int first=0;first<128;first+=16){
        unsigned a[8],b[8];
#pragma unroll
        for(int part=0;part<2;++part){
            const uint4 q=*reinterpret_cast<const uint4*>(&x[warp][r%4][first+part*8]);
            const uint4 k=*reinterpret_cast<const uint4*>(&w[qp*8+r][first+part*8]);
            a[part*4]=__byte_perm(q.x,q.z,0x5410);a[part*4+1]=__byte_perm(q.x,q.z,0x7632);
            a[part*4+2]=__byte_perm(q.y,q.w,0x5410);a[part*4+3]=__byte_perm(q.y,q.w,0x7632);
            b[part*4]=__byte_perm(k.x,k.z,0x5410);b[part*4+1]=__byte_perm(k.x,k.z,0x7632);
            b[part*4+2]=__byte_perm(k.y,k.w,0x5410);b[part*4+3]=__byte_perm(k.y,k.w,0x7632);
        }
#pragma unroll
        for(int step=0;step<4;++step)volta_mma_qp_n(dot,a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
    }
#pragma unroll
    for(int j=0;j<8;++j){
        const int head=(j&2)+((lane&16)?4:0)+(lane&1);
        const int col=qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(head<4)products[warp][head][col]=dot[j]*0x1p-16F;
    }
    }
    __syncthreads();
    const int group=blockIdx.x*32+lane;

    float total=0;
    if(token<tokens && group<visible){
    bool fallback=false;
#pragma unroll
    for(int head=0;head<4;++head){const float value=products[warp][head][lane];fallback|=!isfinite(value);total+=fmaxf(value,0.F);}
    if(fallback){
        total=0;
        for(int head=0;head<4;++head){
            double value=0;
            for(int d=0;d<128;++d)value+=static_cast<double>(__half2float(query[(static_cast<std::int64_t>(token)*4+head)*128+d]))*
                __half2float(keys[static_cast<std::int64_t>(group)*128+d]);
            total+=fmaxf(static_cast<float>(value),0.F);
        }
    }
    }
    __shared__ float common[QueryWarps][32];
    common[warp][lane]=total*0.08838834764831845F;
    __syncthreads();
    if(warp==0 && group<min(groups,(positions[0]+1)/4)){
        float best=common[0][lane];
        for(int row=1;row<tokens;++row)best=fmaxf(best,common[row][lane]);
        scores[group]=best;
    }
}

void positive_multihead_common_max_scores(const Tensor& query,const Tensor& keys,const Tensor& positions,Tensor& scores,cudaStream_t stream){
    const int groups=keys.ne[1],tokens=query.ne[2];
    if(query.dtype!=DType::FP16 || keys.dtype!=DType::FP16 || scores.dtype!=DType::FP32 ||
       positions.dtype!=DType::I32 || tokens<1 || tokens>8 || query.ne[0]!=128 || query.ne[1]!=4 ||
       keys.ne[0]!=128 || scores.ne[0]!=groups || scores.ne[1]!=tokens || positions.ne[0]!=tokens)
        throw std::invalid_argument("common query score shape differs");
    if(tokens<=4)common_max_scorer<4,true><<<(groups+31)/32,128,0,stream>>>(static_cast<const half*>(query.data),
        static_cast<const half*>(keys.data),static_cast<float*>(scores.data),groups,tokens,static_cast<const int*>(positions.data));
    else common_max_scorer<8,true><<<(groups+31)/32,256,0,stream>>>(static_cast<const half*>(query.data),
        static_cast<const half*>(keys.data),static_cast<float*>(scores.data),groups,tokens,static_cast<const int*>(positions.data));
    CUDA_CHECK(cudaGetLastError());
}

void positive_multihead_visible_scores(const Tensor& query,const Tensor& keys,const Tensor& positions,
                   Tensor& scores,cudaStream_t stream){
#ifdef NINFER_VOLTA_BUILD
    const int groups=keys.ne[1],tokens=query.ne[2];
    if(!query.data || !query.is_contiguous() || query.dtype!=DType::FP16 || query.ne[0]!=128 ||
       query.ne[1]!=4 || query.ne[3]!=1 || groups<=0 || tokens<=0 || !matrix(keys,DType::FP16,128,groups) ||
       !matrix(scores,DType::FP32,groups,tokens) || !matrix(positions,DType::I32,tokens,1))
        throw std::invalid_argument("long QSA score tensors disagree");
    const auto* queries=static_cast<const __half*>(query.data);
    const auto* key_rows=static_cast<const __half*>(keys.data);
    const auto* logical_positions=static_cast<const int*>(positions.data);
    auto* output=static_cast<float*>(scores.data);
    const unsigned x=(groups+31)/32;
    if(tokens==5){
        score_groups_fp16_mma<8,true><<<dim3(x,1),256,0,stream>>>(
            queries,key_rows,output,groups,tokens,logical_positions);
    }else{
        score_groups_fp16_mma<4,true><<<dim3(x,(tokens+3)/4),128,0,stream>>>(
            queries,key_rows,output,groups,tokens,logical_positions);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    throw std::invalid_argument("long QSA needs an SM70 build");
#endif
}
std::size_t causal_group_topk_workspace_bytes(int groups, int tokens) {
    if (groups <= 0 || groups > 262144 || tokens <= 0) {
        throw std::invalid_argument("causal_group_topk requires 1..262144 groups and positive T");
    }
    if(groups<=2048)return 0;
    WorkspaceLayoutBuilder layout;
    for (int i = 0; i < 4; ++i) (void)layout.alloc_bytes(
        static_cast<std::size_t>(groups) * tokens * 4, 256);
    (void)layout.alloc_bytes(sort_bytes(groups), 256);
    WorkspaceLayoutBuilder resident;
    DeviceSpan pivots, counts, histograms, candidates;
    allocate_resident_group_selection(resident, groups, tokens, pivots, counts, histograms, candidates);
    return std::max(layout.peak_bytes(1), resident.peak_bytes(1));
}

namespace {
template<bool Resident>
void select_causal_groups(const Tensor& scores, const Tensor& positions, const Tensor& logical_table,
                          Tensor& indices, WorkspaceArena& workspace, cudaStream_t stream) {
    const int groups = scores.ne[0], tokens = scores.ne[1];
    if (groups <= 0 || groups > 262144 || tokens <= 0 ||
        !matrix(scores, DType::FP32, groups, tokens) ||
        !matrix(positions, DType::I32, tokens, 1) || !matrix(indices, DType::I32, 2051, tokens)) {
        throw std::invalid_argument("causal_group_topk requires FP32 [G,T], I32 [T] and I32 [2051,T]");
    }
    const int pages=logical_table.ne[0];
    if constexpr (Resident) {
        if (pages<=0 || !matrix(logical_table,DType::I32,pages,1))
            throw std::invalid_argument("resident causal_group_topk requires a logical I32 page table");
    }
    const auto* table=static_cast<const int*>(logical_table.data);
    if(groups<=2048){
        const auto launch=[&]<int Items>(){
            select_short_groups<Items,Resident><<<tokens,256,0,stream>>>(static_cast<const float*>(scores.data),
                static_cast<const int*>(positions.data),static_cast<int*>(indices.data),groups,table,pages);
        };
        if(groups<=768)launch.template operator()<3>();
        else if(groups<=1024)launch.template operator()<4>();
        else launch.template operator()<8>();
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if constexpr (Resident) {
        select_resident_groups_batched(scores, positions, logical_table, indices, workspace, stream);
        return;
    }
    auto scope = workspace.scope();
    const auto keys = workspace.alloc(DType::FP32, {groups, tokens});
    const auto sorted = workspace.alloc(DType::FP32, {groups, tokens});
    const auto ids = workspace.alloc(DType::I32, {groups, tokens});
    const auto selected = workspace.alloc(DType::I32, {groups, tokens});
    auto bytes = sort_bytes(groups);
    void* scratch = workspace.alloc_bytes(bytes, 256).data;
    prepare_groups<Resident><<<dim3((groups + 255) / 256, tokens), 256, 0, stream>>>(
        static_cast<const float*>(scores.data), static_cast<const int*>(positions.data),
        static_cast<float*>(keys.data), static_cast<int*>(ids.data), groups,table,pages);
    CUDA_CHECK(cudaGetLastError());
    for (int token = 0; token < tokens; ++token) {
        const auto offset = static_cast<std::int64_t>(token) * groups;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(scratch, bytes,
            static_cast<const float*>(keys.data) + offset, static_cast<float*>(sorted.data) + offset,
            static_cast<const int*>(ids.data) + offset, static_cast<int*>(selected.data) + offset,
            groups, 0, 32, stream));
    }
    expand_groups<Resident><<<dim3((2051 + 255) / 256, tokens), 256, 0, stream>>>(
        static_cast<const int*>(selected.data), static_cast<const int*>(positions.data),
        static_cast<int*>(indices.data), groups,table,pages);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void causal_group_topk(const Tensor& scores, const Tensor& positions,
                       Tensor& indices, WorkspaceArena& workspace, cudaStream_t stream) {
    select_causal_groups<false>(scores,positions,{},indices,workspace,stream);
}

void causal_group_topk(const Tensor& scores, const Tensor& positions,
                       const Tensor& logical_block_table, Tensor& indices,
                       WorkspaceArena& workspace, cudaStream_t stream) {
    select_causal_groups<true>(scores,positions,logical_block_table,indices,workspace,stream);
}

void grouped_kv_page_scores(const Tensor& queries,const Tensor& key_images,int committed_tokens,
                            Tensor& scores,cudaStream_t stream){
    constexpr int maximum_layers=(48*1024)/(page_score_warps*sizeof(float));
    const int layers=queries.ne[2];
    if(committed_tokens<1 || committed_tokens>1048576 || !detail::is_a16(queries.dtype) ||
       !queries.data || !queries.is_contiguous() || queries.ne[0]!=128 || queries.ne[1]!=4 ||
       layers<1 || layers>maximum_layers || queries.ne[3]!=1 ||
       !matrix(key_images,DType::I64,layers,1)){
        throw std::invalid_argument("grouped KV page scores require committed tokens, A16 [128,4,L] and I64 key addresses [L]");
    }
    const int pages=(committed_tokens+kPagedKVPageSize-1)/kPagedKVPageSize;
    if(!matrix(scores,DType::FP32,pages,1)){
        throw std::invalid_argument("grouped KV page scores require one FP32 value per committed page");
    }
    const auto launch=[&]<class A16>(){
        score_residency_pages<A16><<<pages,page_score_warps*32,layers*page_score_warps*sizeof(float),stream>>>(
            static_cast<const A16*>(queries.data),static_cast<const std::int64_t*>(key_images.data),
            static_cast<float*>(scores.data),committed_tokens/4,layers);
    };
    if(queries.dtype==DType::FP16)launch.template operator()<__half>();
    else launch.template operator()<__nv_bfloat16>();
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
