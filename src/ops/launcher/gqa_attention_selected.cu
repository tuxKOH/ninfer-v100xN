#include "ninfer/ops/gqa_attention.h"

#include "core/device.h"
#include "core/layout.h"
#include "ops/common/a16.cuh"
#include "ops/kernel/gqa_attention_kv_quant.cuh"
#include "ops/common/volta_mma.cuh"
#include "ops/launcher/kernel_attr_once.h"

#ifdef NINFER_VOLTA_BUILD
#include "ops/kernel/gqa_long_page4_plan_sm70.cuh"
#endif

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <algorithm>
#include <type_traits>
#include <cmath>
#include <stdexcept>

namespace ninfer::ops {
namespace {
constexpr int splits=17,per_split=128,record=258;

template<class Value>
struct alignas(16) ShortAttentionPartial {
    Value value[256];
    double maximum;
    double sum;
};

static_assert(sizeof(ShortAttentionPartial<double>)==record*sizeof(double));

#ifdef NINFER_VOLTA_BUILD
#include "ops/kernel/gqa_selected_page4_sm70.cuh"
#include "ops/kernel/gqa_selected_bucket_plan_sm70.cuh"
#include "ops/kernel/gqa_long_head_local_sm70.cuh"
__global__ void copy_dense_kv_image_rows(const std::int8_t* k_codes,const __half* k_scales,
    const std::int8_t* v_codes,const __half* v_scales,const int* table,
    __half* destination,const int* positions) {
    const int position=positions[blockIdx.x];
    if(position>=kGqaShortDensePositionLimit)return;
    const int pack=threadIdx.x&31;
    const bool values=threadIdx.x>=32;
    const auto offset=paged_kv_element_offset<256,1>(table,0,position,pack*8);
    const auto* source=values?v_codes:k_codes;
    const auto* source_scale=values?v_scales:k_scales;
    const float scale=__half2float(__ldg(source_scale+offset/64));
    const auto raw=__ldg(reinterpret_cast<const unsigned long long*>(source+offset));
    unsigned words[4];
#pragma unroll
    for(int pair=0;pair<4;++pair) {
        const auto a=static_cast<std::int8_t>(raw>>(pair*16));
        const auto b=static_cast<std::int8_t>(raw>>(pair*16+8));
        const auto halves=__floats2half2_rn(static_cast<float>(a)*scale,static_cast<float>(b)*scale);
        words[pair]=*reinterpret_cast<const unsigned*>(&halves);
    }
    const int plane=values?256*kGqaShortDensePositionLimit:0;
    *reinterpret_cast<uint4*>(destination+plane+position*256+pack*8)=make_uint4(words[0],words[1],words[2],words[3]);
}
#endif

template<bool Quantized>
__device__ float read_cache_offset(const void* codes,const __half* scales,
                                    std::int64_t base,int dimension) {
    const auto index=base+dimension;
    if constexpr(Quantized) {
        const auto si=base/64+dimension/64;
        return static_cast<float>(static_cast<const std::int8_t*>(codes)[index])*__half2float(scales[si]);
    } else return __bfloat162float(static_cast<const __nv_bfloat16*>(codes)[index]);
}

template<int KvHeads,bool Quantized,class A16=__nv_bfloat16>
__global__ void partial_attention(const A16* q,const int* positions,
    const int* selected,const void* keys,const void* values,const __half* ks,
    const __half* vs,const int* table,float scale,double* partial,int heads,
    const unsigned long long* page_plan) {
    using Acc=std::conditional_t<std::is_same_v<A16,__half>,float,double>;
    const int head=blockIdx.x,split=blockIdx.y,token=blockIdx.z,lane=threadIdx.x&31,warp=threadIdx.x/32;
#ifdef NINFER_VOLTA_BUILD
    if(page_plan && static_cast<int>(page_plan[((token+(positions[0]&7))/selected_page4_queries)*selected_page4_stride])>=0)return;
#endif
    const int kvhead=head/(heads/KvHeads);
    __shared__ Acc scores[per_split],weights[per_split],maxima[8],sums[8];
    __shared__ std::int64_t offsets[per_split];
    __shared__ unsigned visibility[8];
    // Resolve each selected logical key once per CTA. QK and PV consume the
    // same immutable physical address, retaining original scale/code words.
    bool visible_position=false;
    if(threadIdx.x<per_split){
        const int slot=split*per_split+threadIdx.x;
        const int position=slot<2051?selected[token*2051+slot]:-1;
        offsets[threadIdx.x]=position>=0 && position<=positions[token]?
            paged_kv_element_offset<256,KvHeads>(table,kvhead,position,0):-1;
        visible_position=offsets[threadIdx.x]>=0;
    }
    const unsigned visible=__ballot_sync(0xffffffffU,visible_position);
    if(lane==0)visibility[warp]=visible;
    __syncthreads();
    unsigned any_visible=0;for(int i=0;i<8;++i)any_visible|=visibility[i];
    if(!any_visible){
        double* destination=partial+((static_cast<std::int64_t>(token)*heads+head)*splits+split)*record;
        destination[threadIdx.x]=0.;
        if(threadIdx.x==0){destination[256]=-CUDART_INF;destination[257]=0.;}
        return;
    }
    Acc query[8];
#pragma unroll
    for(int i=0;i<8;++i)query[i]=detail::a16_value(q[(static_cast<std::int64_t>(token)*heads+head)*256+lane+i*32]);
    __syncthreads();
    for(int item=warp;item<per_split;item+=8){
        const auto base=offsets[item];
        const bool visible=base>=0;
        Acc dot=0;
        if(visible){
#pragma unroll
            for(int i=0;i<8;++i)dot+=query[i]*static_cast<Acc>(read_cache_offset<Quantized>(keys,ks,base,lane+i*32));
        }
        for(int d=16;d;d/=2)dot+=__shfl_down_sync(0xffffffffU,dot,d);
        if(lane==0)scores[item]=visible?dot*scale:-CUDART_INF;
    }
    __syncthreads();
    const int tid=threadIdx.x;
    Acc maximum=tid<per_split?scores[tid]:-CUDART_INF;
    for(int offset=16;offset;offset>>=1)maximum=fmax(maximum,__shfl_down_sync(0xffffffffU,maximum,offset));
    if(lane==0)maxima[warp]=maximum;
    __syncthreads();
    maximum=-CUDART_INF;for(int i=0;i<8;++i)maximum=fmax(maximum,maxima[i]);
    Acc denominator=tid<per_split && scores[tid]!=-CUDART_INF?exp(scores[tid]-maximum):0.F;
    if(tid<per_split)weights[tid]=denominator;
    for(int offset=16;offset;offset>>=1)denominator+=__shfl_down_sync(0xffffffffU,denominator,offset);
    if(lane==0)sums[warp]=denominator;
    __syncthreads();
    denominator=0;for(int i=0;i<8;++i)denominator+=sums[i];
    Acc numerator=0;
    for(int item=0;item<per_split;++item){
        const int slot=split*per_split+item;
        if(slot>=2051 || weights[item]==0)continue;
        numerator+=weights[item]*static_cast<Acc>(read_cache_offset<Quantized>(values,vs,offsets[item],tid));
    }
    double* out=partial+((static_cast<std::int64_t>(token)*heads+head)*splits+split)*record;
    out[tid]=numerator;
    if(tid==0){out[256]=maximum;out[257]=denominator;}
}
// Four query heads share the same selected positions and KV head. Stage each
// original cache word once for the head group. BF16 uses FP64 arithmetic;
// experimental FP16 uses FP32 QK, softmax and PV. The shared tile exactly
// represents the original BF16 or Q8/FP16 cache decode in either profile.
template<int KvHeads,bool Quantized,class A16=__nv_bfloat16,class Value=double>
__global__ __launch_bounds__(256,2) void partial_attention_head_group(const A16* q,const int* positions,
    const int* selected,const void* keys,const void* values,const __half* ks,
    const __half* vs,const int* table,float scale,double* partial,int heads,
    const unsigned long long* page_plan){
    using Acc=std::conditional_t<std::is_same_v<A16,__half>,float,double>;
    const int first_head=blockIdx.x*4,split=blockIdx.y,token=blockIdx.z;
#ifdef NINFER_VOLTA_BUILD
    if(page_plan && static_cast<int>(page_plan[((token+(positions[0]&7))/selected_page4_queries)*selected_page4_stride])>=0)return;
#endif
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32,head=warp/2;
    const int kvhead=first_head/(heads/KvHeads);
    __shared__ float cache_tile[32][256];
    __shared__ Acc scores[4][per_split],weights[4][per_split],maxima[8],sums[4][4];
    __shared__ std::int64_t offsets[per_split];
    __shared__ unsigned visibility[8];
    bool valid=false;
    if(tid<per_split){
        const int slot=split*per_split+tid,position=slot<2051?selected[token*2051+slot]:-1;
        offsets[tid]=position>=0 && position<=positions[token]?
            paged_kv_element_offset<256,KvHeads>(table,kvhead,position,0):-1;
        valid=offsets[tid]>=0;
    }
    const unsigned visible=__ballot_sync(0xffffffffU,valid);
    if(lane==0)visibility[warp]=visible;
    __syncthreads();
    unsigned any_visible=0;for(int i=0;i<8;++i)any_visible|=visibility[i];
    if(!any_visible){
#pragma unroll
        for(int h=0;h<4;++h){
            auto& out=reinterpret_cast<ShortAttentionPartial<Value>*>(partial)[
                (static_cast<std::int64_t>(token)*heads+first_head+h)*splits+split];
            out.value[tid]=0.;if(tid==0){out.maximum=-CUDART_INF;out.sum=0.;}
        }
        return;
    }
    Acc query[8];
#pragma unroll
    for(int i=0;i<8;++i)query[i]=detail::a16_value(q[(static_cast<std::int64_t>(token)*heads+first_head+head)*256+lane+i*32]);
    for(int first=0;first<per_split;first+=32){
        for(int item=tid;item<32*256;item+=256){
            const int slot=first+item/256,d=item%256;const auto base=offsets[slot];
            cache_tile[item/256][d]=base>=0?read_cache_offset<Quantized>(keys,ks,base,d):0.F;
        }
        __syncthreads();
        for(int item=warp%2;item<32;item+=2){
            Acc dot=0;
#pragma unroll
            for(int i=0;i<8;++i)dot+=query[i]*static_cast<Acc>(cache_tile[item][lane+i*32]);
            for(int d=16;d;d/=2)dot+=__shfl_down_sync(0xffffffffU,dot,d);
            if(lane==0)scores[head][first+item]=offsets[first+item]>=0?dot*scale:-CUDART_INF;
        }
        __syncthreads();
    }
    const int in_head=tid%64;
    Acc maximum=fmax(scores[head][in_head],scores[head][in_head+64]);
    for(int d=16;d;d/=2)maximum=fmax(maximum,__shfl_down_sync(0xffffffffU,maximum,d));
    if(lane==0)maxima[warp]=maximum;
    __syncthreads();
    maximum=fmax(maxima[head*2],maxima[head*2+1]);
    // Retain the original four 32-key reduction trees and their ordered
    // merge, although two warps now complete each head's two pairs of trees.
#pragma unroll
    for(int i=0;i<2;++i){
        const int chunk=warp%2+i*2,item=chunk*32+lane;
        const Acc weight=scores[head][item]!=-CUDART_INF?exp(scores[head][item]-maximum):0.;
        weights[head][item]=weight;
        Acc denominator=weight;
        for(int d=16;d;d/=2)denominator+=__shfl_down_sync(0xffffffffU,denominator,d);
        if(lane==0)sums[head][chunk]=denominator;
    }
    __syncthreads();
    Acc numerator[4]={};
    for(int first=0;first<per_split;first+=32){
        for(int item=tid;item<32*256;item+=256){
            const int slot=first+item/256,d=item%256;const auto base=offsets[slot];
            cache_tile[item/256][d]=base>=0?read_cache_offset<Quantized>(values,vs,base,d):0.F;
        }
        __syncthreads();
#pragma unroll
        for(int item=0;item<32;++item){
            const Acc value=cache_tile[item][tid];
#pragma unroll
            for(int h=0;h<4;++h)if(weights[h][first+item]!=0.)numerator[h]+=weights[h][first+item]*value;
        }
        __syncthreads();
    }
#pragma unroll
    for(int h=0;h<4;++h){
        auto& out=reinterpret_cast<ShortAttentionPartial<Value>*>(partial)[
            (static_cast<std::int64_t>(token)*heads+first_head+h)*splits+split];
        out.value[tid]=numerator[h];
        if(tid==0){
            Acc denominator=0;for(int i=0;i<4;++i)denominator+=sums[h][i];
            out.maximum=fmax(maxima[h*2],maxima[h*2+1]);out.sum=denominator;
        }
    }
}
template<class A16=__nv_bfloat16>
__global__ void merge_attention(const double* partial,A16* output,int heads) {
    using Acc=std::conditional_t<std::is_same_v<A16,__half>,float,double>;
    const int head=blockIdx.x,token=blockIdx.y,d=threadIdx.x;
    const double* in=partial+(static_cast<std::int64_t>(token)*heads+head)*splits*record;
    Acc maximum=-CUDART_INF;
    for(int s=0;s<splits;++s)maximum=fmax(maximum,in[s*record+256]);
    Acc numerator=0;double denominator=0;
    for(int s=0;s<splits;++s){
        const double sum=in[s*record+257];
        if(sum==0)continue;
        const Acc weight=exp(static_cast<Acc>(in[s*record+256])-maximum);
        numerator+=weight*static_cast<Acc>(in[s*record+d]);
        denominator+=weight*sum;
    }
    output[(static_cast<std::int64_t>(token)*heads+head)*256+d]=detail::a16_round<A16>(denominator==0?0.:numerator/denominator);
}

template<class Value>
__device__ __forceinline__ void merge_short_body(const ShortAttentionPartial<Value>* partial,
                                      const __half* gate, __half* output) {
    const int row = blockIdx.y * 4 + blockIdx.x, d = threadIdx.x;
    const auto* input = partial + row * splits;
    __shared__ float weights[splits];
    __shared__ double denominator;
    __shared__ unsigned nonempty;
    if (d < 32) {
        const double sum = d < splits ? input[d].sum : 0.;
        const double maximum = d < splits ? input[d].maximum : -CUDART_INF;
        double global = maximum;
        for (int delta = 16; delta; delta /= 2)
            global = fmax(global, __shfl_xor_sync(0xffffffffU, global, delta));
        const unsigned active = __ballot_sync(0xffffffffU, sum != 0.);
        if (d < splits)
            weights[d] = sum == 0. ? 0.F : exp(static_cast<float>(maximum) - static_cast<float>(global));
        __syncwarp();
        if (d == 0) {
            double total = 0.;
            for (int split = 0; split < splits; ++split) {
                if ((active >> split) & 1U)
                    total += weights[split] * input[split].sum;
            }
            denominator = total;
            nonempty = active;
        }
    }
    __syncthreads();
    float numerator = 0.F;
    for (int split = 0; split < splits; ++split) {
        if ((nonempty >> split) & 1U)
            numerator += weights[split] * static_cast<float>(input[split].value[d]);
    }
    const int at = row * 256 + d;
    auto value = __double2half(denominator == 0. ? 0. : numerator / denominator);
    if (gate) value = __double2half(__half2float(value) / (1. + exp(-static_cast<double>(__half2float(gate[at])))));
    output[at] = value;
}
template<class Value>
__global__ void merge_short_attention(const ShortAttentionPartial<Value>* partial,
                                      const __half* gate,__half* output){
    merge_short_body(partial,gate,output);
}
#ifdef NINFER_VOLTA_BUILD
__global__ void batch_cutoff(const __grid_constant__ Page4Batch batch,int groups){
    const auto& l=batch.lane[blockIdx.y];
    short_selection_cutoff_body<4>(l.selection,l.positions,reinterpret_cast<unsigned long long*>(l.maximum),groups);
}
__global__ void batch_plan(const __grid_constant__ Page4Batch batch,int groups){
    const auto& l=batch.lane[blockIdx.y];
    short_page4_plan_body<batch_page4_groups>(l.selection,l.positions,l.selection?reinterpret_cast<unsigned long long*>(l.maximum):nullptr,l.plan,groups,8);
}
template<bool Max>
__global__ __launch_bounds__(128,2) void batch_attention(const __grid_constant__ Page4Batch batch){
    const auto& l=batch.lane[blockIdx.x/2];
    selected_page4_attention_body<4,1,Max,Max?256:32,Max?4:1,false,1,false,true>(
        l.query,l.positions,l.k,l.v,l.ks,l.vs,l.table,l.plan,l.partial,l.maximum,l.scores,
        8,4,.0625F*1.4426950408889634F,nullptr,blockIdx.x%2);
}
__global__ void batch_maximum(const __grid_constant__ Page4Batch batch){
    const auto& l=batch.lane[blockIdx.y];
    selected_page4_partitioned_maximum_body<4>(reinterpret_cast<const float*>(l.partial),l.maximum,4,8);
}
__global__ void batch_merge(const __grid_constant__ Page4Batch batch){
    const auto& l=batch.lane[blockIdx.z];
    merge_short_body(reinterpret_cast<const ShortAttentionPartial<double>*>(l.partial),l.gate,l.output);
}
#endif

bool shape(const Tensor& x,DType dtype,int a,int b=1,int c=1,int d=1){
    return x.data && x.dtype==dtype && x.is_contiguous() && x.ne[0]==a &&
        x.ne[1]==b && x.ne[2]==c && x.ne[3]==d;
}
bool plane(const Tensor& x,DType dtype,int dimension,int heads,int pages){
    return shape(x,dtype,dimension,kPagedKVPageSize,heads,pages);
}
template<int KvHeads,bool Quantized,class A16=__nv_bfloat16>
void launch(const Tensor& q,const Tensor& pos,const Tensor& selected,float scale,
            const PagedKVLayerView& cache,double* partial,cudaStream_t stream,
            const unsigned long long* page_plan){
    if(q.ne[2]>=64){
        partial_attention_head_group<KvHeads,Quantized,A16><<<dim3(q.ne[1]/4,splits,q.ne[2]),256,0,stream>>>(
            static_cast<const A16*>(q.data),static_cast<const int*>(pos.data),
            static_cast<const int*>(selected.data),cache.k_pages.data,cache.v_pages.data,
            static_cast<const __half*>(cache.k_scale_pages.data),static_cast<const __half*>(cache.v_scale_pages.data),
            static_cast<const int*>(cache.block_table.data),scale,partial,q.ne[1],page_plan);
        return;
    }
    partial_attention<KvHeads,Quantized,A16><<<dim3(q.ne[1],splits,q.ne[2]),256,0,stream>>>(
        static_cast<const A16*>(q.data),static_cast<const int*>(pos.data),
        static_cast<const int*>(selected.data),cache.k_pages.data,cache.v_pages.data,
        static_cast<const __half*>(cache.k_scale_pages.data),static_cast<const __half*>(cache.v_scale_pages.data),
        static_cast<const int*>(cache.block_table.data),scale,partial,q.ne[1],page_plan);
}
} // namespace

std::size_t gqa_attention_selected_workspace_bytes(int heads,int tokens){
    if((heads!=4 && heads!=8 && heads!=16) || tokens<=0)
        throw std::invalid_argument("selected GQA requires H4/8/16 and positive T");
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(static_cast<std::size_t>(record)*splits*heads*tokens*sizeof(double));
#ifdef NINFER_VOLTA_BUILD
    (void)layout.alloc_bytes(static_cast<std::size_t>((tokens+2*(selected_page4_queries-1))/selected_page4_queries)*
                            selected_page4_stride*sizeof(unsigned long long));
    (void)layout.alloc_bytes(static_cast<std::size_t>(heads)*tokens*sizeof(float));
    if(heads==4)(void)layout.alloc_bytes(
        static_cast<std::size_t>((tokens+2*(selected_page4_queries-1))/selected_page4_queries)*
        selected_page4_entries*selected_page4_queries*heads*4*sizeof(float));
    if(heads==8)(void)layout.alloc_bytes(
        static_cast<std::size_t>((std::min(tokens,6)+2*(selected_page4_queries-1))/selected_page4_queries)*
        selected_page4_entries*selected_page4_queries*heads*4*sizeof(float));
#endif
    if(tokens<=6){
        (void)layout.alloc_bytes(static_cast<std::size_t>((tokens+14)/8)*splits*selected_page4_entries*sizeof(unsigned long long));
        (void)layout.alloc_bytes(static_cast<std::size_t>((tokens+14)/8)*splits*sizeof(int));
    }
    return layout.peak_bytes(1);
}
namespace {
#ifdef NINFER_VOLTA_BUILD
static_assert(long_page4::plan_stride == selected_page4_stride);
static_assert(long_page4::plan_header == selected_page4_header);
static_assert(long_page4::splits == splits);
static_assert(long_page4::group_bits == selected_page4_group_bits);
static_assert(long_page4::top + 1 == kGqaLongHeadLocalRetainedWords);

struct LongSelectorScratch {
    long_page4::TileHistogram* histograms;
    int* quads;
    unsigned long long* pivots = nullptr;
    int* counts = nullptr;
    unsigned long long* compacted = nullptr;
};

template<class Arena>
LongSelectorScratch allocate_long_selector(Arena& arena, std::size_t tile_rows, std::size_t rows,
                                            std::size_t pivot_rows) {
    LongSelectorScratch scratch{
        static_cast<long_page4::TileHistogram*>(arena.alloc_bytes(tile_rows * sizeof(long_page4::TileHistogram)).data),
        static_cast<int*>(arena.alloc_bytes(rows * long_page4::top * sizeof(int)).data),
    };
    if (pivot_rows) {
        scratch.pivots = static_cast<unsigned long long*>(arena.alloc_bytes(pivot_rows * sizeof(unsigned long long)).data);
        scratch.counts = static_cast<int*>(arena.alloc_bytes(pivot_rows * sizeof(int)).data);
        scratch.compacted = static_cast<unsigned long long*>(arena.alloc_bytes(
            pivot_rows * long_page4::pivot_capacity * sizeof(unsigned long long)).data);
    }
    return scratch;
}

void launch_long_page4(const Tensor& scores, const Tensor& positions, unsigned long long* plan,
                       WorkspaceArena& workspace, cudaStream_t stream, bool single_union = false,
                       int* retained = nullptr, bool per_query = false) {
    const int groups = scores.ne[0], tokens = positions.ne[0];
    const int tiles = (groups + long_page4::tile - 1) / long_page4::tile;
    auto scope = workspace.scope();
    // Independent DF2 rows admit the exact pivot selector through T8. The
    // shared-plan route retains its existing six-row scratch reservation.
    auto scratch = allocate_long_selector(workspace, std::size_t(tiles) * tokens, tokens,
                                          (tokens <= 6 || per_query) && groups >= 8193 ? tokens : 0);
    if(per_query){
        const auto* input=static_cast<const float*>(scores.data);
        const auto* positions_input=static_cast<const int*>(positions.data);
        long_page4::select_quads<true>(input,positions_input,groups,tokens,scratch.histograms,scratch.quads,
            stream,scratch.pivots,scratch.counts,scratch.compacted);
        long_page4::plan_from_one_row<true,true><<<tokens,long_page4::threads,0,stream>>>(
            scratch.quads,positions_input,groups,plan);
    }else{
    long_page4::launch(static_cast<const float*>(scores.data), static_cast<const int*>(positions.data),
        groups, tokens, scratch.histograms, scratch.quads, plan, scratch.pivots, scratch.counts,
        scratch.compacted, stream, single_union, retained);
    }
}

template<bool Pivot>
__global__ void mtp_first_row_plan(const float* scores,const int* positions,int groups,
    const long_page4::TileHistogram* histograms,int tiles,const int* counts,
    const unsigned long long* compacted,int tokens,unsigned long long* plan,int* retained){
    // The first query owns selection. Only the causal tail varies across verifier rows.
    __shared__ int quads[long_page4::top];
    long_page4::select_row<Pivot>(scores,positions,groups,histograms,tiles,quads,counts,compacted);
    __syncthreads();
    const int frontier=(positions[0]+1)/4;
    const int last=(positions[tokens-1]+4)/4;
    const int base=min(512,frontier);
    const int count=base+last-frontier;
    if(threadIdx.x==0){plan[0]=count;retained[512]=frontier;}
    for(int at=threadIdx.x;at<count;at+=blockDim.x){
        const int group=at<base?quads[at]:frontier+at-base;
        unsigned mask=0;
        for(int row=0;row<tokens;++row){
            const int visible=max(0,min(4,positions[row]+1-group*4));
            mask|=((1U<<visible)-1U)<<(row*4);
        }
        plan[selected_page4_header+at]=(static_cast<unsigned long long>(group)<<32)|mask;
        if(at<base)retained[at]=group;
    }
}
struct LongHeadLocalScratch {
    unsigned long long* plan;
    float* numerators;
    float2* statistics;
};

template<class Arena>
LongHeadLocalScratch allocate_long_head_local(Arena& arena, int tokens,
    LongHeadLocalProfile profile = LongHeadLocalProfile::Shared40) {
    const bool per_query=profile==LongHeadLocalProfile::PerQuery16;
    const auto rows = std::size_t(4) * tokens * (per_query?16:long_head_local_splits);
    return {static_cast<unsigned long long*>(arena.alloc_bytes(
                (per_query?tokens:1) * selected_page4_stride * sizeof(unsigned long long)).data),
            static_cast<float*>(arena.alloc_bytes(rows * 256 * sizeof(float)).data),
            static_cast<float2*>(arena.alloc_bytes(rows * sizeof(float2)).data)};
}
#endif

template<bool GroupScores,bool Dense=false,bool LongGroups=false,bool ShortH8=false,bool CacheSelectedH8=false>
void attention_selected_impl(const Tensor& q,const Tensor& positions,const Tensor& selection,
    float scale,const PagedKVLayerView& cache,WorkspaceArena& workspace,Tensor& out,cudaStream_t stream,
    const Tensor& gate={},const __half* dense_kv=nullptr,int prepared_groups=0){
    const int heads=q.ne[1],tokens=q.ne[2],kvheads=heads==16?2:1,pages=cache.k_pages.ne[3];
    const bool quantized=cache.dtype==DType::I8;
    const int logical_pages=cache.block_table.ne[0];
    const bool resident=cache.read_indices.data || cache.read_table.data || cache.read_capacity;
    if((heads!=4 && heads!=8 && heads!=16) || tokens<=0 ||
        !detail::is_a16(q.dtype) || !shape(q,q.dtype,256,heads,tokens) || !shape(out,q.dtype,256,heads,tokens) ||
        !shape(positions,DType::I32,tokens) || (!GroupScores && !LongGroups && !ShortH8 &&
                                              !shape(selection,DType::I32,2051,tokens)) ||
        !(scale>0) || !std::isfinite(scale) || cache.head_dim!=256 || cache.num_kv_heads!=kvheads ||
        (!quantized && cache.dtype!=DType::BF16) || pages<=0 ||
        !plane(cache.k_pages,cache.dtype,256,kvheads,pages) || !plane(cache.v_pages,cache.dtype,256,kvheads,pages) ||
        logical_pages<=0 || !shape(cache.block_table,DType::I32,logical_pages) ||
        (resident && (GroupScores || LongGroups || ShortH8 || !quantized || cache.read_capacity==0 ||
                      cache.read_capacity>static_cast<std::uint32_t>(pages)*kPagedKVPageSize ||
                      !shape(cache.read_indices,DType::I32,logical_pages) ||
                      !shape(cache.read_table,DType::I32,logical_pages))) ||
        (quantized && (cache.quant_group!=64 || !plane(cache.k_scale_pages,DType::FP16,4,kvheads,pages) ||
                       !plane(cache.v_scale_pages,DType::FP16,4,kvheads,pages))))
        throw std::invalid_argument("selected GQA requires original paged KV and registered head-local geometry");
    auto scope=workspace.scope();
    using ShortPartial=ShortAttentionPartial<std::conditional_t<Dense,float,double>>;
    auto partial=workspace.alloc_bytes(static_cast<std::size_t>(splits)*heads*tokens*sizeof(ShortPartial));
    auto* data=static_cast<double*>(partial.data);
    const unsigned long long* page_plan=nullptr;
#ifdef NINFER_VOLTA_BUILD
    if(q.dtype==DType::FP16 && quantized && cache.block_table.ne[0]<=16384){
        const int groups=Dense?1:(tokens+2*(selected_page4_queries-1))/selected_page4_queries;
        unsigned long long* plan=nullptr;
        if constexpr(!Dense)plan=static_cast<unsigned long long*>(workspace.alloc_bytes(
            static_cast<std::size_t>(groups)*selected_page4_stride*sizeof(unsigned long long)).data);
        auto* maximum=static_cast<float*>(workspace.alloc_bytes(static_cast<std::size_t>(heads)*tokens*sizeof(float)).data);
        float* scores=(heads==4 || ShortH8 || CacheSelectedH8)?static_cast<float*>(workspace.alloc_bytes(
            static_cast<std::size_t>(groups)*selected_page4_entries*selected_page4_queries*heads*4*sizeof(float)).data):nullptr;
        if constexpr(Dense){
            static_assert(GroupScores);
        }else if constexpr(GroupScores || ShortH8){
            const auto* score_input=static_cast<const float*>(selection.data);
            const int score_groups=selection.ne[0];
            const auto* pos=static_cast<const int*>(positions.data);
            // H4 reserves four floats per query for the maxima. The cutoff
            // consumes two of those words before the maxima are written.
            auto* cutoffs=score_input?reinterpret_cast<unsigned long long*>(maximum):nullptr;
            if(cutoffs){
                if(score_groups<=768)short_selection_cutoff<3><<<tokens,256,0,stream>>>(score_input,pos,cutoffs,score_groups);
                else if(score_groups<=1024)short_selection_cutoff<4><<<tokens,256,0,stream>>>(score_input,pos,cutoffs,score_groups);
                else short_selection_cutoff<8><<<tokens,256,0,stream>>>(score_input,pos,cutoffs,score_groups);
            }
            if(score_groups<=1024)
                short_page4_plan<1024><<<groups,256,0,stream>>>(score_input,pos,cutoffs,plan,score_groups,tokens);
            else
                short_page4_plan<kGqaShortScoreMaximumGroups><<<groups,256,0,stream>>>(
                    score_input,pos,cutoffs,plan,score_groups,tokens);
        }else if constexpr(LongGroups){
            const auto* pos=static_cast<const int*>(positions.data);
            if(!prepared_groups){
                launch_long_page4(selection, positions, plan, workspace, stream);
            }else if(prepared_groups<=kGqaSelectedCompleteGroups){
                // With no cutoff every complete group and the causal tail
                // enter the same ordered Page4 buckets as selected GQA.
                short_page4_plan<1024><<<groups,256,0,stream>>>(nullptr,pos,nullptr,plan,prepared_groups,tokens);
            }else{
                long_page4::plan_quads(static_cast<const int*>(selection.data),pos,prepared_groups,tokens,plan,stream);
            }
        }else{
            const auto* ids=static_cast<const int*>(selection.data);
            const auto* pos=static_cast<const int*>(positions.data);
            if(tokens<=6){
                auto* entries=static_cast<unsigned long long*>(workspace.alloc_bytes(
                    std::size_t(groups)*splits*selected_page4_entries*sizeof(unsigned long long)).data);
                auto* counts=static_cast<int*>(workspace.alloc_bytes(std::size_t(groups)*splits*sizeof(int)).data);
                const int slots=(logical_pages*16+splits-1)/splits;
                const auto bytes=std::size_t(slots)*sizeof(unsigned);
                const auto issue=[&]<bool Resident>(){
                    if(bytes>48000)detail::ensure_func_attr_per_device(selected_bucket_union<Resident>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
                    selected_bucket_union<Resident><<<dim3(splits,groups),256,bytes,stream>>>(ids,pos,entries,counts,
                        tokens,Resident?static_cast<const int*>(cache.block_table.data):nullptr,logical_pages);
                };
                if(resident)issue.template operator()<true>();else issue.template operator()<false>();
                publish_selected_bucket_plan<<<groups,256,0,stream>>>(entries,counts,plan);
            }else if(resident){
                selected_page4_plan<true><<<groups,256,0,stream>>>(ids,pos,plan,tokens,
                    static_cast<const int*>(cache.block_table.data),logical_pages);
            }else{
                selected_page4_plan<false><<<groups,256,0,stream>>>(ids,pos,plan,tokens,nullptr,0);
            }
        }
        const auto issue=[&]<int G,int KvHeads,bool MaximumOnly,int Dim=256,int MaximumParts=1,int ValueWarps=1,bool WideFragments=false>(){
            constexpr bool needs_qk=MaximumOnly || !(G==4 || ShortH8 || CacheSelectedH8);
            constexpr int shared_bytes=((needs_qk?8*G:1)*264+32*(Dim+8)+(MaximumOnly?1:8*G)*40)*2+8*8;
            if constexpr(shared_bytes>49152)detail::ensure_func_attr_per_device(
                selected_page4_attention<G,KvHeads,MaximumOnly,Dim,MaximumParts,Dense,ValueWarps,(ShortH8 || CacheSelectedH8),WideFragments>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes);
            selected_page4_attention<G,KvHeads,MaximumOnly,Dim,MaximumParts,Dense,ValueWarps,(ShortH8 || CacheSelectedH8),WideFragments><<<dim3(groups,MaximumParts*KvHeads*(256/Dim),splits),G==8?256:128,shared_bytes,stream>>>(
                static_cast<const __half*>(q.data),static_cast<const int*>(positions.data),static_cast<const std::int8_t*>(cache.k_pages.data),
                static_cast<const std::int8_t*>(cache.v_pages.data),static_cast<const __half*>(cache.k_scale_pages.data),
                static_cast<const __half*>(cache.v_scale_pages.data),static_cast<const int*>(cache.block_table.data),
                plan,data,maximum,scores,tokens,heads,scale*1.4426950408889634F,dense_kv);
        };
        if constexpr(!GroupScores && !ShortH8 && !CacheSelectedH8){
            if(heads==4 && tokens>=64){
                // Retire the maximum pass before reusing its backing for
                // compact FP32 PV numerators. The maximum and denominator
                // retain double storage. Non-grouped selections use the same
                // record layout, and the ordered 17-split merge is shared.
                issue.template operator()<4,1,true,256,1,1,true>();
                selected_page4_maximum<<<(heads*tokens+127)/128,128,0,stream>>>(
                    data,plan,static_cast<const int*>(positions.data),maximum,heads,tokens);
                issue.template operator()<4,1,false,256,1,1,true>();
                if constexpr(!LongGroups)
                    partial_attention_head_group<1,true,__half,float><<<dim3(1,splits,tokens),256,0,stream>>>(
                        static_cast<const __half*>(q.data),static_cast<const int*>(positions.data),
                        static_cast<const int*>(selection.data),cache.k_pages.data,cache.v_pages.data,
                        static_cast<const __half*>(cache.k_scale_pages.data),
                        static_cast<const __half*>(cache.v_scale_pages.data),
                        static_cast<const int*>(cache.block_table.data),scale,data,heads,plan);
                merge_short_attention<<<dim3(heads,tokens),256,0,stream>>>(
                    static_cast<const ShortAttentionPartial<float>*>(partial.data),nullptr,static_cast<__half*>(out.data));
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        const auto issue_shape=[&]<bool MaximumOnly>(){
            if(heads==4){
                if constexpr(!MaximumOnly){
                    if constexpr(GroupScores)if(tokens>=7 && tokens<=8){
                        issue.template operator()<4,1,false,32>();return;
                    }
                    if(tokens<=6 || (GroupScores && tokens<=8)){issue.template operator()<4,1,false,64>();return;}
                }
                issue.template operator()<4,1,MaximumOnly>();
            }
            else if(heads==8){
                if constexpr((ShortH8 || CacheSelectedH8) && !MaximumOnly)issue.template operator()<8,1,false,(ShortH8 || CacheSelectedH8)?64:256>();
                else issue.template operator()<8,1,MaximumOnly>();
            }
            else issue.template operator()<8,2,MaximumOnly>();
        };
        if constexpr(CacheSelectedH8){
            constexpr int maximum_parts=4;
            issue.template operator()<8,1,true,256,maximum_parts>();
            selected_page4_partitioned_maximum<maximum_parts><<<(heads*tokens+3)/4,128,0,stream>>>(
                reinterpret_cast<const float*>(data),maximum,heads,tokens);
        }else if constexpr(GroupScores){
            // Split the QK work, then reduce its maxima before PV reuses the
            // same partial buffer. Scores keep their original page slots.
            constexpr int maximum_parts=4;
            issue.template operator()<4,1,true,256,maximum_parts>();
            selected_page4_partitioned_maximum<maximum_parts><<<(heads*tokens+3)/4,128,0,stream>>>(
                reinterpret_cast<const float*>(data),maximum,heads,tokens);
        }else{
            if constexpr(LongGroups){
                if(tokens<=6){
                    constexpr int maximum_parts=8;
                    issue.template operator()<4,1,true,256,maximum_parts>();
                    selected_page4_partitioned_maximum<maximum_parts><<<(heads*tokens+3)/4,128,0,stream>>>(
                        reinterpret_cast<const float*>(data),maximum,heads,tokens);
                }else{
                    issue_shape.template operator()<true>();
                    selected_page4_maximum<<<(heads*tokens+127)/128,128,0,stream>>>(
                        data,plan,static_cast<const int*>(positions.data),maximum,heads,tokens);
                }
            }else{
                issue_shape.template operator()<true>();
                selected_page4_maximum<<<(heads*tokens+127)/128,128,0,stream>>>(
                    data,plan,static_cast<const int*>(positions.data),maximum,heads,tokens);
            }
        }
        if constexpr(Dense){
            if(tokens<=4)issue.template operator()<4,1,false,64,1,2>();
            else issue.template operator()<4,1,false,64>();
        }else issue_shape.template operator()<false>();
        page_plan=plan;
    }
#endif
    if constexpr (GroupScores) {
        merge_short_attention<<<dim3(heads,tokens),256,0,stream>>>(
            static_cast<const ShortPartial*>(partial.data),static_cast<const __half*>(gate.data),static_cast<__half*>(out.data));
    } else {
        const auto run=[&]<class A16>(){
            if(kvheads==2){
                if(quantized)launch<2,true,A16>(q,positions,selection,scale,cache,data,stream,page_plan);
                else launch<2,false,A16>(q,positions,selection,scale,cache,data,stream,page_plan);
            }else{
                if(quantized)launch<1,true,A16>(q,positions,selection,scale,cache,data,stream,page_plan);
                else launch<1,false,A16>(q,positions,selection,scale,cache,data,stream,page_plan);
            }
            merge_attention<<<dim3(heads,tokens),256,0,stream>>>(data,static_cast<A16*>(out.data),heads);
        };
        if constexpr(LongGroups || ShortH8){
            merge_attention<<<dim3(heads,tokens),256,0,stream>>>(
                data,static_cast<__half*>(out.data),heads);
        }else if(q.dtype==DType::FP16)run.template operator()<__half>();else run.template operator()<__nv_bfloat16>();
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

std::size_t gqa_attention_long_scores_workspace_bytes(int index_elements,int query_rows){
#ifdef NINFER_VOLTA_BUILD
    if(index_elements<=kGqaShortScoreMaximumGroups || query_rows<=0 || query_rows>index_elements)
        throw std::invalid_argument("long-score GQA requires a positive query and score envelope");
    // ceil(group_count / tile) * actual rows <= floor(index_elements / tile) + query_rows.
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(gqa_attention_selected_workspace_bytes(4,query_rows));
    const int pivot_rows = index_elements >= 8193 ? std::min(query_rows, 6) : 0;
    (void)allocate_long_selector(layout, index_elements / long_page4::tile + query_rows, query_rows, pivot_rows);
    return layout.peak_bytes(1);
#else
    return 0;
#endif
}

void gqa_attention_long_scores(const Tensor& q,const Tensor& positions,const Tensor& scores,float scale,
    const PagedKVLayerView& cache,WorkspaceArena& workspace,Tensor& out,cudaStream_t stream){
#ifdef NINFER_VOLTA_BUILD
    const int groups=scores.ne[0],tokens=q.ne[2];
    if(q.dtype!=DType::FP16 || q.ne[1]!=4 || cache.dtype!=DType::I8 || cache.block_table.ne[0]>16384 ||
       groups<=kGqaShortScoreMaximumGroups || groups>262144 || !shape(scores,DType::FP32,groups,tokens))
        throw std::invalid_argument("long QSA needs TP4 FP16 queries, consecutive positions and INT8 G64 KV");
    attention_selected_impl<false,false,true>(q,positions,scores,scale,cache,workspace,out,stream);
#else
    throw std::invalid_argument("long-score GQA requires an SM70 build");
#endif
}
void gqa_prefill_select_quads(const Tensor& scores,const Tensor& positions,Tensor& quads,
    WorkspaceArena& workspace,cudaStream_t stream){
#ifdef NINFER_VOLTA_BUILD
    const int groups=scores.ne[0],tokens=scores.ne[1];
    if(groups<=kGqaShortScoreMaximumGroups || groups>262144 || tokens<=0 || tokens>65535 ||
       !shape(scores,DType::FP32,groups,tokens) || !shape(positions,DType::I32,tokens) ||
       !shape(quads,DType::I32,kGqaSelectedCompleteGroups,tokens))
        throw std::invalid_argument("prefill group selection requires long scores and 512 group IDs per row");
    auto scope=workspace.scope();
    const int tiles=(groups+long_page4::tile-1)/long_page4::tile;
    auto histograms=workspace.alloc_bytes(std::size_t(tiles)*tokens*sizeof(long_page4::TileHistogram));
    long_page4::select_quads(static_cast<const float*>(scores.data),static_cast<const int*>(positions.data),
        groups,tokens,static_cast<long_page4::TileHistogram*>(histograms.data),static_cast<int*>(quads.data),stream);
    CUDA_CHECK(cudaGetLastError());
#else
    throw std::invalid_argument("prefill group selection requires an SM70 build");
#endif
}

void gqa_attention_prefill_quads(const Tensor& q,const Tensor& positions,const Tensor& quads,
    int groups,float scale,const PagedKVLayerView& cache,WorkspaceArena& workspace,Tensor& out,cudaStream_t stream){
#ifdef NINFER_VOLTA_BUILD
    const int tokens=q.ne[2];
    const bool complete=groups<=kGqaSelectedCompleteGroups;
    if(groups<1 || groups>262144 || tokens<=0 || q.dtype!=DType::FP16 || q.ne[1]!=4 ||
       cache.dtype!=DType::I8 || cache.block_table.ne[0]>16384 ||
       (complete ? (tokens<64 || quads.data!=nullptr) :
        (groups<=kGqaShortScoreMaximumGroups || !shape(quads,DType::I32,kGqaSelectedCompleteGroups,tokens))))
        throw std::invalid_argument("prefill quads require wide H4 FP16 queries, complete INT8 KV and causal group IDs");
    attention_selected_impl<false,false,true>(q,positions,quads,scale,cache,workspace,out,stream,{},nullptr,groups);
#else
    throw std::invalid_argument("prefill quads require an SM70 build");
#endif
}

std::size_t gqa_attention_long_head_local_workspace_bytes(int index_elements, int query_rows, LongHeadLocalProfile profile) {
#ifdef NINFER_VOLTA_BUILD
    if (index_elements <= kGqaShortScoreMaximumGroups || query_rows < 1 || query_rows > 8)
        throw std::invalid_argument("long head-local GQA requires a long score envelope and T1..8");
    WorkspaceLayoutBuilder layout;
    if(profile!=LongHeadLocalProfile::Shared40 && profile!=LongHeadLocalProfile::PerQuery16 && profile!=LongHeadLocalProfile::MtpQueryUnion40)
        throw std::invalid_argument("unknown long head-local attention profile");
    (void)allocate_long_head_local(layout, query_rows, profile);
    const int pivot_rows = index_elements >= 8193 ? query_rows : 0;
    (void)allocate_long_selector(layout, index_elements / long_page4::tile + query_rows, query_rows, pivot_rows);
    return layout.peak_bytes(1);
#else
    return 0;
#endif
}

void gqa_attention_long_head_local(const Tensor& q, const Tensor& positions, const Tensor& scores,
    float scale, const PagedKVLayerView& cache, WorkspaceArena& workspace, Tensor& out,
    cudaStream_t stream, LongHeadLocalSelection selection, Tensor retained, LongHeadLocalProfile profile, const Tensor& gate) {
#ifdef NINFER_VOLTA_BUILD
    const int tokens = q.ne[2], groups = scores.ne[0], pages = cache.k_pages.ne[3];
    const bool reuse = selection == LongHeadLocalSelection::Reuse;
    const bool refresh = selection == LongHeadLocalSelection::Refresh;
    const bool fresh = selection == LongHeadLocalSelection::Fresh;
    const bool per_query=profile==LongHeadLocalProfile::PerQuery16;
    const bool mtp_union=profile==LongHeadLocalProfile::MtpQueryUnion40;
    if(gate.data && !shape(gate,DType::FP16,256,4,tokens))throw std::invalid_argument("long attention gate shape differs");
    if((!mtp_union && profile!=LongHeadLocalProfile::Shared40 && !per_query) || (per_query && !fresh))
        throw std::invalid_argument("per-query long attention requires fresh per-query selection");
    if (tokens < 1 || tokens > 8 || !shape(q, DType::FP16, 256, 4, tokens) ||
        !shape(out, DType::FP16, 256, 4, tokens) || !shape(positions, DType::I32, tokens) ||
        !(scale > 0) || !std::isfinite(scale) || cache.head_dim != 256 || cache.num_kv_heads != 1 ||
        cache.dtype != DType::I8 || cache.quant_group != 64 || pages <= 0 ||
        !plane(cache.k_pages, DType::I8, 256, 1, pages) || !plane(cache.v_pages, DType::I8, 256, 1, pages) ||
        !plane(cache.k_scale_pages, DType::FP16, 4, 1, pages) ||
        !plane(cache.v_scale_pages, DType::FP16, 4, 1, pages) ||
        cache.block_table.ne[0] <= 0 || cache.block_table.ne[0] > 16384 ||
        !shape(cache.block_table, DType::I32, cache.block_table.ne[0]) ||
        cache.read_indices.data || cache.read_table.data || cache.read_capacity ||
        (!reuse && (groups <= kGqaShortScoreMaximumGroups || groups > 262144 ||
                    !shape(scores, DType::FP32, groups, tokens))) ||
        (fresh ? retained.data != nullptr : !shape(retained, DType::I32, kGqaLongHeadLocalRetainedWords)) ||
        (!fresh && !refresh && !reuse))
        throw std::invalid_argument("long head-local GQA requires H4/KV1 FP16, complete INT8 G64 KV and valid selection state");

    auto scope = workspace.scope();
    const auto scratch = allocate_long_head_local(workspace, tokens, profile);
    const auto* position = static_cast<const int*>(positions.data);
    if(mtp_union && refresh && tokens>1){
        const int tiles=(groups+long_page4::tile-1)/long_page4::tile;
        auto selector_scope=workspace.scope();
        const auto selector=allocate_long_selector(workspace,tiles,1,groups>=8193?1:0);
        const auto* input=static_cast<const float*>(scores.data);
        const auto select_plan = [&]<bool Pivot>() {
            if constexpr(Pivot)
                long_page4::sample_pivot<long_page4::sample_count><<<1,long_page4::threads,0,stream>>>(
                    input,position,groups,selector.pivots,selector.counts);
            long_page4::coarse_histogram<Pivot><<<tiles,long_page4::threads,0,stream>>>(
                input,position,groups,selector.histograms,selector.pivots,selector.counts,selector.compacted);
            mtp_first_row_plan<Pivot><<<1,long_page4::threads,0,stream>>>(input,position,groups,
                selector.histograms,tiles,selector.counts,selector.compacted,tokens,
                scratch.plan,static_cast<int*>(retained.data));
        };
        if(selector.pivots)select_plan.template operator()<true>();
        else select_plan.template operator()<false>();
    }else if (reuse) {
        long_page4::plan_from_retained<<<1, long_page4::threads, 0, stream>>>(
            static_cast<const int*>(retained.data), position, tokens, scratch.plan);
    } else {
        launch_long_page4(scores, positions, scratch.plan, workspace, stream, true,
                          refresh ? static_cast<int*>(retained.data) : nullptr, per_query);
    }
    const LongHeadLocalArgs args{static_cast<const half*>(q.data),
        static_cast<const half*>(cache.k_scale_pages.data), static_cast<const half*>(cache.v_scale_pages.data),
        static_cast<const std::int8_t*>(cache.k_pages.data), static_cast<const std::int8_t*>(cache.v_pages.data),
        static_cast<const int*>(cache.block_table.data), scratch.plan, static_cast<half*>(out.data),
        scratch.numerators, scratch.statistics, tokens, scale * 1.4426950408889634F,static_cast<const half*>(gate.data)};
    if(per_query){
        long_head_local<16,true><<<dim3(4,16,tokens),256,0,stream>>>(args);
        merge_long_head_local<16,true><<<dim3(4,1,tokens),256,0,stream>>>(args);
    }else{
        long_head_local<40,false><<<dim3(4,long_head_local_splits),256,0,stream>>>(args);
        merge_long_head_local<40,false><<<dim3(4,tokens),256,0,stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    throw std::invalid_argument("long head-local GQA requires an SM70 build");
#endif
}

void gqa_attention_selected(const Tensor& q,const Tensor& positions,const Tensor& selected,
    float scale,const PagedKVLayerView& cache,WorkspaceArena& workspace,Tensor& out,cudaStream_t stream){
    if(q.ne[1]==8 && q.ne[2]<=6 && q.dtype==DType::FP16 && cache.dtype==DType::I8)
        attention_selected_impl<false,false,false,false,true>(q,positions,selected,scale,cache,workspace,out,stream);
    else attention_selected_impl<false>(q,positions,selected,scale,cache,workspace,out,stream);
}

void gqa_attention_short_batch(const std::array<ShortScoreLane,8>& lanes,WorkspaceArena& workspace,cudaStream_t stream){
#ifdef NINFER_VOLTA_BUILD
    auto scope=workspace.scope();
    Page4Batch batch{};
    const int groups=lanes[0].scores.data?lanes[0].scores.ne[0]:0;
    for(int i=0;i<8;++i){
        const auto& in=lanes[i];const auto& c=in.cache;
        const int pages=c.k_pages.ne[3];
        if(!shape(in.query,DType::FP16,256,4,8) || !shape(in.gate,DType::FP16,256,4,8) ||
           !shape(in.output,DType::FP16,256,4,8) || !shape(in.positions,DType::I32,8) ||
           (groups?groups>batch_page4_groups || !shape(in.scores,DType::FP32,groups,8):in.scores.data!=nullptr) ||
           c.dtype!=DType::I8 || c.quant_group!=64 || c.head_dim!=256 || c.num_kv_heads!=1 ||
           pages<=0 || c.block_table.ne[0]>16384 || !shape(c.block_table,DType::I32,c.block_table.ne[0]) ||
           !plane(c.k_pages,DType::I8,256,1,pages) || !plane(c.v_pages,DType::I8,256,1,pages) ||
           !plane(c.k_scale_pages,DType::FP16,4,1,pages) || !plane(c.v_scale_pages,DType::FP16,4,1,pages) ||
           c.read_capacity || c.read_indices.data || c.read_table.data)
            throw std::invalid_argument("invalid TP4 H4/T8 short attention batch");
        auto& l=batch.lane[i];
        l.query=static_cast<const __half*>(in.query.data);l.gate=static_cast<const __half*>(in.gate.data);
        l.output=static_cast<__half*>(in.output.data);
        l.selection=static_cast<const float*>(in.scores.data);l.positions=static_cast<const int*>(in.positions.data);
        l.table=static_cast<const int*>(c.block_table.data);
        l.k=static_cast<const std::int8_t*>(c.k_pages.data);l.v=static_cast<const std::int8_t*>(c.v_pages.data);
        l.ks=static_cast<const __half*>(c.k_scale_pages.data);l.vs=static_cast<const __half*>(c.v_scale_pages.data);
        l.plan=static_cast<unsigned long long*>(workspace.alloc_bytes(2*selected_page4_stride*8).data);
        l.partial=static_cast<double*>(workspace.alloc_bytes(splits*32*sizeof(ShortAttentionPartial<double>)).data);
        l.maximum=static_cast<float*>(workspace.alloc_bytes(32*sizeof(float)).data);
        l.scores=static_cast<float*>(workspace.alloc_bytes(batch_page4_score_words*sizeof(float)).data);
    }
    if(groups)batch_cutoff<<<dim3(8,8),256,0,stream>>>(batch,groups);
    batch_plan<<<dim3(2,8),256,0,stream>>>(batch,groups);
    batch_attention<true><<<dim3(16,4,splits),128,(32*264+32*264+40)*2+64,stream>>>(batch);
    batch_maximum<<<dim3(8,8),128,0,stream>>>(batch);
    batch_attention<false><<<dim3(16,8,splits),128,(264+32*40+32*40)*2+64,stream>>>(batch);
    batch_merge<<<dim3(4,8,8),256,0,stream>>>(batch);
    CUDA_CHECK(cudaGetLastError());
#else
    throw std::invalid_argument("TP4 short attention batch requires SM70");
#endif
}

void gqa_attention_short_scores(const Tensor& q,const Tensor& positions,const Tensor& scores,
    float scale,const PagedKVLayerView& cache,WorkspaceArena& workspace,Tensor& out,cudaStream_t stream,
    const Tensor& gate){
#ifdef NINFER_VOLTA_BUILD
    if(q.ne[1]!=4 || q.ne[2]>8 || q.dtype!=DType::FP16 || cache.dtype!=DType::I8 ||
       cache.block_table.ne[0]>16384 || (gate.data && !shape(gate,DType::FP16,256,4,q.ne[2])) ||
       (scores.data && (scores.ne[0]<1 || scores.ne[0]>kGqaShortScoreMaximumGroups ||
                        !shape(scores,DType::FP32,scores.ne[0],q.ne[2]))))
        throw std::invalid_argument("short-score attention requires SM70 H4 FP16 and a bounded Q8 cache");
    attention_selected_impl<true>(q,positions,scores,scale,cache,workspace,out,stream,gate);
#else
    throw std::invalid_argument("short-score attention requires an SM70 build");
#endif
}

void gqa_attention_short_grouped_h8(const Tensor& q,const Tensor& positions,const Tensor& scores,
    float scale,const PagedKVLayerView& cache,WorkspaceArena& workspace,Tensor& out,cudaStream_t stream){
#ifdef NINFER_VOLTA_BUILD
    const int tokens=q.ne[2];
    if(q.ne[1]!=8 || tokens<1 || tokens>6 || q.dtype!=DType::FP16 || cache.dtype!=DType::I8 ||
       cache.block_table.ne[0]>16384 ||
       (scores.data && (scores.ne[0]<1 || scores.ne[0]>kGqaShortScoreMaximumGroups ||
                        !shape(scores,DType::FP32,scores.ne[0],tokens)))){
        throw std::invalid_argument("short grouped H8 attention requires SM70 H8 FP16 and complete INT8-G64 KV");
    }
    attention_selected_impl<false,false,false,true>(q,positions,scores,scale,cache,workspace,out,stream);
#else
    throw std::invalid_argument("short grouped H8 attention requires an SM70 build");
#endif
}

void copy_short_dense_kv_image(const PagedKVLayerView& cache,const Tensor& positions,
    const Tensor& image,cudaStream_t stream){
#ifdef NINFER_VOLTA_BUILD
    const int tokens=positions.ne[0],pages=cache.k_pages.ne[3];
    if(tokens<1 || !shape(positions,DType::I32,tokens) ||
       !shape(image,DType::FP16,256,kGqaShortDensePositionLimit,2) ||
       cache.dtype!=DType::I8 || cache.head_dim!=256 || cache.num_kv_heads!=1 ||
       cache.quant_group!=kGqaKvQuantGroup || pages<=0 ||
       !plane(cache.k_pages,DType::I8,256,1,pages) || !plane(cache.v_pages,DType::I8,256,1,pages) ||
       !plane(cache.k_scale_pages,DType::FP16,4,1,pages) || !plane(cache.v_scale_pages,DType::FP16,4,1,pages) ||
       cache.block_table.ne[0]<=0 || !shape(cache.block_table,DType::I32,cache.block_table.ne[0]) ||
       cache.read_indices.data || cache.read_table.data || cache.read_capacity)
        throw std::invalid_argument("dense short attention image requires positions and complete single-head INT8-G64 KV");
    copy_dense_kv_image_rows<<<tokens,64,0,stream>>>(
        static_cast<const std::int8_t*>(cache.k_pages.data),static_cast<const __half*>(cache.k_scale_pages.data),
        static_cast<const std::int8_t*>(cache.v_pages.data),static_cast<const __half*>(cache.v_scale_pages.data),
        static_cast<const int*>(cache.block_table.data),static_cast<__half*>(image.data),
        static_cast<const int*>(positions.data));
    CUDA_CHECK(cudaGetLastError());
#else
    throw std::invalid_argument("dense short attention image requires an SM70 build");
#endif
}

void gqa_attention_short_dense(const Tensor& q,const Tensor& positions,float scale,
    const PagedKVLayerView& cache,const Tensor& image,WorkspaceArena& workspace,Tensor& out,cudaStream_t stream,
    const Tensor& gate){
#ifdef NINFER_VOLTA_BUILD
    if(q.ne[1]!=4 || q.ne[2]>8 || q.dtype!=DType::FP16 || cache.dtype!=DType::I8 ||
       cache.block_table.ne[0]>16384 || !shape(image,DType::FP16,256,kGqaShortDensePositionLimit,2) || (gate.data && !shape(gate,DType::FP16,256,4,q.ne[2])))
        throw std::invalid_argument("short dense attention requires SM70 H4 FP16 and a bounded Q8 cache");
    attention_selected_impl<true,true>(q,positions,{},scale,cache,workspace,out,stream,gate,static_cast<const __half*>(image.data));
#else
    throw std::invalid_argument("short dense attention requires an SM70 build");
#endif
}
} // namespace ninfer::ops
