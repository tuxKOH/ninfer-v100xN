// SPDX-License-Identifier: Apache-2.0
// The register QK/softmax/PV mapping below adapts 1Cat-vLLM v1.6.0's
// flashnext_prefill_sm70.cu (Copyright contributors to the vLLM project).
// NInfer supplies deterministic selected-page union, original Q8-G64 decoding,
// partial query groups, paged addressing and short-query split publication.
#pragma once

constexpr int selected_page4_queries=8;
constexpr int selected_page4_entries=selected_page4_queries*515;
constexpr int selected_page4_group_bits=18;
constexpr unsigned selected_page4_group_mask=(1U<<selected_page4_group_bits)-1;
constexpr int selected_page4_header=splits+2;
constexpr int selected_page4_stride=selected_page4_entries+selected_page4_header;

// Sort the at-most 512 aligned quads and three tail entries per query. The
// merged pages use fixed logical-page buckets, then ascending page order,
// independent of query grouping and thread/atomic scheduling. A first QK pass
// supplies one global maximum per query/head. Every second-pass FP16
// probability therefore has the same scale across prefill and decode calls.
// A non-grouped selection remains valid for the Op and uses its direct route.
template<bool Resident>
__global__ void selected_page4_plan(const int* selected,const int* positions,
                                  unsigned long long* plan,int tokens,const int* logical_table,
                                  int logical_pages){
    constexpr int items=17,capacity=256*items;
    using Sort=cub::BlockRadixSort<unsigned long long,256,items>;
    using Scan=cub::BlockScan<int,256>;
    union Storage {
        typename Sort::TempStorage sort;
        unsigned long long words[capacity];
        typename Scan::TempStorage scan;
    };
    __shared__ Storage shared;
    __shared__ int invalid;
    const int tid=threadIdx.x,first=blockIdx.x*selected_page4_queries-(positions[0]&7);
    // At the measured 2K/7685 frontiers a direct page-number table avoids
    // sorting repeated query pages. Larger positions retain the bounded sort.
    constexpr int direct_groups=2048;
    const bool direct=positions[0]+tokens<=direct_groups*4;
    auto* masks=reinterpret_cast<unsigned*>(shared.words);
    auto* counts=masks+direct_groups;
    if(tid==0)invalid=0;
    if(direct)for(int group=tid;group<direct_groups;group+=256)masks[group]=0;
    __syncthreads();
    unsigned long long keys[items];
#pragma unroll
    for(int i=0;i<items;++i){
        const int index=tid*items+i,local=index/515,slot=index%515,token=first+local;
        keys[i]=~0ULL;
        if(local>=selected_page4_queries || token<0 || token>=tokens)continue;
        if(positions[token]!=positions[0]+token){atomicOr(&invalid,1);continue;}
        const int* row=selected+static_cast<std::int64_t>(token)*2051;
        unsigned mask=0;int group=-1;
        if(slot<512){
            const int a=row[slot*4],b=row[slot*4+1],c=row[slot*4+2],d=row[slot*4+3];
            if(a<0 && b<0 && c<0 && d<0)continue;
            if(a<0 || (a&3) || b!=a+1 || c!=a+2 || d!=a+3){
                atomicOr(&invalid,1);continue;
            }
            group=a/4;
#pragma unroll
            for(int j=0;j<4;++j)if(a+j<=positions[token])mask|=1U<<j;
        }else{
            const int position=row[2048+slot-512];
            if(position<0 || position>positions[token])continue;
            group=position/4;mask=1U<<(position&3);
        }
        if(mask){
            if constexpr (Resident) {
                const int page=(group*4)>>kPagedKVPageShift;
                if(page>=logical_pages || logical_table[page]<0)continue;
            }
            const unsigned ordered=(static_cast<unsigned>(group%splits)<<selected_page4_group_bits)|group;
            const unsigned query_mask=mask<<(local*4);
            if(direct)atomicOr(masks+group,query_mask);
            else keys[i]=(static_cast<unsigned long long>(ordered)<<32)|query_mask;
        }
    }
    __syncthreads();
    if(invalid){
        if(tid==0)plan[static_cast<std::int64_t>(blockIdx.x)*selected_page4_stride]=~0ULL;
        return;
    }
    if(direct){
        const int warp=tid/32,lane=tid&31;
        for(int bucket=warp;bucket<splits;bucket+=8){
            int count=0;
            for(int first=0;first*17+bucket<direct_groups;first+=32){
                const int group=(first+lane)*splits+bucket;
                const unsigned live=__ballot_sync(0xffffffffU,group<direct_groups && masks[group]!=0);
                count+=__popc(live);
            }
            if(lane==0)counts[bucket]=count;
        }
        __syncthreads();
        auto* destination=plan+static_cast<std::int64_t>(blockIdx.x)*selected_page4_stride;
        if(tid==0){
            int total=0;for(int b=0;b<splits;++b){destination[1+b]=total;total+=counts[b];}
            destination[0]=total;destination[1+splits]=total;
        }
        __syncthreads();
        for(int bucket=warp;bucket<splits;bucket+=8){
            int offset=static_cast<int>(destination[1+bucket]);
            for(int first=0;first*splits+bucket<direct_groups;first+=32){
                const int group=(first+lane)*splits+bucket;
                const unsigned mask=group<direct_groups?masks[group]:0U;
                const unsigned live=__ballot_sync(0xffffffffU,mask!=0);
                if(mask){
                    const int slot=offset+__popc(live&((1U<<lane)-1));
                    const unsigned ordered=(bucket<<selected_page4_group_bits)|group;
                    destination[selected_page4_header+slot]=(static_cast<unsigned long long>(ordered)<<32)|mask;
                }
                offset+=__popc(live);
            }
        }
        return;
    }
    Sort(shared.sort).Sort(keys,32,64);
    __syncthreads();
#pragma unroll
    for(int i=0;i<items;++i)shared.words[tid*items+i]=keys[i];
    __syncthreads();
    int count=0;
#pragma unroll
    for(int i=0;i<items;++i){
        const int index=tid*items+i;
        const unsigned group=static_cast<unsigned>(keys[i]>>32);
        if(group==0xffffffffU || (index+1<capacity && (shared.words[index+1]>>32)==group))continue;
        unsigned mask=static_cast<unsigned>(keys[i]);
        for(int j=index-1;j>=0 && (shared.words[j]>>32)==group;--j)
            mask|=static_cast<unsigned>(shared.words[j]);
        keys[count++]=(static_cast<unsigned long long>(group)<<32)|mask;
    }
    __syncthreads();
    int offset=0,total=0;
    Scan(shared.scan).ExclusiveSum(count,offset,total);
    auto* destination=plan+static_cast<std::int64_t>(blockIdx.x)*selected_page4_stride;
    if(tid<selected_page4_header)destination[tid]=0;
    __syncthreads();
    for(int i=0;i<count;++i)destination[selected_page4_header+offset+i]=keys[i];
    __syncthreads();
    for(int i=0;i<count;++i){
        const int index=offset+i;
        const unsigned bucket=static_cast<unsigned>(keys[i]>>(32+selected_page4_group_bits));
        if(index==0 || (destination[selected_page4_header+index-1]>>(32+selected_page4_group_bits))!=bucket)
            destination[1+bucket]=index+1;
    }
    __syncthreads();
    if(tid==0){
        destination[0]=total;int next=total;
        destination[1+splits]=total;
        for(int b=splits-1;b>=0;--b){
            if(destination[1+b])next=static_cast<int>(destination[1+b])-1;
            destination[1+b]=next;
        }
    }
}

__device__ unsigned short_score_word(float score) {
    return score == 0.F ? 0U : __float_as_uint(score);
}

__device__ unsigned long long short_score_key(unsigned word, int group) {
    return (static_cast<unsigned long long>(word) << 32) | (0xffffffffU - group);
}

// Publish only the last admitted key. Stable descending order keeps each
// eligible zero before padding and prefers the lower group index on ties.
struct Page4Lane {
    const __half *query,*gate,*ks,*vs;
    const std::int8_t *k,*v;
    const int *positions,*table;
    const float* selection;
    __half* output;
    unsigned long long* plan;
    double* partial;
    float *maximum,*scores;
};
struct Page4Batch {Page4Lane lane[8];};

// A C8 lane has at most 1024 complete groups plus one partial group.
// Ascending quad IDs use bucket g % 17. Reserve full eight-quad MMA tiles
// in each bucket so both passes can use the same per-thread fragments.
constexpr int batch_page4_groups = 1024;
constexpr int batch_page4_tiles = (batch_page4_groups + 1 + 8*splits - 1)/(8*splits);
constexpr int batch_page4_tile_words = 128*8;
constexpr int batch_page4_score_words = 2*splits*batch_page4_tiles*batch_page4_tile_words;

template<int Items>
__device__ __forceinline__ void short_selection_cutoff_body(const float* scores, const int* positions,
                                       unsigned long long* cutoffs, int groups) {
    using Sort = cub::BlockRadixSort<unsigned, 256, Items, int>;
    __shared__ typename Sort::TempStorage storage;
    const int token = blockIdx.x, tid = threadIdx.x;
    const int complete = (positions[token] + 1) / 4;
    if (complete <= kGqaSelectedCompleteGroups) {
        if (tid == 0) cutoffs[token] = 0;
        return;
    }
    unsigned keys[Items];
    int ids[Items];
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int group = tid * Items + i;
        keys[i] = group < complete && group < groups ?
            short_score_word(scores[token * groups + group]) : 0;
        ids[i] = group;
    }
    Sort(storage).SortDescending(keys, ids);
    constexpr int last = kGqaSelectedCompleteGroups - 1;
    if (tid == last / Items) cutoffs[token] = short_score_key(keys[last % Items], ids[last % Items]);
}
template<int Items>
__global__ void short_selection_cutoff(const float* scores, const int* positions,
                                       unsigned long long* cutoffs, int groups) {
    short_selection_cutoff_body<Items>(scores,positions,cutoffs,groups);
}

// Assemble the same ascending quad IDs inside each of the original 17
// buckets. A query's nibble records complete-group membership or a partial
// causal tail. The score order never participates in Page4 QK or PV.
template<int MaximumGroups>
__device__ __forceinline__ void short_page4_plan_body(const float* scores, const int* positions,
                                const unsigned long long* cutoffs, unsigned long long* plan,
                                int groups, int tokens) {
    constexpr int segments = MaximumGroups / (32 * splits) + 1;
    __shared__ unsigned masks[MaximumGroups + 1];
    __shared__ unsigned long long thresholds[selected_page4_queries];
    __shared__ int complete[selected_page4_queries], tail[selected_page4_queries], counts[splits];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int first = blockIdx.x * selected_page4_queries - (positions[0] & 7);
    const int start = max(0, -first), end = min(selected_page4_queries, tokens - first);
    auto* output = plan + blockIdx.x * selected_page4_stride;
    if (start >= end) {
        if (tid < selected_page4_header) output[tid] = 0;
        return;
    }
    const int last_group = positions[first + end - 1] / 4;
    if (tid >= start && tid < end) {
        const int count = positions[first + tid] + 1;
        complete[tid] = count / 4;
        tail[tid] = (1U << (count % 4)) - 1U;
        thresholds[tid] = cutoffs ? cutoffs[first + tid] : 0;
    }
    __syncthreads();
    for (int group = tid; group <= last_group; group += 256) {
        unsigned mask = 0;
        for (int query = start; query < end; ++query) {
            unsigned selected = 0;
            if (group < complete[query]) {
                const auto threshold = thresholds[query];
                if (!threshold || short_score_key(
                    short_score_word(scores[(first + query) * groups + group]), group) >= threshold) {
                    selected = 15;
                }
            } else if (group == complete[query]) {
                selected = tail[query];
            }
            mask |= selected << (query * 4);
        }
        masks[group] = mask;
    }
    __syncthreads();
    unsigned live[(splits + 7) / 8][segments];
    for (int b = warp, i = 0; b < splits; b += 8, ++i) {
        int count = 0;
#pragma unroll
        for (int segment = 0; segment < segments; ++segment) {
            const int group = b + (lane + segment * 32) * splits;
            live[i][segment] = __ballot_sync(0xffffffffU, group <= last_group && masks[group]);
            count += __popc(live[i][segment]);
        }
        if (lane == 0) counts[b] = count;
    }
    __syncthreads();
    if (tid == 0) {
        int total = 0;
        for (int b = 0; b < splits; ++b) {
            output[b+1] = total;
            total += counts[b];
        }
        output[0] = total;
        output[splits+1] = total;
    }
    __syncthreads();
    for (int b = warp, i = 0; b < splits; b += 8, ++i) {
        int offset = output[b+1];
#pragma unroll
        for (int segment = 0; segment < segments; ++segment) {
            const unsigned active = live[i][segment];
            if ((active >> lane) & 1U) {
                const int group = b + (lane + segment * 32) * splits;
                const unsigned word = (b << selected_page4_group_bits) | group;
                const int slot = offset + __popc(active & ((1U << lane)-1));
                output[selected_page4_header + slot] =
                    (static_cast<unsigned long long>(word) << 32) | masks[group];
            }
            offset += __popc(active);
        }
    }
}
template<int MaximumGroups>
__global__ void short_page4_plan(const float* scores, const int* positions,
                                const unsigned long long* cutoffs, unsigned long long* plan,
                                int groups, int tokens) {
    short_page4_plan_body<MaximumGroups>(scores,positions,cutoffs,plan,groups,tokens);
}

__device__ __forceinline__ void selected_page4_mma_rr(float (&c)[8],unsigned a0,unsigned a1,
                                                    unsigned b0,unsigned b1){
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7])
        : "r"(a0),"r"(a1),"r"(b0),"r"(b1));
}

// TP4's default-off FP16 attention profile uses the native exponent unit for
// nonpositive softmax offsets. The global maximum, masks, FP16 probabilities,
// FP32 PV and FP64 denominator retain their existing boundaries.
template<int G>
__device__ __forceinline__ float selected_page4_exp(float value){
    if constexpr(G==4){
        float result;
        asm("ex2.approx.ftz.f32 %0,%1;":"=f"(result):"f"(value));
        return result;
    }
    else return exp2f(value);
}

template <int G,int KvHeads,bool MaximumOnly,int Dim=256,int MaximumParts=1,bool Dense=false,
          int ValueWarps=1,bool CacheH8=false,bool BatchFragments=false,bool WideFragments=false>
__device__ __forceinline__ void selected_page4_attention_body(const __half* __restrict__ q,
    const int* __restrict__ positions,
    const std::int8_t* __restrict__ k_cache,const std::int8_t* __restrict__ v_cache,
    const __half* __restrict__ k_scales,const __half* __restrict__ v_scales,
    const int* __restrict__ table,const unsigned long long* __restrict__ plan,
    double* __restrict__ partial,const float* __restrict__ global_max,float* __restrict__ scores,int tokens,int heads,
    float log2_scale,const __half* dense_kv,int group_idx) {
  constexpr int kThreads = (G == 8) ? 256 : 128;
  constexpr int kQRows = 8 * G;  // 64 for G=8, 32 for G=4
  constexpr int kStrideD = 264;  // Q remains the original 256-wide image
  constexpr int kKvStride=Dim+8,output_blocks=Dim/(32*ValueWarps);
  static_assert(ValueWarps==1 || (Dense && G==4 && Dim==64 && !MaximumOnly));
  static_assert(Dim==256 || ((G==4 || CacheH8) && !MaximumOnly));
  constexpr int kStrideP = 40;   // 32 + 8 halves
  constexpr int kKvU4PerThread = (32 * (Dim/8)) / kThreads;  // 4 (G=8) or 8 (G=4)
  constexpr bool cached_scores=G==4 || CacheH8;
  static_assert(MaximumParts==1 || (MaximumOnly && (G==4 || CacheH8) && KvHeads==1 && Dim==256));
  constexpr int tile_pages=8;
  constexpr int page_step=tile_pages*MaximumParts;
  constexpr bool needs_qk=MaximumOnly || !cached_scores;

  struct SmemQsaV2 {
    __half Q[needs_qk?kQRows:1][kStrideD];
    __half KV[32][kKvStride];
    __half P[MaximumOnly?1:kQRows][kStrideP];
    uint32_t masks[8];
    int32_t pages[8];
  };
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& smem = *reinterpret_cast<SmemQsaV2*>(smem_raw);


  // Partitioned QK uses blockIdx.y for workers over the same KV head.
  const int head_tile = MaximumParts==1?static_cast<int>(blockIdx.y):0;
  const int kv_h = head_tile/(256/Dim);
  const int first_output_block=(head_tile%(256/Dim))*(Dim/32);
  const int maximum_part=MaximumParts==1?0:static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid=tid>>5;
  const int query_warp=wid/ValueWarps;
  const int value_offset=(wid%ValueWarps)*output_blocks;
  // A pair of warps shares the same FP16 probabilities and owns adjacent PV columns.
  const bool write_probabilities=wid%ValueWarps==0;
  const int q_tok_base = Dense ? 0 : group_idx * 8 - (positions[0] & 7);
  static_assert(!BatchFragments || (G==4 && KvHeads==1 && !Dense && ValueWarps==1 &&
      (MaximumOnly ? Dim==256 && MaximumParts==4 : Dim==32 && MaximumParts==1)));
  // With absolutely aligned query tiles a warp owns two consecutive tokens.
  // Skip empty pairs in both passes. They still join every CTA-wide KV load.
  const int pair_start=q_tok_base+query_warp*2;
  const bool live_warp=(!BatchFragments || (pair_start<tokens && pair_start+1>=0)) &&
      (ValueWarps==1 || query_warp*2<tokens) &&
      (MaximumOnly || G!=8 || !CacheH8 ||
       (q_tok_base+query_warp>=0 && q_tok_base+query_warp<tokens));
  const int q_head_base = kv_h * G;
  const int total_q_heads = heads;
  const int first_query = max(0, -q_tok_base);
  const int end_query = min(8, tokens - q_tok_base);
  const bool live_queries = first_query < end_query;
  int first_position = 0, last_position = -1;
  int bucket_first, page_last;
  const auto* group_plan = plan;
  if constexpr(Dense){
    if(live_queries){
      first_position = positions[q_tok_base + first_query];
      last_position = positions[q_tok_base + end_query - 1];
    }
    const int pages = (last_position + 4) / 4;
    const int bucket = blockIdx.z;
    const int length = pages / splits;
    const int extra = pages % splits;
    bucket_first = bucket * length + min(bucket, extra);
    page_last = bucket_first + length + (bucket < extra);
  }else{
    group_plan += static_cast<std::int64_t>(group_idx) * selected_page4_stride;
    if(static_cast<int>(group_plan[0]) < 0)return;
    bucket_first = static_cast<int>(group_plan[1 + blockIdx.z]);
    page_last = static_cast<int>(group_plan[2 + blockIdx.z]);
  }
  const int page_first = bucket_first + maximum_part * tile_pages;

  if constexpr(MaximumParts>1){
    // Empty chunks still publish a neutral maximum for each live query/head.
    // The existing PV scratch has a separate lifetime after the max merge.
    if(page_first>=page_last){
      if(tid<kQRows){
        const int token=q_tok_base+tid/G;
        if(token>=0 && token<tokens)
          reinterpret_cast<float*>(partial)[((token*heads+tid%G)*splits+blockIdx.z)*MaximumParts+maximum_part]=-1e30f;
      }
      return;
    }
  }

  // 1. Load Q[8*G][256] once into SMEM
  constexpr int kQU4 = kQRows * 32;
#pragma unroll
  for (int i = 0; i < (needs_qk?kQU4/kThreads:0); ++i) {
    const int vid = tid + i * kThreads;
    const int qr = vid >> 5;
    const int dc8 = (vid & 31) * 8;
    const int q_loc = qr / G;
    const int h_loc = qr - q_loc * G;
    const int64_t q_off =
        (static_cast<int64_t>(q_tok_base + q_loc) * total_q_heads +
         (q_head_base + h_loc)) *
            256 +
        dc8;
    *reinterpret_cast<uint4*>(&smem.Q[qr][dc8]) = q_tok_base+q_loc>=0 && q_tok_base+q_loc<tokens?
        __ldg(reinterpret_cast<const uint4*>(q + q_off)):make_uint4(0,0,0,0);
  }

  const auto logical_quad = [&](int page){return (page - bucket_first) * splits + int(blockIdx.z);};
  const auto page_mask = [&](int page){
    if constexpr(Dense){
      const int first_key = logical_quad(page) * 4;
      if(first_key + 3 <= first_position){
        const unsigned after_first = 0xffffffffU << (4 * first_query);
        const unsigned before_end = 0xffffffffU >> (32 - 4 * end_query);
        return after_first & before_end;
      }
      unsigned mask = 0;
#pragma unroll
      for(int query=0;query<8;++query){
        const int visible = max(0, min(4, first_position + query - first_query + 1 - first_key));
        if(query >= first_query && query < end_query)
          mask |= ((1U << visible) - 1U) << (4 * query);
      }
      return mask;
    }else{
      return static_cast<unsigned>(__ldg(group_plan + selected_page4_header + page));
    }
  };
  auto prefetch_kv = [&](const std::int8_t* base,const __half* scales,
                         int page_base,uint4 (&regs)[kKvU4PerThread]) {
#pragma unroll
    for(int i=0;i<kKvU4PerThread;++i){
      const int vid=tid+i*kThreads,tok32=vid/(Dim/8),dc8=(vid%(Dim/8))*8+first_output_block*32,pi=page_base+(tok32>>2);
      uint4 val=make_uint4(0,0,0,0);
      if(pi<page_last){
        int position;
        bool visible;
        if constexpr(Dense){
          position = logical_quad(pi) * 4 + (tok32 & 3);
          visible = position <= last_position;
        }else{
          const auto entry = __ldg(group_plan + selected_page4_header + pi);
          position = (static_cast<unsigned>(entry >> 32) & selected_page4_group_mask) * 4 + (tok32 & 3);
          visible = (static_cast<unsigned>(entry) & (0x11111111U << (tok32 & 3))) != 0;
        }
        if(visible){
          if constexpr(Dense){
            constexpr int plane=MaximumOnly?0:256*kGqaShortDensePositionLimit;
            const auto* location=dense_kv+plane+position*256+dc8;
            val=__ldg(reinterpret_cast<const uint4*>(location));
          }else{
            const auto offset=paged_kv_element_offset<256,KvHeads>(table,kv_h,position,dc8);
            const auto codes=__ldg(reinterpret_cast<const uint2*>(base+offset));
            const unsigned lo=codes.x^0x80808080U,hi=codes.y^0x80808080U;
            const auto factor=__half2half2(__ldg(scales+offset/64));
            const auto restore=[&](unsigned encoded){
              const __half2 quant=__hsub2(*reinterpret_cast<const __half2*>(&encoded),__half2half2(__ushort_as_half(0x6480)));
              const auto pair=__hmul2(quant,factor);
              return *reinterpret_cast<const unsigned*>(&pair);
            };
            val=make_uint4(restore(__byte_perm(lo,0x64646464U,0x4140)),
                restore(__byte_perm(lo,0x64646464U,0x4342)),
                restore(__byte_perm(hi,0x64646464U,0x4140)),
                restore(__byte_perm(hi,0x64646464U,0x4342)));
          }
        }
      }
      regs[i]=val;
    }
  };
  auto store_kv = [&](const uint4(&regs)[kKvU4PerThread]) {
#pragma unroll
    for (int i = 0; i < kKvU4PerThread; ++i) {
      const int vid = tid + i * kThreads;
      const int tok32 = vid/(Dim/8);
      const int dc8 = (vid%(Dim/8))*8;
      *reinterpret_cast<uint4*>(&smem.KV[tok32][dc8]) = regs[i];
    }
  };

  uint4 kv_regs[kKvU4PerThread];
  if (page_first < page_last) {
    if constexpr(needs_qk){
      prefetch_kv(k_cache,k_scales,page_first,kv_regs);
      store_kv(kv_regs);
    }
    if (tid < 8) {
      smem.masks[tid] = (page_first+tid < page_last) ? page_mask(page_first+tid) : 0u;
    }
  }
  __syncthreads();

  const int mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int r0 = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int r2 = r0 + 2;
  const int c_lo = quad * 8 + (lane & 2);
  const int c_hi = c_lo + 4;
  const int p_lo = c_lo >> 2;
  const int p_hi = c_hi >> 2;
  const int b_lo = c_lo & 3;
  const int q_loc_w = (G == 8) ? wid : (query_warp * 2 + (lane >> 4));
  const int qr_w = query_warp * 8 + mma_row;
  const int kn_w = quad * 8 + mma_row;
  const int vk = lane & 3;
  const int vn_off = quad * 8 + ((lane & 16) ? 4 : 0);

  const int qr0=query_warp*8+r0,qr2=query_warp*8+r2;
  const int token0=q_tok_base+qr0/G,token2=q_tok_base+qr2/G;
  float rmax0=-1e30f,rmax2=-1e30f;
  if constexpr(!MaximumOnly){
    if(token0>=0 && token0<tokens)rmax0=global_max[static_cast<std::int64_t>(token0)*heads+q_head_base+qr0%G];
    if(token2>=0 && token2<tokens)rmax2=global_max[static_cast<std::int64_t>(token2)*heads+q_head_base+qr2%G];
  }
  double rsum0=0.,rsum2=0.;
  float O[output_blocks][8] = {};

  for (int page_base=page_first;page_base<page_last;page_base+=page_step) {
    // Issue V[t] HBM loads BEFORE Q@K[t]^T so HBM latency overlaps 100% with
    // HMMA!
    if constexpr(!MaximumOnly)prefetch_kv(v_cache,v_scales,page_base,kv_regs);

    // 2. Q @ K^T ([8, 256] @ [256, 32] per warp)
    if (write_probabilities && live_warp) {
      float s[8] = {};
      if constexpr(needs_qk){
#pragma unroll 4
        for (int k = 0; k < 256; k += 8) {
          const uint4 qa = *reinterpret_cast<const uint4*>(&smem.Q[qr_w][k]);
          const uint4 kb = *reinterpret_cast<const uint4*>(&smem.KV[kn_w][k]);
          volta_mma_qp_n(s, qa.x, qa.y, kb.x, kb.y);
          volta_mma_qp_n(s, qa.z, qa.w, kb.z, kb.w);
        }
      }
      if constexpr(WideFragments){
        static_assert(G==4 && KvHeads==1 && Dim==256 && !Dense && !BatchFragments && ValueWarps==1);
        // Both passes visit the same plan with the same warp mapping. A
        // quadpair keeps its four FP32 words together for each selected
        // page. No padding or capacity assumptions about long histories.
        const auto exchange=[&](int page,int first){
          if(page>=page_last)return;
          const int lane_in_quadpair=(lane&3)+((lane&16)>>2);
          auto* group_scores=reinterpret_cast<float4*>(scores)+
              (static_cast<std::int64_t>(group_idx)*selected_page4_entries+page)*32;
          auto& slot=group_scores[wid*8+lane_in_quadpair];
          if constexpr(MaximumOnly){
            slot=make_float4(s[first],s[first+1],s[first+2],s[first+3]);
          }else{
            const auto values=slot;
            s[first]=values.x;s[first+1]=values.y;s[first+2]=values.z;s[first+3]=values.w;
          }
        };
        exchange(page_base+p_lo,0);
        exchange(page_base+p_hi,4);
      }else if constexpr(BatchFragments){
        // QK and all eight PV workers have identical warp and MMA lane maps.
        // Keep the eight FP32 accumulators in two contiguous float4 planes.
        // The tail of a tile is zero-filled by prefetch_kv and still masked.
        const int tile=(group_idx*splits+int(blockIdx.z))*batch_page4_tiles+
            (page_base-bucket_first)/tile_pages;
        auto* fragment=reinterpret_cast<float4*>(scores+tile*batch_page4_tile_words)+tid;
        if constexpr(MaximumOnly){
          fragment[0]=make_float4(s[0],s[1],s[2],s[3]);
          fragment[kThreads]=make_float4(s[4],s[5],s[6],s[7]);
        }else{
          const auto lo=fragment[0],hi=fragment[kThreads];
          s[0]=lo.x;s[1]=lo.y;s[2]=lo.z;s[3]=lo.w;
          s[4]=hi.x;s[5]=hi.y;s[6]=hi.z;s[7]=hi.w;
        }
      }else if constexpr(cached_scores){
        // One raw QK image per union quad and query/head. Both passes visit
        // precisely the same immutable plan. Padding beyond this bucket is
        // masked without reading or writing an uninitialized score slot.
        const auto at=[&](int page,int row){return
            ((static_cast<std::int64_t>(group_idx)*selected_page4_entries+page)*kQRows+row)*4+b_lo;};
        const auto exchange=[&](int page,int row,int lo,int hi){
          if(page>=page_last)return;
          if constexpr(MaximumOnly)*reinterpret_cast<float2*>(scores+at(page,row))=make_float2(s[lo],s[hi]);
          else{
            const float2 value=*reinterpret_cast<const float2*>(scores+at(page,row));
            s[lo]=value.x;s[hi]=value.y;
          }
        };
        exchange(page_base+p_lo,qr0,0,1);
        exchange(page_base+p_lo,qr2,2,3);
        exchange(page_base+p_hi,qr0,4,5);
        exchange(page_base+p_hi,qr2,6,7);
      }

      // 3. Exact 32-bit page4 mask + register-only online softmax
      const uint32_t m_lo = (smem.masks[p_lo] >> (q_loc_w * 4)) & 0xFu;
      const uint32_t m_hi = (smem.masks[p_hi] >> (q_loc_w * 4)) & 0xFu;
      const bool vc0 = (m_lo >> (b_lo + 0)) & 1u;
      const bool vc1 = (m_lo >> (b_lo + 1)) & 1u;
      const bool vc4 = (m_hi >> (b_lo + 0)) & 1u;
      const bool vc5 = (m_hi >> (b_lo + 1)) & 1u;

      const float s0 = vc0 ? (s[0] * log2_scale) : -1e30f;
      const float s1 = vc1 ? (s[1] * log2_scale) : -1e30f;
      const float s4 = vc4 ? (s[4] * log2_scale) : -1e30f;
      const float s5 = vc5 ? (s[5] * log2_scale) : -1e30f;
      const float s2 = vc0 ? (s[2] * log2_scale) : -1e30f;
      const float s3 = vc1 ? (s[3] * log2_scale) : -1e30f;
      const float s6 = vc4 ? (s[6] * log2_scale) : -1e30f;
      const float s7 = vc5 ? (s[7] * log2_scale) : -1e30f;

      float cur_m0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
      float cur_m2 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
      cur_m0 = fmaxf(cur_m0, __shfl_xor_sync(0xffffffffu, cur_m0, 2));
      cur_m0 = fmaxf(cur_m0, __shfl_xor_sync(0xffffffffu, cur_m0, 4));
      cur_m0 = fmaxf(cur_m0, __shfl_xor_sync(0xffffffffu, cur_m0, 8));
      cur_m2 = fmaxf(cur_m2, __shfl_xor_sync(0xffffffffu, cur_m2, 2));
      cur_m2 = fmaxf(cur_m2, __shfl_xor_sync(0xffffffffu, cur_m2, 4));
      cur_m2 = fmaxf(cur_m2, __shfl_xor_sync(0xffffffffu, cur_m2, 8));

      if constexpr(MaximumOnly){
        rmax0=fmaxf(rmax0,cur_m0);rmax2=fmaxf(rmax2,cur_m2);
      }else{
        const bool has0 = (cur_m0 > -1e29f);
        const bool has2 = (cur_m2 > -1e29f);
        const float new_m0=rmax0,new_m2=rmax2;
        constexpr float alpha0=1.F,alpha2=1.F;

        const float p0 = (vc0 && has0) ? selected_page4_exp<G>(s0 - new_m0) : 0.0f;
        const float p1 = (vc1 && has0) ? selected_page4_exp<G>(s1 - new_m0) : 0.0f;
        const float p4 = (vc4 && has0) ? selected_page4_exp<G>(s4 - new_m0) : 0.0f;
        const float p5 = (vc5 && has0) ? selected_page4_exp<G>(s5 - new_m0) : 0.0f;
        const float p2 = (vc0 && has2) ? selected_page4_exp<G>(s2 - new_m2) : 0.0f;
        const float p3 = (vc1 && has2) ? selected_page4_exp<G>(s3 - new_m2) : 0.0f;
        const float p6 = (vc4 && has2) ? selected_page4_exp<G>(s6 - new_m2) : 0.0f;
        const float p7 = (vc5 && has2) ? selected_page4_exp<G>(s7 - new_m2) : 0.0f;

        double sum0 = (static_cast<double>(p0) + p1) + (static_cast<double>(p4) + p5);
        double sum2 = (static_cast<double>(p2) + p3) + (static_cast<double>(p6) + p7);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, 2);
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, 4);
        sum2 += __shfl_xor_sync(0xffffffffu, sum2, 8);

        rsum0 = rsum0 * alpha0 + sum0;
        rsum2 = rsum2 * alpha2 + sum2;
        rmax0 = new_m0;
        rmax2 = new_m2;

        *reinterpret_cast<__half2*>(&smem.P[query_warp * 8 + r0][c_lo]) =
            __floats2half2_rn(p0, p1);
        *reinterpret_cast<__half2*>(&smem.P[query_warp * 8 + r0][c_hi]) =
            __floats2half2_rn(p4, p5);
        *reinterpret_cast<__half2*>(&smem.P[query_warp * 8 + r2][c_lo]) =
            __floats2half2_rn(p2, p3);
        *reinterpret_cast<__half2*>(&smem.P[query_warp * 8 + r2][c_hi]) =
            __floats2half2_rn(p6, p7);

        if (alpha0 != 1.0f || alpha2 != 1.0f) {
#pragma unroll
          for (int db = 0; db < output_blocks; ++db) {
            O[db][0] *= alpha0;
            O[db][1] *= alpha0;
            O[db][4] *= alpha0;
            O[db][5] *= alpha0;
            O[db][2] *= alpha2;
            O[db][3] *= alpha2;
            O[db][6] *= alpha2;
            O[db][7] *= alpha2;
          }
        }
      }
    }
    // Keep the next K tile load and both barriers unconditional on pair
    // liveness. Every warp participates in filling shared KV.
    if constexpr(MaximumOnly){
      const int next=page_base+page_step;
      if(next<page_last){
        prefetch_kv(k_cache,k_scales,next,kv_regs);
        __syncthreads();store_kv(kv_regs);
        if(tid<8)smem.masks[tid]=next+tid<page_last?page_mask(next+tid):0U;
        __syncthreads();
      }
      continue;
    }

    // All warps finished reading K[t] -> commit prefetched V[t] to SMEM
    __syncthreads();
    store_kv(kv_regs);
    __syncthreads();

    // Issue K[t+1] HBM loads BEFORE P@V[t] so HBM overlaps 100% with P@V!
    const int next_pb = page_base + 8;
    if constexpr(needs_qk)if (next_pb < page_last) {
      prefetch_kv(k_cache,k_scales,next_pb,kv_regs);
    }

    // 4. O += P @ V ([8, 32] @ [32, 256] per warp via FN_MMA_884_RR)
    if(live_warp){
#pragma unroll 4
      for (int k = 0; k < 32; k += 4) {
        const uint2 pa =
            *reinterpret_cast<const uint2*>(&smem.P[query_warp * 8 + mma_row][k]);
        const int tv = k + vk;
#pragma unroll
        for (int db = 0; db < output_blocks; ++db) {
          const uint2 vb =
              *reinterpret_cast<const uint2*>(&smem.KV[tv][(value_offset+db)*32+vn_off]);
          selected_page4_mma_rr(O[db], pa.x, pa.y, vb.x, vb.y);
        }
      }
    }

    if (next_pb < page_last) {
      __syncthreads();
      if constexpr(needs_qk)store_kv(kv_regs);
      if (tid < 8) {
        const int pi = next_pb + tid;
        smem.masks[tid] = (pi < page_last) ? page_mask(pi) : 0u;
      }
      __syncthreads();
    }
  }

  if(!live_warp)return;

  // 5. Normalize & store output [M, total_q_heads, 256]
  const int ql0 = qr0 / G;
  const int hl0 = qr0 - ql0 * G;
  const int ql2 = qr2 / G;
  const int hl2 = qr2 - ql2 * G;
  const auto publish=[&](int query,int head,int d,float value,float maximum,double sum){
    const int token=q_tok_base+query;
    if(token<0 || token>=tokens)return;
    const auto split=(static_cast<std::int64_t>(token)*heads+head)*splits+blockIdx.z;
    if constexpr(MaximumOnly){
      if(d==0){
        if constexpr(MaximumParts==1)partial[split*record+256]=maximum;
        else reinterpret_cast<float*>(partial)[split*MaximumParts+maximum_part]=maximum;
      }
    }else if constexpr(Dense || WideFragments){
      auto& packed=reinterpret_cast<ShortAttentionPartial<float>*>(partial)[split];
      packed.value[d]=value;
      if(d==0){packed.maximum=maximum*0.6931471805599453F;packed.sum=sum;}
    }else{
      auto* destination=partial+split*record;
      destination[d]=value;
      // The shared merge consumes natural-log scores; this kernel's online
      // softmax uses base two. Publish the same maximum in the merge's units.
      if(d==0){destination[256]=maximum*0.6931471805599453F;destination[257]=sum;}
    }
  };
#pragma unroll
  for(int db=0;db<output_blocks;++db){
    const int d_lo=(first_output_block+value_offset+db)*32+c_lo,d_hi=(first_output_block+value_offset+db)*32+c_hi;
    publish(ql0,q_head_base+hl0,d_lo,O[db][0],rmax0,rsum0);
    publish(ql0,q_head_base+hl0,d_lo+1,O[db][1],rmax0,rsum0);
    publish(ql0,q_head_base+hl0,d_hi,O[db][4],rmax0,rsum0);
    publish(ql0,q_head_base+hl0,d_hi+1,O[db][5],rmax0,rsum0);
    publish(ql2,q_head_base+hl2,d_lo,O[db][2],rmax2,rsum2);
    publish(ql2,q_head_base+hl2,d_lo+1,O[db][3],rmax2,rsum2);
    publish(ql2,q_head_base+hl2,d_hi,O[db][6],rmax2,rsum2);
    publish(ql2,q_head_base+hl2,d_hi+1,O[db][7],rmax2,rsum2);
  }
}
template <int G,int KvHeads,bool MaximumOnly,int Dim=256,int MaximumParts=1,bool Dense=false,
          int ValueWarps=1,bool CacheH8=false,bool WideFragments=false>
__global__ __launch_bounds__(G==8?256:128,G==8?1:2)
void selected_page4_attention(const __half* __restrict__ q,
    const int* __restrict__ positions,
    const std::int8_t* __restrict__ k_cache,const std::int8_t* __restrict__ v_cache,
    const __half* __restrict__ k_scales,const __half* __restrict__ v_scales,
    const int* __restrict__ table,const unsigned long long* __restrict__ plan,
    double* __restrict__ partial,const float* __restrict__ global_max,float* __restrict__ scores,int tokens,int heads,
    float log2_scale,const __half* dense_kv) {
    selected_page4_attention_body<G,KvHeads,MaximumOnly,Dim,MaximumParts,Dense,ValueWarps,CacheH8,false,WideFragments>(q,positions,k_cache,v_cache,k_scales,v_scales,table,plan,partial,global_max,scores,tokens,heads,log2_scale,dense_kv,blockIdx.x);
}

__global__ void selected_page4_maximum(const double* partial,const unsigned long long* plan,const int* positions,
                                      float* maximum,int heads,int tokens){
    const int item=blockIdx.x*128+threadIdx.x;
    if(item>=heads*tokens || static_cast<int>(plan[((item/heads+(positions[0]&7))/selected_page4_queries)*selected_page4_stride])<0)return;
    const auto* row=partial+static_cast<std::int64_t>(item)*splits*record;
    float value=-1e30F;
    for(int s=0;s<splits;++s)value=fmaxf(value,static_cast<float>(row[s*record+256]));
    maximum[item]=value;
}

// A warp owns one query/head maximum and combines the independent QK tiles.
// Every tile retains the same FP32 score words and the original page index.
template<int MaximumParts>
__device__ __forceinline__ void selected_page4_partitioned_maximum_body(const float* partial,
                                                    float* maximum,int heads,int tokens){
    const int lane=threadIdx.x&31;
    const int row=blockIdx.x*4+threadIdx.x/32;
    if(row>=heads*tokens)return;
    constexpr int columns=splits*MaximumParts;
    const auto* input=partial+static_cast<std::int64_t>(row)*columns;
    float value=-1e30f;
#pragma unroll
    for(int at=lane;at<columns;at+=32)value=fmaxf(value,input[at]);
    for(int step=16;step;step>>=1)value=fmaxf(value,__shfl_down_sync(0xffffffffU,value,step));
    if(lane==0)maximum[row]=value;
}
template<int MaximumParts>
__global__ void selected_page4_partitioned_maximum(const float* partial,
                                                    float* maximum,int heads,int tokens){
    selected_page4_partitioned_maximum_body<MaximumParts>(partial,maximum,heads,tokens);
}
