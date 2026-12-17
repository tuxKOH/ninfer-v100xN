// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Adapted from 1Cat-vLLM v1.6.1,
// csrc/sm70_turbomind/ops/qsa_device_history_sm70.cu (sparse_m8).
#include "ninfer/ops/gqa_attention.h"
#include "core/device.h"
#include "core/layout.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops {
namespace {
#ifdef NINFER_VOLTA_BUILD
constexpr int D=256, KT=32, QLD=D+8, SLD=KT+4, OLD=D+4;
constexpr int HalfSplits=40, FloatSplits=32;
__device__ __forceinline__ float fast_exp2(float value){
    float result;
    asm("ex2.approx.ftz.f32 %0,%1;":"=f"(result):"f"(value));
    return result;
}
template<class Partial> struct DenseH1Args {
    const half *q,*k,*v;
    const int* positions;
    half* output;
    const half* gate;
    Partial* partial;
    float2* stats;
    int tokens;
    int heads;
    float scale_log2;
};

__device__ __forceinline__ void mma_rc(float (&c)[8], uint32_t a0, uint32_t a1,
                                       uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_rr(float (&c)[8], uint32_t a0, uint32_t a1,
                                       uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}


struct alignas(16) DenseH1Smem {
  union {
    half kvs[KT][QLD];
    float os[8][OLD];
  };
  float ss[8][8][SLD];
  half ps[8][KT];
  float al_r[8];
};

template<int Splits,class Partial>
__device__ __forceinline__ void dense_body(const DenseH1Args<Partial>& a) {
  __shared__ DenseH1Smem sm;
  constexpr bool fixed_split_tiles=std::is_same_v<Partial,float>;
  const int qh=blockIdx.x,split=blockIdx.y,nt=a.tokens;
  const int warp=threadIdx.x>>5,lane=threadIdx.x&31,c8=lane*8;
  const int keys=__ldg(a.positions+nt-1)+1;
  const int tiles=(keys+KT-1)/KT;
  const int active_splits=min(Splits,fixed_split_tiles?(tiles+1)/2:tiles);
  if (split>=active_splits) return;
  const int per_split=tiles/active_splits,remainder=tiles%active_splits;
  const int first=fixed_split_tiles?2*split:split*per_split+min(split,remainder);
  const int regular_end=fixed_split_tiles?min(first+2,tiles):first+per_split+int(split<remainder);
  // Assign the first 2048 positions as two contiguous tiles per split. The
  // last 512 positions add one tile to the first 16 splits, so a query keeps
  // the same reduction tree when its verifier is widened or partitioned.
  const int extra_tile=2*Splits+split;
  const int end=regular_end+int(fixed_split_tiles && extra_tile<tiles);
  const auto tile_at=[&](int index){return fixed_split_tiles && index==regular_end?extra_tile:index;};
  const int quad=(lane>>2)&3;
  const int in_quad=(lane&3)|((lane&16)>>2);
  const int d_off=warp*32;
  auto load=[&](const half* source,int tile,uint4 (&image)[4]){
#pragma unroll
    for (int row=0;row<4;++row) {
      const int position=tile*KT+warp*4+row;
      image[row]=position<keys?__ldg(reinterpret_cast<const uint4*>(source+position*D+c8)):
                               make_uint4(0,0,0,0);
    }
  };
  uint4 rk_reg[4],rv_reg[4];
  load(a.k,first,rk_reg);
  load(a.v,first,rv_reg);
  uint4 q0 = make_uint4(0, 0, 0, 0), q1 = make_uint4(0, 0, 0, 0);
  uint4 q2 = make_uint4(0, 0, 0, 0), q3 = make_uint4(0, 0, 0, 0);
  if (in_quad < nt) {
    const half* qp =
        a.q + (in_quad * a.heads + qh) * D + d_off;
    if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0) {
      q0 = __ldg(reinterpret_cast<const uint4*>(qp + 0));
      q1 = __ldg(reinterpret_cast<const uint4*>(qp + 8));
      q2 = __ldg(reinterpret_cast<const uint4*>(qp + 16));
      q3 = __ldg(reinterpret_cast<const uint4*>(qp + 24));
    } else {
      uint4* q_arr[4] = {&q0, &q1, &q2, &q3};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        half* dst = reinterpret_cast<half*>(q_arr[c]);
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = __ldg(qp + c * 8 + j);
      }
    }
  }
  const int my_lim = warp < nt ? __ldg(a.positions + warp) : -1;

#pragma unroll
  for (int row=0;row<4;++row)
    *reinterpret_cast<uint4*>(&sm.kvs[warp*4+row][c8])=rk_reg[row];
  __syncthreads();
  float m_my = -1.0e20f;
  float l_my = 0.0f;
  float o_acc0[8] = {}, o_acc1[8] = {};
  const int k_row = quad * 8 + in_quad;
  const int r_even = ((lane & 16) >> 2) + (lane & 1);
  const int v_col0 = d_off + (quad & 1) * 8 + ((lane & 16) >> 2);
  const int v_col1 = v_col0 + 16;
  const int kt_half = (quad >> 1) * 16;
  const int v_k_sub = lane & 3;

  for (int index = first; index < end; ++index) {
    const int tile=tile_at(index);
    const bool has_next = index+1 < end;

    // Phase 1: Pure register-Q @ SMEM-K^T via Volta HMMA (8 warps across
    // D=256).
    const uint4 bk0 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 0]);
    const uint4 bk1 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 8]);
    const uint4 bk2 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 16]);
    const uint4 bk3 =
        *reinterpret_cast<const uint4*>(&sm.kvs[k_row][d_off + 24]);
    float s_acc[8] = {};
    mma_rc(s_acc, q0.x, q0.y, bk0.x, bk0.y);
    mma_rc(s_acc, q0.z, q0.w, bk0.z, bk0.w);
    mma_rc(s_acc, q1.x, q1.y, bk1.x, bk1.y);
    mma_rc(s_acc, q1.z, q1.w, bk1.z, bk1.w);
    mma_rc(s_acc, q2.x, q2.y, bk2.x, bk2.y);
    mma_rc(s_acc, q2.z, q2.w, bk2.z, bk2.w);
    mma_rc(s_acc, q3.x, q3.y, bk3.x, bk3.y);
    mma_rc(s_acc, q3.z, q3.w, bk3.z, bk3.w);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) >> 2) + (lane & 1);
      const int c = quad * 8 + ((i & 1) | (lane & 2) | (i & 4));
      sm.ss[warp][r][c] = s_acc[i];
    }
    __syncthreads();

    // Commit current V to SMEM + immediately prefetch next tile's K then V.
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      *reinterpret_cast<uint4*>(&sm.kvs[warp * 4 + sub][c8]) = rv_reg[sub];
    }
    if (has_next) {
      load(a.k,tile_at(index+1),rk_reg);
      load(a.v,tile_at(index+1),rv_reg);
    }
    const bool ok = tile * KT + lane <= my_lim;
    if (__any_sync(0xffffffffu, ok)) {
      const float sum_d = ((sm.ss[0][warp][lane] + sm.ss[1][warp][lane]) +
                           (sm.ss[2][warp][lane] + sm.ss[3][warp][lane])) +
                          ((sm.ss[4][warp][lane] + sm.ss[5][warp][lane]) +
                           (sm.ss[6][warp][lane] + sm.ss[7][warp][lane]));
      const float sc = ok ? (sum_d * a.scale_log2) : -1.0e20f;
      float mx = sc;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      }
      const float m_old = m_my;
      const float m_new = fmaxf(m_old, mx);
      const float p_val =
          (ok && m_new > -1.0e19f) ? fast_exp2(sc - m_new) : 0.f;
      sm.ps[warp][lane] = __float2half_rn(p_val);
      float sum_p = p_val;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        sum_p += __shfl_xor_sync(0xffffffffu, sum_p, o);
      }
      const float alpha = (m_old > -1.0e19f && m_new > -1.0e19f)
                              ? fast_exp2(m_old - m_new)
                              : 0.f;
      l_my = l_my * alpha + sum_p;
      m_my = m_new;
      if (lane == 0) sm.al_r[warp] = alpha;
    } else {
      sm.ps[warp][lane] = __float2half_rn(0.f);
      if (lane == 0) sm.al_r[warp] = 1.f;
    }
    __syncthreads();

    // Phase 3: Rescale + P @ V via Volta HMMA.
    if (index > first) {
      const float a_even = sm.al_r[r_even];
      const float a_odd = sm.al_r[r_even + 2];
      o_acc0[0] *= a_even;
      o_acc0[1] *= a_even;
      o_acc0[4] *= a_even;
      o_acc0[5] *= a_even;
      o_acc0[2] *= a_odd;
      o_acc0[3] *= a_odd;
      o_acc0[6] *= a_odd;
      o_acc0[7] *= a_odd;
      o_acc1[0] *= a_even;
      o_acc1[1] *= a_even;
      o_acc1[4] *= a_even;
      o_acc1[5] *= a_even;
      o_acc1[2] *= a_odd;
      o_acc1[3] *= a_odd;
      o_acc1[6] *= a_odd;
      o_acc1[7] *= a_odd;
    }
#pragma unroll
    for (int kt_sub = 0; kt_sub < 16; kt_sub += 4) {
      const int kt_idx = kt_half + kt_sub;
      const uint2 pa = *reinterpret_cast<const uint2*>(&sm.ps[in_quad][kt_idx]);
      const uint2 vb0 =
          *reinterpret_cast<const uint2*>(&sm.kvs[kt_idx + v_k_sub][v_col0]);
      const uint2 vb1 =
          *reinterpret_cast<const uint2*>(&sm.kvs[kt_idx + v_k_sub][v_col1]);
      mma_rr(o_acc0, pa.x, pa.y, vb0.x, vb0.y);
      mma_rr(o_acc1, pa.x, pa.y, vb1.x, vb1.y);
    }

    if (has_next) {
      __syncthreads();
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        *reinterpret_cast<uint4*>(&sm.kvs[warp * 4 + sub][c8]) = rk_reg[sub];
      }
      __syncthreads();
    }
  }

  // Epilogue: reduce across the two K-halves (quad 0+2, 1+3) and scatter to
  // sm.os.
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    o_acc0[i] += __shfl_xor_sync(0xffffffffu, o_acc0[i], 8);
    o_acc1[i] += __shfl_xor_sync(0xffffffffu, o_acc1[i], 8);
  }
  __syncthreads();
  if (quad < 2) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = (i & 2) + ((lane & 16) >> 2) + (lane & 1);
      const int c = d_off + quad * 8 + ((i & 1) | (lane & 2) | (i & 4));
      sm.os[r][c] = o_acc0[i];
      sm.os[r][c + 16] = o_acc1[i];
    }
  }
  __syncthreads();


  if (warp<nt) {
    const int row=qh*nt+warp;
    if(lane==0)a.stats[row*Splits+split]=make_float2(m_my,l_my);
    if(l_my>0.F){
      const float4 v0=*reinterpret_cast<const float4*>(&sm.os[warp][c8]);
      const float4 v1=*reinterpret_cast<const float4*>(&sm.os[warp][c8+4]);
      auto* destination=a.partial+(row*Splits+split)*D+c8;
      if constexpr(std::is_same_v<Partial,float>){
        *reinterpret_cast<float4*>(destination)=v0;
        *reinterpret_cast<float4*>(destination+4)=v1;
      }else{
        const float inv_l=1.F/l_my;
        const half2 h0=__floats2half2_rn(v0.x*inv_l,v0.y*inv_l);
        const half2 h1=__floats2half2_rn(v0.z*inv_l,v0.w*inv_l);
        const half2 h2=__floats2half2_rn(v1.x*inv_l,v1.y*inv_l);
        const half2 h3=__floats2half2_rn(v1.z*inv_l,v1.w*inv_l);
        const auto image=make_uint4(*reinterpret_cast<const unsigned*>(&h0),
          *reinterpret_cast<const unsigned*>(&h1),*reinterpret_cast<const unsigned*>(&h2),
          *reinterpret_cast<const unsigned*>(&h3));
        *reinterpret_cast<uint4*>(destination)=image;
      }
    }
  }
}
template<int Splits,class Partial>
__device__ __forceinline__ void merge_body(const DenseH1Args<Partial>& a) {
    constexpr bool store_numerators=std::is_same_v<Partial,float>;
    const int head=blockIdx.x,token=blockIdx.y,d=threadIdx.x;
    const int row=head*a.tokens+token;
    const int tiles=(__ldg(a.positions+a.tokens-1)+KT)/KT;
    const int active=min(Splits,store_numerators?(tiles+1)/2:tiles);
    const auto* stats=a.stats+row*Splits;
    const auto* values=a.partial+std::int64_t(row)*Splits*D;
    __shared__ float weights[Splits],inverse;
    if (d<32) {
        const float2 a0=d<active?stats[d]:make_float2(-1.0e30f,0.f);
        const float2 a1=d+32<active?stats[d+32]:make_float2(-1.0e30f,0.f);
        float maximum=fmaxf(a0.y>0.f?a0.x:-1e30f,a1.y>0.f?a1.x:-1e30f);
        for (int delta=16;delta;delta/=2)
            maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffffU,maximum,delta));
        const float w0=a0.y>0.f?(store_numerators?1.F:a0.y)*fast_exp2(a0.x-maximum):0.F;
        const float w1=a1.y>0.f?(store_numerators?1.F:a1.y)*fast_exp2(a1.x-maximum):0.F;
        if (d<active)weights[d]=w0;
        if (d+32<active)weights[d+32]=w1;
        const float scaled0=store_numerators?w0*a0.y:w0;
        const float scaled1=store_numerators?w1*a1.y:w1;
        float sum=scaled0+scaled1;
        for (int delta=16;delta;delta/=2)sum+=__shfl_xor_sync(0xffffffffU,sum,delta);
        if (d==0)inverse=sum>0.F?1.F/sum:0.F;
    }
    __syncthreads();
    float sum=0.F;
    for (int split=0;split<active;++split) {
        const float weight=weights[split];
        if (weight!=0.F) {
            float value;
            if constexpr(store_numerators)value=values[split*D+d];
            else value=__half2float(values[split*D+d]);
            sum=fmaf(weight,value,sum);
        }
    }
    const int at=(token*a.heads+head)*D+d;
    __half image=__float2half_rn(sum*inverse);
    if (a.gate)image=__double2half(__half2float(image)/(1.+exp(-double(__half2float(a.gate[at])))));
    a.output[at]=image;
}

template<int Splits,class Partial>
__global__ __launch_bounds__(256,2) void dense_head_local(DenseH1Args<Partial> a){
    dense_body<Splits>(a);
}
template<int Splits,class Partial>
__global__ void merge_dense_h1(DenseH1Args<Partial> a){
    merge_body<Splits>(a);
}

struct DenseBatch { DenseH1Args<float> lanes[8]; };
__global__ __launch_bounds__(256,2) void dense_batch(const __grid_constant__ DenseBatch batch){
    auto a=batch.lanes[blockIdx.z];
    a.tokens=8;
    a.heads=4;
    dense_body<FloatSplits>(a);
}
__global__ void merge_batch(const __grid_constant__ DenseBatch batch){
    merge_body<FloatSplits>(batch.lanes[blockIdx.z]);
}

template<int Splits,class Partial>
void launch_dense_h1(const Tensor& q,const Tensor& positions,float scale,const Tensor& mirror,
    WorkspaceArena& workspace,Tensor& out,cudaStream_t stream,const Tensor& gate) {
    const int width=q.ne[2];
    auto scope=workspace.scope();
    const auto* keys=static_cast<const __half*>(mirror.data);
    auto* partial=static_cast<Partial*>(workspace.alloc_bytes(
        std::size_t(q.ne[1]*width)*Splits*D*sizeof(Partial)).data);
    auto* stats=static_cast<float2*>(workspace.alloc_bytes(
        std::size_t(q.ne[1]*width)*Splits*sizeof(float2)).data);
    const DenseH1Args<Partial> args{static_cast<const __half*>(q.data),keys,
        keys+D*kGqaShortDensePositionLimit,static_cast<const int*>(positions.data),
        static_cast<__half*>(out.data),static_cast<const __half*>(gate.data),
        partial,stats,width,int(q.ne[1]),scale*1.4426950408889634F};
    dense_head_local<Splits><<<dim3(q.ne[1],Splits),256,0,stream>>>(args);
    merge_dense_h1<Splits><<<dim3(q.ne[1],width),256,0,stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

#endif
} // namespace

void gqa_attention_dense_batch(const std::array<ShortDenseLane,8>& lanes,
                               WorkspaceArena& workspace,cudaStream_t stream){
#ifdef NINFER_VOLTA_BUILD
    auto scope=workspace.scope();
    DenseBatch batch;
    const auto valid=[](const Tensor& t,DType type,int a,int b,int c){
        return t.data && t.dtype==type && t.is_contiguous() && t.ne[0]==a &&
            t.ne[1]==b && t.ne[2]==c && t.ne[3]==1;
    };
    for(int i=0;i<8;++i){
        const auto& l=lanes[i];
        if(!valid(l.query,DType::FP16,D,4,8) || !valid(l.gate,DType::FP16,D,4,8) ||
           !valid(l.output,DType::FP16,D,4,8) || !valid(l.positions,DType::I32,8,1,1) ||
           !valid(l.mirror,DType::FP16,D,kGqaShortDensePositionLimit,2))
            throw std::invalid_argument("dense batch requires independent H4 T8 mirrors");
        const auto* keys=static_cast<const half*>(l.mirror.data);
        batch.lanes[i]={static_cast<const half*>(l.query.data),keys,keys+D*kGqaShortDensePositionLimit,
            static_cast<const int*>(l.positions.data),static_cast<half*>(l.output.data),
            static_cast<const half*>(l.gate.data),
            static_cast<float*>(workspace.alloc_bytes(32*FloatSplits*D*sizeof(float)).data),
            static_cast<float2*>(workspace.alloc_bytes(32*FloatSplits*sizeof(float2)).data),
            8,4,.0625F*1.4426950408889634F};
    }
    dense_batch<<<dim3(4,FloatSplits,8),256,0,stream>>>(batch);
    merge_batch<<<dim3(4,8,8),256,0,stream>>>(batch);
    CUDA_CHECK(cudaGetLastError());
#else
    throw std::invalid_argument("dense batch requires SM70");
#endif
}

std::size_t gqa_attention_short_dense_head_local_workspace_bytes(ShortDensePartials partials){
#ifdef NINFER_VOLTA_BUILD
    const bool fp32=partials==ShortDensePartials::NumeratorFp32;
    const int splits=fp32?FloatSplits:HalfSplits;
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(std::size_t{8*6}*splits*D*(fp32?sizeof(float):sizeof(__half)));
    (void)layout.alloc_bytes(std::size_t{8*6}*splits*sizeof(float2));
    return layout.peak_bytes();
#else
    (void)partials;
    return 0;
#endif
}

void gqa_attention_short_dense_head_local(const Tensor& q,const Tensor& positions,float scale,
    const PagedKVLayerView& cache,const Tensor& mirror,WorkspaceArena& workspace,Tensor& out,
    cudaStream_t stream,const Tensor& gate,ShortDensePartials partials) {
#ifdef NINFER_VOLTA_BUILD
    const auto shape=[](const Tensor& t,DType dtype,int a,int b=1,int c=1,int d=1){
        return t.data && t.dtype==dtype && t.is_contiguous() &&
            t.ne[0]==a && t.ne[1]==b && t.ne[2]==c && t.ne[3]==d;
    };
    const int width=q.ne[2],heads=q.ne[1],pages=cache.k_pages.ne[3];
    if((heads!=4 && heads!=8) || width<1 || width>(heads==4 && partials==ShortDensePartials::NumeratorFp32 ? 8 : 6) || !(scale>0.F) || !std::isfinite(scale) ||
       !shape(q,DType::FP16,D,heads,width) || !shape(out,DType::FP16,D,heads,width) ||
       !shape(positions,DType::I32,width) || !shape(mirror,DType::FP16,D,kGqaShortDensePositionLimit,2) ||
       (gate.data && !shape(gate,DType::FP16,D,heads,width)) ||
       cache.dtype!=DType::I8 || cache.head_dim!=D || cache.num_kv_heads!=1 || cache.quant_group!=64 ||
       pages<=0 || cache.block_table.ne[0]<=0 || cache.block_table.ne[0]>16384 ||
       cache.read_indices.data || cache.read_table.data || cache.read_capacity ||
       !shape(cache.block_table,DType::I32,cache.block_table.ne[0]) ||
       !shape(cache.k_pages,DType::I8,D,kPagedKVPageSize,1,pages) ||
       !shape(cache.v_pages,DType::I8,D,kPagedKVPageSize,1,pages) ||
       !shape(cache.k_scale_pages,DType::FP16,4,kPagedKVPageSize,1,pages) ||
       !shape(cache.v_scale_pages,DType::FP16,4,kPagedKVPageSize,1,pages))
        throw std::invalid_argument("head-local attention requires SM70 H4/H8 FP16 and complete INT8-G64 dense mirror");
    if(partials==ShortDensePartials::NumeratorFp32)
        launch_dense_h1<FloatSplits,float>(q,positions,scale,mirror,workspace,out,stream,gate);
    else
        launch_dense_h1<HalfSplits,__half>(q,positions,scale,mirror,workspace,out,stream,gate);
#else
    (void)q;(void)positions;(void)scale;(void)cache;(void)mirror;(void)workspace;(void)out;(void)stream;(void)gate;(void)partials;
    throw std::invalid_argument("head-local dense attention requires an SM70 build");
#endif
}

} // namespace ninfer::ops
