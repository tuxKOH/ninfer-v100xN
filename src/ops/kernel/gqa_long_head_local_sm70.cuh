// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Adapted from 1Cat-vLLM v1.6.1,
// csrc/sm70_turbomind/ops/qsa_device_history_sm70.cu (sparse_m8).
#pragma once

constexpr int D=256, KT=32, QLD=D+8, SLD=KT+4, OLD=D+4;
constexpr int long_head_local_splits = 40;
__device__ __forceinline__ float long_head_local_exp2(float value){
    float result;
    asm("ex2.approx.ftz.f32 %0,%1;":"=f"(result):"f"(value));
    return result;
}
struct LongHeadLocalArgs {
    const half *q,*k_scales,*v_scales;
    const std::int8_t *k,*v;
    const int* table;
    const unsigned long long* plan;
    half* output;
    float* partial;
    float2* stats;
    int tokens;
    float scale_log2;
    const half* gate=nullptr;
};

__device__ __forceinline__ void long_head_local_mma_rc(float (&c)[8], uint32_t a0, uint32_t a1,
                                       uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void long_head_local_mma_rr(float (&c)[8], uint32_t a0, uint32_t a1,
                                       uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
        "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}


struct alignas(16) LongHeadLocalSmem {
  union {
    half kvs[KT][QLD];
    float os[8][OLD];
  };
  float ss[8][8][SLD];
  half ps[8][KT];
  float al_r[8];
  unsigned masks[8];
};


__device__ __forceinline__ uint4 decode_fp16_pair(const std::int8_t* codes,const half* scales,std::int64_t offset){
    const auto words=__ldg(reinterpret_cast<const uint2*>(codes+offset));
    const unsigned lo=words.x^0x80808080U,hi=words.y^0x80808080U;
    const auto scale=__half2half2(__ldg(scales+offset/64));
    const auto restore=[](unsigned encoded,half2 factor){
        const auto packed=__uint_as_float(encoded);
        const auto bias=__uint_as_float(0x64806480U);
        const auto quant=__hsub2(*reinterpret_cast<const half2*>(&packed),*reinterpret_cast<const half2*>(&bias));
        const auto output=__hmul2(quant,factor);
        return *reinterpret_cast<const unsigned*>(&output);
    };
    const unsigned exponent=0x64646464U;
    return make_uint4(restore(__byte_perm(lo,exponent,0x4140),scale),
                      restore(__byte_perm(lo,exponent,0x4342),scale),
                      restore(__byte_perm(hi,exponent,0x4140),scale),
                      restore(__byte_perm(hi,exponent,0x4342),scale));
}

template<int Splits, bool PerQuery>
__global__ __launch_bounds__(256,2) void long_head_local(LongHeadLocalArgs a) {
  if constexpr(PerQuery){
    const int token=blockIdx.z;
    a.q+=token*4*D;a.output+=token*4*D;
    a.plan+=token*selected_page4_stride;
    a.partial+=token*4*Splits*D;
    a.stats+=token*4*Splits;
    a.tokens=1;
  }
  __shared__ LongHeadLocalSmem sm;
  const int qh=blockIdx.x,split=blockIdx.y,nt=a.tokens;
  const int warp=threadIdx.x>>5,lane=threadIdx.x&31,c8=lane*8;
  const int quads=__ldg(a.plan);
  const int tiles=(quads+7)/8;
  const int active_splits=min(Splits,tiles);
  if (split>=active_splits) return;
  const int per_split=tiles/active_splits,remainder=tiles%active_splits;
  const int first=split*per_split+min(split,remainder);
  const int end=first+per_split+int(split<remainder);
  const int quad=(lane>>2)&3;
  const int in_quad=(lane&3)|((lane&16)>>2);
  const int d_off=warp*32;
  const auto load=[&](int tile,uint4 (&keys)[4],uint4 (&values)[4]){
    const int slot=tile*8+warp;
    const auto entry=slot<quads?__ldg(a.plan+selected_page4_header+slot):0ULL;
    const int position=(static_cast<unsigned>(entry>>32)&selected_page4_group_mask)*4;
    const unsigned mask=static_cast<unsigned>(entry);
    const int physical=mask?paged_kv_physical_page(a.table,position):0;
#pragma unroll
    for (int row=0;row<4;++row) {
      if(mask&(0x11111111U<<row)){
        const auto offset=paged_kv_element_offset<256,1>(physical,0,(position+row)&kPagedKVPageMask,c8);
        keys[row]=decode_fp16_pair(a.k,a.k_scales,offset);
        values[row]=decode_fp16_pair(a.v,a.v_scales,offset);
      }else{
        keys[row]=make_uint4(0,0,0,0);
        values[row]=make_uint4(0,0,0,0);
      }
    }
    return mask;
  };
  uint4 rk_reg[4],rv_reg[4];
  const unsigned first_mask=load(first,rk_reg,rv_reg);
  if(lane==0)sm.masks[warp]=first_mask;
  uint4 q0 = make_uint4(0, 0, 0, 0), q1 = make_uint4(0, 0, 0, 0);
  uint4 q2 = make_uint4(0, 0, 0, 0), q3 = make_uint4(0, 0, 0, 0);
  if (in_quad < nt) {
    const half* qp =
        a.q + (in_quad * 4 + qh) * D + d_off;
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
    long_head_local_mma_rc(s_acc, q0.x, q0.y, bk0.x, bk0.y);
    long_head_local_mma_rc(s_acc, q0.z, q0.w, bk0.z, bk0.w);
    long_head_local_mma_rc(s_acc, q1.x, q1.y, bk1.x, bk1.y);
    long_head_local_mma_rc(s_acc, q1.z, q1.w, bk1.z, bk1.w);
    long_head_local_mma_rc(s_acc, q2.x, q2.y, bk2.x, bk2.y);
    long_head_local_mma_rc(s_acc, q2.z, q2.w, bk2.z, bk2.w);
    long_head_local_mma_rc(s_acc, q3.x, q3.y, bk3.x, bk3.y);
    long_head_local_mma_rc(s_acc, q3.z, q3.w, bk3.z, bk3.w);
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
    unsigned next_mask=0;
    if (has_next)next_mask=load(index+1,rk_reg,rv_reg);
    // The plan nibble contains the exact selected complete-quad membership
    // or the causal tail bits for this query row.
    const bool ok=warp<nt && ((sm.masks[lane/4]>>(warp*4+lane%4))&1U);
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
          (ok && m_new > -1.0e19f) ? long_head_local_exp2(sc - m_new) : 0.f;
      sm.ps[warp][lane] = __float2half_rn(p_val);
      float sum_p = p_val;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        sum_p += __shfl_xor_sync(0xffffffffu, sum_p, o);
      }
      const float alpha = (m_old > -1.0e19f && m_new > -1.0e19f)
                              ? long_head_local_exp2(m_old - m_new)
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
      long_head_local_mma_rr(o_acc0, pa.x, pa.y, vb0.x, vb0.y);
      long_head_local_mma_rr(o_acc1, pa.x, pa.y, vb1.x, vb1.y);
    }

    if (has_next) {
      __syncthreads();
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        *reinterpret_cast<uint4*>(&sm.kvs[warp * 4 + sub][c8]) = rk_reg[sub];
      }
      if(lane==0)sm.masks[warp]=next_mask;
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
      *reinterpret_cast<float4*>(destination)=v0;
      *reinterpret_cast<float4*>(destination+4)=v1;
    }
  }
}
template<int Splits, bool PerQuery>
__global__ void merge_long_head_local(LongHeadLocalArgs a) {
    if constexpr(PerQuery){
        const int query=blockIdx.z;
        a.output+=query*4*D;
        a.plan+=query*selected_page4_stride;
        a.partial+=query*4*Splits*D;
        a.stats+=query*4*Splits;
        a.tokens=1;
    }
    const int head=blockIdx.x,token=blockIdx.y,d=threadIdx.x;
    const int row=head*a.tokens+token;
    const int tiles=(__ldg(a.plan)+7)/8;
    const int active=min(Splits,tiles);
    const auto* stats=a.stats+row*Splits;
    const auto* values=a.partial+std::int64_t(row)*Splits*D;
    __shared__ float weights[Splits],inverse;
    if (d<32) {
        const float2 a0=d<active?stats[d]:make_float2(-1.0e30f,0.f);
        const float2 a1=d+32<active?stats[d+32]:make_float2(-1.0e30f,0.f);
        float maximum=fmaxf(a0.y>0.f?a0.x:-1e30f,a1.y>0.f?a1.x:-1e30f);
        for (int delta=16;delta;delta/=2)
            maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffffU,maximum,delta));
        const float w0=a0.y>0.f?long_head_local_exp2(a0.x-maximum):0.F;
        const float w1=a1.y>0.f?long_head_local_exp2(a1.x-maximum):0.F;
        if (d<active)weights[d]=w0;
        if (d+32<active)weights[d+32]=w1;
        const float scaled0=w0*a0.y;
        const float scaled1=w1*a1.y;
        float sum=scaled0+scaled1;
        for (int delta=16;delta;delta/=2)sum+=__shfl_xor_sync(0xffffffffU,sum,delta);
        if (d==0)inverse=sum>0.F?1.F/sum:0.F;
    }
    __syncthreads();
    float sum=0.F;
    for (int split=0;split<active;++split) {
        const float weight=weights[split];
        if (weight!=0.F) {
            sum=fmaf(weight,values[split*D+d],sum);
        }
    }
    const int at=(token*4+head)*D+d;
    half value=__float2half_rn(sum*inverse);
    if(a.gate)value=__double2half(double(__half2float(value))/(1.+exp(-double(__half2float(a.gate[at])))));
    a.output[at]=value;
}
