// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "ninfer/ops/gated_residual_w16.h"
#include "core/device.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <cstddef>
#include <cstdint>
// The peer transport and MMA schedule in this translation unit require SM70.
#if defined(NINFER_VOLTA_BUILD)
#include "ops/common/a16_instruction.cuh"
namespace {
namespace hcx {
struct Seg { const uint4* codes; const uint4* scale; };

__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1,
                                    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned ldv(const unsigned* p) {
  unsigned v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void st_vol4(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
// Ordered non-coherent 16-byte load: volatile asm keeps it ahead of the later
// polling asm.
__device__ __forceinline__ uint4 ldgv(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldcsv(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}
__device__ __forceinline__ void pf_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}
__device__ __forceinline__ float sigm(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ half finite_half(float value) {
  return __float2half_rn(fminf(fmaxf(value, -65504.f), 65504.f));
}

__device__ __forceinline__ float quarter_logit(half logit) {
  return __half2float(__float2half_rn(__half2float(logit) * .25f));
}

__device__ __forceinline__ float injection_multiplier(half logit) {
  const half gate = __float2half_rn(sigm(quarter_logit(logit)));
  // Scaling a rounded gate in [0,1] by two is exact in binary16.
  return 2.f * __half2float(gate);
}

__device__ __forceinline__ half inject(half residual, float branch, float multiplier) {
  const half update = finite_half(branch * multiplier);
  return finite_half(__half2float(residual) + __half2float(update));
}

// A persistent counter avoids the end-of-kernel arrival/reset phase. Signed
// differences handle uint32 wrap while fewer than 2^31 arrivals are in flight.
__device__ __forceinline__ void grid_bar_epoch(unsigned* bar, unsigned target) {
  // CTA synchronization publishes each producer's writes to its leader.
  // The acquire/release RMW chain and acquire load carry those writes to
  // every consumer leader; the final CTA barrier distributes visibility.
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned value;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(value)
                 : "l"(bar)
                 : "memory");
    if (static_cast<int>((value + 1u) - target) < 0) {
      const auto start = clock64();
      unsigned iter = 0u;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(value)
                     : "l"(bar)
                     : "memory");
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
          __trap();
      } while (static_cast<int>(value - target) < 0);
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void fp8x8_to_half2x4_hcx(uint2 q, half2 out[4]) {
  constexpr unsigned kSign = 0x80008000u;
  constexpr unsigned kExponentMantissa = 0x3f803f80u;
  unsigned permuted[4];
  permuted[0] = __byte_perm(q.x, q.y, 0x0400);
  permuted[1] = __byte_perm(q.x, q.y, 0x0501);
  permuted[2] = __byte_perm(q.x, q.y, 0x0602);
  permuted[3] = __byte_perm(q.x, q.y, 0x0703);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const unsigned value =
        ((permuted[k] << 8) & kSign) | ((permuted[k] << 7) & kExponentMantissa);
    out[k] = *reinterpret_cast<const half2*>(&value);
  }
}

__device__ __forceinline__ void int8x8_to_half2x4_hcx(uint2 q, half2 out[4]) {
  constexpr unsigned kMask = 0x00ff00ffu;
  constexpr unsigned kExp8 = 0x48004800u;
  const half2 kNine = __float2half2_rn(9.0f);
  unsigned permuted[4];
  permuted[0] = (__byte_perm(q.x, q.y, 0x0400) & kMask) | kExp8;
  permuted[1] = (__byte_perm(q.x, q.y, 0x0501) & kMask) | kExp8;
  permuted[2] = (__byte_perm(q.x, q.y, 0x0602) & kMask) | kExp8;
  permuted[3] = (__byte_perm(q.x, q.y, 0x0703) & kMask) | kExp8;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    out[k] = __hsub2(*reinterpret_cast<const half2*>(&permuted[k]), kNine);
  }
}

struct Args1Hop {
  const half* p0;
  const half* p1;
  const half* res;
  const half* inj;
  const half* nw;
  int nw_full;
  float eps;
  const uint4*
      wd_q8;          // [64, wd_warps, 4, 32] uint4 (512 KB rk<3, 768 KB rk==3)
  const half* wd_sc;  // [64, wd_warps, 2, 32] half (16 KB rk<3, 24 KB rk==3)
  const uint4*
      wu_q8;          // [64, 4, 4, 32] uint4 (512 KB, interleaved 8 cols/rank!)
  const half* wu_sc;  // [64, 4, 32] half (16 KB)
  half* res_out;
  half* blk_out;
  half* inj_out;
  float* sq;     // [8, 64, 4] float
  float* dpart;  // [8, 68, 64, 4] float (557 KB L2-resident!)
  unsigned* bar;
  unsigned* seq;
  uint4* ar[4];    // 4-page 0x7f7f-sentinel ring: [4][4][64][32] uint4 (512 KB)
  uint4* lora[4];  // 4-page 0x7f7f-sentinel ring: [4][8][33] uint4 (16.9 KB)
  uint4* hb[4];    // 4-page 0x7f7f-sentinel ring: [4][4][64][8] uint4 (128 KB)
  int rank;
  int M;
  // Optional fused Stage-0 K=1024->N=2048 QPN8 out_proj
  const half* ox;
  int oldx;
  float projection_scale_multiplier;
  bool input_is_multiplier;
  Seg oseg;
  // Optional opt-in 8-stage %globaltimer ring buffer (nullptr when off)
  uint64_t* prof;
  uint4* instruction_image;
};

__device__ __forceinline__ uint64_t gtime_ns_1hop() {
  uint64_t t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint2 ldcg2(const uint2* p) {
  uint2 r;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p));
  return r;
}

__device__ __forceinline__ bool has_sentinel_u4_1hop(const uint4& v) {
  constexpr uint32_t s = 0x7f7f7f7fu;
  return (__vcmpeq2(v.x, s) | __vcmpeq2(v.y, s) | __vcmpeq2(v.z, s) |
          __vcmpeq2(v.w, s)) != 0u;
}

__device__ __forceinline__ uint16_t escape_sentinel_u16_1hop(uint16_t bits) {
  return (bits == 0x7f7fu) ? static_cast<uint16_t>(0x7e00u) : bits;
}

#define OPT_DPART_XOR_SWIZZLE 1
#define OPT_OPROJ_HBM_STAGGER 2
#define OPT_WD_WU_HBM_STAGGER 0
#define OPT_M1_EARLY_WD_BEFORE_SYNC 0
#define OPT_NONVOL_LDCS 0
#define OPT_SINGLE_BASE_ONLY 0
#define OPT_OPROJ_SINGLE_LOOP 0
#define OPT_OH2_REG 0
#define OPT_FLOAT2_SMEM_ST 0
#define OPT_FAST_S5C_SIGM 0
#define OPT_FAST_S4_SIGM 0

__device__ __forceinline__ unsigned ld_local_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ half ld_res_half(const half* p) {
  unsigned short v;
  asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return __ushort_as_half(v);
}

__device__ __forceinline__ void st_res_half(half* p, half h) {
  unsigned short v = __half_as_ushort(h);
  asm volatile("st.global.cs.u16 [%0], %1;" ::"l"(p), "h"(v) : "memory");
}

__device__ __forceinline__ void load_w4_rot(uint4* wreg, const uint4* wp,
                                            int rot) {
  (void)rot;
  wreg[0] = ldcsv(wp + 0 * 32);
  wreg[1] = ldcsv(wp + 1 * 32);
  wreg[2] = ldcsv(wp + 2 * 32);
  wreg[3] = ldcsv(wp + 3 * 32);
}

__device__ __forceinline__ float fast_rsqrtf(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float fast_rcpf(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ int dp_swz_np(int np, int rw, int b_out) {
  return np ^ ((rw & 1) << 1) ^ ((rw & 4) << 2) ^ ((b_out << 3) & 0x1c);
}

__device__ __forceinline__ int lora_off_u4(int rw, int c32) {
  return (rw * 4 + (c32 >> 3)) * 16 + (c32 & 7);
}

__device__ __forceinline__ int inj_off_u4(int rk_slot) {
  return rk_slot * 16 + 8;
}

// The W16 profile instantiates the rank-local and fused W8 producer modes.
// Keep the upstream launch argument layout and runtime operand parameters to
// retain the qualified SM70 instruction scheduling and floating-point order.
template <int QPN8_MODE, bool PROF, bool FP16_W, bool PrepareInstruction, bool Batched>
__device__ __forceinline__ void mix_lane(const Args1Hop& a, const int i) {
  static_assert(QPN8_MODE==0 || QPN8_MODE==1);
  static_assert(FP16_W && !PROF);
  constexpr int HD_T = 2048;
  constexpr int KD_T = 8192;
  constexpr int NC_T = 64;
  constexpr int LORA_T = 256;
  constexpr int inj_cta = NC_T - 1;
  constexpr size_t AR_PAGE_U4 = 4u * NC_T * 32u;
  constexpr size_t LORA_PAGE_U4 = 512u;  // 8192 B/page * 4 = 32768 B (exact!)
  constexpr size_t HB_PAGE_U4 = 4u * NC_T * 8u;
#if OPT_FLOAT2_SMEM_ST
  constexpr int RED_LD = 34;
#else
  constexpr int RED_LD = 33;
#endif

  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  uint64_t pt0 = 0, pt1 = 0, pt2 = 0, pt3 = 0, pt4 = 0, pt5 = 0, pt6 = 0;
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt0 = gtime_ns_1hop();
  }
  const int M = Batched ? 8 : a.M, rk = a.rank, p1 = rk ^ 1, p2 = rk ^ 2, p3 = rk ^ 3;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0), quad = (lane >> 2) & 3;
  const int c0 = quad * 8 + ((lane >> 1) & 1) * 2;
  const int row = warp, col = 32 * i + lane;
  const bool act = (warp < M);
  const int n_ar4 = M * 4;

  uint4 wreg[FP16_W ? 4 : 2];
  half wd_sc_h = __float2half_rn(0.f);
  if constexpr (QPN8_MODE == 0 || QPN8_MODE == 3) {
    if (warp >= 8) {
      const int dw = warp - 8;
      if constexpr (FP16_W) {
        const uint4* const wp =
            a.wd_q8 + static_cast<size_t>(i * 8 + dw) * 4 * 32 + lane;
#if OPT_WD_WU_HBM_STAGGER == 2
        load_w4_rot(wreg, wp, i + dw);
#else
        load_w4_rot(wreg, wp, i);
#endif
        if (i == 0 || i == NC_T - 1) {
          const char* const up_pf = reinterpret_cast<const char*>(
              a.wu_q8 + static_cast<size_t>(i * 8 + dw) * 4 * 32);
          pf_l2(up_pf + lane * 32);
          pf_l2(up_pf + (32 + lane) * 32);
        }
      } else {
        const int wd_w = dw >> 1;
        const int shalf = dw & 1;
        const uint4* const wp =
            a.wd_q8 + static_cast<size_t>(i * 4 + wd_w) * 4 * 32 + lane;
        wreg[0] = ldgv(wp + (shalf * 2 + 0) * 32);
        wreg[1] = ldgv(wp + (shalf * 2 + 1) * 32);
        wd_sc_h = __ldg(a.wd_sc + static_cast<size_t>(i * 4 + wd_w) * 2 * 32 +
                        shalf * 32 + lane);
      }
    }
  }

  __shared__ __align__(16) half xs[8][128 + 8];
  __shared__ __align__(16) uint16_t s_ar[8][32];
  __shared__ __align__(16) uint16_t s_peer[3][8][32];
  __shared__ union {
    __align__(16) float o_part[16][8][RED_LD];
    struct {
      __align__(16) half2 dp_h2[4][8][32];
      __align__(16) half dp_inj[8][4];
    } st3;
    __align__(16) float st4_red4[8][4][8];
    struct {
      __align__(16) half ls[8][LORA_T + 8];
      __align__(16) float red[8][8][RED_LD];
      __align__(16) uint16_t s_hb[8][8];
    } st5;
  } sh;
  __shared__ __align__(16) uint16_t own[8][8];
  __shared__ float rr[8][4];
  __shared__ float s_oscale_f[8][32];
  __shared__ __align__(16) uint16_t s_inj_h[8];
  __shared__ __align__(16) uint16_t s_inj_all[4][8];

  unsigned ep = 0u, tag = 0u, base = 0u, page4 = 0u, clr_page4 = 0u;
  if constexpr (QPN8_MODE != 1 && QPN8_MODE != 2) {
    ep = ld_local_u32(a.seq);
    tag = ep + 1u;
#if !OPT_SINGLE_BASE_ONLY
    base = ld_local_u32(a.bar + 3);
#endif
    page4 = tag & 3u;
    clr_page4 = (tag + 2u) & 3u;
  }

  float v = 0.f;

  // ---- Stage 0 & 1a: 16-warp fused out_proj
  if constexpr (QPN8_MODE == 1 || QPN8_MODE == 2) {
    const int kb = warp >> 1;
    const int kh_o = warp & 1;
    const half* const oscale = reinterpret_cast<const half*>(a.oseg.scale);
    const uint4* const code_ptr =
        a.oseg.codes + static_cast<size_t>(i) * 64 * 32 + lane;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int g_base = warp * 4;
    half my_oscale = __float2half_rn(0.f);
    if (kh_o == 0) {
      if constexpr (QPN8_MODE == 1) {
        my_oscale = __ldg(oscale + static_cast<size_t>(kb) * HD_T + col);
      } else if (lane == 0) {
        my_oscale = __ldg(oscale + static_cast<size_t>(kb) * NC_T + i);
      }
    }
#if OPT_OPROJ_SINGLE_LOOP
    {
      const half* const ox_row =
          (r8 < M) ? (a.ox + static_cast<size_t>(r8) * a.oldx) : nullptr;
      uint4 p0 = __ldcs(code_ptr + static_cast<size_t>(g_base + 0) * 32);
      uint4 p1_c = __ldcs(code_ptr + static_cast<size_t>(g_base + 1) * 32);
      uint4 a01_0 = make_uint4(0u, 0u, 0u, 0u),
            a23_0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 a01_1 = make_uint4(0u, 0u, 0u, 0u),
            a23_1 = make_uint4(0u, 0u, 0u, 0u);
      if (ox_row) {
        a01_0 =
            __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + 0) * 16));
        a23_0 = __ldg(
            reinterpret_cast<const uint4*>(ox_row + (g_base + 0) * 16 + 8));
        a01_1 =
            __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + 1) * 16));
        a23_1 = __ldg(
            reinterpret_cast<const uint4*>(ox_row + (g_base + 1) * 16 + 8));
      }
  #pragma unroll
      for (int step = 0; step < 4; ++step) {
        const uint4 pcur = (step == 0) ? p0 : p1_c;
        const uint4 a01 = (step == 0) ? a01_0 : a01_1;
        const uint4 a23 = (step == 0) ? a23_0 : a23_1;
        uint4 pnxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 na01 = make_uint4(0u, 0u, 0u, 0u),
              na23 = make_uint4(0u, 0u, 0u, 0u);
        if (step < 2) {
          pnxt = __ldcs(code_ptr + static_cast<size_t>(g_base + step + 2) * 32);
          if (ox_row) {
            na01 = __ldg(reinterpret_cast<const uint4*>(
                ox_row + (g_base + step + 2) * 16));
            na23 = __ldg(reinterpret_cast<const uint4*>(
                ox_row + (g_base + step + 2) * 16 + 8));
          }
        }
        half2 bw[8];
        if constexpr (QPN8_MODE == 1) {
          int8x8_to_half2x4_hcx(make_uint2(pcur.x, pcur.y), bw + 0);
          int8x8_to_half2x4_hcx(make_uint2(pcur.z, pcur.w), bw + 4);
        } else {
          fp8x8_to_half2x4_hcx(make_uint2(pcur.x, pcur.y), bw + 0);
          fp8x8_to_half2x4_hcx(make_uint2(pcur.z, pcur.w), bw + 4);
        }
        const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
        mma(acc, a01.x, a01.y, B[0], B[1]);
        mma(acc, a01.z, a01.w, B[2], B[3]);
        mma(acc, a23.x, a23.y, B[4], B[5]);
        mma(acc, a23.z, a23.w, B[6], B[7]);
        if (step == 0) {
          p0 = pnxt;
          a01_0 = na01;
          a23_0 = na23;
        } else if (step == 1) {
          p1_c = p0;
          p0 = pnxt;
          a01_1 = a01_0;
          a23_1 = a23_0;
          a01_0 = na01;
          a23_0 = na23;
        } else if (step == 2) {
          p1_c = p0;
          a01_1 = a01_0;
          a23_1 = a23_0;
        }
      }
    }
#else
    if (M == 8) {
      const half* const ox_row = a.ox + static_cast<size_t>(r8) * a.oldx;
  #if OPT_OPROJ_HBM_STAGGER == 1
      const int s_rot = i & 3;
      const int st0 = s_rot;
      const int st1 = (s_rot + 1) & 3;
      const int st2 = (s_rot + 2) & 3;
      const int st3 = (s_rot + 3) & 3;
  #elif OPT_OPROJ_HBM_STAGGER == 2
      const int s_rot = (i + (warp >> 2)) & 3;
      const int st0 = s_rot;
      const int st1 = (s_rot + 1) & 3;
      const int st2 = (s_rot + 2) & 3;
      const int st3 = (s_rot + 3) & 3;
  #else
      constexpr int st0 = 0, st1 = 1, st2 = 2, st3 = 3;
  #endif
      uint4 p0 = __ldcs(code_ptr + static_cast<size_t>(g_base + st0) * 32);
      uint4 p1_c = __ldcs(code_ptr + static_cast<size_t>(g_base + st1) * 32);
      uint4 a01_0 =
          __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + st0) * 16));
      uint4 a23_0 = __ldg(
          reinterpret_cast<const uint4*>(ox_row + (g_base + st0) * 16 + 8));
      uint4 a01_1 =
          __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + st1) * 16));
      uint4 a23_1 = __ldg(
          reinterpret_cast<const uint4*>(ox_row + (g_base + st1) * 16 + 8));
  #pragma unroll
      for (int step = 0; step < 4; ++step) {
        const uint4 pcur = (step == 0) ? p0 : p1_c;
        const uint4 a01 = (step == 0) ? a01_0 : a01_1;
        const uint4 a23 = (step == 0) ? a23_0 : a23_1;
        uint4 pnxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 na01 = make_uint4(0u, 0u, 0u, 0u);
        uint4 na23 = make_uint4(0u, 0u, 0u, 0u);
        if (step < 2) {
          const int sn = (step == 0) ? st2 : st3;
          pnxt = __ldcs(code_ptr + static_cast<size_t>(g_base + sn) * 32);
          na01 = __ldg(
              reinterpret_cast<const uint4*>(ox_row + (g_base + sn) * 16));
          na23 = __ldg(
              reinterpret_cast<const uint4*>(ox_row + (g_base + sn) * 16 + 8));
        }
        half2 bw[8];
        if constexpr (QPN8_MODE == 1) {
          int8x8_to_half2x4_hcx(make_uint2(pcur.x, pcur.y), bw + 0);
          int8x8_to_half2x4_hcx(make_uint2(pcur.z, pcur.w), bw + 4);
        } else {
          fp8x8_to_half2x4_hcx(make_uint2(pcur.x, pcur.y), bw + 0);
          fp8x8_to_half2x4_hcx(make_uint2(pcur.z, pcur.w), bw + 4);
        }
        const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
        mma(acc, a01.x, a01.y, B[0], B[1]);
        mma(acc, a01.z, a01.w, B[2], B[3]);
        mma(acc, a23.x, a23.y, B[4], B[5]);
        mma(acc, a23.z, a23.w, B[6], B[7]);
        if (step == 0) {
          p0 = pnxt;
          a01_0 = na01;
          a23_0 = na23;
        } else if (step == 1) {
          p1_c = p0;
          p0 = pnxt;
          a01_1 = a01_0;
          a23_1 = a23_0;
          a01_0 = na01;
          a23_0 = na23;
        } else if (step == 2) {
          p1_c = p0;
          a01_1 = a01_0;
          a23_1 = a23_0;
        }
      }
    } else {
      const half* const ox_row =
          (r8 < M) ? (a.ox + static_cast<size_t>(r8) * a.oldx) : nullptr;
  #if OPT_OPROJ_HBM_STAGGER == 1
      const int s_rot = i & 3;
      const int st0 = s_rot, st1 = (s_rot + 1) & 3, st2 = (s_rot + 2) & 3,
                st3 = (s_rot + 3) & 3;
  #elif OPT_OPROJ_HBM_STAGGER == 2
      const int s_rot = (i + (warp >> 2)) & 3;
      const int st0 = s_rot, st1 = (s_rot + 1) & 3, st2 = (s_rot + 2) & 3,
                st3 = (s_rot + 3) & 3;
  #else
      constexpr int st0 = 0, st1 = 1, st2 = 2, st3 = 3;
  #endif
      uint4 p0 = __ldcs(code_ptr + static_cast<size_t>(g_base + st0) * 32);
      uint4 p1_c = __ldcs(code_ptr + static_cast<size_t>(g_base + st1) * 32);
      uint4 a01_0 = make_uint4(0u, 0u, 0u, 0u),
            a23_0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 a01_1 = make_uint4(0u, 0u, 0u, 0u),
            a23_1 = make_uint4(0u, 0u, 0u, 0u);
      if (ox_row) {
        a01_0 =
            __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + st0) * 16));
        a23_0 = __ldg(
            reinterpret_cast<const uint4*>(ox_row + (g_base + st0) * 16 + 8));
        a01_1 =
            __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + st1) * 16));
        a23_1 = __ldg(
            reinterpret_cast<const uint4*>(ox_row + (g_base + st1) * 16 + 8));
      }
  #pragma unroll
      for (int step = 0; step < 4; ++step) {
        const uint4 pcur = (step == 0) ? p0 : p1_c;
        const uint4 a01 = (step == 0) ? a01_0 : a01_1;
        const uint4 a23 = (step == 0) ? a23_0 : a23_1;
        uint4 pnxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 na01 = make_uint4(0u, 0u, 0u, 0u),
              na23 = make_uint4(0u, 0u, 0u, 0u);
        if (step < 2) {
          const int sn = (step == 0) ? st2 : st3;
          pnxt = __ldcs(code_ptr + static_cast<size_t>(g_base + sn) * 32);
          if (ox_row) {
            na01 = __ldg(
                reinterpret_cast<const uint4*>(ox_row + (g_base + sn) * 16));
            na23 = __ldg(reinterpret_cast<const uint4*>(
                ox_row + (g_base + sn) * 16 + 8));
          }
        }
        half2 bw[8];
        if constexpr (QPN8_MODE == 1) {
          int8x8_to_half2x4_hcx(make_uint2(pcur.x, pcur.y), bw + 0);
          int8x8_to_half2x4_hcx(make_uint2(pcur.z, pcur.w), bw + 4);
        } else {
          fp8x8_to_half2x4_hcx(make_uint2(pcur.x, pcur.y), bw + 0);
          fp8x8_to_half2x4_hcx(make_uint2(pcur.z, pcur.w), bw + 4);
        }
        const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
        mma(acc, a01.x, a01.y, B[0], B[1]);
        mma(acc, a01.z, a01.w, B[2], B[3]);
        mma(acc, a23.x, a23.y, B[4], B[5]);
        mma(acc, a23.z, a23.w, B[6], B[7]);
        if (step == 0) {
          p0 = pnxt;
          a01_0 = na01;
          a23_0 = na23;
        } else if (step == 1) {
          p1_c = p0;
          p0 = pnxt;
          a01_1 = a01_0;
          a23_1 = a23_0;
          a01_0 = na01;
          a23_0 = na23;
        } else if (step == 2) {
          p1_c = p0;
          a01_1 = a01_0;
          a23_1 = a23_0;
        }
      }
    }
#endif
    if (kh_o == 0) {
      if constexpr (QPN8_MODE == 1) {
        s_oscale_f[kb][lane] = __half2float(my_oscale) * a.projection_scale_multiplier;
      } else if (lane == 0) {
        s_oscale_f[kb][0] = __half2float(my_oscale);
      }
    }
    ep = ld_local_u32(a.seq);
    tag = ep + 1u;
#if !OPT_SINGLE_BASE_ONLY
    base = ld_local_u32(a.bar + 3);
#endif
    page4 = tag & 3u;
    clr_page4 = (tag + 2u) & 3u;
#if OPT_FLOAT2_SMEM_ST
    {
      const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int rw_od = rw_ev | 2;
      const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;
      *reinterpret_cast<float2*>(&sh.o_part[warp][rw_ev][c_lo]) =
          make_float2(acc[0], acc[1]);
      *reinterpret_cast<float2*>(&sh.o_part[warp][rw_od][c_lo]) =
          make_float2(acc[2], acc[3]);
      *reinterpret_cast<float2*>(&sh.o_part[warp][rw_ev][c_lo + 4]) =
          make_float2(acc[4], acc[5]);
      *reinterpret_cast<float2*>(&sh.o_part[warp][rw_od][c_lo + 4]) =
          make_float2(acc[6], acc[7]);
    }
#else
  #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int out_row = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int out_col = (e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2);
      sh.o_part[warp][out_row][quad * 8 + out_col] = acc[e];
    }
#endif
#if OPT_M1_EARLY_WD_BEFORE_SYNC
    if (warp >= 8) {
      const int dw = warp - 8;
      if constexpr (FP16_W) {
        const uint4* const wp =
            a.wd_q8 + static_cast<size_t>(i * 8 + dw) * 4 * 32 + lane;
  #if OPT_WD_WU_HBM_STAGGER == 2
        load_w4_rot(wreg, wp, i + dw);
  #else
        load_w4_rot(wreg, wp, i);
  #endif
        if (i == 0 || i == NC_T - 1) {
          const char* const up_pf = reinterpret_cast<const char*>(
              a.wu_q8 + static_cast<size_t>(i * 8 + dw) * 4 * 32);
          pf_l2(up_pf + lane * 32);
          pf_l2(up_pf + (32 + lane) * 32);
        }
      }
    }
#endif
    __syncthreads();

    const size_t ar_poff0 = static_cast<size_t>(page4) * AR_PAGE_U4;
    if (warp < 8) {
      uint16_t loc_bits = 0u;
      if (act) {
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float sv =
              (QPN8_MODE == 1) ? s_oscale_f[k][lane] : s_oscale_f[k][0];
          const float pk =
              sh.o_part[k * 2][row][lane] + sh.o_part[k * 2 + 1][row][lane];
          sum = fmaf(pk, sv, sum);
        }
        half loc_h = __float2half_rn(fminf(fmaxf(sum, -65504.f), 65504.f));
        if (a.p1) {
          loc_h = __float2half_rn(fminf(
              fmaxf(__half2float(loc_h) + __half2float(a.p1[row * HD_T + col]),
                    -65504.f),
              65504.f));
        }
        v = __half2float(loc_h);
        loc_bits = escape_sentinel_u16_1hop(__half_as_ushort(loc_h));
      }
      s_ar[row][lane] = loc_bits;
      if constexpr (Batched) {
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (warp < 3 && lane < n_ar4) {
          const int dst_p = (warp == 0) ? p1 : ((warp == 1) ? p2 : p3);
          const uint4 av = reinterpret_cast<const uint4*>(&s_ar[0][0])[lane];
          st_vol4(a.ar[dst_p] + ar_poff0 + (rk * NC_T + i) * 32 + lane, av);
        }
      } else {
        __syncwarp();
        if (act && lane < 4) {
          const uint4 av = reinterpret_cast<const uint4*>(&s_ar[row][0])[lane];
          const size_t off = ar_poff0 + (rk * NC_T + i) * 32 + row * 4 + lane;
          st_vol4(a.ar[p1] + off, av);
          st_vol4(a.ar[p2] + off, av);
          st_vol4(a.ar[p3] + off, av);
        }
      }
    }
  } else if constexpr (QPN8_MODE == 0) {
    const size_t ar_poff0 = static_cast<size_t>(page4) * AR_PAGE_U4;
    if (warp < 8) {
      uint16_t loc_bits = 0u;
      if (act) {
        half loc_h = a.p0 ? __ldg(a.p0 + row * HD_T + col) : __float2half_rn(0.f);
        if (a.p1) {
          loc_h = __float2half_rn(
              fminf(fmaxf(__half2float(loc_h) +
                              __half2float(__ldg(a.p1 + row * HD_T + col)),
                          -65504.f),
                    65504.f));
        }
        v = __half2float(loc_h);
        loc_bits = escape_sentinel_u16_1hop(__half_as_ushort(loc_h));
      }
      s_ar[row][lane] = loc_bits;
      if constexpr (Batched) {
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (warp < 3 && lane < n_ar4) {
          const int dst_p = (warp == 0) ? p1 : ((warp == 1) ? p2 : p3);
          const uint4 av = reinterpret_cast<const uint4*>(&s_ar[0][0])[lane];
          st_vol4(a.ar[dst_p] + ar_poff0 + (rk * NC_T + i) * 32 + lane, av);
        }
      } else {
        __syncwarp();
        if (act && lane < 4) {
          const uint4 av = reinterpret_cast<const uint4*>(&s_ar[row][0])[lane];
          const size_t off = ar_poff0 + (rk * NC_T + i) * 32 + row * 4 + lane;
          st_vol4(a.ar[p1] + off, av);
          st_vol4(a.ar[p2] + off, av);
          st_vol4(a.ar[p3] + off, av);
        }
      }
    }
  }
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt1 = gtime_ns_1hop();
  }

  // Upfront pointer setup (precomputed while Stage 1 loads are in flight!)
  const size_t ar_poff = static_cast<size_t>(page4) * AR_PAGE_U4;
  uint4* const ar_rk_base = a.ar[rk] + ar_poff;
  uint4* const ar_rk_p1 = ar_rk_base + (p1 * NC_T + i) * 32;
  uint4* const ar_rk_p2 = ar_rk_base + (p2 * NC_T + i) * 32;
  uint4* const ar_rk_p3 = ar_rk_base + (p3 * NC_T + i) * 32;

  const size_t lora_poff = static_cast<size_t>(page4) * LORA_PAGE_U4;
  uint4* const lora_rk = a.lora[rk] + lora_poff;
  uint4* const lora_p1 = a.lora[p1] + lora_poff;
  uint4* const lora_p2 = a.lora[p2] + lora_poff;
  uint4* const lora_p3 = a.lora[p3] + lora_poff;

  const size_t hb_poff = static_cast<size_t>(page4) * HB_PAGE_U4;
  uint4* const hb_rk_base = a.hb[rk] + hb_poff;
  uint4* const hb_p1 = a.hb[p1] + hb_poff + (rk * NC_T + i) * 8;
  uint4* const hb_p2 = a.hb[p2] + hb_poff + (rk * NC_T + i) * 8;
  uint4* const hb_p3 = a.hb[p3] + hb_poff + (rk * NC_T + i) * 8;
  uint4* const hb_rk_p1 = hb_rk_base + (p1 * NC_T + i) * 8;
  uint4* const hb_rk_p2 = hb_rk_base + (p2 * NC_T + i) * 8;
  uint4* const hb_rk_p3 = hb_rk_base + (p3 * NC_T + i) * 8;

  // ---- Stage 1b & 1c
  half resv[4], nwv[4];
  half p0_h = __float2half_rn(0.f);
  uint2 inj_raw = make_uint2(0u, 0u);
  half iw_h = __float2half_rn(0.f);
  if (warp < 8) {
    const half* const inj_w_base = FP16_W ? a.wd_sc : (a.wd_sc + 16384);
    iw_h =
        __ldg(inj_w_base + static_cast<size_t>(i * 4 + (warp & 3)) * 32 + lane);
    if (act) {
      if constexpr (QPN8_MODE == 3) {
        p0_h = __ldg(a.p0 + row * HD_T + col);
      }
      inj_raw = __ldg(reinterpret_cast<const uint2*>(a.inj + row * 4));
#if OPT_WD_WU_HBM_STAGGER
      const bool flip_r =
          ((OPT_WD_WU_HBM_STAGGER == 2 ? (i + row) : i) & 1) != 0;
      if (flip_r) {
        resv[1] = ld_res_half(a.res + row * KD_T + 1 * HD_T + col);
        nwv[1] = __ldg(a.nw + (a.nw_full ? 1 * HD_T + col : col));
        resv[3] = ld_res_half(a.res + row * KD_T + 3 * HD_T + col);
        nwv[3] = __ldg(a.nw + (a.nw_full ? 3 * HD_T + col : col));
        resv[0] = ld_res_half(a.res + row * KD_T + 0 * HD_T + col);
        nwv[0] = __ldg(a.nw + (a.nw_full ? 0 * HD_T + col : col));
        resv[2] = ld_res_half(a.res + row * KD_T + 2 * HD_T + col);
        nwv[2] = __ldg(a.nw + (a.nw_full ? 2 * HD_T + col : col));
      } else {
        resv[0] = ld_res_half(a.res + row * KD_T + 0 * HD_T + col);
        nwv[0] = __ldg(a.nw + (a.nw_full ? 0 * HD_T + col : col));
        resv[2] = ld_res_half(a.res + row * KD_T + 2 * HD_T + col);
        nwv[2] = __ldg(a.nw + (a.nw_full ? 2 * HD_T + col : col));
        resv[1] = ld_res_half(a.res + row * KD_T + 1 * HD_T + col);
        nwv[1] = __ldg(a.nw + (a.nw_full ? 1 * HD_T + col : col));
        resv[3] = ld_res_half(a.res + row * KD_T + 3 * HD_T + col);
        nwv[3] = __ldg(a.nw + (a.nw_full ? 3 * HD_T + col : col));
      }
#else
  #pragma unroll
      for (int b = 0; b < 4; ++b) {
        resv[b] = ld_res_half(a.res + row * KD_T + b * HD_T + col);
        nwv[b] = __ldg(a.nw + (a.nw_full ? b * HD_T + col : col));
      }
#endif
    }
  }

  if constexpr (QPN8_MODE == 1 || QPN8_MODE == 2) {
    if (warp >= 8) {
      const int dw = warp - 8;
      if constexpr (FP16_W) {
#if !OPT_M1_EARLY_WD_BEFORE_SYNC
        const uint4* const wp =
            a.wd_q8 + static_cast<size_t>(i * 8 + dw) * 4 * 32 + lane;
  #if OPT_WD_WU_HBM_STAGGER == 2
        load_w4_rot(wreg, wp, i + dw);
  #else
        load_w4_rot(wreg, wp, i);
  #endif
        if (i == 0 || i == NC_T - 1) {
          const char* const up_pf = reinterpret_cast<const char*>(
              a.wu_q8 + static_cast<size_t>(i * 8 + dw) * 4 * 32);
          pf_l2(up_pf + lane * 32);
          pf_l2(up_pf + (32 + lane) * 32);
        }
#endif
      } else {
        const int wd_w = dw >> 1;
        const int shalf = dw & 1;
        const uint4* const wp =
            a.wd_q8 + static_cast<size_t>(i * 4 + wd_w) * 4 * 32 + lane;
        wreg[0] = ldgv(wp + (shalf * 2 + 0) * 32);
        wreg[1] = ldgv(wp + (shalf * 2 + 1) * 32);
        wd_sc_h = __ldg(a.wd_sc + static_cast<size_t>(i * 4 + wd_w) * 2 * 32 +
                        shalf * 32 + lane);
      }
    } else if constexpr (!FP16_W) {
      if (warp >= 3 && warp < 7) {
        const int b = warp - 3;
        const char* const p = reinterpret_cast<const char*>(
            a.wu_q8 + static_cast<size_t>(i * 4 + b) * 4 * 32);
        pf_l2(p + lane * 32);
        pf_l2(p + (32 + lane) * 32);
      }
    }
  }

  if (warp < 3 && lane < n_ar4) {
    uint4* const src =
        (warp == 0) ? ar_rk_p1 : ((warp == 1) ? ar_rk_p2 : ar_rk_p3);
    uint4 pv;
    const long long start = clock64();
    unsigned iter = 0u;
    do {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(pv.x), "=r"(pv.y), "=r"(pv.z), "=r"(pv.w)
                   : "l"(src + lane));
      if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
        __trap();
    } while (has_sentinel_u4_1hop(pv));
    reinterpret_cast<uint4*>(&s_peer[warp][0][0])[lane] = pv;
  }
  if (warp < 8) {
    asm volatile("bar.sync 1, 256;" ::: "memory");
  }
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt2 = gtime_ns_1hop();
  }

  // ---- Stage 2: Combine + sq4 + xs (warps 0..7, overlapped with wd_fp16!)
  float4* const sq4 = reinterpret_cast<float4*>(a.sq);
#if OPT_OH2_REG
  half2 o_h2[2];
#else
  float o[4];
#endif
  if (warp < 8) {
    float g[4];
    if (act) {
      float g_lane = 0.f;
      if (lane < 4) {
        const unsigned iw = (lane & 2) ? inj_raw.y : inj_raw.x;
        const uint16_t ih =
            static_cast<uint16_t>((lane & 1) ? (iw >> 16) : (iw & 0xffffu));
        const half old = __ushort_as_half(ih);
        g_lane = a.input_is_multiplier ? __half2float(old) : injection_multiplier(old);
      }
      g[0] = __shfl_sync(0xffffffffu, g_lane, 0);
      g[1] = __shfl_sync(0xffffffffu, g_lane, 1);
      g[2] = __shfl_sync(0xffffffffu, g_lane, 2);
      g[3] = __shfl_sync(0xffffffffu, g_lane, 3);

      if constexpr (QPN8_MODE == 3) {
        v = __half2float(p0_h);
      }
      const float x1 = __half2float(__ushort_as_half(s_peer[0][row][lane]));
      const float x2 = __half2float(__ushort_as_half(s_peer[1][row][lane]));
      const float x3 = __half2float(__ushort_as_half(s_peer[2][row][lane]));
      const float near = (rk & 1) ? x1 + v : v + x1;
      const float far = (rk & 1) ? x3 + x2 : x2 + x3;
      v = (rk & 2) ? far + near : near + far;
    }

    const float B = __half2float(finite_half(v));
    float sums[4];
#if OPT_OH2_REG
    float o_tmp[4];
    half oh[4];
  #pragma unroll
    for (int b = 0; b < 4; ++b) {
      oh[b] = inject(resv[b], B, g[b]);
      o_tmp[b] = __half2float(oh[b]);
      sums[b] = act ? o_tmp[b] * o_tmp[b] : 0.f;
    }
    o_h2[0] = __halves2half2(oh[0], oh[1]);
    o_h2[1] = __halves2half2(oh[2], oh[3]);
#else
  #pragma unroll
    for (int b = 0; b < 4; ++b) {
      const half h = inject(resv[b], B, g[b]);
      o[b] = __half2float(h);
      sums[b] = act ? o[b] * o[b] : 0.f;
    }
#endif
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
      for (int b = 0; b < 4; ++b)
        sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
    }
    if (lane == 0 && act) {
      sq4[row * NC_T + i] = make_float4(sums[0], sums[1], sums[2], sums[3]);
    }
    const float my_sum =
        (lane == 0)
            ? sums[0]
            : ((lane == 1) ? sums[1] : ((lane == 2) ? sums[2] : sums[3]));
    float inv_lane = 0.f;
    if (lane < 4) {
      inv_lane = fast_rsqrtf(my_sum * (1.f / 32.f) + a.eps);
      const float lsc_lane = fast_rcpf(inv_lane);
      rr[row][lane] = act ? lsc_lane : 0.f;
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float inv_lsc = __shfl_sync(0xffffffffu, inv_lane, b);
#if OPT_OH2_REG
      const float o_scaled = o_tmp[b] * inv_lsc;
#else
      const float o_scaled = o[b] * inv_lsc;
#endif
      const float xs_f = fminf(
          fmaxf(o_scaled + o_scaled * __half2float(nwv[b]), -65504.f), 65504.f);
      xs[row][b * 32 + lane] =
          act ? __float2half_rn(xs_f) : __float2half_rn(0.f);
    }
  }
  __syncthreads();
#if OPT_SINGLE_BASE_ONLY
  if (t == 0) base = ld_local_u32(a.bar + 3);
#endif

  // ---- Stage 3: 8-warp bank-free half2 wd MMA + 8-warp inj
  if (warp >= 8) {
    const int dw = warp - 8;
    const int tile_d = dw >> 2;
    const int kh_d = (dw >> 1) & 1;
    const int shalf = dw & 1;
    const int b_out = 2 * kh_d + shalf;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if constexpr (FP16_W) {
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int k = (kh_d * 4 + shalf * 2 + s) * 16;
        const uint4 x0 = *reinterpret_cast<const uint4*>(&xs[r8][k]);
        const uint4 x1 = *reinterpret_cast<const uint4*>(&xs[r8][k + 8]);
        const uint4 w0 = wreg[s * 2 + 0];
        const uint4 w1 = wreg[s * 2 + 1];
        mma(acc, x0.x, x0.y, w0.x, w0.y);
        mma(acc, x0.z, x0.w, w0.z, w0.w);
        mma(acc, x1.x, x1.y, w1.x, w1.y);
        mma(acc, x1.z, x1.w, w1.z, w1.w);
      }
      const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int rw_od = rw_ev | 2;
      const int np_lo = tile_d * 16 + quad * 4 + ((lane >> 1) & 1);
      const int np_hi = np_lo + 2;
      if (rw_ev < M) {
        const float r_ev = rr[rw_ev][b_out];
        sh.st3.dp_h2[b_out][rw_ev][dp_swz_np(np_lo, rw_ev, b_out)] =
            __floats2half2_rn(acc[0] * r_ev, acc[1] * r_ev);
        sh.st3.dp_h2[b_out][rw_ev][dp_swz_np(np_hi, rw_ev, b_out)] =
            __floats2half2_rn(acc[4] * r_ev, acc[5] * r_ev);
      }
      if (rw_od < M) {
        const float r_od = rr[rw_od][b_out];
        sh.st3.dp_h2[b_out][rw_od][dp_swz_np(np_lo, rw_od, b_out)] =
            __floats2half2_rn(acc[2] * r_od, acc[3] * r_od);
        sh.st3.dp_h2[b_out][rw_od][dp_swz_np(np_hi, rw_od, b_out)] =
            __floats2half2_rn(acc[6] * r_od, acc[7] * r_od);
      }
    } else {
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int k = (kh_d * 4 + shalf * 2 + s) * 16;
        const uint4 x0 = *reinterpret_cast<const uint4*>(&xs[r8][k]);
        const uint4 x1 = *reinterpret_cast<const uint4*>(&xs[r8][k + 8]);
        half2 bw[8];
        int8x8_to_half2x4_hcx(make_uint2(wreg[s].x, wreg[s].y), bw + 0);
        int8x8_to_half2x4_hcx(make_uint2(wreg[s].z, wreg[s].w), bw + 4);
        const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
        mma(acc, x0.x, x0.y, B[0], B[1]);
        mma(acc, x0.z, x0.w, B[2], B[3]);
        mma(acc, x1.x, x1.y, B[4], B[5]);
        mma(acc, x1.z, x1.w, B[6], B[7]);
      }
      const float sf = __half2float(wd_sc_h);
      const float s_0 = __shfl_sync(0xffffffffu, sf, c0);
      const float s_1 = __shfl_sync(0xffffffffu, sf, c0 + 1);
      const float s_2 = __shfl_sync(0xffffffffu, sf, c0 + 4);
      const float s_3 = __shfl_sync(0xffffffffu, sf, c0 + 5);
      const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int rw_od = rw_ev | 2;
      const int np_lo = tile_d * 16 + quad * 4 + ((lane >> 1) & 1);
      const int np_hi = np_lo + 2;
      if (rw_ev < M) {
        const float r_ev = rr[rw_ev][b_out];
        sh.st3.dp_h2[b_out][rw_ev][dp_swz_np(np_lo, rw_ev, b_out)] =
            __floats2half2_rn(acc[0] * s_0 * r_ev, acc[1] * s_1 * r_ev);
        sh.st3.dp_h2[b_out][rw_ev][dp_swz_np(np_hi, rw_ev, b_out)] =
            __floats2half2_rn(acc[4] * s_2 * r_ev, acc[5] * s_3 * r_ev);
      }
      if (rw_od < M) {
        const float r_od = rr[rw_od][b_out];
        sh.st3.dp_h2[b_out][rw_od][dp_swz_np(np_lo, rw_od, b_out)] =
            __floats2half2_rn(acc[2] * s_0 * r_od, acc[3] * s_1 * r_od);
        sh.st3.dp_h2[b_out][rw_od][dp_swz_np(np_hi, rw_od, b_out)] =
            __floats2half2_rn(acc[6] * s_2 * r_od, acc[7] * s_3 * r_od);
      }
    }
  } else {
    const int b = warp & 3;
    const int rh = warp >> 2;
    const float iw = __half2float(iw_h);
    const int rw_beg = rh * 4;
    const int rw_end = (M < rw_beg + 4) ? M : (rw_beg + 4);
    for (int rw = rw_beg; rw < rw_end; ++rw) {
      float acc_i = __half2float(xs[rw][b * 32 + lane]) * iw;
#pragma unroll
      for (int s = 16; s > 0; s >>= 1)
        acc_i += __shfl_xor_sync(0xffffffffu, acc_i, s);
      if (lane == 0) {
        sh.st3.dp_inj[rw][b] = __float2half_rn(acc_i * rr[rw][b]);
      }
    }
  }
  __syncthreads();

  if (warp < 8) {
    const int rw_d = t >> 5;
    if (rw_d < M) {
      const int blk8_d = (t >> 2) & 7;
      const int v_i = t & 3;
      const int blk8_swz = blk8_d ^ (rw_d & 4) ^ ((v_i << 1) & 7);
      uint4 val = reinterpret_cast<const uint4*>(
          &sh.st3.dp_h2[v_i][rw_d][blk8_swz * 4])[0];
      if (rw_d & 1) {
        val = make_uint4(val.z, val.w, val.x, val.y);
      }
      const int slot = rw_d * 8 + blk8_d;
#if OPT_DPART_XOR_SWIZZLE
      const int cta_pos = i ^ slot;
#else
      const int cta_pos = i;
#endif
      reinterpret_cast<uint4*>(a.dpart)[(slot * NC_T + cta_pos) * 4 + v_i] =
          val;
    }
    if (t < M) {
      reinterpret_cast<uint2*>(a.dpart)[32768 + t * NC_T + i] =
          reinterpret_cast<const uint2*>(&sh.st3.dp_inj[t][0])[0];
    }
  }

  grid_bar_epoch(a.bar + 2, base + NC_T);
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt3 = gtime_ns_1hop();
  }

  // ---- Stage 4: Unified fast Stage 4 on ALL 64 CTAs!
  const int rw4 = i >> 3;
  const int blk8 = i & 7;
  const bool has4 = (rw4 < M);
  half wu_sc_h = __float2half_rn(0.f);

  if (warp < 8 && has4) {
    // Invert the row-local packing swizzle to follow row zero's reduction order.
    const uint4 dpack = __ldcg(reinterpret_cast<const uint4*>(a.dpart) +
                               (rw4 * 8 + blk8) * NC_T * 4 +
                           (OPT_DPART_XOR_SWIZZLE ? t ^ (rw4 * 8 * 4) : t));
    const float2 f0a =
        __half22float2(*reinterpret_cast<const half2*>(&dpack.x));
    const float2 f0b =
        __half22float2(*reinterpret_cast<const half2*>(&dpack.y));
    const float2 f1a =
        __half22float2(*reinterpret_cast<const half2*>(&dpack.z));
    const float2 f1b =
        __half22float2(*reinterpret_cast<const half2*>(&dpack.w));
    float p[8] = {f0a.x, f0a.y, f0b.x, f0b.y, f1a.x, f1a.y, f1b.x, f1b.y};
#pragma unroll
    for (int s = 4; s <= 16; s <<= 1) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        p[k] += __shfl_xor_sync(0xffffffffu, p[k], s);
      }
    }
    if (lane < 4) {
      *reinterpret_cast<float4*>(&sh.st4_red4[warp][lane][0]) =
          make_float4(p[0], p[1], p[2], p[3]);
      *reinterpret_cast<float4*>(&sh.st4_red4[warp][lane][4]) =
          make_float4(p[4], p[5], p[6], p[7]);
    }
  } else if (warp == 8 && has4) {
    const float4 q0 = __ldcg(sq4 + rw4 * NC_T + lane);
    const float4 q1 = __ldcg(sq4 + rw4 * NC_T + 32 + lane);
    float sums[4] = {q0.x + q1.x, q0.y + q1.y, q0.z + q1.z, q0.w + q1.w};
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
      for (int b = 0; b < 4; ++b)
        sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
    }
    const float my_sum =
        (lane == 0)
            ? sums[0]
            : ((lane == 1) ? sums[1] : ((lane == 2) ? sums[2] : sums[3]));
    if (lane < 4) {
      rr[rw4][lane] = rsqrtf(my_sum * (1.f / 2048.f) + a.eps);
    }
  }

  if (warp < 9) {
    asm volatile("bar.sync 1, 288;" ::: "memory");
  }
  if (has4 && warp == 0) {
    unsigned h_lane = 0u;
    if (lane < 8) {
      float q = 0.f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float pb = (sh.st4_red4[0][b][lane] + sh.st4_red4[1][b][lane]) +
                         (sh.st4_red4[2][b][lane] + sh.st4_red4[3][b][lane]) +
                         (sh.st4_red4[4][b][lane] + sh.st4_red4[5][b][lane]) +
                         (sh.st4_red4[6][b][lane] + sh.st4_red4[7][b][lane]);
        q = fmaf(rr[rw4][b], pb, q);
      }
      const float xx = quarter_logit(finite_half(q));
#if OPT_FAST_S4_SIGM
      const half hv = __float2half_rn(xx * fast_sigm(xx));
#else
      const half hv = __float2half_rn(xx * sigm(xx));
#endif
      h_lane = escape_sentinel_u16_1hop(__half_as_ushort(hv));
    }
    const unsigned p_lo =
        h_lane | (__shfl_down_sync(0xffffffffu, h_lane, 1) << 16);
    const uint4 pv = make_uint4(
        __shfl_sync(0xffffffffu, p_lo, 0), __shfl_sync(0xffffffffu, p_lo, 2),
        __shfl_sync(0xffffffffu, p_lo, 4), __shfl_sync(0xffffffffu, p_lo, 6));
    if (lane == 0) {
      const int l_u4_off = lora_off_u4(rw4, rk * 8 + blk8);
      st_vol4(lora_p1 + l_u4_off, pv);
      st_vol4(lora_p2 + l_u4_off, pv);
      st_vol4(lora_p3 + l_u4_off, pv);
      st_vol4(lora_rk + l_u4_off, pv);
    }
  }
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt4 = gtime_ns_1hop();
  }

  // ---- Stage 5a: Collect 32-L2-slice lora_rk + streaming wu_fp16 load
  if (i != 0 && warp >= 8) {
    const int wu_idx = warp - 8;
    if constexpr (FP16_W) {
      const uint4* const up =
          a.wu_q8 + static_cast<size_t>(i * 8 + wu_idx) * 4 * 32 + lane;
#if OPT_WD_WU_HBM_STAGGER == 2
      load_w4_rot(wreg, up, i + wu_idx);
#else
      load_w4_rot(wreg, up, i);
#endif
    } else {
      const int uw = wu_idx >> 1;
      const int uh = wu_idx & 1;
      const uint4* const up =
          a.wu_q8 + static_cast<size_t>(i * 4 + uw) * 4 * 32 + lane;
      wreg[0] = ldgv(up + (uh * 2 + 0) * 32);
      wreg[1] = ldgv(up + (uh * 2 + 1) * 32);
      wu_sc_h = __ldg(a.wu_sc + static_cast<size_t>(i * 4 + uw) * 32 + lane);
    }
  }

  float xv_reg[4] = {0.f, 0.f, 0.f, 0.f};
  if (i == 0) {
    if (warp < 8) {
      uint4 lv = make_uint4(0u, 0u, 0u, 0u);
      if (warp < M) {
        const uint4* const lp = lora_rk + lora_off_u4(warp, lane);
        const long long start = clock64();
        unsigned iter = 0u;
        do {
          asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(lv.x), "=r"(lv.y), "=r"(lv.z), "=r"(lv.w)
                       : "l"(lp));
          if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
            __trap();
        } while (has_sentinel_u4_1hop(lv));
      }
      asm volatile("bar.sync 1, 256;" ::: "memory");
      if (t == 0) {
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(a.bar + 4),
                     "r"(tag)
                     : "memory");
      }
      *reinterpret_cast<uint4*>(&sh.st5.ls[warp][lane * 8]) = lv;
    } else {
      const int wu_idx = warp - 8;
      if constexpr (FP16_W) {
        const uint4* const up =
            a.wu_q8 + static_cast<size_t>(wu_idx) * 4 * 32 + lane;
#if OPT_WD_WU_HBM_STAGGER == 2
        load_w4_rot(wreg, up, wu_idx);
#else
        load_w4_rot(wreg, up, 0);
#endif
      } else {
        const int uw = wu_idx >> 1;
        const int uh = wu_idx & 1;
        const uint4* const up =
            a.wu_q8 + static_cast<size_t>(uw) * 4 * 32 + lane;
        wreg[0] = ldgv(up + (uh * 2 + 0) * 32);
        wreg[1] = ldgv(up + (uh * 2 + 1) * 32);
        wu_sc_h = __ldg(a.wu_sc + static_cast<size_t>(uw) * 32 + lane);
      }
      if (warp >= 9) {
        const int r_ex = warp - 8;
        if (r_ex < M) {
          const float4 q0 = __ldcg(sq4 + r_ex * NC_T + lane);
          const float4 q1 = __ldcg(sq4 + r_ex * NC_T + 32 + lane);
          float sums[4] = {q0.x + q1.x, q0.y + q1.y, q0.z + q1.z, q0.w + q1.w};
#pragma unroll
          for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
            for (int b = 0; b < 4; ++b)
              sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
          }
          const float my_sum =
              (lane == 0)
                  ? sums[0]
                  : ((lane == 1) ? sums[1] : ((lane == 2) ? sums[2] : sums[3]));
          if (lane < 4) {
            rr[r_ex][lane] = rsqrtf(my_sum * (1.f / 2048.f) + a.eps);
          }
        }
      }
    }
    __syncthreads();
  } else {
    if (warp < 8) {
      float rrms_reg[4] = {0.f, 0.f, 0.f, 0.f};
      uint2 ih0 = make_uint2(0u, 0u), ih1 = make_uint2(0u, 0u);
      if (i == inj_cta && act) {
        const uint2* const dph_inj =
            reinterpret_cast<const uint2*>(a.dpart) + 32768;
        ih0 = ldcg2(dph_inj + row * NC_T + lane);
        ih1 = ldcg2(dph_inj + row * NC_T + 32 + lane);
      }
      if (act) {
        const float4 q0 = __ldcg(sq4 + row * NC_T + lane);
        const float4 q1 = __ldcg(sq4 + row * NC_T + 32 + lane);
        float sums[4] = {q0.x + q1.x, q0.y + q1.y, q0.z + q1.z, q0.w + q1.w};
#pragma unroll
        for (int s = 16; s > 0; s >>= 1)
#pragma unroll
          for (int b = 0; b < 4; ++b)
            sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
        const float my_sum =
            (lane == 0)
                ? sums[0]
                : ((lane == 1) ? sums[1] : ((lane == 2) ? sums[2] : sums[3]));
        float rrms_lane = 0.f;
        if (lane < 4) rrms_lane = rsqrtf(my_sum * (1.f / 2048.f) + a.eps);
        rrms_reg[0] = __shfl_sync(0xffffffffu, rrms_lane, 0);
        rrms_reg[1] = __shfl_sync(0xffffffffu, rrms_lane, 1);
        rrms_reg[2] = __shfl_sync(0xffffffffu, rrms_lane, 2);
        rrms_reg[3] = __shfl_sync(0xffffffffu, rrms_lane, 3);
#if OPT_OH2_REG
        const float2 of0 = __half22float2(o_h2[0]);
        const float2 of1 = __half22float2(o_h2[1]);
        const float ofv[4] = {of0.x, of0.y, of1.x, of1.y};
        if ((lane >> 3) == rk) {
  #pragma unroll
          for (int b = 0; b < 4; ++b) {
            float y = ofv[b] * rrms_reg[b];
            y += y * __half2float(nwv[b]);
            xv_reg[b] = __half2float(__float2half_rn(y));
          }
        }
        st_res_half(a.res_out + row * KD_T + 0 * HD_T + col,
                    __low2half(o_h2[0]));
        st_res_half(a.res_out + row * KD_T + 1 * HD_T + col,
                    __high2half(o_h2[0]));
        st_res_half(a.res_out + row * KD_T + 2 * HD_T + col,
                    __low2half(o_h2[1]));
        st_res_half(a.res_out + row * KD_T + 3 * HD_T + col,
                    __high2half(o_h2[1]));
#else
        if ((lane >> 3) == rk) {
  #pragma unroll
          for (int b = 0; b < 4; ++b) {
            float y = o[b] * rrms_reg[b];
            y += y * __half2float(nwv[b]);
            xv_reg[b] = __half2float(__float2half_rn(y));
          }
        }
  #pragma unroll
        for (int b = 0; b < 4; ++b) {
          st_res_half(a.res_out + row * KD_T + b * HD_T + col,
                      __float2half_rn(o[b]));
        }
#endif
      }
      if (i == inj_cta) {
        if (act) {
          const float2 g0a =
              __half22float2(*reinterpret_cast<const half2*>(&ih0.x));
          const float2 g0b =
              __half22float2(*reinterpret_cast<const half2*>(&ih0.y));
          const float2 g1a =
              __half22float2(*reinterpret_cast<const half2*>(&ih1.x));
          const float2 g1b =
              __half22float2(*reinterpret_cast<const half2*>(&ih1.y));
          float ipb[4] = {g0a.x + g1a.x, g0a.y + g1a.y, g0b.x + g1b.x,
                          g0b.y + g1b.y};
#pragma unroll
          for (int s = 16; s > 0; s >>= 1)
#pragma unroll
            for (int b = 0; b < 4; ++b)
              ipb[b] += __shfl_xor_sync(0xffffffffu, ipb[b], s);
          float iq = 0.f;
#pragma unroll
          for (int b = 0; b < 4; ++b) iq = fmaf(rrms_reg[b], ipb[b], iq);
          if (lane == 0) {
            s_inj_h[row] =
                escape_sentinel_u16_1hop(__half_as_ushort(finite_half(iq)));
          }
        } else if (lane == 0) {
          s_inj_h[row] = 0u;
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (warp == 0 && lane == 0) {
          const uint4 iv_out = *reinterpret_cast<const uint4*>(&s_inj_h[0]);
          const int ioff = inj_off_u4(rk);
          st_vol4(lora_p1 + ioff, iv_out);
          st_vol4(lora_p2 + ioff, iv_out);
          st_vol4(lora_p3 + ioff, iv_out);
          st_vol4(lora_rk + ioff, iv_out);
        }
      }
      if (t == 0) {
        unsigned v_bar;
        unsigned* const bp = a.bar + 4;
        const long long start = clock64();
        unsigned iter = 0u;
        do {
          asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                       : "=r"(v_bar)
                       : "l"(bp)
                       : "memory");
          if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
            __trap();
        } while (v_bar != tag);
      }
      asm volatile("bar.sync 1, 256;" ::: "memory");
      uint4 lv = make_uint4(0u, 0u, 0u, 0u);
      const int r_ld = (warp + i) & 7;
      const int c_ld = (lane + (i << 3)) & 31;  // 128B aligned rank rotation!
      if (r_ld < M) {
        lv = __ldcg(lora_rk + lora_off_u4(r_ld, c_ld));
      }
      *reinterpret_cast<uint4*>(&sh.st5.ls[r_ld][c_ld * 8]) = lv;
    }
    __syncthreads();
  }

  if constexpr (PROF) {
    if (i == 0 && t == 0) pt5 = gtime_ns_1hop();
  }

  // ---- Stage 5b: Pure 8-warp wu MMA (warps 8..15) + 0.01us CTA 0 xv_reg!
  if (warp >= 8) {
    const int wu_idx = warp - 8;
    const int uw = wu_idx >> 1;
    const int uh = wu_idx & 1;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if constexpr (FP16_W) {
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int k = (uw * 4 + uh * 2 + s) * 16;
        const uint4 x0 = *reinterpret_cast<const uint4*>(&sh.st5.ls[r8][k]);
        const uint4 x1 = *reinterpret_cast<const uint4*>(&sh.st5.ls[r8][k + 8]);
        const uint4 w0 = wreg[s * 2 + 0];
        const uint4 w1 = wreg[s * 2 + 1];
        mma(acc, x0.x, x0.y, w0.x, w0.y);
        mma(acc, x0.z, x0.w, w0.z, w0.w);
        mma(acc, x1.x, x1.y, w1.x, w1.y);
        mma(acc, x1.z, x1.w, w1.z, w1.w);
      }
#if OPT_FLOAT2_SMEM_ST
      {
        const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
        const int rw_od = rw_ev | 2;
        const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;
        *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_ev][c_lo]) =
            make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_od][c_lo]) =
            make_float2(acc[2], acc[3]);
        *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_ev][c_lo + 4]) =
            make_float2(acc[4], acc[5]);
        *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_od][c_lo + 4]) =
            make_float2(acc[6], acc[7]);
      }
#else
  #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int rw = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int hh = (e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2);
        sh.st5.red[wu_idx][rw][quad * 8 + hh] = acc[e];
      }
#endif
    } else {
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int k = (uw * 4 + uh * 2 + s) * 16;
        const uint4 x0 = *reinterpret_cast<const uint4*>(&sh.st5.ls[r8][k]);
        const uint4 x1 = *reinterpret_cast<const uint4*>(&sh.st5.ls[r8][k + 8]);
        half2 bw[8];
        int8x8_to_half2x4_hcx(make_uint2(wreg[s].x, wreg[s].y), bw + 0);
        int8x8_to_half2x4_hcx(make_uint2(wreg[s].z, wreg[s].w), bw + 4);
        const unsigned* const B = reinterpret_cast<const unsigned*>(bw);
        mma(acc, x0.x, x0.y, B[0], B[1]);
        mma(acc, x0.z, x0.w, B[2], B[3]);
        mma(acc, x1.x, x1.y, B[4], B[5]);
        mma(acc, x1.z, x1.w, B[6], B[7]);
      }
      const float sc_f = __half2float(wu_sc_h);
      const float sc0 = __shfl_sync(0xffffffffu, sc_f, c0);
      const float sc1 = __shfl_sync(0xffffffffu, sc_f, c0 + 1);
      const float sc2 = __shfl_sync(0xffffffffu, sc_f, c0 + 4);
      const float sc3 = __shfl_sync(0xffffffffu, sc_f, c0 + 5);
#if OPT_FLOAT2_SMEM_ST
      {
        const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
        const int rw_od = rw_ev | 2;
        const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;
        *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_ev][c_lo]) =
            make_float2(acc[0] * sc0, acc[1] * sc1);
        *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_od][c_lo]) =
            make_float2(acc[2] * sc0, acc[3] * sc1);
        *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_ev][c_lo + 4]) =
            make_float2(acc[4] * sc2, acc[5] * sc3);
        *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_od][c_lo + 4]) =
            make_float2(acc[6] * sc2, acc[7] * sc3);
      }
#else
  #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int rw = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int hh = (e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2);
        const float sc_e =
            (e & 4) ? ((e & 1) ? sc3 : sc2) : ((e & 1) ? sc1 : sc0);
        sh.st5.red[wu_idx][rw][quad * 8 + hh] = acc[e] * sc_e;
      }
#endif
    }
  } else if (i == 0 && act) {
    if ((lane >> 3) == rk) {
#if OPT_OH2_REG
      const float2 of0 = __half22float2(o_h2[0]);
      const float2 of1 = __half22float2(o_h2[1]);
      const float ofv[4] = {of0.x, of0.y, of1.x, of1.y};
  #pragma unroll
      for (int b = 0; b < 4; ++b) {
        float y = ofv[b] * rr[row][b];
        y += y * __half2float(nwv[b]);
        xv_reg[b] = __half2float(__float2half_rn(y));
      }
#else
  #pragma unroll
      for (int b = 0; b < 4; ++b) {
        float y = o[b] * rr[row][b];
        y += y * __half2float(nwv[b]);
        xv_reg[b] = __half2float(__float2half_rn(y));
      }
#endif
    }
  }
  __syncthreads();
  if constexpr (PROF) {
    if (i == 0 && t == 0) pt6 = gtime_ns_1hop();
  }

  // ---- Stage 5c: Gate-mix + 128B coalesced 3-warp hb push/poll + overlapped
  // clrs
  if (act) {
    const float u_lane = (sh.st5.red[0][row][lane] + sh.st5.red[1][row][lane]) +
                         (sh.st5.red[2][row][lane] + sh.st5.red[3][row][lane]) +
                         (sh.st5.red[4][row][lane] + sh.st5.red[5][row][lane]) +
                         (sh.st5.red[6][row][lane] + sh.st5.red[7][row][lane]);
    const float up_logit = __half2float(finite_half(u_lane));
#if OPT_FAST_S5C_SIGM
    const float sg_lane = __half2float(__float2half_rn(fast_sigm(up_logit)));
#else
    const float sg_lane = __half2float(__float2half_rn(sigm(up_logit)));
#endif
    const int h8 = lane & 7;
    float mixed = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float sg = __shfl_sync(0xffffffffu, sg_lane, b * 8 + h8);
      if ((lane >> 3) == rk) {
        mixed += __half2float(__float2half_rn(sg * xv_reg[b]));
      }
    }
    if ((lane >> 3) == rk) {
      const half out_h = __float2half_rn(mixed * 0.25f);
      if constexpr (Batched && PrepareInstruction) own[row][h8] = __half_as_ushort(out_h);
      a.blk_out[row * HD_T + col] = out_h;
      sh.st5.s_hb[row][h8] = escape_sentinel_u16_1hop(__half_as_ushort(out_h));
    }
  }
  if (warp < 8) {
    asm volatile("bar.sync 1, 256;" ::: "memory");
  }
  if (warp < 3 && lane < M) {
    uint4* const dst = (warp == 0) ? hb_p1 : ((warp == 1) ? hb_p2 : hb_p3);
    st_vol4(dst + lane,
            reinterpret_cast<const uint4*>(&sh.st5.s_hb[0][0])[lane]);
  }
  if (i == 0 && act) {
#if OPT_OH2_REG
    st_res_half(a.res_out + row * KD_T + 0 * HD_T + col, __low2half(o_h2[0]));
    st_res_half(a.res_out + row * KD_T + 1 * HD_T + col, __high2half(o_h2[0]));
    st_res_half(a.res_out + row * KD_T + 2 * HD_T + col, __low2half(o_h2[1]));
    st_res_half(a.res_out + row * KD_T + 3 * HD_T + col, __high2half(o_h2[1]));
#else
  #pragma unroll
    for (int b = 0; b < 4; ++b) {
      st_res_half(a.res_out + row * KD_T + b * HD_T + col,
                  __float2half_rn(o[b]));
    }
#endif
  } else if (warp >= 8 && warp < 11 && lane < n_ar4) {
    uint4* const src =
        (warp == 8) ? ar_rk_p1 : ((warp == 9) ? ar_rk_p2 : ar_rk_p3);
    st_vol4(src + lane,
            make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu));
  } else if (warp >= 11 && warp < 14 && lane < 8) {
    // Reclaim the entire peer block page. Its previous and next batches can
    // both be wider than the batch performing this two-epoch-ahead reset.
    const size_t hb_clr_off = static_cast<size_t>(clr_page4) * HB_PAGE_U4;
    const int clr_p = (warp == 11) ? p1 : ((warp == 12) ? p2 : p3);
    uint4* const hb_clr = a.hb[rk] + hb_clr_off + (clr_p * NC_T + i) * 8;
    st_vol4(hb_clr + lane,
            make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu));
  } else if (i == inj_cta && warp == 14) {
    if (lane < 4) {
      const uint4* const ip = lora_rk + inj_off_u4(lane);
      uint4 iv;
      const long long start = clock64();
      unsigned iter = 0u;
      do {
        asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(iv.x), "=r"(iv.y), "=r"(iv.z), "=r"(iv.w)
                     : "l"(ip));
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
          __trap();
      } while (has_sentinel_u4_1hop(iv));
      *reinterpret_cast<uint4*>(&s_inj_all[lane][0]) = iv;
    }
    __syncwarp();
    if (lane < M * 4) {
      const int r_i = lane >> 2;
      const int c_i = lane & 3;
      a.inj_out[r_i * 4 + c_i] = __ushort_as_half(s_inj_all[c_i][r_i]);
    }
  } else if (warp == 15) {
    uint4* const lora_clr =
        a.lora[rk] + static_cast<size_t>(clr_page4) * LORA_PAGE_U4;
    const uint4 sent =
        make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
    const int idx4 = i * 4 + lane;
    if (lane < 4) {
      st_vol4(lora_clr + lora_off_u4(idx4 >> 5, idx4 & 31), sent);
    }
    if (i < 4 && lane == 4) {
      st_vol4(lora_clr + inj_off_u4(i), sent);
    }
  }
  if (warp < 3 && lane < M) {
    uint4* const src =
        (warp == 0) ? hb_rk_p1 : ((warp == 1) ? hb_rk_p2 : hb_rk_p3);
    const int src_rk = (warp == 0) ? p1 : ((warp == 1) ? p2 : p3);
    uint4 pv;
    const long long start = clock64();
    unsigned iter = 0u;
    do {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(pv.x), "=r"(pv.y), "=r"(pv.z), "=r"(pv.w)
                   : "l"(src + lane));
      if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
        __trap();
    } while (has_sentinel_u4_1hop(pv));
    const int index = lane * (HD_T / 8) + 4 * i + src_rk;
    reinterpret_cast<uint4*>(a.blk_out)[index] = pv;
    if constexpr (PrepareInstruction) {
      a.instruction_image[index] = ninfer::ops::detail::volta_scaled_fp16_pack8(pv);
    }
  }

  if constexpr (PrepareInstruction) {
    if (warp == 3 && lane < M) {
      const int index = lane * (HD_T / 8) + 4 * i + rk;
      const auto* mixed = reinterpret_cast<const uint4*>(a.blk_out);
      a.instruction_image[index] = ninfer::ops::detail::volta_scaled_fp16_pack8(Batched ? reinterpret_cast<const uint4*>(own)[lane] : mixed[index]);
    }
  }

  if constexpr (PROF) {
    if (i == 0) {
      __syncthreads();
      if (t == 0 && a.prof != nullptr) {
        const uint64_t pt7 = gtime_ns_1hop();
        uint64_t* const rec = a.prof + static_cast<size_t>(tag & 511u) * 10u;
        rec[0] = static_cast<uint64_t>(QPN8_MODE);
        rec[1] = static_cast<uint64_t>(tag);
        rec[2] = pt0;
        rec[3] = pt1;
        rec[4] = pt2;
        rec[5] = pt3;
        rec[6] = pt4;
        rec[7] = pt5;
        rec[8] = pt6;
        rec[9] = pt7;
      }
    }
  }

  if (i == 0 && t == 0) {
    a.bar[3] = base + NC_T;
    a.seq[0] = tag;
  }
}

template <int QPN8_MODE, bool PROF, bool FP16_W, bool PrepareInstruction = false>
__global__ __launch_bounds__(512,
                             1) void hcx_kernel_h2048_m8_1hop_w16(Args1Hop a) {
    mix_lane<QPN8_MODE,PROF,FP16_W,PrepareInstruction,false>(a,blockIdx.x);
}

struct Lanes { Args1Hop lane[8]; };
template<int Projection,bool Prepare>
__global__ __launch_bounds__(512,2) void mix_lanes(const __grid_constant__ Lanes args){
    // Each 64-CTA plane uses separate rank-local counters and peer rings.
#pragma unroll 1
    for(int i=blockIdx.x;i<8;i+=2){
        mix_lane<Projection,false,true,Prepare,true>(args.lane[i],blockIdx.y);
        __syncthreads();
    }
}

} // namespace hcx
} // namespace

namespace ninfer::ops {
namespace {

__global__ void apply_injection(const half* branch,const half* logits,half* residual) {
    const int channel=blockIdx.x*blockDim.x+threadIdx.x;
    const int stream=blockIdx.y;
    const int token=blockIdx.z;
    const int offset=(token*4+stream)*2048+channel;
    const float gain=hcx::injection_multiplier(logits[token*4+stream]);
    residual[offset]=hcx::inject(residual[offset],__half2float(branch[token*2048+channel]),gain);
}

void require_tensor(const Tensor& view,DType dtype,int channels,int rows,int alignment,const char* name) {
    if(!view.data || view.dtype!=dtype || view.ne[0]!=channels || view.ne[1]!=rows ||
       view.ne[2]!=1 || view.ne[3]!=1 || !view.is_contiguous() ||
       reinterpret_cast<std::uintptr_t>(view.data)%alignment!=0){
        throw std::invalid_argument(std::string("invalid W16 gated residual ")+name+" view, dtype="+
            std::to_string(static_cast<int>(view.dtype))+" shape="+std::to_string(view.ne[0])+"x"+
            std::to_string(view.ne[1])+" data alignment="+
            std::to_string(reinterpret_cast<std::uintptr_t>(view.data)%alignment));
    }
}

void require_span(DeviceSpan span,std::size_t bytes,int alignment) {
    if(!span.data || span.bytes<bytes || reinterpret_cast<std::uintptr_t>(span.data)%alignment!=0){
        throw std::invalid_argument("invalid W16 gated residual scratch span");
    }
}

void require_batch(const GatedResidualW16Batch& batch,bool projection,int rows) {
    if(!batch.weights || !batch.scratch){
        throw std::invalid_argument("W16 gated residual requires caller-owned weights and scratch");
    }
    const auto& w=*batch.weights;
    require_tensor(w.norm,DType::FP16,8192,1,16,"norm");
    require_tensor(w.down,DType::FP16,524288,1,16,"down");
    require_tensor(w.up,DType::FP16,524288,1,16,"up");
    require_tensor(w.injection,DType::FP16,8192,1,16,"injection");
    if(projection){
        require_tensor(w.projection_codes,DType::U8,2097152,1,16,"projection_codes");
        require_tensor(w.projection_scales,DType::FP16,16384,1,16,"projection_scales");
    }
    if(projection || batch.branch.data)require_tensor(batch.branch,DType::FP16,projection?1024:2048,rows,16,"branch");
    require_tensor(batch.residual,DType::FP16,8192,rows,16,"residual");
    require_tensor(batch.mixed,DType::FP16,2048,rows,16,"mixed");
    require_tensor(batch.previous_injection,DType::FP16,4,rows,8,"previous_injection");
    require_tensor(batch.next_injection,DType::FP16,4,rows,8,"next_injection");
    const auto& s=*batch.scratch;
    constexpr auto max_rows=kGatedResidualW16MaxRows;
    require_span(s.norm,max_rows*64*4*sizeof(float),16);
    require_span(s.partial,max_rows*68*64*4*sizeof(float),16);
    require_span(s.barrier,5*sizeof(unsigned),4);
    require_span(s.epoch,sizeof(unsigned),4);
    require_span(s.branch,4*4*64*32*sizeof(uint4),16);
    require_span(s.latent,4*512*sizeof(uint4),16);
    require_span(s.mixed,4*4*64*max_rows*sizeof(uint4),16);
}

} // namespace

void require_gated_residual_w16_tp4(const ExecutionContext& execution) {
    if(execution.device_count!=4 || execution.primary().sm()!=70){
        throw std::invalid_argument("W16 gated residual requires four SM70 devices");
    }
    for(int rank=0;rank<4;++rank){
        const auto& device=*execution.dev[rank];
        CUDA_CHECK(cudaSetDevice(device.device));
        int blocks_local=0,blocks_fused=0,blocks_prepared=0,blocks_prepared_projection=0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_local,hcx::hcx_kernel_h2048_m8_1hop_w16<0, false, true>,512,0));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_fused,hcx::hcx_kernel_h2048_m8_1hop_w16<1, false, true>,512,0));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_prepared,
            hcx::hcx_kernel_h2048_m8_1hop_w16<0,false,true,true>,512,0));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_prepared_projection,
            hcx::hcx_kernel_h2048_m8_1hop_w16<1,false,true,true>,512,0));
        for(auto kernel:{hcx::mix_lanes<0,false>,hcx::mix_lanes<0,true>,hcx::mix_lanes<1,false>}){
            int resident=0;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,kernel,512,0));
            if(device.props.multiProcessorCount*resident<128)
                throw std::invalid_argument("W16 lane batch requires 128 resident blocks per rank");
        }
        if(device.props.multiProcessorCount*blocks_local<64 || device.props.multiProcessorCount*blocks_fused<64 ||
           device.props.multiProcessorCount*blocks_prepared<64 ||
           device.props.multiProcessorCount*blocks_prepared_projection<64){
            throw std::invalid_argument("W16 gated residual requires 64 resident blocks on every rank");
        }
    }
}

void reset_gated_residual_w16_packets(const GatedResidualW16Scratch& scratch,cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(scratch.barrier.data,0,scratch.barrier.bytes,stream));
    CUDA_CHECK(cudaMemsetAsync(scratch.epoch.data,0,scratch.epoch.bytes,stream));
    for(const auto packet : {scratch.branch,scratch.latent,scratch.mixed}){
        CUDA_CHECK(cudaMemsetAsync(packet.data,0x7f,packet.bytes,stream));
    }
}

static void validate_mix(const std::array<GatedResidualW16Batch,4>& ranks,
    GatedResidualW16Branch branch_kind,float epsilon,const ExecutionContext& execution){
    const int rows=ranks[0].residual.ne[1];
    if(execution.device_count!=4 || execution.primary().sm()!=70 || rows<1 ||
       rows>kGatedResidualW16MaxRows || !(epsilon>0 && std::isfinite(epsilon))){
        throw std::invalid_argument("invalid SM70 TP4 W16 gated residual domain");
    }
    const bool projection=branch_kind==GatedResidualW16Branch::W8Projection;
    const bool prepare_instruction=ranks[0].instruction_image.data!=nullptr;
    if(prepare_instruction && rows!=4 && rows!=5 && rows!=7 && rows!=8)
        throw std::invalid_argument("W16 instruction image requires a T4/T5/T7/T8 batch");
    for(const auto& batch:ranks){
        require_batch(batch,projection,rows);
        if(prepare_instruction)
            require_tensor(batch.instruction_image,DType::FP16,2048,rows,16,"instruction image");
        else if(batch.instruction_image.data)
            throw std::invalid_argument("W16 instruction image requires all four ranks");
    }
}

static hcx::Args1Hop make_args(const std::array<GatedResidualW16Batch,4>& ranks,
                              int rank,bool input_is_multiplier,float epsilon){
    const int rows=ranks[0].residual.ne[1];
        const auto& b=ranks[rank];
        const auto& w=*b.weights;
        const auto& s=*b.scratch;
        hcx::Args1Hop args{};
        args.nw_full=1;
        args.oldx=1024;
        args.projection_scale_multiplier=128.F;
        args.p0=static_cast<const half*>(b.branch.data);
        args.ox=static_cast<const half*>(b.branch.data);
        args.res=static_cast<const half*>(b.residual.data);
        args.inj=static_cast<const half*>(b.previous_injection.data);
        args.nw=static_cast<const half*>(w.norm.data);
        args.eps=epsilon;
        args.wd_q8=static_cast<const uint4*>(w.down.data);
        args.wd_sc=static_cast<const half*>(w.injection.data);
        args.wu_q8=static_cast<const uint4*>(w.up.data);
        args.res_out=static_cast<half*>(b.residual.data);
        args.blk_out=static_cast<half*>(b.mixed.data);
        args.inj_out=static_cast<half*>(b.next_injection.data);
        args.sq=static_cast<float*>(s.norm.data);
        args.dpart=static_cast<float*>(s.partial.data);
        args.bar=static_cast<unsigned*>(s.barrier.data);
        args.seq=static_cast<unsigned*>(s.epoch.data);
        args.rank=rank;
        args.M=rows;
        args.input_is_multiplier=input_is_multiplier;
        args.oseg={static_cast<const uint4*>(w.projection_codes.data),
                   static_cast<const uint4*>(w.projection_scales.data)};
        for(int peer=0;peer<4;++peer){
            const auto& peer_scratch=*ranks[peer].scratch;
            args.ar[peer]=static_cast<uint4*>(peer_scratch.branch.data);
            args.lora[peer]=static_cast<uint4*>(peer_scratch.latent.data);
            args.hb[peer]=static_cast<uint4*>(peer_scratch.mixed.data);
        }
    args.instruction_image=static_cast<uint4*>(b.instruction_image.data);
    return args;
}

void gated_residual_mix_w16_lanes(const GatedResidualW16Lanes& lanes,
    GatedResidualW16Branch branch_kind,bool input_is_multiplier,float epsilon,
    const ExecutionContext& execution){
    const bool prepare=lanes[0][0].instruction_image.data!=nullptr;
    const bool projection=branch_kind==GatedResidualW16Branch::W8Projection;
    if(prepare && projection)throw std::invalid_argument("W16 projection batch requires materialized output");
    for(const auto& lane:lanes){
        validate_mix(lane,branch_kind,epsilon,execution);
        if(lane[0].residual.ne[1]!=8 || (lane[0].instruction_image.data!=nullptr)!=prepare)
            throw std::invalid_argument("W16 batch requires uniform T8 lanes");
    }
    for(int rank=0;rank<4;++rank){
        const auto& device=*execution.dev[rank];
        CUDA_CHECK(cudaSetDevice(device.device));
        hcx::Lanes args;
        for(int i=0;i<8;++i)args.lane[i]=make_args(lanes[i],rank,input_is_multiplier,epsilon);
        if(projection)hcx::mix_lanes<1,false><<<dim3(2,64),512,0,device.stream>>>(args);
        else if(prepare)hcx::mix_lanes<0,true><<<dim3(2,64),512,0,device.stream>>>(args);
        else hcx::mix_lanes<0,false><<<dim3(2,64),512,0,device.stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
    }
}

void gated_residual_mix_w16_tp4(const std::array<GatedResidualW16Batch,4>& ranks,
    GatedResidualW16Branch branch_kind,bool input_is_multiplier,float epsilon,
    const ExecutionContext& execution) {
    validate_mix(ranks,branch_kind,epsilon,execution);
    const bool projection=branch_kind==GatedResidualW16Branch::W8Projection;
    const bool prepare_instruction=ranks[0].instruction_image.data!=nullptr;
    for(int rank=0;rank<4;++rank){
        const auto& device=*execution.dev[rank];
        CUDA_CHECK(cudaSetDevice(device.device));
        auto args=make_args(ranks,rank,input_is_multiplier,epsilon);
        if(prepare_instruction){

            if(projection)hcx::hcx_kernel_h2048_m8_1hop_w16<1,false,true,true><<<64,512,0,device.stream>>>(args);
            else hcx::hcx_kernel_h2048_m8_1hop_w16<0,false,true,true><<<64,512,0,device.stream>>>(args);
        }else if(projection)hcx::hcx_kernel_h2048_m8_1hop_w16<1, false, true><<<64,512,0,device.stream>>>(args);
        else hcx::hcx_kernel_h2048_m8_1hop_w16<0, false, true><<<64,512,0,device.stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
    }
}

void gated_residual_add_w16(const Tensor& branch,const Tensor& logits,const Tensor& residual,
    cudaStream_t stream) {
    const int rows=residual.ne[1];
    if(rows<=0 || rows>65535)throw std::invalid_argument("invalid W16 gated residual row count");
    require_tensor(branch,DType::FP16,2048,rows,16,"branch");
    require_tensor(logits,DType::FP16,4,rows,8,"logits");
    require_tensor(residual,DType::FP16,8192,rows,16,"residual");
    apply_injection<<<dim3(8,4,rows),256,0,stream>>>(static_cast<const half*>(branch.data),
        static_cast<const half*>(logits.data),static_cast<half*>(residual.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops

#else
namespace ninfer::ops {
void require_gated_residual_w16_tp4(const ExecutionContext&) {
    throw std::invalid_argument("W16 gated residual requires an SM70 build");
}
void reset_gated_residual_w16_packets(const GatedResidualW16Scratch&,cudaStream_t) {
    throw std::invalid_argument("W16 gated residual requires an SM70 build");
}
void gated_residual_mix_w16_lanes(const GatedResidualW16Lanes&,GatedResidualW16Branch,bool,float,const ExecutionContext&){
    throw std::invalid_argument("W16 gated residual requires an SM70 build");
}
void gated_residual_mix_w16_tp4(const std::array<GatedResidualW16Batch,4>&,
    GatedResidualW16Branch,bool,float,const ExecutionContext&) {
    throw std::invalid_argument("W16 gated residual requires an SM70 build");
}
void gated_residual_add_w16(const Tensor&,const Tensor&,const Tensor&,cudaStream_t) {
    throw std::invalid_argument("W16 gated residual requires an SM70 build");
}
} // namespace ninfer::ops
#endif
