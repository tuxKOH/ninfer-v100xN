#pragma once

#include "ops/common/bf16_vector.cuh"
#include "ops/linear_attention/gated_delta_net/common.cuh"
#include "ops/linear_attention/gated_delta_net/launch.h"
#include "ops/kernel/rmsnorm.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail::gated_delta_net {

inline constexpr int kDvPerWarp = 4;
inline constexpr int kNumWarps  = 4;
inline constexpr int kBlockDv   = kNumWarps * kDvPerWarp;
inline constexpr int kQkPerLane = kStateDim / kWarpSize;

static_assert(kStateDim % kWarpSize == 0);
static_assert(kQkPerLane == 4);
static_assert(kStateDim % kBlockDv == 0);

__device__ __forceinline__ void load_qk_lane(float (&reg)[kQkPerLane], const float* base,
                                             std::uint32_t dqk_base) {
    store_vec(reg, load_vec<float4>(base + dqk_base));
}

__device__ __forceinline__ void store_qk_lane(const float (&reg)[kQkPerLane], float* base,
                                              std::uint32_t dqk_base) {
    store_vec(base + dqk_base, load_vec<float4>(reg));
}

__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_fp32_kernel(const float* __restrict__ q, const float* __restrict__ k,
                          const float* __restrict__ v, const float* __restrict__ g,
                          const float* __restrict__ beta, float* __restrict__ ssm_state,
                          float* __restrict__ out, std::int64_t T, head_map heads, float scale) {
    const int lane           = threadIdx.x;
    const int warp_id        = threadIdx.y;
    const std::uint32_t h_v  = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t h_qk = static_cast<std::uint32_t>(heads.qk_head(static_cast<int>(h_v)));

    const std::uint32_t dv_base =
        static_cast<std::uint32_t>(blockIdx.z * kBlockDv + warp_id * kDvPerWarp);
    const std::uint32_t dqk_base = static_cast<std::uint32_t>(lane * kQkPerLane);

    float* state_h = ssm_state + static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;

    __align__(16) float s_tile[kDvPerWarp][kQkPerLane];
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        load_qk_lane(s_tile[r], state_h + static_cast<std::int64_t>(dv_base + r) * kStateDim,
                     dqk_base);
    }

    __align__(16) float k_reg[kQkPerLane];
    load_qk_lane(k_reg, k + static_cast<std::int64_t>(h_qk) * kStateDim, dqk_base);

    for (std::int64_t t = 0; t < T; ++t) {
        const float* v_t          = v + (t * heads.H_v + h_v) * kStateDim;
        const std::int64_t gb_off = t * heads.H_v + h_v;
        const float beta_val      = beta[gb_off];
        const float alpha         = expf(g[gb_off]);

        float v_local = 0.0f;
        if (lane < kDvPerWarp) { v_local = v_t[dv_base + lane]; }

#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            float partial = 0.0f;
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) { partial += s_tile[r][c] * k_reg[c]; }
            partial = warp_sum<kWarpSize>(partial);

            const float v_r   = __shfl_sync(0xffffffff, v_local, r, kWarpSize);
            const float delta = beta_val * (v_r - alpha * partial);

#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) {
                s_tile[r][c] = alpha * s_tile[r][c] + delta * k_reg[c];
            }
        }

        if (t + 1 < T) {
            load_qk_lane(k_reg, k + ((t + 1) * heads.H_qk + h_qk) * kStateDim, dqk_base);
        }

        __align__(16) float q_reg[kQkPerLane];
        load_qk_lane(q_reg, q + (t * heads.H_qk + h_qk) * kStateDim, dqk_base);

        float attn_val = 0.0f;
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            float partial = 0.0f;
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) { partial += s_tile[r][c] * q_reg[c]; }
            partial = warp_sum<kWarpSize>(partial);
            if (lane == r) { attn_val = partial; }
        }

        if (lane < kDvPerWarp) {
            out[(t * heads.H_v + h_v) * kStateDim + dv_base + lane] = attn_val * scale;
        }
    }

#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        store_qk_lane(s_tile[r], state_h + static_cast<std::int64_t>(dv_base + r) * kStateDim,
                      dqk_base);
    }
}

inline constexpr float kQkL2NormEps = 1.0e-6f;

struct RawQkLane {
    Bf16x4Pack bits;
    float value[kQkPerLane];
};

struct RawValueLane {
    __nv_bfloat16 bits;
    float value;
};

struct RawGatePair {
    uint2 bits;
    float g;
    float beta;
};

struct QkLane {
    float value[kQkPerLane];
};

__device__ __forceinline__ RawQkLane load_raw_qk_lane(const __nv_bfloat16* base,
                                                      std::uint32_t dqk_base) {
    RawQkLane out;
    out.bits        = load_vec<Bf16x4Pack>(base + dqk_base);
    const float2 lo = bf16x2_to_float2(out.bits.pair[0]);
    const float2 hi = bf16x2_to_float2(out.bits.pair[1]);
    out.value[0]    = lo.x;
    out.value[1]    = lo.y;
    out.value[2]    = hi.x;
    out.value[3]    = hi.y;
    return out;
}

__device__ __forceinline__ QkLane load_recurrent_qk(const __nv_bfloat16* base,
                                                   std::uint32_t dqk_base) {
    const RawQkLane raw = load_raw_qk_lane(base, dqk_base);
    QkLane out;
#pragma unroll
    for (int i = 0; i < kQkPerLane; ++i) { out.value[i] = raw.value[i]; }
    return out;
}

__device__ __forceinline__ QkLane load_recurrent_qk(const float* base,
                                                   std::uint32_t dqk_base) {
    const float4 values = load_vec<float4>(base + dqk_base);
    return {{values.x, values.y, values.z, values.w}};
}

__device__ __forceinline__ float qk_inverse_norm(const float (&value)[kQkPerLane], int lane) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kQkPerLane; ++i) { sum += value[i] * value[i]; }
    sum = warp_reduce_sum(sum);
    const float inverse = lane == 0 ? rsqrtf(sum + kQkL2NormEps) : 0.0f;
    return __shfl_sync(kFullWarpMask, inverse, 0);
}

__device__ __forceinline__ void apply_qk_inverse_norm(float (&value)[kQkPerLane], float inverse) {
#pragma unroll
    for (int i = 0; i < kQkPerLane; ++i) { value[i] *= inverse; }
}

template <bool Normalize>
__device__ __forceinline__ void normalize_qk_lane(float (&value)[kQkPerLane], int lane) {
    if constexpr (Normalize) {
        apply_qk_inverse_norm(value, qk_inverse_norm(value, lane));
    }
}

template <int Dv = kDvPerWarp>
__device__ __forceinline__ RawValueLane load_value_lane(const __nv_bfloat16* base, int lane,
                                                        std::uint32_t dv_base) {
    RawValueLane out{__float2bfloat16(0.0f), 0.0f};
    if (lane < Dv) {
        out.bits  = base[dv_base + lane];
        out.value = __bfloat162float(out.bits);
    }
    return out;
}

__device__ __forceinline__ RawGatePair load_source_gate(const float* g, const float* beta,
                                                        std::int64_t offset) {
    const float g_value    = g[offset];
    const float beta_value = beta[offset];
    return {make_uint2(__float_as_uint(g_value), __float_as_uint(beta_value)), g_value, beta_value};
}

__device__ __forceinline__ RawGatePair load_record_gate(const uint2* gate, std::int64_t offset) {
    const uint2 bits = load_vec<uint2>(gate + offset);
    return {bits, __uint_as_float(bits.x), __uint_as_float(bits.y)};
}

template <int Base, int Columns, int Dv>
__device__ __forceinline__ void recurrent_dot_columns(const float (&state)[Dv][kQkPerLane],
    const float (&key)[kQkPerLane], float (&partial)[Columns]) {
#pragma unroll
    for (int r = 0; r < Columns; ++r) {
        partial[r] = 0.0f;
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) {
            partial[r] += state[Base + r][c] * key[c];
        }
    }
    // Separate value columns share the same K/Q. Interleave their XOR trees
    // to expose independent shuffles while retaining each column's sum order.
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
#pragma unroll
        for (int r = 0; r < Columns; ++r) {
            partial[r] += __shfl_xor_sync(kFullWarpMask, partial[r], offset, kWarpSize);
        }
    }
}

template <int Dv>
__device__ __forceinline__ void apply_gdn_transition(float (&state)[Dv][kQkPerLane],
                                                     const float (&key)[kQkPerLane], float v_local,
                                                     float g, float beta) {
    const float alpha = expf(g);
    if constexpr (Dv == 8) {
        const auto update = [&]<int Base>() {
            float partial[4];
            recurrent_dot_columns<Base>(state, key, partial);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float vr = __shfl_sync(kFullWarpMask, v_local, Base + r, kWarpSize);
                const float delta = beta * (vr - alpha * partial[r]);
#pragma unroll
                for (int c = 0; c < kQkPerLane; ++c) {
                    state[Base + r][c] = alpha * state[Base + r][c] + delta * key[c];
                }
            }
        };
        update.template operator()<0>();
        update.template operator()<4>();
    } else {

#pragma unroll
        for (int r = 0; r < Dv; ++r) {
            float partial = 0.0f;
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) { partial += state[r][c] * key[c]; }
            partial = warp_sum<kWarpSize>(partial);

            const float v_r   = __shfl_sync(0xffffffff, v_local, r, kWarpSize);
            const float delta = beta * (v_r - alpha * partial);

#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) { state[r][c] = alpha * state[r][c] + delta * key[c]; }
        }
    }
}

template <bool Normalize, int Dv, typename QK, bool SharedQkNorm = false>
__device__ __forceinline__ void readout_and_store(float (&state)[Dv][kQkPerLane],
                                                  const QK* query, __nv_bfloat16* output,
                                                  std::uint32_t dqk_base, std::uint32_t dv_base,
                                                  int lane, float scale, float inverse = 0.0f) {
    QkLane q = load_recurrent_qk(query, dqk_base);
    if constexpr (SharedQkNorm) { apply_qk_inverse_norm(q.value, inverse); }
    else { normalize_qk_lane<Normalize>(q.value, lane); }

    float attn_val = 0.0f;
    if constexpr (Dv == 8) {
        float partial[8];
        recurrent_dot_columns<0>(state, q.value, partial);
#pragma unroll
        for (int r = 0; r < Dv; ++r) {
            if (lane == r) attn_val = partial[r];
        }
    } else {
#pragma unroll
        for (int r = 0; r < Dv; ++r) {
            float partial = 0.0f;
#pragma unroll
            for (int c = 0; c < kQkPerLane; ++c) { partial += state[r][c] * q.value[c]; }
            partial = warp_sum<kWarpSize>(partial);
            if (lane == r) { attn_val = partial; }
        }
    }
    if (lane < Dv) { output[dv_base + lane] = __float2bfloat16(attn_val * scale); }
}

template <bool NormalizeQK, typename QK>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_direct_kernel(const QK* __restrict__ q,
                                 const QK* __restrict__ k,
                                 const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
                                 const float* __restrict__ beta,
                                 const float* __restrict__ state_read,
                                 float* __restrict__ state_write, __nv_bfloat16* __restrict__ out,
                                 std::int32_t width, head_map heads, float scale) {
    const int lane           = threadIdx.x;
    const int warp_id        = threadIdx.y;
    const std::uint32_t h_v  = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t h_qk = static_cast<std::uint32_t>(heads.qk_head(static_cast<int>(h_v)));
    const std::uint32_t dv_base =
        static_cast<std::uint32_t>(blockIdx.z * kBlockDv + warp_id * kDvPerWarp);
    const std::uint32_t dqk_base = static_cast<std::uint32_t>(lane * kQkPerLane);
    const float* read_h = state_read + static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;

    __align__(16) float state[kDvPerWarp][kQkPerLane];
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        load_qk_lane(state[r], read_h + static_cast<std::int64_t>(dv_base + r) * kStateDim,
                     dqk_base);
    }

    QkLane key = load_recurrent_qk(k + static_cast<std::int64_t>(h_qk) * kStateDim, dqk_base);
    normalize_qk_lane<NormalizeQK>(key.value, lane);
    for (std::int32_t token = 0; token < width; ++token) {
        const std::int64_t column = token;
        const RawGatePair gate    = load_source_gate(g, beta, column * heads.H_v + h_v);
        const RawValueLane value =
            load_value_lane(v + (column * heads.H_v + h_v) * kStateDim, lane, dv_base);
        apply_gdn_transition(state, key.value, value.value, gate.g, gate.beta);

        if (token + 1 < width) {
            key = load_recurrent_qk(k + ((column + 1) * heads.H_qk + h_qk) * kStateDim, dqk_base);
            normalize_qk_lane<NormalizeQK>(key.value, lane);
        }

        readout_and_store<NormalizeQK>(state, q + (column * heads.H_qk + h_qk) * kStateDim,
                                       out + (column * heads.H_v + h_v) * kStateDim, dqk_base,
                                       dv_base, lane, scale);
    }

    float* write_h = state_write + static_cast<std::int64_t>(h_v) * kStateDim * kStateDim;
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        store_qk_lane(state[r], write_h + static_cast<std::int64_t>(dv_base + r) * kStateDim,
                      dqk_base);
    }
}

enum class RecurrentMode {
    Snapshot,
    Record,
    Fold,
};

struct RecurrentCoordinates {
    int lane;
    int warp;
    std::int32_t batch;
    std::int32_t layer;
    std::int32_t state_tile;
    std::uint32_t value_head;
    std::uint32_t qk_head;
    std::uint32_t dv_base;
    std::uint32_t dqk_base;
};

__device__ __forceinline__ RecurrentCoordinates make_coordinates(std::int32_t batch,
                                                                 std::int32_t layer,
                                                                 std::int32_t state_tile,
                                                                 head_map heads) {
    const int lane                 = threadIdx.x;
    const int warp                 = threadIdx.y;
    const std::uint32_t value_head = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t qk_head =
        static_cast<std::uint32_t>(heads.qk_head(static_cast<int>(value_head)));
    const std::uint32_t dv_base =
        static_cast<std::uint32_t>(state_tile * kBlockDv + warp * kDvPerWarp);
    return {lane,    warp,       batch,
            layer,   state_tile, value_head,
            qk_head, dv_base,    static_cast<std::uint32_t>(lane * kQkPerLane)};
}

template <bool Batched, bool Masked>
struct SnapshotAccess {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const float* g;
    const float* beta;
    float* states;
    const std::int32_t* valid_columns;
    const std::int32_t* initial_slots;
    const std::int32_t* snapshot_bases;
    __nv_bfloat16* out;
    head_map heads;
    std::int32_t width;
    std::int64_t state_slot_stride;
    float scale;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        const std::int32_t batch = Batched ? static_cast<std::int32_t>(blockIdx.y) : 0;
        return make_coordinates(batch, 0, static_cast<std::int32_t>(blockIdx.z), heads);
    }

    __device__ __forceinline__ std::int32_t
    active_columns(const RecurrentCoordinates& coord) const {
        if constexpr (Masked) { return valid_columns[coord.batch]; }
        return width;
    }

    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord,
                                                   std::int32_t token) const {
        return static_cast<std::int64_t>(coord.batch) * width + token;
    }

    __device__ __forceinline__ const float*
    state_read_base(const RecurrentCoordinates& coord) const {
        return states + static_cast<std::int64_t>(initial_slots[coord.batch]) * state_slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return k + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return v + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        return load_source_gate(g, beta, column(coord, token) * heads.H_v + coord.value_head);
    }

    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return q + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord,
                                                         std::int32_t token) const {
        return out + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ void
    store_snapshot(const RecurrentCoordinates& coord, std::int32_t token,
                   const float (&state)[kDvPerWarp][kQkPerLane]) const {
        float* snapshot =
            states +
            static_cast<std::int64_t>(snapshot_bases[coord.batch] + token) * state_slot_stride +
            static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            store_qk_lane(state[r],
                          snapshot + static_cast<std::int64_t>(coord.dv_base + r) * kStateDim,
                          coord.dqk_base);
        }
    }
};

template <bool Masked, int Dv = kDvPerWarp, int Warps = kNumWarps>
struct RecordAccess {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const float* g;
    const float* beta;
    const float* states;
    const std::int32_t* valid_columns;
    const std::int32_t* initial_slots;
    __nv_bfloat16* key_record;
    __nv_bfloat16* value_record;
    uint2* gate_record;
    __nv_bfloat16* out;
    head_map heads;
    std::int32_t width;
    std::int64_t state_slot_stride;
    float scale;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        auto coord = make_coordinates(static_cast<std::int32_t>(blockIdx.y), 0,
                                      static_cast<std::int32_t>(blockIdx.z), heads);
        coord.dv_base = blockIdx.z * (Dv * Warps) + threadIdx.y * Dv;
        return coord;
    }

    __device__ __forceinline__ std::int32_t
    active_columns(const RecurrentCoordinates& coord) const {
        if constexpr (Masked) { return valid_columns[coord.batch]; }
        return width;
    }

    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord,
                                                   std::int32_t token) const {
        return static_cast<std::int64_t>(coord.batch) * width + token;
    }

    __device__ __forceinline__ const float*
    state_read_base(const RecurrentCoordinates& coord) const {
        return states + static_cast<std::int64_t>(initial_slots[coord.batch]) * state_slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return k + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return v + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        return load_source_gate(g, beta, column(coord, token) * heads.H_v + coord.value_head);
    }

    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return q + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord,
                                                         std::int32_t token) const {
        return out + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ void store_key(const RecurrentCoordinates& coord, std::int32_t token,
                                              const RawQkLane& raw) const {
        if (coord.state_tile == 0 && coord.warp == 0 &&
            static_cast<int>(coord.value_head) % heads.group_size() == 0) {
            __nv_bfloat16* destination =
                key_record + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
            store_vec(destination + coord.dqk_base, raw.bits);
        }
    }

    __device__ __forceinline__ void store_value(const RecurrentCoordinates& coord,
                                                std::int32_t token, const RawValueLane& raw) const {
        if (coord.lane < Dv) {
            __nv_bfloat16* destination =
                value_record + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
            destination[coord.dv_base + coord.lane] = raw.bits;
        }
    }

    __device__ __forceinline__ void store_gate(const RecurrentCoordinates& coord,
                                               std::int32_t token, const RawGatePair& raw) const {
        if (coord.state_tile == 0 && coord.warp == 0 && coord.lane == 0) {
            gate_record[column(coord, token) * heads.H_v + coord.value_head] = raw.bits;
        }
    }
};

template <int Layers, int QkHeads, int ValueHeads, int ConvChannels>
struct FoldGeometry {
    static constexpr int kLayers       = Layers;
    static constexpr int kQkHeads      = QkHeads;
    static constexpr int kValueHeads   = ValueHeads;
    static constexpr int kConvChannels = ConvChannels;
    static_assert(ValueHeads % QkHeads == 0);
    static_assert(ConvChannels % 128 == 0);
};

using FoldGeometry48x48 = FoldGeometry<48, 16, 48, 10240>;
using FoldGeometry30x32 = FoldGeometry<30, 16, 32, 8192>;

// tp2 head/channel shard of FoldGeometry48x48. It is the one place in the GDN family where a head
// split is not free: the qk-head parameter halves too -- the fold kernel derives its own
// value-head -> qk-head map from (kQkHeads, kValueHeads) via head_map, and a group-aligned split
// keeps that map exact: local h maps to local h/(24/8) = h/3, which is global (24r+h)/3 =
// 8r + h/3, the same qk head the tp1 geometry assigns. Both of FoldGeometry's static_asserts hold
// (24 % 8 == 0, 5120 % 128 == 0).
using FoldGeometry48x24Tp2 = FoldGeometry<48, 8, 24, 5120>;
using FoldGeometry48x12Tp4 = FoldGeometry<48, 4, 12, 2560>;
using FoldGeometry24x48Pp2 = FoldGeometry<24, 16, 48, 10240>;

// Every registered fold geometry, in one place, so `launch_replay_fold`'s dispatch chain is
// generated rather than hand-written: a newly registered geometry must not be left behind in a
// hand-written switch.
#define NINFER_GDN_FOLD_GEOMETRIES(X)                                                              \
    X(FoldGeometry48x48)                                                                           \
    X(FoldGeometry30x32)                                                                           \
    X(FoldGeometry48x24Tp2)                                                                         \
    X(FoldGeometry48x12Tp4)                                                                         \
    X(FoldGeometry24x48Pp2)

template <class Geometry, int Dv, bool Candidate = false>
struct FoldAccess {
    static constexpr int kTiles = kStateDim / (kNumWarps * Dv);
    static_assert(Geometry::kValueHeads * kTiles * 128 >= Geometry::kConvChannels);

    const __nv_bfloat16* key_record;
    const __nv_bfloat16* value_record;
    const uint2* gate_record;
    const __nv_bfloat16* conv_record;
    float* recurrent_layer0;
    __nv_bfloat16* conv_layer0;
    std::int64_t recurrent_layer_stride;
    std::int64_t conv_layer_stride;
    std::int32_t record_capacity;
    std::int32_t width;
    GdnReplayFoldKernelRows rows;
    const std::int32_t* source_slot = nullptr;
    const std::int32_t* licensed_columns = nullptr;
    std::int32_t alternate_slot = 0;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        const std::int32_t batch       = static_cast<std::int32_t>(blockIdx.y);
        const std::int32_t layer_tile  = static_cast<std::int32_t>(blockIdx.z);
        const int lane                 = threadIdx.x;
        const int warp                 = threadIdx.y;
        const std::int32_t state_tile  = layer_tile % kTiles;
        const std::uint32_t value_head = static_cast<std::uint32_t>(blockIdx.x);
        constexpr std::uint32_t kGroup = Geometry::kValueHeads / Geometry::kQkHeads;
        const std::uint32_t qk_head    = value_head / kGroup;
        const std::uint32_t dv_base =
            static_cast<std::uint32_t>((state_tile * kNumWarps + warp) * Dv);
        return {lane,
                warp,
                batch,
                layer_tile / kTiles,
                state_tile,
                value_head,
                qk_head,
                dv_base,
                static_cast<std::uint32_t>(lane * kQkPerLane)};
    }

    __device__ __forceinline__ std::int32_t
    active_columns(const RecurrentCoordinates& coord) const {
        if constexpr (Candidate) {
            const int source = *source_slot;
            const int columns = *licensed_columns;
            return (source == 0 || source == alternate_slot) && columns > 0 && columns <= width
                ? columns : 0;
        }
        return rows.row[coord.batch].commit_columns;
    }

    __device__ __forceinline__ std::int64_t record_outer(const RecurrentCoordinates& coord) const {
        return static_cast<std::int64_t>(coord.layer) * record_capacity + coord.batch;
    }

    __device__ __forceinline__ std::int32_t input_slot(const RecurrentCoordinates& coord) const {
        if constexpr (Candidate) { return *source_slot; }
        return rows.row[coord.batch].linear_state_slot;
    }

    __device__ __forceinline__ std::int32_t output_slot(const RecurrentCoordinates& coord) const {
        if constexpr (Candidate) { return *source_slot == 0 ? alternate_slot : 0; }
        return rows.row[coord.batch].linear_state_slot;
    }

    __device__ __forceinline__ float* state_base(const RecurrentCoordinates& coord, int slot) const {
        const std::int64_t slot_stride =
            static_cast<std::int64_t>(Geometry::kValueHeads) * kStateDim * kStateDim;
        return recurrent_layer0 + static_cast<std::int64_t>(coord.layer) * recurrent_layer_stride +
               static_cast<std::int64_t>(slot) * slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const float* state_read_base(const RecurrentCoordinates& coord) const {
        return state_base(coord, input_slot(coord));
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        const std::int64_t column = record_outer(coord) * width + token;
        return key_record + (column * Geometry::kQkHeads + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        const std::int64_t column = record_outer(coord) * width + token;
        return value_record + (column * Geometry::kValueHeads + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        const std::int64_t column = record_outer(coord) * width + token;
        return load_record_gate(gate_record, column * Geometry::kValueHeads + coord.value_head);
    }

    __device__ __forceinline__ void
    store_final_state(const RecurrentCoordinates& coord,
                      const float (&state)[Dv][kQkPerLane]) const {
        float* destination = state_base(coord, output_slot(coord));
#pragma unroll
        for (int r = 0; r < Dv; ++r) {
            store_qk_lane(state[r],
                          destination + static_cast<std::int64_t>(coord.dv_base + r) * kStateDim,
                          coord.dqk_base);
        }
    }

    __device__ __forceinline__ void publish_final_conv_history(const RecurrentCoordinates& coord,
                                                               std::int32_t commit) const {
        const std::int32_t tile_block =
            static_cast<std::int32_t>(coord.value_head) * kTiles + coord.state_tile;
        if (tile_block >= Geometry::kConvChannels / 128) { return; }

        const std::int32_t tid     = coord.warp * kWarpSize + coord.lane;
        const std::int32_t channel = tile_block * 128 + tid;
        auto* layer = conv_layer0 + static_cast<std::int64_t>(coord.layer) * conv_layer_stride;
        const auto* history = layer + input_slot(coord) * (3LL * Geometry::kConvChannels) + channel;
        auto* output = layer + output_slot(coord) * (3LL * Geometry::kConvChannels) + channel;
        const __nv_bfloat16* record =
            conv_record + record_outer(coord) * width * Geometry::kConvChannels + channel;

        __nv_bfloat16 h0;
        __nv_bfloat16 h1;
        __nv_bfloat16 h2;
        if (commit == 1) {
            h0 = history[Geometry::kConvChannels];
            h1 = history[2LL * Geometry::kConvChannels];
            h2 = record[0];
        } else if (commit == 2) {
            h0 = history[2LL * Geometry::kConvChannels];
            h1 = record[0];
            h2 = record[Geometry::kConvChannels];
        } else {
            h0 = record[static_cast<std::int64_t>(commit - 3) * Geometry::kConvChannels];
            h1 = record[static_cast<std::int64_t>(commit - 2) * Geometry::kConvChannels];
            h2 = record[static_cast<std::int64_t>(commit - 1) * Geometry::kConvChannels];
        }
        output[0]                             = h0;
        output[Geometry::kConvChannels]       = h1;
        output[2LL * Geometry::kConvChannels] = h2;
    }
};

template <RecurrentMode Mode, bool NormalizeInputs, class Access, int Dv = kDvPerWarp,
          bool SharedQkNorm = false, bool CtaNormalizedQk = false>
__device__ __forceinline__ void recurrent_bf16_body(const Access& access,
                                                    const RecurrentCoordinates& coord,
                                                    std::int32_t width, std::int32_t valid,
                                                    const float* norms = nullptr,
                                                    const float* normalized_qk = nullptr) {
    static_assert(!CtaNormalizedQk || (Mode == RecurrentMode::Record && !SharedQkNorm));
    if constexpr (Mode == RecurrentMode::Fold) {
        if (valid == 0) { return; }
    }

    const float* initial = access.state_read_base(coord);
    __align__(16) float state[Dv][kQkPerLane];
#pragma unroll
    for (int r = 0; r < Dv; ++r) {
        load_qk_lane(state[r], initial + static_cast<std::int64_t>(coord.dv_base + r) * kStateDim,
                     coord.dqk_base);
    }

    const auto load_key = [&](int token) {
        if constexpr (CtaNormalizedQk) {
            RawQkLane key{};
            if (coord.state_tile == 0 && coord.warp == 0 &&
                static_cast<int>(coord.value_head) % access.heads.group_size() == 0) {
                key.bits = load_vec<Bf16x4Pack>(access.key_ptr(coord, token) + coord.dqk_base);
            }
            const auto* source = normalized_qk + (token * 2 + 1) * kStateDim;
            const auto values = load_recurrent_qk(source, coord.dqk_base);
#pragma unroll
            for (int i = 0; i < kQkPerLane; ++i) { key.value[i] = values.value[i]; }
            return key;
        } else {
            return load_raw_qk_lane(access.key_ptr(coord, token), coord.dqk_base);
        }
    };
    RawQkLane key;
    if (!CtaNormalizedQk || valid > 0) { key = load_key(0); }
    if constexpr (Mode == RecurrentMode::Record) {
        if (valid > 0) { access.store_key(coord, 0, key); }
    }
    const auto qk_norm = [&](int token, int kind) {
        if constexpr (SharedQkNorm) {
            return norms[2 * (access.column(coord, token) * access.heads.H_qk + coord.qk_head) + kind];
        }
        return 0.0f;
    };
    const auto normalize_key = [&](int token) {
        if constexpr (SharedQkNorm) { apply_qk_inverse_norm(key.value, qk_norm(token, 1)); }
        else if constexpr (!CtaNormalizedQk) { normalize_qk_lane<NormalizeInputs>(key.value, coord.lane); }
    };
    if constexpr (!CtaNormalizedQk) { normalize_key(0); }

    for (std::int32_t token = 0; token < valid; ++token) {
        const RawGatePair gate = access.load_gate(coord, token);
        const RawValueLane value =
            load_value_lane<Dv>(access.value_ptr(coord, token), coord.lane, coord.dv_base);
        if constexpr (Mode == RecurrentMode::Record) {
            access.store_value(coord, token, value);
            access.store_gate(coord, token, gate);
        }

        apply_gdn_transition(state, key.value, value.value, gate.g, gate.beta);

        if (token + 1 < valid) {
            key = load_key(token + 1);
            if constexpr (Mode == RecurrentMode::Record) {
                access.store_key(coord, token + 1, key);
            }
            normalize_key(token + 1);
        }

        if constexpr (Mode != RecurrentMode::Fold) {
            if constexpr (CtaNormalizedQk) {
                readout_and_store<false, Dv>(
                    state, normalized_qk + token * 2 * kStateDim, access.output_ptr(coord, token),
                    coord.dqk_base, coord.dv_base, coord.lane, access.scale);
            } else {
                const float inverse = SharedQkNorm ? qk_norm(token, 0) : 0.0f;
                readout_and_store<NormalizeInputs, Dv, __nv_bfloat16, SharedQkNorm>(
                    state, access.query_ptr(coord, token), access.output_ptr(coord, token),
                    coord.dqk_base, coord.dv_base, coord.lane, access.scale, inverse);
            }
        }
        if constexpr (Mode == RecurrentMode::Snapshot) {
            access.store_snapshot(coord, token, state);
        }
    }

    if constexpr (Mode == RecurrentMode::Fold) {
        access.store_final_state(coord, state);
        access.publish_final_conv_history(coord, valid);
    } else {
        if (coord.lane < Dv) {
            for (std::int32_t token = valid; token < width; ++token) {
                access.output_ptr(coord, token)[coord.dv_base + coord.lane] =
                    __float2bfloat16(0.0f);
            }
        }
    }
}

template <bool NormalizeInputs, bool Batched, bool Masked>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_snapshot_kernel(SnapshotAccess<Batched, Masked> access) {
    static_assert(!Masked || Batched);
    const RecurrentCoordinates coord = access.coordinates();
    recurrent_bf16_body<RecurrentMode::Snapshot, NormalizeInputs>(access, coord, access.width,
                                                                  access.active_columns(coord));
}

template <bool Masked, int Dv = kDvPerWarp, int Warps = kNumWarps>
__global__ void __launch_bounds__(kWarpSize* Warps, 2)
    recurrent_record_kernel(RecordAccess<Masked, Dv, Warps> access) {
    const RecurrentCoordinates coord = access.coordinates();
    recurrent_bf16_body<RecurrentMode::Record, true, RecordAccess<Masked, Dv, Warps>, Dv>(access, coord, access.width,
                                                     access.active_columns(coord));
}

// The final state-column tile normalizes the complete published BF16 readout. Every writing
// thread publishes before the completion atomic; volatile loads bypass any earlier L1 lines.
// The last atomic restores zero. The caller orders successive invocations on one stream, so no
// next invocation can use the counter or readout before this kernel has completely finished.
template <bool Masked, bool Fp16Image, int Dv = 2, bool SharedQkNorm = false,
          bool PackedImage = false, int CtaNormalizedWidth = 0>
__global__ __launch_bounds__(128, 2) void recurrent_record_norm_kernel(
    RecordAccess<Masked, Dv, 4> access, const __nv_bfloat162* weight,
    const __nv_bfloat162* z, RmsOutputPair<Fp16Image>* output, float eps, unsigned* counters,
    const float* norms) {
    static_assert(!PackedImage || Fp16Image);
    const auto coord = access.coordinates();
    const int valid = access.active_columns(coord);
    constexpr bool CtaNormalizedQk = CtaNormalizedWidth != 0;
    __shared__ __align__(16) float normalized_qk[CtaNormalizedQk
        ? 2 * CtaNormalizedWidth * kStateDim : 1];
    if constexpr (CtaNormalizedQk) {
        // The four value warps consume the same Q/K. Prepare each live vector
        // once per block, keeping FP32 normalization and the raw BF16 key record.
        for (int item = coord.warp; item < 2 * valid; item += 4) {
            const int token = item / 2;
            const auto* source = item % 2 ? access.key_ptr(coord, token) : access.query_ptr(coord, token);
            auto qk = load_recurrent_qk(source, coord.dqk_base);
            normalize_qk_lane<true>(qk.value, coord.lane);
            store_vec(normalized_qk + item * kStateDim + coord.dqk_base,
                      make_float4(qk.value[0], qk.value[1], qk.value[2], qk.value[3]));
        }
        __syncthreads();
    }
    recurrent_bf16_body<RecurrentMode::Record, true, RecordAccess<Masked, Dv, 4>,
                        Dv, SharedQkNorm, CtaNormalizedQk>(
        access, coord, access.width, valid, norms, normalized_qk);
    __threadfence();
    __syncthreads();
    __shared__ int last;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        constexpr int last_tile = kStateDim / (Dv * 4) - 1;
        last = atomicInc(counters + coord.batch * access.heads.H_v + coord.value_head,
                         last_tile) == last_tile;
    }
    __syncthreads();
    if (!last) { return; }
    const int lane = threadIdx.x;
    for (int token = threadIdx.y; token < access.width; token += 4) {
        const int base = (access.column(coord, token) * access.heads.H_v + coord.value_head) * 64;
        const auto* x = reinterpret_cast<const volatile unsigned*>(access.out) + base;
        const unsigned p = x[lane], q = x[lane + 32];
        const auto f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p));
        const auto h = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q));
        float sum = 0.0F;
        sum += f.x * f.x + f.y * f.y;
        sum += h.x * h.x + h.y * h.y;
        sum = warp_reduce_sum(sum);
        float inv = lane == 0 ? rsqrtf(sum / 128.0F + eps) : 0.0F;
        inv = __shfl_sync(0xffffffffU, inv, 0);
        const auto w0 = __bfloat1622float2(weight[lane]);
        const auto w1 = __bfloat1622float2(weight[lane + 32]);
        const auto z0 = __bfloat1622float2(z[base + lane]);
        const auto z1 = __bfloat1622float2(z[base + lane + 32]);
        int image_lo = base + lane;
        int image_hi = image_lo + 32;
        if constexpr (PackedImage) {
            const int pair = coord.value_head * 64 + lane;
            const int column = access.column(coord, token);
            image_lo = (pair / 8 * 40 + column) * 8 + pair % 8;
            image_hi = image_lo + 40 * 32;
        }
        output[image_lo] = rmsnorm_output_pair<Fp16Image>(
            rmsnorm_epilogue<RmsEpilogue::Gated>(f.x, inv, w0.x, z0.x),
            rmsnorm_epilogue<RmsEpilogue::Gated>(f.y, inv, w0.y, z0.y));
        output[image_hi] = rmsnorm_output_pair<Fp16Image>(
            rmsnorm_epilogue<RmsEpilogue::Gated>(h.x, inv, w1.x, z1.x),
            rmsnorm_epilogue<RmsEpilogue::Gated>(h.y, inv, w1.y, z1.y));
    }
}

template <class Geometry, int Dv, bool Candidate = false>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_fold_kernel(const __grid_constant__ FoldAccess<Geometry, Dv, Candidate> access) {
    const RecurrentCoordinates coord = access.coordinates();
    recurrent_bf16_body<RecurrentMode::Fold, true, FoldAccess<Geometry, Dv, Candidate>, Dv>(
        access, coord, access.width, access.active_columns(coord));
}

} // namespace ninfer::ops::detail::gated_delta_net
