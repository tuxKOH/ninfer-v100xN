#pragma once

#include "ops/common/volta_mma.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_kv_quant.cuh"

namespace ninfer::ops {

// SM70 TP2/TP4 five-query verifier for the optional complete-history attention profile.
// Four 8-row QK warps each own their online softmax. Q fragments are distributed
// across quadpairs, then broadcast for each contraction: 32 rather than 128 Q
// registers per lane. K/V reuse the initial Q staging tile after that broadcast
// representation is resident. Eight dimension warps accumulate PV in FP32.
// This 32-key softmax/partition profile is not bit-equivalent to the 16-key TC
// verifier; both are checked against the same decoded-input attention oracle.
template <typename G, bool MultiBatch, bool Masked, typename CacheInput, bool Fp32Partial = false,
          bool OverlapValueLoads = Fp32Partial, bool LongSingleTp4 = false,
          bool Selected = false, bool ShortSingleTile = false, int Width = 5,
          bool NarrowSingleTp4 = false>
__global__ __launch_bounds__(256, NarrowSingleTp4 ? 1 : 2)
void gqa_attention_verify5_qpn_volta_partial_i8_kernel(
    const __nv_bfloat16* q, CacheInput input, const std::int32_t* positions,
    std::int8_t* keys, std::int8_t* values, half* key_scales, half* value_scales,
    const std::int32_t* block_tables, const std::int32_t* valid_columns,
    const std::int32_t* table_rows, std::int32_t table_stride,
    std::int32_t full_width, std::int32_t column_begin, std::int32_t logical_capacity,
    float scale, GqaPartial<Fp32Partial>* partial, float* partial_m, float* partial_l, const std::int32_t* selected_column = nullptr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
    static_assert(G::QHeads == 12 || G::QHeads == 6);
    static_assert(!LongSingleTp4 || ((G::QHeads == 6 || G::QHeads == 12) && !MultiBatch &&
                                     !Fp32Partial && !OverlapValueLoads));
    constexpr int T = Width, D = kGqaHeadDim, Bc = kGqaVoltaVerifyKeysPerTile;
    constexpr int Stride = D + 8, PStride = Bc + 8;
    static_assert(T == 5 || (T == 6 && ShortSingleTile));
    static_assert(!NarrowSingleTp4 || (T == 5 && ShortSingleTile));
    static_assert(!Selected || (LongSingleTp4 && Masked && CacheInput::writes_cache));
    static_assert(!ShortSingleTile || ((G::QHeads == 6 || G::QHeads == 12) && !MultiBatch &&
                                     !Fp32Partial && OverlapValueLoads && !LongSingleTp4 && !Selected));
    constexpr int QueryColumns = Selected ? 1 : T;
    constexpr int Rows = QueryColumns * G::GroupSize, RowTiles = (Rows + 7) / 8;
    constexpr float Log2E = 1.4426950408889634074f;
    constexpr unsigned Mask = 0xffffffffu;
    __shared__ __align__(16) half tiles[2 * Bc * Stride];
    half* qs = tiles;
    half* ks = tiles;
    half* vs = ks + Bc * Stride;
    const auto key_offset = [](int row, int dim) {
        if constexpr (LongSingleTp4 || NarrowSingleTp4) {
            // Consecutive quadpairs read different eight-row groups. Interleave
            // those groups and use a four-half skew so each quadpair lands in
            // different banks when loading its aligned four-element K fragment.
            const int physical_row = (row & 7) * 4 + (row >> 3);
            return physical_row * (D + 4) + dim;
        } else {
            return row * Stride + dim;
        }
    };
    const auto store_key = [&](int row, int dim, int4 bits) {
        auto* address = ks + key_offset(row, dim);
        if constexpr (LongSingleTp4 || NarrowSingleTp4) {
            store_vec(address, make_int2(bits.x, bits.y));
            store_vec(address + 4, make_int2(bits.z, bits.w));
        } else {
            store_vec(address, bits);
        }
    };
    __shared__ __align__(16) half ps[RowTiles][8][PStride];
    __shared__ float alphas[RowTiles][8];
    constexpr int LongSplitPages =
        (((kGqaVoltaLongKeysPerSplit + Bc - 1) / Bc) * Bc + kPagedKVPageSize - 1) /
            kPagedKVPageSize + 1;
    constexpr int PageIds = LongSplitPages > kGqaSmallTSplitPageIds<G, Bc>
        ? LongSplitPages : kGqaSmallTSplitPageIds<G, Bc>;
    __shared__ std::int32_t pages[PageIds];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int head = blockIdx.x, split = blockIdx.y, split_count = gridDim.y;
    const int batch = MultiBatch ? blockIdx.z : 0;
    const int selected = Selected ? selected_column[0] : 0;
    const auto query_column = [=](int row) {
        if constexpr (Selected) { return selected; }
        else { return row % T; }
    };
    const std::int64_t column = column_begin + static_cast<std::int64_t>(batch) * full_width;
    q += column * D * G::QHeads;
    positions += column;
    if constexpr (CacheInput::writes_cache) {
        input.k += column * D * G::KVHeads;
        input.v += column * D * G::KVHeads;
    }
    if constexpr (MultiBatch) {
        partial += static_cast<std::int64_t>(batch) * D * G::QHeads * T * split_count;
        partial_m += static_cast<std::int64_t>(batch) * G::QHeads * T * split_count;
        partial_l += static_cast<std::int64_t>(batch) * G::QHeads * T * split_count;
    }
    const auto neutral = [&] {
        for (int i = tid; i < Rows * D; i += 256) {
            const int row = i / D;
            const auto index = gqa_partial_acc_index<G>(head * G::GroupSize + row / QueryColumns,
                                                        i % D, row % QueryColumns, split, QueryColumns);
            if constexpr (Fp32Partial) { partial[index] = 0.0f; }
            else { partial[index] = __float2bfloat16(0.0f); }
        }
        for (int row = tid; row < Rows; row += 256) {
            const auto index = gqa_partial_stat_index<G>(head * G::GroupSize + row / QueryColumns,
                                                         row % QueryColumns, split, QueryColumns);
            partial_m[index] = -CUDART_INF_F;
            partial_l[index] = 0.0f;
        }
    };
    int valid_tokens = T;
    if constexpr (Masked) valid_tokens = min(T, max(0, valid_columns[batch] - column_begin));
    if (valid_tokens == 0 || positions[0] < 0 || positions[T - 1] < 0 ||
        positions[T - 1] >= logical_capacity) {
        neutral();
        return;
    }
    const int window = positions[T - 1] + 1;
    const int active = gqa_small_t_active_splits<G, true>(window, split_count, T, true,
                                                          MultiBatch ? gridDim.z : 1);
    if (split >= active) return;
    const int tiles_per_split = div_up(div_up(window, Bc), active);
    const int begin = split * tiles_per_split * Bc;
    const int end = min(window, begin + tiles_per_split * Bc);
    if (begin >= end) {
        if constexpr (!NarrowSingleTp4 || G::QHeads != 6) neutral();
        return;
    }
    const int table_row = table_rows == nullptr ? 0 : table_rows[batch];
    const auto* table = block_tables + static_cast<std::int64_t>(table_row) * table_stride;
    const int first_page = begin >> kPagedKVPageShift;
    const int page_count = ((end - 1) >> kPagedKVPageShift) - first_page + 1;
    for (int i = tid; i < page_count; i += 256) pages[i] = table[first_page + i];
    if constexpr (!Fp32Partial && !LongSingleTp4) {
        for (int i = tid; i < RowTiles * 8 * D; i += 256) {
            const int row = i / D, dim = i % D;
            qs[row * Stride + dim] = row < Rows && row % T < valid_tokens
                ? __float2half(__bfloat162float(q[gqa_q_index<G>(head * G::GroupSize + row / QueryColumns,
                                                                dim, query_column(row))]))
                : __ushort_as_half(0);
        }
    }
    if constexpr (CacheInput::writes_cache) {
        // Columns are ordered. Most short-context splits carry only cached keys.
        const bool writes_here = !NarrowSingleTp4 ||
            (positions[0] < end && positions[valid_tokens - 1] >= begin);
        if (writes_here) {
            for (int pair = warp; pair < valid_tokens * kGqaKvQuantGroups; pair += 8) {
                const int token = pair / kGqaKvQuantGroups, group = pair % kGqaKvQuantGroups;
                const int position = positions[token];
                if (position < begin || position >= end) continue;
                const int page = table[position >> kPagedKVPageShift];
                const int offset = position & kPagedKVPageMask;
                const int d0 = group * kGqaKvQuantGroup + lane, d1 = d0 + 32;
                const float k0 = __bfloat162float(input.k[gqa_kv_new_index<G>(head, d0, token)]);
                const float k1 = __bfloat162float(input.k[gqa_kv_new_index<G>(head, d1, token)]);
                const float v0 = __bfloat162float(input.v[gqa_kv_new_index<G>(head, d0, token)]);
                const float v1 = __bfloat162float(input.v[gqa_kv_new_index<G>(head, d1, token)]);
                const float ka = warp_max(fmaxf(fabsf(k0), fabsf(k1)), Mask);
                const float va = warp_max(fmaxf(fabsf(v0), fabsf(v1)), Mask);
                const half kscale = __float2half_rn(ka > 0.0f ? ka / 127.0f : 0.0f);
                const half vscale = __float2half_rn(va > 0.0f ? va / 127.0f : 0.0f);
                const float ki = __half2float(kscale) > 0.0f ? 1.0f / __half2float(kscale) : 0.0f;
                const float vi = __half2float(vscale) > 0.0f ? 1.0f / __half2float(vscale) : 0.0f;
                keys[gqa_kv_quant_code_index<G>(page, head, d0, offset)] = gqa_kv_quant_code(k0, ki);
                keys[gqa_kv_quant_code_index<G>(page, head, d1, offset)] = gqa_kv_quant_code(k1, ki);
                values[gqa_kv_quant_code_index<G>(page, head, d0, offset)] = gqa_kv_quant_code(v0, vi);
                values[gqa_kv_quant_code_index<G>(page, head, d1, offset)] = gqa_kv_quant_code(v1, vi);
                if (lane == 0) {
                    const auto index = gqa_kv_quant_scale_index<G>(page, head, group, offset);
                    key_scales[index] = kscale;
                    value_scales[index] = vscale;
                }
            }
        }
    }
    __syncthreads();
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
    // Quadpairs keep disjoint K fragments for the same eight query rows.
    uint2 q_registers[D / 16];
    if constexpr (Fp32Partial || LongSingleTp4) {
        if (warp < RowTiles) {
            const int row = warp * 8 + r;
            const int token = query_column(row);
            const bool live = row < Rows && token >= 0 && token < valid_tokens;
#pragma unroll
            for (int part = 0; part < D / 16; ++part) {
                uint2 packed{};
                if (live) {
                    const int dim = part * 16 + qp * 4;
                    const auto* source = q + gqa_q_index<G>(
                        head * G::GroupSize + row / QueryColumns, dim, query_column(row));
                    const auto bits = *reinterpret_cast<const uint2*>(source);
                    const auto lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits.x));
                    const auto hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits.y));
                    const auto a = __floats2half2_rn(lo.x, lo.y);
                    const auto b = __floats2half2_rn(hi.x, hi.y);
                    packed = make_uint2(*reinterpret_cast<const unsigned*>(&a),
                                        *reinterpret_cast<const unsigned*>(&b));
                }
                q_registers[part] = packed;
            }
        }
    } else {
        // Retire every shared Q load before K/V overwrite its tile.
        if (warp < RowTiles) {
#pragma unroll
            for (int part = 0; part < D / 16; ++part) {
                q_registers[part] = *reinterpret_cast<const uint2*>(
                    qs + (warp * 8 + r) * Stride + part * 16 + qp * 4);
            }
        }
        __syncthreads();
    }
    float accum[RowTiles][8] = {};
    float maximum_lo = -CUDART_INF_F, maximum_hi = -CUDART_INF_F;
    float denominator_lo = 0.0f, denominator_hi = 0.0f;
    if constexpr (ShortSingleTile) {
        const auto compute_tile = [&]<bool OnlyTile>(int tile) {
            constexpr bool only_tile = OnlyTile;
#include "ops/kernel/gqa_attention_decode_i8_qpn_verify5_volta_tile.inc"
            if constexpr (!OnlyTile) __syncthreads();
        };
        if (tiles_per_split == 1) {
            compute_tile.template operator()<true>(begin);
        } else {
            for (int tile = begin; tile < end; tile += Bc) {
                compute_tile.template operator()<false>(tile);
            }
        }
    } else {
        constexpr bool only_tile = false;
        for (int tile = begin; tile < end; tile += Bc) {
#include "ops/kernel/gqa_attention_decode_i8_qpn_verify5_volta_tile.inc"
            __syncthreads();
        }
    }

#pragma unroll
    for (int group = 0; group < RowTiles; ++group) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = group * 8 + ((i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1));
            const int dim = warp * 32 + qp * 8 + (i & 1) + (((lane >> 1) & 1) << 1) + ((i >> 2) << 2);
            if (row < Rows) {
                const auto index = gqa_partial_acc_index<G>(head * G::GroupSize + row / QueryColumns,
                                                            dim, row % QueryColumns, split, QueryColumns);
                if constexpr (Fp32Partial) { partial[index] = accum[group][i]; }
                else { partial[index] = __float2bfloat16(accum[group][i]); }
            }
        }
    }
    if (warp < RowTiles && qp == 0 && warp * 8 + r < Rows) {
        const int row = warp * 8 + r;
        const auto index = gqa_partial_stat_index<G>(head * G::GroupSize + row / QueryColumns,
                                                     row % QueryColumns, split, QueryColumns);
        partial_m[index] = (lane & 2) ? maximum_hi : maximum_lo;
        partial_l[index] = (lane & 2) ? denominator_hi : denominator_lo;
    }
#endif
}

} // namespace ninfer::ops
