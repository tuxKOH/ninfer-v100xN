// Contract one 32-key tile into the current split's softmax and numerator.
// Used by the streaming loop and the single-tile verifier specialization.
        constexpr bool FixedPage = LongSingleTp4 || NarrowSingleTp4;
        [[maybe_unused]] std::int64_t code_base = 0, scale_base = 0;
        if constexpr (FixedPage) {
            static_assert(kPagedKVPageSize % Bc == 0);
            const int page = pages[(tile >> kPagedKVPageShift) - first_page];
            const int offset = tile & kPagedKVPageMask;
            code_base = gqa_kv_quant_code_index<G>(page, head, 0, offset);
            scale_base = gqa_kv_quant_scale_index<G>(page, head, 0, offset);
        }
        const auto code_and_scale = [&](int local, int dim, std::int64_t& code, std::int64_t& group) {
            if constexpr (FixedPage) {
                code = code_base + local * D + dim;
                group = scale_base + local * kGqaKvQuantGroups + dim / kGqaKvQuantGroup;
            } else {
                const int key = tile + local;
                const int page = pages[(key >> kPagedKVPageShift) - first_page];
                const int offset = key & kPagedKVPageMask;
                code = gqa_kv_quant_code_index<G>(page, head, dim, offset);
                group = gqa_kv_quant_scale_index<G>(page, head, dim / kGqaKvQuantGroup, offset);
            }
        };
        const auto load_panel = [&](int chunk, const std::int8_t* codes, const half* scales,
                                    half* panel) {
            const int local = chunk / (D / 16);
            const int key = tile + local;
            const int dim = chunk % (D / 16) * 16;
            auto* destination = panel + local * Stride + dim;
            if (key < end) {
                std::int64_t code, group;
                code_and_scale(local, dim, code, group);
                const uint4 raw = __ldcs(reinterpret_cast<const uint4*>(codes + code));
                const half scale = scales[group];
                store_vec(destination, gqa_kv_dequant_i8x8_f16(make_int2(raw.x, raw.y), scale));
                store_vec(destination + 8, gqa_kv_dequant_i8x8_f16(make_int2(raw.z, raw.w), scale));
            } else {
                store_vec(destination, make_int4(0, 0, 0, 0));
                store_vec(destination + 8, make_int4(0, 0, 0, 0));
            }
        };
        const auto load_tiles = [&]<bool CompleteTile>() {
#pragma unroll
            for (int chunk = tid; chunk < Bc * (D / 16); chunk += 256) {
                const int local = chunk / (D / 16);
                const int key = tile + local;
                const int dim = chunk % (D / 16) * 16;
                if (CompleteTile || key < end) {
                    std::int64_t code, group;
                    code_and_scale(local, dim, code, group);
                    const half kscale = key_scales[group];
                    const uint4 kr = __ldcs(reinterpret_cast<const uint4*>(keys + code));
                    store_key(local, dim, gqa_kv_dequant_i8x8_f16(make_int2(kr.x, kr.y), kscale));
                    store_key(local, dim + 8, gqa_kv_dequant_i8x8_f16(make_int2(kr.z, kr.w), kscale));
                    if constexpr (!OverlapValueLoads) {
                        const half vscale = value_scales[group];
                        const uint4 vr = __ldcs(reinterpret_cast<const uint4*>(values + code));
                        store_vec(vs + local * Stride + dim,
                                  gqa_kv_dequant_i8x8_f16(make_int2(vr.x, vr.y), vscale));
                        store_vec(vs + local * Stride + dim + 8,
                                  gqa_kv_dequant_i8x8_f16(make_int2(vr.z, vr.w), vscale));
                    }
                } else {
#pragma unroll
                    for (int offset = 0; offset < 16; offset += 8) {
                        const int4 zero{};
                        store_key(local, dim + offset, zero);
                        if constexpr (!OverlapValueLoads) {
                            store_vec(vs + local * Stride + dim + offset, zero);
                        }
                    }
                }
            }
        };
        if constexpr (FixedPage) {
            if (tile + Bc <= end) load_tiles.template operator()<true>();
            else load_tiles.template operator()<false>();
        } else {
            load_tiles.template operator()<false>();
        }
        __syncthreads();
        // Stream KV heads with next-tile L2 prefetch while the current tile's
        // QK/softmax/PV runs, without another register buffer (both TP4 and TP2).
        if constexpr ((G::QHeads == 6 || G::QHeads == 12) && !LongSingleTp4) {
            if (tid < 64) {
                const int next_key = tile + Bc + tid / 2;
                if (!only_tile && next_key < end) {
                    const int page = pages[(next_key >> kPagedKVPageShift) - first_page];
                    const auto code = gqa_kv_quant_code_index<G>(
                        page, head, (tid & 1) * 128, next_key & kPagedKVPageMask);
                    asm volatile("prefetch.global.L2 [%0];" : : "l"(keys + code));
                    asm volatile("prefetch.global.L2 [%0];" : : "l"(values + code));
                }
            }
        }
        if (warp < RowTiles) {
            float dot[Bc / 32][8] = {};
#pragma unroll
            for (int dim = 0; dim < D; dim += 4) {
                const auto local_q = q_registers[dim / 16];
                // Bits 0,1,4 select the row; bits 2,3 select its owning quadpair.
                const int owner = (lane & 19) | (((dim / 4) & 3) << 2);
                const auto a = make_uint2(__shfl_sync(Mask, local_q.x, owner),
                                          __shfl_sync(Mask, local_q.y, owner));
#pragma unroll
                for (int block = 0; block < Bc / 32; ++block) {
                    const auto b = *reinterpret_cast<const uint2*>(
                        ks + key_offset(block * 32 + qp * 8 + r, dim));
                    volta_mma_qp_n(dot[block], a.x, a.y, b.x, b.y);
                }
            }
            const int row_lo = warp * 8 + ((lane & 16) ? 4 : 0) + (lane & 1);
            const int row_hi = row_lo + 2;
            const int pos_lo = row_lo < Rows && query_column(row_lo) >= 0 && query_column(row_lo) < valid_tokens
                ? positions[query_column(row_lo)] : -1;
            const int pos_hi = row_hi < Rows && query_column(row_hi) >= 0 && query_column(row_hi) < valid_tokens
                ? positions[query_column(row_hi)] : -1;
            float bm_lo = -CUDART_INF_F, bm_hi = -CUDART_INF_F;
#pragma unroll
            for (int block = 0; block < Bc / 32; ++block) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int col = block * 32 + qp * 8 + (i & 1) +
                                    (((lane >> 1) & 1) << 1) + ((i >> 2) << 2);
                    const int limit = (i & 2) ? pos_hi : pos_lo;
                    dot[block][i] = tile + col < end && tile + col <= limit
                        ? dot[block][i] * scale : -CUDART_INF_F;
                    if (i & 2) bm_hi = fmaxf(bm_hi, dot[block][i]);
                    else bm_lo = fmaxf(bm_lo, dot[block][i]);
                }
            }
#pragma unroll
            for (int offset = 2; offset <= 8; offset *= 2) {
                bm_lo = fmaxf(bm_lo, __shfl_xor_sync(Mask, bm_lo, offset));
                bm_hi = fmaxf(bm_hi, __shfl_xor_sync(Mask, bm_hi, offset));
            }
            const float next_lo = only_tile ? bm_lo : fmaxf(maximum_lo, bm_lo);
            const float next_hi = only_tile ? bm_hi : fmaxf(maximum_hi, bm_hi);
            const float alpha_lo = only_tile || maximum_lo == -CUDART_INF_F ? 0.0f
                : exp2_approx((maximum_lo - next_lo) * Log2E);
            const float alpha_hi = only_tile || maximum_hi == -CUDART_INF_F ? 0.0f
                : exp2_approx((maximum_hi - next_hi) * Log2E);
            float sum_lo = 0.0f, sum_hi = 0.0f;
#pragma unroll
            for (int block = 0; block < Bc / 32; ++block) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int col = block * 32 + qp * 8 + (i & 1) +
                                    (((lane >> 1) & 1) << 1) + ((i >> 2) << 2);
                    const float maximum = (i & 2) ? next_hi : next_lo;
                    const float p = dot[block][i] > -CUDART_INF_F
                        ? exp2_approx((dot[block][i] - maximum) * Log2E) : 0.0f;
                    ps[warp][row][col] = __float2half(p);
                    if (i & 2) sum_hi += p; else sum_lo += p;
                }
            }
#pragma unroll
            for (int offset = 2; offset <= 8; offset *= 2) {
                sum_lo += __shfl_xor_sync(Mask, sum_lo, offset);
                sum_hi += __shfl_xor_sync(Mask, sum_hi, offset);
            }
            denominator_lo = only_tile ? sum_lo : denominator_lo * alpha_lo + sum_lo;
            denominator_hi = only_tile ? sum_hi : denominator_hi * alpha_hi + sum_hi;
            maximum_lo = next_lo; maximum_hi = next_hi;
            if (!only_tile && qp == 0) alphas[warp][r] = (lane & 2) ? alpha_hi : alpha_lo;
        } else if constexpr (OverlapValueLoads) {
            static_assert((G::QHeads == 6 || G::QHeads == 12) && (RowTiles == 4 || RowTiles == 5));
            // Issue the V panel on the other four warps while QK and softmax
            // consume K. Both panels are ready before the shared PV contraction.
            for (int chunk = tid - RowTiles * 32; chunk < Bc * (D / 16); chunk += 256 - RowTiles * 32) {
                load_panel(chunk, values, value_scales, vs);
            }
        }
        __syncthreads();
        if constexpr (OverlapValueLoads || LongSingleTp4) {
            const int dim = warp * 32 + qp * 8 + r;
#pragma unroll
            for (int group = 0; group < RowTiles; ++group) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    if (!only_tile) accum[group][i] *= alphas[group][row];
                }
            }
            // A V fragment is common to all query groups in this warp. Keep it
            // live for each contraction, with the same key order per accumulator.
#pragma unroll
            for (int key = 0; key < Bc; key += 4) {
                const half2 b0 = __halves2half2(vs[key * Stride + dim], vs[(key + 1) * Stride + dim]);
                const half2 b1 = __halves2half2(vs[(key + 2) * Stride + dim], vs[(key + 3) * Stride + dim]);
                const unsigned v0 = *reinterpret_cast<const unsigned*>(&b0);
                const unsigned v1 = *reinterpret_cast<const unsigned*>(&b1);
#pragma unroll
                for (int group = 0; group < RowTiles; ++group) {
                    const auto a = *reinterpret_cast<const uint2*>(&ps[group][r][key]);
                    volta_mma_qp_n(accum[group], a.x, a.y, v0, v1);
                }
            }
        } else {
#pragma unroll
            for (int group = 0; group < RowTiles; ++group) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    if (!only_tile) accum[group][i] *= alphas[group][row];
                }
                const int dim = warp * 32 + qp * 8 + r;
#pragma unroll
                for (int key = 0; key < Bc; key += 4) {
                    const auto a = *reinterpret_cast<const uint2*>(&ps[group][r][key]);
                    const half2 b0 = __halves2half2(vs[key * Stride + dim], vs[(key + 1) * Stride + dim]);
                    const half2 b1 = __halves2half2(vs[(key + 2) * Stride + dim], vs[(key + 3) * Stride + dim]);
                    volta_mma_qp_n(accum[group], a.x, a.y, *reinterpret_cast<const unsigned*>(&b0),
                                  *reinterpret_cast<const unsigned*>(&b1));
                }
            }
        }
