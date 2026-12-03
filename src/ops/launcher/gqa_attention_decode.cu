// ninfer::ops - split-KV GQA small-T launcher and unified route dispatcher.
#include "ops/launcher/gqa_attention.h"

#include "ops/common/math.h"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_decode_bf16.cuh"
#include "ops/kernel/gqa_attention_decode_i8.cuh"
#ifdef NINFER_VOLTA_BUILD
#include "ops/launcher/gqa_attention_qpn_volta.h"
#include "ops/kernel/gqa_attention_decode_i8_tc_volta.cuh"
#include "ops/kernel/gqa_attention_decode_i8_tp4_long_reduce.cuh"
#include "ops/kernel/gqa_attention_prefill_volta.cuh"
#endif
#include "core/device.h" // CUDA_CHECK
#include "ops/launcher/gqa_geometry_dispatch.cuh"
#include "ops/launcher/kernel_attr_once.h"
#include "ninfer/ops/gqa_attention.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

__global__ void remap_positions_kernel(const std::int32_t* positions,
                                       const std::int32_t* indices, const std::int32_t* table_rows,
                                       std::int32_t* out, int count, int width, int pages) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const int p = positions[i];
        const int row = table_rows != nullptr ? table_rows[i / width] : 0;
        const int page = p >= 0 && p / kPagedKVPageSize < pages
            ? indices[row * pages + p / kPagedKVPageSize] : -1;
        out[i] = page >= 0 ? page * kPagedKVPageSize + p % kPagedKVPageSize : -1;
    }
}

#ifdef NINFER_VOLTA_BUILD
// Narrowest token tile that takes the Volta tensor-core decode route; anything below stays on the
// SIMT kernel. Tuned by measurement -- see the note at the route itself and the V100 implementation.
inline constexpr int kVoltaTcDecodeMinWidth = 3;
#endif

// Supplies an upper bound for the device-side active-split policy over one explicit execution
// envelope. Eager calls normally pass an exact window; graph calls pass their target-private
// replay interval. The dtype-aware wrapper below adds the measured INT8 specializations.
template <typename Geometry>
std::int32_t gqa_small_t_split_upper_bound(std::int32_t window) {
    if (window <= 0) { return Geometry::DecodeSplits; }

    constexpr std::int32_t kMinSplits = 4 * Geometry::DecodeSplitScale;
    std::int32_t splits               = kMinSplits;

    const auto include_tier = [&](std::int32_t window_limit, std::int32_t target_keys_per_split) {
        const std::int32_t tier_window = (window < window_limit) ? window : window_limit;
        if (tier_window > 0) {
            const std::int32_t tier_splits = div_up(tier_window, target_keys_per_split);
            splits                         = (splits > tier_splits) ? splits : tier_splits;
        }
    };

    include_tier(4096, 64 / Geometry::DecodeSplitScale);
    if (window > 4096) { include_tier(8198, 128 / Geometry::DecodeSplitScale); }
    if (window > 8198) { include_tier(16390, 256 / Geometry::DecodeSplitScale); }
    if (window > 16390) { include_tier(window, 480 / Geometry::DecodeSplitScale); }

    return (splits < Geometry::DecodeSplits) ? splits : Geometry::DecodeSplits;
}

template <typename Geometry>
std::int32_t gqa_small_t_split_count(std::int32_t window, std::int32_t tokens, DType kv_dtype,
                                    bool volta_long_attention) {
    if (kv_dtype == DType::I8) {
        const int long_splits = gqa_volta_long_i8_splits<Geometry>(window, tokens, volta_long_attention);
        if (long_splits > 0) { return long_splits; }
    }
    // A 64-key default split just above a 32-key boundary makes the partial
    // kernel execute a nearly empty second tile. These short ranges instead
    // launch one 32-key tile per split; the larger CTAs keep the small grid busy.
    if (kv_dtype == DType::I8 && tokens == 5 && window > 128 && window <= 512) {
        return div_up(window, 32 / Geometry::DecodeSplitScale);
    }
    if (kv_dtype == DType::I8 && tokens == 6 && window > 128 && window <= 160) {
        return div_up(window, 24 / Geometry::DecodeSplitScale);
    }
    // Bc=64 is one CTA/SM on these model shapes. Keep the 8K grid at or below
    // one 170-SM wave after accounting for the geometry's KV-head count.
    if (kv_dtype == DType::I8 && tokens == 6 && window > 5000 && window <= 8198) {
        const std::int32_t splits   = div_up(window, 192 / Geometry::DecodeSplitScale);
        constexpr std::int32_t kMin = 4 * Geometry::DecodeSplitScale;
        constexpr std::int32_t kMax = 42 * Geometry::DecodeSplitScale;
        const std::int32_t clamped  = (splits > kMin) ? splits : kMin;
        return (clamped < kMax) ? clamped : kMax;
    }
    return gqa_small_t_split_upper_bound<Geometry>(window);
}

template <typename Geometry>
std::int32_t gqa_small_t_launch_capacity(GqaExecutionEnvelope envelope, std::int32_t tokens,
                                         DType dtype, std::int32_t batch_size) {
    std::int32_t capacity = 0;
    const auto include    = [&](std::uint32_t window) {
        if (window < envelope.min_visible_keys || window > envelope.max_visible_keys) { return; }
        auto splits = gqa_small_t_split_count<Geometry>(
            static_cast<std::int32_t>(window), tokens, dtype, envelope.volta_long_attention);
        if (dtype == DType::I8) {
            splits = gqa_volta_grouped_i8_splits<Geometry>(
                splits, window, tokens, batch_size, envelope.volta_long_attention);
        }
        capacity = capacity > splits ? capacity : splits;
    };
    include(envelope.min_visible_keys);
    include(envelope.max_visible_keys);
    // The policy is monotonic inside these finite segments and may drop when crossing a boundary.
    // Evaluating every segment end plus both interval ends gives the exact interval maximum.
    constexpr std::uint32_t ends[] = {128, 160, 512, 4096, 5000, 8198, 16390, 65536};
    for (const std::uint32_t end : ends) { include(end); }
    return capacity;
}

template <typename Geometry, int TokenTile, int WarpsPerCta, bool MultiBatch, bool Masked,
          typename CacheInput>
void launch_tc_partial_bf16(const Tensor& q, CacheInput input, const Tensor& pos, float scale,
                            PagedKVBatchLayerView cache, const GqaSmallTInvocation& invocation,
                            std::int32_t logical_capacity, std::int32_t splits, Tensor& partial_acc,
                            Tensor& partial_m, Tensor& partial_l, cudaStream_t stream) {
    const dim3 grid(Geometry::KVHeads, splits, invocation.batch_size);
    Tensor& cache_k = cache.k_pages;
    Tensor& cache_v = cache.v_pages;
#ifdef NINFER_VOLTA_BUILD
    // The Volta tensor-core kernel always splits the head dim 4 ways (DimSplit=4, enforced
    // by its own static_assert), independent of the Ampere+ dispatch table's per-TokenTile
    // WarpsPerCta choice -- see gqa_attention_prefill_volta.cuh's file comment for why.
    constexpr int kBlock = 128;
    gqa_attention_small_t_tc_volta_partial_kernel<Geometry, TokenTile, 4, MultiBatch, Masked,
                                                  CacheInput><<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), input,
        static_cast<const std::int32_t*>(pos.data), static_cast<__nv_bfloat16*>(cache_k.data),
        static_cast<__nv_bfloat16*>(cache_v.data),
        static_cast<const std::int32_t*>(cache.block_tables.data),
        invocation.valid_columns == nullptr
            ? nullptr
            : static_cast<const std::int32_t*>(invocation.valid_columns->data),
        invocation.table_rows == nullptr
            ? nullptr
            : static_cast<const std::int32_t*>(invocation.table_rows->data),
        cache.block_tables.ne[0], invocation.width, invocation.full_width, invocation.column_begin,
        logical_capacity, scale, static_cast<__nv_bfloat16*>(partial_acc.data),
        static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data));
#else
    constexpr int kBlock = 32 * WarpsPerCta;
    // bf16 kernel uses only static smem (no dynamic staging).
    gqa_attention_small_t_tc_partial_bf16_kernel<Geometry, TokenTile, WarpsPerCta, MultiBatch,
                                                 Masked, CacheInput><<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), input,
        static_cast<const std::int32_t*>(pos.data), static_cast<__nv_bfloat16*>(cache_k.data),
        static_cast<__nv_bfloat16*>(cache_v.data),
        static_cast<const std::int32_t*>(cache.block_tables.data),
        invocation.valid_columns == nullptr
            ? nullptr
            : static_cast<const std::int32_t*>(invocation.valid_columns->data),
        invocation.table_rows == nullptr
            ? nullptr
            : static_cast<const std::int32_t*>(invocation.table_rows->data),
        cache.block_tables.ne[0], invocation.width, invocation.full_width, invocation.column_begin,
        logical_capacity, scale, static_cast<__nv_bfloat16*>(partial_acc.data),
        static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data));
#endif
    CUDA_CHECK(cudaGetLastError());
}

template <typename Geometry, int TokenTile, bool MultiBatch, bool Masked, typename CacheInput>
void launch_tc_partial_i8(const Tensor& q, CacheInput input, const Tensor& pos, float scale,
                          PagedKVBatchLayerView cache, const GqaSmallTInvocation& invocation,
                          std::int32_t logical_capacity, std::int32_t implementation_window,
                          bool volta_long_attention,
                          std::int32_t splits, Tensor& partial_acc, Tensor& partial_m,
                          Tensor& partial_l, cudaStream_t stream) {
    Tensor& cache_k       = cache.k_pages;
    Tensor& cache_v       = cache.v_pages;
    Tensor& cache_k_scale = cache.k_scale_pages;
    Tensor& cache_v_scale = cache.v_scale_pages;

#ifdef NINFER_VOLTA_BUILD
    if constexpr ((Geometry::QHeads == 12 || Geometry::QHeads == 6) &&
                  (TokenTile == 5 || TokenTile == 6)) {
        const bool short_batch = Geometry::QHeads == 6 && MultiBatch && TokenTile == 5 &&
                                 partial_acc.dtype == DType::FP32;
        constexpr bool volta_single_verify =
            (Geometry::QHeads == 6 || Geometry::QHeads == 12) && !MultiBatch && TokenTile == 5;
        if (volta_long_attention &&
            (implementation_window > 16390 || short_batch || volta_single_verify ||
             ((Geometry::QHeads == 6 || Geometry::QHeads == 12) && !MultiBatch &&
              TokenTile == 6 && implementation_window <= 16390))) {
            const __nv_bfloat16* new_k = nullptr;
            const __nv_bfloat16* new_v = nullptr;
            if constexpr (CacheInput::writes_cache) {
                new_k = input.k;
                new_v = input.v;
            }
            gqa_attention_verify_qpn_volta_launch(q, new_k, new_v, pos, scale, cache,
                invocation, logical_capacity, splits, partial_acc, partial_m, partial_l, stream);
            return;
        }
    }
    if constexpr ((Geometry::QHeads == 12 || Geometry::QHeads == 6) && TokenTile == 1) {
        const bool short_batch = Geometry::QHeads == 6 && MultiBatch && volta_long_attention &&
                                 (invocation.batch_size == 8 || implementation_window > 4096);
        const bool short_single = (Geometry::QHeads == 6 || Geometry::QHeads == 12) &&
                                  !MultiBatch && volta_long_attention &&
                                  implementation_window <= 16390;
        if (implementation_window > 16390 || short_batch || short_single) {
            const __nv_bfloat16* new_k = nullptr;
            const __nv_bfloat16* new_v = nullptr;
            if constexpr (CacheInput::writes_cache) {
                new_k = input.k;
                new_v = input.v;
            }
            gqa_attention_single_qpn_volta_launch(q, new_k, new_v, pos, scale, cache,
                invocation, logical_capacity, volta_long_attention, splits,
                partial_acc, partial_m, partial_l, stream);
            return;
        }
    }
    if constexpr (TokenTile >= kVoltaTcDecodeMinWidth) {
        const dim3 grid(Geometry::KVHeads, splits, invocation.batch_size);
        auto launch_volta = [&]<int Warps, bool Fp32Pv = false>() {
            gqa_attention_small_t_tc_volta_partial_i8_kernel<Geometry, TokenTile, Warps,
                                                             MultiBatch, Masked, CacheInput,
                                                             Warps == 8, Fp32Pv>
                <<<grid, Warps * 32, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data), input,
                    static_cast<const std::int32_t*>(pos.data),
                    static_cast<std::int8_t*>(cache_k.data), static_cast<std::int8_t*>(cache_v.data),
                    static_cast<__half*>(cache_k_scale.data), static_cast<__half*>(cache_v_scale.data),
                    static_cast<const std::int32_t*>(cache.block_tables.data),
                    invocation.valid_columns == nullptr
                        ? nullptr
                        : static_cast<const std::int32_t*>(invocation.valid_columns->data),
                    invocation.table_rows == nullptr
                        ? nullptr
                        : static_cast<const std::int32_t*>(invocation.table_rows->data),
                    cache.block_tables.ne[0], invocation.width, invocation.full_width,
                    invocation.column_begin, logical_capacity, scale,
                    static_cast<GqaPartial<Fp32Pv>*>(partial_acc.data),
                    static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data),
                    volta_long_attention);
        };
        if constexpr (Geometry::QHeads == 6 && MultiBatch) {
            if (partial_acc.dtype == DType::FP32) {
                // Independent requests provide the grid. FP32 PV avoids the
                // FP16 MMA accumulation bias for nonzero-mean value histories;
                // keep its private numerator in FP32 through the split merge.
                launch_volta.template operator()<8, true>();
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        if constexpr ((Geometry::QHeads == 12 || Geometry::QHeads == 6) && TokenTile == 5) {
            if (implementation_window > 16390) {
                launch_volta.template operator()<8>();
            } else {
                launch_volta.template operator()<4>();
            }
        } else if constexpr ((Geometry::QHeads == 12 || Geometry::QHeads == 6) && TokenTile == 4) {
            if (implementation_window > 16390) {
                launch_volta.template operator()<8>();
            } else {
                launch_volta.template operator()<4>();
            }
        } else {
            launch_volta.template operator()<4>();
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif // NINFER_VOLTA_BUILD

    auto launch = [&]<int WarpsPerCta, int MinBlocksPerSm, int KeyBlock, bool DynamicArena>() {
        const dim3 grid(Geometry::KVHeads, splits, invocation.batch_size);
        constexpr std::size_t kDynamicBytes =
            DynamicArena ? static_cast<std::size_t>(4 * KeyBlock * kGqaHeadDim) : 0u;
        if constexpr (DynamicArena) {
            ensure_func_attr_per_device(
                gqa_attention_decode_i8_tiled_kernel<Geometry, TokenTile, WarpsPerCta,
                                                     MinBlocksPerSm, KeyBlock, DynamicArena,
                                                     MultiBatch, Masked, CacheInput>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kDynamicBytes));
        }
        gqa_attention_decode_i8_tiled_kernel<Geometry, TokenTile, WarpsPerCta, MinBlocksPerSm,
                                             KeyBlock, DynamicArena, MultiBatch, Masked, CacheInput>
            <<<grid, WarpsPerCta * 32, kDynamicBytes, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data), input,
                static_cast<const std::int32_t*>(pos.data), static_cast<std::int8_t*>(cache_k.data),
                static_cast<std::int8_t*>(cache_v.data), static_cast<__half*>(cache_k_scale.data),
                static_cast<__half*>(cache_v_scale.data),
                static_cast<const std::int32_t*>(cache.block_tables.data),
                invocation.valid_columns == nullptr
                    ? nullptr
                    : static_cast<const std::int32_t*>(invocation.valid_columns->data),
                invocation.table_rows == nullptr
                    ? nullptr
                    : static_cast<const std::int32_t*>(invocation.table_rows->data),
                cache.block_tables.ne[0], invocation.full_width, invocation.column_begin,
                logical_capacity, scale, static_cast<__nv_bfloat16*>(partial_acc.data),
                static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data));
    };
    if constexpr (TokenTile == 6) {
        // Small grids need more warps per CTA. From 2K to 8K, Bc=64 halves key
        // loop iterations; dynamic smem avoids penalizing the long-context path.
        if (implementation_window > 128 && implementation_window <= 160) {
            launch.template operator()<24, 1, 32, false>();
        } else if (implementation_window <= 2054) {
            launch.template operator()<12, 1, 32, false>();
        } else if (implementation_window <= 8198) {
            launch.template operator()<12, 1, 64, true>();
        } else {
            launch.template operator()<6, 2, 32, false>();
        }
    } else if constexpr (TokenTile == 5) {
        if constexpr (Geometry::GroupSize == 6) {
            // Two Q row tiles for the 27B group of six.
            if (implementation_window > 128 && implementation_window <= 512) {
                launch.template operator()<32, 1, 32, false>();
            } else if (implementation_window <= 1029) {
                launch.template operator()<16, 1, 32, false>();
            } else {
                launch.template operator()<8, 2, 32, false>();
            }
        } else {
            // Three Q row tiles for the 35B group of eight. The 24/12-warp
            // routes retain eight/four consumer warps per tile; the 6-warp
            // route is reserved for long windows where CTA residency wins.
            if (implementation_window > 128 && implementation_window <= 512) {
                launch.template operator()<24, 1, 32, false>();
            } else if (implementation_window <= 1029) {
                launch.template operator()<24, 1, 32, false>();
            } else if (implementation_window <= 4096) {
                launch.template operator()<12, 1, 32, false>();
            } else {
                launch.template operator()<6, 2, 32, false>();
            }
        }
    } else if constexpr (TokenTile == 4) {
        if (implementation_window <= 1029) {
            launch.template operator()<16, 1, 32, false>();
        } else {
            // MinBlocksPerSm=5 is a register target, not a residency claim: it forces ptxas
            // down to 48 registers, so 5 blocks (40 warps, 55% occupancy) fit where 2 left
            // the kernel at 66 registers and 3 blocks (37%). ncu called this one
            // long_scoreboard-bound -- 4.45 of 10.65 warp cycles per issued instruction --
            // and the extra warps are what cover that global latency.
            //
            // It buys the occupancy with spills, and that is the right trade here but only
            // just: the tail is steep and NOT monotonic, so re-tune by measurement if this
            // kernel changes. At 82k, one call:
            //
            //   MinBlocks   2      4      5      6       8
            //   registers  66     64     48     40      32
            //   occupancy  37%    48%    55%    63%     97%
            //   time      5042u  5407u  4342u  5363u  34989u
            //
            // 4 is slower than 2 despite more warps; 8 spills 63M local stores and costs 7x.
            // End to end at 82k this is -6.6% round time (144.4 -> 134.9ms, interleaved A/B).
            launch.template operator()<8, 5, 32, false>();
        }
    } else {
        // TokenTile 1-3: the MTP proposal steps and plain single-token decode. The same
        // register-target trick as TokenTile 4 above pays here too, but it has to be gated on
        // the window, because unlike that branch this one serves *every* context length and the
        // trade only works once the split policy is emitting enough CTAs for the extra warps to
        // matter. Width 1 at 262140 goes 4561 -> 3522us (1.30x), and widths 2 and 3 gain 1.34x,
        // but short windows lose. Measured over the range, 100 reps each:
        //
        //   ctx    2048  8192  10240  12288  16384  65536  262140
        //   mb=2    59    287    288    295    549   1581    4561      (us)
        //   mb=5    73    183    296    303    332   1322    3522
        //
        // Below ~6k the extra warps cost more than they buy; 2048 loses 18%. Above it the two
        // wins are 1.56x and 1.65x and the two losses are 3%, so the gate goes at 6144 rather
        // than at the 8198 split tier -- the 1.56x at 8192 sits just under that boundary.
        //
        // Note the non-monotonicity in context is real and reproducible (p95 within 1%): the
        // wins land where the split policy is at a tier maximum and CTAs are plentiful. The
        // cliffs either side of those tiers are a separate and probably larger lever.
        if (implementation_window > 6144) {
            launch.template operator()<8, 5, 32, false>();
        } else {
            launch.template operator()<8, 2, 32, false>();
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

PagedKVBatchLayerView single_row_batch_view(const PagedKVLayerView& cache) {
    return {
        .k_pages       = cache.k_pages,
        .v_pages       = cache.v_pages,
        .k_scale_pages = cache.k_scale_pages,
        .v_scale_pages = cache.v_scale_pages,
        .block_tables  = cache.block_table.view({cache.block_table.ne[0], 1}),
        .head_dim      = cache.head_dim,
        .num_kv_heads  = cache.num_kv_heads,
        .dtype         = cache.dtype,
        .quant_group   = cache.quant_group,
    };
}

} // namespace

std::int32_t gqa_attention_split_capacity(std::int32_t q_heads, std::int32_t tokens,
                                          DType cache_dtype, GqaExecutionEnvelope envelope,
                                          std::int32_t batch_size) {
    if (batch_size < 1 || tokens < 1 || (tokens > 6 && !gqa_attention_uses_wide_long_verify(
            q_heads, tokens, cache_dtype, envelope)) ||
        (cache_dtype != DType::BF16 && cache_dtype != DType::I8) ||
        envelope.min_visible_keys == 0 || envelope.min_visible_keys > envelope.max_visible_keys) {
        throw std::invalid_argument("gqa_attention split capacity: invalid profile");
    }
    return dispatch_gqa_geometry(q_heads, [&]<typename Geometry>() {
        return gqa_small_t_launch_capacity<Geometry>(envelope, tokens, cache_dtype, batch_size);
    });
}

template <typename Geometry, typename CacheInput>
void gqa_attention_small_t_launch_for(const Tensor& q, CacheInput input, const Tensor& pos,
                                      float scale, PagedKVBatchLayerView cache,
                                      const GqaSmallTInvocation& invocation,
                                      GqaExecutionEnvelope envelope, Tensor& partial_acc,
                                      Tensor& partial_m, Tensor& partial_l, Tensor& out,
                                      cudaStream_t stream, const __nv_bfloat16* fused_gate = nullptr) {
    const auto logical_capacity      = static_cast<std::int32_t>(envelope.max_visible_keys);
    const auto implementation_window = static_cast<std::int32_t>(envelope.max_visible_keys);
    const auto splits =
        gqa_small_t_launch_capacity<Geometry>(envelope, invocation.width, cache.dtype,
                                              invocation.batch_size);

    // BF16 keeps its row-tile warp count; INT8 selects its producer/consumer
    // geometry inside launch_tc_partial_i8.
#define NINFER_GQA_SMALL_T_DISPATCH(TOKENS, WARPS)                                                 \
    do {                                                                                           \
        const auto launch_profile = [&]<bool MultiBatch, bool Masked>() {                          \
            if (cache.dtype == DType::I8) {                                                        \
                launch_tc_partial_i8<Geometry, (TOKENS), MultiBatch, Masked>(                      \
                    q, input, pos, scale, cache, invocation, logical_capacity,                     \
                    implementation_window, envelope.volta_long_attention, splits,                 \
                    partial_acc, partial_m, partial_l, stream);                                     \
            } else {                                                                               \
                launch_tc_partial_bf16<Geometry, (TOKENS), (WARPS), MultiBatch, Masked>(           \
                    q, input, pos, scale, cache, invocation, logical_capacity, splits,             \
                    partial_acc, partial_m, partial_l, stream);                                    \
            }                                                                                      \
        };                                                                                         \
        const bool masked = invocation.valid_columns != nullptr;                                   \
        if (invocation.batch_size == 1) {                                                          \
            if (masked) {                                                                          \
                launch_profile.template operator()<false, true>();                                 \
            } else {                                                                               \
                launch_profile.template operator()<false, false>();                                \
            }                                                                                      \
        } else if (masked) {                                                                       \
            launch_profile.template operator()<true, true>();                                      \
        } else {                                                                                   \
            launch_profile.template operator()<true, false>();                                     \
        }                                                                                          \
    } while (0)

    switch (invocation.width) {
    case 1:
        NINFER_GQA_SMALL_T_DISPATCH(1, 2);
        break;
    case 2:
        NINFER_GQA_SMALL_T_DISPATCH(2, 4);
        break;
    case 3:
        NINFER_GQA_SMALL_T_DISPATCH(3, 4);
        break;
    case 4:
        NINFER_GQA_SMALL_T_DISPATCH(4, 4);
        break;
    case 5:
        NINFER_GQA_SMALL_T_DISPATCH(5, 4);
        break;
    case 6:
        NINFER_GQA_SMALL_T_DISPATCH(6, 4);
        break;
#ifdef NINFER_VOLTA_BUILD
    case 7:
    case 8:
        if constexpr (Geometry::QHeads == 12 || Geometry::QHeads == 6) {
            if (!gqa_attention_uses_wide_long_verify(Geometry::QHeads, invocation.width,
                                                     cache.dtype, envelope)) {
                throw std::invalid_argument("wide verifier requires the TP2/TP4 INT8 long profile");
            }
            const __nv_bfloat16* new_k = nullptr;
            const __nv_bfloat16* new_v = nullptr;
            if constexpr (CacheInput::writes_cache) {
                new_k = input.k;
                new_v = input.v;
            }
            gqa_attention_verify_qpn_volta_launch(q, new_k, new_v, pos, scale, cache,
                invocation, logical_capacity, splits, partial_acc, partial_m, partial_l, stream);
            break;
        }
        throw std::invalid_argument("wide verifier requires TP2 or TP4 head geometry");
#endif
    default:
        throw std::invalid_argument("gqa_attention_small_t_launch: unsupported T");
    }
#undef NINFER_GQA_SMALL_T_DISPATCH

    constexpr int kReduceBlock = 256;
    // Warps fetch consecutive splits for 32 adjacent dimensions; one warp sums the
    // staged values in order. Eight blocks per head also cover the single-query TP2 grid.
    constexpr int kDChunk      = 32;
    const dim3 reduce_grid(Geometry::QHeads, div_up(kGqaHeadDim, kDChunk),
                           invocation.width * invocation.batch_size);
    const auto launch_reduce = [&]<bool Int8, bool MultiBatch, bool Masked, bool Offset>() {
        const auto launch_staged = [&]<int SplitTile, bool DirectNumerator = false,
                                      bool Fp32Partial = false, int Dimensions = kDChunk,
                                      bool ApplyGate = false, bool Selected = false>() {
            const dim3 grid(reduce_grid.x, div_up(kGqaHeadDim, Dimensions),
                            Selected ? 1 : reduce_grid.z);
            gqa_attention_small_t_reduce_output_kernel<Geometry, Dimensions, Int8, MultiBatch, Masked,
                                                       Offset, SplitTile, DirectNumerator, Fp32Partial,
                                                       ApplyGate, Selected>
                <<<grid, kReduceBlock, 0, stream>>>(
                    static_cast<const GqaPartial<Fp32Partial>*>(partial_acc.data),
                    static_cast<const float*>(partial_m.data),
                    static_cast<const float*>(partial_l.data),
                    static_cast<const std::int32_t*>(pos.data),
                    invocation.valid_columns == nullptr
                        ? nullptr
                        : static_cast<const std::int32_t*>(invocation.valid_columns->data),
                    invocation.width, invocation.full_width, invocation.column_begin,
                    invocation.batch_size, splits, static_cast<__nv_bfloat16*>(out.data),
                    envelope.volta_long_attention, fused_gate,
                    Selected ? static_cast<const std::int32_t*>(invocation.selected_column->data)
                             : nullptr);
        };
#ifdef NINFER_VOLTA_BUILD
        if constexpr (Int8 && (Geometry::QHeads == 6 || Geometry::QHeads == 12) &&
                      !MultiBatch && !Offset) {
            if (invocation.selected_column != nullptr) {
                if constexpr (Masked) {
                    if (implementation_window <= 4096) {
                        launch_staged.template operator()<1, true, false, kGqaHeadDim, true, true>();
                    } else {
                        launch_staged.template operator()<8, true, false, kDChunk, true, true>();
                    }
                    return;
                }
            }
            if (invocation.width == 6 && envelope.volta_long_attention &&
                fused_gate == nullptr && implementation_window <= 4096) {
                launch_staged.template operator()<1, true, false, kGqaHeadDim>();
                return;
            }
            if constexpr (Geometry::QHeads == 6) {
                if (envelope.volta_long_attention && invocation.width == 5 &&
                    implementation_window <= 4096 && splits <= 128) {
                    const dim3 grid(Geometry::QHeads, kGqaHeadDim / 128, 5);
                    gqa_attention_tp4_long_verify_reduce_kernel<Masked, 5, true>
                        <<<grid, 128, 0, stream>>>(
                            static_cast<const __nv_bfloat16*>(partial_acc.data),
                            static_cast<const float*>(partial_m.data),
                            static_cast<const float*>(partial_l.data),
                            static_cast<const std::int32_t*>(pos.data),
                            Masked ? static_cast<const std::int32_t*>(invocation.valid_columns->data)
                                   : nullptr,
                            splits, static_cast<__nv_bfloat16*>(out.data), fused_gate);
                    return;
                }
            }
            if (fused_gate != nullptr) {
                if (implementation_window <= 4096) {
                    launch_staged.template operator()<1, true, false, kGqaHeadDim, true>();
                } else if (implementation_window > 65536 && invocation.width != 6) {
                    if constexpr (Geometry::QHeads == 6) {
                        const dim3 grid(Geometry::QHeads, kGqaHeadDim / 128, invocation.width);
                        const auto launch_long = [&]<int Tokens>() {
                            gqa_attention_tp4_long_verify_reduce_kernel<Masked, Tokens>
                                <<<grid, 128, 0, stream>>>(
                                    static_cast<const __nv_bfloat16*>(partial_acc.data),
                                    static_cast<const float*>(partial_m.data),
                                    static_cast<const float*>(partial_l.data),
                                    static_cast<const std::int32_t*>(pos.data),
                                    Masked ? static_cast<const std::int32_t*>(invocation.valid_columns->data)
                                           : nullptr,
                                    splits, static_cast<__nv_bfloat16*>(out.data), fused_gate);
                        };
                        if (invocation.width == 1) { launch_long.template operator()<1>(); }
                        else { launch_long.template operator()<5>(); }
                    } else {
                        launch_staged.template operator()<8, true, false, kDChunk, true>();
                    }
                } else if (implementation_window > 32768 &&
                           invocation.width != 1 && invocation.width != 6) {
                    launch_staged.template operator()<16, false, false, kDChunk, true>();
                } else {
                    launch_staged.template operator()<8, false, false, kDChunk, true>();
                }
                return;
            }
        }
        if constexpr (Int8 && Geometry::QHeads == 6 && MultiBatch) {
            if (partial_acc.dtype == DType::FP32) {
                if (invocation.batch_size >= 4 && invocation.width == 5 &&
                    envelope.volta_long_attention && implementation_window <= 16390) {
                    launch_staged.template operator()<8, true, true, kGqaHeadDim>();
                } else {
                    launch_staged.template operator()<8, true, true>();
                }
                return;
            }
        }
        if constexpr (Int8 && (Geometry::QHeads == 6 || Geometry::QHeads == 12)) {
            if (envelope.volta_long_attention && implementation_window > 65536 &&
                (MultiBatch || invocation.width != 6)) {
                launch_staged.template operator()<8, true>();
                return;
            }
        }
        if constexpr (Int8 && (Geometry::QHeads == 12 || Geometry::QHeads == 6)) {
            if (invocation.width == 5 && implementation_window > 32768) {
                // Stage twice as many split vectors without changing their summation order.
                launch_staged.template operator()<16>();
                return;
            }
        }
#endif
        launch_staged.template operator()<256 / kDChunk>();
    };
    const bool masked         = invocation.valid_columns != nullptr;
    const auto launch_profile = [&]<bool Int8, bool MultiBatch, bool Masked>() {
        if (invocation.column_begin == 0) {
            launch_reduce.template operator()<Int8, MultiBatch, Masked, false>();
        } else {
            launch_reduce.template operator()<Int8, MultiBatch, Masked, true>();
        }
    };
    const auto launch_for_dtype = [&]<bool Int8>() {
        if (invocation.batch_size == 1) {
            if (masked) {
                launch_profile.template operator()<Int8, false, true>();
            } else {
                launch_profile.template operator()<Int8, false, false>();
            }
        } else if (masked) {
            launch_profile.template operator()<Int8, true, true>();
        } else {
            launch_profile.template operator()<Int8, true, false>();
        }
    };
    if (cache.dtype == DType::I8) {
        launch_for_dtype.template operator()<true>();
    } else {
        launch_for_dtype.template operator()<false>();
    }
    CUDA_CHECK(cudaGetLastError());
}

void gqa_attention_small_t_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& pos, const Tensor& valid_columns,
                                  const Tensor& table_rows, float scale,
                                  PagedKVBatchLayerView cache, GqaExecutionEnvelope envelope,
                                  std::int32_t column_begin, std::int32_t width,
                                  Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
                                  Tensor& out, cudaStream_t stream, const Tensor* fused_gate,
                                  const Tensor* selected_column) {
    const GqaAppendInput input{static_cast<const __nv_bfloat16*>(k.data),
                               static_cast<const __nv_bfloat16*>(v.data)};
    const GqaSmallTInvocation invocation{
        .valid_columns = valid_columns.data == nullptr ? nullptr : &valid_columns,
        .table_rows    = &table_rows,
        .selected_column = selected_column,
        .full_width    = q.ne[2],
        .column_begin  = column_begin,
        .width         = width,
        .batch_size    = q.ne[3],
    };
    dispatch_gqa_geometry(q.ne[1], [&]<typename Geometry>() {
        gqa_attention_small_t_launch_for<Geometry>(q, input, pos, scale, cache, invocation,
                                                   envelope, partial_acc, partial_m, partial_l, out,
                                                   stream, fused_gate == nullptr ? nullptr
                                                       : static_cast<const __nv_bfloat16*>(fused_gate->data));
    });
}

void gqa_attention_cached_small_t_launch(const Tensor& q, const Tensor& pos, float scale,
                                         const PagedKVLayerView& cache,
                                         GqaExecutionEnvelope envelope, Tensor& partial_acc,
                                         Tensor& partial_m, Tensor& partial_l, Tensor& out,
                                         cudaStream_t stream) {
    const GqaCachedInput input{};
    const GqaSmallTInvocation invocation{
        .valid_columns = nullptr,
        .table_rows    = nullptr,
        .full_width    = q.ne[2],
        .column_begin  = 0,
        .width         = q.ne[2],
        .batch_size    = 1,
    };
    const PagedKVBatchLayerView batch_cache = single_row_batch_view(cache);
    dispatch_gqa_geometry(q.ne[1], [&]<typename Geometry>() {
        gqa_attention_small_t_launch_for<Geometry>(q, input, pos, scale, batch_cache, invocation,
                                                   envelope, partial_acc, partial_m, partial_l, out,
                                                   stream);
    });
}

void gqa_remap_positions_launch(const Tensor& positions, const Tensor& page_indices,
                                const Tensor& table_rows, Tensor& out, cudaStream_t stream) {
    const int count = positions.ne[0] * positions.ne[1];
    remap_positions_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(page_indices.data),
        static_cast<const std::int32_t*>(table_rows.data),
        static_cast<std::int32_t*>(out.data), count, positions.ne[0], page_indices.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
