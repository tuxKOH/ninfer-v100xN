#include "ops/launcher/gqa_attention_qpn_volta.h"

#ifdef NINFER_VOLTA_BUILD
#include "core/device.h"
#include "ops/kernel/gqa_attention_decode_i8_qpn_verify_volta.cuh"
#include "ops/kernel/gqa_attention_decode_i8_qpn_verify5_volta.cuh"
#include "ops/kernel/gqa_attention_decode_i8_qpn_volta.cuh"
#include "ops/launcher/kernel_attr_once.h"

namespace ninfer::ops::detail {

void gqa_attention_single_qpn_volta_launch(
    const Tensor& q, const __nv_bfloat16* new_k, const __nv_bfloat16* new_v,
    const Tensor& positions, float scale, PagedKVBatchLayerView cache,
    const GqaSmallTInvocation& invocation, std::int32_t logical_capacity,
    bool long_profile, std::int32_t splits, Tensor& partial_acc, Tensor& partial_m,
    Tensor& partial_l, cudaStream_t stream) {
    const auto launch = [&]<typename Geometry, bool MultiBatch, bool Masked, typename CacheInput>(CacheInput input) {
        const auto profile = [&]<bool LongProfile>() {
            gqa_attention_single_qpn_volta_partial_i8_kernel<Geometry, MultiBatch, Masked, CacheInput, LongProfile>
                <<<dim3(Geometry::KVHeads, splits, invocation.batch_size), 256, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data), input,
                    static_cast<const std::int32_t*>(positions.data),
                    static_cast<std::int8_t*>(cache.k_pages.data),
                    static_cast<std::int8_t*>(cache.v_pages.data),
                    static_cast<half*>(cache.k_scale_pages.data),
                    static_cast<half*>(cache.v_scale_pages.data),
                    static_cast<const std::int32_t*>(cache.block_tables.data),
                    invocation.valid_columns == nullptr ? nullptr
                        : static_cast<const std::int32_t*>(invocation.valid_columns->data),
                    invocation.table_rows == nullptr ? nullptr
                        : static_cast<const std::int32_t*>(invocation.table_rows->data),
                    cache.block_tables.ne[0], invocation.full_width, invocation.column_begin,
                    logical_capacity, scale, static_cast<__nv_bfloat16*>(partial_acc.data),
                    static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data));
        };
        if (long_profile) { profile.template operator()<true>(); }
        else { profile.template operator()<false>(); }
        CUDA_CHECK(cudaGetLastError());
    };
    const auto dispatch_geometry = [&]<typename Geometry, typename CacheInput>(CacheInput input) {
        if (invocation.batch_size == 1) {
            if (invocation.valid_columns != nullptr) {
                launch.template operator()<Geometry, false, true>(input);
            } else {
                launch.template operator()<Geometry, false, false>(input);
            }
        } else if (invocation.valid_columns != nullptr) {
            launch.template operator()<Geometry, true, true>(input);
        } else {
            launch.template operator()<Geometry, true, false>(input);
        }
    };
    const auto dispatch = [&]<typename CacheInput>(CacheInput input) {
        if (q.ne[1] == Gqa27Tp4Geometry::QHeads) {
            dispatch_geometry.template operator()<Gqa27Tp4Geometry>(input);
        } else {
            dispatch_geometry.template operator()<Gqa27Tp2Geometry>(input);
        }
    };
    if (new_k != nullptr) { dispatch(GqaAppendInput{new_k, new_v}); }
    else { dispatch(GqaCachedInput{}); }
}

void gqa_attention_verify_qpn_volta_launch(
    const Tensor& q, const __nv_bfloat16* new_k, const __nv_bfloat16* new_v,
    const Tensor& positions, float scale, PagedKVBatchLayerView cache,
    const GqaSmallTInvocation& invocation, std::int32_t logical_capacity,
    std::int32_t splits, Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
    cudaStream_t stream) {
    const auto launch = [&]<typename Geometry, bool MultiBatch, bool Masked, typename CacheInput>(CacheInput input) {
        const auto issue = [&]<class Partial>(auto kernel, Partial* partial, int dynamic_bytes, auto... selector) {
            if (dynamic_bytes != 0) {
                ensure_func_attr_per_device(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             dynamic_bytes);
            }
            kernel<<<dim3(Geometry::KVHeads, splits, invocation.batch_size),
                       256, dynamic_bytes, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data), input,
                static_cast<const std::int32_t*>(positions.data),
                static_cast<std::int8_t*>(cache.k_pages.data),
                static_cast<std::int8_t*>(cache.v_pages.data),
                static_cast<half*>(cache.k_scale_pages.data),
                static_cast<half*>(cache.v_scale_pages.data),
                static_cast<const std::int32_t*>(cache.block_tables.data),
                invocation.valid_columns == nullptr ? nullptr
                    : static_cast<const std::int32_t*>(invocation.valid_columns->data),
                invocation.table_rows == nullptr ? nullptr
                    : static_cast<const std::int32_t*>(invocation.table_rows->data),
                cache.block_tables.ne[0], invocation.full_width, invocation.column_begin,
                    logical_capacity, scale, partial,
                static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data), selector...);
        };
        auto* partial = static_cast<__nv_bfloat16*>(partial_acc.data);
        if (invocation.width == 5) {
            if constexpr ((Geometry::QHeads == 6 || Geometry::QHeads == 12) && !MultiBatch) {
                if constexpr (Masked && CacheInput::writes_cache) {
                    if (invocation.selected_column != nullptr) {
                        issue(gqa_attention_verify5_qpn_volta_partial_i8_kernel<
                                  Geometry, false, true, CacheInput, false, false, true, true>,
                              partial, 0,
                              static_cast<const std::int32_t*>(invocation.selected_column->data));
                        CUDA_CHECK(cudaGetLastError());
                        return;
                    }
                }
                if (logical_capacity > 65536) {
                    issue(gqa_attention_verify5_qpn_volta_partial_i8_kernel<
                              Geometry, false, Masked, CacheInput, false, false, true>, partial, 0, nullptr);
                    CUDA_CHECK(cudaGetLastError());
                    return;
                }
                if (logical_capacity <= 16390) {
                    if (logical_capacity <= 4096 && splits <= 128 &&
                        invocation.column_begin == 0) {
                        issue(gqa_attention_verify5_qpn_volta_partial_i8_kernel<
                                  Geometry, false, Masked, CacheInput, false, true, false,
                                  false, true, 5, true>, partial, 0, nullptr);
                        CUDA_CHECK(cudaGetLastError());
                        return;
                    }
                    issue(gqa_attention_verify5_qpn_volta_partial_i8_kernel<
                              Geometry, false, Masked, CacheInput, false, true, false, false, true>,
                          partial, 0, nullptr);
                    CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
            if constexpr (Geometry::QHeads == 6 && MultiBatch) {
                if (partial_acc.dtype == DType::FP32) {
                    issue(gqa_attention_verify5_qpn_volta_partial_i8_kernel<
                              Geometry, MultiBatch, Masked, CacheInput, true>,
                          static_cast<float*>(partial_acc.data), 0, nullptr);
                    CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
            issue(gqa_attention_verify5_qpn_volta_partial_i8_kernel<Geometry, MultiBatch, Masked, CacheInput>, partial, 0, nullptr);
        } else if (invocation.width == 6) {
            if constexpr ((Geometry::QHeads == 6 || Geometry::QHeads == 12) && !MultiBatch) {
                if (logical_capacity <= 16390) {
                    issue(gqa_attention_verify5_qpn_volta_partial_i8_kernel<
                              Geometry, false, Masked, CacheInput, false, true, false, false, true, 6>,
                          partial, 0, nullptr);
                    CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
            issue(gqa_attention_verify_qpn_volta_partial_i8_kernel<Geometry, MultiBatch, Masked, CacheInput>,
                  partial, kGqaVerifyQpnDynamicBytes<Geometry, 6>);
        } else if (invocation.width == 7) {
            issue(gqa_attention_verify_qpn_volta_partial_i8_kernel<Geometry, MultiBatch, Masked, CacheInput, 7>,
                  partial, kGqaVerifyQpnDynamicBytes<Geometry, 7>);
        } else if (invocation.width == 8) {
            issue(gqa_attention_verify_qpn_volta_partial_i8_kernel<Geometry, MultiBatch, Masked, CacheInput, 8>,
                  partial, kGqaVerifyQpnDynamicBytes<Geometry, 8>);
        } else {
            throw std::invalid_argument("unsupported QPN verifier width");
        }
        CUDA_CHECK(cudaGetLastError());
    };
    const auto dispatch_geometry = [&]<typename Geometry, typename CacheInput>(CacheInput input) {
        if (invocation.batch_size == 1) {
            if (invocation.valid_columns != nullptr) {
                launch.template operator()<Geometry, false, true>(input);
            } else {
                launch.template operator()<Geometry, false, false>(input);
            }
        } else if (invocation.valid_columns != nullptr) {
            launch.template operator()<Geometry, true, true>(input);
        } else {
            launch.template operator()<Geometry, true, false>(input);
        }
    };
    const auto dispatch = [&]<typename CacheInput>(CacheInput input) {
        if (q.ne[1] == Gqa27Tp4Geometry::QHeads) {
            dispatch_geometry.template operator()<Gqa27Tp4Geometry>(input);
        } else {
            dispatch_geometry.template operator()<Gqa27Tp2Geometry>(input);
        }
    };
    if (new_k != nullptr) {
        dispatch(GqaAppendInput{new_k, new_v});
    } else {
        dispatch(GqaCachedInput{});
    }
}

} // namespace ninfer::ops::detail
#endif
