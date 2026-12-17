function(ninfer_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party
    ${PROJECT_SOURCE_DIR}/third_party/utf8proc)
endfunction()

function(ninfer_cuda_archive target)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endfunction()

# Device/tensor/layout/graph primitives and the model-independent request runtime.
add_library(ninfer_core STATIC
  core/arena.cu
  core/device.cu
  core/dtype.cpp
  core/digest.cpp
  core/host_worker_pool.cpp
  core/gdn_replay_records.cpp
  core/cyclic_kv_cache.cpp
  core/paged_kv_cache.cpp
  core/linear_attention_state.cpp
  core/layout.cpp
  core/tensor.cpp
  core/decode_graph.cpp
  runtime/engine/admission_policy.cpp
  runtime/engine/kv_capacity.cpp
  runtime/engine/public_types.cpp
  runtime/engine/request_memory.cpp)
ninfer_internal_includes(ninfer_core)
ninfer_cuda_archive(ninfer_core)
target_link_libraries(ninfer_core PUBLIC CUDA::cudart CUDA::nvtx3 Threads::Threads)

# Generic .ninfer framing, binding, and direct final materialization.
add_library(ninfer_artifact STATIC
  artifact/reader.cpp
  artifact/storage_layouts.cpp
  artifact/binder.cpp
  artifact/materializer.cpp
  artifact/typed_binding.cpp)
ninfer_internal_includes(ninfer_artifact)
target_link_libraries(ninfer_artifact PUBLIC ninfer_core CUDA::cuda_driver)

# The warp-specialized SM120 kernel uses setmaxnreg to transfer registers from its
# producer warpgroup to its consumer warpgroups. Relocatable device code makes ptxas
# discard that contract, so this self-contained kernel is intentionally compiled in a
# non-RDC archive and called through a host launcher from ninfer_ops.
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "120a")
  add_library(ninfer_nvfp4_tma STATIC
    ops/linear/nvfp4/nvfp4_w4a4_tma.cu
    ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_w4a4_tma.cu)
  ninfer_internal_includes(ninfer_nvfp4_tma)
  set_target_properties(ninfer_nvfp4_tma PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
  target_compile_options(ninfer_nvfp4_tma PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  target_link_libraries(ninfer_nvfp4_tma PRIVATE ninfer_core CUDA::cudart CUDA::cuda_driver)
endif()

# Shared mathematical Ops. The list is intentionally explicit: adding a
# source is a build-boundary decision, not an accidental recursive-glob side effect.
add_library(ninfer_host_ops STATIC ops/host/vision.cpp)
ninfer_internal_includes(ninfer_host_ops)
target_link_libraries(ninfer_host_ops PUBLIC ninfer_core PRIVATE BLAS::BLAS)

add_library(ninfer_ops STATIC
  ops/linear/ggml_k/ggml_k.cu
  ops/common/allreduce.cu
  ops/common/argmax_packet.cu
  ops/common/device_collective4.cu
  ops/launcher/allreduce.cu
  ops/launcher/add_bias.cu
  ops/proposal_argmax/q4_sm70.cu
  ops/proposal_argmax/proposal_argmax.cpp
  ops/launcher/argmax.cu
  ops/launcher/cast.cu
  ops/launcher/causal_proposal.cu
  ops/launcher/causal_conv1d.cu
  ops/launcher/causal_conv1d_native.cu
  ops/launcher/dflash_conv.cu
  ops/launcher/causal_swa.cu
  ops/launcher/dflash2_state.cu
  ops/launcher/dflash_selector.cu
  ops/launcher/embed_gather.cu
  ops/launcher/gdn_gating.cu
  ops/launcher/gelu.cu
  ops/launcher/bidirectional_gqa_attention.cu
  ops/launcher/swa.cu
  ops/launcher/gqa_attention_decode.cu
  ops/launcher/gqa_attention_selected.cu
  ops/launcher/gqa_attention_dense_head_local.cu
  ops/launcher/gqa_attention_qpn_volta.cu
  ops/launcher/gqa_attention_prefill.cu
  ops/launcher/kv_cache_append_prefix.cu
  ops/launcher/kv_retrieval.cu
  ops/launcher/l2norm.cu
  ops/launcher/layer_norm.cu
  ops/launcher/mtp_pack.cu
  ops/launcher/mtp_draft_input.cu
  ops/launcher/mtp_hidden_fc_residual.cu
  ops/launcher/mtp_round.cu
  ops/launcher/speculative_round.cu
  ops/launcher/position.cu
  ops/launcher/ngram_hash.cu
  ops/launcher/lexical_features.cu
  ops/launcher/grouped_sparse_index.cu
  ops/launcher/grouped_key_cache.cu
  ops/launcher/gated_residual.cu
  ops/launcher/gated_residual_w16.cu
  ops/launcher/gated_residual_w16_tp2.cu
  ops/launcher/prepare_ragged_prefix.cu
  ops/launcher/prepare_masked_block.cu
  ops/launcher/residual_add.cu
  ops/launcher/residual_projection.cu
  ops/launcher/rmsnorm.cu
  ops/launcher/rope.cu
  ops/launcher/sampling.cu
  ops/launcher/scalar.cu
  ops/launcher/scatter.cu
  ops/launcher/sigmoid_gate_mul.cu
  ops/launcher/silu_and_mul.cu
  ops/launcher/vision_attention.cu
  ops/launcher/vision_pos_embed.cu
  # Gated DeltaNet Linear Attention core.
  ops/linear_attention/gated_delta_net/gated_delta_net.cpp
  ops/linear_attention/gated_delta_net/replay.cpp
  ops/linear_attention/gated_delta_net/recurrent.cu
  ops/linear_attention/gated_delta_net/prefill_native.cu
  ops/linear_attention/gated_delta_net/chunked/launch.cu
  ops/linear_attention/gated_delta_net/chunked/prepare_wy_wu.cu
  ops/linear_attention/gated_delta_net/chunked/state_passing.cu
  ops/linear_attention/gated_delta_net/chunked/output.cu
  ops/attn_input_proj/bf16/bf16_attn_input_decode.cu
  ops/attn_input_proj/bf16/bf16_attn_input_gemm_mma.cu
  ops/attn_input_proj/bf16/bf16_attn_input_small_t.cu
  ops/attn_input_proj/bf16/bf16_attn_input_plan.cpp
  ops/attn_input_proj/fp8/fp8_attn_input_decode.cu
  ops/attn_input_proj/fp8/fp8_attn_input_small_t.cu
  ops/attn_input_proj/fp8/fp8_attn_input_a8.cu
  ops/attn_input_proj/fp8/fp8_attn_input_plan.cpp
  ops/attn_input_proj/nvfp4/nvfp4_attn_input_decode.cu
  ops/attn_input_proj/nvfp4/nvfp4_attn_input_small_t.cu
  ops/attn_input_proj/nvfp4/nvfp4_attn_input_w4a4.cu
  ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.cpp
  ops/attn_input_proj/q4_q5/q4_q5_attn_input_gemm_mma.cu
  ops/attn_input_proj/q4_q5/q4_q5_attn_input_small_t.cu
  ops/attn_input_proj/q4_q5/q4_q5_attn_input_plan.cpp
  ops/attn_input_proj/w8/w8_attn_input_decode.cu
  ops/attn_input_proj/w8/w8_attn_input_gemm_mma.cu
  ops/attn_input_proj/w8/w8_attn_input_gemm_simt.cu
  ops/attn_input_proj/w8/w8_attn_input_gemm_splitk.cu
  ops/attn_input_proj/w8/w8_attn_input_plan.cpp
  ops/gdn_input_proj/fp8/fp8_gdn_input_decode.cu
  ops/gdn_input_proj/fp8/fp8_gdn_input_small_t.cu
  ops/gdn_input_proj/fp8/fp8_gdn_input_a8.cu
  ops/gdn_input_proj/fp8/fp8_gdn_input_plan.cpp
  ops/gdn_input_proj/fp8/fp8_gdn_conv_fused.cu
  ops/gdn_input_proj/fp8/fp8_gdn_conv_plan.cpp
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_decode.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_small_t.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_w4a4.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.cpp
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_decode.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_small_t.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_post.cu
  ops/gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_plan.cpp
  ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_gemm_mma.cu
  ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_independent.cu
  ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_conv_snapshot.cu
  ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_plan.cpp
  ops/gdn_input_proj/gdn_projected_conv.cu
  ops/attn_input_proj/bf16/volta_bf16_qsa.cu
  ops/gdn_input_proj/bf16_native.cu
  ops/gdn_input_proj/w8/w8_gdn_input_decode.cu
  ops/gdn_input_proj/w8/w8_gdn_input_gemm_mma.cu
  ops/gdn_input_proj/w8/w8_gdn_input_gemm_splitk.cu
  ops/gdn_input_proj/w8/w8_gdn_input_plan.cpp
  ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_kernels.cu
  ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_plan.cpp
  ops/linear/bf16/bf16_gemv.cu
  ops/linear/bf16/bf16_gemm_mma.cu
  ops/linear/bf16/bf16_small_t.cu
  ops/linear/bf16/bf16_dispatch.cpp
  ops/linear/bf16/indexed_linear.cu
  ops/linear/fp8/fp8_format.cpp
  ops/linear/fp8/fp8_gemv.cu
  ops/linear/fp8/fp8_block.cu
  ops/linear/fp8/fp8_small_t.cu
  ops/linear/fp8/fp8_a16_mma.cu
  ops/linear/fp8/fp8_a8.cu
  ops/linear/fp8/fp8_dispatch.cpp
  ops/linear/nvfp4/nvfp4_format.cpp
  ops/linear/nvfp4/nvfp4_gemv.cu
  ops/linear/nvfp4/nvfp4_small_t.cu
  ops/linear/nvfp4/nvfp4_w4a4.cu
  ops/linear/nvfp4/nvfp4_dispatch.cpp
  ops/linear/q4/q4_small_t_mma.cu
  ops/linear/q4/q4_rowsplit_gemm_mma.cu
  ops/linear/q4/q4_rowsplit_gemm_simt.cu
  ops/linear/q4/q4_rowsplit_gemv.cu
  ops/linear/q4/q4_dispatch.cpp
  ops/linear/q5/q5_dispatch.cpp
  ops/linear/q5/q5_rowsplit_gemm_mma.cu
  ops/linear/q5/q5_rowsplit_gemm_simt.cu
  ops/linear/q5/q5_rowsplit_gemv.cu
  ops/linear_add/bf16/bf16_linear_add_decode.cu
  ops/linear_add/bf16/bf16_linear_add_gemm_mma.cu
  ops/linear_add/bf16/bf16_linear_add_small_t.cu
  ops/linear_add/bf16/bf16_linear_add_plan.cpp
  ops/linear_add/nvfp4/nvfp4_linear_add_decode.cu
  ops/linear_add/nvfp4/nvfp4_linear_add_small_t.cu
  ops/linear_add/nvfp4/nvfp4_linear_add_w4a4.cu
  ops/linear_add/nvfp4/nvfp4_linear_add_plan.cpp
  ops/linear_add/fp8/fp8_linear_add_decode.cu
  ops/linear_add/fp8/fp8_linear_add_small_t.cu
  ops/linear_add/fp8/fp8_linear_add_a8.cu
  ops/linear_add/fp8/fp8_linear_add_plan.cpp
  ops/linear_add/q5/q5_linear_add_gemm_mma.cu
  ops/linear_add/q5/q5_linear_add_gemm_simt.cu
  ops/linear_add/q5/q5_linear_add_gemv.cu
  ops/linear_add/q5/q5_linear_add_plan.cpp
  ops/linear_add/w8/w8_linear_add_gemm_mma.cu
  ops/linear_add/w8/w8_linear_add_gemm_simt.cu
  ops/linear_add/w8/w8_linear_add_gemm_splitk.cu
  ops/linear_add/w8/w8_linear_add_plan.cpp
  ops/linear_swiglu/q4/q4_linear_swiglu_gemm_mma.cu
  ops/linear_swiglu/q4/q4_linear_swiglu_gemv.cu
  ops/linear_swiglu/q4/q4_linear_swiglu_plan.cpp
  ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_decode.cu
  ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_small_t.cu
  ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_w4a4.cu
  ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_plan.cpp
  ops/linear_swiglu/fp8/fp8_linear_swiglu_decode.cu
  ops/linear_swiglu/fp8/fp8_linear_swiglu_small_t.cu
  ops/linear_swiglu/fp8/fp8_linear_swiglu_a8.cu
  ops/linear_swiglu/fp8/fp8_linear_swiglu_plan.cpp
  ops/linear_swiglu/w8/w8_linear_swiglu_decode.cu
  ops/linear_swiglu/w8/w8_linear_swiglu_gemm_mma.cu
  ops/linear_swiglu/w8/w8_linear_swiglu_gemm_splitk.cu
  ops/linear_swiglu/w8/w8_linear_swiglu_plan.cpp
  ops/linear/q6/q6_dispatch.cpp
  ops/linear/q6/q6_rowsplit_gemm_mma.cu
  ops/linear/q6/q6_rowsplit_gemm_simt.cu
  ops/linear/w8/w8_rowsplit_gemm_mma.cu
  ops/linear/w8/w8_rowsplit_gemm_simt.cu
  ops/linear/w8/w8_rowsplit_gemm_decode.cu
  ops/linear/w8/w8_small_t.cu
  ops/linear/w8/w8_rowsplit_gemm_splitk.cu
  ops/linear/w8/w8_dispatch.cpp
  ops/linear/w8/volta_w8_head.cu
  ops/linear/w8/volta_w8_linear.cu
  ops/linear/w8/volta_w8_qsa.cu
  ops/gdn_input_proj/volta_w8_native.cu
  ops/linear_pair/w8/w8_pair_decode.cu
  ops/linear_pair/w8/w8_pair_gemm_concat.cu
  ops/linear_pair/w8/w8_pair_gemm_mma.cu
  ops/linear_pair/w8/w8_pair_gemm_splitk.cu
  ops/linear_pair/w8/w8_pair_plan.cpp
  ops/sparse_moe/decode/sparse_moe_decode_kernels.cu
  ops/sparse_moe/decode/sparse_moe_decode_plan.cpp
  ops/sparse_moe/prefill/sparse_moe_prefill_kernels.cu
  ops/sparse_moe/prefill/sparse_moe_prefill_plan.cpp
  ops/sparse_moe/small_t/sparse_moe_small_t_kernels.cu
  ops/sparse_moe/small_t/sparse_moe_small_t_plan.cpp
  ops/linear/linear.cpp
  ops/wrapper/add_bias.cpp
  ops/wrapper/argmax.cpp
  ops/wrapper/cast.cpp
  ops/wrapper/causal_conv1d_silu.cpp
  ops/wrapper/dflash_conv.cpp
  ops/wrapper/dflash2_linear.cpp
  ops/wrapper/dflash_selector.cpp
  ops/wrapper/embedding.cpp
  ops/wrapper/gdn_gating.cpp
  ops/wrapper/gdn_gating_proj.cpp
  ops/wrapper/gdn_input_proj.cpp
  ops/wrapper/gelu.cpp
  ops/wrapper/bidirectional_gqa_attention.cpp
  ops/wrapper/swa.cpp
  ops/wrapper/gqa_attention.cpp
  ops/wrapper/kv_cache_append_prefix.cpp
  ops/wrapper/attn_input_proj.cpp
  ops/wrapper/l2norm.cpp
  ops/wrapper/layer_norm.cpp
  ops/wrapper/linear_add.cpp
  ops/wrapper/linear_pair.cpp
  ops/wrapper/linear_swiglu.cpp
  ops/wrapper/mtp_pack.cpp
  ops/wrapper/mtp_round.cpp
  ops/wrapper/speculative_round.cpp
  ops/wrapper/position.cpp
  ops/wrapper/prepare_ragged_prefix.cpp
  ops/wrapper/prepare_masked_block.cpp
  ops/wrapper/residual_add.cpp
  ops/wrapper/rmsnorm.cpp
  ops/wrapper/rope.cpp
  ops/wrapper/sampling.cpp
  ops/wrapper/scalar.cpp
  ops/wrapper/scatter.cpp
  ops/wrapper/sigmoid_mul.cpp
  ops/wrapper/silu_mul.cpp
  ops/wrapper/sparse_moe.cpp
  ops/sparse_moe/nvfp4.cu
  ops/wrapper/vision_attention.cpp
  ops/wrapper/vision_pos_embed.cpp)
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
  target_sources(ninfer_ops PRIVATE
    ops/linear/ggml_k/ggml_k_cutlass_sm70.cu
    ops/linear/bf16/bf16_cutlass_sm70.cu
    ops/linear/bf16/bf16_head_bound_sm70.cu
    ops/linear/bf16/bf16_small_exact_sm70.cu
    ops/linear/bf16/bf16_prefill_sm70.cu
    ops/linear/bf16/bf16_dflash_sm70.cu
    ops/linear/fp8/fp8_dflash_sm70.cu
    ops/linear/bf16/bf16_fp16_sm70.cu
    ops/linear/bf16/bf16_volta_qpn.cu
    ops/attn_input_proj/bf16/bf16_attn_input_cutlass_sm70.cu
    ops/linear_add/bf16/bf16_linear_add_volta.cu
    ops/attn_input_proj/fp8/fp8_attn_input_volta_qpn.cu
    ops/attn_input_proj/nvfp4/nvfp4_attn_input_sm70.cu
    ops/attn_input_proj/volta_tp4.cu
    ops/attn_input_proj/fp8/fp8_attn_input_cutlass_sm70.cu
    ops/attn_input_proj/q4_q5/q4_q5_attn_input_cutlass_sm70.cu
    ops/gdn_input_proj/fp8/fp8_gdn_input_volta_qpn.cu
    ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_sm70.cu
    ops/gdn_input_proj/fp8/fp8_gdn_input_cutlass_sm70.cu
    ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_cutlass_sm70.cu
    ops/gdn_input_proj/w8/w8_gdn_input_cutlass_sm70.cu
    ops/linear/fp8/fp8_volta_qpn_gemm.cu
    ops/linear/fp8/fp8_cutlass_sm70.cu
    ops/linear/fp8/fp8_prepack_sm70.cu
    ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cu
    ops/linear/nvfp4/nvfp4_volta_batch.cu
    ops/linear/nvfp4/nvfp4_volta_mma_gemm.cu
    ops/linear/nvfp4/nvfp4_cutlass_sm70.cu
    ops/linear/nvfp4/nvfp4_prepack_sm70.cu
    ops/linear/q4/q4_volta_mma_gemm.cu
    ops/linear/q4/q4_volta_qpn_gemm.cu
    ops/linear/q5/q5_volta_mma_gemm.cu
    ops/linear/w8/w8_volta_mma_gemm.cu
    ops/linear/w8/w8_volta_qpn_gemm.cu
    ops/linear/w8/w8_prepack_sm70.cu
    ops/linear_add/q5/q5_linear_add_cutlass_sm70.cu
    ops/linear_swiglu/q4/q4_linear_swiglu_cutlass_sm70.cu
    ops/linear_swiglu/fp8/fp8_linear_swiglu_volta_qpn.cu
    ops/linear_swiglu/fp8/fp8_linear_swiglu_qpn_split.cu
    ops/linear_swiglu/swiglu_fp32.cu
    ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_volta_qpn.cu
    ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_qpn_split.cu
    ops/launcher/gqa_attention_volta_flash.cu
    ops/launcher/gqa_attention_volta_splitd.cu
    ops/launcher/vision_attention_volta_flash.cu)
  target_link_libraries(ninfer_ops PRIVATE nvidia::cutlass::cutlass)
  target_compile_options(ninfer_ops PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
  set_source_files_properties(
    ops/launcher/gqa_attention_volta_flash.cu
    ops/launcher/vision_attention_volta_flash.cu
    TARGET_DIRECTORY ninfer_ops
    PROPERTIES
      INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}/third_party/llama_cpp_fattn"
      COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;-diag-suppress=940>")
endif()
if(CMAKE_CUDA_ARCHITECTURES MATCHES "^(70|86|89)$")
  get_target_property(ninfer_ops_sources ninfer_ops SOURCES)
  # NVFP4 W4A4 uses mma.sync...kind::mxf4nvf4.block_scale; FP8 A8 uses
  # mma.sync...kind::f8f6f4. Both qualifiers are Blackwell-only, and sm_86 has no FP8 or FP4
  # tensor-core path to fall back to, so the owning translation units cannot be compiled here.
  # The A16 dequantizing routes for both formats are kept and remain fully functional.
  list(FILTER ninfer_ops_sources EXCLUDE REGEX "nvfp4/.+_w4a4\\.cu$")
  list(FILTER ninfer_ops_sources EXCLUDE REGEX "fp8/.+_a8\\.cu$")
  list(FILTER ninfer_ops_sources EXCLUDE REGEX "causal_cache/(prompt|small_t)_fp8\\.cu$")
  set_property(TARGET ninfer_ops PROPERTY SOURCES ${ninfer_ops_sources})
  target_sources(ninfer_ops PRIVATE ops/nvfp4_sm86_stubs.cpp ops/fp8_sm86_stubs.cpp)
  if(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
    target_compile_definitions(ninfer_ops PUBLIC NINFER_SM8X_COMPAT=1)
  endif()
endif()
ninfer_internal_includes(ninfer_ops)
ninfer_cuda_archive(ninfer_ops)
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
  # These native Ops have no cross-translation-unit device calls. Compile
  # their complete CUDA units together with their device helpers, avoiding
  # the register/scheduling constraints of relocatable device code.
  set(ninfer_sm70_native_sources
    ops/linear/bf16/bf16_head_bound_sm70.cu
    ops/linear/bf16/bf16_fp16_sm70.cu
    ops/attn_input_proj/bf16/volta_bf16_qsa.cu
    ops/gdn_input_proj/bf16_native.cu
    ops/gdn_input_proj/volta_w8_native.cu
    ops/launcher/gqa_attention_selected.cu
    ops/sparse_moe/nvfp4.cu
    ops/launcher/gated_residual.cu
    ops/launcher/gated_residual_w16.cu
    ops/launcher/gated_residual_w16_tp2.cu
    ops/linear_attention/gated_delta_net/recurrent.cu)
  get_target_property(ninfer_ops_sources ninfer_ops SOURCES)
  list(REMOVE_ITEM ninfer_ops_sources ${ninfer_sm70_native_sources})
  set_property(TARGET ninfer_ops PROPERTY SOURCES ${ninfer_ops_sources})
  add_library(ninfer_ops_sm70_native OBJECT ${ninfer_sm70_native_sources})
  ninfer_internal_includes(ninfer_ops_sm70_native)
  set_target_properties(ninfer_ops_sm70_native PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
  target_compile_options(ninfer_ops_sm70_native PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;--expt-relaxed-constexpr>)
  target_link_libraries(ninfer_ops_sm70_native PRIVATE ninfer_core)
  target_sources(ninfer_ops PRIVATE $<TARGET_OBJECTS:ninfer_ops_sm70_native>)
endif()
target_link_libraries(ninfer_ops PUBLIC ninfer_core)
target_link_libraries(ninfer_ops PRIVATE ninfer_host_ops)
target_link_libraries(ninfer_ops PRIVATE ${CMAKE_DL_LIBS})
if(TARGET ninfer_nvfp4_tma)
  target_link_libraries(ninfer_ops PRIVATE ninfer_nvfp4_tma)
endif()

# Product-independent text and media mechanisms.
add_library(ninfer_text STATIC
  text/qwen_bpe.cpp
  text/tiktoken_bpe.cpp
  text/utf8_stream.cpp
  text/unicode.cpp
  ${PROJECT_SOURCE_DIR}/third_party/utf8proc/utf8proc.c)
ninfer_internal_includes(ninfer_text)
target_link_libraries(ninfer_text PRIVATE ninfer_core)

add_library(ninfer_media_decode STATIC
  media/decode/decode.cpp
  media/decode/vision_patches.cpp)
ninfer_internal_includes(ninfer_media_decode)
target_link_libraries(ninfer_media_decode PRIVATE PkgConfig::FFMPEG)

if(NINFER_BUILD_MEDIA_ACQUIRE)
  # Product-only path/data/HTTP acquisition. No target package links this library.
  add_library(ninfer_media_acquire STATIC
    product/media_acquire/acquire.cpp)
  ninfer_internal_includes(ninfer_media_acquire)
  target_link_libraries(ninfer_media_acquire PRIVATE PkgConfig::LIBCURL)
endif()

if(NINFER_BUILD_PROMPT_INPUT)
  # Owning command-line message input shared by product entry points and target diagnostics.
  add_library(ninfer_product_prompt_input STATIC
    product/prompt_input/prompt_input.cpp)
  ninfer_internal_includes(ninfer_product_prompt_input)
  target_link_libraries(ninfer_product_prompt_input PRIVATE ninfer_media_acquire)
endif()

if(NINFER_BUILD_APPS OR BUILD_TESTING)
  add_library(ninfer_product_load_progress STATIC
    product/load_progress/load_progress.cpp)
  ninfer_internal_includes(ninfer_product_load_progress)
endif()

# One cold closed registry plus the opaque public product Engine. Family and exact-target
# directories contribute their sources directly to this single compile owner below.
add_library(ninfer_engine STATIC
  targets/registry.cpp
  targets/qwen4_35b_a3b/impl/model.cpp
  targets/qwen4_35b_a3b/impl/model_view.cpp
  targets/qwen4_35b_a3b/impl/vision.cpp
  targets/qwen4_35b_a3b/impl/host_vision.cpp
  targets/qwen4_35b_a3b/impl/protocol.cpp
  targets/qwen4_35b_a3b/impl/frontend.cpp
  targets/qwen4_35b_a3b/impl/program.cpp
  targets/qwen4_35b_a3b/impl/dflash.cpp
  targets/qwen4_35b_a3b/package.cpp
  targets/qwen4_35b_a3b/impl/text_decoder.cpp
  runtime/contract/sampling.cpp
  runtime/engine/engine.cpp)
ninfer_internal_includes(ninfer_engine)
target_include_directories(ninfer_engine PUBLIC ${PROJECT_SOURCE_DIR}/include)

add_subdirectory(targets/qwen3_6)
add_subdirectory(targets/qwen3_6_27b)
add_subdirectory(targets/qwen3_6_35b_a3b)

target_link_libraries(ninfer_engine
  PRIVATE
    ninfer_artifact
    ninfer_core
    ninfer_ops
    ninfer_text
    ninfer_media_decode)
add_library(ninfer::engine ALIAS ninfer_engine)

if(NINFER_BUILD_SERVE)
  # HTTP protocol/product adapter. No serving header is part of the public API.
  add_library(ninfer_serve STATIC
    serve/openai_schema.cpp
    serve/responses_schema.cpp
    serve/anthropic_schema.cpp
    serve/response_store.cpp
    serve/tool_call_parser.cpp
    serve/translate.cpp
    serve/console_log.cpp
    serve/generation_service.cpp
    serve/external_vision.cpp
    serve/request_log.cpp
    serve/http_server.cpp
    serve/responses_http.cpp
    serve/serve_options.cpp)
  ninfer_internal_includes(ninfer_serve)
  target_include_directories(ninfer_serve PRIVATE
    ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
  target_link_libraries(ninfer_serve
    PUBLIC ninfer_engine Threads::Threads
    PRIVATE ninfer_media_acquire PkgConfig::LIBCURL CUDA::cudart)
endif()
