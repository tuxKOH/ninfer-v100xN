#pragma once

#include "targets/qwen3_6_35b_a3b/impl/config.h"
#include "targets/qwen3_6_35b_a3b/impl/load/bindings.h"
#include "ninfer/ops/allreduce.h" // ExecutionContext, ops::PeerEvents (tp2 leaf signatures)
#include <ninfer/targets/qwen3_6/runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::ops { struct AttnInputNormHandoff; struct GdnInputNormHandoff; }

namespace ninfer::targets::qwen3_6_35b_a3b::detail {

using GraphExecutionProfile = qwen3_6::GraphExecutionProfile;

struct Variant {
    using WeightsProfile                 = detail::WeightsProfile;
    using TextConfig                     = detail::TextConfig;
    using VisionConfig                   = detail::VisionConfig;
    using DFlashConfig                   = detail::DFlashConfig;
    using ModelView                      = detail::RuntimeModelView;
    using FullAttentionProjectionWeights = detail::AttentionProjectionPayload;
    using GdnProjectionWeights           = detail::GdnProjectionPayload;
    using PostMixerWeights               = detail::SparseMoePayload;
    using MtpAttentionProjectionWeights  = detail::AttentionProjectionPayload;
    using MtpPostMixerWeights            = detail::SparseMoePayload;
    using VisionWeights                  = qwen3_6::VisionWeights;
    using GraphExecutionProfile          = detail::GraphExecutionProfile;

    static constexpr float attention_scale                     = kAttentionScale;
    static constexpr float gdn_scale                           = kGdnScale;
    static constexpr std::uint32_t prefill_chunk_alignment     = kPrefillChunkAlignment;
    static constexpr std::uint32_t maximum_mtp_draft_tokens    = kMaximumMtpDraftTokens;
    static constexpr std::uint32_t maximum_dflash_draft_tokens = kMaximumDFlashDraftTokens;
    static constexpr std::uint32_t maximum_context             = kNativeContext;
    // 35B-A3B has no YaRN rope domain. Its full attention is head_dim 128 with a full
    // 128-dim rotary span, its DFlash path carries a second 64-entry table, and its published
    // config has no RoPE-scaling block at all (docs/maintainer/qwen3.6-35b-a3b-model.md). Option
    // validation rejects `--rope yarn` for this variant rather than silently ignoring it.
    static constexpr bool supports_yarn_rope                   = false;
    static constexpr bool supports_dflash                      = DFlashConfig::supported;
    static constexpr std::int32_t draft_head_rows              = 131072;

    // --- tp == 2 split leaves ------------------------------------------------------------------
    //
    // 35B-A3B has no tensor-parallel path: its MoE post-mixer, its 32-value-head GDN geometry and
    // its expert routing were never split or parity-tested. These declarations exist because the
    // shared family runtime (targets/qwen3_6/impl/runtime) is compiled once per variant and names
    // them; every one throws, and no caller can reach them because both the Engine and the target
    // option validation reject tp > 1 for this variant first.
    static void attention_projection(std::span<const Tensor> hidden,
                                     std::span<const FullAttentionProjectionWeights* const> w,
                                     std::span<const Tensor> query,
                                     std::span<const Tensor> gate,
                                     std::span<const Tensor> key,
                                     std::span<const Tensor> value, qwen3_6::TextPhase phase,
                                     std::span<WorkspaceArena* const> workspace,
                                     const ExecutionContext& ec,
                                     const ops::AttnInputNormHandoff* norm_handoff = nullptr);
    static void attention_output_projection(std::span<const Tensor> attention,
                                            std::span<const Weight> weight,
                                            std::span<const Tensor> residual,
                                            std::span<const Tensor> staging,
                                            qwen3_6::TextPhase phase,
                                            std::span<WorkspaceArena* const> workspace,
                                            const ExecutionContext& ec, const ops::PeerEvents& ev,
                                      const ops::ReplicatedRmsNorm* norm = nullptr);
    static void gdn_input_projection(std::span<const Tensor> hidden,
                                     std::span<const GdnProjectionWeights* const> w,
                                     std::span<const Tensor> qkv,
                                     std::span<const Tensor> output_gate,
                                     qwen3_6::TextPhase phase,
                                     std::span<WorkspaceArena* const> workspace,
                                     const ExecutionContext& ec);
    static void gdn_input_projection_snapshot(
        std::span<const Tensor> hidden, std::span<const GdnProjectionWeights* const> w,
        std::span<const Tensor> conv_weight, std::span<const Tensor> conv_states,
        std::span<const Tensor> valid_columns, std::span<const Tensor> initial_slot,
        std::span<const Tensor> snapshot_base_slot, std::span<const Tensor> query,
        std::span<const Tensor> key, std::span<const Tensor> value,
        std::span<const Tensor> output_gate, qwen3_6::TextPhase phase,
        std::span<WorkspaceArena* const> workspace, const ExecutionContext& ec);
    static void gdn_output_projection(std::span<const Tensor> hidden,
                                      std::span<const Weight> weight,
                                      std::span<const Tensor> residual,
                                      std::span<const Tensor> staging,
                                      qwen3_6::TextPhase phase,
                                      std::span<WorkspaceArena* const> workspace,
                                      const ExecutionContext& ec, const ops::PeerEvents& ev,
                                      const ops::ReplicatedRmsNorm* norm = nullptr);
    static void gdn_control_projection(std::span<const Tensor> hidden,
                                       std::span<const GdnProjectionWeights* const> w,
                                       std::span<const Tensor> g,
                                       std::span<const Tensor> beta,
                                       std::span<WorkspaceArena* const> workspace,
                                       const ExecutionContext& ec);
    [[nodiscard]] static bool gdn_record_accepts_fp16_image(const GdnProjectionWeights&,
                                                            int, int) { return false; }
    [[nodiscard]] static DType attention_input_dtype(const FullAttentionProjectionWeights&,
                                                    int, int) { return DType::BF16; }
    [[nodiscard]] static DType gdn_output_input_dtype(const Weight& w, int tp, int tokens);
    [[nodiscard]] static DType post_mixer_input_dtype(const PostMixerWeights& w,
                                                     int tp, int tokens);
    [[nodiscard]] static bool post_mixer_uses_owned_residual(const PostMixerWeights& w,
                                                            int tp, int tokens);
    [[nodiscard]] static bool post_mixer_uses_packed_input(const PostMixerWeights& w,
                                                          int tp, int tokens);
    static void post_mixer(std::span<const Tensor> hidden,
                           std::span<const PostMixerWeights* const> w,
                           std::span<const Tensor> residual,
                           std::span<const Tensor> staging, qwen3_6::TextPhase phase,
                           std::span<WorkspaceArena* const> workspace,
                           const ExecutionContext& ec, const ops::PeerEvents& ev,
                         const ops::ReplicatedRmsNorm* norm = nullptr,
                           const ops::ReplicatedRmsNorm* published_mixer_norm = nullptr);
    static bool gdn_input_projection_record(
        std::span<const Tensor> hidden, std::span<const GdnProjectionWeights* const> w,
        std::span<const Tensor> conv_weight, std::span<const Tensor> conv_states,
        std::span<const Tensor> valid_columns, std::span<const Tensor> initial_slots,
        std::span<const Tensor> conv_record, std::span<const Tensor> query,
        std::span<const Tensor> key, std::span<const Tensor> value,
        std::span<const Tensor> output_gate, qwen3_6::TextPhase phase,
        std::span<WorkspaceArena* const> workspace, const ExecutionContext& ec,
        const ops::GdnInputNormHandoff* norm_handoff,
        std::span<const Tensor> g, std::span<const Tensor> beta);
    static void mtp_attention_projection(std::span<const Tensor> hidden,
                                         std::span<const MtpAttentionProjectionWeights* const> w,
                                         std::span<const Tensor> query,
                                         std::span<const Tensor> gate,
                                         std::span<const Tensor> key,
                                         std::span<const Tensor> value,
                                         std::span<WorkspaceArena* const> workspace,
                                         const ExecutionContext& ec);
    static void mtp_kv_projection(std::span<const Tensor> hidden,
                                  std::span<const MtpAttentionProjectionWeights* const> w,
                                  std::span<const Tensor> key,
                                  std::span<const Tensor> value,
                                  std::span<WorkspaceArena* const> workspace,
                                  const ExecutionContext& ec);
    static void mtp_q_gate_projection(std::span<const Tensor> hidden,
                                      std::span<const MtpAttentionProjectionWeights* const> w,
                                      std::span<const Tensor> query,
                                      std::span<const Tensor> gate,
                                      std::span<WorkspaceArena* const> workspace,
                                      const ExecutionContext& ec);
    static void mtp_post_mixer(std::span<const Tensor> hidden,
                               std::span<const MtpPostMixerWeights* const> w,
                               std::span<const Tensor> residual,
                               std::span<const Tensor> staging, const ops::ReplicatedRmsNorm& norm,
                               std::span<WorkspaceArena* const> workspace,
                               const ExecutionContext& ec, const ops::PeerEvents& ev);

    [[nodiscard]] static std::vector<GraphExecutionProfile>
    ordinary_graph_profiles(std::uint32_t capacity);
    [[nodiscard]] static std::vector<GraphExecutionProfile>
    mtp_graph_profiles(std::uint32_t capacity, std::uint32_t draft_window);
    [[nodiscard]] static std::vector<GraphExecutionProfile>
    dflash_graph_profiles(std::uint32_t capacity, std::uint32_t draft_window,
                          std::uint32_t batch_size, bool long_attention);

    static void attention_projection(const Tensor& hidden,
                                     const FullAttentionProjectionWeights& weights, Tensor& query,
                                     Tensor& gate, Tensor& key, Tensor& value,
                                     qwen3_6::TextPhase phase, WorkspaceArena& workspace,
                                     cudaStream_t stream);
    static void attention_output_projection(const Tensor& attention, const Weight& weight,
                                            Tensor& residual, qwen3_6::TextPhase phase,
                                            WorkspaceArena& workspace, cudaStream_t stream);
    static void mtp_attention_projection(const Tensor& hidden,
                                         const MtpAttentionProjectionWeights& weights,
                                         Tensor& query, Tensor& gate, Tensor& key, Tensor& value,
                                         WorkspaceArena& workspace, cudaStream_t stream);
    static void mtp_kv_projection(const Tensor& hidden,
                                  const MtpAttentionProjectionWeights& weights, Tensor& key,
                                  Tensor& value, WorkspaceArena& workspace, cudaStream_t stream);
    static void mtp_q_gate_projection(const Tensor& hidden,
                                      const MtpAttentionProjectionWeights& weights, Tensor& query,
                                      Tensor& gate, WorkspaceArena& workspace, cudaStream_t stream);
    static void gdn_input_projection(const Tensor& hidden, const GdnProjectionWeights& weights,
                                     Tensor& qkv, Tensor& output_gate, qwen3_6::TextPhase phase,
                                     WorkspaceArena& workspace, cudaStream_t stream);
    static void
    gdn_input_projection_snapshot(const Tensor& hidden, const GdnProjectionWeights& weights,
                                  const Tensor& conv_weight, Tensor& conv_states,
                                  const Tensor& valid_columns, const Tensor& initial_slot,
                                  const Tensor& snapshot_base_slot, Tensor& query, Tensor& key,
                                  Tensor& value, Tensor& output_gate, qwen3_6::TextPhase phase,
                                  WorkspaceArena& workspace, cudaStream_t stream);
    static void gdn_input_projection_record(
        const Tensor& hidden, const GdnProjectionWeights& weights, const Tensor& conv_weight,
        const Tensor& conv_states, const Tensor& valid_columns, const Tensor& initial_slots,
        Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value, Tensor& output_gate,
        qwen3_6::TextPhase phase, WorkspaceArena& workspace, cudaStream_t stream);
    static void gdn_output_projection(const Tensor& hidden, const Weight& weight, Tensor& residual,
                                      qwen3_6::TextPhase phase, WorkspaceArena& workspace,
                                      cudaStream_t stream);
    static void gdn_norm_control_projection(const Tensor& residual, const Tensor& norm_weight,
                                            float eps, const GdnProjectionWeights& weights,
                                            Tensor& hidden, Tensor& g, Tensor& beta,
                                            WorkspaceArena& workspace, cudaStream_t stream);
    static void post_mixer(const Tensor& hidden, const PostMixerWeights& weights, Tensor& residual,
                           qwen3_6::TextPhase phase, WorkspaceArena& workspace,
                           cudaStream_t stream);
    static void mtp_post_mixer(const Tensor& hidden, const MtpPostMixerWeights& weights,
                               Tensor& residual, WorkspaceArena& workspace, cudaStream_t stream);

    [[nodiscard]] static std::size_t
    mtp_attention_projection_workspace_capacity_bytes(WeightsProfile profile, int tp, std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t mtp_kv_projection_workspace_capacity_bytes(WeightsProfile profile, int tp, std::int32_t first,
                                                                                std::int32_t last);
    [[nodiscard]] static std::size_t
    mtp_q_gate_projection_workspace_capacity_bytes(WeightsProfile profile, int tp, std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    attention_projection_workspace_capacity_bytes(WeightsProfile weights_profile, int tp,
                                                  qwen3_6::TextPhase phase, std::int32_t first,
                                                  std::int32_t last);
    [[nodiscard]] static std::size_t
    attention_output_projection_workspace_capacity_bytes(WeightsProfile weights_profile, int tp,
                                                         qwen3_6::TextPhase phase,
                                                         std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    gdn_input_projection_workspace_capacity_bytes(WeightsProfile weights_profile, int tp,
                                                  qwen3_6::TextPhase phase, std::int32_t first,
                                                  std::int32_t last);
    [[nodiscard]] static std::size_t gdn_input_projection_snapshot_workspace_capacity_bytes(
        WeightsProfile weights_profile, int tp, qwen3_6::TextPhase phase, std::int32_t batch_size,
        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t gdn_input_projection_record_workspace_capacity_bytes(
        WeightsProfile weights_profile, int tp, qwen3_6::TextPhase phase, std::int32_t batch_size,
        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    gdn_output_projection_workspace_capacity_bytes(WeightsProfile weights_profile, int tp,
                                                   qwen3_6::TextPhase phase, std::int32_t first,
                                                   std::int32_t last);
    [[nodiscard]] static std::size_t
    gdn_norm_control_projection_workspace_capacity_bytes(WeightsProfile weights_profile, int tp,
                                                         std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t
    post_mixer_workspace_capacity_bytes(WeightsProfile weights_profile, int tp, qwen3_6::TextPhase phase,
                                        std::int32_t first, std::int32_t last);
    [[nodiscard]] static std::size_t mtp_post_mixer_workspace_capacity_bytes(WeightsProfile profile, int tp, std::int32_t first,
                                                                             std::int32_t last);
};

} // namespace ninfer::targets::qwen3_6_35b_a3b::detail
