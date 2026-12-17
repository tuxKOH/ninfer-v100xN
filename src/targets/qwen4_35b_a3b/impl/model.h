#pragma once

#include "artifact/binder.h"
#include "targets/qwen4_35b_a3b/impl/vision.h"

#include <array>
#include <optional>
#include <stdexcept>

namespace ninfer::targets::qwen4_35b_a3b {

// Checkpoint-owned dimensions. Qwen4's HC/PLE/QSA schedule is a separate family;
// none of these values alters the Qwen3.6 runtime's compile-time Variants.
struct Config {
    static constexpr int hidden=2048, streams=4, layers=40, experts=256, topk=8;
    static constexpr int intermediate=512, hc_rank=256, vocabulary=248320;
    static constexpr int gdn_key_heads=16, gdn_value_heads=32, gdn_dim=128;
    static constexpr int query_heads=16, kv_heads=2, head_dim=256, rotary_dim=64;
    static constexpr int index_heads=4, index_dim=128, index_groups=512;
    static constexpr int ple_shards=128, ple_shard_rows=1250028;
    static constexpr int native_context=1048576, maximum_mtp_drafts=5;
    static constexpr int maximum_prefill_chunk=8192;
    static constexpr int hcx_maximum_prompt=2051;
    static constexpr int common_proposal_tokens=16384;
    static constexpr int aligned_proposal_tokens=98304;
    static_assert(common_proposal_tokens%(4*32)==0 && aligned_proposal_tokens%(4*32)==0 && vocabulary%(4*32)==0);
    // TP2 and the TP4 early verifier also divide the aligned prefix evenly.
    // Each rank stores its original token IDs in increasing order.
    static constexpr std::array<int,4> head_boundaries(int ranks,bool early_verify) {
        return {0,common_proposal_tokens,ranks==2 || early_verify?aligned_proposal_tokens:vocabulary,vocabulary};
    }
    static constexpr int head_token(int rank,int row,int ranks,bool early_verify=false) {
        if(ranks==1)return row;
        const auto boundaries=head_boundaries(ranks,early_verify);
        for(std::size_t band=1;band<boundaries.size();++band){
            const int first=boundaries[band-1],rows=(boundaries[band]-first)/ranks;
            if(row<rows)return first+rank*rows+row;
            row-=rows;
        }
        return -1;
    }
    struct HeadLocation { int rank,row; };
    static constexpr HeadLocation head_location(int token,int ranks,bool early_verify) {
        if(ranks==1)return {0,token};
        const auto boundaries=head_boundaries(ranks,early_verify);
        for(std::size_t band=1;band<boundaries.size();++band){
            if(token<boundaries[band]){
                const int first=boundaries[band-1],rows=(boundaries[band]-first)/ranks;
                return {(token-first)/rows,first/ranks+(token-first)%rows};
            }
        }
        return {-1,-1};
    }
    static constexpr int head_rank(int token,int ranks,bool early_verify=false) {
        return head_location(token,ranks,early_verify).rank;
    }
    static constexpr int head_row(int token,int ranks,bool early_verify=false) {
        return head_location(token,ranks,early_verify).row;
    }
    static constexpr float eps=1e-6F, theta=1e7F;
    static constexpr bool is_qsa(int layer){return layer%4==3;}
};

using Handle=artifact::ObjectHandle;
enum class ProjectionStorage {
    Bf16, VoltaW8RowK8, VoltaW8N8K16, VoltaW8N8K16PackedW13, VoltaW8N8K16PackedW13DraftW2,
    VoltaHcxW16Draft, VoltaHcxW16DraftFc,
};
inline constexpr std::string_view kW8WeightsId="nvfp4-w8g128";
inline constexpr std::string_view kN8K16WeightsId="nvfp4-w8g128-n8k16";
inline constexpr std::string_view kPackedW13WeightsId="nvfp4-w8g128-n8k16-w13k32";
inline constexpr std::string_view kHcxDraftWeightsId="nvfp4-w8g128-n8k16-w13k32-mtp-w2k4-hcx-w16-draft";
inline constexpr std::string_view kHcxDraftFcWeightsId="nvfp4-w8g128-n8k16-w13k32-mtp-w2k4-hcx-w16-draft-fc32";
inline constexpr std::string_view kPackedDraftW2WeightsId="nvfp4-w8g128-n8k16-w13k32-mtp-w2k4";

constexpr ProjectionStorage projection_storage_for_weights(std::string_view weights_id) {
    if (weights_id == kHcxDraftFcWeightsId) return ProjectionStorage::VoltaHcxW16DraftFc;
    if (weights_id == kHcxDraftWeightsId) return ProjectionStorage::VoltaHcxW16Draft;
    if (weights_id == kPackedDraftW2WeightsId) return ProjectionStorage::VoltaW8N8K16PackedW13DraftW2;
    if (weights_id == kPackedW13WeightsId) return ProjectionStorage::VoltaW8N8K16PackedW13;
    if (weights_id == kN8K16WeightsId) return ProjectionStorage::VoltaW8N8K16;
    if (weights_id == kW8WeightsId) return ProjectionStorage::VoltaW8RowK8;
    return ProjectionStorage::Bf16;
}

constexpr artifact::StorageLayout projection_layout(ProjectionStorage storage) {
    switch (storage) {
        case ProjectionStorage::Bf16: return artifact::StorageLayout::ContiguousLeV1;
        case ProjectionStorage::VoltaW8RowK8: return artifact::StorageLayout::VoltaW8RowK8V1;
        case ProjectionStorage::VoltaW8N8K16:
        case ProjectionStorage::VoltaW8N8K16PackedW13:
        case ProjectionStorage::VoltaHcxW16Draft:
        case ProjectionStorage::VoltaHcxW16DraftFc:
        case ProjectionStorage::VoltaW8N8K16PackedW13DraftW2: return artifact::StorageLayout::VoltaW8N8K16V1;
    }
    throw std::invalid_argument("invalid Qwen4 projection storage");
}

constexpr bool hcx_w16_storage(ProjectionStorage storage) {
    return storage == ProjectionStorage::VoltaHcxW16Draft || storage == ProjectionStorage::VoltaHcxW16DraftFc;
}

constexpr bool packed_draft_w2(ProjectionStorage storage) {
    return storage == ProjectionStorage::VoltaW8N8K16PackedW13DraftW2 || hcx_w16_storage(storage);
}

constexpr bool packed_target_w13(ProjectionStorage storage) {
    return storage == ProjectionStorage::VoltaW8N8K16PackedW13 || packed_draft_w2(storage);
}

constexpr ProjectionStorage mtp_projection_storage(ProjectionStorage storage) {
    return storage == ProjectionStorage::Bf16 ? storage : ProjectionStorage::VoltaW8RowK8;
}
struct HcBindings { Handle norm,down,up,injection; };
struct HcxLayerBindings { HcBindings attention,moe; Handle projection_codes,projection_scales; };
struct MoeBindings {
    Handle router,shared_gate,shared_gate_projection,shared_up_projection,shared_down;
    std::optional<Handle> control_instruction;
    Handle gate_up_codes,gate_up_scales,gate_up_multipliers,gate_up_input_scales;
    Handle down_codes,down_scales,down_multipliers,down_input_scales;
};
struct AttentionBindings { Handle q,k,v,out,qnorm,knorm,index_qk,index_qnorm,index_knorm; };
struct GdnBindings { Handle qkv,z,a,b,alog,dt,conv,norm,out; };
struct LayerBindings { HcBindings attn_hc,moe_hc; MoeBindings moe; AttentionBindings attention; GdnBindings gdn; };
struct PleBindings {
    std::array<Handle,128> shards;
    Handle multiplier,hash_multipliers,hash_offsets,hash_sizes;
    Handle key,value,norm_key,norm_query,norm_conv,conv;
};
struct MtpBindings {
    HcBindings mixer;
    LayerBindings layer;
    Handle fc_embedding,fc_hidden,norm_embedding,norm_hidden;
    std::optional<Handle> head;
    Handle fc_delta_down,fc_delta_up,fc_delta_gains;
    bool fc_delta=false;
};
struct VisionBlockBindings {
    Handle norm1_weight, norm1_bias, norm2_weight, norm2_bias;
    Handle qkv, projection, fc1, fc2;
    Handle qkv_bias, projection_bias, fc1_bias, fc2_bias;
};
struct VisionBindings {
    Handle patch_embedding, merger_fc1, merger_fc2;
    Handle patch_bias, position_embedding, merger_norm_weight, merger_norm_bias;
    Handle merger_fc1_bias, merger_fc2_bias;
    std::array<VisionBlockBindings, VisionConfig::layers> blocks;
};
struct DFlashConvBindings { Handle projection,base; };
struct DFlashLayerBindings {
    Handle query,key,value,out,query_norm,key_norm,input_norm,post_norm,gate,up,down;
    DFlashConvBindings attention_conv,mlp_conv;
};
enum class DFlashStorage { OriginalBf16, Fp8Qkvo, Fp8Projections };
struct DFlashBindings {
    DFlashStorage storage=DFlashStorage::OriginalBf16;
    Handle config,feature_projection,context_norm,output_norm,selector_hidden,predecessor,successor;
    std::array<DFlashLayerBindings,5> layers;
};
struct HeadBoundIndexBindings { Handle codes,factors,row_norms; };
struct ModelBindings {
    int ranks=1;
    bool mtp=false;
    bool bf16_target_head=false;
    std::optional<HeadBoundIndexBindings> head_bound_index;
    Handle embedding,head,config,quantization,tokenizer,tokenizer_config,generation_config;
    HcBindings mixer;
    PleBindings ple;
    std::array<LayerBindings,40> layers;
    MtpBindings draft;
    std::optional<VisionBindings> vision;
    std::optional<DFlashBindings> dflash;
    bool hcx_w16=false;
    bool vision_on_host=false;
    std::array<HcxLayerBindings,Config::layers> hcx_layers;
    HcBindings hcx_final;
    HcxLayerBindings hcx_draft;
    HcBindings hcx_draft_final;
};
struct LoadPlan { ModelBindings bindings; artifact::MaterializationPlan materialization; };

// Checkpoint binding retains the original BF16 controls and projections.
// Routed/shared expert banks partition their intermediate dimension.
// Attention/GDN projections partition by heads. TP4 repeats each original KV head on the two ranks owning its Q heads.
// PLE's FP8 shards are mapped host objects shared by all ranks. The optional
// BF16 Vision tower resides on rank 0. A disabled MTP or Vision package
// consumes no device memory.
LoadPlan bind_model(artifact::Binder& binder,bool mtp,ProjectionStorage storage=ProjectionStorage::Bf16,
                    bool early_verify=false,bool hcx_w16=false,bool vision=false,
                    VisionDevice vision_device=VisionDevice::Gpu,bool dflash=false,bool fast_decode=false);

} // namespace ninfer::targets::qwen4_35b_a3b
