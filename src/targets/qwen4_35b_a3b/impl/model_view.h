#pragma once

#include "targets/qwen4_35b_a3b/impl/model.h"
#include "targets/qwen4_35b_a3b/impl/dflash.h"
#include "artifact/materializer.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/ngram_hash.h"
#include "ninfer/ops/sparse_moe.h"

#include "ninfer/ops/gated_residual_w16.h"

namespace ninfer::targets::qwen4_35b_a3b {
struct AttentionWeights {
    Weight q,k,v,out,index_qk;
    Tensor qnorm,knorm,index_qnorm,index_knorm;
};
struct GdnWeights {
    Weight qkv,z,a,b,out;
    Tensor alog,dt,conv,norm;
};
struct LayerWeights {
    ops::GatedResidualWeights attn_hc,moe_hc;
    ops::Nvfp4SparseMoeWeights moe;
    AttentionWeights attention;
    GdnWeights gdn;
};
struct PleWeights {
    std::array<void*,128> shards;
    Tensor multiplier,conv;
    std::array<Tensor,4> norm_key,norm_query,norm_conv;
    Weight key,value;
    ops::NgramHashTables hash;
};
struct MtpWeights {
    ops::GatedResidualWeights mixer,attn_hc,moe_hc;
    AttentionWeights attention;
    ops::Bf16SparseMoeWeights moe;
    Weight fc_embedding,fc_hidden,head;
    Tensor norm_embedding,norm_hidden;
    Tensor fc_delta_down,fc_delta_up;
    std::array<float,3> fc_delta_gains{};
};
struct ModelView {
    int ranks=1,rank=0;
    bool mtp=false;
    Weight embedding,head;
    struct HeadBoundIndex { Tensor codes,factors,row_norms; };
    std::optional<HeadBoundIndex> head_bound_index;
    ops::GatedResidualWeights mixer;
    PleWeights ple;
    std::array<LayerWeights,40> layers;
    MtpWeights draft;
    std::optional<VisionWeights> vision;
    std::optional<DFlashWeights> dflash;
    struct HcxLayer { ops::GatedResidualW16Weights attention,moe; };
    std::array<HcxLayer,Config::layers> hcx_layers{};
    ops::GatedResidualW16Weights hcx_final{};
    HcxLayer hcx_draft{};
    ops::GatedResidualW16Weights hcx_draft_final{};
};

// Views borrow one immutable materialized model. Every rank pointer/extent is
// checked against its actual placement; no device allocation or repacking.
ModelView model_view(const ModelBindings& binding,const artifact::MaterializedArtifact& image,int rank,
                     ProjectionStorage storage=ProjectionStorage::Bf16);

} // namespace ninfer::targets::qwen4_35b_a3b
