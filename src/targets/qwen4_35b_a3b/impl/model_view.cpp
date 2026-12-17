#include "targets/qwen4_35b_a3b/impl/model_view.h"

#include "artifact/typed_binding.h"

#include <cstring>
#include <stdexcept>

namespace ninfer::targets::qwen4_35b_a3b {
namespace {
class Views {
public:
    Views(const artifact::MaterializedArtifact& image,int rank,int ranks):image_(image),rank_(rank),ranks_(ranks){}
    Tensor tensor(Handle handle,artifact::NumericFormat format,std::initializer_list<std::int32_t> shape)const{
        return artifact::materialized_tensor(image_,handle,format,shape,rank_);
    }
    Tensor bf16(Handle handle,std::initializer_list<std::int32_t> shape)const{
        return tensor(handle,artifact::NumericFormat::BF16,shape);
    }
    Weight matrix(Handle handle,int rows,int columns)const{
        return artifact::materialized_weight(image_,handle,artifact::NumericFormat::BF16,rows,columns,rank_);
    }
    Weight qpn_fp8(Handle handle,int rows,int columns)const{
        return artifact::materialized_volta_qpn_weight(image_,handle,rows,columns,rank_);
    }
    VisionWeights vision(const VisionBindings& b) const {
        using V = VisionConfig;
        VisionWeights out;
        out.patch_embedding = matrix(b.patch_embedding, V::hidden, V::patch_features);
        out.patch_bias = bf16(b.patch_bias, {V::hidden});
        out.position_embedding = bf16(b.position_embedding, {V::hidden, V::position_rows});
        for (int layer = 0; layer < V::layers; ++layer) {
            const auto& source = b.blocks[layer];
            auto& block = out.blocks[layer];
            block.norm1_weight = bf16(source.norm1_weight, {V::hidden});
            block.norm1_bias = bf16(source.norm1_bias, {V::hidden});
            block.norm2_weight = bf16(source.norm2_weight, {V::hidden});
            block.norm2_bias = bf16(source.norm2_bias, {V::hidden});
            block.qkv = matrix(source.qkv, 3 * V::hidden, V::hidden);
            block.qkv_bias = bf16(source.qkv_bias, {3 * V::hidden});
            block.projection = matrix(source.projection, V::hidden, V::hidden);
            block.projection_bias = bf16(source.projection_bias, {V::hidden});
            block.fc1 = matrix(source.fc1, V::intermediate, V::hidden);
            block.fc1_bias = bf16(source.fc1_bias, {V::intermediate});
            block.fc2 = matrix(source.fc2, V::hidden, V::intermediate);
            block.fc2_bias = bf16(source.fc2_bias, {V::hidden});
        }
        out.merger_norm_weight = bf16(b.merger_norm_weight, {V::hidden});
        out.merger_norm_bias = bf16(b.merger_norm_bias, {V::hidden});
        out.merger_fc1 = matrix(b.merger_fc1, V::merged_hidden, V::merged_hidden);
        out.merger_fc1_bias = bf16(b.merger_fc1_bias, {V::merged_hidden});
        out.merger_fc2 = matrix(b.merger_fc2, V::output_hidden, V::merged_hidden);
        out.merger_fc2_bias = bf16(b.merger_fc2_bias, {V::output_hidden});
        return out;
    }
    Weight head(Handle handle,ProjectionStorage storage)const{
        const int rows=Config::vocabulary/ranks_;
        if(storage!=ProjectionStorage::Bf16)
            return artifact::materialized_w8g128_weight(image_,handle,artifact::StorageLayout::VoltaW8N32K16V1,
                rows,Config::hidden,rank_);
        return matrix(handle,rows,Config::hidden);
    }
    ops::GatedResidualWeights hc(const HcBindings& binding,bool injection)const{
        ops::GatedResidualWeights out;
        out.norm=bf16(binding.norm,{2048,4});out.down=bf16(binding.down,{8192,256});
        out.up=bf16(binding.up,{16,16,4,2048});
        if(injection)out.injection=bf16(binding.injection,{8192,4});
        return out;
    }
    ops::GatedResidualW16Weights hcx(const HcBindings& b)const{
        const auto norm=tensor(b.norm,artifact::NumericFormat::FP16,{8192});
        const auto down=tensor(b.down,artifact::NumericFormat::FP16,{524288,4/ranks_});
        const auto up=tensor(b.up,artifact::NumericFormat::FP16,{524288,4/ranks_});
        const auto injection=tensor(b.injection,artifact::NumericFormat::FP16,{8192,4/ranks_});
        return {norm,down,injection,up,{},{}};
    }
    ModelView::HcxLayer hcx_layer(const HcxLayerBindings& b,int layer)const{
        ModelView::HcxLayer out{};
        if(layer>=2 || layer<0)out.attention=hcx(b.attention);
        out.moe=hcx(b.moe);
        if(ranks_==4){
            out.moe.projection_codes=tensor(b.projection_codes,artifact::NumericFormat::U8,{2097152});
            out.moe.projection_scales=tensor(b.projection_scales,artifact::NumericFormat::FP16,{16384});
        }
        return out;
    }
    Weight projection(Handle handle,int rows,int columns,ProjectionStorage storage)const{
        if(storage!=ProjectionStorage::Bf16)return artifact::materialized_w8g128_weight(image_,handle,
            projection_layout(storage),rows,columns,rank_);
        return matrix(handle,rows,columns);
    }
    AttentionWeights attention(const AttentionBindings& b,ProjectionStorage storage)const{
        const int kvrows=ranks_==1?512:256;
        return {projection(b.q,8192/ranks_,2048,storage),projection(b.k,kvrows,2048,storage),
            projection(b.v,kvrows,2048,storage),projection(b.out,2048,4096/ranks_,storage),
            projection(b.index_qk,640,2048,storage),
            bf16(b.qnorm,{256}),bf16(b.knorm,{256}),bf16(b.index_qnorm,{128}),bf16(b.index_knorm,{128})};
    }
    GdnWeights gdn(const GdnBindings& b,ProjectionStorage storage)const{
            return {projection(b.qkv,8192/ranks_,2048,storage),projection(b.z,4096/ranks_,2048,storage),
            matrix(b.a,32/ranks_,2048),matrix(b.b,32/ranks_,2048),projection(b.out,2048,4096/ranks_,storage),
            bf16(b.alog,{32/ranks_}),bf16(b.dt,{32/ranks_}),bf16(b.conv,{4,8192/ranks_}),bf16(b.norm,{128})};
    }
    template<class Moe>void moe_common(Moe& out,const MoeBindings& b)const{
        out.intermediate=512/ranks_;
        if(b.control_instruction){
            out.control_instruction=tensor(*b.control_instruction,artifact::NumericFormat::FP16,
                {16,8,128,33+2*(out.intermediate/8)});
        }else{
            out.router=bf16(b.router,{2048,256});out.shared_gate=bf16(b.shared_gate,{2048});
            out.shared_gate_projection=bf16(b.shared_gate_projection,{2048,out.intermediate});
            out.shared_up_projection=bf16(b.shared_up_projection,{2048,out.intermediate});
        }
        out.shared_down=bf16(b.shared_down,{out.intermediate,2048});
    }
    ops::Nvfp4SparseMoeWeights moe(const MoeBindings& b,bool packed_w13)const{
        ops::Nvfp4SparseMoeWeights out;moe_common(out,b);const int width=out.intermediate;
        if(packed_w13){
            out.gate_up_layout=ops::Nvfp4GateUpLayout::VoltaN8K32;
            out.gate_up_codes=tensor(b.gate_up_codes,artifact::NumericFormat::U8,{16,32,8,256*(width/8)*4});
            out.gate_up_scales=tensor(b.gate_up_scales,artifact::NumericFormat::FP8_E4M3FN,{16,32,4*(width/8),256});
        }else{
            out.gate_up_codes=tensor(b.gate_up_codes,artifact::NumericFormat::U8,{8,32,128,256*2*(width/32)});
            out.gate_up_scales=tensor(b.gate_up_scales,artifact::NumericFormat::FP8_E4M3FN,{32,128,2*(width/32),256});
        }
        out.gate_up_multipliers=tensor(b.gate_up_multipliers,artifact::NumericFormat::FP32,{2,256});
        out.gate_up_input_scales=tensor(b.gate_up_input_scales,artifact::NumericFormat::FP32,{2,256});
        out.down_codes=tensor(b.down_codes,artifact::NumericFormat::U8,{8,32,width/16,256*64});
        out.down_scales=tensor(b.down_scales,artifact::NumericFormat::FP8_E4M3FN,{32,width/16,64,256});
        out.down_multipliers=tensor(b.down_multipliers,artifact::NumericFormat::FP32,{256});
        out.down_input_scales=tensor(b.down_input_scales,artifact::NumericFormat::FP32,{256});
        return out;
    }
    ops::Bf16SparseMoeWeights draft_moe(const MoeBindings& b,ProjectionStorage storage)const{
        ops::Bf16SparseMoeWeights out;moe_common(out,b);
        out.gate_up=bf16(b.gate_up_codes,{2048,2*out.intermediate,256});
        if(packed_draft_w2(storage)){
            const auto packed=tensor(b.down_codes,artifact::NumericFormat::U8,{16,out.intermediate/8,2048,256});
            out.down=Tensor(packed.data,DType::FP16,{out.intermediate,2048,256});
            out.down_layout=ops::DraftMoeDownLayout::VoltaFp16K4Pairs;
        }else out.down=bf16(b.down_codes,{out.intermediate,2048,256});
        return out;
    }
    std::array<Tensor,4> stream_norm(Handle handle)const{
        const auto flat=bf16(handle,{8192});std::array<Tensor,4> out;
        for(int s=0;s<4;++s)out[s]=Tensor(static_cast<std::byte*>(flat.data)+s*2048*2,DType::BF16,{2048});
        return out;
    }
    template<std::size_t N>void host_i64(Handle handle,std::array<std::int64_t,N>& destination)const{
        const auto source=image_.host_bytes(handle);
        if(source.size()!=N*8)throw std::runtime_error("Qwen4 original hash table byte extent differs");
        std::memcpy(destination.data(),source.data(),source.size());
    }
private:
    const artifact::MaterializedArtifact& image_;
    int rank_,ranks_;
};
}

ModelView model_view(const ModelBindings& b,const artifact::MaterializedArtifact& image,int rank,
                     ProjectionStorage storage){
    if(rank<0 || rank>=b.ranks || image.device_count()!=b.ranks)
        throw std::invalid_argument("Qwen4 model view and materialized ranks disagree");
    Views view(image,rank,b.ranks);ModelView out;out.rank=rank;out.ranks=b.ranks;out.mtp=b.mtp;
    if(b.dflash){
        const auto& source=*b.dflash;auto& target=out.dflash.emplace();
        const auto projection=[&](Handle handle,int rows,int columns){
            return source.storage==DFlashStorage::Fp8Projections?view.qpn_fp8(handle,rows,columns):view.matrix(handle,rows,columns);
        };
        target.feature_projection=projection(source.feature_projection,2048/b.ranks,10240);
        for(int i=0;i<5;++i){
            const auto& s=source.layers[i];auto& t=target.layers[i];
            t.gate=projection(s.gate,6144/b.ranks,2048);
            t.up=projection(s.up,6144/b.ranks,2048);
            t.down=projection(s.down,2048,6144/b.ranks);
        }
        if(rank==0){
            target.context_norm=view.bf16(source.context_norm,{2048});
            target.output_norm=view.bf16(source.output_norm,{2048});
            target.selector_hidden=view.matrix(source.selector_hidden,256,2048);
            target.predecessor=view.bf16(source.predecessor,{256,248320});
            target.successor=view.bf16(source.successor,{256,248320});
            for(int i=0;i<5;++i){
                const auto& s=source.layers[i];auto& t=target.layers[i];
                if(source.storage!=DFlashStorage::OriginalBf16){
                    t.query=view.qpn_fp8(s.query,2048,2048);t.key=view.qpn_fp8(s.key,256,2048);
                    t.value=view.qpn_fp8(s.value,256,2048);t.output=view.qpn_fp8(s.out,2048,2048);
                }else{
                    t.query=view.matrix(s.query,2048,2048);t.key=view.matrix(s.key,256,2048);
                    t.value=view.matrix(s.value,256,2048);t.output=view.matrix(s.out,2048,2048);
                }
                t.query_norm=view.bf16(s.query_norm,{128});t.key_norm=view.bf16(s.key_norm,{128});
                t.input_norm=view.bf16(s.input_norm,{2048});
                t.post_attention_norm=view.bf16(s.post_norm,{2048});
                t.attention_conv={projection(s.attention_conv.projection,512,2048),
                                  view.bf16(s.attention_conv.base,{2048,2,2})};
                t.mlp_conv={projection(s.mlp_conv.projection,512,2048),
                            view.bf16(s.mlp_conv.base,{2048,2,2})};
            }
        }
    }
    if(b.vision && !b.vision_on_host && rank==0)out.vision=view.vision(*b.vision);
    out.embedding=view.matrix(b.embedding,248320,2048);out.head=view.head(b.head,b.bf16_target_head?ProjectionStorage::Bf16:storage);
    if(b.head_bound_index){
        const auto& index=*b.head_bound_index;
        out.head_bound_index=ModelView::HeadBoundIndex{
            view.tensor(index.codes,artifact::NumericFormat::U8,{8,32,128,1940}),
            view.tensor(index.factors,artifact::NumericFormat::FP16,{2,32,64,1940}),
            view.tensor(index.row_norms,artifact::NumericFormat::FP32,{2,62080})};
    }
    out.mixer=view.hc(b.mixer,false);
    if(b.hcx_w16){
        out.hcx_final=view.hcx(b.hcx_final);
        for(int layer=0;layer<Config::layers;++layer)out.hcx_layers[layer]=view.hcx_layer(b.hcx_layers[layer],layer);
        out.hcx_draft=view.hcx_layer(b.hcx_draft,-1);
        out.hcx_draft_final=view.hcx(b.hcx_draft_final);
    }
    for(int layer=0;layer<40;++layer){
        auto& w=out.layers[layer];const auto& binding=b.layers[layer];
        w.attn_hc=view.hc(binding.attn_hc,true);w.moe_hc=view.hc(binding.moe_hc,true);
        w.moe=view.moe(binding.moe,packed_target_w13(storage));
        if(Config::is_qsa(layer))w.attention=view.attention(binding.attention,storage);
        else w.gdn=view.gdn(binding.gdn,storage);
    }
    auto& p=out.ple;
    for(int shard=0;shard<128;++shard)p.shards[shard]=view.tensor(b.ple.shards[shard],
        artifact::NumericFormat::FP8_E4M3FN,{128,Config::ple_shard_rows}).data;
    p.multiplier=view.tensor(b.ple.multiplier,artifact::NumericFormat::FP32,{1});
    p.conv=view.bf16(b.ple.conv,{4,8192});p.key=view.matrix(b.ple.key,8192,2048);p.value=view.matrix(b.ple.value,2048,2048);
    p.norm_key=view.stream_norm(b.ple.norm_key);p.norm_query=view.stream_norm(b.ple.norm_query);p.norm_conv=view.stream_norm(b.ple.norm_conv);
    view.host_i64(b.ple.hash_multipliers,p.hash.multipliers);view.host_i64(b.ple.hash_offsets,p.hash.offsets);view.host_i64(b.ple.hash_sizes,p.hash.vocabulary_sizes);
    if(b.mtp){
        const auto draft_storage=mtp_projection_storage(storage);
        const auto& d=b.draft;auto& w=out.draft;
        w.head=d.head?view.head(*d.head,ProjectionStorage::VoltaW8RowK8):out.head;
        w.mixer=view.hc(d.mixer,false);w.attn_hc=view.hc(d.layer.attn_hc,true);w.moe_hc=view.hc(d.layer.moe_hc,true);
        w.attention=view.attention(d.layer.attention,draft_storage);w.moe=view.draft_moe(d.layer.moe,storage);
        w.fc_embedding=view.projection(d.fc_embedding,2048,2048,draft_storage);
        w.fc_hidden=view.projection(d.fc_hidden,2048,2048,draft_storage);
        w.norm_embedding=view.bf16(d.norm_embedding,{2048});w.norm_hidden=view.bf16(d.norm_hidden,{8192});
        if(d.fc_delta){
            w.fc_delta_down=view.tensor(d.fc_delta_down,artifact::NumericFormat::FP32,{2048,32});
            w.fc_delta_up=view.tensor(d.fc_delta_up,artifact::NumericFormat::FP32,{2048,32});
            const auto gains=image.host_bytes(d.fc_delta_gains);
            if(gains.size()!=sizeof(w.fc_delta_gains))throw std::runtime_error("Qwen4 FC32 gain extent differs");
            std::memcpy(w.fc_delta_gains.data(),gains.data(),gains.size());
        }
    }
    return out;
}
} // namespace ninfer::targets::qwen4_35b_a3b
