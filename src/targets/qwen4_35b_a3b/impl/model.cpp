#include "targets/qwen4_35b_a3b/impl/model.h"

#include "artifact/typed_binding.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <string>
#include <stdexcept>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>

namespace ninfer::targets::qwen4_35b_a3b {
namespace {
using artifact::NumericFormat;
using artifact::StorageLayout;
using artifact::ShardAxis;
using artifact::ShardPlacement;
using artifact::SliceRange;
using artifact::TensorPlacement;

std::string native(std::string name){std::replace(name.begin(),name.end(),'.','/');return "native/"+name;}

class Binding {
public:
    Binding(artifact::Binder& binder,bool offline_controls):binder_(binder),ranks_(binder.device_count()),offline_controls_(offline_controls){
        binder_.set_shard_resolver([shards=shards_](std::string_view name){return shards->at(std::string(name));});
    }
    Handle tensor(const std::string& name,NumericFormat format,std::initializer_list<std::uint64_t> shape,
                  TensorPlacement placement=TensorPlacement::Device,ShardPlacement shard={}) {
        // Startup-only artifact placement, never model execution or scheduling.
        shards_->emplace(name,std::move(shard));
        return artifact::bind_tensor(binder_,name,format,shape,placement);
    }
    Handle bf16(const std::string& name,std::initializer_list<std::uint64_t> shape,
                ShardPlacement shard={}){
        return tensor(native(name),NumericFormat::BF16,shape,TensorPlacement::Device,std::move(shard));
    }
    Handle qpn_fp8(const std::string& name,std::initializer_list<std::uint64_t> shape,
                   TensorPlacement placement=TensorPlacement::PrimaryDevice,ShardPlacement shard={}) {
        shards_->emplace(name,std::move(shard));
        return artifact::bind_tensor(binder_,name,NumericFormat::FP8_E4M3FN_ROW_BF16S,
            StorageLayout::VoltaQpnN32K128V1,shape,placement);
    }
    Handle w8(const std::string& name, StorageLayout layout, std::initializer_list<std::uint64_t> shape,
              ShardPlacement shard) {
        const auto object = native(name);
        shards_->emplace(object, std::move(shard));
        return artifact::bind_tensor(binder_, object, NumericFormat::W8G128_F16S, layout,
                                     shape, TensorPlacement::Device);
    }
    ShardPlacement rows(int extent)const{
        ShardPlacement out;if(ranks_==1)return out;out.axis=ShardAxis::Rows;
        for(int rank=0;rank<ranks_;++rank)out.device_ranges[rank].push_back({std::uint64_t(rank*extent/ranks_),std::uint64_t(extent/ranks_)});
        return out;
    }
    ShardPlacement columns(int extent)const{
        auto out=rows(extent);if(ranks_!=1)out.axis=ShardAxis::Columns;return out;
    }
    ShardPlacement vocabulary(bool early_verify)const{
        if(ranks_==1)return {};
        ShardPlacement out;out.axis=ShardAxis::Rows;
        const auto boundaries=Config::head_boundaries(ranks_,early_verify);
        for(std::size_t band=1;band<boundaries.size();++band){
            const int first=boundaries[band-1],count=(boundaries[band]-first)/ranks_;
            if(count==0)continue;
            for(int rank=0;rank<ranks_;++rank)
                out.device_ranges[rank].push_back({std::uint64_t(first+rank*count),std::uint64_t(count)});
        }
        return out;
    }
    ShardPlacement dimension(std::size_t axis,int extent)const{
        auto out=rows(extent);
        if(ranks_>1){out.axis=ShardAxis::ContiguousDimension;out.dimension=axis;}
        return out;
    }
    ShardPlacement gdn_qkv()const{
        ShardPlacement out;if(ranks_==1)return out;out.axis=ShardAxis::Rows;
        for(int rank=0;rank<ranks_;++rank)out.device_ranges[rank]={
            {std::uint64_t(rank*2048/ranks_),std::uint64_t(2048/ranks_)},
            {std::uint64_t(2048+rank*2048/ranks_),std::uint64_t(2048/ranks_)},
            {std::uint64_t(4096+rank*4096/ranks_),std::uint64_t(4096/ranks_)}};
        return out;
    }
    ShardPlacement kv()const{
        if(ranks_!=4)return rows(512);
        ShardPlacement out;out.axis=ShardAxis::Rows;
        for(int rank=0;rank<4;++rank)out.device_ranges[rank].push_back({std::uint64_t(rank/2*256),256});
        return out;
    }
    HcBindings hc(const std::string& prefix,bool injection){
        HcBindings out;
        out.norm=bf16(prefix+".hc_norm.weight",{8192});
        out.down=bf16(prefix+".input_mix_weight_down.weight",{256,8192});
        out.up=bf16(prefix+".input_mix_weight_up.weight",{128,16,4,256});
        if(injection)out.injection=bf16(prefix+".block_inject_weight.weight",{4,8192});
        return out;
    }
    HcBindings hcx(const std::string& prefix,TensorPlacement placement){
        HcBindings out;
        out.norm=tensor(prefix+"norm",NumericFormat::FP16,{8192},placement);
        out.down=tensor(prefix+"down",NumericFormat::FP16,{4,524288},placement,dimension(0,4));
        out.up=tensor(prefix+"up",NumericFormat::FP16,{4,524288},placement,dimension(0,4));
        out.injection=tensor(prefix+"injection",NumericFormat::FP16,{4,8192},placement,dimension(0,4));
        return out;
    }
    HcxLayerBindings hcx_layer(int layer,TensorPlacement placement){
        const auto prefix=layer>=0?"experimental/hcx-w16/layers/"+std::to_string(layer)+"/":std::string("experimental/hcx-w16/draft/");
        HcxLayerBindings out;
        if(layer>=2 || layer<0)out.attention=hcx(prefix+"attention/",placement);
        out.moe=hcx(prefix+"moe/",placement);
        const auto projection_placement=ranks_==2?TensorPlacement::ValidateOnly:placement;
        out.projection_codes=tensor(prefix+"projection/codes",NumericFormat::U8,{4,2097152},
            projection_placement,dimension(0,4));
        out.projection_scales=tensor(prefix+"projection/scales",NumericFormat::FP16,{4,16384},
            projection_placement,dimension(0,4));
        return out;
    }
    Handle projection(const std::string& name,std::initializer_list<std::uint64_t> shape,
                      ShardPlacement shard,ProjectionStorage storage){
        return storage!=ProjectionStorage::Bf16 ?w8(name,projection_layout(storage),shape,std::move(shard))
                      :bf16(name,shape,std::move(shard));
    }
    AttentionBindings attention(const std::string& prefix,ProjectionStorage storage){
        AttentionBindings out;
        out.q=projection(prefix+".q_proj.weight",{8192,2048},rows(8192),storage);
        out.k=projection(prefix+".k_proj.weight",{512,2048},kv(),storage);
        out.v=projection(prefix+".v_proj.weight",{512,2048},kv(),storage);
        out.out=projection(prefix+".o_proj.weight",{2048,4096},columns(4096),storage);
        out.qnorm=bf16(prefix+".q_norm.weight",{256});
        out.knorm=bf16(prefix+".k_norm.weight",{256});
        // Four index heads remain replicated. Native group selection uses their
        // complete sum; splitting without an index-score collective is invalid.
        out.index_qk=projection(prefix+".indexer.index_qk_proj.weight",{640,2048},{},storage);
        out.index_qnorm=bf16(prefix+".indexer.q_layernorm.weight",{128});
        out.index_knorm=bf16(prefix+".indexer.k_layernorm.weight",{128});
        return out;
    }
    GdnBindings gdn(const std::string& prefix,ProjectionStorage storage){
        const auto projection=[&](const char* suffix,std::initializer_list<std::uint64_t> shape,
                                  ShardPlacement shard){
            return this->projection(prefix+suffix,shape,std::move(shard),storage);
        };
        GdnBindings out;
        out.qkv=projection(".in_proj_qkv.weight",{8192,2048},gdn_qkv());
        out.z=projection(".in_proj_z.weight",{4096,2048},rows(4096));
        out.a=bf16(prefix+".in_proj_a.weight",{32,2048},rows(32));
        out.b=bf16(prefix+".in_proj_b.weight",{32,2048},rows(32));
        out.alog=bf16(prefix+".A_log",{32},rows(32));
        out.dt=bf16(prefix+".dt_bias",{32},rows(32));
        out.conv=bf16(prefix+".conv1d.weight",{8192,1,4},gdn_qkv());
        out.norm=bf16(prefix+".norm.weight",{128});
        out.out=projection(".out_proj.weight",{2048,4096},columns(4096));
        return out;
    }
    MoeBindings moe(const std::string& prefix,int layer,bool draft,ProjectionStorage storage){
        MoeBindings out;
        const auto control_name="experimental/moe-controls/"+std::string(draft?"draft":"layers/"+std::to_string(layer));
        const bool packed_controls=offline_controls_ && binder_.has_tensor(control_name);
        const auto placement=packed_controls?TensorPlacement::Host:TensorPlacement::Device;
        out.router=tensor(native(prefix+".gate.weight"),NumericFormat::BF16,{256,2048},placement);
        out.shared_gate=tensor(native(prefix+".shared_expert_gate.weight"),NumericFormat::BF16,{1,2048},placement);
        out.shared_gate_projection=tensor(native(prefix+".shared_expert.gate_proj.weight"),NumericFormat::BF16,
            {512,2048},placement,rows(512));
        out.shared_up_projection=tensor(native(prefix+".shared_expert.up_proj.weight"),NumericFormat::BF16,
            {512,2048},placement,rows(512));
        if(binder_.has_tensor(control_name)){
            const auto image=tensor(control_name,NumericFormat::FP16,{4,65,128,8,16},
                packed_controls?TensorPlacement::Device:TensorPlacement::ValidateOnly,dimension(0,4));
            if(packed_controls)out.control_instruction=image;
        }
        out.shared_down=bf16(prefix+".shared_expert.down_proj.weight",{2048,512},columns(512));
        if(draft){
            auto gate_up=dimension(1,1024);
            if(ranks_>1)for(int rank=0;rank<ranks_;++rank)gate_up.device_ranges[rank]={
                {std::uint64_t(rank*512/ranks_),std::uint64_t(512/ranks_)},
                {std::uint64_t(512+rank*512/ranks_),std::uint64_t(512/ranks_)}};
            // Concatenate local gate/up rows inside every expert bank.
            out.gate_up_codes=bf16(prefix+".experts.gate_up_proj",{256,1024,2048},std::move(gate_up));
            if(packed_draft_w2(storage))
                out.down_codes=tensor(native(prefix+".experts.down_proj_fp16_k4pair"),NumericFormat::U8,
                    {256,2048,64,16},TensorPlacement::Device,dimension(2,64));
            else out.down_codes=bf16(prefix+".experts.down_proj",{256,2048,512},dimension(2,512));
        }else{
            const auto bank="text/layers/"+std::to_string(layer)+"/moe/";
            if(packed_target_w13(storage)){
                out.gate_up_codes=tensor(bank+"gate_up/weight",NumericFormat::U8,
                    {256,4,262144},TensorPlacement::Device,dimension(1,4));
                out.gate_up_scales=tensor(bank+"gate_up/weight_scale",NumericFormat::FP8_E4M3FN,
                    {256,4,32768},TensorPlacement::Device,dimension(1,4));
            }else{
                out.gate_up_codes=tensor(bank+"gate_up/weight",NumericFormat::U8,{256,2,16,32768},TensorPlacement::Device,dimension(2,16));
                out.gate_up_scales=tensor(bank+"gate_up/weight_scale",NumericFormat::FP8_E4M3FN,{256,2,16,4096},TensorPlacement::Device,dimension(2,16));
            }
            out.gate_up_multipliers=tensor(bank+"gate_up/weight_scale_2",NumericFormat::FP32,{256,2});
            out.gate_up_input_scales=tensor(bank+"gate_up/input_scale",NumericFormat::FP32,{256,2});
            out.down_codes=tensor(bank+"down/weight",NumericFormat::U8,{256,64,32,256},TensorPlacement::Device,dimension(2,32));
            out.down_scales=tensor(bank+"down/weight_scale",NumericFormat::FP8_E4M3FN,{256,64,32,32},TensorPlacement::Device,dimension(2,32));
            out.down_multipliers=tensor(bank+"down/weight_scale_2",NumericFormat::FP32,{256});
            out.down_input_scales=tensor(bank+"down/input_scale",NumericFormat::FP32,{256});
        }
        return out;
    }
private:
    artifact::Binder& binder_;
    int ranks_;
    bool offline_controls_;
    std::shared_ptr<std::map<std::string,ShardPlacement>> shards_=std::make_shared<std::map<std::string,ShardPlacement>>();
};
} // namespace

namespace {
VisionBindings bind_vision(Binding& binding,VisionDevice device) {
    using V = VisionConfig;
    const auto tensor = [&](const std::string& name, std::initializer_list<std::uint64_t> shape) {
        return binding.tensor(native("model.visual." + name), NumericFormat::BF16,
                              shape, device==VisionDevice::Cpu?TensorPlacement::Host:TensorPlacement::PrimaryDevice);
    };
    VisionBindings out;
    out.patch_embedding = tensor("patch_embed.proj.weight",
                                 {V::hidden, 3, V::temporal_patch, V::patch, V::patch});
    out.patch_bias = tensor("patch_embed.proj.bias", {V::hidden});
    out.position_embedding = tensor("pos_embed.weight", {V::position_rows, V::hidden});
    for (int layer = 0; layer < V::layers; ++layer) {
        const auto prefix = "blocks." + std::to_string(layer) + ".";
        auto& block = out.blocks[layer];
        block.norm1_weight = tensor(prefix + "norm1.weight", {V::hidden});
        block.norm1_bias = tensor(prefix + "norm1.bias", {V::hidden});
        block.norm2_weight = tensor(prefix + "norm2.weight", {V::hidden});
        block.norm2_bias = tensor(prefix + "norm2.bias", {V::hidden});
        block.qkv = tensor(prefix + "attn.qkv.weight", {3 * V::hidden, V::hidden});
        block.qkv_bias = tensor(prefix + "attn.qkv.bias", {3 * V::hidden});
        block.projection = tensor(prefix + "attn.proj.weight", {V::hidden, V::hidden});
        block.projection_bias = tensor(prefix + "attn.proj.bias", {V::hidden});
        block.fc1 = tensor(prefix + "mlp.linear_fc1.weight", {V::intermediate, V::hidden});
        block.fc1_bias = tensor(prefix + "mlp.linear_fc1.bias", {V::intermediate});
        block.fc2 = tensor(prefix + "mlp.linear_fc2.weight", {V::hidden, V::intermediate});
        block.fc2_bias = tensor(prefix + "mlp.linear_fc2.bias", {V::hidden});
    }
    out.merger_norm_weight = tensor("merger.norm.weight", {V::hidden});
    out.merger_norm_bias = tensor("merger.norm.bias", {V::hidden});
    out.merger_fc1 = tensor("merger.linear_fc1.weight", {V::merged_hidden, V::merged_hidden});
    out.merger_fc1_bias = tensor("merger.linear_fc1.bias", {V::merged_hidden});
    out.merger_fc2 = tensor("merger.linear_fc2.weight", {V::output_hidden, V::merged_hidden});
    out.merger_fc2_bias = tensor("merger.linear_fc2.bias", {V::output_hidden});
    return out;
}
} // namespace

LoadPlan bind_model(artifact::Binder& binder,bool mtp,ProjectionStorage storage,bool early_verify,
                    bool hcx_w16,bool vision,VisionDevice vision_device,bool dflash,bool fast_decode){
    const int ranks=binder.device_count();
    if(ranks!=1 && ranks!=2 && ranks!=4)throw std::invalid_argument("Qwen4 requires one, two or four compute ranks");
    const bool packed=storage!=ProjectionStorage::Bf16;
    if(packed && ranks!=2 && ranks!=4)
        throw std::invalid_argument("Qwen4 W8 projections require TP2 or TP4");
    Binding bind(binder,fast_decode && ranks==4 && hcx_w16_storage(storage));ModelBindings model;model.ranks=ranks;model.mtp=mtp;
    model.config=artifact::bind_raw_resource(binder,"model/config.json");
    model.quantization=artifact::bind_raw_resource(binder,"model/quantization.json");
    model.tokenizer=artifact::bind_raw_resource(binder,"frontend/tiktoken.model");
    model.tokenizer_config=artifact::bind_raw_resource(binder,"frontend/tokenizer_config.json");
    model.generation_config=artifact::bind_raw_resource(binder,"frontend/generation_config.json");
    // The BF16 target-head profile reserves its extra vocabulary bytes for
    // the head and 1M KV. Its original embedding stays in mapped host RAM,
    // as in the qualified profile. W8 TP4 keeps the embedding on device.
    model.bf16_target_head=packed && binder.has_tensor("native/mtp/lm_head/weight");
    model.embedding=bind.tensor(native("model.language_model.embed_tokens.weight"),NumericFormat::BF16,{248320,2048},
        ranks==4 && !model.bf16_target_head?TensorPlacement::Device:TensorPlacement::MappedHost);
    model.head=packed && !model.bf16_target_head
        ?bind.w8("lm_head.weight",StorageLayout::VoltaW8N32K16V1,{Config::vocabulary,Config::hidden},bind.vocabulary(early_verify))
        :bind.bf16("lm_head.weight",{Config::vocabulary,Config::hidden},bind.vocabulary(early_verify));
    if(mtp && model.bf16_target_head)model.draft.head=bind.w8("mtp/lm_head/weight",
        StorageLayout::VoltaW8N32K16V1,{Config::vocabulary,Config::hidden},bind.vocabulary(early_verify));
    if(binder.has_tensor("native/lm_head/bound_index/codes")){
        const bool select=model.bf16_target_head && ranks==4 && early_verify && hcx_w16 && fast_decode;
        const auto placement=select?TensorPlacement::Device:TensorPlacement::ValidateOnly;
        if(!model.bf16_target_head)throw artifact::ArtifactError("Qwen4 head bound index requires an original BF16 target head");
        const auto shard=bind.dimension(0,4);
        HeadBoundIndexBindings index{
            bind.tensor("native/lm_head/bound_index/codes",NumericFormat::U8,{4,1940,128,32,8},placement,shard),
            bind.tensor("native/lm_head/bound_index/factors",NumericFormat::FP16,{4,1940,64,32,2},placement,shard),
            bind.tensor("native/lm_head/bound_index/row_norms",NumericFormat::FP32,{4,62080,2},placement,shard)};
        if(select)model.head_bound_index=index;
    }
    model.mixer=bind.hc("model.language_model.hyper_connection_mixer",false);
    if(hcx_w16_storage(storage)){
        const auto placement=hcx_w16?TensorPlacement::Device:TensorPlacement::ValidateOnly;
        model.hcx_w16=hcx_w16;
        model.hcx_final=bind.hcx("experimental/hcx-w16/final/",placement);
        for(int layer=0;layer<Config::layers;++layer)model.hcx_layers[layer]=bind.hcx_layer(layer,placement);
        model.hcx_draft=bind.hcx_layer(-1,placement);
        model.hcx_draft_final=bind.hcx("experimental/hcx-w16/draft/final/",placement);
    }
    if(storage==ProjectionStorage::VoltaHcxW16DraftFc){
        auto& draft=model.draft;
        const auto rank_placement=mtp?TensorPlacement::Device:TensorPlacement::ValidateOnly;
        const auto gain_placement=mtp?TensorPlacement::Host:TensorPlacement::ValidateOnly;
        draft.fc_delta=mtp;
        draft.fc_delta_down=bind.tensor("experimental/mtp4-fc-delta/down",NumericFormat::FP32,{32,2048},rank_placement);
        draft.fc_delta_up=bind.tensor("experimental/mtp4-fc-delta/up_transposed",NumericFormat::FP32,{32,2048},rank_placement);
        draft.fc_delta_gains=bind.tensor("experimental/mtp4-fc-delta/proposal_gains",NumericFormat::FP32,{3},gain_placement);
        for(const auto handle:{draft.fc_delta_down,draft.fc_delta_up,draft.fc_delta_gains}){
            const auto bytes=binder.payload(handle).data;
            for(std::size_t offset=0;offset<bytes.size();offset+=sizeof(float)){
                float value;
                std::memcpy(&value,bytes.data()+offset,sizeof(value));
                if(!std::isfinite(value))throw artifact::ArtifactError("Qwen4 FC32 requires finite factors and gains");
            }
        }
    }
    for(int layer=0;layer<40;++layer){
        const auto prefix="model.language_model.layers."+std::to_string(layer);
        auto& out=model.layers[layer];
        out.attn_hc=bind.hc(prefix+".attn_hyper_connection",true);
        out.moe_hc=bind.hc(prefix+".mlp_hyper_connection",true);
        out.moe=bind.moe(prefix+".mlp",layer,false,storage);
        if(Config::is_qsa(layer))out.attention=bind.attention(prefix+".self_attn",storage);
        else out.gdn=bind.gdn(prefix+".linear_attn",storage);
    }
    const std::string prefix="model.language_model.layers.1.ple";
    auto& ple=model.ple;
    for(int shard=0;shard<128;++shard)
        ple.shards[shard]=bind.tensor(native(prefix+".ple_embedding.ngram_embedding.shard_"+std::to_string(shard)+".weight"),NumericFormat::FP8_E4M3FN,{1250028,128},TensorPlacement::MappedHost);
    ple.multiplier=bind.tensor(native(prefix+".ple_embedding.ngram_embedding.weight_scale"),NumericFormat::FP32,{1});
    ple.hash_multipliers=bind.tensor(native(prefix+".ple_embedding.layer_multipliers"),NumericFormat::I64,{3},TensorPlacement::Host);
    ple.hash_offsets=bind.tensor(native(prefix+".ple_embedding.ngram_heads_offsets"),NumericFormat::I64,{16},TensorPlacement::Host);
    ple.hash_sizes=bind.tensor(native(prefix+".ple_embedding.ngram_heads_vocab_sizes"),NumericFormat::I64,{16},TensorPlacement::Host);
    ple.key=bind.bf16(prefix+".key_proj.weight",{8192,2048});
    ple.value=bind.bf16(prefix+".value_proj.weight",{2048,2048});
    ple.norm_key=bind.bf16(prefix+".norm_key.weight",{8192});
    ple.norm_query=bind.bf16(prefix+".norm_query.weight",{8192});
    ple.norm_conv=bind.bf16(prefix+".norm_conv.weight",{8192});
    ple.conv=bind.bf16(prefix+".conv1d.weight",{8192,1,4});
    if(mtp){
        auto& draft=model.draft;
        const auto draft_storage=mtp_projection_storage(storage);
        draft.fc_embedding=bind.projection("mtp.fc_embedding.weight",{2048,2048},{},draft_storage);
        draft.fc_hidden=bind.projection("mtp.fc_hidden.weight",{2048,2048},{},draft_storage);
        draft.norm_embedding=bind.bf16("mtp.pre_fc_norm_embedding.weight",{2048});
        draft.norm_hidden=bind.bf16("mtp.pre_fc_norm_hidden.weight",{8192});
        draft.mixer=bind.hc("mtp.hyper_connection_mixer",false);
        draft.layer.attn_hc=bind.hc("mtp.layers.0.attn_hyper_connection",true);
        draft.layer.moe_hc=bind.hc("mtp.layers.0.mlp_hyper_connection",true);
        draft.layer.attention=bind.attention("mtp.layers.0.self_attn",draft_storage);
        draft.layer.moe=bind.moe("mtp.layers.0.mlp",0,true,storage);
    }else{
        binder.validate_unconsumed_matching("native/mtp/");
        if(binder.has_tensor("experimental/moe-controls/draft"))
            bind.tensor("experimental/moe-controls/draft",NumericFormat::FP16,{4,65,128,8,16},TensorPlacement::ValidateOnly);
    }
    if(vision){model.vision_on_host=vision_device==VisionDevice::Cpu;model.vision=bind_vision(bind,vision_device);}
    else binder.validate_unconsumed_matching("native/model/visual/");
    if(dflash){
        auto& weights=model.dflash.emplace();
        weights.config=artifact::bind_raw_resource(binder,"dflash2/config.json");
        const auto configuration=binder.payload(weights.config).data;
        const auto config=nlohmann::json::parse(reinterpret_cast<const char*>(configuration.data()),
            reinterpret_cast<const char*>(configuration.data())+configuration.size());
        const auto profile=config.value("ninfer_storage_profile",std::string("original-bf16-v1"));
        if(profile=="original-bf16-v1")weights.storage=DFlashStorage::OriginalBf16;
        else if(profile=="fp8-qkvo-v1")weights.storage=DFlashStorage::Fp8Qkvo;
        else if(profile=="fp8-projections-v1")weights.storage=DFlashStorage::Fp8Projections;
        else throw artifact::ArtifactError("unsupported Qwen4 DFlash2 storage profile");
        const bool fp8_all=weights.storage==DFlashStorage::Fp8Projections;
        const auto tensor=[&](std::string name,std::initializer_list<std::uint64_t> shape){
            std::replace(name.begin(),name.end(),'.','/');
            return bind.tensor("dflash2/"+name,NumericFormat::BF16,shape,TensorPlacement::PrimaryDevice);
        };
        const auto row_shard=[&](std::string name,int rows,int columns){
            std::replace(name.begin(),name.end(),'.','/');
            if(fp8_all)return bind.qpn_fp8("dflash2/"+name,
                {std::uint64_t(rows),std::uint64_t(columns)},TensorPlacement::Device,bind.rows(rows));
            return bind.tensor("dflash2/"+name,NumericFormat::BF16,
                {std::uint64_t(rows),std::uint64_t(columns)},TensorPlacement::Device,bind.rows(rows));
        };
        const auto column_shard=[&](std::string name,int rows,int columns){
            std::replace(name.begin(),name.end(),'.','/');
            if(fp8_all)return bind.qpn_fp8("dflash2/"+name,{std::uint64_t(rows),std::uint64_t(columns)},TensorPlacement::Device,bind.columns(columns));
            return bind.tensor("dflash2/"+name,NumericFormat::BF16,{std::uint64_t(rows),std::uint64_t(columns)},TensorPlacement::Device,bind.columns(columns));
        };
        const auto attention_projection=[&](std::string name,std::initializer_list<std::uint64_t> shape){
            if(weights.storage==DFlashStorage::OriginalBf16)return tensor(std::move(name),shape);
            std::replace(name.begin(),name.end(),'.','/');
            return bind.qpn_fp8("dflash2/"+name,shape);
        };
        const auto conv_projection=[&](std::string name){
            if(!fp8_all)return tensor(std::move(name),{512,2048});
            std::replace(name.begin(),name.end(),'.','/');
            return bind.qpn_fp8("dflash2/"+name,{512,2048});
        };
        weights.feature_projection=row_shard("fc.weight",2048,10240);
        weights.context_norm=tensor("hidden_norm.weight",{2048});
        weights.output_norm=tensor("norm.weight",{2048});
        weights.selector_hidden=tensor("candidate_selector.hidden_projection.weight",{256,2048});
        weights.predecessor=tensor("candidate_selector.predecessor_codebook",{248320,256});
        weights.successor=tensor("candidate_selector.successor_codebook",{248320,256});
        for(int layer=0;layer<5;++layer){
            const auto prefix="layers."+std::to_string(layer)+".";auto& out=weights.layers[layer];
            out.query=attention_projection(prefix+"self_attn.q_proj.weight",{2048,2048});
            out.key=attention_projection(prefix+"self_attn.k_proj.weight",{256,2048});
            out.value=attention_projection(prefix+"self_attn.v_proj.weight",{256,2048});
            out.out=attention_projection(prefix+"self_attn.o_proj.weight",{2048,2048});
            out.query_norm=tensor(prefix+"self_attn.q_norm.weight",{128});
            out.key_norm=tensor(prefix+"self_attn.k_norm.weight",{128});
            out.input_norm=tensor(prefix+"input_layernorm.weight",{2048});
            out.post_norm=tensor(prefix+"post_attention_layernorm.weight",{2048});
            out.gate=row_shard(prefix+"mlp.gate_proj.weight",6144,2048);
            out.up=row_shard(prefix+"mlp.up_proj.weight",6144,2048);
            out.down=column_shard(prefix+"mlp.down_proj.weight",2048,6144);
            for(auto [name,conv]:{std::pair{"attention_conv.",&out.attention_conv},
                                 std::pair{"mlp_conv.",&out.mlp_conv}}){
                conv->projection=conv_projection(prefix+name+"kernel_projection.weight");
                conv->base=tensor(prefix+name+"base_kernel",{2,2,2048});
            }
        }
    }else binder.validate_unconsumed_matching("dflash2/");
    return {std::move(model),binder.finish()};
}
} // namespace ninfer::targets::qwen4_35b_a3b
