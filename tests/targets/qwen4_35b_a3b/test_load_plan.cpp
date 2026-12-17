#include "targets/qwen4_35b_a3b/impl/model.h"
#include "targets/qwen4_35b_a3b/package.h"
#include <ninfer/targets/qwen3_6_27b/package.h>
#include <ninfer/targets/qwen3_6_35b_a3b/package.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace ninfer;
namespace qwen4=ninfer::targets::qwen4_35b_a3b;
namespace {
const artifact::DeviceMaterialization& placed(const artifact::MaterializationPlan& plan,
                                             artifact::ObjectHandle handle,int rank){
    for(const auto& object:plan.device_objects)if(object.object.index==handle.index && object.device==rank)return object;
    throw std::runtime_error("missing per-rank object");
}
void require(bool condition,const char* label){if(!condition)throw std::runtime_error(label);}
void check_dimension(const artifact::MaterializationPlan& plan,artifact::ObjectHandle handle,
                     int ranks,std::uint64_t outer,std::uint64_t row_bytes){
    for(int rank=0;rank<ranks;++rank){
        const auto& object=placed(plan,handle,rank);
        const auto width=row_bytes/ranks;
        require(object.bytes==outer*width,"intermediate shard has wrong resident extent");
        if(ranks==1){require(object.copies.empty(),"TP1 unexpectedly slices its expert bank");continue;}
        require(object.copies.size()==1,"single interior slice expands its row count");
        const auto& copy=object.copies[0];
        require(copy.source_offset==width*rank && copy.dest_offset==0 && copy.bytes==width &&
                copy.repetitions==outer && copy.source_stride==row_bytes,
                "intermediate shard changes original code/scale/parent correspondence");
    }
}
void check_replicated(const artifact::MaterializationPlan& plan,artifact::ObjectHandle handle,
                      int ranks,std::uint64_t bytes){
    for(int rank=0;rank<ranks;++rank){
        const auto& object=placed(plan,handle,rank);
        require(object.bytes==bytes && object.copies.empty(),"original expert control is not replicated");
    }
}

void check_vision(const artifact::Reader& reader, const qwen4::LoadPlan& load,
                  bool enabled) {
    const auto& plan = load.materialization;
    require(load.bindings.vision.has_value() == enabled, "incorrect Vision binding ownership");
    const auto visual = [&](artifact::ObjectHandle handle) {
        const auto* tensor = std::get_if<artifact::TensorDescriptor>(&reader.objects()[handle.index]);
        return tensor && tensor->name.starts_with("native/model/visual/") ? tensor : nullptr;
    };
    std::size_t tensors = 0;
    std::uint64_t bytes = 0;
    for (const auto& object : plan.device_objects) {
        if (const auto* source = visual(object.object)) {
            require(object.device == 0 && object.copies.empty() &&
                    source->format == artifact::NumericFormat::BF16 &&
                    object.bytes == source->bytes, "Vision requires complete original BF16 tensors on rank 0");
            ++tensors;
            bytes += object.bytes;
        }
    }
    for (const auto& object : plan.host_objects) {
        require(visual(object.object) == nullptr, "Vision tensor allocated on host");
    }
    require(tensors == (enabled ? 333 : 0) && bytes == (enabled ? 893142496ULL : 0),
            "unexpected Vision tensor inventory");
}

}
int main(){
    const char* path=std::getenv("NINFER_QWEN4_ARTIFACT");
    if(!path || !*path){std::cout<<"SKIP: select real Qwen4 artifact\n";return 77;}
    try{
        EngineOptions limits;
        limits.max_context=1048576;limits.prefill_chunk=1024;
        limits.ram_kv.gpu_tokens=131072;limits.speculative.draft_tokens=4;
        require(qwen4::Package::media_context_limit(limits)==1048576,
                "Qwen4 inherited the Text1D dense-media floor");
        require(targets::qwen3_6_27b::Package::media_context_limit(limits)==9212 &&
                targets::qwen3_6_35b_a3b::Package::media_context_limit(limits)==9212,
                "Qwen3.6 lost its early dense-media admission limit");
        limits.max_context=4096;
        require(targets::qwen3_6_27b::Package::media_context_limit(limits)==4096,
                "dense-media limit exceeds logical context");
        limits.ram_kv={};limits.max_context=262144;
        require(targets::qwen3_6_27b::Package::media_context_limit(limits)==262144 &&
                qwen4::Package::media_context_limit(limits)==262144,
                "complete GPU KV inherited a dense-media floor");
        artifact::Reader reader(path);
        const auto& identity=reader.identity();
        const auto storage=qwen4::projection_storage_for_weights(identity.weights_id);
        const bool packed=storage!=qwen4::ProjectionStorage::Bf16;
        const bool packed_w13=qwen4::packed_target_w13(storage);
        const bool packed_draft_w2=qwen4::packed_draft_w2(storage);
        require(identity.model_id=="qwen4-35b-a3b" && (identity.weights_id=="nvfp4" || packed),
                "expected a registered Qwen4 artifact");
        const bool fc32=storage==qwen4::ProjectionStorage::VoltaHcxW16DraftFc;
        const auto widths=packed && !fc32?std::vector<int>{2,4}:
            packed?std::vector<int>{4}:std::vector<int>{1,2,4};
        for(int ranks:widths)for(bool mtp:{false,true}){
            const bool hcx=qwen4::hcx_w16_storage(storage) && mtp;
            artifact::Binder binder(reader,ranks);const auto load=qwen4::bind_model(binder,mtp,storage,packed_w13 && mtp,hcx);
            const auto& plan=load.materialization;const auto& model=load.bindings;
            check_vision(reader, load, false);
            if(hcx){
                const auto check_hcx=[&](const qwen4::HcBindings& hc){
                    check_replicated(plan,hc.norm,ranks,8192*2);
                    check_dimension(plan,hc.down,ranks,1,4ULL*524288*2);
                    check_dimension(plan,hc.up,ranks,1,4ULL*524288*2);
                    check_dimension(plan,hc.injection,ranks,1,4ULL*8192*2);
                };
                check_hcx(model.hcx_final);
                check_hcx(model.hcx_draft_final);
                for(int layer=0;layer<qwen4::Config::layers;++layer){
                    const auto& hc=model.hcx_layers[layer];
                    check_hcx(hc.moe);
                    if(layer>=2)check_hcx(hc.attention);
                    if(ranks==2)for(const auto& object:plan.device_objects)
                        require(object.object.index!=hc.projection_codes.index &&
                            object.object.index!=hc.projection_scales.index,
                            "TP2 W16 must not allocate the TP4 fused projection banks");
                }
            }
            if(storage==qwen4::ProjectionStorage::VoltaHcxW16DraftFc){
                require(model.draft.fc_delta==mtp,"FC32 materialization must follow native MTP ownership");
                if(mtp){
                    check_replicated(plan,model.draft.fc_delta_down,ranks,32*2048*4);
                    check_replicated(plan,model.draft.fc_delta_up,ranks,32*2048*4);
                    const auto gains=std::find_if(plan.host_objects.begin(),plan.host_objects.end(),[&](const auto& object){
                        return object.object.index==model.draft.fc_delta_gains.index;
                    });
                    require(gains!=plan.host_objects.end() && !gains->device_readable,"FC32 gains must be host-owned");
                }
            }
            for(const auto& layer:model.layers){
                const auto& moe=layer.moe;
                const auto experts=packed_w13?256:256*2;
                const auto rows=packed_w13?2*512:512;
                check_dimension(plan,moe.gate_up_codes,ranks,experts,rows*1024);
                check_dimension(plan,moe.gate_up_scales,ranks,experts,rows*128);
                check_replicated(plan,moe.gate_up_multipliers,ranks,256*2*4);
                check_replicated(plan,moe.gate_up_input_scales,ranks,256*2*4);
                check_dimension(plan,moe.down_codes,ranks,256*64,32*256);
                check_dimension(plan,moe.down_scales,ranks,256*64,32*32);
                check_replicated(plan,moe.down_multipliers,ranks,256*4);
                check_replicated(plan,moe.down_input_scales,ranks,256*4);
                for(int rank=0;rank<ranks;++rank){
                    require(placed(plan,moe.shared_gate_projection,rank).bytes==512ULL*2048*2/ranks,
                            "shared gate intermediate shard differs");
                    require(placed(plan,moe.shared_up_projection,rank).bytes==512ULL*2048*2/ranks,
                            "shared up intermediate shard differs");
                    require(placed(plan,moe.shared_down,rank).bytes==512ULL*2048*2/ranks,
                            "shared down intermediate shard differs");
                }
            }
            if(mtp){
                const auto& moe=model.draft.layer.moe;
                check_dimension(plan,moe.down_codes,ranks,256*2048,512*2);
                if(packed_draft_w2){
                    const auto& down=std::get<artifact::TensorDescriptor>(reader.objects()[moe.down_codes.index]);
                    require(down.name=="native/mtp/layers/0/mlp/experts/down_proj_fp16_k4pair" &&
                            down.format==artifact::NumericFormat::U8 &&
                            down.shape==std::vector<std::uint64_t>{256,2048,64,16},
                            "packed draft W2 requires complete rank-local K4 register pairs");
                }
                for(int rank=0;rank<ranks;++rank){
                    const auto& gate_up=placed(plan,moe.gate_up_codes,rank);
                    require(gate_up.bytes==256ULL*1024*2048*2/ranks,"MTP gate/up shard extent differs");
                    if(ranks==1){require(gate_up.copies.empty(),"TP1 slices MTP gate/up");continue;}
                    require(gate_up.copies.size()==512,"MTP gate/up needs two local ranges per expert");
                    const std::uint64_t width=512/ranks,row_bytes=2048*2;
                    for(int expert=0;expert<256;++expert)for(int parent=0;parent<2;++parent){
                        const auto& copy=gate_up.copies[expert*2+parent];
                        require(copy.source_offset==(expert*1024ULL+parent*512+rank*width)*row_bytes &&
                                copy.dest_offset==(expert*2ULL+parent)*width*row_bytes &&
                                copy.bytes==width*row_bytes && copy.repetitions==1,
                                "MTP gate/up ranges change their expert or parent order");
                    }
                }
            }
            for(int layer=0;layer<40;++layer){
                if(!qwen4::Config::is_qsa(layer))continue;
                const auto& attention=model.layers[layer].attention;
                for(int rank=0;rank<ranks;++rank){
                    const auto& key=placed(plan,attention.k,rank);
                    const auto& query=placed(plan,attention.q,rank);
                    const std::uint64_t row_bytes=packed?2048+16*2:2048*2;
                    require(key.bytes==std::uint64_t(ranks==1?512:256)*row_bytes,"incorrect KV head residency");
                    require(query.bytes==std::uint64_t(8192/ranks)*row_bytes,"incorrect paired query/gate head shard");
                    if(ranks>1){
                        const auto first_head=ranks==4?rank/2:rank;
                        require(key.copies.size()==(packed?2:1) &&
                            key.copies[0].source_offset==std::uint64_t(first_head)*256*(packed?2048:row_bytes),
                            "TP4 KV repetition differs from owning query head group");
                    }
                }
            }
            std::uint64_t host_bytes=0,mapped_bytes=0;
            for(const auto& object:plan.host_objects){
                const auto& descriptor=reader.objects()[object.object.index];
                if(const auto* tensor=std::get_if<artifact::TensorDescriptor>(&descriptor)){
                    host_bytes+=tensor->bytes;if(object.device_readable)mapped_bytes+=tensor->bytes;
                }
            }
            const bool device_embedding=ranks==4 && !model.bf16_target_head;
            require(mapped_bytes==20480458752ULL+(device_embedding?0:248320ULL*2048*2),"PLE or embedding mapped host storage differs from original words");
            if(device_embedding)check_replicated(plan,model.embedding,ranks,248320ULL*2048*2);
            if(ranks>1){
                std::vector<bool> seen(248320,false);
                const bool early=packed_w13 && mtp;
                const auto boundaries=qwen4::Config::head_boundaries(ranks,early);
                const int bands=ranks==2 || early?3:2;
                for(int rank=0;rank<ranks;++rank){
                    const auto& head=placed(plan,model.head,rank);
                    const bool packed_head=packed && !model.bf16_target_head;
                    const std::uint64_t row_bytes=packed_head?2048+16*2:2048*2;
                    require(head.bytes==248320ULL/ranks*row_bytes &&
                        head.copies.size()==std::size_t(bands*(packed_head?2:1)),
                        "balanced head has incorrect size or row ranges");
                    if(model.draft.head){
                        const auto& draft_head=placed(plan,*model.draft.head,rank);
                        require(draft_head.bytes==248320ULL/ranks*(2048+16*2) &&
                                draft_head.copies.size()==std::size_t(bands*2),
                                "independent MTP head does not retain its W8 row shards");
                    }
                    int row=0;
                    for(int band=0;band<bands;++band){
                        const int first=boundaries[band], count=(boundaries[band+1]-first)/ranks;
                        require(count%32==0 && (first+rank*count)%32==0,
                            "balanced head slices must cover complete W8 N32 tiles");
                        for(int i=0;i<count;++i,++row){
                            const int expected=first+rank*count+i;
                            const int token=qwen4::Config::head_token(rank,row,ranks,early);
                            require(token==expected && !seen[token],"balanced vocabulary does not cover distinct original rows");
                            require(qwen4::Config::head_rank(token,ranks,early)==rank &&
                                qwen4::Config::head_row(token,ranks,early)==row,"balanced vocabulary inverse differs");
                            seen[token]=true;
                        }
                    }
                }
                require(std::all_of(seen.begin(),seen.end(),[](bool v){return v;}),"balanced vocabulary omits source rows");
            }
            const std::uint64_t fc_gain_bytes=model.draft.fc_delta?3*sizeof(float):0;
            require(host_bytes==mapped_bytes+(3+16+16)*8+fc_gain_bytes,"unexpected model host tensor retention");
            std::cout<<"Qwen4 original-word load plan ranks="<<ranks<<" mtp="<<mtp<<" host="<<host_bytes;
            for(int rank=0;rank<ranks;++rank)std::cout<<" rank"<<rank<<"="<<plan.device_capacity_bytes[rank];
            std::cout<<'\n';
        }
        if(qwen4::hcx_w16_storage(storage)){
            for(bool fast:{false,true})for(int ranks:{2,4}){
                artifact::Binder control_binder(reader,ranks);
                const auto control=qwen4::bind_model(control_binder,true,storage,true,true,false,
                    VisionDevice::Gpu,false,fast);
                const bool indexed=control_binder.has_tensor("native/lm_head/bound_index/codes");
                const bool select_index=indexed && ranks==4 && fast && control.bindings.bf16_target_head;
                require(control.bindings.head_bound_index.has_value()==select_index,
                        "head bound index selection differs from TP4 greedy-capable startup profile");
                if(select_index){
                    const auto& index=*control.bindings.head_bound_index;
                    check_dimension(control.materialization,index.codes,4,1,4ULL*62080*2048/2);
                    check_dimension(control.materialization,index.factors,4,1,4ULL*62080*64*4);
                    check_dimension(control.materialization,index.row_norms,4,1,4ULL*62080*2*4);
                }
                const auto check_controls=[&](const qwen4::MoeBindings& moe,const char* name){
                    const bool available=control_binder.has_tensor(name);
                    const bool selected=fast && ranks==4 && available;
                    require(moe.control_instruction.has_value()==selected,"offline control selection differs from startup compute profile");
                    if(!selected)return;
                    check_dimension(control.materialization,*moe.control_instruction,4,1,4ULL*65*128*8*16*2);
                    for(const auto& object:control.materialization.device_objects)
                        require(object.object.index!=moe.router.index && object.object.index!=moe.shared_gate.index &&
                                object.object.index!=moe.shared_gate_projection.index && object.object.index!=moe.shared_up_projection.index,
                                "offline controls retain a duplicate GPU image");
                    for(auto handle:{moe.router,moe.shared_gate,moe.shared_gate_projection,moe.shared_up_projection}){
                        const auto& host=control.materialization.host_objects;
                        require(std::any_of(host.begin(),host.end(),[&](const auto& object){
                            return object.object.index==handle.index && !object.device_readable;
                        }),"offline controls fail to retain original BF16 host source");
                    }
                };
                for(int layer=0;layer<40;++layer){
                    const auto name="experimental/moe-controls/layers/"+std::to_string(layer);
                    check_controls(control.bindings.layers[layer].moe,name.c_str());
                }
                check_controls(control.bindings.draft.layer.moe,"experimental/moe-controls/draft");
            }
        }
        artifact::Binder vision_binder(reader, 4);
        const auto vision = qwen4::bind_model(vision_binder, true, storage, packed_w13, false, true);
        check_vision(reader, vision, true);
        for(int ranks:{2,4}){
        artifact::Binder cpu_binder(reader,ranks);
        const auto cpu=qwen4::bind_model(cpu_binder,true,storage,packed_w13,false,true,VisionDevice::Cpu);
        require(cpu.bindings.vision && cpu.bindings.vision_on_host,"CPU Vision bindings not retained");
        std::uint64_t visual_bytes=0;std::size_t visual_tensors=0;
        for(const auto& object:cpu.materialization.device_objects){
            const auto& descriptor=reader.objects()[object.object.index];
            if(const auto* tensor=std::get_if<artifact::TensorDescriptor>(&descriptor))
                require(!tensor->name.starts_with("native/model/visual/"),"CPU tower retained a GPU weight");
        }
        for(const auto& object:cpu.materialization.host_objects){
            const auto* tensor=std::get_if<artifact::TensorDescriptor>(&reader.objects()[object.object.index]);
            if(tensor && tensor->name.starts_with("native/model/visual/")){
                require(tensor->format==artifact::NumericFormat::BF16,"CPU Vision changed original weight format");
                visual_bytes+=tensor->bytes;++visual_tensors;
            }
        }
        require(visual_tensors==333 && visual_bytes==893142496ULL,"CPU Vision omitted original tower tensors");
        }

        std::cout<<"PASS Qwen4 real artifact binding/intermediate TP/query-KV ownership/host and Vision placement\n";
        return 0;
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
