#include "targets/qwen4_35b_a3b/package.h"
#include "artifact/reader.h"
#include "core/paged_kv_cache.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>

namespace ninfer::targets::qwen4_35b_a3b {
namespace {
constexpr std::uint32_t page_tokens=kPagedKVPageSize;

template<class Reserve>
runtime::KvCapacityResolution resolve_capacity(const EngineOptions& options, std::size_t available,
                                              Reserve reserve) {
    const bool automatic=options.kv_capacity.mode==KvCapacityMode::Automatic;
    const auto requested=automatic?options.max_context:options.kv_capacity.explicit_tokens;
    const auto ceiling=(requested+page_tokens-1)/page_tokens;
    const auto headroom=options.kv_capacity.automatic_headroom_bytes;
    const auto minimum=reserve(1);
    if(available<headroom || available-headroom<minimum)
        throw std::invalid_argument("Qwen4 does not have enough free GPU memory for runtime and KV headroom");
    const auto budget=available-headroom;
    auto pages=ceiling;
    if(automatic && reserve(pages)>budget){
        // Reserve only a fully verified page count. The target's scratch
        // envelope changes with the chunk and score-tile geometry.
        std::uint32_t fitting=1, oversize=ceiling;
        while(oversize-fitting>1){
            const auto candidate=fitting+(oversize-fitting)/2;
            if(reserve(candidate)<=budget)fitting=candidate;
            else oversize=candidate;
        }
        pages=fitting;
    }
    const auto bytes=reserve(pages);
    if(bytes>budget)
        throw std::invalid_argument("Qwen4 runtime and complete GPU KV require "+std::to_string(bytes)+
                                    " bytes, only "+std::to_string(budget)+" are available after weights");
    return {.mode=options.kv_capacity.mode,
            .main_page_groups=pages,.maximum_main_page_groups=ceiling,.resolved_tokens=pages*page_tokens,
            .minimum_runtime_reservation_bytes=minimum,.runtime_reservation_bytes=bytes,
            .available_after_weights_bytes=available,.automatic_headroom_bytes=headroom,
            .planned_slack_bytes=available-bytes};
}
}

LoadedModel::LoadedModel(LoadPlan&& load_plan,artifact::MaterializedArtifact&& materialized,
                        ProjectionStorage storage)
    :plan(std::move(load_plan)),image(std::move(materialized)){
    if(plan.bindings.vision_on_host)host_vision=materialize_host_vision(image,*plan.bindings.vision);
    for(int rank=0;rank<plan.bindings.ranks;++rank)views.push_back(model_view(plan.bindings,image,rank,storage));
}
std::string_view LoadedModel::resource(Handle handle)const{
    const auto bytes=image.host_bytes(handle);return {reinterpret_cast<const char*>(bytes.data()),bytes.size()};
}
Loaded::Loaded(std::unique_ptr<LoadedModel> loaded_model,std::uint32_t vision_max_tokens,
               std::uint32_t vision_max_item_tokens):model(std::move(loaded_model)),
    frontend(model->resource(model->plan.bindings.tokenizer),model->resource(model->plan.bindings.tokenizer_config),
             model->resource(model->plan.bindings.generation_config),vision_max_tokens,vision_max_item_tokens){}
Instance::Instance(std::unique_ptr<Loaded> model,runtime::KvCapacityResolution resolution,
    const EngineOptions& options,ExecutionContext& execution,std::size_t weight_bytes)
    :loaded(std::move(model)),kv_capacity_resolution(resolution),request_memory(execution.primary(),0),
     capacity(options.ram_kv.gpu_tokens?options.max_context:std::min(options.max_context,resolution.resolved_tokens)),
     program(std::make_unique<Program>(loaded->model->views,execution,options,
         options.ram_kv.gpu_tokens?options.max_context:resolution.resolved_tokens,weight_bytes,loaded->model->host_vision)){}
Registered construct(const EngineOptions& options,ExecutionContext& execution,artifact::Reader& reader){
    const auto started=std::chrono::steady_clock::now();
    const auto& identity=reader.identity();
    const auto storage=projection_storage_for_weights(identity.weights_id);
    const bool packed=storage!=ProjectionStorage::Bf16;
    const bool dflash=options.speculative.backend==SpeculativeBackend::DFlash;
    const bool hybrid=options.speculative.selection_policy!=DraftSelectionPolicy::Fixed;
    const bool frozen_hybrid=hybrid && options.max_concurrency==1 &&
        options.qwen4_mtp4_long_context && reader.find("native/lm_head/bound_index/codes");
    if((options.speculative.selection_policy==DraftSelectionPolicy::Phase ||
        options.speculative.selection_policy==DraftSelectionPolicy::PhaseProbe) && !frozen_hybrid)
        throw std::invalid_argument("phase policies require indexed long-MTP TP4 with one active request");
    if(hybrid && (!dflash || !options.speculative.selection_interval))
        throw std::invalid_argument("Qwen4 adaptive proposer selection requires DFlash2-7 and a positive interval");
    if(identity.model_id!=Package::model_id || (identity.weights_id!="nvfp4" && !packed))
        throw std::invalid_argument("unregistered Qwen4 NVFP4 storage profile");
    if(execution.primary().sm()!=70 || options.pp!=1 || !options.max_concurrency || options.max_concurrency>kMaximumConcurrency || (options.max_concurrency>1 && (execution.device_count!=4 || options.enable_vision)) || options.storage_device>=0 ||
        options.esp_projection || options.volta_long_attention ||
        options.rope_mode!=RopeMode::Native || options.kv_cache!=KvCacheStorage::Int8Group64)
        throw std::invalid_argument("Qwen4 requires SM70 TP1/2/4 PP1, concurrency above one only for TP4 text, and native QSA/RoPE with INT8 group-64 KV");
    const bool ram=options.ram_kv.gpu_tokens!=0;
    if(dflash && (execution.device_count!=4 || ram || options.enable_vision ||
        options.speculative.draft_tokens!=7 || options.speculative.adaptive_mtp || options.prefill_chunk<8))
        throw std::invalid_argument("Qwen4 DFlash2 requires text TP4, seven drafts and complete GPU KV");
    if(ram){
        const auto minimum=RamKvOptions::minimum_window(options.prefill_chunk);
        if(execution.device_count!=2 || (options.enable_vision && options.vision_device!=VisionDevice::Cpu) ||
           options.ram_kv.gpu_tokens%page_tokens || options.ram_kv.gpu_tokens<minimum ||
           options.ram_kv.gpu_tokens>options.max_context || !options.ram_kv.budget_bytes)
            throw std::invalid_argument("Qwen4 RAM KV requires TP2 Text or CPU Vision, a page-aligned GPU cap covering the prefill floor, and a host archive budget");
        (void)options.ram_kv.resident_window(options.max_context,minimum);
        if(options.kv_capacity.mode==KvCapacityMode::Explicit &&
           options.kv_capacity.explicit_tokens!=options.ram_kv.gpu_tokens)
            throw std::invalid_argument("Qwen4 RAM KV capacity must equal its physical GPU token cap");
    }
    if(options.enable_vision && options.vision_device!=VisionDevice::Gpu && options.vision_device!=VisionDevice::Cpu)
        throw std::invalid_argument("Qwen4 Vision requires a GPU or CPU tower");
    const auto vision_max_tokens=options.enable_vision?options.vision_max_tokens:0U;
    const auto vision_max_item_tokens=std::min(vision_max_tokens,options.qwen4_vision_max_item_tokens);
    if(options.enable_vision && (!vision_max_item_tokens || vision_max_item_tokens>kMaximumVisionTokenBudget))
        throw std::invalid_argument("Qwen4 Vision requires a bounded per-item token budget");
    if(packed && (!options.volta_fast_decode || (execution.device_count!=2 && execution.device_count!=4)))
        throw std::invalid_argument("Qwen4 W8 projections require TP2/4 Fast Decode");
    if(options.qwen4_short_dense_attention &&
       ((execution.device_count!=4 && execution.device_count!=2) || !options.volta_fast_decode ||
        (dflash ? (!frozen_hybrid && (hybrid || options.qwen4_mtp4_draft_dense_attention || options.qwen4_mtp4_target_dense_attention)) :
         (options.speculative.backend!=SpeculativeBackend::Mtp || options.speculative.draft_tokens!=4)) ||
        (execution.device_count==2 && (!options.qwen4_hcx_w16 || options.enable_vision))))
        throw std::invalid_argument("Qwen4 short dense attention requires Volta fast decode with TP4 fixed DFlash2-7, TP4 MTP4 or text TP2 W16 MTP4");
    if(options.qwen4_mtp4_draft_dense_attention && !options.qwen4_short_dense_attention)
        throw std::invalid_argument("Qwen4 MTP4 draft dense attention requires short dense attention");
    if(options.qwen4_mtp4_target_dense_attention && !options.qwen4_short_dense_attention)
        throw std::invalid_argument("Qwen4 MTP4 target dense attention requires short dense attention");
    if(options.qwen4_df2_long_context && (!dflash || hybrid || execution.device_count!=4 ||
        options.max_concurrency!=1 || !options.qwen4_hcx_w16 || !options.volta_fast_decode ||
        options.enable_vision || options.ram_kv.gpu_tokens))
        throw std::invalid_argument("Qwen4 DF2 long context requires TP4/C1 fixed DF2-7, W16 Fast and complete text GPU KV");
    if(options.qwen4_df2_row_prefill && (!dflash || !options.qwen4_hcx_w16 ||
        execution.device_count!=4 || options.prefill_chunk<=256 || options.enable_vision))
        throw std::invalid_argument("Qwen4 row prefill requires TP4 text DF2 with W16 and chunk above 256");
    if (options.qwen4_hcx_w16 &&
        (!hcx_w16_storage(storage) || (execution.device_count!=2 && execution.device_count!=4) ||
         (execution.device_count==2 && options.enable_vision) ||
         !options.volta_fast_decode || (!dflash && (options.speculative.backend != SpeculativeBackend::Mtp ||
         options.speculative.draft_tokens != 4)))) {
        throw std::invalid_argument("Qwen4 W16 hyper-connections require the HCX W16 draft artifact, "
                                    "TP2/TP4, Volta fast decode and native MTP4 or TP4 DFlash2-7");
    }
    if (storage == ProjectionStorage::VoltaHcxW16DraftFc &&
        (execution.device_count!=4 || !options.qwen4_hcx_w16 || !options.qwen4_mtp4_draft_dense_attention ||
         options.qwen4_mtp4_target_dense_attention || !options.qwen4_mtp4_early_verify)) {
        throw std::invalid_argument("Qwen4 MTP4 FC32 requires W16 HC, draft dense attention and early verification");
    }
    const bool n8k16=storage==ProjectionStorage::VoltaW8N8K16 || packed_target_w13(storage);
    if (options.qwen4_mtp4_early_verify &&
        (!n8k16 || execution.device_count != 4 ||
         !options.use_cuda_graph || !options.volta_fast_decode || !options.qwen4_short_dense_attention ||
         (!frozen_hybrid && (options.speculative.backend != SpeculativeBackend::Mtp || options.speculative.draft_tokens != 4)) ||
         options.speculative.proposal_head != ProposalHead::Optimized)) {
        throw std::invalid_argument(
            "Qwen4 MTP4 early verification requires a Qwen4 W8 N8/K16 artifact, TP4, CUDA Graphs, "
            "Volta fast decode, short dense attention and native MTP4 with the optimized proposal head");
    }
    if (options.qwen4_mtp4_long_context &&
        (!options.qwen4_hcx_w16 || !options.qwen4_mtp4_early_verify ||
         !options.qwen4_mtp4_draft_dense_attention || options.qwen4_mtp4_target_dense_attention)) {
        throw std::invalid_argument("Qwen4 long-context MTP4 requires W16 hyper-connections, early verification "
                                    "and draft dense attention");
    }
    if(options.kv_capacity.explicit_tokens>Config::native_context ||
        options.max_context>Config::native_context || options.prefill_chunk<6 || options.prefill_chunk>Config::maximum_prefill_chunk)
        throw std::invalid_argument("Qwen4 requires native KV capacity and a 6..8192 prefill chunk");
    const auto& speculative=options.speculative;
    if(speculative.adaptive_mtp ||
        (speculative.backend==SpeculativeBackend::None && speculative.draft_tokens!=0) ||
        (speculative.backend==SpeculativeBackend::Mtp && (speculative.draft_tokens<1 || speculative.draft_tokens>5)))
        throw std::invalid_argument("Qwen4 admits None, native MTP1..5 or text TP4 DFlash2-7");
    const bool mtp=speculative.backend==SpeculativeBackend::Mtp || hybrid;
    const auto sampler_bytes=Program::sampling_reservation_bytes()*options.max_concurrency;
    std::size_t companion_reservation=0;
    if(dflash)for(int rank=0;rank<4;++rank){
        std::size_t bytes=0;
        for(std::uint32_t lane=0;lane<options.max_concurrency;++lane)
            bytes+=DFlash::persistent_bytes(rank,DFlash::attention_owner(lane,options.max_concurrency,
                options.use_cuda_graph,options.qwen4_hcx_w16));
        companion_reservation=std::max(companion_reservation,bytes);
    }
    if(dflash){
        std::size_t maximum_workspace=0;
        for(int rank=0;rank<4;++rank)maximum_workspace=std::max(maximum_workspace,DFlash::workspace_bytes(rank,options.prefill_chunk));
        companion_reservation+=maximum_workspace;
    }
    const auto reserve=[&](std::uint32_t pages){
        return plan_decoder_memory(execution.device_count,pages*page_tokens,options.prefill_chunk,mtp,
            options.qwen4_short_dense_attention,requests_short_verifier_overlap(options,execution.device_count),
            options.qwen4_mtp4_early_verify,options.qwen4_hcx_w16,options.qwen4_mtp4_draft_dense_attention,
            options.qwen4_mtp4_target_dense_attention,options.qwen4_mtp4_long_context,
            vision_max_tokens,options.volta_fast_decode,options.ram_kv,
            speculative.proposal_head==ProposalHead::Optimized,vision_max_item_tokens,options.vision_device==VisionDevice::Cpu,dflash,options.qwen4_df2_long_context).for_lanes(options.max_concurrency).total()+sampler_bytes+
            companion_reservation;
    };
    const auto resolve=[&](std::size_t available){
        if(!ram)return resolve_capacity(options,available,reserve);
        const auto geometry=plan_decoder_memory(execution.device_count,options.max_context,options.prefill_chunk,mtp,
            options.qwen4_short_dense_attention,requests_short_verifier_overlap(options,execution.device_count),
            options.qwen4_mtp4_early_verify,options.qwen4_hcx_w16,options.qwen4_mtp4_draft_dense_attention,
            options.qwen4_mtp4_target_dense_attention,options.qwen4_mtp4_long_context,
            vision_max_tokens,options.volta_fast_decode,options.ram_kv,
            speculative.proposal_head==ProposalHead::Optimized,vision_max_item_tokens,options.vision_device==VisionDevice::Cpu);
        if(geometry.ram_archive>options.ram_kv.budget_bytes/execution.device_count)
            throw std::invalid_argument("Qwen4 packed RAM KV archive exceeds the configured host budget");
        const auto bytes=geometry.total()+sampler_bytes;
        const auto headroom=options.kv_capacity.mode==KvCapacityMode::Automatic
            ?options.kv_capacity.automatic_headroom_bytes:0;
        if(headroom>available || bytes>available-headroom)
            throw std::invalid_argument("Qwen4 RAM KV runtime and headroom require "+std::to_string(bytes)+
                "+"+std::to_string(headroom)+" device bytes, only "+std::to_string(available)+" are available after weights");
        const auto pages=options.ram_kv.gpu_tokens/page_tokens;
        return runtime::KvCapacityResolution{.mode=options.kv_capacity.mode,
            .main_page_groups=pages,.maximum_main_page_groups=pages,.resolved_tokens=options.ram_kv.gpu_tokens,
            .minimum_runtime_reservation_bytes=bytes,.runtime_reservation_bytes=bytes,
            .available_after_weights_bytes=available,.automatic_headroom_bytes=headroom,.planned_slack_bytes=available-bytes};
    };
    artifact::Binder binder(reader,execution.device_count);
    auto plan=bind_model(binder,mtp,storage,options.qwen4_mtp4_early_verify,options.qwen4_hcx_w16,options.enable_vision,options.vision_device,dflash,options.volta_fast_decode);
    auto free_memory=[&](int rank){
        CUDA_CHECK(cudaSetDevice(execution.dev[rank]->device));std::size_t free=0,total=0;
        CUDA_CHECK(cudaMemGetInfo(&free,&total));return std::pair{free,total};
    };
    const auto available_runtime=[&](bool include_weights){
        auto available=std::numeric_limits<std::size_t>::max();
        for(int rank=0;rank<execution.device_count;++rank){
            const auto free=free_memory(rank).first;
            const auto fixed=include_weights?plan.materialization.device_capacity_bytes[rank]:0U;
            if(fixed>free)
                throw std::invalid_argument("Qwen4 weights do not fit on rank "+std::to_string(rank));
            available=std::min(available,free-fixed);
        }
        return available;
    };
    (void)resolve(available_runtime(true));
    artifact::LoadProgress progress{.callback=options.load_progress.callback};
    auto image=artifact::materialize(reader,plan.materialization,execution,progress.callback?&progress:nullptr);
    const auto stats=image.stats();
    for(int rank=0;rank<execution.device_count;++rank)execution.dev[rank]->synchronize();
    auto resolution=resolve(available_runtime(false));
    auto model=std::make_unique<LoadedModel>(std::move(plan),std::move(image),storage);
    const auto generation=nlohmann::json::parse(model->resource(model->plan.bindings.generation_config));
    SamplingPreset preset{.temperature=generation.value("temperature",1.0F),.top_k=generation.value("top_k",20),.top_p=generation.value("top_p",.95F)};
    auto loaded=std::make_unique<Loaded>(std::move(model),vision_max_tokens,vision_max_item_tokens);
    auto instance=std::make_unique<Instance>(std::move(loaded),resolution,options,execution,stats.per_device_capacity_bytes[0]);
    const auto geometry=instance->program->decoder_memory();
    const auto actual_reservation=geometry.total()+sampler_bytes;
    if(actual_reservation>resolution.runtime_reservation_bytes)
        throw std::logic_error("Qwen4 decoder exceeded the resolved capacity reservation");
    instance->kv_capacity_resolution.runtime_reservation_bytes=actual_reservation;
    instance->kv_capacity_resolution.planned_slack_bytes=resolution.available_after_weights_bytes-actual_reservation;
    LoadSummary summary;summary.tp=options.tp;summary.pp=1;summary.target=Package::target_key;
    summary.model_id=reader.identity().model_id;summary.weights_id=reader.identity().weights_id;
    summary.effective_max_context=Config::native_context;
    summary.upload_seconds=stats.upload_seconds;summary.artifact_bytes_read=stats.file_bytes;
    summary.host_to_device_bytes=stats.h2d_bytes;summary.peak_staging_bytes=stats.peak_staging_bytes;
    summary.tensor_count=stats.tensor_count;summary.resource_count=stats.resource_count;
    for(int rank=0;rank<execution.device_count;++rank){
        execution.dev[rank]->synchronize();const auto [free,total]=free_memory(rank);auto& row=summary.devices[rank];
        row.device=execution.dev[rank]->device;row.weights_bytes=stats.per_device_capacity_bytes[rank];
        row.kv_pool_bytes=geometry.kv;row.gdn_state_bytes=geometry.gdn;
        row.sequence_bytes=geometry.persistent+geometry.prepared+geometry.prefill_packets+geometry.kv+geometry.companion_persistent[rank]+
            (rank==0?sampler_bytes+geometry.external_features:0);
        row.workspace_bytes=geometry.workspace+geometry.ple_workspace+geometry.companion_workspace[rank]+
            (rank==0?geometry.vision_workspace:0);
        row.reserved_bytes=row.weights_bytes+row.sequence_bytes+row.workspace_bytes;
        row.free_after_startup_bytes=free;row.total_bytes=total;
        if(rank==0)instance->kv_capacity_resolution.available_after_startup_bytes=free;
    }
    summary.load_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    return {std::move(instance),std::move(summary),{preset,preset}};
}
} // namespace ninfer::targets::qwen4_35b_a3b
