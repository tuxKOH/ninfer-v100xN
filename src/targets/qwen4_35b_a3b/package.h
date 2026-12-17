#pragma once

#include "artifact/materializer.h"
#include "runtime/engine/request_memory.h"
#include "targets/qwen4_35b_a3b/impl/program.h"

namespace ninfer::targets::qwen4_35b_a3b {

struct LoadedModel {
    LoadedModel(LoadPlan&& plan,artifact::MaterializedArtifact&& image,ProjectionStorage storage);
    std::string_view resource(Handle handle)const;
    LoadPlan plan;
    artifact::MaterializedArtifact image;
    std::vector<ModelView> views;
    std::shared_ptr<const HostVisionWeights> host_vision;
};
struct Loaded {
    Loaded(std::unique_ptr<LoadedModel> model,std::uint32_t vision_max_tokens,
           std::uint32_t vision_max_item_tokens=kMaximumVisionTokenBudget);
    std::unique_ptr<LoadedModel> model;
    Frontend frontend;
};
struct Package {
    static constexpr std::string_view model_id="qwen4-35b-a3b";
    static constexpr std::string_view target_key="qwen4_35b_a3b";
    using PreparedPrompt=qwen4_35b_a3b::PreparedPrompt;
    using OutputSession=qwen4_35b_a3b::OutputSession;
    using PublishedOutput=qwen4_35b_a3b::PublishedOutput;
    using RequestBasePlan=qwen4_35b_a3b::RequestBasePlan;
    using RequestPlan=qwen4_35b_a3b::RequestPlan;
    using Program=qwen4_35b_a3b::Program;
    static constexpr std::uint32_t media_context_limit(const EngineOptions& options) noexcept {
        return options.max_context;
    }
};
struct Instance {
    using Package=qwen4_35b_a3b::Package;
    Instance(std::unique_ptr<Loaded> loaded,runtime::KvCapacityResolution resolution,
             const EngineOptions& options,ExecutionContext& execution,std::size_t weight_bytes);
    std::unique_ptr<Loaded> loaded;
    runtime::KvCapacityResolution kv_capacity_resolution;
    runtime::RequestMemory request_memory;
    const std::uint32_t capacity;
    std::unique_ptr<Program> program;
};
struct Registered {
    std::unique_ptr<Instance> instance;
    LoadSummary load;
    ModelSamplingDefaults sampling_defaults;
};
Registered construct(const EngineOptions& options,ExecutionContext& execution,artifact::Reader& reader);

} // namespace ninfer::targets::qwen4_35b_a3b
