#include <ninfer/targets/qwen3_6_27b/package.h>
#include <ninfer/targets/qwen3_6/frontend_resources.h>
#include <ninfer/targets/qwen3_6/prepared_prompt.h>

#include "artifact/reader.h"
#include "core/device.h"
#include "targets/qwen3_6_27b/impl/load/bindings.h"
#include "targets/qwen3_6_27b/impl/variant.h"

#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::targets::qwen3_6_27b::detail {

class LoadPlan::Impl {
public:
    Impl(WeightsProfile weights_profile_in, ArtifactLoadPlan target_plan, int tensor_parallel)
        : weights_profile(weights_profile_in), plan(std::move(target_plan)), tp(tensor_parallel) {}

    WeightsProfile weights_profile;
    ArtifactLoadPlan plan;
    int tp = 1;
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;
LoadPlan::~LoadPlan()                              = default;

const artifact::MaterializationPlan& LoadPlan::materialization() const {
    if (impl_ == nullptr) { throw std::logic_error("target load plan is empty"); }
    return impl_->plan.materialization;
}

LoadedModel::LoadedModel(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

LoadedModel::~LoadedModel() = default;

} // namespace ninfer::targets::qwen3_6_27b::detail

namespace ninfer::targets::qwen3_6_27b {
namespace {

// General-task presets published with each exact model. Keep the registrations separate even
// while their values agree so an upstream model-specific change has one obvious owner.
constexpr ModelSamplingDefaults kQwen3_6Defaults{
    .thinking     = {.temperature       = 1.0F,
                     .top_k             = 20,
                     .top_p             = 0.95F,
                     .min_p             = 0.0F,
                     .presence_penalty  = 0.0F,
                     .frequency_penalty = 0.0F},
    .non_thinking = {.temperature       = 0.7F,
                     .top_k             = 20,
                     .top_p             = 0.80F,
                     .min_p             = 0.0F,
                     .presence_penalty  = 1.5F,
                     .frequency_penalty = 0.0F},
};

constexpr ModelSamplingDefaults kQwen3_8Defaults{
    .thinking     = {.temperature       = 1.0F,
                     .top_k             = 20,
                     .top_p             = 0.95F,
                     .min_p             = 0.0F,
                     .presence_penalty  = 0.0F,
                     .frequency_penalty = 0.0F},
    .non_thinking = {.temperature       = 0.7F,
                     .top_k             = 20,
                     .top_p             = 0.80F,
                     .min_p             = 0.0F,
                     .presence_penalty  = 1.5F,
                     .frequency_penalty = 0.0F},
};

} // namespace

ModelSamplingDefaults Package::sampling_defaults(std::string_view model) {
    if (model == model_id) { return kQwen3_6Defaults; }
    if (model == qwen3_8_model_id) { return kQwen3_8Defaults; }
    throw std::runtime_error("model '" + std::string(model) +
                             "' has no sampling defaults in target package '" +
                             std::string(target_key) + "'");
}

namespace {
// NINFER_ARTIFACT_PROFILE_OVERRIDE maps a declared artifact identity to a
// supported weights profile without re-converting the container, e.g.
// "qwen3.8-27b/nvfp4=quasar-nvfp4" (comma-separated for several entries).
// Binding still validates the full storage inventory, so an artifact that does
// not match the target profile fails at load instead of silently mis-binding.
std::optional<std::string_view> override_profile_for(const std::string& needle,
                                                     const char* overrides) {
    if (overrides == nullptr) { return std::nullopt; }
    const std::string_view text{overrides};
    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::size_t comma = text.find(',', pos);
        const std::size_t end = comma == std::string_view::npos ? text.size() : comma;
        const std::size_t equals = text.find('=', pos);
        if (equals != std::string_view::npos && equals < end &&
            text.substr(pos, equals - pos) == needle) {
            return text.substr(equals + 1, end - equals - 1);
        }
        pos = end + 1;
    }
    return std::nullopt;
}
} // namespace

Package::WeightsProfile Package::resolve_weights(const artifact::ArtifactIdentity& identity) {
    const std::string needle =
        std::string(identity.model_id) + "/" + std::string(identity.weights_id);
    if (const std::optional<std::string_view> profile =
            override_profile_for(needle, std::getenv("NINFER_ARTIFACT_PROFILE_OVERRIDE"))) {
        return resolve_known_weights(identity.model_id, std::string(*profile));
    }
    return resolve_known_weights(identity.model_id, identity.weights_id);
}

Package::WeightsProfile Package::resolve_known_weights(const std::string& model,
                                                       const std::string& weights_id) {
    if (model == model_id && weights_id == "groupwise-int") {
        return WeightsProfile::Qwen36GroupwiseInt;
    }
    if (model == qwen3_8_model_id && weights_id == "groupwise-int") {
        return WeightsProfile::Qwen38GroupwiseInt;
    }
    if (model == model_id && weights_id == "nvfp4") {
        return WeightsProfile::Qwen36Nvfp4;
    }
    if (model == qwen3_8_model_id && weights_id == "nvfp4") {
        return WeightsProfile::Qwen38Nvfp4;
    }
    if (model == qwen3_8_model_id && weights_id == "quasar-nvfp4") {
        return WeightsProfile::Qwen38QuasarNvfp4;
    }
    if (model == qwen3_8_model_id && weights_id == "fp8") {
        return WeightsProfile::Qwen38Fp8;
    }
    if (model == qwen3_8_model_id && weights_id == "gguf-q4-k-m") {
        return WeightsProfile::Qwen38GgmlK;
    }
    throw std::runtime_error("artifact identity '" + model + "/" + weights_id +
                             "' is not supported by target '" + std::string(target_key) + "'");
}

Package::LoadPlan Package::plan_load(artifact::Binder& binder, const EngineOptions& options,
                                     WeightsProfile weights_profile) {
    if (binder.device_count() != options.tp * options.pp) {
        throw std::invalid_argument("artifact binder device count does not match tp * pp");
    }
    bool map_single_embedding = false;
    if (weights_profile == WeightsProfile::Qwen38QuasarNvfp4 && options.tp == 1 && options.pp == 1) {
        const int device = options.devices.empty() ? options.device : options.devices.front();
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        map_single_embedding = options.ram_kv.gpu_tokens != 0 ||
                               properties.totalGlobalMem <= 16ULL * 1024 * 1024 * 1024;
    }
    return LoadPlan(std::make_unique<LoadPlan::Impl>(
        weights_profile,
        detail::bind_artifact(binder, weights_profile, qwen3_6::startup_features(options),
                              options.tp, options.pp, map_single_embedding),
        options.tp));
}

std::unique_ptr<Package::LoadedModel>
Package::construct_loaded_model(LoadPlan&& plan, artifact::MaterializedArtifact&& materialized) {
    if (plan.impl_ == nullptr) { throw std::invalid_argument("target load plan is empty"); }
    auto impl = std::make_unique<LoadedModel::Impl>(plan.impl_->weights_profile,
                                                   std::move(plan.impl_->plan.bindings),
                                                   std::move(materialized), plan.impl_->tp);
    plan.impl_.reset();
    return std::unique_ptr<LoadedModel>(new LoadedModel(std::move(impl)));
}

Package::Frontend Package::make_frontend(const LoadedModel& model, const EngineOptions& options) {
    if (model.impl_ == nullptr) { throw std::invalid_argument("loaded model is empty"); }
    return qwen3_6::make_frontend(model.impl_->data.frontend,
                                  qwen3_6::FrontendOptions{
                                      .vision_enabled = model.impl_->data.runtime.features.vision,
                                      .max_context    = options.max_context,
                                      .vision_max_tokens = options.vision_max_tokens,
                                      .media_cache_bytes        = options.media_cache_bytes,
                                      .media_live_bytes         = options.media_live_bytes,
                                      .media_preprocess_threads = options.media_preprocess_threads,
                                  });
}

Package::SequencePlanner Package::make_sequence_planner(DeviceContext& device,
                                                        const EngineOptions& options,
                                                        WeightsProfile weights_profile) {
    return qwen3_6::make_sequence_planner<detail::Variant>(device, options, weights_profile);
}

std::unique_ptr<Package::Program>
Package::create_program(const LoadedModel& model, SequencePlan&& plan,
                        ExecutionContext& execution) {
    if (model.impl_ == nullptr) { throw std::invalid_argument("loaded model is empty"); }
    const detail::LoadedModelData& data = model.impl_->data;
    if (data.tp * data.pp != execution.device_count) {
        throw std::invalid_argument(
            "loaded model shard width does not match the execution context");
    }
    std::array<const detail::RuntimeModelView*, kMaximumExecutionDevices - 1> peers{};
    for (int rank = 1; rank < execution.device_count; ++rank) { peers[rank - 1] = &data.view(rank); }
    return qwen3_6::create_program<detail::Variant>(
        data.runtime, std::span(peers).first(execution.device_count - 1),
                                                   model.impl_->weights_profile, std::move(plan),
                                                   execution);
}

} // namespace ninfer::targets::qwen3_6_27b
