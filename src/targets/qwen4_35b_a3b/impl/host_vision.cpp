#include "targets/qwen4_35b_a3b/impl/vision.h"
#include "targets/qwen4_35b_a3b/impl/model.h"
#include "artifact/materializer.h"

#include <chrono>
#include <cstring>
#include <stdexcept>

namespace ninfer::targets::qwen4_35b_a3b {
namespace {
void checkpoint(const PreparationControl& control){
    if(control.cancellation.requested())
        throw RequestError(RequestErrorKind::Cancelled,"Qwen4 CPU Vision cancelled");
    if(control.deadline!=std::chrono::steady_clock::time_point{} &&
       std::chrono::steady_clock::now()>=control.deadline)
        throw RequestError(RequestErrorKind::QueueTimeout,"Qwen4 CPU Vision deadline expired");
}
}
std::shared_ptr<const HostVisionWeights> materialize_host_vision(
    artifact::MaterializedArtifact& image,const VisionBindings& bindings){
    auto result=std::make_shared<HostVisionWeights>();
    const auto vector=[&](Handle handle,std::size_t count){
        auto bytes=image.take_host_bytes(handle);
        if(bytes.size()!=count*2)throw artifact::ArtifactError("Qwen4 CPU Vision original BF16 shape mismatch");
        std::vector<float> values(count);
        for(std::size_t i=0;i<count;++i){
            std::uint16_t word;std::memcpy(&word,bytes.data()+i*2,2);
            values[i]=ops::host_bf16_to_float(word);
        }
        return values;
    };
    const auto matrix=[&](Handle handle,int rows,int columns){
        return ops::HostLinearWeight{rows,columns,vector(handle,std::size_t(rows)*columns)};
    };
    using V=VisionConfig;
    result->patch_embedding=matrix(bindings.patch_embedding,V::hidden,V::patch_features);
    result->patch_bias=vector(bindings.patch_bias,V::hidden);
    result->position_embedding=vector(bindings.position_embedding,V::position_rows*V::hidden);
    for(int i=0;i<V::layers;++i){
        auto& block=result->blocks[i];const auto& b=bindings.blocks[i];
        block.norm1_weight=vector(b.norm1_weight,V::hidden);block.norm1_bias=vector(b.norm1_bias,V::hidden);
        block.norm2_weight=vector(b.norm2_weight,V::hidden);block.norm2_bias=vector(b.norm2_bias,V::hidden);
        block.qkv=matrix(b.qkv,3*V::hidden,V::hidden);block.qkv_bias=vector(b.qkv_bias,3*V::hidden);
        block.projection=matrix(b.projection,V::hidden,V::hidden);block.projection_bias=vector(b.projection_bias,V::hidden);
        block.fc1=matrix(b.fc1,V::intermediate,V::hidden);block.fc1_bias=vector(b.fc1_bias,V::intermediate);
        block.fc2=matrix(b.fc2,V::hidden,V::intermediate);block.fc2_bias=vector(b.fc2_bias,V::hidden);
    }
    result->merger_norm_weight=vector(bindings.merger_norm_weight,V::hidden);
    result->merger_norm_bias=vector(bindings.merger_norm_bias,V::hidden);
    result->merger_fc1=matrix(bindings.merger_fc1,V::merged_hidden,V::merged_hidden);
    result->merger_fc1_bias=vector(bindings.merger_fc1_bias,V::merged_hidden);
    result->merger_fc2=matrix(bindings.merger_fc2,V::output_hidden,V::merged_hidden);
    result->merger_fc2_bias=vector(bindings.merger_fc2_bias,V::output_hidden);
    return result;
}
std::vector<std::uint16_t> encode_host_vision(const HostVisionWeights& weights,
    std::span<const std::uint16_t> patches,std::array<int,3> grid,const PreparationControl& control){
    using V=VisionConfig;
    const auto [t,h,w]=grid;
    if(t<=0 || h<=0 || w<=0 || h%V::merge || w%V::merge ||
       std::int64_t(t)*h*w>V::maximum_merged_tokens*V::merge_area ||
       patches.size()!=std::size_t(t)*h*w*V::patch_features)
        throw std::invalid_argument("Qwen4 CPU Vision patches do not match its bounded grid");
    checkpoint(control);
    const auto positions=vision_position_controls(grid);
    std::vector<float> input(patches.size());
    for(std::size_t i=0;i<input.size();++i)input[i]=ops::host_bf16_to_float(patches[i]);
    auto x=ops::host_linear(input,weights.patch_embedding);
    std::vector<float>().swap(input);
    ops::host_add_bias(x,weights.patch_bias);
    ops::host_vision_pos_embed(x,weights.position_embedding,positions.corners,positions.weights,V::hidden);
    std::vector<std::int32_t> segments(t+1);
    for(int i=0;i<=t;++i)segments[i]=i*h*w;
    for(const auto& block:weights.blocks){
        checkpoint(control);
        auto normalized=ops::host_layer_norm(x,block.norm1_weight,block.norm1_bias,V::norm_epsilon);
        auto qkv=ops::host_linear(normalized,block.qkv);ops::host_add_bias(qkv,block.qkv_bias);
        ops::host_vision_rope(qkv,positions.axes,V::heads,V::head_dim);
        auto attended=ops::host_vision_attention(qkv,segments,V::heads,V::head_dim);
        auto projected=ops::host_linear(attended,block.projection);ops::host_add_bias(projected,block.projection_bias);
        ops::host_residual_add(x,projected);
        normalized=ops::host_layer_norm(x,block.norm2_weight,block.norm2_bias,V::norm_epsilon);
        auto up=ops::host_linear(normalized,block.fc1);ops::host_add_bias(up,block.fc1_bias);ops::host_gelu(up,false);
        auto down=ops::host_linear(up,block.fc2);ops::host_add_bias(down,block.fc2_bias);ops::host_residual_add(x,down);
    }
    checkpoint(control);
    auto normalized=ops::host_layer_norm(x,weights.merger_norm_weight,weights.merger_norm_bias,V::norm_epsilon);
    auto hidden=ops::host_linear(normalized,weights.merger_fc1);ops::host_add_bias(hidden,weights.merger_fc1_bias);ops::host_gelu(hidden,true);
    auto output=ops::host_linear(hidden,weights.merger_fc2);ops::host_add_bias(output,weights.merger_fc2_bias);
    std::vector<std::uint16_t> result(output.size());
    for(std::size_t i=0;i<output.size();++i)result[i]=ops::host_float_to_bf16(output[i]);
    checkpoint(control);return result;
}
} // namespace ninfer::targets::qwen4_35b_a3b
