#include "ninfer/ops/gated_rmsnorm.h"
#include "ops/norm_test_common.h"
#include "ops/quantized_weight.h"
#include "ops/a16_host.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::norm;

namespace {

constexpr ReductionCriterion gated_rmsnorm_bf16_criterion() {
    return {/*relative_l2*/ 1.85e-3, /*gross_absolute*/ 4.5e-5,
            /*gross_relative_to_max_reference*/ 2.8e-3};
}

std::vector<double> gated_rmsnorm_oracle(const std::vector<float>& input,
                                         const std::vector<float>& weight,
                                         const std::vector<float>& gate, const Shape& shape,bool sigmoid_gate) {
    std::vector<double> output(input.size());
    const auto row_count = static_cast<std::int64_t>(shape.rows) * shape.tokens;
    for (std::int64_t row = 0; row < row_count; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * shape.d;
        double sum_squares     = 0.0;
        for (std::int32_t column = 0; column < shape.d; ++column) {
            const double value = input[base + column];
            sum_squares += value * value;
        }
        const double inverse = 1.0 / std::sqrt(sum_squares / static_cast<double>(shape.d) + kEps);
        for (std::int32_t column = 0; column < shape.d; ++column) {
            const double gate_value = gate[base + column];
            const double silu       = (sigmoid_gate?1.:gate_value) / (1.0 + std::exp(-gate_value));
            output[base + column]   = static_cast<double>(input[base + column]) * inverse *
                                    static_cast<double>(weight[column]) * silu;
        }
    }
    return output;
}

int run_case(const char* label, const Shape& shape, std::uint32_t seed, float input_scale = 4.0F,
             bool bf16x2_unaligned = false,bool sigmoid_gate=false) {
    const std::size_t count = shape.elements();
    std::vector<float> input(count), weight(shape.d), gate(count);
    fill_uniform(input, seed, -input_scale, input_scale);
    fill_uniform(weight, seed + 1U, 0.25F, 1.75F);
    fill_uniform(gate, seed + 2U, -5.0F, 5.0F);
    round_to_bf16(input);
    round_to_bf16(weight);
    round_to_bf16(gate);
    const std::vector<double> reference = gated_rmsnorm_oracle(input, weight, gate, shape,sigmoid_gate);

    DeviceInput device_input  = make_input(input, bf16x2_unaligned);
    DeviceInput device_weight = make_input(weight, bf16x2_unaligned);
    DeviceInput device_gate   = make_input(gate, bf16x2_unaligned);
    const std::size_t leading = bf16x2_unaligned ? sizeof(std::uint16_t) : 0;
    GuardedDeviceBuffer output(leading + count * sizeof(std::uint16_t));
    output.fill(0xff);
    void* output_data = static_cast<std::uint8_t*>(output.data()) + leading;

    Tensor input_tensor = tensor_for(device_input.data, shape);
    Tensor weight_tensor(device_weight.data, DType::BF16, {shape.d});
    Tensor gate_tensor   = tensor_for(device_gate.data, shape);
    Tensor output_tensor = tensor_for(output_data, shape);
    ops::gated_rmsnorm(input_tensor, weight_tensor, gate_tensor, kEps, sigmoid_gate?ops::GatedNormActivation::Sigmoid:ops::GatedNormActivation::Silu, output_tensor, nullptr);
    cuda_synchronize();

    int failures = verify_reduction(label, from_device_bf16(output_data, count), reference,
                                    gated_rmsnorm_bf16_criterion());
    failures += verify_output_storage(std::string(label) + " output", output, bf16x2_unaligned);
    const auto bf16_output = from_device<std::uint16_t>(output_data, count);
    std::vector<std::uint16_t> expected_image(count);
    for (std::size_t i = 0; i < count; ++i) {
        expected_image[i] = quantized_weight::detail::f32_to_f16(bf16_to_f32(bf16_output[i]));
    }
    output.fill(0xff);
    output_tensor.dtype = DType::FP16;
    ops::gated_rmsnorm(input_tensor, weight_tensor, gate_tensor, kEps, sigmoid_gate?ops::GatedNormActivation::Sigmoid:ops::GatedNormActivation::Silu, output_tensor, nullptr);
    cuda_synchronize();
    const auto image_bits = from_device<std::uint16_t>(output_data, count);
    std::vector<double> image(count);
    for (std::size_t i = 0; i < count; ++i) {
        image[i] = quantized_weight::detail::f16_to_f32(image_bits[i]);
    }
    failures += verify_reduction((std::string(label) + " FP16 image FP64 oracle").c_str(), image,
                                  reference, gated_rmsnorm_bf16_criterion());
    failures += verify_exact((std::string(label) + " exact BF16-to-FP16 image").c_str(),
                               image_bits, expected_image);
    failures += verify_output_storage(std::string(label) + " FP16 image output", output,
                                       bf16x2_unaligned);
    failures += verify_preserved(std::string(label) + " preserves input", device_input);
    failures += verify_preserved(std::string(label) + " preserves weight", device_weight);
    failures += verify_preserved(std::string(label) + " preserves gate", device_gate);
    return failures;
}

int run_fp16_case(int heads,int tokens,float amplitude=4.F){
    const Shape shape{128,heads,tokens};const auto count=shape.elements();
    std::vector<float> input(count),weight(128),gate(count);
    fill_uniform(input,1801,-amplitude,amplitude);fill_uniform(weight,1802,.25F,1.75F);fill_uniform(gate,1803,-5.F,5.F);
    round_to_a16(input,true);round_to_bf16(weight);round_to_a16(gate,true);
    auto dx=to_device_a16(input,true),dw=to_device_bf16(weight),dz=to_device_a16(gate,true);
    GuardedDeviceBuffer output(count*2);
    Tensor x(dx.p,DType::FP16,{128,heads,tokens}),w(dw.p,DType::BF16,{128});
    Tensor z(dz.p,DType::FP16,{128,heads,tokens}),out(output.data(),DType::FP16,{128,heads,tokens});
    cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t executable;
    cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"FP16 gated norm stream");cuda_synchronize();
    cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"FP16 gated norm capture");
    ops::gated_rmsnorm(x,w,z,kEps,ops::GatedNormActivation::Sigmoid,out,stream);
    cuda_check(cudaStreamEndCapture(stream,&graph),"FP16 gated norm capture end");
    cuda_check(cudaGraphInstantiate(&executable,graph,0),"FP16 gated norm instantiate");
    int failures=0;
    for(int replay=0;replay<2;++replay){
        if(replay){
            for(auto& value:input)value=-value;for(auto& value:gate)value=-value;
            std::vector<std::uint16_t> bits(count);
            for(std::size_t i=0;i<count;++i)bits[i]=a16_bits(input[i],true);dx.copy_from_host(bits.data(),count*2);
            for(std::size_t i=0;i<count;++i)bits[i]=a16_bits(gate[i],true);dz.copy_from_host(bits.data(),count*2);
            cuda_synchronize();
        }
        cuda_check(cudaGraphLaunch(executable,stream),"FP16 gated norm replay");cuda_synchronize(stream);
        failures+=verify_reduction("FP16 inputs / BF16 weight sigmoid norm FP64",from_device_a16(out.data,count,true),
            gated_rmsnorm_oracle(input,weight,gate,shape,true),{1./1024,1e-6,2./1024});
        failures+=output.verify_guards("FP16 gated norm output");
    }
    cuda_check(cudaGraphExecDestroy(executable),"FP16 gated norm exec destroy");cuda_check(cudaGraphDestroy(graph),"FP16 gated norm destroy");
    cuda_check(cudaStreamDestroy(stream),"FP16 gated norm stream destroy");return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    failures += run_case("gated_rmsnorm [128,48,1]", {128, 48}, 1401U);
    failures += run_case("gated_rmsnorm [128,48,48]", {128, 48, 48}, 1406U);
    failures += run_case("gated_rmsnorm [128,32,7]", {128, 32, 7}, 1402U);
    failures += run_case("gated_rmsnorm [128,32,128]", {128, 32, 128}, 1403U);
    failures += run_case("gated_rmsnorm near-zero [128,32]", {128, 32}, 1404U, 1.0e-5F);
    failures += run_case("gated_rmsnorm unaligned [128,48]", {128, 48}, 1405U, 4.0F, true);
    for (int tokens : {1, 5, 8}) {
        failures += run_case("gated_rmsnorm TP4 [128,12,T]", {128, 12, tokens}, 1500U + tokens);
    }
    failures += run_case("gated_rmsnorm TP4 near-zero [128,12,5]", {128, 12, 5}, 1510U, 1.0e-5F);
    failures += run_case("gated_rmsnorm generic [65,12,5]", {65, 12, 5}, 1511U);
    failures += run_case("gated_rmsnorm CTA256 [512,12]", {512, 12}, 1512U);
    failures += run_case("gated_rmsnorm CTA512 [4096,3]", {4096, 3}, 1513U);
    for(int heads:{8,16,32})for(int width:{1,5,6,1024})
        failures+=run_case("native Qwen4 sigmoid gated norm",{128,heads,width},1601U,4.F,false,true);
    for(int heads:{8,16,32})for(int width:{1,5,6,1024})failures+=run_fp16_case(heads,width);
    failures+=run_fp16_case(8,6,1e-5F);
    std::cout << (failures ? "FAIL" : "OK") << " gated_rmsnorm\n";
    return failures ? 1 : 0;
}
