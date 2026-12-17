#include "ninfer/ops/rmsnorm.h"
#include "ops/a16_host.h"
#include "ops/norm_test_common.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::norm;

namespace {

constexpr ReductionCriterion rmsnorm_bf16_criterion() {
    return {/*relative_l2*/ 1.85e-3, /*gross_absolute*/ 1.0e-5,
            /*gross_relative_to_max_reference*/ 3.4e-3};
}

std::vector<double> rmsnorm_oracle(const std::vector<float>& input,
                                   const std::vector<float>& weight, const Shape& shape,
                                   bool unit_offset) {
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
            const double gain     = static_cast<double>(weight[column]) + (unit_offset ? 1.0 : 0.0);
            output[base + column] = static_cast<double>(input[base + column]) * inverse * gain;
        }
    }
    return output;
}

int run_case(const char* label, const Shape& shape, bool unit_offset, std::uint32_t seed,
             float input_scale = 4.0F, bool bf16x2_unaligned = false) {
    const std::size_t count = shape.elements();
    std::vector<float> input(count), weight(shape.d);
    fill_uniform(input, seed, -input_scale, input_scale);
    fill_uniform(weight, seed + 1U, unit_offset ? -0.5F : 0.25F, unit_offset ? 0.5F : 1.75F);
    round_to_bf16(input);
    round_to_bf16(weight);
    const std::vector<double> reference = rmsnorm_oracle(input, weight, shape, unit_offset);

    DeviceInput device_input  = make_input(input, bf16x2_unaligned);
    DeviceInput device_weight = make_input(weight, bf16x2_unaligned);
    const std::size_t leading = bf16x2_unaligned ? sizeof(std::uint16_t) : 0;
    GuardedDeviceBuffer output(leading + count * sizeof(std::uint16_t));
    output.fill(0xff);
    void* output_data = static_cast<std::uint8_t*>(output.data()) + leading;

    Tensor input_tensor = tensor_for(device_input.data, shape);
    Tensor weight_tensor(device_weight.data, DType::BF16, {shape.d});
    Tensor output_tensor = tensor_for(output_data, shape);
    ops::rmsnorm(input_tensor, weight_tensor, kEps, unit_offset, output_tensor, nullptr);
    cuda_synchronize();

    int failures = verify_reduction(label, from_device_bf16(output_data, count), reference,
                                    rmsnorm_bf16_criterion());
    failures += verify_output_storage(std::string(label) + " output", output, bf16x2_unaligned);
    failures += verify_preserved(std::string(label) + " preserves input", device_input);
    failures += verify_preserved(std::string(label) + " preserves weight", device_weight);
    return failures;
}

int run_four_streams() {
    constexpr int dimension = 2048, streams = 4, tokens = 5;
    constexpr std::size_t count = dimension * streams * tokens;
    std::array<std::vector<float>, streams> gains;
    std::array<DeviceInput, streams> gain_inputs;
    std::array<Tensor, streams> weights;
    for (int stream = 0; stream < streams; ++stream) {
        gains[stream].resize(dimension);
        fill_uniform(gains[stream], 20261 + stream, -.5F, .5F);
        round_to_bf16(gains[stream]);
        gain_inputs[stream] = make_input(gains[stream], false);
        weights[stream] = Tensor(gain_inputs[stream].data, DType::BF16, {dimension});
    }
    DeviceBuffer input(count * sizeof(std::uint16_t));
    GuardedDeviceBuffer output(input.bytes);
    Tensor source(input.p, DType::FP16, {dimension, streams, tokens});
    Tensor destination(output.data(), DType::FP16, {dimension, streams, tokens});
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t replay;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "four-stream RMSNorm stream");
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "four-stream RMSNorm capture");
    ops::rmsnorm_four_streams(source, weights, kEps, destination, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "four-stream RMSNorm end capture");
    cuda_check(cudaGraphInstantiate(&replay, graph, 0), "four-stream RMSNorm instantiate");
    int failures = 0;
    std::vector<float> values(count);
    std::vector<std::uint16_t> words(count);
    for (unsigned seed : {1421U, 1422U}) {
        fill_uniform(values, seed, -4.F, 4.F);
        round_to_a16(values, true);
        for (std::size_t i = 0; i < count; ++i) words[i] = a16_bits(values[i], true);
        cuda_check(cudaMemcpyAsync(input.p, words.data(), input.bytes, cudaMemcpyHostToDevice, stream),
                   "four-stream RMSNorm input");
        cuda_check(cudaGraphLaunch(replay, stream), "four-stream RMSNorm replay");
        cuda_synchronize(stream);
        const auto actual = from_device_a16(output.data(), count, true);
        for (int row = 0; row < streams * tokens; ++row) {
            const auto first = row * dimension;
            const std::vector<float> x(values.begin() + first, values.begin() + first + dimension);
            const std::vector<double> y(actual.begin() + first, actual.begin() + first + dimension);
            failures += verify_reduction("four-stream RMSNorm FP64", y,
                rmsnorm_oracle(x, gains[row % streams], {dimension, 1}, true),
                {.0004, .00001, .0006});
        }
    }
    failures += output.verify_guards("four-stream RMSNorm output");
    cuda_check(cudaGraphExecDestroy(replay), "four-stream RMSNorm destroy replay");
    cuda_check(cudaGraphDestroy(graph), "four-stream RMSNorm destroy graph");
    cuda_check(cudaStreamDestroy(stream), "four-stream RMSNorm destroy stream");
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    failures += run_case("rmsnorm offset [5120,1]", {5120, 1}, true, 1101U);
    failures += run_case("rmsnorm offset [5120,128]", {5120, 128}, true, 1102U);
    failures += run_case("rmsnorm offset [2048,7]", {2048, 7}, true, 1103U);
    failures += run_case("rmsnorm offset [256,24,7]", {256, 24, 7}, true, 1104U);
    failures += run_case("rmsnorm offset [256,2,1]", {256, 2}, true, 1105U);
    failures += run_case("rmsnorm offset [256,4,48]", {256, 4, 48}, true, 1106U);
    failures += run_case("rmsnorm plain [2048,1]", {2048, 1}, false, 1201U);
    failures += run_case("rmsnorm plain [2048,128]", {2048, 128}, false, 1202U);
    failures += run_case("rmsnorm plain [128,32,7]", {128, 32, 7}, false, 1203U);
    failures += run_case("rmsnorm plain [128,8,128]", {128, 8, 128}, false, 1204U);
    failures += run_case("rmsnorm offset unaligned [128,32]", {128, 32}, true, 1301U, 4.0F, true);
    failures += run_case("rmsnorm plain unaligned [128,8]", {128, 8}, false, 1302U, 4.0F, true);
    failures += run_case("rmsnorm plain near-zero [128,32]", {128, 32}, false, 1303U, 1.0e-5F);
    failures += run_four_streams();
    std::cout << (failures ? "FAIL" : "OK") << " rmsnorm\n";
    return failures ? 1 : 0;
}
