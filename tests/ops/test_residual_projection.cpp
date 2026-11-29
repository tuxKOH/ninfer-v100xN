#include "ninfer/ops/residual_projection.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

int run_case(int columns, float strength) {
    constexpr int width = 5120;
    std::vector<float> direction(width);
    fill_uniform(direction, 8501, -1.0F, 1.0F);
    double squared_norm = 0;
    for (const double value : direction) { squared_norm += value * value; }
    const double norm = std::sqrt(squared_norm);
    for (float& value : direction) { value = static_cast<float>(value / norm); }

    std::vector<float> input(width * columns);
    fill_uniform(input, 8953, -2.0F, 2.0F);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] += 80.0F * direction[i % width];
    }
    round_to_bf16(input);
    std::vector<double> expected(input.size());
    std::vector<std::uint16_t> input_bits(input.size());
    for (int col = 0; col < columns; ++col) {
        const int offset = col * width;
        double dot = 0;
        for (int j = 0; j < width; ++j) {
            dot += static_cast<double>(input[offset + j]) * direction[j];
        }
        for (int j = 0; j < width; ++j) {
            expected[offset + j] = input[offset + j] - strength * dot * direction[j];
            input_bits[offset + j] = f32_to_bf16(input[offset + j]);
        }
    }

    GuardedDeviceBuffer residual_buffer(input_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer direction_buffer(direction.size() * sizeof(float));
    residual_buffer.copy_from_host(input_bits.data(), residual_buffer.bytes());
    direction_buffer.copy_from_host(direction.data(), direction_buffer.bytes());
    Tensor residual(residual_buffer.data(), DType::BF16, {width, columns});
    const Tensor unit_vector(direction_buffer.data(), DType::FP32, {width});
    ops::residual_projection(residual, unit_vector, strength, nullptr);
    cuda_synchronize();

    return verify_pointwise("residual projection", from_device_bf16(residual.data, input.size()),
                            expected, {4e-6, 3.95e-3}) +
           residual_buffer.verify_guards("ESP residual") +
           direction_buffer.verify_guards("ESP direction");
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    return run_case(1, 1.0F) + run_case(5, 0.25F) + run_case(256, 0.25F) == 0 ? 0 : 1;
}
