#include "ninfer/ops/linear.h"
#include "ninfer/ops/volta_bf16_qsa.h"
#include "ops/a16_host.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <memory>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::test;

constexpr int kHidden = 2048;
constexpr std::array kRows{2048, 256, 256, 640};

struct ProjectionWeights {
    std::array<std::vector<float>, 4> represented;
    std::array<DeviceBuffer, 4> resident;
    std::array<Weight, 4> values;
    std::array<const Weight*, 4> views;

    ProjectionWeights() {
        for (std::size_t bank = 0; bank < kRows.size(); ++bank) {
            auto& weights = represented[bank];
            const int rows = kRows[bank];
            weights.resize(rows * kHidden);
            fill_uniform(weights, 173 + bank, -.06F, .06F);
            round_to_a16(weights, false);
            resident[bank] = to_device_a16(weights, false);
            auto& weight = values[bank];
            weight.qtype = QType::BF16_CTRL;
            weight.layout = QuantLayout::Contiguous;
            weight.n = rows;
            weight.k = kHidden;
            weight.qdata = resident[bank].p;
            views[bank] = &weight;
        }
    }
};

int qualify(int tokens, const ProjectionWeights& weights, cudaStream_t stream, bool index_queries = true) {
    DeviceBuffer input_storage(kHidden * tokens * sizeof(std::uint16_t));
    const Tensor input(input_storage.p, DType::FP16, {kHidden, tokens});
    std::array<std::unique_ptr<GuardedDeviceBuffer>, 4> storage;
    std::array<DeviceBuffer, 4> reference_storage;
    std::array<Tensor, 4> output, reference;
    std::size_t reference_workspace_bytes = 256;
    for (std::size_t bank = 0; bank < kRows.size(); ++bank) {
        const int rows = kRows[bank];
        const std::size_t bytes = rows * tokens * sizeof(std::uint16_t);
        storage[bank] = std::make_unique<GuardedDeviceBuffer>(bytes);
        reference_storage[bank] = DeviceBuffer(bytes);
        output[bank] = Tensor(storage[bank]->data(), DType::FP16, {rows, tokens});
        reference[bank] = Tensor(reference_storage[bank].p, DType::FP16, {rows, tokens});
        reference_workspace_bytes = std::max(reference_workspace_bytes,
            ops::linear_workspace_capacity_bytes(QType::BF16_CTRL, rows, kHidden,
                                                  ops::LinearPolicy::A16Only, tokens, tokens));
    }
    constexpr std::uint16_t sentinel = 0x427c;
    if (!index_queries) {
        const std::vector<std::uint16_t> image(kRows.back() * tokens, sentinel);
        storage.back()->copy_from_host(image.data(), image.size() * sizeof(sentinel));
    }
    WorkspaceArena reference_workspace(reference_workspace_bytes);
    GuardedDeviceBuffer scratch(ops::kVoltaBf16QsaWorkspaceBytes);
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});

    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cuda_synchronize();
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    ops::volta_bf16_qsa_projection(input, weights.views, output, workspace, stream, index_queries);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));

    int failures = 0;
    std::vector<float> carrier(kHidden * tokens);
    std::vector<std::uint16_t> input_bits(carrier.size());
    for (int replay = 0; replay < 3; ++replay) {
        fill_uniform(carrier, 320 + replay, -.8F, .8F);
        // Exercise the scaled FP16 instruction image's overflow recovery.
        if (replay == 2) {
            for (int token = 0; token < tokens; ++token) carrier[token * kHidden + 37] = 900.F;
        }
        for (std::size_t i = 0; i < carrier.size(); ++i) {
            input_bits[i] = a16_bits(carrier[i], true);
            carrier[i] = a16_float(input_bits[i], true);
        }
        CUDA_CHECK(cudaMemcpyAsync(input.data, input_bits.data(), input.bytes(), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(executable, stream));
        for (std::size_t bank = 0; bank < kRows.size(); ++bank) {
            ops::linear(input, weights.values[bank], reference[bank], ops::LinearPolicy::A16Only,
                        reference_workspace, stream);
        }
        cuda_synchronize(stream);

        for (std::size_t bank = 0; bank < kRows.size(); ++bank) {
            const int rows = kRows[bank];
            const auto actual = from_device<std::uint16_t>(output[bank].data, rows * tokens);
            auto expected = from_device<std::uint16_t>(reference[bank].data, rows * tokens);
            const int first = (!index_queries && bank == kRows.size() - 1) ? 512 : 0;
            if (first) for (int token = 0; token < tokens; ++token)
                std::fill_n(expected.begin() + token * rows, first, sentinel);
            failures += verify_exact("short QSA FP16 projection against individual Linear", actual, expected);
            failures += storage[bank]->verify_guards("short QSA projection");
            std::vector<double> sample, oracle;
            for (int token = 0; token < tokens; ++token) {
                for (int row : {first, first + 7, (first + rows) / 2, rows - 1}) {
                    double sum = 0.0;
                    for (int col = 0; col < kHidden; ++col) {
                        sum += static_cast<double>(carrier[token * kHidden + col]) *
                               weights.represented[bank][row * kHidden + col];
                    }
                    oracle.push_back(sum);
                    sample.push_back(a16_float(actual[token * rows + row], true));
                }
            }
            failures += verify_reduction("short QSA original weights FP64", sample, oracle,
                                         {.002, .001, .004});
        }
        failures += scratch.verify_guards("short QSA activation workspace");
    }
    CUDA_CHECK(cudaGraphExecDestroy(executable));
    CUDA_CHECK(cudaGraphDestroy(graph));
    return failures;
}
}  // namespace

int main() {
#ifndef NINFER_VOLTA_BUILD
    return 77;
#else
    if (cuda_unavailable()) return 77;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const ProjectionWeights weights;
    int failures = 0;
    for (int tokens = 1; tokens <= 8; ++tokens) failures += qualify(tokens, weights, stream);
    failures += qualify(5, weights, stream, false);
    failures += qualify(8, weights, stream, false);
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::cout << (failures ? "FAIL" : "PASS") << " original BF16 QSA projections at T1..8\n";
    return failures ? 1 : 0;
#endif
}
