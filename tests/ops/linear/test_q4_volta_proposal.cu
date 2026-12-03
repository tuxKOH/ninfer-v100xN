#include "ninfer/ops/linear.h"
#include "ninfer/ops/proposal_argmax.h"
#include "ops/input_projection_test_common.h"
#include "ops/linear/q4/q4_launch.h"
#include "ops/linear/q4/q4_rowsplit_gemv.cuh"

#include <array>
#include <cstring>
#include <iostream>

using namespace ninfer;
using namespace ninfer::test;
namespace fixture = ninfer::test::input_projection;
namespace qw = ninfer::test::quantized_weight;

#ifdef NINFER_VOLTA_BUILD
static int check_packed_proposal(int N, cudaStream_t stream, qw::PatternedWeightOptions options) {
    constexpr int K = 5120, Tokens = 8;
    auto host_weight = qw::make_patterned_weight(QType::Q4G64_F16S, N, K, 337U, options);
    fixture::DevicePackedWeight original(host_weight), device(host_weight);
    auto packed = device.view();
    const auto raw = original.view();
    cuda_synchronize();
    ops::detail::q4_prepack_proposal_sm70(packed, stream);
    const auto represented = host_weight.device_weight(host_weight.payload.data());
    const auto expected_codes = static_cast<const std::uint8_t*>(represented.qdata);
    const auto expected_scales = static_cast<const std::uint16_t*>(represented.scales);
    const auto packed_codes = from_device<std::uint8_t>(packed.qdata, static_cast<std::size_t>(N) * K / 2);
    const auto packed_scales = from_device<std::uint16_t>(packed.scales, static_cast<std::size_t>(N) * K / 64);
    for (int channel = 0; channel < N; ++channel) {
        const int row = channel % 32;
        const int lane = ((row & 7) / 4) * 16 + (row / 8) * 4 + (row & 3);
        for (int group = 0; group < K / 64; ++group) {
            const int source = channel * (K / 64) + group;
            const int tile = (channel / 32) * (K / 64) + group;
            const auto* codes = packed_codes.data() + (tile * 64 + lane) * 16;
            if (packed_scales[tile * 32 + lane] != expected_scales[source] ||
                std::memcmp(codes, expected_codes + source * 32, 16) != 0 ||
                std::memcmp(codes + 32 * 16, expected_codes + source * 32 + 16, 16) != 0) {
                throw std::runtime_error("Q4 proposal code or scale permutation mismatch");
            }
        }
    }
    const auto workspace_bytes = ops::linear_workspace_capacity_bytes(
        raw.qtype, N, K, ops::LinearPolicy::A16Only, 1, Tokens);
    WorkspaceArena workspace(workspace_bytes);
    const auto initial = fixture::make_bf16_activation(K, Tokens, 341U);
    auto input = to_device_bf16(initial);
    const Tensor x(input.p, DType::BF16, {K, Tokens});
    fixture::GuardedBf16Tensor expected(N, Tokens), actual(N, Tokens);
    auto expected_tensor = expected.tensor(), actual_tensor = actual.tensor();
    cuda_synchronize();
    const auto issue = [&] {
        ops::linear(x, packed, actual_tensor, ops::LinearPolicy::A16Only, workspace, stream);
    };
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    issue();
    cuda_check(cudaStreamEndCapture(stream, &graph), "capture end");
    cuda_check(cudaGraphInstantiate(&executable, graph, 0), "instantiate");
    int failures = 0;
    for (const unsigned seed : {341U, 347U}) {
        const auto host = fixture::make_bf16_activation(K, Tokens, seed);
        const auto bits = fixture::bf16_bits(host);
        cuda_check(cudaMemcpyAsync(input.p, bits.data(), input.bytes, cudaMemcpyHostToDevice,
                                   stream), "update packed proposal input");
        ops::linear(x, raw, expected_tensor, stream);
        cuda_check(cudaGraphLaunch(executable, stream), "replay packed proposal");
        cuda_synchronize(stream);
        if (actual.bits() != expected.bits()) { ++failures; }
        failures += fixture::compare("Q4 packed proposal FP64",
            fixture::gather_rows(actual.values(), N, 0, N, Tokens, 17),
            fixture::projection_oracle(host_weight, 0, N, host, K, Tokens, 17),
            ReductionCriterion{1.0 / 256, 1.0 / 256, 2.0 / 256});
        failures += fixture::verify_preserved("Q4 packed proposal input", input, bits);
    }
    cudaGraphExecDestroy(executable);
    cudaGraphDestroy(graph);
    failures += actual.verify_guards("Q4 packed proposal logits");
    const Tensor scalar = x.slice(1, 0, 1);
    std::array<float, 2> scores;
    std::array<std::int32_t, 2> ids;
    DeviceBuffer result(sizeof(scores) + sizeof(ids));
    for (int i = 0; i < 2; ++i) {
        Tensor score(static_cast<float*>(result.p) + i, DType::FP32, {1});
        Tensor index(reinterpret_cast<std::int32_t*>(static_cast<float*>(result.p) + 2) + i,
                     DType::I32, {1});
        Tensor scratch = actual_tensor.slice(1, 0, 1);
        ops::proposal_argmax(scalar, i == 0 ? raw : packed, scratch, score, index,
                             workspace, N, 70, stream);
    }
    cuda_synchronize(stream);
    const auto pairs = from_device<std::uint32_t>(result.p, 4);
    if (pairs[0] != pairs[1] || pairs[2] != pairs[3]) { ++failures; }
    std::cout << "Q4 packed proposal N=" << N << " failures=" << failures << '\n';
    return failures;
}
#endif

int main() {
#ifndef NINFER_VOLTA_BUILD
    std::cout << "SKIP: requires SM70 build\n";
    return 77;
#else
    if (cuda_unavailable()) { return 77; }
    try {
        constexpr int N = 65536, K = 5120;
        cudaStream_t stream;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        qw::PatternedWeightOptions options;
        options.decorrelate_coordinates = true;
        fixture::DevicePackedWeight weight(qw::make_patterned_weight(QType::Q4G64_F16S, N, K, 313U, options));
        const auto w = weight.view();
        int failures = 0;
        for (unsigned seed : {317U, 331U}) {
            const auto host = fixture::make_bf16_activation(K, 1, seed);
            auto input = to_device_bf16(host);
            Tensor x(input.p, DType::BF16, {K, 1});
            fixture::GuardedBf16Tensor baseline(N, 1), actual(N, 1);
            auto expected = baseline.tensor(), output = actual.tensor();
            cuda_synchronize();
            ops::detail::q4_rowsplit_gemv_kernel<ops::detail::Q4GemvR4W1DirectSchedule>
                <<<N / 4, 128, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const std::uint8_t*>(w.qdata),
                    static_cast<const std::uint8_t*>(w.scales),
                    static_cast<__nv_bfloat16*>(expected.data), nullptr, N, K);
            cuda_check_last_launch("original Q4 proposal");
            ops::linear(x, w, output, stream);
            cuda_synchronize(stream);
            const auto expected_bits = baseline.bits();
            if (actual.bits() != expected_bits) { ++failures; }
            const auto oracle = fixture::projection_oracle(weight.host, 0, N, host, K, 1, 17);
            failures += fixture::compare("Q4 Volta proposal FP64",
                fixture::gather_rows(actual.values(), N, 0, N, 1, 17), oracle,
                ReductionCriterion{1.0 / 256, 1.0 / 256, 2.0 / 256});
            cudaGraph_t graph;
            cudaGraphExec_t executable;
            cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
            ops::linear(x, w, output, stream);
            cuda_check(cudaStreamEndCapture(stream, &graph), "capture end");
            cuda_check(cudaGraphInstantiate(&executable, graph, 0), "instantiate");
            for (int repeat = 0; repeat < 2; ++repeat) {
                cuda_check(cudaGraphLaunch(executable, stream), "replay");
                cuda_synchronize(stream);
                if (actual.bits() != expected_bits) { ++failures; }
            }
            failures += actual.verify_guards("Q4 proposal output");
            failures += fixture::verify_preserved("Q4 proposal activation", input, fixture::bf16_bits(host));
            failures += weight.verify_preserved("Q4 proposal weight");
            cudaGraphExecDestroy(executable);
            cudaGraphDestroy(graph);
            std::cout << "Q4 Volta proposal N=" << N << " K=" << K << " seed=" << seed
                      << " failures=" << failures << '\n';
        }
        failures += check_packed_proposal(32768, stream, options);
        failures += check_packed_proposal(65536, stream, options);
        cudaStreamDestroy(stream);
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
#endif
}
