#include "ninfer/ops/proposal_argmax.h"
#include "ops/input_projection_test_common.h"
#include "ops/linear/q4/q4_launch.h"

#include "core/decode_graph.h"

#include <cstdio>
#include <optional>

using namespace ninfer;
using namespace ninfer::test;
namespace ip = ninfer::test::input_projection;
namespace qw = ninfer::test::quantized_weight;

namespace {
int run_case(int rows, int width, int tokens, int valid, bool fp32_scores, bool prepacked = false) {
    qw::PatternedWeightOptions options;
    options.decorrelate_coordinates = true;
    ip::DevicePackedWeight weight(qw::make_patterned_weight(QType::Q4G64_F16S, rows, width,
                                                           717U, options));
    Weight w = weight.view();
    std::vector<std::uint8_t> packed_before;
#ifdef NINFER_VOLTA_BUILD
    if (prepacked) {
        ops::detail::q4_prepack_proposal_sm70(w);
        packed_before = from_device<std::uint8_t>(weight.device.p, weight.host.payload.size());
    }
#endif
    GuardedDeviceBuffer input(2ULL * width * tokens), scratch(2ULL * rows * tokens);
    GuardedDeviceBuffer value(4ULL * tokens), index(4ULL * tokens);
    Tensor x(input.data(), DType::BF16, {width, tokens});
    Tensor st(scratch.data(), DType::BF16, {rows, tokens});
    Tensor vt(value.data(), DType::FP32, {tokens}), it(index.data(), DType::I32, {tokens});
    WorkspaceArena workspace(4ULL * width * tokens + 4096);
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "proposal stream");
    auto invoke = [&] {
        ops::proposal_argmax(x, w, st, vt, it, workspace, valid, 70, stream);
    };
    // Capture once; all three replays change the input in the same allocation.
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    invoke();
    cuda_check(cudaStreamEndCapture(stream, &graph), "capture end");
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate");
    int failures = 0;
    for (unsigned seed : {188U, 191U, 0U}) {
        auto host = ip::make_bf16_activation(width, tokens, seed);
        if (seed == 0) { std::fill(host.begin(), host.end(), 0.0F); }
        std::vector<std::uint16_t> bits(host.size());
        for (std::size_t i = 0; i < host.size(); ++i) { bits[i] = f32_to_bf16(host[i]); }
        input.copy_from_host(bits.data(), bits.size() * 2);
        for (int route = 0; route < 2; ++route) {
            if (route == 0) { invoke(); }
            else { cuda_check(cudaGraphLaunch(executable, stream), "replay"); }
            cuda_synchronize(stream);
            const auto ids = from_device<std::int32_t>(index.data(), tokens);
            const auto scores = from_device<float>(value.data(), tokens);
            for (int token = 0; token < tokens; ++token) {
                double best = -INFINITY;
                int winner = -1;
                for (int row = 0; row < valid; ++row) {
                    double dot = qw::dot_fp64(weight.host, row, host.data() + token * width, width);
                    if (dot > best) { best = dot; winner = row; }
                }
                if (ids[token] < 0 || ids[token] >= valid) {
                    throw std::runtime_error("proposal index outside valid domain");
                }
                double selected = qw::dot_fp64(weight.host, ids[token],
                                               host.data() + token * width, width);
                const double allowed = (fp32_scores ? 1e-5 : 0.008) * std::max(1.0, std::abs(best));
                if (std::abs(scores[token] - selected) > allowed || best - selected > allowed ||
                    (seed == 0 && (ids[token] != 0 || scores[token] != 0.0F))) {
                    throw std::runtime_error("proposal FP64 score/deficit or exact zero tie");
                }
                std::printf("N=%d K=%d T=%d valid=%d seed=%u route=%s column=%d "
                            "winner=%d oracle=%d deficit=%.9g score_error=%.9g\n",
                            rows, width, tokens, valid, seed, route ? "Graph" : "eager", token,
                            ids[token], winner, best - selected, std::abs(scores[token] - selected));
            }
            failures += verify_exact("proposal input unchanged",
                                      from_device<std::uint16_t>(input.data(), bits.size()), bits);
        }
        failures += input.verify_guards("proposal input");
        failures += scratch.verify_guards("proposal scratch");
        failures += value.verify_guards("proposal values");
        failures += index.verify_guards("proposal indices");
    }
    if (prepacked) {
        failures += verify_exact("proposal prepacked weight unchanged",
            from_device<std::uint8_t>(weight.device.p, weight.host.payload.size()), packed_before);
    } else {
        failures += weight.verify_preserved("proposal weight");
    }
    cuda_check(cudaGraphExecDestroy(executable), "destroy executable");
    cuda_check(cudaGraphDestroy(graph), "destroy graph");
    cuda_check(cudaStreamDestroy(stream), "destroy stream");
    return failures;
}
#ifdef NINFER_VOLTA_BUILD
int run_tp4_packet() {
    constexpr int Ranks = 4, Rows = 32768, Width = 5120, Calls = 3;
    constexpr std::size_t CodeBytes = std::size_t(Rows) * Width / 2;
    constexpr std::size_t ScaleWords = std::size_t(Rows) * Width / 64;
    int count = 0;
    cuda_check(cudaGetDeviceCount(&count), "proposal packet device count");
    if (count < Ranks) return 0;
    const ExecutionContext ec({0, 1, 2, 3});
    for (int rank = 0; rank < Ranks; ++rank) {
        if (ec.dev[rank]->sm() != 70) return 0;
    }
    if (!ops::enable_peer_access(ec)) return 0;
    const ops::PeerEvents events(ec, true);
    const auto mapped = [](int row) { return (row * 31 + 7) % 248320; };
    const std::array<int, Ranks> plus{1, 2, 4, 4}, minus{-7, -2, -3, -3};
    const auto positive_row = [](int rank) { return 123 + rank * 71; };
    const auto negative_row = [](int rank) { return 1401 - rank * 69; };
    std::array<DeviceBuffer, Ranks> weights, activations, id_maps;
    std::array<std::unique_ptr<GuardedDeviceBuffer>, Ranks> outputs;
    std::array<std::unique_ptr<WorkspaceArena>, Ranks> arenas;
    std::array<WorkspaceArena*, Ranks> work{};
    std::array<Weight, Ranks> heads{};
    std::array<const std::int32_t*, Ranks> maps{};
    std::array<Tensor, Ranks> inputs{}, tokens{};
    std::vector<std::uint16_t> scales(ScaleWords, 0x3c00);
    std::vector<std::int32_t> ids(Ranks * Rows);
    for (int row = 0; row < Ranks * Rows; ++row) ids[row] = mapped(row);
    for (int rank = 0; rank < Ranks; ++rank) {
        cuda_check(cudaSetDevice(ec.dev[rank]->device), "proposal packet setup rank");
        weights[rank] = DeviceBuffer(CodeBytes + ScaleWords * 2);
        auto* codes = static_cast<std::uint8_t*>(weights[rank].p);
        auto* scale = reinterpret_cast<std::uint16_t*>(codes + CodeBytes);
        const auto stream = ec.dev[rank]->stream;
        cuda_check(cudaMemsetAsync(codes, 0, CodeBytes, stream), "zero proposal code rows");
        const int positive_code = plus[rank] & 15, negative_code = minus[rank] & 15;
        cuda_check(cudaMemsetAsync(codes + positive_row(rank) * (Width / 2),
            positive_code * 17, Width / 2, stream), "positive proposal code row");
        cuda_check(cudaMemsetAsync(codes + negative_row(rank) * (Width / 2),
            negative_code * 17, Width / 2, stream), "negative proposal code row");
        cuda_check(cudaMemcpyAsync(scale, scales.data(), ScaleWords * 2, cudaMemcpyHostToDevice,
                                   stream), "proposal scales");
        auto& head = heads[rank];
        head.qdata = codes;
        head.scales = scale;
        head.n = Rows;
        head.k = Width;
        head.padded_shape[1] = Width;
        ops::detail::q4_prepack_proposal_sm70(head, stream);
        activations[rank] = DeviceBuffer(Calls * Width * 2);
        inputs[rank] = Tensor(activations[rank].p, DType::BF16, {Width, Calls});
        id_maps[rank] = DeviceBuffer(ids.size() * sizeof(ids[0]));
        id_maps[rank].copy_from_host(ids.data(), ids.size() * sizeof(ids[0]));
        maps[rank] = static_cast<const std::int32_t*>(id_maps[rank].p);
        outputs[rank] = std::make_unique<GuardedDeviceBuffer>(Calls * sizeof(int));
        tokens[rank] = Tensor(outputs[rank]->data(), DType::I32, {1, Calls});
        arenas[rank] = std::make_unique<WorkspaceArena>(Rows * 2);
        work[rank] = arenas[rank].get();
    }
    const auto issue = [&] {
        for (int i = 0; i < Calls; ++i) {
            std::array<Tensor, Ranks> x{}, y{};
            for (int rank = 0; rank < Ranks; ++rank) {
                x[rank] = inputs[rank].slice(1, i, 1);
                y[rank] = tokens[rank].slice(1, i, 1);
            }
            if (!ops::try_proposal_argmax_tp4_packet(x, heads, maps, y, work, ec, events)) {
                throw std::runtime_error("qualified TP4 proposal packets were not selected");
            }
        }
    };
    std::array<std::optional<DecodeGraphPeerBridge>, Ranks - 1> bridges;
    std::array<DecodeGraphPeerCapture, Ranks - 1> peers{};
    for (int rank = 1; rank < Ranks; ++rank) {
        bridges[rank - 1].emplace(ec.dev[0]->device, ec.dev[rank]->device);
        peers[rank - 1] = {&*bridges[rank - 1], ec.dev[rank]->stream};
    }
    cuda_check(cudaSetDevice(ec.dev[0]->device), "proposal packet origin rank");
    DecodeGraphDefinition definition;
    definition.capture(ec.dev[0]->stream, issue, peers);
    DecodeGraphExecutable graph;
    graph.instantiate(definition);
    int failures = 0;
    for (const auto signs : {std::array<int, Calls>{1, -1, 0}, std::array<int, Calls>{-1, 0, 1}}) {
        std::array<int, Calls> expected{};
        std::vector<std::uint16_t> input(Calls * Width);
        for (int column = 0; column < Calls; ++column) {
            const int sign = signs[column];
            std::fill_n(input.data() + column * Width, Width, f32_to_bf16(float(sign)));
            // All rows consist of a constant represented weight and rounds use
            // +/-1 or zero. Evaluate the exact FP64 dot and global tie order.
            double best = 0.0;
            int row = 0;
            for (int rank = 0; rank < Ranks; ++rank) {
                const double positive = double(Width) * plus[rank] * sign;
                const double negative = double(Width) * minus[rank] * sign;
                if (positive > best) { best = positive; row = rank * Rows + positive_row(rank); }
                if (negative > best) { best = negative; row = rank * Rows + negative_row(rank); }
            }
            expected[column] = mapped(row);
        }
        for (int rank = 0; rank < Ranks; ++rank) {
            cuda_check(cudaSetDevice(ec.dev[rank]->device), "proposal packet update rank");
            activations[rank].copy_from_host(input.data(), input.size() * sizeof(input[0]));
        }
        for (bool replay : {false, true}) {
            cuda_check(cudaSetDevice(ec.dev[0]->device), "proposal packet replay rank");
            if (replay) graph.launch(ec.dev[0]->stream);
            else issue();
            for (int rank = 0; rank < Ranks; ++rank) {
                cuda_check(cudaSetDevice(ec.dev[rank]->device), "proposal packet result rank");
                cuda_synchronize(ec.dev[rank]->stream);
                const auto actual = from_device<int>(outputs[rank]->data(), Calls);
                if (!std::equal(actual.begin(), actual.end(), expected.begin())) ++failures;
                failures += outputs[rank]->verify_guards("TP4 proposal packet output");
            }
        }
    }
    cuda_check(cudaSetDevice(ec.dev[0]->device), "proposal packet origin restore");
    std::printf("TP4 Q4 proposal packet exact winner and changed-input replay failures=%d\n", failures);
    return failures;
}
#endif

} // namespace

int main() {
    if (cuda_unavailable()) { return 77; }
    try {
        cudaDeviceProp device{};
        cuda_check(cudaGetDeviceProperties(&device, 0), "device properties");
        int failures = 0;
        if (device.major == 7 && device.minor == 0) {
            failures += run_case(32768, 5120, 1, 32768, true);
#ifdef NINFER_VOLTA_BUILD
            failures += run_case(32768, 5120, 1, 32768, true, true);
            failures += run_tp4_packet();
#endif
            failures += run_case(65536, 5120, 1, 65536, true);
        }
        failures += run_case(512, 5120, 5, 497, false);
        std::puts(failures ? "FAIL proposal_argmax" : "OK proposal_argmax");
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
