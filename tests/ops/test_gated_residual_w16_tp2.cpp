#include "ninfer/ops/gated_residual_w16_tp2.h"

#include "core/decode_graph.h"
#include "core/device.h"
#include "core/layout.h"
#include "ninfer/ops/allreduce.h"
#include "ops/a16_host.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::test;

constexpr int ranks = 2, streams = 4, hidden = 2048, residual_width = streams * hidden;
constexpr int max_rows = kGatedResidualW16MaxRows, shard_words = 524288;
constexpr float epsilon = 1e-6F;
using Word              = std::uint16_t;
using Image             = std::vector<Word>;
constexpr std::array widths{residual_width, hidden, streams};
using Result = std::array<Image, widths.size()>;

enum Mode { Raw, Multiplier, NoBranch };

struct Fixture {
    Image norm, down, up, injection, branch, residual, prior;
    std::array<Result, 3> expected;
};

Image read(std::ifstream& file, std::size_t words) {
    Image image(words);
    file.read(reinterpret_cast<char*>(image.data()),
              static_cast<std::streamsize>(words * sizeof(Word)));
    if (!file) throw std::runtime_error("truncated TP2 W16 fixture");
    return image;
}

Fixture load_fixture(const char* path) {
    // Optional frozen real-weight fixture. Little-endian FP16 fields appear in
    // the order below, followed by the complete mathematical FP64 outputs
    // for raw logits, multipliers and an absent branch, respectively.
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error(std::string("cannot open TP2 W16 fixture ") + path);
    Fixture f;
    f.norm      = read(input, residual_width);
    f.down      = read(input, streams * shard_words);
    f.up        = read(input, streams * shard_words);
    f.injection = read(input, streams * residual_width);
    f.branch    = read(input, ranks * max_rows * hidden);
    f.residual  = read(input, max_rows * residual_width);
    f.prior     = read(input, max_rows * streams);
    for (auto& mode : f.expected) {
        mode={read(input,max_rows*residual_width),read(input,max_rows*hidden),
              read(input,max_rows*streams)};
    }
    if (input.peek() != EOF) throw std::runtime_error("extra data in TP2 W16 fixture");
    return f;
}

Word fp16(double value) {
    return std::bit_cast<Word>(static_cast<_Float16>(std::clamp(value, -65504., 65504.)));
}

double decode(Word word) { return a16_float(word, true); }

double round_fp16(double value) { return decode(fp16(value)); }

double sigmoid(double value) { return 1.0 / (1.0 + std::exp(-value)); }

constexpr std::array down_weights{0.00048828125, -0.0009765625, 0.00146484375, 0.001953125};
constexpr std::array up_weights{0.0078125, -0.00390625, 0.01171875, 0.015625};
constexpr std::array injection_weights{-0.001953125, 0.0009765625, 0.00146484375, -0.00048828125};

Result reference(const Fixture& f, Mode mode, bool& observes_branch_round) {
    Result result{Image(max_rows * residual_width), Image(max_rows * hidden),
                  Image(max_rows * streams)};
    for (int row = 0; row < max_rows; ++row) {
        std::array<double, residual_width> normalized{};
        for (int stream = 0; stream < streams; ++stream) {
            const double prior = decode(f.prior[row * streams + stream]);
            const double multiplier =
                mode == Multiplier ? prior : 2 * round_fp16(sigmoid(round_fp16(prior / 4)));
            const int first = row * residual_width + stream * hidden;
            double squares  = 0;
            for (int channel = 0; channel < hidden; ++channel) {
                const std::size_t at = first + channel;
                Word word            = f.residual[at];
                if (mode != NoBranch) {
                    const int offset = row * hidden + channel;
                    const double sum =
                        decode(f.branch[offset]) + decode(f.branch[max_rows * hidden + offset]);
                    const double original = decode(word);
                    word = fp16(original + round_fp16(round_fp16(sum) * multiplier));
                    observes_branch_round |= word != fp16(original + round_fp16(sum * multiplier));
                }
                result[0][at]      = word;
                const double value = decode(word);
                squares += value * value;
            }
            const double inverse_rms = 1 / std::sqrt(squares / hidden + epsilon);
            for (int channel = 0; channel < hidden; ++channel) {
                const int coordinate   = stream * hidden + channel;
                normalized[coordinate] = round_fp16(decode(result[0][first + channel]) *
                                                    inverse_rms * (1 + decode(f.norm[coordinate])));
            }
        }

        // Each shard contains one constant, so a dot product factors into a
        // complete FP64 activation sum and its shard's represented weight.
        const double activation_sum = std::accumulate(normalized.begin(), normalized.end(), 0.0);
        double latent_sum           = 0;
        for (int shard = 0; shard < streams; ++shard) {
            const double input = round_fp16(round_fp16(activation_sum * down_weights[shard]) / 4);
            latent_sum += 64 * round_fp16(input * sigmoid(input));
            result[2][row * streams + shard] = fp16(activation_sum * injection_weights[shard]);
        }
        for (int channel = 0; channel < hidden; ++channel) {
            const int shard   = (channel % 32) / 8;
            const double gate = round_fp16(sigmoid(round_fp16(latent_sum * up_weights[shard])));
            double mixed      = 0;
            for (int stream = 0; stream < streams; ++stream) {
                mixed += round_fp16(normalized[stream * hidden + channel] * gate);
            }
            result[1][row * hidden + channel] = fp16(mixed / streams);
        }
    }
    return result;
}

Fixture make_fixture() {
    Fixture f;
    f.norm.resize(residual_width);
    f.down.resize(streams * shard_words);
    f.up.resize(streams * shard_words);
    f.injection.resize(streams * residual_width);
    f.branch.resize(ranks * max_rows * hidden);
    f.residual.resize(max_rows * residual_width);
    f.prior.resize(max_rows * streams);
    constexpr std::array logits{.75, -.3, 6.40625, 2.1};
    for (int shard = 0; shard < streams; ++shard) {
        std::fill_n(f.down.begin() + shard * shard_words, shard_words, fp16(down_weights[shard]));
        std::fill_n(f.up.begin() + shard * shard_words, shard_words, fp16(up_weights[shard]));
        std::fill_n(f.injection.begin() + shard * residual_width, residual_width,
                    fp16(injection_weights[shard]));
    }
    for (int coordinate = 0; coordinate < residual_width; ++coordinate) {
        f.norm[coordinate] = fp16((coordinate % 11 - 5) / 64.0);
    }
    for (int row = 0; row < max_rows; ++row) {
        for (int stream = 0; stream < streams; ++stream) {
            f.prior[row * streams + stream] = fp16(logits[stream] + row / 32.0);
        }
        for (int channel = 0; channel < hidden; ++channel) {
            f.branch[row * hidden + channel] = fp16(((channel + 7 * row) % 51 - 25) * .017);
            f.branch[(max_rows + row) * hidden + channel] =
                fp16(((3 * channel + row) % 63 - 31) * .011);
            for (int stream = 0; stream < streams; ++stream) {
                f.residual[row * residual_width + stream * hidden + channel] =
                    fp16(((5 * channel + 3 * stream + 13 * row) % 53 - 15) / 32.0);
            }
        }
    }
    f.branch[hidden - 1]                  = fp16(32768);
    f.branch[(max_rows + 1) * hidden - 1] = fp16(32768);
    f.residual.front()                    = fp16(-0.0);
    bool observes_branch_round            = false;
    for (Mode mode : {Raw, Multiplier, NoBranch}) {
        f.expected[mode]=reference(f,mode,observes_branch_round);
    }
    if (!observes_branch_round) throw std::logic_error("fixture must observe the FP16 branch sum");
    return f;
}

Image select_rows(std::span<const Word> image, int width, int rows, int first) {
    Image selected(rows * width);
    for (int row = 0; row < rows; ++row) {
        const int source = (first + row) % max_rows;
        std::copy_n(image.begin() + source * width, width, selected.begin() + row * width);
    }
    return selected;
}

DeviceBuffer upload(std::span<const Word> data, int rank = -1) {
    if (rank >= 0) data = data.subspan(rank * data.size() / ranks, data.size() / ranks);
    DeviceBuffer buffer(data.size_bytes());
    buffer.copy_from_host(data.data(), data.size_bytes());
    return buffer;
}

std::size_t scratch_bytes() {
    WorkspaceLayoutBuilder layout;
    (void)allocate_gated_residual_w16_tp2_scratch(layout);
    return layout.peak_bytes();
}

struct Rank {
    Rank(const Fixture& f, int rank)
        : norm(upload(f.norm)), down(upload(f.down, rank)), up(upload(f.up, rank)),
          injection(upload(f.injection, rank)), branch(max_rows * hidden * sizeof(Word)),
          residual(max_rows * residual_width * sizeof(Word)),
          prior(max_rows * streams * sizeof(Word)), mixed(max_rows * hidden * sizeof(Word)),
          next(max_rows * streams * sizeof(Word)), arena(scratch_bytes()),
          scratch(allocate_gated_residual_w16_tp2_scratch(arena)),
          weights{Tensor(norm.p, DType::FP16, {residual_width}),
                  Tensor(down.p, DType::FP16, {shard_words, 2}),
                  Tensor(injection.p, DType::FP16, {residual_width, 2}),
                  Tensor(up.p, DType::FP16, {shard_words, 2}),
                  {},
                  {}} {}

    GatedResidualW16Tp2Batch batch(int rows, Mode mode, bool alias) {
        return {&weights,
                &scratch,
                mode == NoBranch ? Tensor{} : Tensor(branch.p, DType::FP16, {hidden, rows}),
                Tensor(residual.p, DType::FP16, {residual_width, rows}),
                Tensor(mixed.p, DType::FP16, {hidden, rows}),
                Tensor(prior.p, DType::FP16, {streams, rows}),
                Tensor(alias ? prior.p : next.p, DType::FP16, {streams, rows})};
    }

    DeviceBuffer norm, down, up, injection, branch, residual, prior, mixed, next;
    DeviceArena arena;
    GatedResidualW16Tp2Scratch scratch;
    GatedResidualW16Weights weights;
};

std::vector<double> decode_image(const Image& image) {
    std::vector<double> decoded(image.size());
    std::transform(image.begin(), image.end(), decoded.begin(), decode);
    return decoded;
}

int verify(const Result& actual, const Result& expected, int rows, int first) {
    int failures = verify_exact("TP2 W16 FP16 residual", actual[0],
                                select_rows(expected[0], widths[0], rows, first));
    failures += verify_reduction("TP2 W16 FP64 mixed", decode_image(actual[1]),
                                 decode_image(select_rows(expected[1], widths[1], rows, first)),
                                 {.003, .012, .004});
    failures += verify_reduction("TP2 W16 FP64 raw injection", decode_image(actual[2]),
                                 decode_image(select_rows(expected[2], widths[2], rows, first)),
                                 {.005, .008, .005});
    return failures;
}

int run_case(const Fixture& f, const ExecutionContext& execution,
             const std::array<std::unique_ptr<Rank>, ranks>& state,
             const DecodeGraphPeerBridge& bridge, int rows, Mode mode, bool alias) {
    const std::array batch{state[0]->batch(rows, mode, alias), state[1]->batch(rows, mode, alias)};
    const auto eager = [&] {
        gated_residual_mix_w16_tp2(batch, mode == Multiplier, epsilon, execution);
    };
    const auto origin = execution.dev[0]->stream;
    const std::array peer{DecodeGraphPeerCapture{&bridge, execution.dev[1]->stream}};
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
    CUDA_CHECK(cudaSetDevice(0));
    definition.capture(origin, eager, peer);
    if (definition.node_count() != ranks)
        throw std::runtime_error("TP2 W16 capture omitted a rank");
    executable.instantiate(definition);

    const auto initialize = [&](int first) {
        const auto residual = select_rows(f.residual, residual_width, rows, first);
        const auto prior    = select_rows(f.prior, streams, rows, first);
        for (int rank = 0; rank < ranks; ++rank) {
            CUDA_CHECK(cudaSetDevice(rank));
            const auto stream = execution.dev[rank]->stream;
            const auto full_branch =
                std::span(f.branch).subspan(rank * max_rows * hidden, max_rows * hidden);
            const auto branch = select_rows(full_branch, hidden, rows, first);
            const auto copy   = [&](const DeviceBuffer& into, const Image& from) {
                CUDA_CHECK(cudaMemcpyAsync(into.p, from.data(), from.size() * sizeof(Word),
                                             cudaMemcpyHostToDevice, stream));
            };
            copy(state[rank]->residual, residual);
            copy(state[rank]->prior, prior);
            copy(state[rank]->branch, branch);
            execution.dev[rank]->synchronize();
        }
    };
    const auto output = [&](int rank) {
        CUDA_CHECK(cudaSetDevice(rank));
        execution.dev[rank]->synchronize();
        const auto& local = *state[rank];
        return Result{from_device<Word>(local.residual, rows * widths[0]),
                      from_device<Word>(local.mixed, rows * widths[1]),
                      from_device<Word>(alias ? local.prior : local.next, rows * widths[2])};
    };

    int failures = 0;
    for (int first : {0, 1}) {
        initialize(first);
        eager();
        const Result rank0 = output(0);
        if (rank0 != output(1)) throw std::runtime_error("TP2 W16 eager rank mismatch");

        initialize(first);
        CUDA_CHECK(cudaSetDevice(0));
        executable.launch(origin);
        const Result graph0 = output(0);
        if (graph0 != output(1) || graph0 != rank0) {
            throw std::runtime_error("TP2 W16 changed-input Graph differs from eager or peer rank");
        }
        failures += verify(graph0,f.expected[mode],rows,first);

        // An absent branch leaves residual fixed, so repeated Graph launches
        // can wrap and reuse the packet pages without resetting any inputs.
        if (mode == NoBranch && alias) {
            CUDA_CHECK(cudaSetDevice(0));
            for (int replay = 0; replay < GatedResidualW16Tp2Scratch::pages + 2; ++replay) {
                executable.launch(origin);
            }
            if (graph0 != output(0) || graph0 != output(1)) {
                throw std::runtime_error("TP2 W16 output changed after packet page reuse");
            }
        }
    }
    if (failures)
        std::cerr << "TP2 W16 failures at T=" << rows << " mode=" << mode << " alias=" << alias
                  << '\n';
    return failures;
}

int run(const Fixture& f, const ExecutionContext& execution) {
    std::array<std::unique_ptr<Rank>, ranks> state;
    for (int rank = 0; rank < ranks; ++rank) {
        CUDA_CHECK(cudaSetDevice(rank));
        state[rank] = std::make_unique<Rank>(f, rank);
        reset_gated_residual_w16_tp2_packets(state[rank]->scratch, execution.dev[rank]->stream);
        execution.dev[rank]->synchronize();
    }
    const DecodeGraphPeerBridge bridge(0, 1);
    int failures = 0;
    for (int rows : {1, 4, 5, 8}) {
        for (Mode mode : {Raw, Multiplier, NoBranch}) {
            for (bool alias : {false, true})
                failures += run_case(f, execution, state, bridge, rows, mode, alias);
        }
    }
    for (int rank = 0; rank < ranks; ++rank) {
        CUDA_CHECK(cudaSetDevice(rank));
        state[rank].reset();
    }
    return failures;
}
} // namespace

int main() {
#if !defined(NINFER_VOLTA_BUILD)
    return 77;
#else
    if (cuda_unavailable()) return 77;
    try {
        int devices = 0;
        CUDA_CHECK(cudaGetDeviceCount(&devices));
        if (devices < ranks) return 77;
        for (int rank = 0; rank < ranks; ++rank) {
            cudaDeviceProp properties{};
            CUDA_CHECK(cudaGetDeviceProperties(&properties, rank));
            if (properties.major != 7 || properties.minor != 0 ||
                properties.multiProcessorCount < 64)
                return 77;
        }
        const ExecutionContext execution({0, 1});
        if (!enable_peer_access(execution)) return 77;
        require_gated_residual_w16_tp2(execution);
        int failures = run(make_fixture(), execution);
        if (const char* path = std::getenv("NINFER_TEST_W16_TP2_FIXTURE"); path && *path) {
            failures += run(load_fixture(path), execution);
        }
        std::cout << (failures ? "FAIL" : "PASS")
                  << " TP2 W16 FP64, FP16 residual, rank replication, Graph replay, alias and "
                     "packet reuse\n";
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
#endif
}
