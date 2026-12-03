#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"

#include "core/decode_graph.h"
#include "ops/input_projection_test_common.h"

#include <array>
#include <memory>

using namespace ninfer;
using namespace ninfer::test;
namespace fixture = ninfer::test::input_projection;
namespace qw = ninfer::test::quantized_weight;

namespace {
constexpr int N = 5120;
bool fp32_scale = false;

qw::PackedWeight make_weight(int k, int rank) {
    qw::PatternedWeightOptions options;
    options.decorrelate_coordinates = true;
    options.weight_scale_divisor = .125F;
    options.input_scale_divisor = 3.5F;
    return qw::make_patterned_weight(QType::NVFP4, N, k, 581u + rank, options);
}

struct Rank {
    fixture::DevicePackedWeight weight;
    std::vector<float> activation;
    DeviceBuffer input;
    DeviceBuffer input_image;
    DeviceBuffer owned_residual;
    GuardedDeviceBuffer residual, contribution, normalized;
    std::vector<float> norm_weight;
    DeviceBuffer norm_weight_device;
    WorkspaceArena workspace;
    Rank(int k, int tokens, int rank, int width)
        : weight(make_weight(k, rank), true),
          activation(fixture::make_bf16_activation(k, tokens, 601u + rank)),
          input(to_device_bf16(activation)), residual(2ULL * N * tokens),
          contribution(2ULL * N * tokens * (width == 4 ? 4 : 1)), normalized(2ULL * N * tokens),
          norm_weight(N),
          workspace(std::max<std::size_t>(256,
              ops::linear_add_workspace_capacity_bytes(QType::NVFP4, N, k,
                  ops::LinearPolicy::A16Only, tokens, tokens))) {
        fill_uniform(norm_weight, 613u + rank, -.75F, .75F); round_to_bf16(norm_weight);
        norm_weight_device = to_device_bf16(norm_weight);
    }
};

template<int Width>
int run(const ExecutionContext& ec, const ops::PeerEvents& events, int k, int tokens,
        bool fp16_image = false, bool fp16_input = false, bool packed_norm = false, bool project_swiglu = false) {
    std::array<std::unique_ptr<Rank>, Width> ranks;
    std::array<Tensor, Width> input, residual, contribution, norm_weight, normalized;
    std::array<Weight, Width> weight;
    std::array<WorkspaceArena*, Width> ws;
    const bool packed_input = fp16_input && tokens == 40;
    const auto image_index = [&](std::size_t logical) {
        if (!packed_input) return logical;
        const auto token = logical / k;
        const auto channel = logical % k;
        return (channel / 16 * tokens + token) * 16 + channel % 16;
    };
    for (int rank = 0; rank < Width; ++rank) {
        cuda_check(cudaSetDevice(ec.dev[rank]->device), "select rank");
        ranks[rank] = std::make_unique<Rank>(k, tokens, rank, Width);
        auto& r = *ranks[rank];
        input[rank] = Tensor(r.input.p, DType::BF16, {k, tokens});
        if (fp16_input) {
            std::vector<std::uint16_t> image(r.activation.size());
            for (std::size_t i = 0; i < image.size(); ++i) {
                const auto bits = qw::detail::f32_to_f16(r.activation[i]);
                image[image_index(i)] = bits;
                // The oracle consumes the represented public FP16 input, including
                // subnormal rounding. This value also has an exact BF16 image for
                // the composed reference because the source was already BF16.
                r.activation[i] = qw::detail::f16_to_f32(bits);
            }
            r.input = to_device_bf16(r.activation);
            r.input_image = to_device(image);
            input[rank] = packed_input ? Tensor(r.input_image.p, DType::FP16, {16, tokens, k / 16})
                                       : Tensor(r.input_image.p, DType::FP16, {k, tokens});
        }
        residual[rank] = Tensor(r.residual.data(), DType::BF16, {N, tokens});
        contribution[rank] = Tensor(r.contribution.data(), DType::BF16, {N, tokens, Width == 4 ? 4 : 1});
        norm_weight[rank] = Tensor(r.norm_weight_device.p, DType::BF16, {N});
        normalized[rank] = packed_norm
            ? Tensor(r.normalized.data(), DType::FP16, {16, tokens, N / 16})
            : Tensor(r.normalized.data(), fp16_image ? DType::FP16 : DType::BF16, {N, tokens});
        weight[rank] = r.weight.view();
        weight[rank].volta_fp32_scale = fp32_scale;
        ws[rank] = &r.workspace;
        cuda_synchronize();
    }
    const ops::ReplicatedRmsNorm norm{norm_weight, normalized, 1e-6F, true};
    constexpr int Intermediate = 17408 / Width;
    std::array<std::unique_ptr<fixture::DevicePackedWeight>, Width> gate_storage{};
    std::array<std::unique_ptr<GuardedDeviceBuffer>, Width> swiglu_storage{};
    std::array<Weight, Width> gate{};
    std::array<Tensor, Width> swiglu{};
    if (project_swiglu) {
        for (int rank = 0; rank < Width; ++rank) {
            cuda_check(cudaSetDevice(ec.dev[rank]->device), "select SwiGLU weight rank");
            qw::PatternedWeightOptions options;
            options.decorrelate_coordinates = true;
            options.weight_scale_divisor = .125F;
            options.input_scale_divisor = 3.5F;
            gate_storage[rank] = std::make_unique<fixture::DevicePackedWeight>(
                qw::make_patterned_weight(QType::NVFP4, 2 * Intermediate, N, 691U + rank, options), true);
            gate[rank] = gate_storage[rank]->view();
            gate[rank].volta_fp32_scale = true;
            swiglu_storage[rank] = std::make_unique<GuardedDeviceBuffer>(
                2ULL * Intermediate * tokens);
            swiglu[rank] = Tensor(swiglu_storage[rank]->data(), DType::FP16,
                                 {Intermediate, tokens});
            cuda_synchronize();
        }
    }
    std::array<std::vector<std::uint16_t>, Width> reference_norm;
    std::vector<float> projection_sum;
    std::vector<float> initial(N * tokens);
    fill_uniform(initial, 607u, -.05F, .05F); round_to_bf16(initial);
    const auto sync = [&] {
        for (int rank = 0; rank < Width; ++rank) {
            cuda_check(cudaSetDevice(ec.dev[rank]->device), "select sync rank");
            cuda_synchronize(ec.dev[rank]->stream);
        }
    };
    const auto reset = [&] {
        for (int rank = 0; rank < Width; ++rank) {
            cuda_check(cudaSetDevice(ec.dev[rank]->device), "select reset rank");
            auto staged = to_device_bf16(initial);
            cuda_check(cudaMemcpy(residual[rank].data, staged.p, staged.bytes,
                                   cudaMemcpyDeviceToDevice), "stage residual");
            cuda_synchronize();
        }
    };
    const bool post_sum = Width == 4 && tokens == 40 && fp32_scale;
    const auto compose = [&] {
        std::array<std::vector<std::uint16_t>, Width> partial;
        for (int rank = 0; rank < Width; ++rank) {
            cuda_check(cudaSetDevice(ec.dev[rank]->device), "select compose rank");
            Tensor out = rank == 0 || post_sum
                ? Tensor(contribution[rank].data, DType::BF16, {N, tokens}) : residual[rank];
            const Tensor bf16_input(ranks[rank]->input.p, DType::BF16, {k, tokens});
            ops::linear(bf16_input, weight[rank], out, ops::LinearPolicy::A16Only,
                         *ws[rank], ec.dev[rank]->stream);
            if (post_sum) {
                cuda_synchronize(ec.dev[rank]->stream);
                partial[rank] = from_device<std::uint16_t>(out.data, N * tokens);
            } else if (rank == 0) {
                Tensor destination = residual[rank];
                ops::residual_add(out, destination, ec.dev[rank]->stream);
            }
        }
        if (post_sum) {
            std::vector<std::uint16_t> rounded(initial.size());
            projection_sum.resize(initial.size());
            for (std::size_t i = 0; i < rounded.size(); ++i) {
                float sum = bf16_to_f32(partial[0][i]);
                for (int rank = 1; rank < Width; ++rank) sum += bf16_to_f32(partial[rank][i]);
                projection_sum[i] = sum;
                rounded[i] = f32_to_bf16(sum + initial[i]);
            }
            for (int rank = 0; rank < Width; ++rank) {
                cuda_check(cudaSetDevice(ec.dev[rank]->device), "select residual reference rank");
                cuda_check(cudaMemcpy(residual[rank].data, rounded.data(), rounded.size() * 2,
                                      cudaMemcpyHostToDevice), "copy residual reference");
            }
        } else {
            ops::allreduce_sum(residual, contribution, ec, events);
        }
        for (int rank = 0; rank < Width; ++rank) {
            cuda_check(cudaSetDevice(ec.dev[rank]->device), "select norm reference rank");
            Tensor bf16(normalized[rank].data, DType::BF16, {N, tokens});
            ops::rmsnorm(residual[rank], norm_weight[rank], norm.eps, norm.unit_offset,
                         bf16, ec.dev[rank]->stream);
        }
    };
    const auto invoke = [&](bool allow_handoff = true) {
        auto handoff = norm;
        handoff.defer_to_projection = project_swiglu && allow_handoff;
        ops::linear_add_row_parallel(input, weight, residual, contribution,
                                     ops::LinearPolicy::A16Only, ws, ec, events, &handoff);
        if (handoff.defer_to_projection) {
            ops::linear_swiglu_published_norm_column_parallel(residual, gate, swiglu,
                                                               handoff, ec, events);
        }
    };
    const auto reference_bits = [&] {
        reset(); compose(); sync();
        cuda_check(cudaSetDevice(ec.dev[0]->device), "select residual reference rank");
        const auto expected = from_device<std::uint16_t>(residual[0].data, N * tokens);
        if (fp16_image || fp16_input || packed_norm) {
            reset();
            const auto saved_input = input;
            const auto saved_normalized = normalized;
            for (int rank = 0; rank < Width; ++rank) {
                input[rank] = Tensor(ranks[rank]->input.p, DType::BF16, {k, tokens});
            }
            for (auto& output : normalized) { output = Tensor(output.data, DType::BF16, {N, tokens}); }
            invoke(false); sync();
            input = saved_input;
            normalized = saved_normalized;
        }
        for (int rank = 0; rank < Width; ++rank) {
            cuda_check(cudaSetDevice(ec.dev[rank]->device), "select norm reference rank");
            reference_norm[rank] = from_device<std::uint16_t>(normalized[rank].data, N * tokens);
        }
        if (post_sum) return expected;
        cuda_check(cudaSetDevice(ec.dev[0]->device), "select reference rank");
        return from_device<std::uint16_t>(residual[0].data, N * tokens);
    };
    const auto label = "NVFP4 TP" + std::to_string(Width) + " row add K=" + std::to_string(k) + " T=" + std::to_string(tokens) +
        (packed_norm ? " packed norm" : (fp16_image ? " BF16-to-FP16 norm image" : "")) +
        (packed_input ? " K16 FP16 input" : (fp16_input ? " FP16 input image" : ""));
    int failures = 0;
    const auto verify = [&](const std::vector<std::uint16_t>& expected) {
        std::vector<double> oracle;
        for (int row : fixture::sampled_rows(N, 17)) {
            for (int token = 0; token < tokens; ++token) {
                double sum = initial[token * N + row];
                for (int rank = 0; rank < Width; ++rank) {
                    sum += qw::dot_fp64(ranks[rank]->weight.host, row,
                        ranks[rank]->activation.data() + token * k, k);
                }
                oracle.push_back(sum);
            }
        }
        for (int rank = 0; rank < Width; ++rank) {
            cuda_check(cudaSetDevice(ec.dev[rank]->device), "select verify rank");
            auto& r = *ranks[rank];
            const auto actual = from_device_bf16(residual[rank].data, N * tokens);
            failures += fixture::compare(label,
                fixture::gather_rows(actual, N, 0, N, tokens, 17), oracle,
                ReductionCriterion{2.0 / 256, 1e-5, 2.0 / 256});
            failures += verify_exact(label.c_str(),
                from_device<std::uint16_t>(residual[rank].data, N * tokens), expected);
            auto norm_bits = from_device<std::uint16_t>(normalized[rank].data, N * tokens);
            if (packed_norm) {
                const auto packed = norm_bits;
                for (int token = 0; token < tokens; ++token) {
                    for (int channel = 0; channel < N; ++channel) {
                        norm_bits[token * N + channel] =
                            packed[(channel / 16 * tokens + token) * 16 + channel % 16];
                    }
                }
            }
            const bool has_fp16_norm = fp16_image || packed_norm;
            std::vector<double> norm_values(norm_bits.size());
            for (std::size_t i = 0; i < norm_bits.size(); ++i) {
                norm_values[i] = has_fp16_norm ? qw::detail::f16_to_f32(norm_bits[i])
                                           : bf16_to_f32(norm_bits[i]);
            }
            if (has_fp16_norm) {
                auto expected_image = reference_norm[rank];
                for (auto& v : expected_image) v = qw::detail::f32_to_f16(bf16_to_f32(v));
                failures += verify_exact((label + " exact cast image").c_str(),
                                          norm_bits, expected_image);
            }
            std::vector<double> norm_oracle(N * tokens);
            for (int token = 0; token < tokens; ++token) {
                double ss = 0.0;
                for (int row = 0; row < N; ++row) {
                    const double v = actual[token * N + row]; ss += v * v;
                }
                const double inv = 1.0 / std::sqrt(ss / N + double(norm.eps));
                for (int row = 0; row < N; ++row) {
                    norm_oracle[token * N + row] = actual[token * N + row] * inv *
                        (1.0 + double(r.norm_weight[row]));
                }
            }
            // Use the collective RMSNorm contract: BF16 round-to-nearest alone
            // can incur up to 1/256 relative error. The old 0.0034 gross bound
            // rejected even the nearest representable output for wide fixtures
            // (for example 4.17179 -> 4.15625). Keep the existing L2 bound and
            // exact comparison with the separately composed BF16 sum/norm below.
            failures += verify_reduction((label + " norm FP64").c_str(), norm_values,
                                           norm_oracle, ReductionCriterion{1.85e-3, 1e-5, 1.0 / 256});
            if constexpr (Width == 2) {
                if (!has_fp16_norm) {
                    failures += verify_exact((label + " norm composition").c_str(),
                        norm_bits, reference_norm[rank]);
                }
            }
            if (project_swiglu) {
                const auto result = from_device<std::uint16_t>(
                    swiglu[rank].data, Intermediate * tokens);
                std::vector<double> predicted, observed;
                std::vector<float> exact_input(norm_values.begin(), norm_values.end());
                const auto& packed = gate_storage[rank]->host;
                for (const int row : fixture::sampled_rows(Intermediate, 17)) {
                    for (int token = 0; token < tokens; ++token) {
                        const auto* hidden = exact_input.data() + token * N;
                        const double value = qw::dot_fp64(packed, row, hidden, N);
                        const double up = qw::dot_fp64(packed, row + Intermediate, hidden, N);
                        predicted.push_back(value / (1.0 + std::exp(-value)) * up);
                        observed.push_back(qw::detail::f16_to_f32(result[token * Intermediate + row]));
                    }
                }
                failures += verify_reduction("published TP4 SwiGLU FP64", observed, predicted,
                                             ReductionCriterion{3.3e-3, 5.0e-3, 6.3e-3});
                failures += swiglu_storage[rank]->verify_guards("published TP4 SwiGLU");
            }
            failures += r.normalized.verify_guards(label);
            failures += verify_exact((label + " norm weight immutable").c_str(),
                from_device_bf16(r.norm_weight_device, N),
                std::vector<double>(r.norm_weight.begin(), r.norm_weight.end()));
            failures += r.residual.verify_guards(label);
            failures += r.contribution.verify_guards(label);
            failures += r.weight.verify_preserved(label);
            failures += verify_exact((label + " input immutable").c_str(),
                from_device_bf16(r.input, r.activation.size()),
                std::vector<double>(r.activation.begin(), r.activation.end()));
            if (fp16_input) {
                auto bits = from_device<std::uint16_t>(r.input_image, r.activation.size());
                for (std::size_t i = 0; i < bits.size(); ++i) {
                    if (qw::detail::f16_to_f32(bits[image_index(i)]) != r.activation[i]) {
                        std::cerr << label << ": FP16 input image was modified\n";
                        ++failures;
                        break;
                    }
                }
            }
        }
    };
    auto expected = reference_bits();
    reset(); invoke(); sync(); verify(expected);
    if (tokens == 5 || (Width == 2 && tokens >= 10) || (Width == 4 && tokens >= 8)) {
        cuda_check(cudaSetDevice(ec.dev[0]->device), "select capture origin");
        std::array<std::unique_ptr<DecodeGraphPeerBridge>, Width - 1> bridges;
        std::array<DecodeGraphPeerCapture, Width - 1> peers;
        for (int rank = 1; rank < Width; ++rank) {
            bridges[rank - 1] = std::make_unique<DecodeGraphPeerBridge>(
                ec.dev[0]->device, ec.dev[rank]->device);
            peers[rank - 1] = {bridges[rank - 1].get(), ec.dev[rank]->stream};
        }
        DecodeGraphDefinition definition;
        definition.capture(ec.dev[0]->stream, invoke, peers);
        DecodeGraphExecutable graph;
        graph.instantiate(definition);
        for (int replay = 0; replay < 2; ++replay) {
            for (int rank = 0; rank < Width; ++rank) {
                cuda_check(cudaSetDevice(ec.dev[rank]->device), "select changed input rank");
                auto& r = *ranks[rank];
                for (auto& value : r.activation) {
                    value = bf16_to_f32(f32_to_bf16(-value * .75F + .0005F));
                    if (fp16_input) {
                        value = qw::detail::f16_to_f32(qw::detail::f32_to_f16(value));
                    }
                }
                const auto staged = to_device_bf16(r.activation);
                cuda_check(cudaMemcpy(r.input.p, staged.p, staged.bytes, cudaMemcpyDeviceToDevice),
                           "replace captured input");
                if (fp16_input) {
                    std::vector<std::uint16_t> image(r.activation.size());
                    for (std::size_t i = 0; i < image.size(); ++i) {
                        const auto bits = qw::detail::f32_to_f16(r.activation[i]);
                        image[image_index(i)] = bits;
                        if (qw::detail::f16_to_f32(bits) != r.activation[i]) {
                            throw std::logic_error("replay image must preserve its oracle input");
                        }
                    }
                    r.input_image.copy_from_host(image.data(), image.size() * 2);
                }
                cuda_synchronize();
            }
            for (auto& value : initial) { value = bf16_to_f32(f32_to_bf16(-value * .5F)); }
            expected = reference_bits(); reset();
            cuda_check(cudaSetDevice(ec.dev[0]->device), "select replay origin");
            graph.launch(ec.dev[0]->stream); sync(); verify(expected);
        }
    }
    if (post_sum && k == 1536 && packed_input) {
        std::array<Tensor, Width> owned{};
        for (int rank = 0; rank < Width; ++rank) {
            cuda_check(cudaSetDevice(ec.dev[rank]->device), "select accumulator rank");
            ranks[rank]->owned_residual = DeviceBuffer(1280UL * tokens * sizeof(float));
            ranks[rank]->owned_residual.fill(0xff);
            owned[rank] = Tensor(ranks[rank]->owned_residual.p, DType::FP32, {1280, tokens});
        }
        reset();
        auto carried = norm;
        carried.owned_residual = owned;
        carried.initialize_owned_residual = true;
        for (int step = 0; step < 2; ++step) {
            ops::linear_add_row_parallel(input, weight, residual, contribution,
                                         ops::LinearPolicy::A16Only, ws, ec, events, &carried);
            carried.initialize_owned_residual = false;
        }
        sync();
        for (int rank = 0; rank < Width; ++rank) {
            cuda_check(cudaSetDevice(ec.dev[rank]->device), "select accumulator output rank");
            const auto observed = from_device<float>(ranks[rank]->owned_residual, 1280 * tokens);
            std::vector<float> oracle(observed.size());
            for (int token = 0; token < tokens; ++token) {
                for (int column = 0; column < 1280; ++column) {
                    const auto i = token * N + rank * 1280 + column;
                    const float sum = projection_sum[i];
                    oracle[token * 1280 + column] = sum + (sum + initial[i]);
                }
            }
            if (observed != oracle) {
                std::cerr << label << ": FP32 residual accumulator mismatch\n";
                ++failures;
            }
        }
    }
    for (int rank = 0; rank < Width; ++rank) {
        cuda_check(cudaSetDevice(ec.dev[rank]->device), "select release rank");
        swiglu_storage[rank].reset();
        gate_storage[rank].reset();
        ranks[rank].reset();
    }
    std::cout << label << (failures ? " FAIL\n" : " PASS\n");
    return failures;
}
} // namespace

int main(int argc, char** argv) {
    const bool image_only = argc == 2 && std::string_view(argv[1]) == "--fp16-image-only";
    const bool tp4_batch_only = argc == 2 && std::string_view(argv[1]) == "--tp4-batch-only";
    const bool tp2_swiglu_only = argc == 2 && std::string_view(argv[1]) == "--tp2-swiglu-only";
    const bool tp4_swiglu_only = argc == 2 && std::string_view(argv[1]) == "--tp4-swiglu-only";
    if (argc != 1 && !image_only && !tp4_batch_only && !tp4_swiglu_only && !tp2_swiglu_only) return 2;
    if (cuda_unavailable()) { return 77; }
    int count = 0;
    cuda_check(cudaGetDeviceCount(&count), "device count");
    if (count < 2) { return 77; }
    if (tp4_swiglu_only) {
        if (count < 4) return 77;
        const ExecutionContext four({0, 1, 2, 3});
        if (four.dev[0]->sm() != 70) return 77;
        const ops::PeerEvents peer(four, ops::enable_peer_access(four));
        if (!peer.packet_storage(0)) return 77;
        fp32_scale = true;
        int failures = run<4>(four, peer, 1536, 5, true, true, false, true);
        failures += run<4>(four, peer, 1536, 8, true, true, false, true);
        return failures ? 1 : 0;
    }
    const ExecutionContext ec({0, 1});
    if (ec.dev[0]->sm() != 70) { return 77; }
    const ops::PeerEvents events(ec, ops::enable_peer_access(ec));
    int failures = 0;
    if (tp2_swiglu_only) {
        if (!events.packet_storage(0)) return 77;
        fp32_scale = true;
        for (int tokens : {5, 6, 8}) {
            failures += run<2>(ec, events, 3072, tokens, true, true, false, true);
        }
        return failures ? 1 : 0;
    }
    if (!image_only && !tp4_batch_only) for (bool selected : {false, true}) {
        fp32_scale = selected;
        for (int k : {3072, 8704}) {
            for (int tokens : {1, 5, 8, 9, 10, 20, 40, 64}) {
                failures += run<2>(ec, events, k, tokens);
            }
        }
    }
    if (tp4_batch_only && count < 4) return 77;
    if (count >= 4) {
        const ExecutionContext four({0, 1, 2, 3});
        const ops::PeerEvents peer(four, ops::enable_peer_access(four));
        if (!image_only && !tp4_batch_only && peer.packet_storage(0)) {
            fp32_scale = true;
            failures += run<4>(four, peer, 1536, 5, true, true, false, true);
            failures += run<4>(four, peer, 1536, 8, true, true, false, true);
        }
        for (bool selected : {false, true}) {
            fp32_scale = selected;
            for (int k : {1536, 4352}) {
                for (int tokens : {1, 5, 8, 9, 10, 16, 20, 32, 40, 64}) {
                    if (tp4_batch_only && tokens <= 8) continue;
                    if (!image_only) failures += run<4>(four, peer, k, tokens);
                    if (tokens <= 8) failures += run<4>(four, peer, k, tokens, true);
                    if (tokens == 40) {
                        failures += run<4>(four, peer, k, tokens, false, false, true);
                        if (k == 1536) failures += run<4>(four, peer, k, tokens, false, true, true);
                    }
                    if (tokens <= 8) {
                        failures += run<4>(four, peer, k, tokens, true, true);
                    }
                }
            }
        }
    }
    return failures ? 1 : 0;
}
