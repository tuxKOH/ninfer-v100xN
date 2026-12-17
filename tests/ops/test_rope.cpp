#include "ninfer/ops/rope.h"
#include "ninfer/ops/rmsnorm.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr float kTextTheta   = 1.0e7F;
constexpr float kVisionTheta = 10'000.0F;

// Either member of a rotated pair can approach zero through cancellation. The scale-invariant
// RoPE BF16 profile therefore bounds each output by the FP64 norm of its public input pair rather
// than by the cancelled output value.
constexpr double kRopePointwisePairRtol = 6.9e-3;

struct Geometry {
    const char* label;
    int head_dim;
    int rotary_dim;
    int axes;
    int tokens;
    float theta;
};

std::size_t dense_elements(int head_dim, int heads, int tokens) {
    return static_cast<std::size_t>(head_dim) * static_cast<std::size_t>(heads) *
           static_cast<std::size_t>(tokens);
}

std::size_t dense_index(int head_dim, int heads, int token, int head, int dim) {
    return (static_cast<std::size_t>(token) * static_cast<std::size_t>(heads) +
            static_cast<std::size_t>(head)) *
               static_cast<std::size_t>(head_dim) +
           static_cast<std::size_t>(dim);
}

std::vector<float> make_bf16_input(std::size_t elements, std::uint32_t seed) {
    std::vector<float> input(elements);
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(-4.0F, 4.0F);
    for (float& value : input) { value = bf16_to_f32(f32_to_bf16(distribution(generator))); }
    return input;
}

std::vector<std::uint16_t> to_bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    std::transform(values.begin(), values.end(), bits.begin(),
                   [](float value) { return f32_to_bf16(value); });
    return bits;
}

std::vector<int> make_positions(int axes, int tokens, int first_position) {
    std::vector<int> positions(static_cast<std::size_t>(axes) * tokens);
    for (int axis = 0; axis < axes; ++axis) {
        for (int token = 0; token < tokens; ++token) {
            const int step = 2 * axis + 1;
            positions[static_cast<std::size_t>(axis) * tokens + token] =
                first_position + 97 * axis + step * token;
        }
    }
    return positions;
}

// This is the sole RoPE oracle. It consumes the exact logical BF16 values represented by the
// public input and evaluates the documented split-half rotation naively in FP64. It does not
// reproduce output storage rounding, production staging, coefficient tables, range reduction,
// kernel split, or reduction order.
std::vector<double> rope_oracle(const std::vector<float>& input, const std::vector<int>& positions,
                                const Geometry& geometry, int heads) {
    std::vector<double> output(input.begin(), input.end());
    const int half = geometry.rotary_dim / 2;
    for (int token = 0; token < geometry.tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            for (int pair = 0; pair < half; ++pair) {
                int axis        = 0;
                double exponent = 0.0;
                if (geometry.axes == 2) {
                    axis     = pair / 18;
                    exponent = -2.0 * static_cast<double>(pair % 18) / 36.0;
                } else {
                    axis     = geometry.axes == 3 ? pair % 3 : 0;
                    exponent = -2.0 * static_cast<double>(pair) / geometry.rotary_dim;
                }
                const double frequency = std::pow(static_cast<double>(geometry.theta), exponent);
                const double phase =
                    static_cast<double>(
                        positions[static_cast<std::size_t>(axis) * geometry.tokens + token]) *
                    frequency;
                const double cosine  = std::cos(phase);
                const double sine    = std::sin(phase);
                const std::size_t lo = dense_index(geometry.head_dim, heads, token, head, pair);
                const std::size_t hi =
                    dense_index(geometry.head_dim, heads, token, head, pair + half);
                const double first  = static_cast<double>(input[lo]);
                const double second = static_cast<double>(input[hi]);
                output[lo]          = first * cosine - second * sine;
                output[hi]          = second * cosine + first * sine;
            }
        }
    }
    return output;
}

std::vector<std::uint16_t> make_strided_storage(const std::vector<std::uint16_t>& dense,
                                                int dense_token_elements, int token_stride,
                                                int tokens, std::uint16_t padding) {
    std::vector<std::uint16_t> storage(static_cast<std::size_t>(token_stride) * tokens, padding);
    for (int token = 0; token < tokens; ++token) {
        std::copy_n(dense.data() + static_cast<std::size_t>(token) * dense_token_elements,
                    dense_token_elements,
                    storage.data() + static_cast<std::size_t>(token) * token_stride);
    }
    return storage;
}

std::vector<double> gather_dense(const std::vector<std::uint16_t>& storage,
                                 int dense_token_elements, int token_stride, int tokens) {
    std::vector<double> dense(static_cast<std::size_t>(dense_token_elements) * tokens);
    for (int token = 0; token < tokens; ++token) {
        for (int element = 0; element < dense_token_elements; ++element) {
            dense[static_cast<std::size_t>(token) * dense_token_elements + element] =
                static_cast<double>(
                    bf16_to_f32(storage[static_cast<std::size_t>(token) * token_stride + element]));
        }
    }
    return dense;
}

int verify_rope_profile(const std::string& label, const std::vector<double>& got,
                        const std::vector<double>& expected, const std::vector<float>& input,
                        const Geometry& geometry, int heads) {
    if (got.size() != expected.size() || got.size() != input.size()) {
        std::cerr << label << ": profile input size mismatch\n";
        return 1;
    }

    double case_max_abs            = 0.0;
    double case_required_pair_rtol = 0.0;
    int violations                 = 0;
    const int half                 = geometry.rotary_dim / 2;
    for (int token = 0; token < geometry.tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            for (int dim = 0; dim < geometry.rotary_dim; ++dim) {
                const int pair          = dim < half ? dim : dim - half;
                const std::size_t index = dense_index(geometry.head_dim, heads, token, head, dim);
                const std::size_t lo    = dense_index(geometry.head_dim, heads, token, head, pair);
                const std::size_t hi =
                    dense_index(geometry.head_dim, heads, token, head, pair + half);
                if (!std::isfinite(got[index]) || !std::isfinite(expected[index])) {
                    std::cerr << label << ": non-finite output at index=" << index << '\n';
                    return 1;
                }
                const double abs_error = std::abs(got[index] - expected[index]);
                const double pair_norm =
                    std::hypot(static_cast<double>(input[lo]), static_cast<double>(input[hi]));
                const double required_pair_rtol =
                    pair_norm == 0.0
                        ? (abs_error == 0.0 ? 0.0 : std::numeric_limits<double>::infinity())
                        : abs_error / pair_norm;
                if (required_pair_rtol > case_required_pair_rtol) {
                    case_required_pair_rtol = required_pair_rtol;
                }
                case_max_abs = std::max(case_max_abs, abs_error);
                if (abs_error > kRopePointwisePairRtol * pair_norm) {
                    ++violations;
                    if (violations == 1) {
                        std::cerr << label << ": pointwise BF16 profile mismatch at index=" << index
                                  << " abs_error=" << abs_error << " pair_norm=" << pair_norm
                                  << '\n';
                    }
                }
            }
        }
    }

    report_scaled_pointwise_stats(
        label, static_cast<std::int64_t>(geometry.tokens) * heads * geometry.rotary_dim,
        case_max_abs, case_required_pair_rtol, kRopePointwisePairRtol);
    if (violations != 0) {
        std::cerr << label << ": " << violations << " values exceed the unified RoPE profile\n";
        return 1;
    }
    return 0;
}

int verify_passthrough(const std::string& label, const std::vector<std::uint16_t>& got_storage,
                       const std::vector<std::uint16_t>& before_dense, int head_dim, int heads,
                       int tokens, int rotary_dim, int token_stride) {
    for (int token = 0; token < tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            for (int dim = rotary_dim; dim < head_dim; ++dim) {
                const std::size_t dense  = dense_index(head_dim, heads, token, head, dim);
                const std::size_t stored = static_cast<std::size_t>(token) * token_stride +
                                           static_cast<std::size_t>(head) * head_dim + dim;
                if (got_storage[stored] != before_dense[dense]) {
                    std::cerr << label << ": non-rotary dimension changed at token=" << token
                              << " head=" << head << " dim=" << dim << '\n';
                    return 1;
                }
            }
        }
    }
    return 0;
}

int verify_padding(const std::string& label, const std::vector<std::uint16_t>& storage,
                   int dense_token_elements, int token_stride, int tokens, std::uint16_t padding) {
    for (int token = 0; token < tokens; ++token) {
        for (int element = dense_token_elements; element < token_stride; ++element) {
            if (storage[static_cast<std::size_t>(token) * token_stride + element] != padding) {
                std::cerr << label << ": token padding changed at token=" << token
                          << " element=" << element << '\n';
                return 1;
            }
        }
    }
    return 0;
}

int run_pair_case(const Geometry& geometry, int q_heads, int k_heads, int first_position,
                  int q_padding = 0, int k_padding = 0) {
    constexpr std::uint16_t kPadding = 0x3f81U;
    const int q_dense_per_token      = geometry.head_dim * q_heads;
    const int k_dense_per_token      = geometry.head_dim * k_heads;
    const int q_stride               = q_dense_per_token + q_padding;
    const int k_stride               = k_dense_per_token + k_padding;

    const auto q =
        make_bf16_input(dense_elements(geometry.head_dim, q_heads, geometry.tokens), 0x1001U);
    const auto k =
        make_bf16_input(dense_elements(geometry.head_dim, k_heads, geometry.tokens), 0x2001U);
    const auto q_before = to_bf16_bits(q);
    const auto k_before = to_bf16_bits(k);
    const auto q_storage =
        make_strided_storage(q_before, q_dense_per_token, q_stride, geometry.tokens, kPadding);
    const auto k_storage =
        make_strided_storage(k_before, k_dense_per_token, k_stride, geometry.tokens, kPadding);
    const auto positions  = make_positions(geometry.axes, geometry.tokens, first_position);
    const auto q_expected = rope_oracle(q, positions, geometry, q_heads);
    const auto k_expected = rope_oracle(k, positions, geometry, k_heads);

    GuardedDeviceBuffer q_device(q_storage.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer k_device(k_storage.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer position_device(positions.size() * sizeof(int));
    q_device.copy_from_host(q_storage.data(), q_device.bytes());
    k_device.copy_from_host(k_storage.data(), k_device.bytes());
    position_device.copy_from_host(positions.data(), position_device.bytes());

    Tensor position_tensor(position_device.data(), DType::I32, {geometry.tokens, geometry.axes});
    Tensor q_tensor(q_device.data(), DType::BF16, {geometry.head_dim, q_heads, geometry.tokens});
    Tensor k_tensor(k_device.data(), DType::BF16, {geometry.head_dim, k_heads, geometry.tokens});
    q_tensor.nb[2] = static_cast<std::int64_t>(q_stride) * sizeof(std::uint16_t);
    k_tensor.nb[2] = static_cast<std::int64_t>(k_stride) * sizeof(std::uint16_t);

    ops::rope(position_tensor, geometry.rotary_dim, geometry.theta, q_tensor, k_tensor, nullptr);
    cuda_synchronize();

    const auto q_got        = from_device<std::uint16_t>(q_device.data(), q_storage.size());
    const auto k_got        = from_device<std::uint16_t>(k_device.data(), k_storage.size());
    const std::string label = geometry.label;
    int failures            = 0;
    failures += verify_rope_profile(
        label + " q", gather_dense(q_got, q_dense_per_token, q_stride, geometry.tokens), q_expected,
        q, geometry, q_heads);
    failures += verify_rope_profile(
        label + " k", gather_dense(k_got, k_dense_per_token, k_stride, geometry.tokens), k_expected,
        k, geometry, k_heads);
    failures += verify_passthrough(label + " q", q_got, q_before, geometry.head_dim, q_heads,
                                   geometry.tokens, geometry.rotary_dim, q_stride);
    failures += verify_passthrough(label + " k", k_got, k_before, geometry.head_dim, k_heads,
                                   geometry.tokens, geometry.rotary_dim, k_stride);
    failures +=
        verify_padding(label + " q", q_got, q_dense_per_token, q_stride, geometry.tokens, kPadding);
    failures +=
        verify_padding(label + " k", k_got, k_dense_per_token, k_stride, geometry.tokens, kPadding);
    failures += verify_exact((label + " positions").c_str(),
                             from_device<int>(position_device.data(), positions.size()), positions);
    failures += q_device.verify_guards((label + " q guards").c_str());
    failures += k_device.verify_guards((label + " k guards").c_str());
    failures += position_device.verify_guards((label + " position guards").c_str());
    return failures;
}

int run_single_case(const Geometry& geometry, int heads, int first_position, int padding = 0) {
    constexpr std::uint16_t kPadding = 0x3f81U;
    const int dense_per_token        = geometry.head_dim * heads;
    const int token_stride           = dense_per_token + padding;
    const auto input =
        make_bf16_input(dense_elements(geometry.head_dim, heads, geometry.tokens), 0x3001U);
    const auto before = to_bf16_bits(input);
    const auto storage =
        make_strided_storage(before, dense_per_token, token_stride, geometry.tokens, kPadding);
    const auto positions = make_positions(geometry.axes, geometry.tokens, first_position);
    const auto expected  = rope_oracle(input, positions, geometry, heads);

    GuardedDeviceBuffer device(storage.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer position_device(positions.size() * sizeof(int));
    device.copy_from_host(storage.data(), device.bytes());
    position_device.copy_from_host(positions.data(), position_device.bytes());

    Tensor position_tensor(position_device.data(), DType::I32, {geometry.tokens, geometry.axes});
    Tensor tensor(device.data(), DType::BF16, {geometry.head_dim, heads, geometry.tokens});
    tensor.nb[2] = static_cast<std::int64_t>(token_stride) * sizeof(std::uint16_t);
    ops::rope(position_tensor, geometry.rotary_dim, geometry.theta, tensor, nullptr);
    cuda_synchronize();

    const auto got          = from_device<std::uint16_t>(device.data(), storage.size());
    const std::string label = std::string(geometry.label) + " single";
    int failures            = 0;
    failures += verify_rope_profile(
        label, gather_dense(got, dense_per_token, token_stride, geometry.tokens), expected, input,
        geometry, heads);
    failures += verify_passthrough(label, got, before, geometry.head_dim, heads, geometry.tokens,
                                   geometry.rotary_dim, token_stride);
    failures +=
        verify_padding(label, got, dense_per_token, token_stride, geometry.tokens, kPadding);
    failures += verify_exact((label + " positions").c_str(),
                             from_device<int>(position_device.data(), positions.size()), positions);
    failures += device.verify_guards((label + " guards").c_str());
    failures += position_device.verify_guards((label + " position guards").c_str());
    return failures;
}

// Real Qwen4 companion geometry. Odd token strides exercise the generic
// scalar fallback as a supplementary exact control; the FP64 oracle remains
// independent of both implementations. Replay changes positions and operands.
int run_qwen4_dflash_case(int tokens, int first_position, bool pair) {
    const Geometry geometry{"Qwen4 DF2 split heads", 128, 128, 1, tokens, kTextTheta};
    const int q_heads = pair ? 16 : 2, k_heads = pair ? 2 : 0;
    const int q_width = 128 * q_heads, k_width = 128 * k_heads;
    constexpr std::uint16_t padding = 0x3f81;
    GuardedDeviceBuffer q(q_width * tokens * 2), k(std::max(1, k_width * tokens) * 2);
    GuardedDeviceBuffer qr((q_width + 1) * tokens * 2), kr((k_width + 1) * tokens * 2);
    GuardedDeviceBuffer positions(tokens * sizeof(int));
    Tensor tq(q.data(), DType::BF16, {128, q_heads, tokens});
    Tensor tk(k.data(), DType::BF16, {128, std::max(1, k_heads), tokens});
    Tensor rq(qr.data(), DType::BF16, {128, q_heads, tokens});
    Tensor rk(kr.data(), DType::BF16, {128, std::max(1, k_heads), tokens});
    rq.nb[2] = (q_width + 1) * 2; rk.nb[2] = (k_width + 1) * 2;
    Tensor tp(positions.data(), DType::I32, {tokens});
    cudaStream_t stream; cudaGraph_t graph; cudaGraphExec_t executable;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "DF2 rope stream");
    const auto invoke = [&] {
        if (pair) ops::rope(tp, 128, kTextTheta, tq, tk, stream);
        else ops::rope(tp, 128, kTextTheta, tq, stream);
    };
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "DF2 rope capture");
    invoke();
    cuda_check(cudaStreamEndCapture(stream, &graph), "DF2 rope capture end");
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "DF2 rope instantiate");
    int failures = 0;
    for (int replay = 0; replay < 2; ++replay) {
        const auto q_input = make_bf16_input(q_width * tokens, 0x9101 + replay);
        const auto k_input = make_bf16_input(k_width * tokens, 0x9201 + replay);
        const auto qb = to_bf16_bits(q_input), kb = to_bf16_bits(k_input);
        const auto pi = make_positions(1, tokens, first_position + 17 * replay);
        const auto qs = make_strided_storage(qb, q_width, q_width + 1, tokens, padding);
        const auto ks = make_strided_storage(kb, k_width, k_width + 1, tokens, padding);
        q.copy_from_host(qb.data(), qb.size() * 2); qr.copy_from_host(qs.data(), qs.size() * 2);
        if (pair) { k.copy_from_host(kb.data(), kb.size() * 2); kr.copy_from_host(ks.data(), ks.size() * 2); }
        positions.copy_from_host(pi.data(), pi.size() * sizeof(int));
        // Guarded uploads use the legacy stream; this capture uses a
        // nonblocking stream and must explicitly retire those transfers.
        cuda_synchronize();
        cuda_check(cudaGraphLaunch(executable, stream), "DF2 rope replay");
        if (pair) ops::rope(tp, 128, kTextTheta, rq, rk, stream);
        else ops::rope(tp, 128, kTextTheta, rq, stream);
        cuda_synchronize(stream);
        const auto verify = [&](GuardedDeviceBuffer& actual, GuardedDeviceBuffer& reference,
                                const std::vector<float>& input, int heads) {
            const int width = heads * 128;
            const auto output = from_device<std::uint16_t>(actual.data(), input.size());
            const auto control = from_device<std::uint16_t>(reference.data(), (width + 1) * tokens);
            std::vector<std::uint16_t> dense(input.size());
            for (int t = 0; t < tokens; ++t)
                std::copy_n(control.data() + t * (width + 1), width, dense.data() + t * width);
            int count = verify_exact("DF2 scalar split/generic", output, dense);
            count += verify_rope_profile(geometry.label,
                gather_dense(output, width, width, tokens), rope_oracle(input, pi, geometry, heads),
                input, geometry, heads);
            count += verify_padding("DF2 scalar fallback", control, width, width + 1, tokens, padding);
            return count;
        };
        failures += verify(q, qr, q_input, q_heads);
        if (pair) failures += verify(k, kr, k_input, k_heads);
        const auto q_graph = from_device<std::uint16_t>(q.data(), qb.size());
        const auto k_graph = pair ? from_device<std::uint16_t>(k.data(), kb.size()) : kb;
        q.copy_from_host(qb.data(), qb.size() * 2);
        if (pair) k.copy_from_host(kb.data(), kb.size() * 2);
        cuda_synchronize();
        invoke(); cuda_synchronize(stream);
        failures += verify_exact("DF2 rope changed Graph/eager Q",
            from_device<std::uint16_t>(q.data(), qb.size()), q_graph);
        if (pair) failures += verify_exact("DF2 rope changed Graph/eager K",
            from_device<std::uint16_t>(k.data(), kb.size()), k_graph);
    }
    failures += q.verify_guards("DF2 query") + k.verify_guards("DF2 key") +
                qr.verify_guards("DF2 generic query") + kr.verify_guards("DF2 generic key") +
                positions.verify_guards("DF2 positions");
    cuda_check(cudaGraphExecDestroy(executable), "DF2 rope executable destroy");
    cuda_check(cudaGraphDestroy(graph), "DF2 rope graph destroy");
    cuda_check(cudaStreamDestroy(stream), "DF2 rope stream destroy");
    return failures;
}

int run_vision_packed_case() {
    constexpr int kHeadDim = 72;
    constexpr int kHeads   = 16;
    constexpr int kTokens  = 11;
    constexpr int kPlane   = kHeadDim * kHeads;
    constexpr int kStride  = 3 * kPlane;
    constexpr Geometry geometry{"vision packed qkv", kHeadDim, kHeadDim, 2, kTokens, kVisionTheta};

    const auto q      = make_bf16_input(dense_elements(kHeadDim, kHeads, kTokens), 0x4001U);
    const auto k      = make_bf16_input(dense_elements(kHeadDim, kHeads, kTokens), 0x4002U);
    const auto v      = make_bf16_input(dense_elements(kHeadDim, kHeads, kTokens), 0x4003U);
    const auto q_bits = to_bf16_bits(q);
    const auto k_bits = to_bf16_bits(k);
    const auto v_bits = to_bf16_bits(v);
    std::vector<std::uint16_t> packed(static_cast<std::size_t>(kStride) * kTokens);
    for (int token = 0; token < kTokens; ++token) {
        const std::size_t dense_base  = static_cast<std::size_t>(token) * kPlane;
        const std::size_t packed_base = static_cast<std::size_t>(token) * kStride;
        std::copy_n(q_bits.data() + dense_base, kPlane, packed.data() + packed_base);
        std::copy_n(k_bits.data() + dense_base, kPlane, packed.data() + packed_base + kPlane);
        std::copy_n(v_bits.data() + dense_base, kPlane, packed.data() + packed_base + 2 * kPlane);
    }
    std::vector<int> positions(2 * kTokens);
    for (int token = 0; token < kTokens; ++token) {
        positions[token]           = token / 4;
        positions[kTokens + token] = token % 4;
    }
    const auto q_expected = rope_oracle(q, positions, geometry, kHeads);
    const auto k_expected = rope_oracle(k, positions, geometry, kHeads);

    GuardedDeviceBuffer packed_device(packed.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer position_device(positions.size() * sizeof(int));
    packed_device.copy_from_host(packed.data(), packed_device.bytes());
    position_device.copy_from_host(positions.data(), position_device.bytes());

    auto* packed_data = static_cast<std::uint16_t*>(packed_device.data());
    Tensor position_tensor(position_device.data(), DType::I32, {kTokens, 2});
    Tensor q_tensor(packed_data, DType::BF16, {kHeadDim, kHeads, kTokens});
    Tensor k_tensor(packed_data + kPlane, DType::BF16, {kHeadDim, kHeads, kTokens});
    q_tensor.nb[2] = static_cast<std::int64_t>(kStride) * sizeof(std::uint16_t);
    k_tensor.nb[2] = static_cast<std::int64_t>(kStride) * sizeof(std::uint16_t);
    ops::rope(position_tensor, kHeadDim, kVisionTheta, q_tensor, k_tensor, nullptr);
    cuda_synchronize();

    const auto got = from_device<std::uint16_t>(packed_device.data(), packed.size());
    std::vector<std::uint16_t> q_storage(static_cast<std::size_t>(kStride) * kTokens);
    std::vector<std::uint16_t> k_storage(static_cast<std::size_t>(kStride) * kTokens);
    for (int token = 0; token < kTokens; ++token) {
        const std::size_t packed_base = static_cast<std::size_t>(token) * kStride;
        std::copy_n(got.data() + packed_base, kPlane, q_storage.data() + packed_base);
        std::copy_n(got.data() + packed_base + kPlane, kPlane, k_storage.data() + packed_base);
    }

    int failures = 0;
    failures +=
        verify_rope_profile("vision packed q", gather_dense(q_storage, kPlane, kStride, kTokens),
                            q_expected, q, geometry, kHeads);
    failures +=
        verify_rope_profile("vision packed k", gather_dense(k_storage, kPlane, kStride, kTokens),
                            k_expected, k, geometry, kHeads);
    for (int token = 0; token < kTokens; ++token) {
        const std::size_t dense_base  = static_cast<std::size_t>(token) * kPlane;
        const std::size_t packed_base = static_cast<std::size_t>(token) * kStride;
        if (!std::equal(v_bits.begin() + static_cast<std::ptrdiff_t>(dense_base),
                        v_bits.begin() + static_cast<std::ptrdiff_t>(dense_base + kPlane),
                        got.begin() + static_cast<std::ptrdiff_t>(packed_base + 2 * kPlane))) {
            std::cerr << "vision packed qkv: V plane changed at token=" << token << '\n';
            ++failures;
            break;
        }
    }
    failures += verify_exact("vision packed positions",
                             from_device<int>(position_device.data(), positions.size()), positions);
    failures += packed_device.verify_guards("vision packed qkv guards");
    failures += position_device.verify_guards("vision packed position guards");
    return failures;
}

int run_qk_rmsnorm_rope_case(int tokens, int first_position) {
    constexpr int dim = 256;
    constexpr float eps = 1.0e-6F;
    const Geometry geometry{"TP4 qk rmsnorm + rope", dim, 64, 1, tokens, kTextTheta};
    const auto q = make_bf16_input(dense_elements(dim, 6, tokens), 0x5001U);
    const auto k = make_bf16_input(dense_elements(dim, 1, tokens), 0x5002U);
    const auto qw = make_bf16_input(dim, 0x5003U);
    const auto kw = make_bf16_input(dim, 0x5004U);
    const auto positions = make_positions(1, tokens, first_position);
    GuardedDeviceBuffer q_input(q.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer k_input(k.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer q_weight(dim * sizeof(std::uint16_t));
    GuardedDeviceBuffer k_weight(dim * sizeof(std::uint16_t));
    GuardedDeviceBuffer q_output(q_input.bytes()), k_output(k_input.bytes());
    GuardedDeviceBuffer q_separate(q_input.bytes()), k_separate(k_input.bytes());
    GuardedDeviceBuffer pos_buffer(positions.size() * sizeof(int));
    q_input.copy_from_host(to_bf16_bits(q).data(), q_input.bytes());
    k_input.copy_from_host(to_bf16_bits(k).data(), k_input.bytes());
    q_weight.copy_from_host(to_bf16_bits(qw).data(), q_weight.bytes());
    k_weight.copy_from_host(to_bf16_bits(kw).data(), k_weight.bytes());
    pos_buffer.copy_from_host(positions.data(), pos_buffer.bytes());
    const Tensor tq(q_input.data(), DType::BF16, {dim, 6, tokens});
    const Tensor tk(k_input.data(), DType::BF16, {dim, 1, tokens});
    const Tensor twq(q_weight.data(), DType::BF16, {dim});
    const Tensor twk(k_weight.data(), DType::BF16, {dim});
    const Tensor tp(pos_buffer.data(), DType::I32, {tokens});
    Tensor oq(q_output.data(), DType::BF16, {dim, 6, tokens});
    Tensor ok(k_output.data(), DType::BF16, {dim, 1, tokens});
    Tensor rq(q_separate.data(), DType::BF16, {dim, 6, tokens});
    Tensor rk(k_separate.data(), DType::BF16, {dim, 1, tokens});
    ops::qk_rmsnorm_rope(tq, tk, twq, twk, eps, tp, 64, kTextTheta, {}, oq, ok, nullptr);
    ops::rmsnorm(tq, twq, eps, true, rq, nullptr);
    ops::rmsnorm(tk, twk, eps, true, rk, nullptr);
    ops::rope(tp, 64, kTextTheta, rq, rk, nullptr);
    cuda_synchronize();

    const auto verify = [&](int heads, const std::vector<float>& input,
                            const std::vector<float>& weight, const GuardedDeviceBuffer& output,
                            const GuardedDeviceBuffer& separate) {
        std::vector<float> normalized(input.size());
        for (std::size_t base = 0; base < input.size(); base += dim) {
            double sum = 0.0;
            for (int i = 0; i < dim; ++i) {
                const double x = input[base + i];
                sum += x * x;
            }
            const double denominator = std::sqrt(sum / dim + eps);
            for (int i = 0; i < dim; ++i) {
                const double value = input[base + i] * (1.0 + weight[i]) / denominator;
                normalized[base + i] = bf16_to_f32(f32_to_bf16(static_cast<float>(value)));
            }
        }
        const auto bits = from_device<std::uint16_t>(output.data(), input.size());
        const auto expected = rope_oracle(normalized, positions, geometry, heads);
        const auto actual = gather_dense(bits, dim * heads, dim * heads, tokens);
        int failures = verify_rope_profile(geometry.label, actual, expected, normalized,
                                           geometry, heads);
        failures += verify_exact(geometry.label, bits,
                                 from_device<std::uint16_t>(separate.data(), input.size()));
        failures += output.verify_guards(geometry.label);
        return failures;
    };
    int failures = verify(6, q, qw, q_output, q_separate) +
                   verify(1, k, kw, k_output, k_separate);
#ifdef NINFER_VOLTA_BUILD
    GuardedDeviceBuffer coefficients(2 * 32 * tokens * sizeof(float));
    Tensor image(coefficients.data(), DType::FP32, {2, 32, tokens});
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "rope image stream");
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "rope image capture");
    ops::prepare_rope_r64_image(tp, kTextTheta, image, stream);
    ops::qk_rmsnorm_rope(tq, tk, twq, twk, eps, tp, 64, kTextTheta, {}, oq, ok, stream, image);
    cuda_check(cudaStreamEndCapture(stream, &graph), "rope image capture end");
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "rope image graph");
    for (int offset : {0, 1, 85'002, 177'009}) {
        const auto changed = make_positions(1, tokens, first_position + offset);
        pos_buffer.copy_from_host(changed.data(), pos_buffer.bytes());
        cuda_check(cudaGraphLaunch(executable, stream), "rope image replay");
        ops::qk_rmsnorm_rope(tq, tk, twq, twk, eps, tp, 64, kTextTheta, {}, rq, rk, stream);
        cuda_check(cudaStreamSynchronize(stream), "rope image replay completion");
        failures += verify_exact("rope image Q",
            from_device<std::uint16_t>(q_output.data(), q.size()),
            from_device<std::uint16_t>(q_separate.data(), q.size()));
        failures += verify_exact("rope image K",
            from_device<std::uint16_t>(k_output.data(), k.size()),
            from_device<std::uint16_t>(k_separate.data(), k.size()));
        failures += coefficients.verify_guards("rope image guards");
    }
    cuda_check(cudaGraphExecDestroy(executable), "rope image executable destroy");
    cuda_check(cudaGraphDestroy(graph), "rope image definition destroy");
    cuda_check(cudaStreamDestroy(stream), "rope image stream destroy");
#endif
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;

    // Text pair form: both registered checkpoint geometries, decode/prefill, and 1-D/MRoPE.
    failures += run_pair_case({"27b text decode", 256, 64, 1, 1, kTextTheta}, 24, 4, 31);
    failures += run_pair_case({"27b text mrope prefill", 256, 64, 3, 128, kTextTheta}, 24, 4, 4096);
    failures +=
        run_pair_case({"35b text native-context tail", 256, 64, 1, 7, kTextTheta}, 16, 2, 262'137);
    failures += run_pair_case({"35b text mrope", 256, 64, 3, 7, kTextTheta}, 16, 2, 2048, 16, 8);

    // MTP bulk K append uses the single-tensor form; proposal tail uses the pair form above.
    failures += run_single_case({"27b mtp k mrope", 256, 64, 3, 128, kTextTheta}, 4, 8192);
    failures += run_single_case({"35b mtp k text", 256, 64, 1, 5, kTextTheta}, 2, 16384, 8);

    failures += run_vision_packed_case();
    failures += run_qk_rmsnorm_rope_case(1, 2048);
    failures += run_qk_rmsnorm_rope_case(5, 85'000);
    failures += run_qk_rmsnorm_rope_case(8, 2'048);

    // DFlash proposal consumes 2..16 tokens; context append uses the single-K form.
    failures += run_pair_case({"35b dflash proposal", 128, 128, 1, 16, kTextTheta}, 32, 8, 262'128);
    failures +=
        run_single_case({"35b dflash context k", 128, 128, 1, 128, kTextTheta}, 8, 131'072, 16);

    for (int tokens : {1, 7, 8, 128, 2048}) {
        for (int position : {2048, 85000, 262144, 1'046'000}) {
            failures += run_qwen4_dflash_case(tokens, position, true);
            failures += run_qwen4_dflash_case(tokens, position, false);
        }
    }

    // Qwen4 index queries and compressed group keys use the main D256/R64
    // frequency image in D128 storage, including the native 1M position tail.
    failures += run_pair_case({"Qwen4 QSA verify", 128, 64, 1, 6, kTextTheta}, 4, 1, 84'997);
    failures += run_single_case({"Qwen4 QSA compressed key", 128, 64, 1, 5, kTextTheta}, 1, 1'048'568);
    failures += run_pair_case({"Qwen4 QSA MRoPE", 128, 64, 3, 6, kTextTheta}, 4, 1, 850);
    failures += run_single_case({"Qwen4 QSA compressed key MRoPE", 128, 64, 3, 5, kTextTheta}, 1, 1'047'568);
    failures += run_pair_case({"Qwen4 main native 1M",256,64,1,6,kTextTheta},16,2,1'048'568);
    for(int position:{262143,262144,372000,524288,786432})
        failures+=run_pair_case({"Qwen4 native long index/main boundary",256,64,1,6,kTextTheta},8,1,position);

    std::cout << (failures == 0 ? "OK" : "FAIL") << " rope correctness\n";
    return failures == 0 ? 0 : 1;
}
