// TP4 collectives against independent mathematical/byte-relocation oracles.
// Also replay back-to-back in-place reductions from one four-device CUDA Graph.
#include "ninfer/ops/allreduce.h"

#include "ops/launcher/allreduce.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "core/decode_graph.h"
#ifdef NINFER_VOLTA_BUILD
#include "ops/linear/w8/w8_prepack_sm70.h"
#include "ops/linear/fp8/fp8_prepack_sm70.h"
#include "ninfer/ops/dflash_selector.h"
#endif

#include <cuda_fp16.h>

#include <array>
#include <bit>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace ninfer;

namespace {
struct Allocation {
    int device;
    void* pointer = nullptr;
    Allocation(int id, std::size_t bytes) : device(id) {
        CUDA_CHECK(cudaSetDevice(device));
        CUDA_CHECK(cudaMalloc(&pointer, bytes));
    }
    ~Allocation() { cudaSetDevice(device); cudaFree(pointer); }
};

std::uint16_t bf16(double value) {
    const auto word = std::bit_cast<std::uint32_t>(static_cast<float>(value));
    return static_cast<std::uint16_t>((word + 0x7fffU + ((word >> 16) & 1U)) >> 16);
}
double represented(std::uint16_t word) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(word) << 16);
}
void synchronize(const ExecutionContext& ec) {
    for (int r = 0; r < ec.device_count; ++r) {
        CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));
        ec.dev[r]->synchronize();
    }
}

template<class Body>
DecodeGraphDefinition capture(const ExecutionContext& ec, Body body) {
    std::array<std::unique_ptr<DecodeGraphPeerBridge>, 3> bridges;
    std::array<DecodeGraphPeerCapture, 3> peers;
    for (int r = 1; r < ec.device_count; ++r) {
        bridges[r - 1] = std::make_unique<DecodeGraphPeerBridge>(ec.dev[0]->device,
                                                                 ec.dev[r]->device);
        peers[r - 1] = {bridges[r - 1].get(), ec.dev[r]->stream};
    }
    CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));
    DecodeGraphDefinition definition;
    definition.capture(ec.dev[0]->stream, body, std::span(peers).first(ec.device_count - 1));
    // Exercise the production enrollment and exception-cleanup implementation.
    return definition;
}

int reduce_case(const ExecutionContext& ec, const ops::PeerEvents& events, int count,bool fp16=false) {
    const auto dtype=fp16?DType::FP16:DType::BF16;
    const auto encode=[&](double value){return fp16?std::bit_cast<std::uint16_t>(static_cast<_Float16>(value)):bf16(value);};
    const auto decode=[&](std::uint16_t value){return fp16?static_cast<double>(std::bit_cast<_Float16>(value)):represented(value);};
    constexpr int guard = 16;
    constexpr std::uint16_t sentinel = 0x5a5a;
    std::array<std::unique_ptr<Allocation>, 4> allocations, scratch;
    std::array<Tensor, 4> buffers, staging;
    std::array<std::vector<std::uint16_t>, 4> inputs;
    std::vector<std::uint16_t> expected(count), twice(count);
    for (int r = 0; r < 4; ++r) {
        allocations[r] = std::make_unique<Allocation>(ec.dev[r]->device, (count + 2 * guard) * 2);
        scratch[r] = std::make_unique<Allocation>(ec.dev[r]->device, (4 * count + 2 * guard) * 2);
        buffers[r] = Tensor(static_cast<std::uint16_t*>(allocations[r]->pointer) + guard,
                            dtype, {count});
        staging[r] = Tensor(static_cast<std::uint16_t*>(scratch[r]->pointer) + guard,
                            dtype, {count, 4});
        inputs[r].assign(count + 2 * guard, sentinel);
        for (int i = 0; i < count; ++i) {
            inputs[r][guard + i] = encode((double((i * (r + 3) + r * 17) % 1021) - 510) / 64);
        }
    }
    if(fp16){
        // A half midpoint plus a representable smaller contribution must
        // round above the midpoint. An intermediate FP32 sum can erase it.
        for(int i=0;i<std::min(count,14);++i){
            const int exponent=i/2;const double sign=i&1?-1.:1.;
            inputs[0][guard+i]=encode(sign*std::ldexp(1.,exponent));
            inputs[1][guard+i]=encode(sign*std::ldexp(1.,exponent-11));
            inputs[2][guard+i]=encode(sign*std::ldexp(1.,exponent-24));
            inputs[3][guard+i]=encode(0.);
        }
    }
    for (int i = 0; i < count; ++i) {
        double ideal = 0;
        for (int r = 0; r < 4; ++r) { ideal += decode(inputs[r][guard + i]); }
        expected[i] = encode(ideal);
        // The first Op's BF16 output is a public storage boundary.
        twice[i] = encode(4 * decode(expected[i]));
    }
    const auto reset = [&] {
        for (int r = 0; r < 4; ++r) {
            CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));
            CUDA_CHECK(cudaMemcpyAsync(allocations[r]->pointer, inputs[r].data(), inputs[r].size() * 2,
                                       cudaMemcpyHostToDevice, ec.dev[r]->stream));
            std::vector<std::uint16_t> empty(4 * count + 2 * guard, sentinel);
            CUDA_CHECK(cudaMemcpyAsync(scratch[r]->pointer, empty.data(), empty.size() * 2,
                                       cudaMemcpyHostToDevice, ec.dev[r]->stream));
            ec.dev[r]->synchronize();
        }
    };
    const auto verify = [&](const std::vector<std::uint16_t>& oracle) {
        int failures = 0;
        synchronize(ec);
        for (int r = 0; r < 4; ++r) {
            CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));
            std::vector<std::uint16_t> actual(count + 2 * guard);
            CUDA_CHECK(cudaMemcpy(actual.data(), allocations[r]->pointer, actual.size() * 2,
                                   cudaMemcpyDeviceToHost));
            for (int i = 0; i < count; ++i) {
                if (actual[guard + i] != oracle[i]) { ++failures; break; }
            }
            for (int i = 0; i < guard; ++i) {
                if (actual[i] != sentinel || actual[count + guard + i] != sentinel) { ++failures; }
            }
            std::array<std::uint16_t, guard> edge;
            for (int offset : {0, 4 * count + guard}) {
                CUDA_CHECK(cudaMemcpy(edge.data(), static_cast<std::uint16_t*>(scratch[r]->pointer) + offset,
                                       sizeof(edge), cudaMemcpyDeviceToHost));
                for (auto word : edge) { if (word != sentinel) { ++failures; } }
            }
        }
        return failures;
    };
    reset();
    ops::allreduce_sum(buffers, staging, ec, events);
    int failures = verify(expected);
    auto graph = capture(ec, [&] {
        ops::allreduce_sum(buffers, staging, ec, events);
        ops::allreduce_sum(buffers, staging, ec, events);
    });
    DecodeGraphExecutable executable;
    executable.instantiate(graph);
    for (int replay = 0; replay < 3; ++replay) {
        reset();
        CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));
        executable.launch(ec.dev[0]->stream);
        failures += verify(twice);
    }
    // Decode alternates one-token, MTP verification and partially filled blocks.
    // Reuse one transport across a long captured chain with changing message sizes.
    // The oracle applies each public BF16 output boundary independently.
    if (count == 5120 * 64) {
        const std::array<int, 6> sizes{5120, 5120 * 5, 5128, 5120 * 20, 5120 * 40, count};
        std::array<std::vector<std::uint16_t>, 4> logical = inputs;
        for (int round = 0; round < 8; ++round) {
            for (int size : sizes) {
                for (int i = 0; i < size; ++i) {
                    double sum = 0;
                    for (int r = 0; r < 4; ++r) { sum += represented(logical[r][guard + i]); }
                    for (int r = 0; r < 4; ++r) { logical[r][guard + i] = encode(sum); }
                }
            }
        }
        std::vector<std::uint16_t> mixed_oracle(logical[0].begin() + guard,
                                                logical[0].begin() + guard + count);
        auto mixed = capture(ec, [&] {
            for (int round = 0; round < 8; ++round) {
                for (int size : sizes) {
                    auto views = buffers;
                    for (int r = 0; r < 4; ++r) {
                        views[r] = Tensor(buffers[r].data, DType::BF16, {size});
                    }
                    ops::allreduce_sum(views, staging, ec, events);
                }
            }
        });
        DecodeGraphExecutable mixed_executable;
        mixed_executable.instantiate(mixed);
        for (int replay = 0; replay < 3; ++replay) {
            reset();
            CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));
            mixed_executable.launch(ec.dev[0]->stream);
            failures += verify(mixed_oracle);
        }
    }
    std::cout << "TP4 reduce count=" << count << " direct=" << events.direct_peer_access()
              << " failures=" << failures << '\n';
    return failures;
}

int residual_norm_case(const ExecutionContext& ec, const ops::PeerEvents& events, bool add_residual) {
    constexpr int width = 5120, rows = 5, count = width * rows;
    std::array<std::unique_ptr<Allocation>, 4> data, scratch, weights, residuals, norms;
    std::array<Tensor, 4> partial, staging, weight, residual, output;
    std::array<std::vector<std::uint16_t>, 4> input;
    std::vector<std::uint16_t> host_weight(width), host_residual(count);
    for (int i = 0; i < width; ++i) host_weight[i] = bf16((i % 43 - 21) / 64.);
    for (int rank = 0; rank < 4; ++rank) {
        const int device = ec.dev[rank]->device;
        data[rank] = std::make_unique<Allocation>(device, count * 2);
        scratch[rank] = std::make_unique<Allocation>(device, count * 8);
        weights[rank] = std::make_unique<Allocation>(device, width * 2);
        residuals[rank] = std::make_unique<Allocation>(device, count * 2);
        norms[rank] = std::make_unique<Allocation>(device, count * 2);
        partial[rank] = Tensor(data[rank]->pointer, DType::BF16, {width, rows});
        staging[rank] = Tensor(scratch[rank]->pointer, DType::BF16, {width, rows, 4});
        weight[rank] = Tensor(weights[rank]->pointer, DType::BF16, {width});
        residual[rank] = Tensor(residuals[rank]->pointer, DType::BF16, {width, rows});
        output[rank] = Tensor(norms[rank]->pointer, DType::BF16, {width, rows});
        input[rank].resize(count);
        CUDA_CHECK(cudaMemcpy(weight[rank].data, host_weight.data(), width * 2,
                              cudaMemcpyHostToDevice));
    }
    const auto reset = [&](int seed) {
        for (int i = 0; i < count; ++i) {
            host_residual[i] = bf16(((i * 19 + seed * 31) % 1021 - 510) / 512.);
        }
        for (int rank = 0; rank < 4; ++rank) {
            CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
            for (int i = 0; i < count; ++i) {
                input[rank][i] = bf16(((i * (rank + 3) + seed * 17) % 1009 - 504) / 1024.);
            }
            CUDA_CHECK(cudaMemcpy(partial[rank].data, input[rank].data(), count * 2,
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(residual[rank].data, host_residual.data(), count * 2,
                                  cudaMemcpyHostToDevice));
        }
    };
    const auto run = [&] {
        const ops::ReplicatedRmsNorm norm{weight, output, 1.e-6f, true};
        if (add_residual) {
            ops::allreduce_sum_residual_rmsnorm(partial, residual, staging, norm, ec, events);
        } else {
            ops::detail::allreduce_projected_sum_rmsnorm(partial, staging, norm, ec, events);
        }
    };
    const auto read = [&](const auto& tensors) {
        std::array<std::vector<std::uint16_t>, 4> values;
        synchronize(ec);
        for (int rank = 0; rank < 4; ++rank) {
            CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
            values[rank].resize(count);
            CUDA_CHECK(cudaMemcpy(values[rank].data(), tensors[rank].data, count * 2,
                                  cudaMemcpyDeviceToHost));
        }
        return values;
    };
    auto graph = capture(ec, run);
    DecodeGraphExecutable executable;
    executable.instantiate(graph);
    int failures = 0;
    for (int trial = 0; trial < 3; ++trial) {
        reset(trial);
        ops::allreduce_sum(partial, staging, ec, events);
        for (int rank = 0; rank < 4; ++rank) {
            CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
            if (add_residual) ops::residual_add(partial[rank], residual[rank], ec.dev[rank]->stream);
            ops::rmsnorm(add_residual ? residual[rank] : partial[rank],
                         weight[rank], 1.e-6f, true, output[rank],
                         ec.dev[rank]->stream);
        }
        const auto baseline_norm = read(output);
        const auto baseline_residual = read(add_residual ? residual : partial);
        reset(trial);
        if (trial == 0) run();
        else {
            CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));
            executable.launch(ec.dev[0]->stream);
        }
        failures += read(output) != baseline_norm;
        failures += read(add_residual ? residual : partial) != baseline_residual;
        for (int row = 0; row < rows; ++row) {
            double squares = 0.;
            for (int column = 0; column < width; ++column) {
                const int i = row * width + column;
                double sum = 0.;
                for (const auto& rank : input) sum += represented(rank[i]);
                const auto expected = add_residual
                    ? bf16(represented(bf16(sum)) + represented(host_residual[i])) : bf16(sum);
                if (baseline_residual[0][i] != expected) { ++failures; break; }
                const double x = represented(expected);
                squares += x * x;
            }
            const double inverse = 1. / std::sqrt(squares / width + 1.e-6);
            for (int column = 0; column < width; ++column) {
                const int i = row * width + column;
                const double ideal = represented(baseline_residual[0][i]) * inverse *
                                     (1. + represented(host_weight[column]));
                if (std::abs(represented(baseline_norm[0][i]) - ideal) >
                    0.004 * std::abs(ideal) + 2.e-5) {
                    ++failures;
                    break;
                }
            }
        }
    }
    std::cout << "TP4 sum/RMSNorm residual=" << add_residual << " direct=" << events.direct_peer_access()
              << " failures=" << failures << '\n';
    return failures;
}

int norm_case(const ExecutionContext& ec, const ops::PeerEvents& events, bool unit_offset) {
    constexpr int width = 5120, rows = 64, count = width * rows;
    std::array<std::unique_ptr<Allocation>, 4> data, scratch, weights, norms, images;
    std::array<Tensor, 4> buffers, staging, weight, output, fp16_image;
    const bool test_fp16_image = events.packet_storage(0) != nullptr;
    std::array<std::vector<std::uint16_t>, 4> input;
    std::vector<std::uint16_t> host_weight(width);
    for (int i = 0; i < width; ++i) host_weight[i] = bf16((i % 23 - 11) / 16.);
    for (int r = 0; r < 4; ++r) {
        data[r] = std::make_unique<Allocation>(ec.dev[r]->device, count * 2);
        scratch[r] = std::make_unique<Allocation>(ec.dev[r]->device, count * 8);
        weights[r] = std::make_unique<Allocation>(ec.dev[r]->device, width * 2);
        norms[r] = std::make_unique<Allocation>(ec.dev[r]->device, count * 2);
        buffers[r] = Tensor(data[r]->pointer, DType::BF16, {width, rows});
        staging[r] = Tensor(scratch[r]->pointer, DType::BF16, {width, rows, 4});
        weight[r] = Tensor(weights[r]->pointer, DType::BF16, {width});
        output[r] = Tensor(norms[r]->pointer, DType::BF16, {width, rows});
        if (test_fp16_image) {
            images[r] = std::make_unique<Allocation>(ec.dev[r]->device, width * 5 * 2);
            fp16_image[r] = Tensor(images[r]->pointer, DType::FP16, {width, 5});
        }
        input[r].resize(count);
        for (int i = 0; i < count; ++i) input[r][i] = bf16(((i * (r+3) + 17*r) % 1021 - 510) / 64.);
        CUDA_CHECK(cudaMemcpyAsync(weight[r].data, host_weight.data(), width * 2,
                                   cudaMemcpyHostToDevice, ec.dev[r]->stream));
    }
    const auto reset = [&] {
        for (int r = 0; r < 4; ++r) {
            CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));
            CUDA_CHECK(cudaMemcpyAsync(buffers[r].data, input[r].data(), count * 2,
                                       cudaMemcpyHostToDevice, ec.dev[r]->stream));
        }
        synchronize(ec);
    };
    const std::array<int, 11> widths{1, 5, 8, 9, 20, 40, 64, 3, 7, 64, 5};
    const auto run = [&] {
        for (std::size_t call = 0; call < widths.size(); ++call) {
            auto b = buffers, n = output;
            for (int r = 0; r < 4; ++r) {
                b[r] = b[r].slice(1, 0, widths[call]);
                n[r] = n[r].slice(1, 0, widths[call]);
            }
            if (call == 2) ops::allreduce_sum(b, staging, ec, events);
            else ops::allreduce_sum_rmsnorm(b, staging,
                ops::ReplicatedRmsNorm{
                    weight, n, 1.e-6f, unit_offset, {}, false,
                    test_fp16_image && call == widths.size() - 1
                        ? std::span<const Tensor>(fp16_image) : std::span<const Tensor>{}},
                ec, events);
        }
    };
    auto logical = input;
    for (int tokens : widths) {
        for (int i = 0; i < width * tokens; ++i) {
            double sum = 0.;
            for (int r = 0; r < 4; ++r) sum += represented(logical[r][i]);
            for (int r = 0; r < 4; ++r) logical[r][i] = bf16(sum);
        }
    }
    const auto& oracle = logical[0];
    std::vector<double> norm_oracle(count);
    for (int row = 0; row < rows; ++row) {
        double sum = 0.;
        for (int i = 0; i < width; ++i) {
            const double v = represented(oracle[row * width + i]);
            sum += v*v;
        }
        const double inv = 1. / std::sqrt(sum / width + 1.e-6);
        for (int i = 0; i < width; ++i) norm_oracle[row*width+i] =
            represented(oracle[row*width+i]) * inv *
            (represented(host_weight[i]) + (unit_offset ? 1. : 0.));
    }
    const auto verify = [&] {
        synchronize(ec);
        int failures = 0;
        for (int r = 0; r < 4; ++r) {
            CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));
            std::vector<std::uint16_t> sum(count), norm(count);
            CUDA_CHECK(cudaMemcpy(sum.data(), buffers[r].data, count*2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(norm.data(), output[r].data, count*2, cudaMemcpyDeviceToHost));
            if (sum != oracle) ++failures;
            if (test_fp16_image) {
                std::vector<__half_raw> image(width * 5);
                CUDA_CHECK(cudaMemcpy(image.data(), fp16_image[r].data, image.size() * 2,
                                      cudaMemcpyDeviceToHost));
                for (std::size_t i = 0; i < image.size(); ++i) {
                    const __half_raw expected = __float2half_rn(static_cast<float>(represented(norm[i])));
                    if (image[i].x != expected.x) { ++failures; break; }
                }
            }
            for (int i = 0; i < count; ++i) {
                const double ideal = norm_oracle[i];
                if (std::abs(represented(norm[i]) - ideal) > 0.004 * std::abs(ideal) + 2.e-5) {
                    ++failures; break;
                }
            }
        }
        return failures;
    };
    reset(); run();
    int failures = verify();
    auto graph = capture(ec, run);
    DecodeGraphExecutable executable;
    executable.instantiate(graph);
    for (int replay = 0; replay < 3; ++replay) {
        reset();
        CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));
        executable.launch(ec.dev[0]->stream);
        failures += verify();
    }
    std::cout << "TP4 mixed-width sum/RMSNorm direct=" << events.direct_peer_access()
              << " unit_offset=" << unit_offset << " failures=" << failures << '\n';
    return failures;
}

template<bool PackedKeys=false,int FeatureColumns=0>
int gather_cases(const ExecutionContext& ec, const ops::PeerEvents& events) {
    constexpr int columns = FeatureColumns ? FeatureColumns : PackedKeys ? 56 : 5;
    constexpr int total_rows = FeatureColumns ? 1024 : PackedKeys ? 128 : 30;
    std::array<std::unique_ptr<Allocation>, 4> sources, destinations;
    std::array<Tensor, 4> row_parts, row_destinations, column_parts;
    std::array<std::vector<std::int32_t>, 4> inputs;
    std::vector<std::int32_t> row_oracle, column_oracle(columns * total_rows);
    int prefix = 0;
    for (int r = 0; r < 4; ++r) {
        const int rows = FeatureColumns ? 256 : PackedKeys ? 32 : 3 * (r + 1);
        inputs[r].resize(rows * columns);
        for (int row = 0; row < rows; ++row) {
            for (int c = 0; c < columns; ++c) {
                inputs[r][row * columns + c] = r * 100000 + row * 100 + c;
            }
        }
        row_oracle.insert(row_oracle.end(), inputs[r].begin(), inputs[r].end());
        // Column gather interprets exactly the same represented words as [rows, columns].
        for (int c = 0; c < columns; ++c) {
            for (int k = 0; k < rows; ++k) {
                column_oracle[c * total_rows + prefix + k] = inputs[r][c * rows + k];
            }
        }
        prefix += rows;
        sources[r] = std::make_unique<Allocation>(ec.dev[r]->device, inputs[r].size() * 4);
        destinations[r] = std::make_unique<Allocation>(ec.dev[r]->device, total_rows * columns * 4);
        row_parts[r] = Tensor(sources[r]->pointer, DType::I32, {columns, rows});
        column_parts[r] = FeatureColumns ? Tensor(sources[r]->pointer, DType::BF16, {512, columns})
                                     : PackedKeys ? Tensor(sources[r]->pointer, DType::I64, {16, columns})
                                     : Tensor(sources[r]->pointer, DType::I32, {rows, columns});
        row_destinations[r] = Tensor(destinations[r]->pointer, DType::I32, {columns, total_rows});
        CUDA_CHECK(cudaMemcpyAsync(sources[r]->pointer, inputs[r].data(), inputs[r].size() * 4,
                                   cudaMemcpyHostToDevice, ec.dev[r]->stream));
    }
    synchronize(ec);
    Tensor column_destination(destinations[0]->pointer, FeatureColumns ? DType::BF16 : PackedKeys ? DType::I64 : DType::I32,
                              {FeatureColumns ? 2048 : PackedKeys ? 64 : total_rows, columns});
    const auto verify = [&](bool column) {
        synchronize(ec);
        int failures = 0;
        for (int r = 0; r < (column ? 1 : 4); ++r) {
            CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));
            std::vector<std::int32_t> actual(total_rows * columns);
            CUDA_CHECK(cudaMemcpy(actual.data(), destinations[r]->pointer, actual.size() * 4,
                                   cudaMemcpyDeviceToHost));
            failures += actual != (column ? column_oracle : row_oracle);
        }
        return failures;
    };
    int failures = 0;
    for (bool column : {false, true}) {
        if ((PackedKeys || FeatureColumns) && !column) continue;
        const auto body = [&] {
            for (int repetition = 0; repetition < 2; ++repetition) {
                if (column) { ops::gather_columns_rank0(column_destination, column_parts, ec, events); }
                else { ops::allgather_rows(row_destinations, row_parts, ec, events); }
            }
        };
        body();
        failures += verify(column);
        auto graph = capture(ec, body);
        DecodeGraphExecutable executable;
        executable.instantiate(graph);
        for (int replay = 0; replay < 3; ++replay) {
            CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));
            executable.launch(ec.dev[0]->stream);
            failures += verify(column);
        }
    }
    std::cout << (FeatureColumns ? "TP4 feature gather failures=" : PackedKeys ? "TP4 packed keys failures=" : "TP4 uneven gathers failures=") << failures << '\n';
    return failures;
}

int broadcast_case(const ExecutionContext& ec, const ops::PeerEvents& events, int count, bool bf16=false, bool feature=false) {
    constexpr int guard = 16;
    constexpr std::uint32_t sentinel = 0x5a5aa5a5;
    std::array<std::unique_ptr<Allocation>, 4> storage, history;
    std::array<Tensor, 4> views;
    const auto data = [](const auto& allocation) {
        return static_cast<std::uint32_t*>(allocation->pointer) + guard;
    };
    for (int rank = 0; rank < 4; ++rank) {
        storage[rank] = std::make_unique<Allocation>(ec.dev[rank]->device, (count + 2 * guard) * 4);
        history[rank] = std::make_unique<Allocation>(ec.dev[rank]->device, (2 * count + 2 * guard) * 4);
        views[rank] = Tensor(data(storage[rank]), bf16?DType::BF16:DType::I32, {bf16?count*2:count});
        if(feature)views[rank]=views[rank].view({10240,count/5120});
        std::vector<std::uint32_t> initial(count + 2 * guard, sentinel);
        CUDA_CHECK(cudaMemcpy(storage[rank]->pointer, initial.data(), initial.size() * 4,
                               cudaMemcpyHostToDevice));
        initial.assign(2 * count + 2 * guard, sentinel);
        CUDA_CHECK(cudaMemcpy(history[rank]->pointer, initial.data(), initial.size() * 4,
                               cudaMemcpyHostToDevice));
    }
    const auto body = [&] {
        for (int round = 0; round < 2; ++round) {
            ops::broadcast_rank0(views[0], std::span(views).subspan(1), ec, events);
            // Consume each result on its owner's stream before the next call writes it.
            // Rank zero also overwrites the source immediately after saving the result.
            for (int rank = 0; rank < 4; ++rank) {
                CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
                CUDA_CHECK(cudaMemcpyAsync(data(history[rank]) + round * count, views[rank].data,
                                           count * 4, cudaMemcpyDeviceToDevice, ec.dev[rank]->stream));
                CUDA_CHECK(cudaMemsetAsync(views[rank].data, rank == 0 ? 0x23 : 0x44,
                                           count * 4, ec.dev[rank]->stream));
            }
        }
    };
    auto graph = capture(ec, body);
    DecodeGraphExecutable executable;
    executable.instantiate(graph);
    int failures = 0;
    for (int replay = 0; replay < 3; ++replay) {
        std::vector<std::uint32_t> expected(2 * count, 0x23232323);
        for (int i = 0; i < count; ++i) {
            expected[i] = 0x80000000U ^ (std::uint32_t(i) * 65537U + replay * 1234567U);
        }
        CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));
        CUDA_CHECK(cudaMemcpyAsync(views[0].data, expected.data(), count * 4,
                                   cudaMemcpyHostToDevice, ec.dev[0]->stream));
        if (replay == 0) { body(); }
        else {
            // Replay must also order the origin after independently queued peer work.
            std::array<std::unique_ptr<DecodeGraphPeerBridge>, 3> gates;
            for (int rank = 1; rank < 4; ++rank) {
                gates[rank - 1] = std::make_unique<DecodeGraphPeerBridge>(ec.dev[0]->device,
                                                                         ec.dev[rank]->device);
                CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
                CUDA_CHECK(cudaMemsetAsync(views[rank].data, 0, count * 4, ec.dev[rank]->stream));
                gates[rank - 1]->gate_launch(ec.dev[rank]->stream, ec.dev[0]->stream);
            }
            CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));
            executable.launch(ec.dev[0]->stream);
            synchronize(ec);
        }
        synchronize(ec);
        for (int rank = 0; rank < 4; ++rank) {
            CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
            std::vector<std::uint32_t> actual(2 * count);
            CUDA_CHECK(cudaMemcpy(actual.data(), data(history[rank]), actual.size() * 4,
                                   cudaMemcpyDeviceToHost));
            failures += actual != expected;
            const auto verify_guards = [&](const auto& allocation, int words) {
                std::array<std::uint32_t, guard> edge;
                for (int offset : {0, words + guard}) {
                    CUDA_CHECK(cudaMemcpy(edge.data(), static_cast<std::uint32_t*>(allocation->pointer) + offset,
                                           sizeof(edge), cudaMemcpyDeviceToHost));
                    for (auto word : edge) failures += word != sentinel;
                }
            };
            verify_guards(storage[rank], count);
            verify_guards(history[rank], 2 * count);
        }
    }
    std::cout << "TP4 exact broadcast T=" << count << " direct=" << events.direct_peer_access()
              << " failures=" << failures << '\n';
    return failures;
}

int argmax_case(const ExecutionContext& ec, const ops::PeerEvents& events, int columns, bool mapped,bool global_indices=false) {
    constexpr int rounds = 16, shard = 62080, guard = 16;
    constexpr std::uint32_t sentinel = 0x5a5aa5a5;
    const std::size_t bytes = columns * sizeof(std::uint32_t);
    const auto allocate = [&](int rank, int words) {
        auto allocation = std::make_unique<Allocation>(ec.dev[rank]->device, (words + 2 * guard) * 4);
        std::vector<std::uint32_t> initial(words + 2 * guard, sentinel);
        CUDA_CHECK(cudaMemcpy(allocation->pointer, initial.data(), initial.size() * 4,
                               cudaMemcpyHostToDevice));
        return allocation;
    };
    const auto data = [](const auto& allocation) {
        return static_cast<std::uint32_t*>(allocation->pointer) + guard;
    };
    std::array<std::unique_ptr<Allocation>, 4> score, index, output, history, seed;
    std::array<Tensor, 4> scores, indices, outputs;
    std::array<std::vector<std::uint32_t>, 4> host_seed;
    for (int rank = 0; rank < 4; ++rank) {
        score[rank] = allocate(rank, columns);
        index[rank] = allocate(rank, columns);
        output[rank] = allocate(rank, columns);
        history[rank] = allocate(rank, rounds * columns);
        seed[rank] = allocate(rank, 4 * columns);
        scores[rank] = Tensor(data(score[rank]), DType::FP32, {1, columns});
        indices[rank] = Tensor(data(index[rank]), DType::I32, {1, columns});
        outputs[rank] = Tensor(data(output[rank]), DType::I32, {columns});
        host_seed[rank].resize(4 * columns);
    }
    auto sv = allocate(0, 4 * columns), si = allocate(0, 4 * columns);
    auto map_storage = allocate(0, 4 * shard);
    Tensor gathered_scores(data(sv), DType::FP32, {4, columns});
    Tensor gathered_indices(data(si), DType::I32, {4, columns});
    std::vector<std::int32_t> map(4 * shard);
    for (int i = 0; i < 4 * shard; ++i) { map[i] = (i * 97 + 13) % (4 * shard); }
    CUDA_CHECK(cudaMemcpy(data(map_storage), map.data(), map.size() * 4, cudaMemcpyHostToDevice));
    const auto invoke = [&] {
        for (int round = 0; round < rounds; ++round) {
            for (int rank = 0; rank < 4; ++rank) {
                CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
                CUDA_CHECK(cudaMemcpyAsync(scores[rank].data, data(seed[rank]) + (round % 2) * columns,
                    bytes, cudaMemcpyDeviceToDevice, ec.dev[rank]->stream));
                CUDA_CHECK(cudaMemcpyAsync(indices[rank].data, data(seed[rank]) + (2 + round % 2) * columns,
                    bytes, cudaMemcpyDeviceToDevice, ec.dev[rank]->stream));
            }
            ops::allreduce_argmax(scores, indices, outputs, gathered_scores, gathered_indices,
                global_indices?0:shard, ec, events, mapped ? reinterpret_cast<const int*>(data(map_storage)) : nullptr);
            for (int rank = 0; rank < 4; ++rank) {
                CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
                CUDA_CHECK(cudaMemcpyAsync(data(history[rank]) + round * columns, outputs[rank].data,
                    bytes, cudaMemcpyDeviceToDevice, ec.dev[rank]->stream));
            }
        }
    };
    auto definition = capture(ec, invoke);
    DecodeGraphExecutable executable;
    executable.instantiate(definition);
    int failures = 0;
    const auto check_guards = [&](const auto& allocation, int words) {
        CUDA_CHECK(cudaSetDevice(allocation->device));
        for (int offset : {0, guard + words}) {
            std::array<std::uint32_t, guard> edge;
            CUDA_CHECK(cudaMemcpy(edge.data(), static_cast<std::uint32_t*>(allocation->pointer) + offset,
                                   sizeof(edge), cudaMemcpyDeviceToHost));
            for (auto word : edge) { failures += word != sentinel; }
        }
    };
    for (int probe = 0; probe < 3; ++probe) {
        for (int rank = 0; rank < 4; ++rank) {
            for (int mode = 0; mode < 2; ++mode) {
                for (int t = 0; t < columns; ++t) {
                    const int i = mode * columns + t;
                    float v = float((t + mode + probe + rank * 3) % 11 - 5);
                    if (t % 8 == 0) { v = mode ? -INFINITY : INFINITY; }
                    if (t % 8 == 1) { v = rank % 2 ? -0.0F : 0.0F; }
                    if (t % 8 >= 2 && t % 8 <= 5) {
                        v = rank == (t + mode + probe) % 4 ? INFINITY : -INFINITY;
                    }
                    host_seed[rank][i] = std::bit_cast<std::uint32_t>(v);
                    host_seed[rank][2 * columns + i] = (t * 11 + probe * 13 + mode * 17) % shard;
                    if(global_indices)host_seed[rank][2*columns+i]=
                        (host_seed[rank][2*columns+i]*97+(3-rank)*shard)%(4*shard);
                }
            }
            CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
            CUDA_CHECK(cudaMemcpy(data(seed[rank]), host_seed[rank].data(), 4 * bytes,
                                   cudaMemcpyHostToDevice));
        }
        if (probe == 0) { invoke(); }
        else {
            CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));
            executable.launch(ec.dev[0]->stream);
        }
        synchronize(ec);
        std::vector<std::int32_t> expected(rounds * columns);
        for (int round = 0; round < rounds; ++round) {
            for (int t = 0; t < columns; ++t) {
                const int i = (round % 2) * columns + t;
                double best = -INFINITY;
                int winner = 4 * shard;
                for (int rank = 0; rank < 4; ++rank) {
                    const double value = std::bit_cast<float>(host_seed[rank][i]);
                    const int global = (global_indices?0:rank*shard) + host_seed[rank][2 * columns + i];
                    if (value > best || (value == best && global < winner)) {
                        best = value;
                        winner = global;
                    }
                }
                expected[round * columns + t] = mapped ? map[winner] : winner;
            }
        }
        for (int rank = 0; rank < 4; ++rank) {
            CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
            std::vector<std::int32_t> actual(rounds * columns);
            CUDA_CHECK(cudaMemcpy(actual.data(), data(history[rank]), actual.size() * 4,
                                   cudaMemcpyDeviceToHost));
            failures += actual != expected;
            std::vector<std::uint32_t> actual_seed(4 * columns);
            CUDA_CHECK(cudaMemcpy(actual_seed.data(), data(seed[rank]), 4 * bytes, cudaMemcpyDeviceToHost));
            failures += actual_seed != host_seed[rank];
            check_guards(score[rank], columns);
            check_guards(index[rank], columns);
            check_guards(output[rank], columns);
            check_guards(history[rank], rounds * columns);
            check_guards(seed[rank], 4 * columns);
        }
        check_guards(sv, 4 * columns);
        check_guards(si, 4 * columns);
        check_guards(map_storage, 4 * shard);
    }
    CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));
    std::vector<std::int32_t> actual_map(map.size());
    CUDA_CHECK(cudaMemcpy(actual_map.data(), data(map_storage), map.size() * 4, cudaMemcpyDeviceToHost));
    failures += actual_map != map;
    std::cout << "TP4 exact argmax T=" << columns << " mapped=" << mapped
              << " global=" << global_indices << " direct=" << events.direct_peer_access() << " failures=" << failures << '\n';
    return failures;
}

#ifdef NINFER_VOLTA_BUILD
int dflash_w8_peer_read_case(const ExecutionContext& ec, const ops::PeerEvents& events, int n, int k) {
    constexpr int Columns = 8, Ranks = 4;
    constexpr std::uint16_t Guard = 0x5a5a;
    const int elements = n * Ranks * Columns;
    Allocation origin(ec.dev[0]->device, k * Columns * 2);
    Allocation destination(ec.dev[0]->device, (elements + 16) * 2);
    const Tensor input(origin.pointer, DType::BF16, {k, Columns});
    const Tensor output(static_cast<std::uint16_t*>(destination.pointer) + 8,
                        DType::BF16, {n * Ranks, Columns});
    std::array<std::unique_ptr<Allocation>, Ranks> codes, scales, local;
    std::array<std::unique_ptr<WorkspaceArena>, Ranks> work;
    std::array<Weight, Ranks> weights;
    std::array<Tensor, Ranks> shards;
    // One nonzero code per row makes every represented dot product exact.
    // Distinct positions and signs exercise all four independently written shards.
    const auto channel = [k](int rank, int row) { return (rank * 1117 + row * 19) % k; };
    const auto code = [](int rank, int row) { return (row * 3 + rank * 7) % 31 - 15; };
    for (int rank = 0; rank < Ranks; ++rank) {
        const int id = ec.dev[rank]->device;
        codes[rank] = std::make_unique<Allocation>(id, n * k);
        scales[rank] = std::make_unique<Allocation>(id, n * k / 16);
        local[rank] = std::make_unique<Allocation>(id, n * Columns * 2);
        work[rank] = std::make_unique<WorkspaceArena>(k * Columns * 2 + 256);
        shards[rank] = Tensor(local[rank]->pointer, DType::BF16, {n, Columns});
        std::vector<std::int8_t> host_codes(n * k);
        std::vector<std::uint16_t> host_scales(n * k / 32, 0x3000);
        for (int row = 0; row < n; ++row) host_codes[row * k + channel(rank, row)] = code(rank, row);
        CUDA_CHECK(cudaMemcpy(codes[rank]->pointer, host_codes.data(), host_codes.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(scales[rank]->pointer, host_scales.data(), host_scales.size() * 2, cudaMemcpyHostToDevice));
        auto& weight = weights[rank];
        weight.qtype = QType::W8G32_F16S;
        weight.n = n;
        weight.k = k;
        weight.padded_shape[0] = n;
        weight.padded_shape[1] = k;
        weight.group = 32;
        weight.layout = QuantLayout::RowSplit;
        weight.qdata = codes[rank]->pointer;
        weight.scales = scales[rank]->pointer;
        weight.scale_dtype = DType::FP16;
        weight.w8_dflash_projection = true;
        ops::detail::w8_prepack_qpn_sm70(weight, ec.dev[rank]->stream);
    }
    const auto body = [&] {
        CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));
        const auto stream = ec.dev[0]->stream;
        CUDA_CHECK(cudaEventRecord(events.inputs_ready(0), stream));
        for (int rank = 0; rank < Ranks; ++rank) {
            CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
            const auto stream = ec.dev[rank]->stream;
            if (rank != 0) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, events.inputs_ready(0), 0));
            }
            ops::linear(input, weights[rank], shards[rank], ops::LinearPolicy::A16Only, *work[rank], stream);
        }
        ops::gather_columns_rank0(output, shards, ec, events);
        CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));
    };
    auto definition = capture(ec, body);
    DecodeGraphExecutable graph;
    graph.instantiate(definition);
    int failures = 0;
    for (int step = 0; step < 4; ++step) {
        std::vector<std::uint16_t> activation(k * Columns), expected(elements + 16, Guard), actual(expected.size());
        const auto value = [step](int channel, int token) {
            return ((channel * 11 + token * 13 + step * 7) % 37 - 18) / 8.0;
        };
        for (int t = 0; t < Columns; ++t) {
            for (int i = 0; i < k; ++i) activation[t * k + i] = bf16(value(i, t));
            for (int r = 0; r < Ranks; ++r) {
                for (int row = 0; row < n; ++row) {
                    // The accumulator begins at +0, so a zero dot product stores +0.
                    const double dot = code(r, row) * value(channel(r, row), t) / 8.0;
                    expected[8 + (t * Ranks + r) * n + row] = bf16(dot + 0.0);
                }
            }
        }
        CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));
        CUDA_CHECK(cudaMemcpyAsync(origin.pointer, activation.data(), activation.size() * 2,
                                   cudaMemcpyHostToDevice, ec.dev[0]->stream));
        CUDA_CHECK(cudaMemsetAsync(destination.pointer, 0x5a, actual.size() * 2, ec.dev[0]->stream));
        if (step == 0) { body(); }
        else { graph.launch(ec.dev[0]->stream); }
        CUDA_CHECK(cudaMemcpyAsync(actual.data(), destination.pointer, actual.size() * 2,
                                   cudaMemcpyDeviceToHost, ec.dev[0]->stream));
        synchronize(ec);
        const auto bad = std::mismatch(actual.begin(), actual.end(), expected.begin()).first;
        if (bad != actual.end()) {
            std::cerr << "W8 peer-read projection N=" << n << " replay " << step
                      << " first mismatch at " << bad - actual.begin()
                      << " actual=" << *bad << " expected=" << expected[bad - actual.begin()] << '\n';
            ++failures;
        }
    }
    std::cout << "W8 peer-read N=" << n << " K=" << k << " failures=" << failures << '\n';
    return failures;
}

template <int Ranks = 4, bool Fp8 = false>
int w8_vocab_packet_case(const ExecutionContext& ec, const ops::PeerEvents& events) {
    constexpr int Hidden = 5120, Rows = 248320 / Ranks, Columns = 5, Domain = 248077;
    constexpr int LastRow = Domain - (Ranks - 1) * Rows - 1;
    constexpr int Sentinel = 0x5a5aa5a5;
    constexpr std::array channels{0, 31, 32, 4097, Hidden - 1};
    constexpr std::array winners{8, 3 * 62080 + 12, 2 * 62080 + 13, Domain - 1, 0};
    struct Entry { int row, column; std::int8_t code; };
    constexpr std::array entries{
        Entry{8, 0, 16}, Entry{Rows, 0, 16}, Entry{2 * 62080 + 32, 1, 20},
        Entry{3 * 62080 + 12, 1, 24}, Entry{2 * 62080 + 13, 2, 28}, Entry{Domain, 2, 127},
        Entry{Domain - 1, 3, 4}, Entry{Rows + 38, 4, -16}};
    std::array<std::unique_ptr<Allocation>, Ranks> codes, scales, input, output;
    std::array<std::unique_ptr<WorkspaceArena>, Ranks> arena;
    std::array<WorkspaceArena*, Ranks> workspace{};
    std::array<Tensor, Ranks> activation, tokens;
    std::array<Weight, Ranks> weights{};
    for (int rank = 0; rank < Ranks; ++rank) {
        const int device = ec.dev[rank]->device;
        codes[rank] = std::make_unique<Allocation>(device, Rows * Hidden + (Fp8 ? Rows * 2 : 0));
        scales[rank] = std::make_unique<Allocation>(device, Rows * Hidden / 16);
        input[rank] = std::make_unique<Allocation>(device, Hidden * Columns * 2);
        output[rank] = std::make_unique<Allocation>(device, (Columns + 2) * sizeof(int));
        arena[rank] = std::make_unique<WorkspaceArena>(2 * (Rows + Hidden) * Columns + 512);
        workspace[rank] = arena[rank].get();
        activation[rank] = Tensor(input[rank]->pointer, DType::BF16, {Hidden, Columns});
        tokens[rank] = Tensor(static_cast<int*>(output[rank]->pointer) + 1, DType::I32, {Columns});
        auto& weight = weights[rank];
        weight.qtype = Fp8 ? QType::FP8_E4M3FN_ROW_BF16S : QType::W8G32_F16S;
        weight.n = Rows;
        weight.k = Hidden;
        weight.group = 32;
        weight.layout = QuantLayout::VoltaQpnPrepacked;
        weight.qdata = codes[rank]->pointer;
        weight.scales = Fp8 ? static_cast<std::uint8_t*>(codes[rank]->pointer) + Rows * Hidden : scales[rank]->pointer;
        weight.scale_dtype = Fp8 ? DType::BF16 : DType::FP16;
        if constexpr (Fp8) {
            weight.group = weight.group_size = Hidden;
            weight.ndim = 2; weight.shape[0] = weight.padded_shape[0] = Rows;
            weight.shape[1] = weight.padded_shape[1] = Hidden;
            weight.scale_ne[0] = Rows; weight.scale_nb[0] = 2;
        for (int axis = 1; axis < 4; ++axis) weight.scale_nb[axis] = Rows * 2;
            weight.payload = weight.qdata; weight.payload_bytes = Rows * Hidden + Rows * 2;
        }
        const auto stream = ec.dev[rank]->stream;
        CUDA_CHECK(cudaMemsetAsync(codes[rank]->pointer, 0, Rows * Hidden, stream));
        // All groups have the same positive FP16 scale, so one-hot inputs
        // preserve the signed-code winner and its global tie order.
        if constexpr (Fp8) {
            std::vector<std::uint16_t> scale_bits(Rows, bf16(1.0));
            CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(weight.scales), scale_bits.data(), Rows * 2, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            CUDA_CHECK(cudaMemsetAsync(scales[rank]->pointer, 0x30, Rows * Hidden / 16, stream));
        }
        for (const auto& entry : entries) {
            if (entry.row / Rows != rank) continue;
            const int local_row = entry.row % Rows;
            const int row = local_row % 32, channel = channels[entry.column];
            const int lane = ((row & 7) / 4) * 16 + (row / 8) * 4 + (row & 3);
            const int byte = Fp8
                ? (((local_row / 32 * (Hidden / 128) + channel / 128) * 8 + channel / 16 % 8) * 32 + lane) * 16 + channel % 16
                : ((local_row / 32) * (Hidden / 8) + channel / 8) * 256 + lane * 8 + channel % 8;
            std::uint8_t encoded = static_cast<std::uint8_t>(entry.code);
            if constexpr (Fp8) {
                // Independent E4M3FN codes for the deliberately exact fixture values.
                switch (entry.code) {
                case 16: encoded = 0x58; break;
                case 20: encoded = 0x5a; break;
                case 24: encoded = 0x5c; break;
                case 28: encoded = 0x5e; break;
                case 127: encoded = 0x70; break; // padded invalid row: 128
                case 4: encoded = 0x48; break;
                case -16: encoded = 0xd8; break;
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(codes[rank]->pointer) + byte,
                                       &encoded, 1, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        std::array<int, Columns + 2> guarded;
        guarded.fill(Sentinel);
        CUDA_CHECK(cudaMemcpyAsync(output[rank]->pointer, guarded.data(), sizeof(guarded),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    const auto call = [&] {
        if (!ops::try_linear_argmax_tp4_packet(activation, weights, Domain, tokens,
                                               workspace, ec, events)) {
            throw std::runtime_error("TP4 W8 packet winner was unavailable");
        }
    };
    auto definition = capture(ec, call);
    DecodeGraphExecutable graph;
    graph.instantiate(definition);
    int failures = 0;
    for (int step = 0; step < 4; ++step) {
        std::array<std::uint16_t, Hidden * Columns> input_bits{};
        std::array<int, Columns + 2> expected{};
        expected.front() = expected.back() = Sentinel;
        for (int column = 0; column < Columns; ++column) {
            const int source = (column + step) % Columns;
            if (step < 3) input_bits[column * Hidden + channels[source]] = bf16(1.0);
            expected[column + 1] = step < 3 ? winners[source] : 0;
        }
        for (int rank = 0; rank < Ranks; ++rank) {
            CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
            CUDA_CHECK(cudaMemcpy(input[rank]->pointer, input_bits.data(), sizeof(input_bits),
                                   cudaMemcpyHostToDevice));
        }
        if (step == 0) { call(); }
        else {
            CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));
            graph.launch(ec.dev[0]->stream);
        }
        synchronize(ec);
        for (int rank = 0; rank < Ranks; ++rank) {
            CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
            std::array<int, Columns + 2> actual{};
            CUDA_CHECK(cudaMemcpy(actual.data(), output[rank]->pointer, sizeof(actual),
                                   cudaMemcpyDeviceToHost));
            failures += actual != expected;
            failures += workspace[rank]->used() != 0;
        }
    }
    std::cout << "TP" << Ranks << (Fp8 ? " FP8" : " W8") << " vocabulary packet winner failures=" << failures << '\n';
    return failures;
}
// Sparse dyadic FP8 rows make the complete dot product and BF16 output exact.
// CPU sorting independently establishes the global-ID tie order, including zero
// and negative logits. 21 tiles exercise both per-CTA top16 merging and the tail.
int fp8_top16_case(const ExecutionContext& ec, const ops::PeerEvents& events, int columns) {
    constexpr int Rows = 672, Hidden = 5120, Guard = 0x5a5aa5a5;
    std::array<std::unique_ptr<Allocation>, 2> codes, scales, keys;
    std::array<std::unique_ptr<WorkspaceArena>, 2> arenas;
    std::array<WorkspaceArena*, 2> work;
    std::array<Tensor, 2> output;
    std::array<Weight, 2> heads{};
    const auto decode = [](unsigned code) {
        const int exponent = (code >> 3) & 15, mantissa = code & 7;
        const double magnitude = exponent == 0 ? std::ldexp(double(mantissa), -9)
            : std::ldexp(1.0 + double(mantissa) / 8.0, exponent - 7);
        return (code & 128) ? -magnitude : magnitude;
    };
    std::array<std::vector<std::uint8_t>, 2> host_codes;
    std::array<std::vector<std::uint16_t>, 2> host_scales;
    for (int rank = 0; rank < 2; ++rank) {
        const auto device = ec.dev[rank]->device;
        const auto stream = ec.dev[rank]->stream;
        codes[rank] = std::make_unique<Allocation>(device, Rows * Hidden + Rows * 2);
        scales[rank] = std::make_unique<Allocation>(device, Rows * 2);
        keys[rank] = std::make_unique<Allocation>(device, (16 * columns + 2) * 8);
        arenas[rank] = std::make_unique<WorkspaceArena>(1024 * 1024); work[rank] = arenas[rank].get();
        output[rank] = Tensor(static_cast<std::uint64_t*>(keys[rank]->pointer) + 1,
            DType::I64, {16, columns});
        host_codes[rank].resize(Rows);
        host_scales[rank].resize(Rows);
        std::vector<std::uint8_t> matrix(Rows * Hidden);
        for (int row = 0; row < Rows; ++row) {
            const unsigned code = 0x28 + (row * 13 + rank * 7) % 32;
            host_codes[rank][row] = code | (row % 3 == 0 ? 128 : 0);
            matrix[row * Hidden + row * 7 % Hidden] = host_codes[rank][row];
            host_scales[rank][row] = bf16(row % 2 ? .5 : 1.0);
        }
        CUDA_CHECK(cudaMemcpyAsync(codes[rank]->pointer, matrix.data(), matrix.size(), cudaMemcpyHostToDevice, stream));
        auto* scale_plane = static_cast<std::uint8_t*>(codes[rank]->pointer) + Rows * Hidden;
        CUDA_CHECK(cudaMemcpyAsync(scale_plane, host_scales[rank].data(), Rows * 2, cudaMemcpyHostToDevice, stream));
        auto& weight = heads[rank];
        weight.qtype = QType::FP8_E4M3FN_ROW_BF16S; weight.n = Rows; weight.k = Hidden;
        weight.layout = QuantLayout::RowScale; weight.qdata = codes[rank]->pointer;
        weight.scales = scale_plane; weight.scale_dtype = DType::BF16;
        weight.ndim = 2; weight.shape[0] = weight.padded_shape[0] = Rows;
        weight.shape[1] = weight.padded_shape[1] = Hidden;
        weight.payload = weight.qdata; weight.payload_bytes = Rows * Hidden + Rows * 2;
        weight.group = weight.group_size = Hidden;
        weight.shape[2] = weight.shape[3] = weight.padded_shape[2] = weight.padded_shape[3] = 1;
        weight.scale_ne[0] = Rows; weight.scale_nb[0] = 2;
        for (int axis = 1; axis < 4; ++axis) weight.scale_nb[axis] = Rows * 2;
        ops::detail::fp8_prepack_qpn_sm70(weight, stream);
        CUDA_CHECK(cudaMemsetAsync(keys[rank]->pointer, 0x5a, (16 * columns + 2) * 8, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    Allocation activation(ec.dev[0]->device, Hidden * columns * 2);
    Tensor hidden(activation.pointer, DType::BF16, {Hidden, columns});
    const auto call = [&] {
        if (!ops::try_dflash2_fp8_local_topk_column_parallel(hidden, heads, output, work, ec, events))
            throw std::runtime_error("FP8 fused top16 not selected");
    };
    auto definition = capture(ec, call); DecodeGraphExecutable graph; graph.instantiate(definition);
    int failures = 0;
    for (int step = 0; step < 3; ++step) {
        std::vector<std::uint16_t> input(Hidden * columns);
        for (int i = 0; i < Hidden * columns; ++i)
            input[i] = bf16(step == 2 ? 0.0 : double((i * 11 + step * 7) % 31 - 15) / 8);
        CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));
        CUDA_CHECK(cudaMemcpyAsync(activation.pointer, input.data(), input.size() * 2, cudaMemcpyHostToDevice, ec.dev[0]->stream));
        if (step == 0) call(); else graph.launch(ec.dev[0]->stream);
        synchronize(ec);
        for (int rank = 0; rank < 2; ++rank) {
            CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
            std::vector<std::uint64_t> actual(16 * columns + 2);
            CUDA_CHECK(cudaMemcpy(actual.data(), keys[rank]->pointer, actual.size() * 8, cudaMemcpyDeviceToHost));
            failures += actual.front() != 0x5a5a5a5a5a5a5a5aULL || actual.back() != 0x5a5a5a5a5a5a5a5aULL;
            for (int column = 0; column < columns; ++column) {
                std::vector<std::uint64_t> oracle;
                for (int row = 0; row < Rows; ++row) {
                    const double dot = decode(host_codes[rank][row]) * represented(host_scales[rank][row]) *
                        represented(input[column * Hidden + row * 7 % Hidden]);
                    const float value = static_cast<float>(represented(bf16(dot + 0.0)));
                    const auto bits = std::bit_cast<std::uint32_t>(value);
                    const auto ordered = (bits & 0x80000000U) ? ~bits : bits ^ 0x80000000U;
                    oracle.push_back((std::uint64_t(ordered) << 32) | std::uint32_t(~(rank * Rows + row)));
                }
                std::sort(oracle.begin(), oracle.end(), std::greater<>());
                for (int i = 0; i < 16; ++i) if (actual[1 + column * 16 + i] != oracle[i]) {
                    std::cerr << "FP8 top16 mismatch rank=" << rank << " T=" << columns << " step=" << step << '\n';
                    ++failures; break;
                }
            }
        }
    }
    std::cout << "FP8 top16 exact dyadic oracle T=" << columns << " failures=" << failures << '\n';
    return failures;
}

#endif

} // namespace

int main(int argc, char** argv) {
    const bool a16_sum=argc==2 && std::string_view(argv[1])=="--a16-sum";
    const bool tp2_packet = argc == 2 && std::string_view(argv[1]) == "--tp2-packet";
    if (argc != 1 && !tp2_packet && !a16_sum) return 2;
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count < (tp2_packet ? 2 : 4)) { std::cout << "SKIP: requires four CUDA devices\n"; return 77; }
#ifdef NINFER_VOLTA_BUILD
    if (tp2_packet) {
        ExecutionContext pair({0, 1});
        if (!ops::enable_peer_access(pair)) return 77;
        const ops::PeerEvents events(pair, true);
        int failures = w8_vocab_packet_case<2>(pair, events);
        failures += w8_vocab_packet_case<2, true>(pair, events);
        for (int columns : {1, 5, 8}) failures += fp8_top16_case(pair, events, columns);
        return failures ? 1 : 0;
    }
#endif
    ExecutionContext ec({0, 1, 2, 3});
    const bool direct = ops::enable_peer_access(ec);
    int failures = 0;
    if(a16_sum){
        for(bool route:{false,true}){
            if(route && !direct)continue;
            ops::PeerEvents events(ec,route);
            for(int size:{511,2048,2048*5,2048*65,2048*2048})
                for(bool fp16:{false,true})failures+=reduce_case(ec,events,size,fp16);
        }
        std::cout<<"A16 TP4 exact sum/guards/back-to-back Graph failures="<<failures<<'\n';
        return failures?1:0;
    }
    for (bool route : {false, true}) {
        if (route && !direct) { continue; }
        ops::PeerEvents events(ec, route);
#ifdef NINFER_VOLTA_BUILD
        if (events.tp4_winner_mailboxes(0)) failures += w8_vocab_packet_case(ec, events);
        if (route) {
            failures += dflash_w8_peer_read_case(ec, events, 8704, 5120);
            failures += dflash_w8_peer_read_case(ec, events, 1280, 17408);
        }
#endif
        for (int size : {511, 5120, 5120 * 5, 5120 * 8, 5120 * 9, 5120 * 10,
                         5120 * 16, 5120 * 20, 5120 * 32, 5120 * 40, 5120 * 48,
                         5120 * 64, 5120 * 65, 5120 * 2560}) {
            failures += reduce_case(ec, events, size);
        }
        failures += norm_case(ec, events, false);
        failures += norm_case(ec, events, true);
        failures += residual_norm_case(ec, events, true);
        failures += residual_norm_case(ec, events, false);
        failures += gather_cases(ec, events);
        failures += gather_cases<true>(ec, events);
        failures += gather_cases<false,37>(ec, events);
        failures += gather_cases<false,64>(ec, events);
        for(int tokens:{37,64})failures+=broadcast_case(ec,events,5120*tokens,true,true);
        failures += broadcast_case(ec,events,88);
        for (int columns : {1, 5, 8, 129, 1024, 1025, 5120}) {
            failures += broadcast_case(ec, events, columns);
        }
        for(int words:{4,8192,40960,40964,57344,57348})failures+=broadcast_case(ec,events,words,true);
        for (int columns : {1, 5, 8, 33, 129}) {
            failures += argmax_case(ec, events, columns, false);
            failures += argmax_case(ec, events, columns, true);
            if(columns==5)failures+=argmax_case(ec,events,columns,false,true);
        }
    }
    return failures ? 1 : 0;
}
