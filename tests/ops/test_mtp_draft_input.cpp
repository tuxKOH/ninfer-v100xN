#include "ninfer/ops/embedding.h"
#include "ninfer/ops/grouped_sparse_index.h"
#include "ninfer/ops/mtp_draft_input.h"
#include "ninfer/ops/rmsnorm.h"
#include "ops/a16_host.h"

#include <array>
#include <cmath>

using namespace ninfer;
using namespace ninfer::test;

int main() {
    if (cuda_unavailable()) return 77;
    constexpr int embedding_dim = 2048, carrier_dim = 8192, rows = 2;
    constexpr int offset = 2;
    constexpr float theta = 1e7F, eps = 1e-6F;
    std::vector<float> table_words(rows * embedding_dim), carrier_words(carrier_dim);
    std::vector<float> embedding_weights(embedding_dim), carrier_weights(carrier_dim);
    fill_uniform(table_words, 78, -0.3F, 0.3F);
    fill_uniform(carrier_words, 79, -4.F, 4.F);
    fill_uniform(embedding_weights, 80, -0.4F, 0.4F);
    fill_uniform(carrier_weights, 81, -0.4F, 0.4F);
    round_to_a16(table_words, false);
    round_to_a16(carrier_words, true);
    round_to_a16(embedding_weights, false);
    round_to_a16(carrier_weights, false);
    auto table_backing = to_device_a16(table_words, false);
    auto carrier_backing = to_device_a16(carrier_words, true);
    auto embedding_weight_backing = to_device_a16(embedding_weights, false);
    auto carrier_weight_backing = to_device_a16(carrier_weights, false);
    auto token_backing = to_device(std::vector<int>{0});
    auto start_backing = to_device(std::vector<int>{0});
    Weight table{};
    table.qtype = QType::BF16_CTRL;
    table.layout = QuantLayout::Contiguous;
    table.payload = table.qdata = table_backing.p;
    table.payload_bytes = table_backing.bytes;
    table.ndim = 2;
    table.shape[0] = table.padded_shape[0] = table.n = rows;
    table.shape[1] = table.padded_shape[1] = table.k = embedding_dim;
    const Tensor token(token_backing.p, DType::I32, {1});
    const Tensor start(start_backing.p, DType::I32, {1});
    const Tensor carrier(carrier_backing.p, DType::FP16, {carrier_dim, 1});
    const Tensor embedding_gain(embedding_weight_backing.p, DType::BF16, {embedding_dim});
    const Tensor carrier_gain(carrier_weight_backing.p, DType::BF16, {carrier_dim});
    GuardedDeviceBuffer embedded(embedding_dim * 2), normalized(embedding_dim * 2);
    GuardedDeviceBuffer normalized_carrier(carrier_dim * 2), position_backing(sizeof(int));
    GuardedDeviceBuffer coefficients(ops::short_indexed_attention_rope_bytes(1));
    Tensor embedding(embedded.data(), DType::FP16, {embedding_dim, 1});
    Tensor embedding_out(normalized.data(), DType::FP16, {embedding_dim, 1});
    Tensor carrier_out(normalized_carrier.data(), DType::FP16, {carrier_dim, 1});
    Tensor position(position_backing.data(), DType::I32, {1});
    const DeviceSpan rope{coefficients.data(), coefficients.bytes()};
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "MTP draft stream");
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "MTP draft capture");
    ops::prepare_mtp_draft_input(token, table, start, offset, theta, embedding_gain, carrier,
        carrier_gain, eps, embedding_out, carrier_out, position, rope, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "MTP draft capture end");
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "MTP draft Graph instantiate");

    int failures = 0;
    constexpr std::size_t output_count = 4;
    const std::array<GuardedDeviceBuffer*, output_count> outputs{
        &normalized, &normalized_carrier, &position_backing, &coefficients};
    const auto norm_reference = [eps](const float* source, const std::vector<float>& gain) {
        double squared = 0.;
        for (std::size_t i = 0; i < gain.size(); ++i) squared += double(source[i]) * source[i];
        const double inverse = 1. / std::sqrt(squared / gain.size() + eps);
        std::vector<double> normalized(gain.size());
        for (std::size_t i = 0; i < gain.size(); ++i)
            normalized[i] = source[i] * inverse * (1. + gain[i]);
        return normalized;
    };
    for (int at : {2046, 2047, 2558, 8191, 1048572}) {
        const int id = at % rows;
        token_backing.copy_from_host(&id, sizeof(id));
        start_backing.copy_from_host(&at, sizeof(at));
        for (auto& value : carrier_words) value = -value;
        std::vector<std::uint16_t> carrier_bits(carrier_words.size());
        for (std::size_t i = 0; i < carrier_words.size(); ++i)
            carrier_bits[i] = a16_bits(carrier_words[i], true);
        carrier_backing.copy_from_host(carrier_bits.data(), carrier_backing.bytes);
        cuda_synchronize();

        ops::stage_short_indexed_attention_positions(start, offset, theta, position, rope, stream);
        ops::embedding(token, table, embedding, stream);
        ops::rmsnorm_fp16_pair(embedding, embedding_gain, embedding_out, carrier, carrier_gain,
            carrier_out, eps, stream);
        cuda_synchronize(stream);
        std::array<std::vector<std::uint16_t>, output_count> expected;
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            expected[i] = from_device<std::uint16_t>(outputs[i]->data(), outputs[i]->bytes() / 2);
            outputs[i]->fill(0x79);
        }
        cuda_synchronize();
        cuda_check(cudaGraphLaunch(exec, stream), "MTP draft Graph replay");
        cuda_synchronize(stream);
        for (std::size_t i = 0; i < outputs.size(); ++i) {
            failures += verify_exact("MTP represented draft input words",
                from_device<std::uint16_t>(outputs[i]->data(), expected[i].size()), expected[i]);
            failures += outputs[i]->verify_guards("MTP draft input");
        }
        failures += verify_pointwise("MTP independent FP64 embedding norm",
            from_device_a16(embedding_out.data, embedding_dim, true),
            norm_reference(table_words.data() + id * embedding_dim, embedding_weights), {1e-5, 0.0006});
        failures += verify_pointwise("MTP independent FP64 carrier norm",
            from_device_a16(carrier_out.data, carrier_dim, true),
            norm_reference(carrier_words.data(), carrier_weights), {1e-5, 0.0006});
        const int expected_position = at + offset;
        failures += verify_exact("MTP draft position", from_device<int>(position.data, 1),
            std::vector<int>{expected_position});
        std::vector<double> expected_rope(128);
        for (int lane = 0; lane < 64; ++lane) {
            const int rotary_position = lane < 32 ? expected_position : expected_position & ~3;
            const double phase = rotary_position * std::pow(double(theta), -(lane & 31) / 32.);
            expected_rope[lane * 2] = std::cos(phase);
            expected_rope[lane * 2 + 1] = std::sin(phase);
        }
        // A few ulps of error in a million-radian phase can propagate to
        // cosine and sine near zero. The stock word comparison is exact.
        constexpr double phase_error = 2 * 0x1p-52;
        const double rotary_abs_tolerance = phase_error * expected_position + 1e-14;
        failures += verify_pointwise("MTP independent FP64 rotary coefficients",
            from_device<double>(coefficients.data(), expected_rope.size()), expected_rope,
            {rotary_abs_tolerance, 0.});
    }
    cuda_check(cudaGraphExecDestroy(exec), "MTP draft Graph exec destroy");
    cuda_check(cudaGraphDestroy(graph), "MTP draft Graph destroy");
    cuda_check(cudaStreamDestroy(stream), "MTP draft stream destroy");
    if (failures == 0) std::cout << "PASS MTP fused draft inputs and changing Graph replays\n";
    return failures ? 1 : 0;
}
