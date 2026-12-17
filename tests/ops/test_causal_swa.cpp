#include "ninfer/ops/causal_swa.h"

#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <string_view>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int Dim = 128, Window = 2048, Heads = 16, KvHeads = 2;
constexpr std::size_t RingElements = Dim * Window * KvHeads;
constexpr ReductionCriterion criterion{2.8e-3, 1.0e-3, 2.7e-3};

struct Fixture {
    std::vector<float> q, k, v, ring_k, ring_v;
    int length;
    int tokens;
};

Fixture random_fixture(int tokens, int length, int seed, float magnitude) {
    Fixture f{std::vector<float>(Dim * Heads * tokens), std::vector<float>(Dim * KvHeads * tokens),
              std::vector<float>(Dim * KvHeads * tokens), std::vector<float>(RingElements),
              std::vector<float>(RingElements), length, tokens};
    fill_uniform(f.q, seed + 1, -magnitude, magnitude);
    fill_uniform(f.k, seed + 2, -magnitude, magnitude);
    fill_uniform(f.v, seed + 3, -.6F, .6F);
    fill_uniform(f.ring_k, seed + 4, -magnitude, magnitude);
    fill_uniform(f.ring_v, seed + 5, -.6F, .6F);
    for (auto* plane : {&f.q, &f.k, &f.v, &f.ring_k, &f.ring_v}) round_to_bf16(*plane);
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    for (int head = 0; head < KvHeads && length < Window; ++head) {
        std::fill(f.ring_k.begin() + (head * Window + length) * Dim,
                  f.ring_k.begin() + (head + 1) * Window * Dim, nan);
        std::fill(f.ring_v.begin() + (head * Window + length) * Dim,
                  f.ring_v.begin() + (head + 1) * Window * Dim, nan);
    }
    return f;
}

std::vector<double> oracle(const Fixture& f) {
    std::vector<double> output(f.q.size());
    for (int t = 0; t < f.tokens; ++t) {
        const int position = f.length + t;
        const int begin = std::max(0, position - Window + 1);
        const int count = position - begin + 1;
        for (int h = 0; h < Heads; ++h) {
            const int kv_head = h / (Heads / KvHeads);
            const auto* query = f.q.data() + (t * Heads + h) * Dim;
            std::vector<double> scores(count);
            std::vector<const float*> values(count);
            for (int j = 0; j < count; ++j) {
                const int key_position = begin + j;
                const bool historical = key_position < f.length;
                const std::size_t row = historical ? (kv_head * Window + key_position % Window)
                    : (key_position - f.length) * KvHeads + kv_head;
                const auto* k = (historical ? f.ring_k : f.k).data() + row * Dim;
                values[j] = (historical ? f.ring_v : f.v).data() + row * Dim;
                double product = 0.;
                for (int d = 0; d < Dim; ++d) product += double(query[d]) * k[d];
                scores[j] = product / std::sqrt(double(Dim));
            }
            const double maximum = *std::max_element(scores.begin(), scores.end());
            for (auto& weight : scores) weight = std::exp(weight - maximum);
            const double denominator = std::accumulate(scores.begin(), scores.end(), 0.);
            auto* dest = output.data() + (t * Heads + h) * Dim;
            for (int d = 0; d < Dim; ++d) {
                double numerator = 0.;
                for (int j = 0; j < count; ++j) numerator += scores[j] * values[j][d];
                dest[d] = numerator / denominator;
            }
        }
    }
    return output;
}

void upload(DeviceBuffer& dst, const std::vector<float>& src) {
    std::vector<std::uint16_t> packed(src.size());
    std::transform(src.begin(), src.end(), packed.begin(), f32_to_bf16);
    dst.copy_from_host(packed.data(), packed.size() * sizeof(std::uint16_t));
}

class TestCase {
public:
    explicit TestCase(int width)
        : q_(Dim * Heads * width * 2), k_(Dim * KvHeads * width * 2), v_(Dim * KvHeads * width * 2),
          ring_k_(RingElements * 2), ring_v_(RingElements * 2), length_(sizeof(int)),
          output_(Dim * Heads * width * 2), scratch_(ops::causal_swa_workspace_bytes(width)),
          workspace_(DeviceSpan{scratch_.data(), scratch_.bytes()}),
          q(q_.p, DType::BF16, {Dim, Heads, width}), key(k_.p, DType::BF16, {Dim, KvHeads, width}),
          value(v_.p, DType::BF16, {Dim, KvHeads, width}), length(length_.p, DType::I32, {1}),
          out(output_.data(), DType::BF16, {Dim, Heads, width}),
          ring{Tensor(ring_k_.p, DType::BF16, {Dim, Window, KvHeads}),
               Tensor(ring_v_.p, DType::BF16, {Dim, Window, KvHeads}), Window, Window, KvHeads, Dim, 1} {
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "causal SWA stream");
    }

    ~TestCase() { (void)cudaStreamDestroy(stream); }
    TestCase(const TestCase&) = delete;
    TestCase& operator=(const TestCase&) = delete;

    void publish(const Fixture& f) {
        upload(q_, f.q);
        upload(k_, f.k);
        upload(v_, f.v);
        upload(ring_k_, f.ring_k);
        upload(ring_v_, f.ring_v);
        length_.copy_from_host(&f.length, sizeof(f.length));
    }
    void publish_values(const Fixture& f) { upload(v_, f.v); }
    void poison() { scratch_.fill(0xff); output_.fill(0xff); }

    void issue() { ops::causal_swa(q, key, value, length, ring, workspace_, out, stream); }
    int guards() const { return output_.verify_guards("causal SWA output") + scratch_.verify_guards("causal SWA workspace"); }

private:
    DeviceBuffer q_, k_, v_, ring_k_, ring_v_, length_;
    GuardedDeviceBuffer output_, scratch_;
    WorkspaceArena workspace_;

public:
    Tensor q, key, value, length, out;
    CyclicKVCacheLayerView ring;
    cudaStream_t stream = nullptr;
};

void measure(TestCase& test, int tokens, int length) {
    constexpr int Calls = 32;
    cudaGraph_t graph;
    cudaGraphExec_t replay;
    cudaEvent_t begin, end;
    cuda_check(cudaStreamBeginCapture(test.stream, cudaStreamCaptureModeThreadLocal), "timing begin capture");
    for (int i = 0; i < Calls; ++i) test.issue();
    cuda_check(cudaStreamEndCapture(test.stream, &graph), "timing end capture");
    cuda_check(cudaGraphInstantiate(&replay, graph, 0), "timing instantiate");
    cuda_check(cudaEventCreate(&begin), "timing begin event");
    cuda_check(cudaEventCreate(&end), "timing end event");
    std::array<float, 5> samples{};
    cuda_check(cudaGraphLaunch(replay, test.stream), "timing warmup");
    for (float& sample : samples) {
        cuda_check(cudaEventRecord(begin, test.stream), "timing start");
        cuda_check(cudaGraphLaunch(replay, test.stream), "timing launch");
        cuda_check(cudaEventRecord(end, test.stream), "timing stop");
        cuda_check(cudaEventSynchronize(end), "timing synchronize");
        cuda_check(cudaEventElapsedTime(&sample, begin, end), "timing elapsed");
        sample *= 1000.F / Calls;
    }
    std::sort(samples.begin(), samples.end());
    std::cout << "causal SWA T" << tokens << " L" << length << " Graph median " << samples[2]
              << " us, min " << samples.front() << ", max " << samples.back() << '\n';
    cuda_check(cudaEventDestroy(end), "timing destroy end");
    cuda_check(cudaEventDestroy(begin), "timing destroy begin");
    cuda_check(cudaGraphExecDestroy(replay), "timing destroy exec");
    cuda_check(cudaGraphDestroy(graph), "timing destroy graph");
}

int numerics(int tokens, bool timed) {
    TestCase test(tokens);
    cudaGraph_t graph;
    cudaGraphExec_t replay;
    cuda_check(cudaStreamBeginCapture(test.stream, cudaStreamCaptureModeThreadLocal), "causal SWA capture");
    test.issue();
    cuda_check(cudaStreamEndCapture(test.stream, &graph), "causal SWA end capture");
    cuda_check(cudaGraphInstantiate(&replay, graph, 0), "causal SWA instantiate");

    int failures = 0;
    for (int length : {0, 29, 2046, 2048, 2051, 4095, 1048573}) {
        const auto fixture = random_fixture(tokens, length, length + tokens * 17, length == 29 ? 8.F : 1.F);
        test.publish(fixture);
        test.poison();
        cuda_check(cudaGraphLaunch(replay, test.stream), "causal SWA changed replay");
        cuda_synchronize(test.stream);
        const auto words = from_device<std::uint16_t>(test.out.data, fixture.q.size());
        failures += verify_reduction("causal SWA independent FP64", from_device_bf16(test.out.data, fixture.q.size()),
                                     oracle(fixture), criterion);
        test.poison();
        test.issue();
        cuda_synchronize(test.stream);
        failures += verify_exact("causal SWA changed-input Graph vs eager",
            from_device<std::uint16_t>(test.out.data, fixture.q.size()), words);
        failures += test.guards();
    }

    // Exact directed mask test. With zero scores, the old first ring row
    // falls out, its successor remains for row zero, and each temporary row
    // adds a known value. The two distinct KV heads test the 8:1 grouping.
    auto sentinel = random_fixture(tokens, Window + 3, 19, 0.F);
    std::fill(sentinel.ring_v.begin(), sentinel.ring_v.end(), 0.F);
    std::fill(sentinel.v.begin(), sentinel.v.end(), 0.F);
    for (int h = 0; h < KvHeads; ++h) {
        std::fill_n(sentinel.ring_v.begin() + (h * Window + 3) * Dim, Dim, 8192.F);
        std::fill_n(sentinel.ring_v.begin() + (h * Window + 4) * Dim, Dim, 1024.F * (h + 1));
        for (int t = 0; t < tokens; ++t)
            std::fill_n(sentinel.v.begin() + (t * KvHeads + h) * Dim, Dim, 2048.F * (t + 1));
    }
    test.publish(sentinel);
    test.poison();
    cuda_check(cudaGraphLaunch(replay, test.stream), "causal SWA mask replay");
    cuda_synchronize(test.stream);
    failures += verify_exact("causal SWA inclusive window and future exclusion",
        from_device_bf16(test.out.data, sentinel.q.size()), oracle(sentinel));
    if (tokens > 1) {
        const auto prefix = from_device<std::uint16_t>(test.out.data, Dim * Heads);
        std::fill(sentinel.v.begin() + Dim * KvHeads, sentinel.v.end(), 16384.F);
        test.publish_values(sentinel);
        cuda_check(cudaGraphLaunch(replay, test.stream), "causal SWA changed future values");
        cuda_synchronize(test.stream);
        failures += verify_exact("causal SWA unchanged earlier query when future V changes",
            from_device<std::uint16_t>(test.out.data, Dim * Heads), prefix);
    }
    failures += test.guards();
    if (timed && (tokens == 1 || tokens == 5 || tokens == 8)) {
        for (int length : {0, 128, 2048, 2051}) {
            test.publish(random_fixture(tokens, length, 49, 1.F));
            measure(test, tokens, length);
        }
    }
    cuda_check(cudaGraphExecDestroy(replay), "causal SWA executable destroy");
    cuda_check(cudaGraphDestroy(graph), "causal SWA graph destroy");
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) return 77;
    const bool timed = argc == 2 && std::string_view(argv[1]) == "--bench";
    int failures = 0;
    for (int tokens = 1; tokens <= 8; ++tokens) failures += numerics(tokens, timed);
    if (!failures) std::cout << "PASS causal SWA FP64, exact mask, changed-input Graph and guards\n";
    return failures != 0;
}
