#include "ninfer/ops/ngram_hash.h"
#include "ops/op_tester.h"

#include <array>
#include <iostream>
#include <random>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {
constexpr std::int32_t eos = 248044;
// Original RadixArk Qwen4 checkpoint tables, read as I64; no seeded regeneration.
constexpr ops::NgramHashTables tables{
    {23703573157769LL, 20109073645365LL, 8052911324071LL},
    {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
     10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339},
    {0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
     80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747}};

// Sequential CPU oracle: retain the logical segment, form each complete n-gram
// from scratch, and evaluate products with wider arithmetic. It shares no device
// neighbor selection, launch geometry, or GPU hash helper.
std::vector<std::int64_t> oracle(const std::vector<std::int32_t>& tokens,
                                 std::array<std::int32_t, 2> history) {
    std::vector<std::int32_t> segment;
    for (const auto token : history) {
        if (token == eos) segment.clear();
        else segment.push_back(token);
    }
    std::vector<std::int64_t> result;
    for (const auto token : tokens) {
        auto gram = segment;
        gram.push_back(token);
        for (int head = 0; head < 16; ++head) {
            unsigned __int128 hash = 0;
            for (int offset = 0; offset < 2 + head / 8; ++offset) {
                const auto id = static_cast<int>(gram.size()) > offset
                    ? gram[gram.size() - 1 - offset] : eos;
                hash ^= static_cast<unsigned __int128>(id) * tables.multipliers[offset];
            }
            result.push_back(tables.offsets[head] + hash % tables.vocabulary_sizes[head]);
        }
        if (token == eos) segment.clear();
        else segment.push_back(token);
    }
    return result;
}

int run_case(int count, std::array<std::int32_t, 2> history) {
    std::mt19937 random(1891 + count);
    std::vector<std::int32_t> tokens(count);
    for (auto& token : tokens) token = random() % 248320;
    const std::array<std::int32_t, 9> edges{0, 248319, eos, 17, 29, eos, eos, 248319, 0};
    std::copy_n(edges.begin(), std::min(count, static_cast<int>(edges.size())), tokens.begin());
    GuardedDeviceBuffer input(count * sizeof(std::int32_t));
    GuardedDeviceBuffer context(2 * sizeof(std::int32_t));
    GuardedDeviceBuffer output(16 * count * sizeof(std::int64_t));
    GuardedDeviceBuffer accepted(sizeof(std::int32_t));
    context.copy_from_host(history.data(), context.bytes());
    Tensor ti(input.data(), DType::I32, {count});
    Tensor th(context.data(), DType::I32, {2});
    Tensor to(output.data(), DType::I64, {16, count});
    Tensor ta(accepted.data(),DType::I32,{1});
    int accepted_count=count;accepted.copy_from_host(&accepted_count,4);
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "ngram stream");
    input.copy_from_host(tokens.data(), input.bytes());
    cuda_synchronize();
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "ngram capture");
    ops::ngram_hash_rows(ti, th, tables, eos, to, stream);
    ops::ngram_history(ti,ta,th,stream);
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cuda_check(cudaStreamEndCapture(stream, &graph), "ngram end capture");
    cuda_check(cudaGraphInstantiate(&executable, graph, 0), "ngram instantiate");
    int failures = 0;
    for (int replay = 0; replay < 3; ++replay) {
        if (replay) {
            for (auto& token : tokens) token = (token + 17) % 248320;
            tokens.back() = eos;
            history = {eos, 248319};
            accepted_count=replay==1?std::min(count,1):0;
            accepted.copy_from_host(&accepted_count,4);
        }
        input.copy_from_host(tokens.data(), input.bytes());
        context.copy_from_host(history.data(), context.bytes());
        cuda_synchronize();
        cuda_check(cudaGraphLaunch(executable, stream), "ngram replay");
        cuda_synchronize(stream);
        std::vector<std::int64_t> actual(16 * count);
        output.copy_to_host(actual.data(), output.bytes());
        failures += verify_exact("ngram checkpoint hash/changed-input Graph", actual, oracle(tokens, history));
        failures += input.verify_guards("ngram input");
        failures += context.verify_guards("ngram history");
        failures += output.verify_guards("ngram output");
        std::vector<std::int32_t> expected_history(history.begin(),history.end());
        expected_history.insert(expected_history.end(),tokens.begin(),tokens.begin()+accepted_count);
        expected_history.erase(expected_history.begin(),expected_history.end()-2);
        std::vector<std::int32_t> actual_history(2);context.copy_to_host(actual_history.data(),context.bytes());
        failures+=verify_exact("ngram committed accepted frontier",actual_history,expected_history);
    }
    cuda_check(cudaGraphExecDestroy(executable), "ngram executable destroy");
    cuda_check(cudaGraphDestroy(graph), "ngram graph destroy");
    cuda_check(cudaStreamDestroy(stream), "ngram stream destroy");
    return failures;
}
} // namespace

int main() {
    if (cuda_unavailable()) return 77;
    int failures = 0;
    for (int count : {1, 4, 5, 6, 8, 31, 1024}) {
        failures += run_case(count, {eos, eos});
        failures += run_case(count, {248319, 7});
    }
    std::cout << (failures ? "FAIL" : "PASS") << " exact ngram hash, EOS and changed-input Graph\n";
    return failures ? 1 : 0;
}
