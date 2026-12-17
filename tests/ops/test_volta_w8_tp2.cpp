#include "ninfer/ops/volta_w8_head.h"
#include "ninfer/ops/volta_w8_qsa_batch.h"
#include "core/decode_graph.h"
#include "ninfer/ops/gated_rmsnorm.h"
#include "ninfer/ops/volta_w8_gdn.h"
#include "ninfer/ops/volta_w8_linear.h"
#include "ops/a16_host.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef NINFER_VOLTA_BUILD
namespace {
using namespace ninfer;
using namespace ninfer::test;

constexpr int hidden = 2048;
constexpr int value_heads = 16;
constexpr int q_rows = 1024;
constexpr int v_rows = 2048;
constexpr int gdn_rows = 4096;

constexpr std::array k4_pairs{0, 4, 1, 5, 2, 6, 3, 7};

struct W8Bank {
    int rows;
    Weight view;
    std::vector<float> represented;
    DeviceBuffer codes, scales;

    W8Bank(int n, QuantLayout layout, unsigned seed, int columns=hidden) : rows(n), view{}, represented(n * columns) {
        std::mt19937 rng(seed);
        std::vector<std::uint8_t> packed(n * columns);
        std::vector<std::uint16_t> gains(n * (columns / 128));
        for (int row = 0; row < n; ++row) {
            for (int group = 0; group < columns / 128; ++group) {
                gains[row * (columns / 128) + group] = a16_bits((1 + rng() % 23) / 32768.F, true);
            }
            for (int first = 0; first < columns; first += 8) {
                const float gain = a16_float(gains[row * (columns / 128) + first / 128], true);
                const int base = layout == QuantLayout::VoltaW8RowK8 ? row * columns + first :
                    (row / 8 * (columns / 16) + first / 16) * 128 + row % 8 * 16 + first % 16;
                for (int lane = 0; lane < 8; ++lane) {
                    const int code = static_cast<int>(rng() % 255) - 127;
                    packed[base + lane] = static_cast<std::uint8_t>(128 + code);
                    represented[row * columns + first + k4_pairs[lane]] = code * gain;
                }
            }
        }
        codes = to_device(packed);
        scales = to_device(gains);
        view.qtype = QType::W8G128_F16S;
        view.layout = layout;
        view.n = n;
        view.k = columns;
        view.group = 128;
        view.scale_dtype = DType::FP16;
        view.qdata = codes.p;
        view.scales = scales.p;
    }
};

double dot(const std::vector<float>& input, const std::vector<float>& weights, int token, int row,
           int columns=hidden) {
    double sum = 0;
    for (int k = 0; k < columns; ++k)
        sum += double(input[token * columns + k]) * weights[row * columns + k];
    return sum;
}

void change_input(DeviceBuffer& storage, std::vector<float>& input, unsigned seed) {
    fill_uniform(input, seed, -.75F, .75F);
    round_to_a16(input, true);
    std::vector<std::uint16_t> bits(input.size());
    std::transform(input.begin(), input.end(), bits.begin(), [](float x) { return a16_bits(x, true); });
    storage.copy_from_host(bits.data(), bits.size() * sizeof(bits[0]));
}

// Fixture uploads and guard initialization use the default stream. A pageable
// H2D copy may return once staged, before its DMA reaches the device. The
// nonblocking test stream does not inherit those writes on graph launch.
void finish_fixture_uploads() {
    cuda_synchronize(nullptr);
}

int check_projection(const W8Bank& weight, const std::vector<float>& input, const Tensor& output,
                     int first = 0) {
    const auto result = from_device_a16(output.data, output.numel(), true);
    std::vector<double> actual, expected;
    for (int token = 0; token < output.ne[1]; ++token) {
        for (int row : {first, first + 7, (first + weight.rows) / 2, weight.rows - 1}) {
            actual.push_back(result[token * weight.rows + row]);
            expected.push_back(dot(input, weight.represented, token, row, weight.view.k));
        }
    }
    const auto label = "TP2 W8 projection FP64 N=" + std::to_string(weight.rows) + " T=" +
        std::to_string(output.ne[1]);
    return verify_reduction(label, actual, expected, {.002, .001, .004});
}

int check_tp4_wide_output(QuantLayout layout,cudaStream_t stream) {
    constexpr int k=1024,tokens=129;
    const W8Bank weight(hidden,layout,731,k);
    DeviceBuffer storage(k*tokens*2);
    GuardedDeviceBuffer result(hidden*tokens*2);
    Tensor input(storage.p,DType::FP16,{k,tokens}), output(result.data(),DType::FP16,{hidden,tokens});
    DecodeGraphDefinition graph;
    DecodeGraphExecutable executable;
    graph.capture(stream,[&]{ops::volta_w8_linear(input,weight.view,output,stream);});
    executable.instantiate(graph);
    int failures=0;
    std::vector<float> carrier(k*tokens);
    for(int replay=0;replay<2;++replay){
        change_input(storage,carrier,732+replay);
        finish_fixture_uploads();
        CUDA_CHECK(cudaMemsetAsync(result.data(),0xff,result.bytes(),stream));
        executable.launch(stream);
        cuda_synchronize(stream);
        failures+=check_projection(weight,carrier,output);
    }
    return failures+result.verify_guards("TP4 W8 wide output");
}

int check_mtp_pair(cudaStream_t stream) {
    const W8Bank embedding(hidden, QuantLayout::VoltaW8RowK8, 122);
    const W8Bank carrier(hidden, QuantLayout::VoltaW8RowK8, 123);
    int failures = 0;
    for (int tokens : {2, 6, 7, 8}) {
        const int size = hidden * tokens;
        DeviceBuffer x(size * 2), y(size * 8);
        GuardedDeviceBuffer a(size * 2), b(size * 8);
        Tensor left(x.p, DType::FP16, {hidden, tokens}), right(y.p, DType::FP16, {hidden, 4*tokens});
        Tensor lo(a.data(), DType::FP16, {hidden, tokens}), ro(b.data(), DType::FP16, {hidden, 4*tokens});
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        definition.capture(stream, [&] {
            ops::volta_w8_mtp_projection(left, embedding.view, lo, right, carrier.view, ro, stream);
        });
        executable.instantiate(definition);
        std::vector<float> u(size), v(size * 4);
        for (int replay = 0; replay < 2; ++replay) {
            change_input(x, u, 90 + replay);
            change_input(y, v, 95 + replay);
            finish_fixture_uploads();
            executable.launch(stream);
            cuda_synchronize(stream);
            failures += check_projection(embedding, u, lo);
            failures += check_projection(carrier, v, ro);
        }
        failures += a.verify_guards("MTP embedding");
        failures += b.verify_guards("MTP carrier");
    }
    return failures;
}

int check_head_batch(cudaStream_t stream,int width){
    constexpr int rows=62080;
    std::mt19937 rng(310);
    std::vector<std::uint8_t> codes(rows*hidden);
    for(auto& c:codes)c=rng()&255;
    std::vector<std::uint16_t> scales(rows*16);
    for(auto& scale:scales)scale=a16_bits((1+rng()%23)/32768.F,true);
    auto packed=to_device(codes);
    auto gains=to_device(scales);
    Weight w{};
    w.k=hidden;w.n=rows;w.group=128;
    w.layout=QuantLayout::VoltaW8N32K16;w.qtype=QType::W8G128_F16S;
    w.scale_dtype=DType::FP16;w.qdata=packed.p;w.scales=gains.p;
    DeviceBuffer input(8*width*hidden*2),reference(width*rows*2);
    GuardedDeviceBuffer output(8*width*rows*2),scratch(8*ops::kVoltaW8HeadWorkspaceBytes);
    WorkspaceArena workspace(DeviceSpan{scratch.data(),scratch.bytes()});
    std::array<Tensor,8> xs,ys;
    for(int i=0;i<8;++i){
        xs[i]=Tensor(static_cast<std::uint16_t*>(input.p)+i*width*hidden,width==8?DType::FP16:DType::BF16,{hidden,width});
        ys[i]=Tensor(static_cast<std::uint16_t*>(output.data())+i*width*rows,DType::BF16,{rows,width});
    }
    Tensor ref(reference.p,DType::BF16,{rows,width});
    DecodeGraphDefinition graph;
    DecodeGraphExecutable executable;
    graph.capture(stream,[&]{ops::volta_w8_head_batch(xs,w,ys,workspace,stream);});
    executable.instantiate(graph);
    int failures=0;
    std::vector<float> carrier(hidden*8*width);
    for(int replay=0;replay<2;++replay){
        fill_uniform(carrier,93+replay,-.75F,.75F);
        std::vector<std::uint16_t> bits(carrier.size());
        std::transform(carrier.begin(),carrier.end(),bits.begin(),[&](float v){return a16_bits(v,width==8);});
        input.copy_from_host(bits.data(),bits.size()*2);
        finish_fixture_uploads();
        executable.launch(stream);
        for(int i=0;i<8;++i){
            ops::volta_w8_head(xs[i],w,nullptr,ref,workspace,stream);
            cuda_synchronize(stream);
            failures+=verify_exact("TP4 vocabulary all logits",from_device<std::uint16_t>(ys[i].data,width*rows),
                from_device<std::uint16_t>(ref.data,width*rows));
        }
    }
    return failures+scratch.verify_guards("head scratch")+output.verify_guards("head logits");
}

int check_qsa_batch(cudaStream_t stream,bool index_queries) {
    constexpr auto layout=QuantLayout::VoltaW8N8K16;
    std::array banks{W8Bank(2048,layout,11),W8Bank(256,layout,12),
                     W8Bank(256,layout,13),W8Bank(640,layout,14)};
    std::array<const Weight*,4> weights;
    for(int b=0;b<4;++b)weights[b]=&banks[b].view;
    constexpr int size=hidden*8;
    DeviceBuffer input(size*16),image(size*16),output(3200*8*16),reference(3200*8*2);
    GuardedDeviceBuffer scratch(size*2);
    WorkspaceArena workspace(DeviceSpan{scratch.data(),scratch.bytes()});
    std::array<ops::W8QsaLane,8> lanes;
    std::array<Tensor,4> expected;
    for(int i=0;i<8;++i){
        auto& lane=lanes[i];
        lane.input=Tensor(static_cast<std::uint16_t*>(input.p)+i*size,DType::FP16,{hidden,8});
        lane.instruction=Tensor(static_cast<std::uint16_t*>(image.p)+i*size,DType::FP16,{hidden,8});
        int offset=0;
        for(int b=0;b<4;++b){
            lane.output[b]=Tensor(static_cast<std::uint16_t*>(output.p)+i*3200*8+offset,DType::FP16,{banks[b].rows,8});
            expected[b]=Tensor(static_cast<std::uint16_t*>(reference.p)+offset,DType::FP16,{banks[b].rows,8});
            offset+=banks[b].rows*8;
        }
    }
    DecodeGraphDefinition graph;
    DecodeGraphExecutable executable;
    graph.capture(stream,[&]{ops::volta_w8_qsa_batch(lanes,weights,index_queries,stream);});
    executable.instantiate(graph);
    int failures=0;
    for(int replay=0;replay<2;++replay){
        std::vector<float> carrier(size*8);
        change_input(input,carrier,75+replay);
        std::vector<std::uint16_t> words(size*8);
        for(std::size_t i=0;i<words.size();++i)
            words[i/8*8+(i%4)*2+(i/4)%2]=a16_bits(carrier[i]*256.F,true);
        image.copy_from_host(words.data(),words.size()*2);
        finish_fixture_uploads();
        CUDA_CHECK(cudaMemsetAsync(output.p,0xff,3200*8*16,stream));
        CUDA_CHECK(cudaMemsetAsync(reference.p,0xff,3200*8*2,stream));
        executable.launch(stream);
        for(const auto& lane:lanes){
            ops::volta_w8_qsa_projection(lane.input,weights,expected,workspace,stream,index_queries);
            cuda_synchronize(stream);
            failures+=verify_exact("C8 QSA all projection words",
                from_device<std::uint16_t>(lane.output[0].data,3200*8),
                from_device<std::uint16_t>(reference.p,3200*8));
        }
    }
    return failures+scratch.verify_guards("C8 QSA reference");
}

int check_qsa_and_linear(QuantLayout layout, cudaStream_t stream,int tokens=5,bool grouped=false) {
    const std::array qsa_rows{grouped?2048:4096,256,256,640};
    DeviceBuffer packed(hidden*tokens*2);
    const Tensor image=grouped?Tensor(packed.p,DType::FP16,{hidden,tokens}):Tensor{};
    std::array banks{W8Bank(qsa_rows[0], layout, 1), W8Bank(qsa_rows[1], layout, 2),
                     W8Bank(qsa_rows[2], layout, 3), W8Bank(qsa_rows[3], layout, 4)};
    std::array<const Weight*, 4> weights{&banks[0].view, &banks[1].view, &banks[2].view, &banks[3].view};
    constexpr int wide = 65;
    DeviceBuffer input_storage(hidden * wide * sizeof(std::uint16_t));
    const Tensor input(input_storage.p, DType::FP16, {hidden, tokens});
    const Tensor wide_input(input_storage.p, DType::FP16, {hidden, wide});
    std::array storage{GuardedDeviceBuffer(qsa_rows[0] * wide * 2), GuardedDeviceBuffer(qsa_rows[1] * tokens * 2),
                       GuardedDeviceBuffer(qsa_rows[2] * tokens * 2), GuardedDeviceBuffer(qsa_rows[3] * tokens * 2)};
    std::array<Tensor, 4> outputs;
    for (std::size_t bank = 0; bank < banks.size(); ++bank)
        outputs[bank] = Tensor(storage[bank].data(), DType::FP16, {banks[bank].rows, tokens});
    // Reuse the short output backing for the wide projection after the QSA consumers retire it.
    Tensor wide_output(storage[0].data(), DType::FP16, {qsa_rows[0], wide});
    GuardedDeviceBuffer scratch(hidden * tokens * sizeof(std::uint16_t));
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    std::vector<float> carrier(hidden * wide);
    DecodeGraphDefinition wide_definition;
    DecodeGraphExecutable wide_executable;
    wide_definition.capture(stream, [&]{ops::volta_w8_linear(wide_input, banks[0].view, wide_output, stream);});
    wide_executable.instantiate(wide_definition);
    int failures = 0;
    enum class Mode { All, WithoutIndexQueries, History };
    for (Mode mode : {Mode::All, Mode::WithoutIndexQueries, Mode::History}) {
        if (grouped && mode == Mode::History) continue;
        const bool index_queries = mode == Mode::All;
        auto destinations = outputs;
        if (mode == Mode::History) destinations[0] = Tensor{};
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        definition.capture(stream, [&]{ops::volta_w8_qsa_projection(input, weights, destinations, workspace, stream, index_queries, grouped, image);});
        executable.instantiate(definition);
        for (int replay = 0; replay < 2; ++replay) {
            change_input(input_storage, carrier, 51 + replay);
            if(grouped){
                std::vector<std::uint16_t> words(tokens*hidden);
                for(std::size_t at=0;at<words.size();++at)
                    words[at/8*8+(at%4)*2+(at/4)%2]=a16_bits(carrier[at]*256.F,true);
                packed.copy_from_host(words.data(),words.size()*2);
            }
            finish_fixture_uploads();
            for (auto& buffer : storage) CUDA_CHECK(cudaMemsetAsync(buffer.data(), 0xff, buffer.bytes(), stream));
            executable.launch(stream);
            cuda_synchronize(stream);
            for (std::size_t bank = 0; bank < banks.size(); ++bank) {
                const int first = !destinations[bank].data ? banks[bank].rows :
                                  !index_queries && bank == 3 ? 512 : 0;
                if (first < banks[bank].rows) failures += check_projection(banks[bank], carrier, outputs[bank], first);
                const auto words = from_device<std::uint16_t>(outputs[bank].data, outputs[bank].numel());
                for (int token = 0; token < tokens; ++token) {
                    for (int row = 0; row < banks[bank].rows; ++row) {
                        const auto word = words[token * banks[bank].rows + row];
                        if (row < first ? word != 0xffff : !std::isfinite(a16_float(word, true))) {
                            std::cerr << "TP2 W8 QSA coverage, bank=" << bank << " row=" << row
                                      << " token=" << token << " index queries=" << index_queries << '\n';
                            return 1;
                        }
                    }
                }
            }
            CUDA_CHECK(cudaMemsetAsync(wide_output.data, 0xff, wide_output.bytes(), stream));
            wide_executable.launch(stream);
            cuda_synchronize(stream);
            failures += check_projection(banks[0], carrier, wide_output);
        }
    }
    for (const auto& buffer : storage) failures += buffer.verify_guards("TP2 W8 outputs");
    return failures + scratch.verify_guards("TP2 W8 QSA scratch");
}

struct Bf16Image {
    std::vector<float> represented;
    DeviceBuffer storage;

    Bf16Image(int count, unsigned seed, float amplitude) : represented(count) {
        fill_uniform(represented, seed, -amplitude, amplitude);
        round_to_a16(represented, false);
        storage = to_device_a16(represented, false);
    }

    Tensor tensor(std::initializer_list<std::int32_t> shape) const { return Tensor(storage.p, DType::BF16, shape); }
    Weight control(int heads = value_heads) const {
        Weight weight{};
        weight.qtype = QType::BF16_CTRL;
        weight.layout = QuantLayout::Contiguous;
        weight.n = heads;
        weight.k = hidden;
        weight.qdata = storage.p;
        return weight;
    }
};

int check_gdn_norm_projection(const W8Bank& weight, int tokens, cudaStream_t stream) {
    constexpr int head_width = 128, overflow_column = 37;
    constexpr float epsilon = 1e-6F;
    const int elements = hidden * tokens;
    Bf16Image gain(head_width, 71, 1.F);
    GuardedDeviceBuffer readout(elements * 2), gate(elements * 2), normalized(elements * 2);
    GuardedDeviceBuffer branch(elements * 2), scratch(ops::kVoltaW8NormProjectionWorkspaceBytes);
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    const auto gain_tensor = gain.tensor({head_width});
    const Tensor input(readout.data(), DType::FP16, {head_width, value_heads, tokens});
    const Tensor logits(gate.data(), DType::FP16, {head_width, value_heads, tokens});
    Tensor norm(normalized.data(), DType::FP16, {head_width, value_heads, tokens});
    Tensor in_place_norm = input;
    Tensor output(branch.data(), DType::FP16, {hidden, tokens});

    std::array<DecodeGraphDefinition, 3> definitions;
    std::array<DecodeGraphExecutable, 3> graphs;
    definitions[0].capture(stream, [&] {
        ops::gated_rmsnorm(input, gain_tensor, logits, epsilon, ops::GatedNormActivation::Sigmoid,
                           norm, stream);
        ops::volta_w8_linear(norm.view({hidden, tokens}), weight.view, output, stream);
    });
    definitions[1].capture(stream, [&] {
        ops::volta_w8_gated_norm_projection(input, gain_tensor, logits, epsilon, weight.view,
                                           norm, output, workspace, stream);
    });
    definitions[2].capture(stream, [&] {
        ops::volta_w8_gated_norm_projection(input, gain_tensor, logits, epsilon, weight.view,
                                           in_place_norm, output, workspace, stream);
    });
    for (std::size_t arm = 0; arm < graphs.size(); ++arm) graphs[arm].instantiate(definitions[arm]);

    finish_fixture_uploads();
    const float ordinary_gain = gain.represented[overflow_column];
    int failures = 0;
    for (int replay = 0; replay < 3; ++replay) {
        std::vector<float> x(elements), z(elements), expected_norm(elements);
        fill_uniform(x, 72 + replay, -.75F, .75F);
        fill_uniform(z, 82 + replay, -3.F, 3.F);
        round_to_a16(x, true);
        round_to_a16(z, true);
        // Force the private scaled K4 image to overflow while the public
        // FP16 norm and the represented W8 dot remain finite.
        const bool overflow = replay == 2;
        if (overflow) {
            x[overflow_column] = 1.F;
            z[overflow_column] = 4.F;
        }
        gain.represented[overflow_column] = overflow ? 920.F : ordinary_gain;
        const auto gain_word = a16_bits(gain.represented[overflow_column], false);
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint16_t*>(gain.storage.p) + overflow_column,
                                   &gain_word, sizeof(gain_word), cudaMemcpyHostToDevice, stream));
        for (int first = 0; first < elements; first += head_width) {
            double squares = 0;
            for (int k = 0; k < head_width; ++k) squares += double(x[first + k]) * x[first + k];
            const double inverse = 1. / std::sqrt(squares / head_width + epsilon);
            for (int k = 0; k < head_width; ++k) {
                const double sigmoid = 1. / (1. + std::exp(-double(z[first + k])));
                const double ideal = (double(x[first + k]) * inverse * gain.represented[k]) * sigmoid;
                expected_norm[first + k] = static_cast<_Float16>(ideal);
            }
        }
        if (overflow && !std::isinf(a16_float(a16_bits(expected_norm[overflow_column] * 256.F, true), true))) {
            throw std::logic_error("TP2 GDN norm fixture did not overflow the instruction image");
        }
        std::vector<double> expected_output(elements);
        for (int token = 0; token < tokens; ++token) {
            for (int row = 0; row < hidden; ++row) {
                expected_output[token * hidden + row] = dot(expected_norm, weight.represented, token, row);
            }
        }
        std::vector<std::uint16_t> input_words(elements), gate_words(elements), stock_norm, stock_output;
        std::transform(x.begin(), x.end(), input_words.begin(), [](float v) { return a16_bits(v, true); });
        std::transform(z.begin(), z.end(), gate_words.begin(), [](float v) { return a16_bits(v, true); });
        cuda_synchronize(stream);
        for (std::size_t arm = 0; arm < graphs.size(); ++arm) {
            CUDA_CHECK(cudaMemcpyAsync(input.data, input_words.data(), readout.bytes(), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(logits.data, gate_words.data(), gate.bytes(), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemsetAsync(norm.data, 0xff, normalized.bytes(), stream));
            CUDA_CHECK(cudaMemsetAsync(output.data, 0xff, branch.bytes(), stream));
            CUDA_CHECK(cudaMemsetAsync(scratch.data(), 0xff, scratch.bytes(), stream));
            graphs[arm].launch(stream);
            cuda_synchronize(stream);
            const auto& live_norm = arm == 2 ? in_place_norm : norm;
            const auto norm_words = from_device<std::uint16_t>(live_norm.data, elements);
            const auto output_words = from_device<std::uint16_t>(output.data, elements);
            if (arm == 0) {
                stock_norm = norm_words;
                stock_output = output_words;
                continue;
            }
            failures += verify_exact("TP2 GDN observable FP16 norm", norm_words, stock_norm);
            failures += verify_exact("TP2 GDN composed W8 projection", output_words, stock_output);
            const std::vector<double> oracle_norm(expected_norm.begin(), expected_norm.end());
            failures += verify_reduction("TP2 GDN sigmoid RMSNorm FP64",
                from_device_a16(live_norm.data, elements, true), oracle_norm, {.001, .001, .002});
            failures += verify_reduction("TP2 GDN normalized W8 projection FP64",
                from_device_a16(output.data, elements, true), expected_output, {.002, .001, .004});
            const auto instruction = from_device<std::uint16_t>(scratch.data(), elements);
            std::vector<std::uint16_t> expected_image(elements);
            for (int k = 0; k < elements; ++k) {
                const int source = (k & ~7) + k4_pairs[k & 7];
                expected_image[k] = a16_bits(a16_float(stock_norm[source], true) * 256.F, true);
            }
            failures += verify_exact("TP2 GDN FP16 instruction image", instruction, expected_image);
        }
    }
    return failures + readout.verify_guards("TP2 GDN readout") + gate.verify_guards("TP2 GDN gate") +
        normalized.verify_guards("TP2 GDN normalized output") + branch.verify_guards("TP2 GDN branch") +
        scratch.verify_guards("TP2 GDN norm projection scratch");
}

int check_gdn(const W8Bank& qkv, const W8Bank& z, bool snapshot, cudaStream_t stream, int tokens = 0) {
    const int value_heads=qkv.rows/256, gdn_rows=qkv.rows;
    const int q_rows=value_heads*64, v_rows=value_heads*128;
    if(!tokens) tokens = snapshot ? 5 : 65;
    const int slots = snapshot ? tokens + 3 : 2;
    Bf16Image a(value_heads * hidden, 12, .008F), b(value_heads * hidden, 13, .008F);
    Bf16Image taps(gdn_rows * 4, 14, .25F), alog(value_heads, 15, .25F), bias(value_heads, 16, .25F);
    const ops::NativeW8GdnInputWeights weights{qkv.view, z.view, a.control(value_heads), b.control(value_heads),
        taps.tensor({4, gdn_rows}), alog.tensor({value_heads}), bias.tensor({value_heads})};
    DeviceBuffer input_storage(hidden * tokens * 2), metadata(2 * sizeof(int));
    const Tensor input(input_storage.p, DType::FP16, {hidden, tokens});
    const Tensor initial(metadata.p, DType::I32, {1}), base(static_cast<int*>(metadata.p) + 1, DType::I32, {1});
    GuardedDeviceBuffer state_storage(gdn_rows * 3 * slots * 2), scratch(ops::kVoltaW8GdnWorkspaceBytes);
    Tensor state(state_storage.data(), DType::FP16, {gdn_rows, 3, slots});
    WorkspaceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    std::array output_storage{GuardedDeviceBuffer(gdn_rows * tokens * 2), GuardedDeviceBuffer(gdn_rows * tokens * 2),
        GuardedDeviceBuffer(q_rows * tokens * 2), GuardedDeviceBuffer(q_rows * tokens * 2),
        GuardedDeviceBuffer(v_rows * tokens * 2), GuardedDeviceBuffer(v_rows * tokens * 2),
        GuardedDeviceBuffer(value_heads * tokens * 4), GuardedDeviceBuffer(value_heads * tokens * 4)};
    const auto output = [&](int bank, int rows, DType dtype = DType::FP16) {
        return Tensor(output_storage[bank].data(), dtype, {rows, tokens});
    };
    const ops::NativeGdnInputOutputs outputs{output(0, gdn_rows), output(1, gdn_rows), output(2, q_rows),
        output(3, q_rows), output(4, v_rows), output(5, v_rows), output(6, value_heads, DType::FP32),
        output(7, value_heads, DType::FP32)};
    const bool prepared=value_heads==8 && snapshot && qkv.view.layout==QuantLayout::VoltaW8N8K16 && (tokens==4 || tokens==5 || tokens==7 || tokens==8);
    GuardedDeviceBuffer instruction_storage(hidden*tokens*2);
    const Tensor instruction=prepared?Tensor(instruction_storage.data(),DType::FP16,{hidden,tokens}):Tensor{};
    const bool batch=prepared && tokens==8;
    const std::size_t state_bytes=state_storage.bytes();
    std::size_t stride=state_bytes;
    for(const auto& buffer:output_storage)stride+=buffer.bytes();
    GuardedDeviceBuffer packed(batch?8*stride:256);
    DeviceBuffer batch_input(batch?8*input.bytes():256),batch_image(batch?8*input.bytes():256);
    std::array<ops::W8GdnLane,8> lanes;
    DecodeGraphDefinition batch_definition;
    DecodeGraphExecutable batch_executable;
    if(batch){
        for(int i=0;i<8;++i){
            auto* ptr=static_cast<std::byte*>(packed.data())+stride*i;
            const auto view=[&](Tensor tensor){
                tensor.data=ptr;
                ptr+=tensor.bytes();
                return tensor;
            };
            const auto lane_input=[&](DeviceBuffer& buf){
                return Tensor(static_cast<std::uint16_t*>(buf.p)+i*input.numel(),DType::FP16,{hidden,tokens});
            };
            lanes[i]={lane_input(batch_input),view(state),initial,base,lane_input(batch_image),
                {view(outputs.projection),view(outputs.convolution),view(outputs.query),view(outputs.key),
                 view(outputs.value),view(outputs.z),view(outputs.g),view(outputs.beta)}};
        }
        batch_definition.capture(stream,[&]{ops::volta_w8_gdn_batch(lanes,weights,stream);});
        batch_executable.instantiate(batch_definition);
    }
    DecodeGraphDefinition definition;
    DecodeGraphExecutable executable;
    definition.capture(stream, [&]{ops::volta_w8_gdn_input(input, weights, state, initial, base, snapshot, outputs, workspace, stream,instruction);});
    executable.instantiate(definition);
    std::vector<float> carrier(hidden * tokens), history(state.numel());
    std::vector<std::uint16_t> initial_words(history.size());
    int failures = 0;
    for (int replay = 0; replay < 2; ++replay) {
        change_input(input_storage, carrier, 421 + replay);
        if(prepared){std::vector<std::uint16_t> image(carrier.size());for(std::size_t at=0;at<carrier.size();++at)image[at/8*8+(at%4)*2+(at/4)%2]=a16_bits(carrier[at]*256.F,true);instruction_storage.copy_from_host(image.data(),image.size()*2);}
        fill_uniform(history, 312 + replay, -.25F, .25F);
        round_to_a16(history, true);
        std::transform(history.begin(), history.end(), initial_words.begin(), [](float x) { return a16_bits(x, true); });
        // The second replay aliases the live input history with the destination, as wide prefill does after its first chunk.
        const int source_slot = snapshot ? (replay ? tokens : 0) : (1 - replay);
        const int destination_slot = snapshot ? 1 : 0;
        const std::array metadata_words{source_slot, destination_slot};
        metadata.copy_from_host(metadata_words.data(), sizeof(metadata_words));
        state_storage.copy_from_host(initial_words.data(), initial_words.size() * sizeof(initial_words[0]));
        finish_fixture_uploads();
        for (auto& buffer : output_storage)
            CUDA_CHECK(cudaMemsetAsync(buffer.data(), 0xff, buffer.bytes(), stream));
        executable.launch(stream);
        cuda_synchronize(stream);
        if(prepared){
            std::array<std::vector<std::byte>,8> saved;
            for(int i=0;i<8;++i){const auto size=output_storage[i].bytes();saved[i]=from_device<std::byte>(output_storage[i].data(),size);}
            const auto saved_state=from_device<std::uint16_t>(state.data,state.numel());
            if(batch){
                std::vector<float> values(8*input.numel());
                change_input(batch_input,values,742+replay);
                std::vector<std::uint16_t> words(values.size());
                for(std::size_t j=0;j<words.size();++j)
                    words[j/8*8+(j%4)*2+(j/4)%2]=a16_bits(values[j]*256.F,true);
                batch_image.copy_from_host(words.data(),words.size()*2);
                finish_fixture_uploads();
                CUDA_CHECK(cudaMemsetAsync(packed.data(),0xff,packed.bytes(),stream));
                for(auto& lane:lanes)
                    CUDA_CHECK(cudaMemcpyAsync(lane.states.data,initial_words.data(),state_bytes,cudaMemcpyHostToDevice,stream));
                batch_executable.launch(stream);
                for(const auto& lane:lanes){
                    CUDA_CHECK(cudaMemcpyAsync(state.data,initial_words.data(),state_bytes,cudaMemcpyHostToDevice,stream));
                    ops::volta_w8_gdn_input(lane.input,weights,state,initial,base,snapshot,outputs,workspace,stream);
                    cuda_synchronize(stream);
                    failures+=verify_exact("GDN C8 snapshot state",from_device<std::uint16_t>(lane.states.data,state.numel()),
                        from_device<std::uint16_t>(state.data,state.numel()));
                    auto* ptr=static_cast<const std::byte*>(lane.outputs.query.data);
                    for(int bank=2;bank<8;++bank){
                        failures+=verify_exact("GDN C8 live output",from_device<std::byte>(ptr,saved[bank].size()),
                            from_device<std::byte>(output_storage[bank].data(),saved[bank].size()));
                        ptr+=saved[bank].size();
                    }
                }
                failures+=packed.verify_guards("GDN C8 private outputs");
            }
            CUDA_CHECK(cudaMemcpyAsync(state.data,initial_words.data(),state_bytes,cudaMemcpyHostToDevice,stream));
            ops::volta_w8_gdn_input(input,weights,state,initial,base,snapshot,outputs,workspace,stream);
            cuda_synchronize(stream);
            for(int i=0;i<8;++i)failures+=verify_exact("prepared GDN original output words",from_device<std::byte>(output_storage[i].data(),saved[i].size()),saved[i]);
            failures+=verify_exact("prepared GDN exact state",from_device<std::uint16_t>(state.data,state.numel()),saved_state);
            CUDA_CHECK(cudaMemcpyAsync(state.data,initial_words.data(),state_bytes,cudaMemcpyHostToDevice,stream));
            ops::volta_w8_gdn_input(input,weights,state,initial,base,snapshot,outputs,workspace,stream,instruction,ops::VoltaW8GdnObserverStores::Omit);
            cuda_synchronize(stream);
            for(int i=2;i<8;++i)failures+=verify_exact("prepared GDN omitted observer live words",from_device<std::byte>(output_storage[i].data(),saved[i].size()),saved[i]);
            failures+=verify_exact("prepared GDN omitted observer state",from_device<std::uint16_t>(state.data,state.numel()),saved_state);
        }
        failures += check_projection(qkv, carrier, outputs.projection);
        failures += check_projection(z, carrier, outputs.z);
        const auto projected = from_device_a16(outputs.projection.data, outputs.projection.numel(), true);
        const auto convolved = from_device_a16(outputs.convolution.data, outputs.convolution.numel(), true);
        const auto q = from_device_a16(outputs.query.data, outputs.query.numel(), true);
        const auto k = from_device_a16(outputs.key.data, outputs.key.numel(), true);
        const auto v = from_device_a16(outputs.value.data, outputs.value.numel(), true);
        const auto g = from_device<float>(outputs.g.data, value_heads * tokens);
        const auto beta = from_device<float>(outputs.beta.data, value_heads * tokens);
        auto expected_words = initial_words;
        std::vector<double> actual, expected;
        for (int row = 0; row < gdn_rows; ++row) {
            const int origin = source_slot * 3 * gdn_rows + row;
            std::array<float, 3> prior{history[origin], history[origin + gdn_rows], history[origin + 2 * gdn_rows]};
            for (int token = 0; token < tokens; ++token) {
                const float current = projected[token * gdn_rows + row];
                const float conv = convolved[token * gdn_rows + row];
                const auto partitioned = row < q_rows ? q[token * q_rows + row] : row < 2 * q_rows ?
                    k[token * q_rows + row - q_rows] : v[token * v_rows + row - 2 * q_rows];
                if (!std::isfinite(current) || !std::isfinite(conv) || partitioned != conv) return 1;
                if (row % 127 == 0 || row == gdn_rows - 1) {
                    double sum = double(current) * taps.represented[row * 4 + 3];
                    for (int tap = 0; tap < 3; ++tap) sum += double(prior[tap]) * taps.represented[row * 4 + tap];
                    actual.push_back(conv);
                    expected.push_back(sum / (1. + std::exp(-sum)));
                }
                prior = {prior[1], prior[2], current};
                if (snapshot || token == tokens - 1) {
                    const int dest = (destination_slot + (snapshot ? token : 0)) * 3 * gdn_rows + row;
                    for (int tap = 0; tap < 3; ++tap)
                        expected_words[dest + tap * gdn_rows] = a16_bits(prior[tap], true);
                }
            }
        }
        failures += verify_reduction("TP2 W8 GDN convolution FP64", actual, expected, {.002, .001, .004});
        actual.clear();
        expected.clear();
        for (int token = 0; token < tokens; ++token) {
            for (int head = 0; head < value_heads; ++head) {
                const double first = static_cast<_Float16>(dot(carrier, a.represented, token, head));
                const double second = static_cast<_Float16>(dot(carrier, b.represented, token, head));
                actual.push_back(g[token * value_heads + head]);
                expected.push_back(-std::exp(double(alog.represented[head])) * std::log1p(std::exp(first + bias.represented[head])));
                actual.push_back(beta[token * value_heads + head]);
                expected.push_back(1. / (1. + std::exp(-second)));
            }
        }
        failures += verify_pointwise("TP2 W8 GDN controls FP64", actual, expected, {1e-6, 1e-6});
        failures += verify_exact("TP2 W8 GDN history alias and untouched slots",
            from_device<std::uint16_t>(state.data, state.numel()), expected_words);
    }
    for (const auto& buffer : output_storage) failures += buffer.verify_guards("TP2 W8 GDN outputs");
    return failures + instruction_storage.verify_guards("prepared GDN instruction") + state_storage.verify_guards("TP2 W8 GDN state") + scratch.verify_guards("TP2 W8 GDN scratch");
}
}  // namespace
#endif

int main() {
#ifndef NINFER_VOLTA_BUILD
    return 77;
#else
    if (ninfer::test::cuda_unavailable()) return 77;
    ninfer::DeviceContext device;
    if (device.sm() != 70) return 77;
    int failures = 0;
    for(int width:{7,8})failures+=check_head_batch(device.stream,width);
    for(bool index_queries:{true,false})failures+=check_qsa_batch(device.stream,index_queries);
    failures+=check_mtp_pair(device.stream);
    for (const auto layout : {ninfer::QuantLayout::VoltaW8RowK8, ninfer::QuantLayout::VoltaW8N8K16}) {
        failures += check_tp4_wide_output(layout,device.stream);
        failures += check_qsa_and_linear(layout, device.stream);
        failures += check_qsa_and_linear(layout, device.stream,7);
        failures += check_qsa_and_linear(layout, device.stream,8);
        const W8Bank qkv(gdn_rows, layout, 28), z(v_rows, layout, 29);
        for (bool snapshot : {true, false}) failures += check_gdn(qkv, z, snapshot, device.stream);
        if (layout == ninfer::QuantLayout::VoltaW8N8K16) {
            const W8Bank qkv4(2048, layout, 128), z4(1024, layout, 129);
            failures += check_gdn(qkv4,z4,false,device.stream,193);
            for (int tokens : {4,5,7,8}) {
                failures += check_qsa_and_linear(layout,device.stream,tokens,true);
                failures += check_gdn(qkv4, z4, true, device.stream, tokens);
                if(tokens>=7) failures += check_gdn(qkv, z, true, device.stream, tokens);
            }
        }
        if (layout == ninfer::QuantLayout::VoltaW8N8K16) {
            for (int tokens : {1, 4, 5, 6, 7, 8}) failures += check_gdn_norm_projection(z, tokens, device.stream);
        }
    }
    std::cout << (failures ? "FAIL" : "PASS") << " TP2 W8 projections, GDN controls and changed-input Graph state\n";
    return failures ? 1 : 0;
#endif
}
