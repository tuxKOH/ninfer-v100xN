#include "ninfer/ops/gdn_record_batch.h"
#include "ninfer/ops/gated_rmsnorm.h"
#include "ninfer/ops/gated_delta_net.h"

#include "ops/gdn_criteria.h"
#include "ops/gdn_ref.h"
#include "ops/op_tester.h"
#include "ops/a16_host.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kStateDim = 128;

struct Case {
    const char* name;
    int qk_heads;
    int value_heads;
    int tokens;
    bool normalize_qk;
    bool near_zero_qk = false;
};

void fill_uniform(std::vector<float>& values, std::mt19937& generator, float low, float high) {
    std::uniform_real_distribution<float> distribution(low, high);
    for (float& value : values) { value = distribution(generator); }
}

void normalize_rows(std::vector<float>& values, int width) {
    const std::size_t rows = values.size() / static_cast<std::size_t>(width);
    for (std::size_t row = 0; row < rows; ++row) {
        float* base  = values.data() + row * static_cast<std::size_t>(width);
        double sumsq = 0.0;
        for (int d = 0; d < width; ++d) {
            const double value = static_cast<double>(base[d]);
            sumsq += value * value;
        }
        const double inv = 1.0 / std::sqrt(sumsq);
        for (int d = 0; d < width; ++d) {
            base[d] = static_cast<float>(static_cast<double>(base[d]) * inv);
        }
    }
}

gdn_ref::Inputs make_inputs(const Case& test_case, std::uint32_t seed,bool fp16=false) {
    gdn_ref::Inputs in;
    in.head_dim    = kStateDim;
    in.qk_heads    = test_case.qk_heads;
    in.value_heads = test_case.value_heads;
    in.tokens      = test_case.tokens;

    const std::size_t qk_size =
        static_cast<std::size_t>(kStateDim * test_case.qk_heads * test_case.tokens);
    const std::size_t value_size =
        static_cast<std::size_t>(kStateDim * test_case.value_heads * test_case.tokens);
    const std::size_t state_size =
        static_cast<std::size_t>(kStateDim * kStateDim * test_case.value_heads);
    in.q.resize(qk_size);
    in.k.resize(qk_size);
    in.v.resize(value_size);
    in.g.resize(static_cast<std::size_t>(test_case.value_heads * test_case.tokens));
    in.beta.resize(static_cast<std::size_t>(test_case.value_heads * test_case.tokens));
    in.state.resize(state_size);

    std::mt19937 generator(seed);
    fill_uniform(in.q, generator, -1.0f, 1.0f);
    fill_uniform(in.k, generator, -1.0f, 1.0f);
    fill_uniform(in.v, generator, -0.5f, 0.5f);
    fill_uniform(in.g, generator, -0.10f, -0.005f);
    fill_uniform(in.beta, generator, 0.05f, 0.95f);
    fill_uniform(in.state, generator, -0.02f, 0.02f);

    if (test_case.near_zero_qk) {
        for (float& value : in.q) { value *= 1.0e-4f; }
        for (float& value : in.k) { value *= 1.0e-4f; }
    } else if (!test_case.normalize_qk) {
        // Raw-Q/K mode still receives a stable, entirely valid public input. This host-side
        // generation choice is not part of the oracle.
        normalize_rows(in.q, kStateDim);
        normalize_rows(in.k, kStateDim);
    }

    round_to_a16(in.q,fp16);
    round_to_a16(in.k,fp16);
    round_to_a16(in.v,fp16);
    return in;
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values,bool fp16=false) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = a16_bits(values[i],fp16); }
    return bits;
}

std::vector<double> doubles(const std::vector<float>& values) {
    return std::vector<double>(values.begin(), values.end());
}

template <typename T>
int verify_exact(const std::string& label, const std::vector<T>& got,
                 const std::vector<T>& expected) {
    return ninfer::test::verify_exact(label.c_str(), got, expected);
}

int verify_recurrence(const std::string& label, const std::vector<double>& got,
                      const std::vector<double>& expected, const ReductionCriterion& criterion) {
    return verify_reduction(label.c_str(), got, expected, criterion);
}

std::vector<double> read_f32(const void* device, std::size_t count) {
    return doubles(from_device<float>(device, count));
}

int verify_common_inputs_unchanged(const std::string& label, const gdn_ref::Inputs& in,
                                   const DeviceBuffer& q, const DeviceBuffer& k,
                                   const DeviceBuffer& v, const DeviceBuffer& g,
                                   const DeviceBuffer& beta,bool fp16=false) {
    int failures = 0;
    failures += verify_exact(label + " q unchanged", from_device<std::uint16_t>(q, in.q.size()),
                             bf16_bits(in.q,fp16));
    failures += verify_exact(label + " k unchanged", from_device<std::uint16_t>(k, in.k.size()),
                             bf16_bits(in.k,fp16));
    failures += verify_exact(label + " v unchanged", from_device<std::uint16_t>(v, in.v.size()),
                             bf16_bits(in.v,fp16));
    failures += verify_exact(label + " g unchanged", from_device<float>(g, in.g.size()), in.g);
    failures +=
        verify_exact(label + " beta unchanged", from_device<float>(beta, in.beta.size()), in.beta);
    return failures;
}

struct DeviceInputs {
    explicit DeviceInputs(const gdn_ref::Inputs& in,bool fp16=false)
        : q(to_device_a16(in.q,fp16)), k(to_device_a16(in.k,fp16)), v(to_device_a16(in.v,fp16)),
          g(to_device_f32(in.g)), beta(to_device_f32(in.beta)) {}

    DeviceBuffer q;
    DeviceBuffer k;
    DeviceBuffer v;
    DeviceBuffer g;
    DeviceBuffer beta;
};

int inplace_case(const Case& test_case, std::uint32_t seed,bool fp16=false) {
    const auto activation=fp16?DType::FP16:DType::BF16;
    const gdn_ref::Inputs in = make_inputs(test_case,seed,fp16);
    const float scale        = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    const gdn_ref::Result ref =
        gdn_ref::evaluate(in, static_cast<double>(scale), test_case.normalize_qk);
    DeviceInputs device(in,fp16);
    GuardedDeviceBuffer state(in.state.size() * sizeof(float));
    GuardedDeviceBuffer out(in.v.size() * sizeof(std::uint16_t));
    state.copy_from_host(in.state.data(), state.bytes());
    out.fill(0xff);

    Tensor q(device.q.p,activation, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor k(device.k.p,activation, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor v(device.v.p,activation, {kStateDim, test_case.value_heads, test_case.tokens});
    Tensor g(device.g.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor beta(device.beta.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor state_tensor(state.data(), DType::FP32, {kStateDim, kStateDim, test_case.value_heads});
    Tensor out_tensor(out.data(),activation,
                      {kStateDim, test_case.value_heads, test_case.tokens});
    const std::size_t workspace_bytes = ops::gated_delta_net_workspace_capacity_bytes(
        test_case.qk_heads, test_case.value_heads, test_case.normalize_qk, test_case.tokens,
        test_case.tokens);
    WorkspaceArena workspace(std::max<std::size_t>(workspace_bytes, 256));

    ops::gated_delta_net(q, k, v, g, beta, scale, test_case.normalize_qk, workspace, state_tensor,
                         out_tensor, nullptr);
    cuda_synchronize();

    const std::string label = std::string(test_case.name) + " inplace";
    int failures            = 0;
    failures += verify_recurrence(label + " out", from_device_a16(out.data(),in.v.size(),fp16),
                                  ref.out, gated_delta_net_output_bf16_criterion());
    failures += verify_recurrence(label + " state", read_f32(state.data(), in.state.size()),
                                  ref.final_state, gated_delta_net_state_fp32_criterion());
    failures += state.verify_guards((label + " state").c_str());
    failures += out.verify_guards((label + " out").c_str());
    failures += verify_common_inputs_unchanged(label, in, device.q, device.k, device.v, device.g,
                                               device.beta,fp16);
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

int distinct_state_case(const Case& test_case, std::uint32_t seed,bool fp16=false,int state_offset=0) {
    const auto activation=fp16?DType::FP16:DType::BF16;
    const gdn_ref::Inputs in = make_inputs(test_case,seed,fp16);
    const float scale        = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    const gdn_ref::Result ref =
        gdn_ref::evaluate(in, static_cast<double>(scale), test_case.normalize_qk);
    DeviceInputs device(in,fp16);
    const auto state_bytes=(in.state.size()+state_offset)*sizeof(float);
    GuardedDeviceBuffer state_in(state_bytes),state_out(state_bytes);
    auto* source=static_cast<float*>(state_in.data())+state_offset;
    auto* destination=static_cast<float*>(state_out.data())+state_offset;
    std::vector<float> source_image(state_offset,17.F);
    source_image.insert(source_image.end(),in.state.begin(),in.state.end());
    GuardedDeviceBuffer out(in.v.size() * sizeof(std::uint16_t));
    state_in.copy_from_host(source_image.data(), state_in.bytes());
    state_out.fill(0xff);
    out.fill(0xff);

    Tensor q(device.q.p,activation, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor k(device.k.p,activation, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor v(device.v.p,activation, {kStateDim, test_case.value_heads, test_case.tokens});
    Tensor g(device.g.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor beta(device.beta.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor state_in_tensor(source, DType::FP32,
                           {kStateDim, kStateDim, test_case.value_heads});
    Tensor state_out_tensor(destination, DType::FP32,
                            {kStateDim, kStateDim, test_case.value_heads});
    Tensor out_tensor(out.data(),activation,
                      {kStateDim, test_case.value_heads, test_case.tokens});
    const std::size_t workspace_bytes = ops::gated_delta_net_workspace_capacity_bytes(
        test_case.qk_heads, test_case.value_heads, test_case.normalize_qk, test_case.tokens,
        test_case.tokens);
    WorkspaceArena workspace(std::max<std::size_t>(workspace_bytes, 256));

    ops::gated_delta_net(q, k, v, g, beta, scale, test_case.normalize_qk, workspace,
                         state_in_tensor, state_out_tensor, out_tensor, nullptr);
    cuda_synchronize();

    const std::string label = std::string(test_case.name) + " distinct-state";
    int failures            = 0;
    failures += verify_recurrence(label + " out", from_device_a16(out.data(),in.v.size(),fp16),
                                  ref.out, gated_delta_net_output_bf16_criterion());
    failures += verify_recurrence(label + " state", read_f32(destination, in.state.size()),
                                  ref.final_state, gated_delta_net_state_fp32_criterion());
    failures += verify_exact(label + " state-in unchanged",
                             from_device<float>(state_in.data(), source_image.size()), source_image);
    if(state_offset)failures+=verify_exact(label+" state-out alignment prefix unchanged",
        from_device<std::uint32_t>(state_out.data(),state_offset),std::vector<std::uint32_t>(state_offset,0xffffffffU));
    failures += state_in.verify_guards((label + " state-in").c_str());
    failures += state_out.verify_guards((label + " state-out").c_str());
    failures += out.verify_guards((label + " out").c_str());
    failures += verify_common_inputs_unchanged(label, in, device.q, device.k, device.v, device.g,
                                               device.beta,fp16);
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

int snapshot_case(const Case& test_case, int slots, int initial_slot, int snapshot_base_slot,
                  std::uint32_t seed,bool fp16=false,int state_offset=0,int qk_offset=0) {
    const auto activation=fp16?DType::FP16:DType::BF16;
    const gdn_ref::Inputs in = make_inputs(test_case,seed,fp16);
    const float scale        = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    const gdn_ref::Result ref =
        gdn_ref::evaluate(in, static_cast<double>(scale), test_case.normalize_qk, true);
    const std::size_t state_size = in.state.size();
    std::vector<float> initial_states(state_size * static_cast<std::size_t>(slots), 17.0f);
    std::copy(in.state.begin(), in.state.end(),
              initial_states.begin() + static_cast<std::size_t>(initial_slot) * state_size);

    DeviceInputs device(in,fp16);
    GuardedDeviceBuffer q_image((in.q.size()+qk_offset)*sizeof(std::uint16_t));
    GuardedDeviceBuffer k_image((in.k.size()+qk_offset)*sizeof(std::uint16_t));
    std::array<std::vector<std::uint16_t>,2> represented_qk;
    if(qk_offset){
        represented_qk[0]=std::vector<std::uint16_t>(qk_offset,0x3555U);
        represented_qk[1]=represented_qk[0];
        const auto q_words=bf16_bits(in.q,fp16),k_words=bf16_bits(in.k,fp16);
        represented_qk[0].insert(represented_qk[0].end(),q_words.begin(),q_words.end());
        represented_qk[1].insert(represented_qk[1].end(),k_words.begin(),k_words.end());
        q_image.copy_from_host(represented_qk[0].data(),q_image.bytes());
        k_image.copy_from_host(represented_qk[1].data(),k_image.bytes());
    }
    std::vector<float> state_image(state_offset,17.F);
    state_image.insert(state_image.end(),initial_states.begin(),initial_states.end());
    GuardedDeviceBuffer states(state_image.size()*sizeof(float));
    auto* state_data=static_cast<float*>(states.data())+state_offset;
    GuardedDeviceBuffer out(in.v.size() * sizeof(std::uint16_t));
    states.copy_from_host(state_image.data(), states.bytes());
    out.fill(0xff);
    DeviceBuffer device_initial_slot       = to_device_i32({initial_slot});
    DeviceBuffer device_snapshot_base_slot = to_device_i32({snapshot_base_slot});

    Tensor q(qk_offset?static_cast<std::uint16_t*>(q_image.data())+qk_offset:device.q.p,activation, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor k(qk_offset?static_cast<std::uint16_t*>(k_image.data())+qk_offset:device.k.p,activation, {kStateDim, test_case.qk_heads, test_case.tokens});
    Tensor v(device.v.p,activation, {kStateDim, test_case.value_heads, test_case.tokens});
    Tensor g(device.g.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor beta(device.beta.p, DType::FP32, {test_case.value_heads, test_case.tokens});
    Tensor states_tensor(state_data, DType::FP32,
                         {kStateDim, kStateDim, test_case.value_heads, slots});
    Tensor initial_slot_tensor(device_initial_slot.p, DType::I32, {1});
    Tensor snapshot_base_slot_tensor(device_snapshot_base_slot.p, DType::I32, {1});
    Tensor out_tensor(out.data(),activation,
                      {kStateDim, test_case.value_heads, test_case.tokens});
    ops::gated_delta_net_snapshot(q, k, v, g, beta, scale, test_case.normalize_qk, states_tensor,
                                  Tensor{}, initial_slot_tensor, snapshot_base_slot_tensor,
                                  out_tensor, nullptr);
    cuda_synchronize();

    const std::string label             = std::string(test_case.name) + " snapshot";
    const std::vector<float> got_states = from_device<float>(state_data, initial_states.size());
    const auto got_updated_begin =
        got_states.begin() + static_cast<std::size_t>(snapshot_base_slot) * state_size;
    const auto got_updated_end =
        got_updated_begin + static_cast<std::size_t>(test_case.tokens) * state_size;
    int failures = 0;
    failures += verify_recurrence(label + " out", from_device_a16(out.data(),in.v.size(),fp16),
                                  ref.out, gated_delta_net_output_bf16_criterion());
    failures += verify_recurrence(label + " updated state slots",
                                  doubles(std::vector<float>(got_updated_begin, got_updated_end)),
                                  ref.snapshots, gated_delta_net_state_fp32_criterion());
    const auto initial_updated_begin =
        initial_states.begin() + static_cast<std::size_t>(snapshot_base_slot) * state_size;
    const auto initial_updated_end =
        initial_updated_begin + static_cast<std::size_t>(test_case.tokens) * state_size;
    failures += verify_exact(label + " slots before destination unchanged",
                             std::vector<float>(got_states.begin(), got_updated_begin),
                             std::vector<float>(initial_states.begin(), initial_updated_begin));
    failures += verify_exact(label + " slots after destination unchanged",
                             std::vector<float>(got_updated_end, got_states.end()),
                             std::vector<float>(initial_updated_end, initial_states.end()));
    failures +=
        verify_exact(label + " initial-slot scalar unchanged",
                     from_device_i32(device_initial_slot, 1), std::vector<int>{initial_slot});
    failures += verify_exact(label + " snapshot-base scalar unchanged",
                             from_device_i32(device_snapshot_base_slot, 1),
                             std::vector<int>{snapshot_base_slot});
    if (fp16 && (test_case.value_heads == 8 || test_case.value_heads == 16) &&
        test_case.qk_heads * 2 == test_case.value_heads &&
        test_case.tokens >= ops::kGdnShortReplayMinTokens &&
        test_case.tokens <= ops::kGdnShortReplayCapacity && test_case.normalize_qk &&
        state_offset == 0 && qk_offset == 0) {
        const auto expected_output = from_device<std::uint16_t>(out.data(), in.v.size());
        const int record_capacity=test_case.tokens<=5?5:ops::kGdnShortReplayCapacity;
        GuardedDeviceBuffer records(ops::kGdnShortReplayRowWords * test_case.value_heads *
                                    record_capacity * sizeof(float));
        records.fill(0x5a);
        Tensor record(records.data(), DType::FP32,
                      {ops::kGdnShortReplayRowWords, test_case.value_heads, record_capacity});
        const auto state_table = to_device(std::vector<std::int64_t>{reinterpret_cast<std::int64_t>(state_data)});
        const Tensor table(state_table.p, DType::I64, {1});
        states.copy_from_host(initial_states.data(), states.bytes());
        out.fill(0xff);
        ops::gated_delta_net_record_short_fp16(q, k, v, g, beta, scale, states_tensor,
                                             initial_slot_tensor, record, out_tensor, nullptr);
        cuda_synchronize();
        failures += verify_recurrence(label + " record output", from_device_a16(out.data(), in.v.size(), true),
                                      ref.out, gated_delta_net_output_bf16_criterion());
        failures += verify_exact(label + " record output words",
                                 from_device<std::uint16_t>(out.data(), in.v.size()), expected_output);
        failures += verify_exact(label + " recording leaves all state slots intact",
                                 from_device<float>(state_data, initial_states.size()), initial_states);
        const auto factors=from_device<float>(records.data(),
            ops::kGdnShortReplayRowWords*test_case.value_heads*record_capacity);
        if(test_case.tokens==8 && test_case.value_heads==8 && slots>=17){
            auto gains=to_device(std::vector<std::uint16_t>(128,0x3f80));
            Tensor gain(gains.p,DType::BF16,{128});
            auto ids=to_device_i32({0,1,2,3,4,5,6,7});
            GuardedDeviceBuffer rec(8*records.bytes()),raw(8*out.bytes()),norm(8*out.bytes());
            rec.fill(0x5a);
            ops::GdnRecordBatch lanes;
            for(int i=0;i<8;++i){
                lanes[i]={q,k,v,g,beta,states_tensor,
                    Tensor(static_cast<int*>(ids.p)+i,DType::I32,{1}),
                    Tensor(static_cast<float*>(rec.data())+i*factors.size(),DType::FP32,{ops::kGdnShortReplayRowWords,8,8}),
                    Tensor(static_cast<std::uint16_t*>(raw.data())+i*in.v.size(),DType::FP16,{128,8,8}),v,
                    Tensor(static_cast<std::uint16_t*>(norm.data())+i*in.v.size(),DType::FP16,{128,8,8})};
            }
            ops::gdn_record_norm_batch(lanes,scale,gain,1.e-6F,nullptr);
            GuardedDeviceBuffer reference_record(records.bytes()),reference_raw(out.bytes()),reference_norm(out.bytes());
            Tensor ref_record(reference_record.data(),DType::FP32,{ops::kGdnShortReplayRowWords,8,8});
            Tensor ref_raw(reference_raw.data(),DType::FP16,{128,8,8}),ref_norm(reference_norm.data(),DType::FP16,{128,8,8});
            for(const auto& lane:lanes){
                reference_record.fill(0x5a);
                ops::gated_delta_net_record_short_fp16(q,k,v,g,beta,scale,states_tensor,lane.initial,ref_record,ref_raw,nullptr);
                ops::gated_rmsnorm(ref_raw,gain,v,1.e-6F,ops::GatedNormActivation::Sigmoid,ref_norm,nullptr);
                cuda_synchronize();
                failures+=verify_exact("C8 records",from_device<float>(lane.record.data,factors.size()),from_device<float>(ref_record.data,factors.size()));
                failures+=verify_exact("C8 readout",from_device<std::uint16_t>(lane.out.data,in.v.size()),from_device<std::uint16_t>(ref_raw.data,in.v.size()));
                failures+=verify_exact("C8 norm",from_device<std::uint16_t>(lane.norm.data,in.v.size()),from_device<std::uint16_t>(ref_norm.data,in.v.size()));
            }
            failures+=rec.verify_guards("C8 records")+raw.verify_guards("C8 readout")+norm.verify_guards("C8 norm");
            // Capture once, then change both the destination banks and accepted
            // prefix per lane. Compare every slot, including untouched guards.
            constexpr int layers=2;
            GuardedDeviceBuffer banks(8*layers*states.bytes());
            std::vector<std::int64_t> pointers;
            for(int i=0;i<8*layers;++i)
                pointers.push_back(reinterpret_cast<std::int64_t>(static_cast<float*>(banks.data())+i*initial_states.size()));
            auto tables=to_device(pointers);
            auto bases=to_device_i32({1,9,1,9,1,9,1,9});
            auto counts=to_device_i32({1,2,3,4,5,6,7,8});
            ops::GdnCommitBatch commits;
            for(int i=0;i<8;++i){
                commits[i]={Tensor(static_cast<std::int64_t*>(tables.p)+i*layers,DType::I64,{layers}),
                    Tensor(static_cast<float*>(rec.data())+(i%4)*layers*factors.size(),DType::FP32,
                        {ops::kGdnShortReplayRowWords,8,8,layers}),
                    lanes[i].initial,Tensor(static_cast<int*>(bases.p)+i,DType::I32,{1})};
            }
            cudaStream_t stream;
            cudaGraph_t graph;
            cudaGraphExec_t executable;
            cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"C8 replay stream");
            cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"C8 replay capture");
            ops::gdn_commit_batch(commits,Tensor(counts.p,DType::I32,{8}),stream);
            cuda_check(cudaStreamEndCapture(stream,&graph),"C8 replay end");
            cuda_check(cudaGraphInstantiate(&executable,graph,0),"C8 replay instantiate");
            for(int change=0;change<2;++change){
                std::array<int,8> accepted,base;
                for(int i=0;i<8;++i){
                    accepted[i]=change?8-i:i+1;
                    base[i]=(i+change)%2?9:1;
                    for(int layer=0;layer<layers;++layer){
                        auto image=initial_states;
                        std::fill_n(image.begin()+i*state_size,state_size,0.0625F*(1+i*layers+layer));
                        banks.copy_from_host(image.data(),states.bytes(),(i*layers+layer)*states.bytes());
                    }
                }
                cuda_check(cudaMemcpy(counts.p,accepted.data(),sizeof(accepted),cudaMemcpyHostToDevice),"C8 counts");
                cuda_check(cudaMemcpy(bases.p,base.data(),sizeof(base),cudaMemcpyHostToDevice),"C8 bases");
                cuda_check(cudaDeviceSynchronize(),"C8 inputs");
                cuda_check(cudaGraphLaunch(executable,stream),"C8 replay launch");
                cuda_check(cudaStreamSynchronize(stream),"C8 replay sync");
                for(int i=0;i<8;++i)for(int layer=0;layer<layers;++layer){
                    auto expected=initial_states;
                    const float initial=0.0625F*(1+i*layers+layer);
                    std::fill_n(expected.begin()+i*state_size,state_size,initial);
                    auto values=from_device<float>(static_cast<float*>(commits[i].records.data)+layer*factors.size(),factors.size());
                    const auto destination=(base[i]+accepted[i]-1)*state_size;
                    for(int h=0;h<8;++h)for(int row=0;row<128;++row)for(int col=0;col<128;++col){
                        float x=initial;
                        for(int t=0;t<accepted[i];++t){
                            const auto* f=values.data()+(t*8+h)*ops::kGdnShortReplayRowWords;
                            x=std::fma(f[128+row],f[col],x*f[256]);
                        }
                        expected[destination+(h*128+row)*128+col]=x;
                    }
                    failures+=verify_exact("C8 independent state banks",
                        from_device<float>(static_cast<float*>(banks.data())+(i*layers+layer)*initial_states.size(),
                            initial_states.size()),expected);
                }
            }
            cuda_check(cudaGraphExecDestroy(executable),"C8 replay destroy executable");
            cuda_check(cudaGraphDestroy(graph),"C8 replay destroy graph");
            cuda_check(cudaStreamDestroy(stream),"C8 replay destroy stream");
            failures+=banks.verify_guards("C8 replay banks");
        }
        std::vector<double> recorded_keys,expected_keys,recorded_deltas,expected_deltas,recorded_decays,expected_decays;
        for(int token=0;token<test_case.tokens;++token)for(int head=0;head<test_case.value_heads;++head){
            const auto at=(token*test_case.value_heads+head)*ops::kGdnShortReplayRowWords;
            const auto key=(token*test_case.qk_heads+head/2)*kStateDim;
            const auto value=(token*test_case.value_heads+head)*kStateDim;
            for(int c=0;c<kStateDim;++c){
                recorded_keys.push_back(factors[at+c]);expected_keys.push_back(ref.normalized_keys[key+c]);
                recorded_deltas.push_back(factors[at+kStateDim+c]);expected_deltas.push_back(ref.deltas[value+c]);
            }
            recorded_decays.push_back(factors[at+2*kStateDim]);
            expected_decays.push_back(ref.decays[token*test_case.value_heads+head]);
        }
        failures+=verify_recurrence(label+" recorded normalized keys FP64",recorded_keys,expected_keys,
            gated_delta_net_state_fp32_criterion());
        failures+=verify_recurrence(label+" recorded deltas FP64",recorded_deltas,expected_deltas,
            gated_delta_net_state_fp32_criterion());
        failures+=verify_recurrence(label+" recorded decays FP64",recorded_decays,expected_decays,
            gated_delta_net_state_fp32_criterion());
        GuardedDeviceBuffer second_states(initial_states.size()*sizeof(float));
        GuardedDeviceBuffer layered_records(records.bytes()*2);
        const auto state_tables=to_device(std::vector<std::int64_t>{reinterpret_cast<std::int64_t>(state_data),
            reinterpret_cast<std::int64_t>(second_states.data())});
        const Tensor tables(state_tables.p,DType::I64,{2});
        const Tensor records_two(layered_records.data(),DType::FP32,
            {ops::kGdnShortReplayRowWords,test_case.value_heads,record_capacity,2});
        cuda_check(cudaMemcpy(layered_records.data(),records.data(),records.bytes(),cudaMemcpyDeviceToDevice),"record layer0");
        cuda_check(cudaMemcpy(static_cast<std::byte*>(layered_records.data())+records.bytes(),records.data(),records.bytes(),cudaMemcpyDeviceToDevice),"record layer1");
        for (int accepted = 0; accepted <= test_case.tokens; ++accepted) {
            second_states.copy_from_host(initial_states.data(),second_states.bytes());
            ops::gated_delta_net_commit_short_fp16(tables, records_two, initial_slot_tensor,
                                                  snapshot_base_slot_tensor, test_case.tokens, accepted, nullptr);
            cuda_synchronize();
            auto expected_states = initial_states;
            if (accepted > 0) {
                const auto offset = static_cast<std::size_t>(snapshot_base_slot + accepted - 1) * state_size;
                std::copy_n(got_states.begin() + offset, state_size, expected_states.begin() + offset);
            }
            failures += verify_exact(label + " replay accepted=" + std::to_string(accepted),
                                     from_device<float>(state_data, expected_states.size()), expected_states);
            failures += verify_exact(label + " second-layer stride accepted=" + std::to_string(accepted),
                                     from_device<float>(second_states.data(),expected_states.size()),expected_states);
            if(accepted>0){
                const auto offset=static_cast<std::size_t>(snapshot_base_slot+accepted-1)*state_size;
                failures+=verify_recurrence(label+" replay FP64 accepted="+std::to_string(accepted),
                    read_f32(static_cast<float*>(state_data)+offset,state_size),
                    std::vector<double>(ref.snapshots.begin()+(accepted-1)*state_size,
                        ref.snapshots.begin()+accepted*state_size),gated_delta_net_state_fp32_criterion());
            }
            states.copy_from_host(initial_states.data(), states.bytes());
        }
        failures+=second_states.verify_guards(label+" second-layer replay state");
        failures+=layered_records.verify_guards(label+" layered replay records");
        if (test_case.tokens < record_capacity) {
            const auto row_words = ops::kGdnShortReplayRowWords * test_case.value_heads;
            const auto* tail = static_cast<const std::uint32_t*>(record.data) + test_case.tokens * row_words;
            failures += verify_exact(label + " inactive record words",
                                     from_device<std::uint32_t>(tail, row_words),
                                     std::vector<std::uint32_t>(row_words, 0x5a5a5a5aU));
            bool rejected = false;
            try {
                ops::gated_delta_net_commit_short_fp16(table, record, initial_slot_tensor,
                    snapshot_base_slot_tensor, test_case.tokens, test_case.tokens + 1, nullptr);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected) ++failures;
        }
        if(test_case.value_heads==8 && test_case.tokens>=6){
            cudaStream_t replay_stream;
            cuda_check(cudaStreamCreateWithFlags(&replay_stream,cudaStreamNonBlocking),"record/fold stream");
            for(int accepted=0;accepted<=test_case.tokens;++accepted){
                cuda_check(cudaStreamBeginCapture(replay_stream,cudaStreamCaptureModeThreadLocal),"record/fold capture");
                ops::gated_delta_net_record_short_fp16(q,k,v,g,beta,scale,states_tensor,
                    initial_slot_tensor,record,out_tensor,replay_stream);
                ops::gated_delta_net_commit_short_fp16(table,record,initial_slot_tensor,
                    snapshot_base_slot_tensor,test_case.tokens,accepted,replay_stream);
                cudaGraph_t graph;cudaGraphExec_t executable;
                cuda_check(cudaStreamEndCapture(replay_stream,&graph),"record/fold end capture");
                cuda_check(cudaGraphInstantiate(&executable,graph,0),"record/fold instantiate");
                for(int change=0;change<2;++change){
                    auto changed=in;auto image=initial_states;
                    if(change){
                        for(auto& value:changed.q)value=-value;
                        for(auto& value:changed.v)value=-value;
                        for(auto& value:changed.state)value=-value;
                    }
                    std::copy(changed.state.begin(),changed.state.end(),image.begin()+initial_slot*state_size);
                    const auto queries=bf16_bits(changed.q,true),values=bf16_bits(changed.v,true);
                    device.q.copy_from_host(queries.data(),queries.size()*2);
                    device.v.copy_from_host(values.data(),values.size()*2);
                    states.copy_from_host(image.data(),states.bytes());out.fill(0xff);
                    ops::gated_delta_net_snapshot(q,k,v,g,beta,scale,true,states_tensor,{},initial_slot_tensor,
                        snapshot_base_slot_tensor,out_tensor,nullptr);
                    cuda_synchronize();
                    const auto snapshot_output=from_device<std::uint16_t>(out.data(),in.v.size());
                    const auto snapshot_state=from_device<float>(state_data,image.size());
                    auto expected=image;
                    if(accepted>0){
                        const auto at=static_cast<std::size_t>(snapshot_base_slot+accepted-1)*state_size;
                        std::copy_n(snapshot_state.begin()+at,state_size,expected.begin()+at);
                    }
                    states.copy_from_host(image.data(),states.bytes());out.fill(0xff);records.fill(0x5a);
                    cuda_synchronize();
                    cuda_check(cudaGraphLaunch(executable,replay_stream),"record/fold changed replay");
                    cuda_synchronize(replay_stream);
                    failures+=verify_exact(label+" changed Graph record/fold output",from_device<std::uint16_t>(out.data(),in.v.size()),snapshot_output);
                    failures+=verify_exact(label+" changed Graph committed/all untouched slots",from_device<float>(state_data,image.size()),expected);
                    if(accepted>0){
                        const auto at=static_cast<std::size_t>(snapshot_base_slot+accepted-1)*state_size;
                        const auto mathematical=gdn_ref::evaluate(changed,static_cast<double>(scale),true,true);
                        failures+=verify_recurrence(label+" changed Graph record/fold FP64",
                            read_f32(static_cast<float*>(state_data)+at,state_size),
                            std::vector<double>(mathematical.snapshots.begin()+(accepted-1)*state_size,
                                mathematical.snapshots.begin()+accepted*state_size),gated_delta_net_state_fp32_criterion());
                    }
                    failures+=records.verify_guards(label+" changed Graph records");
                    failures+=states.verify_guards(label+" changed Graph folded state");
                }
                cuda_check(cudaGraphExecDestroy(executable),"record/fold destroy executable");
                cuda_check(cudaGraphDestroy(graph),"record/fold destroy graph");
            }
            cuda_check(cudaStreamDestroy(replay_stream),"record/fold destroy stream");
            const auto queries=bf16_bits(in.q,true),values=bf16_bits(in.v,true);
            device.q.copy_from_host(queries.data(),queries.size()*2);
            device.v.copy_from_host(values.data(),values.size()*2);
            states.copy_from_host(initial_states.data(),states.bytes());
            ops::gated_delta_net_snapshot(q,k,v,g,beta,scale,true,states_tensor,{},initial_slot_tensor,
                snapshot_base_slot_tensor,out_tensor,nullptr);
            cuda_synchronize();
        }
        failures += records.verify_guards((label + " records").c_str());
    }
    if(state_offset)failures+=verify_exact(label+" alignment prefix unchanged",
        from_device<float>(states.data(),state_offset),std::vector<float>(state_offset,17.F));
    if(qk_offset){
        failures+=verify_exact(label+" unaligned Q unchanged",
            from_device<std::uint16_t>(q_image.data(),represented_qk[0].size()),represented_qk[0]);
        failures+=verify_exact(label+" unaligned K unchanged",
            from_device<std::uint16_t>(k_image.data(),represented_qk[1].size()),represented_qk[1]);
        failures+=q_image.verify_guards((label+" Q").c_str());
        failures+=k_image.verify_guards((label+" K").c_str());
    }
    failures += states.verify_guards((label + " states").c_str());
    failures += out.verify_guards((label + " out").c_str());
    if(fp16 && test_case.qk_heads==4 && test_case.value_heads==8 &&
       test_case.tokens>=7 && test_case.tokens<=8 && state_offset==0 && qk_offset==0){
        const auto eager_output=from_device<std::uint16_t>(out.data(),in.v.size());
        cudaStream_t stream;cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"GDN verifier8 stream");
        cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"GDN verifier8 capture");
        ops::gated_delta_net_snapshot(q,k,v,g,beta,scale,test_case.normalize_qk,states_tensor,
            Tensor{},initial_slot_tensor,snapshot_base_slot_tensor,out_tensor,stream);
        cudaGraph_t graph;cudaGraphExec_t executable;
        cuda_check(cudaStreamEndCapture(stream,&graph),"GDN verifier8 capture end");
        cuda_check(cudaGraphInstantiate(&executable,graph,0),"GDN verifier8 instantiate");
        for(int replay=0;replay<2;++replay){
            auto changed=in;auto image=initial_states;
            if(replay){
                for(auto& x:changed.q)x=-x;
                for(auto& x:changed.v)x=-x;
                for(auto& x:changed.state)x=-x;
                std::copy(changed.state.begin(),changed.state.end(),image.begin()+initial_slot*state_size);
                const auto query=bf16_bits(changed.q,true),values=bf16_bits(changed.v,true);
                device.q.copy_from_host(query.data(),query.size()*2);
                device.v.copy_from_host(values.data(),values.size()*2);
            }
            states.copy_from_host(image.data(),states.bytes());out.fill(0xff);
            cuda_synchronize();
            cuda_check(cudaGraphLaunch(executable,stream),"GDN verifier8 changed replay");
            cuda_synchronize(stream);
            const auto actual_states=from_device<float>(state_data,initial_states.size());
            const auto reference=gdn_ref::evaluate(changed,static_cast<double>(scale),test_case.normalize_qk,true);
            failures+=verify_recurrence(label+" Graph output",from_device_a16(out.data(),in.v.size(),true),
                reference.out,gated_delta_net_output_bf16_criterion());
            failures+=verify_recurrence(label+" Graph all snapshot states",
                doubles(std::vector<float>(actual_states.begin()+snapshot_base_slot*state_size,
                    actual_states.begin()+(snapshot_base_slot+test_case.tokens)*state_size)),
                reference.snapshots,gated_delta_net_state_fp32_criterion());
            if(!replay){
                failures+=verify_exact(label+" eager/Graph output",from_device<std::uint16_t>(out.data(),in.v.size()),eager_output);
                failures+=verify_exact(label+" eager/Graph all state",actual_states,got_states);
            }
            failures+=verify_exact(label+" Graph untouched slots before",std::vector<float>(actual_states.begin(),
                actual_states.begin()+snapshot_base_slot*state_size),std::vector<float>(image.begin(),image.begin()+snapshot_base_slot*state_size));
            failures+=verify_exact(label+" Graph untouched slots after",std::vector<float>(actual_states.begin()+
                (snapshot_base_slot+test_case.tokens)*state_size,actual_states.end()),std::vector<float>(image.begin()+
                (snapshot_base_slot+test_case.tokens)*state_size,image.end()));
            failures+=states.verify_guards((label+" Graph state").c_str());
            failures+=out.verify_guards((label+" Graph out").c_str());
        }
        cuda_check(cudaGraphExecDestroy(executable),"GDN verifier8 executable destroy");
        cuda_check(cudaGraphDestroy(graph),"GDN verifier8 graph destroy");
        cuda_check(cudaStreamDestroy(stream),"GDN verifier8 stream destroy");
        const auto query=bf16_bits(in.q,true),values=bf16_bits(in.v,true);
        device.q.copy_from_host(query.data(),query.size()*2);device.v.copy_from_host(values.data(),values.size()*2);
    }
    failures += verify_common_inputs_unchanged(label, in, device.q, device.k, device.v, device.g,
                                               device.beta,fp16);
    return failures;
}

int batched_snapshot_case(const Case& test_case, const std::vector<int>& initial_slots,
                          const std::vector<int>& snapshot_bases,
                          const std::vector<int>& valid_columns, int slots, std::uint32_t seed) {
    const int batch   = static_cast<int>(initial_slots.size());
    const int width   = test_case.tokens;
    const bool masked = !valid_columns.empty();
    const float scale = 1.0f / std::sqrt(static_cast<float>(kStateDim));
    const std::size_t qk_row_size =
        static_cast<std::size_t>(kStateDim * test_case.qk_heads * width);
    const std::size_t value_row_size =
        static_cast<std::size_t>(kStateDim * test_case.value_heads * width);
    const std::size_t gate_row_size = static_cast<std::size_t>(test_case.value_heads * width);
    const std::size_t state_size =
        static_cast<std::size_t>(kStateDim * kStateDim * test_case.value_heads);

    gdn_ref::Inputs aggregate;
    aggregate.head_dim    = kStateDim;
    aggregate.qk_heads    = test_case.qk_heads;
    aggregate.value_heads = test_case.value_heads;
    aggregate.tokens      = static_cast<std::int64_t>(width) * batch;
    aggregate.q.reserve(qk_row_size * static_cast<std::size_t>(batch));
    aggregate.k.reserve(qk_row_size * static_cast<std::size_t>(batch));
    aggregate.v.reserve(value_row_size * static_cast<std::size_t>(batch));
    aggregate.g.reserve(gate_row_size * static_cast<std::size_t>(batch));
    aggregate.beta.reserve(gate_row_size * static_cast<std::size_t>(batch));

    std::vector<gdn_ref::Inputs> rows;
    rows.reserve(static_cast<std::size_t>(batch));
    std::vector<float> initial_states(state_size * static_cast<std::size_t>(slots), 0.125f);
    for (int row = 0; row < batch; ++row) {
        gdn_ref::Inputs input =
            make_inputs(test_case, seed + static_cast<std::uint32_t>(row) * 97U);
        aggregate.q.insert(aggregate.q.end(), input.q.begin(), input.q.end());
        aggregate.k.insert(aggregate.k.end(), input.k.begin(), input.k.end());
        aggregate.v.insert(aggregate.v.end(), input.v.begin(), input.v.end());
        aggregate.g.insert(aggregate.g.end(), input.g.begin(), input.g.end());
        aggregate.beta.insert(aggregate.beta.end(), input.beta.begin(), input.beta.end());
        std::copy(input.state.begin(), input.state.end(),
                  initial_states.begin() +
                      static_cast<std::size_t>(initial_slots[static_cast<std::size_t>(row)]) *
                          state_size);
        rows.push_back(std::move(input));
    }

    std::vector<gdn_ref::Result> references;
    references.reserve(static_cast<std::size_t>(batch));
    std::vector<double> expected_output(value_row_size * static_cast<std::size_t>(batch), 0.0);
    std::vector<bool> written_slots(static_cast<std::size_t>(slots), false);
    for (int row = 0; row < batch; ++row) {
        const int valid = masked ? valid_columns[static_cast<std::size_t>(row)] : width;
        gdn_ref::Inputs oracle_input = rows[static_cast<std::size_t>(row)];
        oracle_input.tokens          = valid;
        oracle_input.q.resize(static_cast<std::size_t>(kStateDim * test_case.qk_heads * valid));
        oracle_input.k.resize(static_cast<std::size_t>(kStateDim * test_case.qk_heads * valid));
        oracle_input.v.resize(static_cast<std::size_t>(kStateDim * test_case.value_heads * valid));
        oracle_input.g.resize(static_cast<std::size_t>(test_case.value_heads * valid));
        oracle_input.beta.resize(static_cast<std::size_t>(test_case.value_heads * valid));
        gdn_ref::Result reference = gdn_ref::evaluate(oracle_input, static_cast<double>(scale),
                                                      test_case.normalize_qk, true);
        std::copy(reference.out.begin(), reference.out.end(),
                  expected_output.begin() + static_cast<std::size_t>(row) * value_row_size);
        for (int column = 0; column < valid; ++column) {
            written_slots[static_cast<std::size_t>(snapshot_bases[static_cast<std::size_t>(row)] +
                                                   column)] = true;
        }
        references.push_back(std::move(reference));
    }

    DeviceInputs device(aggregate);
    GuardedDeviceBuffer states(initial_states.size() * sizeof(float));
    GuardedDeviceBuffer out(aggregate.v.size() * sizeof(std::uint16_t));
    states.copy_from_host(initial_states.data(), states.bytes());
    out.fill(0xff);
    DeviceBuffer device_initial_slots  = to_device(initial_slots);
    DeviceBuffer device_snapshot_bases = to_device(snapshot_bases);
    DeviceBuffer device_valid_columns;
    if (masked) { device_valid_columns = to_device(valid_columns); }

    Tensor q(device.q.p, DType::BF16, {kStateDim, test_case.qk_heads, width, batch});
    Tensor k(device.k.p, DType::BF16, {kStateDim, test_case.qk_heads, width, batch});
    Tensor v(device.v.p, DType::BF16, {kStateDim, test_case.value_heads, width, batch});
    Tensor g(device.g.p, DType::FP32, {test_case.value_heads, width, batch});
    Tensor beta(device.beta.p, DType::FP32, {test_case.value_heads, width, batch});
    Tensor states_tensor(states.data(), DType::FP32,
                         {kStateDim, kStateDim, test_case.value_heads, slots});
    Tensor valid_tensor;
    if (masked) { valid_tensor = Tensor(device_valid_columns.p, DType::I32, {batch}); }
    Tensor initial_tensor(device_initial_slots.p, DType::I32, {batch});
    Tensor bases_tensor(device_snapshot_bases.p, DType::I32, {batch});
    Tensor out_tensor(out.data(), DType::BF16, {kStateDim, test_case.value_heads, width, batch});
    ops::gated_delta_net_snapshot(q, k, v, g, beta, scale, test_case.normalize_qk, states_tensor,
                                  valid_tensor, initial_tensor, bases_tensor, out_tensor, nullptr);
    cuda_synchronize();

    const std::string label = std::string(test_case.name) +
                              " batched snapshot B=" + std::to_string(batch) +
                              (masked ? " masked" : " dense");
    int failures                         = 0;
    const std::vector<double> got_output = from_device_bf16(out.data(), aggregate.v.size());
    failures += verify_recurrence(label + " out", got_output, expected_output,
                                  gated_delta_net_output_bf16_criterion());
    if (masked) {
        const std::vector<std::uint16_t> output_bits =
            from_device<std::uint16_t>(out.data(), aggregate.v.size());
        for (int row = 0; row < batch; ++row) {
            for (int column = valid_columns[static_cast<std::size_t>(row)]; column < width;
                 ++column) {
                const std::size_t begin =
                    static_cast<std::size_t>(row) * value_row_size +
                    static_cast<std::size_t>(column) * kStateDim * test_case.value_heads;
                const std::size_t end =
                    begin + static_cast<std::size_t>(kStateDim * test_case.value_heads);
                if (!std::all_of(output_bits.begin() + begin, output_bits.begin() + end,
                                 [](std::uint16_t value) { return value == 0; })) {
                    std::cerr << label << ": invalid output tail is not exact zero\n";
                    ++failures;
                    row = batch;
                    break;
                }
            }
        }
    }

    const std::vector<float> got_states = from_device<float>(states.data(), initial_states.size());
    for (int row = 0; row < batch; ++row) {
        const int valid = masked ? valid_columns[static_cast<std::size_t>(row)] : width;
        const std::size_t begin =
            static_cast<std::size_t>(snapshot_bases[static_cast<std::size_t>(row)]) * state_size;
        failures += verify_recurrence(
            label + " row " + std::to_string(row) + " snapshots",
            doubles(std::vector<float>(got_states.begin() + begin,
                                       got_states.begin() + begin +
                                           static_cast<std::size_t>(valid) * state_size)),
            references[static_cast<std::size_t>(row)].snapshots,
            gated_delta_net_state_fp32_criterion());
    }
    for (int slot = 0; slot < slots; ++slot) {
        if (written_slots[static_cast<std::size_t>(slot)]) continue;
        const std::size_t begin = static_cast<std::size_t>(slot) * state_size;
        failures += verify_exact(
            label + " untouched slot " + std::to_string(slot),
            std::vector<float>(got_states.begin() + begin, got_states.begin() + begin + state_size),
            std::vector<float>(initial_states.begin() + begin,
                               initial_states.begin() + begin + state_size));
    }
    failures +=
        verify_exact(label + " initial selectors unchanged",
                     from_device_i32(device_initial_slots, initial_slots.size()), initial_slots);
    failures +=
        verify_exact(label + " snapshot bases unchanged",
                     from_device_i32(device_snapshot_bases, snapshot_bases.size()), snapshot_bases);
    if (masked) {
        failures += verify_exact(label + " valid columns unchanged",
                                 from_device_i32(device_valid_columns, valid_columns.size()),
                                 valid_columns);
    }
    failures += states.verify_guards((label + " states").c_str());
    failures += out.verify_guards((label + " out").c_str());
    failures += verify_common_inputs_unchanged(label, aggregate, device.q, device.k, device.v,
                                               device.g, device.beta);
    return failures;
}

int contract_rejection_cases() {
    DeviceBuffer q_buffer(kStateDim * 8 * sizeof(std::uint16_t));
    DeviceBuffer k_buffer(kStateDim * 8 * sizeof(std::uint16_t));
    DeviceBuffer v_buffer(kStateDim * 8 * sizeof(std::uint16_t));
    DeviceBuffer g_buffer(8 * sizeof(float));
    DeviceBuffer beta_buffer(8 * sizeof(float));
    DeviceBuffer state_buffer(kStateDim * kStateDim * 8 * sizeof(float));
    DeviceBuffer out_buffer(kStateDim * 8 * sizeof(std::uint16_t));
    WorkspaceArena workspace(256);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kStateDim));

    auto is_rejected = [&](int activation_dim, int state_dim, int qk_heads, int value_heads) {
        Tensor q(q_buffer.p, DType::BF16, {activation_dim, qk_heads, 1});
        Tensor k(k_buffer.p, DType::BF16, {activation_dim, qk_heads, 1});
        Tensor v(v_buffer.p, DType::BF16, {activation_dim, value_heads, 1});
        Tensor g(g_buffer.p, DType::FP32, {value_heads, 1});
        Tensor beta(beta_buffer.p, DType::FP32, {value_heads, 1});
        Tensor state(state_buffer.p, DType::FP32, {state_dim, state_dim, value_heads});
        Tensor out(out_buffer.p, DType::BF16, {activation_dim, value_heads, 1});
        try {
            ops::gated_delta_net(q, k, v, g, beta, scale, true, workspace, state, out, nullptr);
        } catch (const std::invalid_argument&) { return true; }
        cuda_synchronize();
        return false;
    };

    int failures = 0;
    if (!is_rejected(64, kStateDim, 4, 8)) {
        std::cerr << "gated_delta_net accepted Q/K/V head dimension 64\n";
        ++failures;
    }
    if (!is_rejected(kStateDim, 64, 4, 8)) {
        std::cerr << "gated_delta_net accepted state dimension 64\n";
        ++failures;
    }
    if (!is_rejected(kStateDim, kStateDim, 4, 6)) {
        std::cerr << "gated_delta_net accepted a non-divisible head map\n";
        ++failures;
    }
    return failures;
}

} // namespace

int main(int argc,char** argv) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    if(argc==2 && std::string_view(argv[1])=="--tp4-verifier8"){
        failures+=snapshot_case({"FP16 T4 record capacity5 control",4,8,4,true},17,16,1,26004u,true);
        failures+=snapshot_case({"FP16 T5 record capacity5 control",4,8,5,true},17,16,1,26005u,true);
        failures+=snapshot_case({"FP16 T6 record/fold",4,8,6,true},17,16,1,26006u,true);
        for(int width:{7,8}){
            failures+=snapshot_case({"FP16 TP4 verifier8",4,8,width,true},17,16,1,27000u+width,true);
            failures+=snapshot_case({"FP16 TP4 verifier8 zero Q/K",4,8,width,true,true},17,0,9,28000u+width,true);
            failures+=snapshot_case({"FP16 TP4 verifier8 unaligned state",4,8,width,true},17,16,1,29000u+width,true,1);
            failures+=snapshot_case({"FP16 TP4 verifier8 unaligned Q/K",4,8,width,true},17,16,1,30000u+width,true,0,1);
            failures+=snapshot_case({"BF16 TP4 verifier8 control",4,8,width,true},17,16,1,31000u+width);
        }
        std::cout<<(failures?"FAIL":"PASS")<<" TP4 T7/T8 GDN complete snapshot FP64, changed-input Graph, source/base slots and guards\n";
        return failures?1:0;
    }
    if(argc!=1)return 2;

    for (const bool normalize_qk : {false, true}) {
        const std::size_t interval =
            ops::gated_delta_net_workspace_capacity_bytes(16, 48, normalize_qk, 63, 65);
        const std::size_t witness =
            ops::gated_delta_net_workspace_capacity_bytes(16, 48, normalize_qk, 65, 65);
        if (interval != witness) {
            std::cerr << "gated_delta_net interval capacity missed the chunk boundary\n";
            ++failures;
        }
    }
    try {
        (void)ops::gated_delta_net_workspace_capacity_bytes(16, 48, true, 0, 65);
        std::cerr << "gated_delta_net accepted an invalid token interval\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    try {
        (void)ops::gated_delta_net_workspace_capacity_bytes(4, 6, true, 1, 65);
        std::cerr << "gated_delta_net workspace accepted a non-divisible head map\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    failures += contract_rejection_cases();

    // Registered 27B/35B-A3B geometries, public state forms, and the recurrent/chunk/tail route
    // boundary are all qualified directly against the same complete FP64 recurrence.
    failures += inplace_case({"27b decode fused-qk-norm", 16, 48, 1, true}, 12001u);
    failures += distinct_state_case({"27b raw-qk small-T", 16, 48, 7, false}, 12007u);
    failures += distinct_state_case({"35b pre-chunk fused-qk-norm", 16, 32, 63, true}, 12063u);
    failures += distinct_state_case({"27b exact chunk fused-qk-norm", 16, 48, 64, true}, 12064u);
    failures += distinct_state_case({"27b exact chunk raw-qk", 16, 48, 64, false}, 12164u);
    failures += inplace_case({"35b chunk-tail fused-qk-norm", 16, 32, 65, true}, 12065u);
    failures += distinct_state_case({"generic grouped-map chunk-tail", 3, 12, 65, true}, 12365u);
    failures += distinct_state_case({"27b two-chunk fused-qk-norm", 16, 48, 128, true}, 12128u);
    failures += inplace_case({"35b two-chunk raw-qk", 16, 32, 128, false}, 12228u);
    failures += distinct_state_case({"27b TP2 long prefill fused-qk-norm", 8, 24, 3072, true},
                                     15372u);
    failures += distinct_state_case({"27b TP4 two chunks", 4, 12, 128, true}, 16128u);
    failures += inplace_case({"27b TP4 chunk tail", 4, 12, 129, true}, 16129u);
    failures += distinct_state_case({"27b TP4 wide prefill", 4, 12, 2560, true}, 18560u);
    failures += distinct_state_case({"27b TP4 padded prefill tail", 4, 12, 520, true}, 16520u);
    failures += inplace_case({"27b TP4 near-zero normalization", 4, 12, 129, true, true}, 17129u);
    failures+=distinct_state_case({"Qwen4 block prefill tail",4,8,65,true},19065u);
    failures+=inplace_case({"Qwen4 actual 7685 block prefill",4,8,7685,true},27685u);
    for(const int qh:{4,8}){
        failures+=distinct_state_case({"Qwen4 head-local prefill",qh,2*qh,1024,true},19024u+qh);
        for(const int width:{1,5,6})
            failures+=snapshot_case({"Qwen4 head-local committed frontiers",qh,2*qh,width,true},8,0,1,19030u+width+qh);
    }

    for(int qh:{4,8}){
        failures+=inplace_case({"FP16 Qwen4 decode",qh,2*qh,1,true},22001u+qh,true);
        failures+=distinct_state_case({"FP16 Qwen4 prefill",qh,2*qh,1024,true},22024u+qh,true);
        for(int width:{1,2,3,4,5,6})failures+=snapshot_case({"FP16 Qwen4 snapshots",qh,2*qh,width,true},8,0,1,22030u+width+qh,true);
    }
    for(int qh:{4,8})for(int width:{2,3,4})
        failures+=distinct_state_case({"FP16 Qwen4 short direct frontier",qh,2*qh,width,true},24000u+width+qh,true);
    failures+=snapshot_case({"FP16 Qwen4 TP2 nonzero source",8,16,5,true},8,6,1,25001u,true);
    failures+=snapshot_case({"FP16 Qwen4 TP2 unaligned state",8,16,5,true},8,6,1,25002u,true,1);
    failures+=snapshot_case({"FP16 Qwen4 TP2 unaligned Q/K",8,16,5,true},8,6,1,25003u,true,0,1);
    // The vector state route must retain the original contiguous FP32 contract,
    // including tensors whose base is only naturally float-aligned.
    for(int offset:{1,2,3}){
        failures+=distinct_state_case({"FP16 Qwen4 unaligned direct state",4,8,5,true},
            25000u+offset,true,offset);
        failures+=snapshot_case({"FP16 Qwen4 unaligned snapshot state",4,8,5,true},
            8,6,1,25100u+offset,true,offset);
        failures+=snapshot_case({"FP16 Qwen4 unaligned Q/K",4,8,5,true},
            8,6,1,25200u+offset,true,0,offset);
    }
    for(int tokens:{64,65,127,129,7685})
        failures+=distinct_state_case({"FP16 Qwen4 chunk/tail/actual prefill",4,8,tokens,true},23000u+tokens,true);

    // Snapshot is a separate public state transition. Nonzero source slots also prove that the
    // selected initial state, not slot zero, seeds the complete recurrence.
    failures += snapshot_case({"27b verify fused-qk-norm", 16, 48, 4, true}, 8, 7, 1, 12104u);
    failures += snapshot_case({"35b verify fused-qk-norm near-zero", 16, 32, 4, true, true}, 8, 6,
                              1, 12204u);
    failures +=
        batched_snapshot_case({"35b ordinary", 16, 32, 1, true}, {8, 9, 10, 11, 12, 13, 14, 15},
                              {0, 1, 2, 3, 4, 5, 6, 7}, {}, 16, 13001u);
    failures += batched_snapshot_case({"27b MTP", 16, 48, 6, true}, {18, 19, 20}, {0, 6, 12},
                                      {6, 3, 1}, 21, 13006u);
    // Row 0's initial state is its final destination; every state tile must load it before write.
    failures += batched_snapshot_case({"35b DFlash", 16, 32, 16, true}, {15, 33}, {0, 16}, {16, 7},
                                      34, 13016u);

    std::cout << (failures == 0 ? "OK" : "FAIL") << " gated_delta_net correctness\n";
    return failures == 0 ? 0 : 1;
}
