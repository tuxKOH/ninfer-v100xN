#include "ninfer/ops/grouped_sparse_index.h"
#include "core/paged_kv_cache.h"
#include "ops/op_tester.h"
#include "ops/a16_host.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

std::vector<int> select_oracle(const std::vector<float>& scores,
                                const std::vector<int>& positions, int groups,
                                const std::vector<int>& table) {
    std::vector<int> result(positions.size() * 2051, -1);
    const auto resident=[&](int position){
        const auto page=static_cast<std::size_t>(position/kPagedKVPageSize);
        return table.empty() || (page<table.size() && table[page]>=0);
    };
    for (std::size_t token = 0; token < positions.size(); ++token) {
        const int count = positions[token] + 1, complete = count / 4;
        std::vector<int> ordered;
        for(int group=0;group<complete && group<groups;++group){
            if(resident(group*4))ordered.push_back(group);
        }
        std::stable_sort(ordered.begin(), ordered.end(), [&](int a, int b) {
            return scores[token * groups + a] > scores[token * groups + b];
        });
        for (int slot = 0; slot < std::min(512,static_cast<int>(ordered.size())); ++slot) {
            for (int offset = 0; offset < 4; ++offset) {
                result[token * 2051 + slot * 4 + offset] = ordered[slot] * 4 + offset;
            }
        }
        if(resident(complete*4))
            for (int offset = 0; offset < count % 4; ++offset)
                result[token * 2051 + 2048 + offset] = complete * 4 + offset;
    }
    return result;
}

int selection_case(int capacity, int width, bool sparse=false, bool full_history_cases=false) {
    const int groups = (capacity + 3) / 4;
    std::vector<int> positions(width);
    for (int t = 0; t < width; ++t) positions[t] = capacity - width + t;
    std::vector<float> scores(static_cast<std::size_t>(groups) * width);
    std::mt19937 random(3181 + capacity);
    for (auto& score : scores) score = static_cast<float>(random() % 2048) / 16;
    std::vector<int> table(sparse?(capacity+kPagedKVPageSize-1)/kPagedKVPageSize:0);
    for(std::size_t page=0;page<table.size();++page)
        table[page]=page%4==1?-1:static_cast<int>(table.size()-page-1);
    GuardedDeviceBuffer dt(std::max<std::size_t>(table.size(),1)*sizeof(int));
    GuardedDeviceBuffer ds(scores.size() * 4), dp(width * 4), dout(width * 2051 * 4);
    const auto required = ops::causal_group_topk_workspace_bytes(groups, width);
    const auto bytes = std::max<std::size_t>(256, required);
    GuardedDeviceBuffer scratch(bytes);
    WorkspaceArena workspace(DeviceSpan{scratch.data(), bytes});
    Tensor ts(ds.data(), DType::FP32, {groups, width});
    Tensor tp(dp.data(), DType::I32, {width});
    Tensor tout(dout.data(), DType::I32, {2051, width});
    ds.copy_from_host(scores.data(), ds.bytes());
    dp.copy_from_host(positions.data(), dp.bytes());
    if(sparse)dt.copy_from_host(table.data(),table.size()*sizeof(int));
    cuda_synchronize();
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "group selection stream");
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "group selection capture");
    if(sparse){
        const auto mapping=Tensor(dt.data(),DType::I32,{static_cast<int>(table.size())});
        ops::causal_group_topk(ts,tp,mapping,tout,workspace,stream);
    }else{
        ops::causal_group_topk(ts,tp,tout,workspace,stream);
    }
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cuda_check(cudaStreamEndCapture(stream, &graph), "group selection capture end");
    cuda_check(cudaGraphInstantiate(&executable, graph, 0), "group selection instantiate");
    int failures = 0;
    for (int replay = 0; replay < (full_history_cases ? 4 : 3); ++replay) {
        if (replay) {
            for(std::size_t i=0;i<scores.size();++i)scores[i]=(i&1)?0.0F:-0.0F;
            // Full occupancy checks the stable tie at the 512-group cut;
            // the last replay independently changes the causal/tail boundary.
            if (replay == 2) {
                for (int t = 0; t < width; ++t) {
                    positions[t] = full_history_cases && t % 2
                        ? capacity - 1 - t : std::min(capacity - 1, t);
                }
            }
            if (replay == 3) {
                for (int t = 0; t < width; ++t) {
                    positions[t] = capacity - 1 - t;
                    const int complete = (positions[t] + 1) / 4;
                    auto* row = scores.data() + static_cast<std::size_t>(t) * groups;
                    for (int g = 0; g < complete; ++g) row[g] = float(10 + (g % 1024) / 64);
                    std::fill(row + complete, row + groups, std::numeric_limits<float>::max());
                    // The pivot samples these zeros and stages too many keys.
                    // Exact cutoff must recover the same winners and tie order.
                    for (int i = 0; i < 1024; ++i) row[i * complete / 1024] = 0.F;
                    row[27] = std::numeric_limits<float>::max();
                    row[39] = std::numeric_limits<float>::denorm_min();
                }
            }
            ds.copy_from_host(scores.data(), ds.bytes());
            dp.copy_from_host(positions.data(), dp.bytes());
            if(sparse){
                for (std::size_t page = 0; page < table.size(); ++page) {
                    if (full_history_cases && replay != 2) {
                        table[page] = page % 3 == static_cast<std::size_t>(replay % 3)
                            ? -1 : static_cast<int>(page);
                    } else {
                        table[page] = replay == 1 && page == 1 ? 0 : -1;
                    }
                }
                dt.copy_from_host(table.data(),table.size()*sizeof(int));
            }
            cuda_synchronize();
        }
        cuda_check(cudaGraphLaunch(executable, stream), "group selection replay");
        cuda_synchronize(stream);
        std::vector<int> actual(width * 2051);
        dout.copy_to_host(actual.data(), dout.bytes());
        failures += verify_exact(sparse?"resident 512-group top-k and unfinished tail":
                                         "causal 512-group top-k and unfinished tail",actual,
                                  select_oracle(scores,positions,groups,table));
        failures += ds.verify_guards("QSA scores");
        failures += dp.verify_guards("QSA positions");
        failures += dout.verify_guards("QSA selected indices");
        failures += scratch.verify_guards("QSA scratch");
        if(sparse)failures+=dt.verify_guards("QSA logical page table");
    }
    if (workspace.used() != 0 || workspace.peak_used() > required) ++failures;
    cuda_check(cudaGraphExecDestroy(executable), "group executable destroy");
    cuda_check(cudaGraphDestroy(graph), "group graph destroy");
    cuda_check(cudaStreamDestroy(stream), "group stream destroy");
    return failures;
}

int residency_scores_case(bool fp16,int committed_tokens) {
    constexpr int layers=3,heads=4,dimensions=128;
    const int groups=(committed_tokens+3)/4+4;
    const int pages=(committed_tokens+kPagedKVPageSize-1)/kPagedKVPageSize;
    std::vector<float> query(dimensions*heads*layers);
    fill_uniform(query,150,-1,1);
    round_to_a16(query,fp16);
    auto dq=to_device_a16(query,fp16);
    std::array<std::vector<float>,layers> keys;
    std::array<DeviceBuffer,layers> dk;
    std::vector<std::int64_t> addresses;
    for(int layer=0;layer<layers;++layer){
        auto& values=keys[layer];
        values.resize(groups*dimensions);
        fill_uniform(values,700+layer,-2,2);
        std::fill(values.begin()+committed_tokens/4*dimensions,values.end(),100.F);
        round_to_a16(values,fp16);
        dk[layer]=to_device_a16(values,fp16);
        addresses.push_back(reinterpret_cast<std::intptr_t>(dk[layer].p));
    }
    auto pointers=to_device(addresses);
    const DType activation=fp16?DType::FP16:DType::BF16;
    const Tensor tq(dq.p,activation,{dimensions,heads,layers});
    const Tensor tk(pointers.p,DType::I64,{layers});
    GuardedDeviceBuffer output(pages*sizeof(float));
    Tensor out(output.data(),DType::FP32,{pages});
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"QSA residency stream");
    cuda_synchronize();
    cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"QSA residency capture");
    ops::grouped_kv_page_scores(tq,tk,committed_tokens,out,stream);
    cuda_check(cudaStreamEndCapture(stream,&graph),"QSA residency capture end");
    cuda_check(cudaGraphInstantiate(&executable,graph,0),"QSA residency instantiate");
    int failures=0;
    for(int replay=0;replay<2;++replay){
        if(replay){
            std::swap(addresses.front(),addresses.back());
            std::swap(keys.front(),keys.back());
            pointers.copy_from_host(addresses.data(),addresses.size()*sizeof(std::int64_t));
            cuda_synchronize();
        }
        cuda_check(cudaGraphLaunch(executable,stream),"QSA residency replay");
        cuda_synchronize(stream);
        std::vector<double> expected(pages);
        for(int page=0;page<pages;++page){
            for(int layer=0;layer<layers;++layer){
                double maximum=0.;
                for(int group=page*16;group<(page+1)*16 && group<committed_tokens/4;++group){
                    double score=0.;
                    for(int head=0;head<heads;++head){
                        double dot=0.;
                        for(int d=0;d<dimensions;++d)
                            dot+=static_cast<double>(query[(layer*heads+head)*dimensions+d])*keys[layer][group*dimensions+d];
                        score+=std::max(dot,0.);
                    }
                    maximum=std::max(maximum,score);
                }
                expected[page]+=maximum/std::sqrt(128.);
            }
        }
        auto got=from_device<float>(out.data,pages);
        failures+=verify_pointwise("QSA residency max per layer then sum FP64",
                                   std::vector<double>(got.begin(),got.end()),expected,{1e-6,2e-6});
        failures+=output.verify_guards("QSA residency scores");
    }
    cuda_check(cudaGraphExecDestroy(executable),"QSA residency exec destroy");
    cuda_check(cudaGraphDestroy(graph),"QSA residency graph destroy");
    cuda_check(cudaStreamDestroy(stream),"QSA residency stream destroy");
    return failures;
}

int score_case(bool fp16=false,int groups=21250,int tokens=5,bool wide_range=false) {
    std::vector<float> query(128 * 4 * tokens), keys(128 * groups);
    fill_uniform(query, 541, -1.F, 1.F);
    fill_uniform(keys, 943, -1.F, 1.F);
    round_to_a16(query,fp16);round_to_a16(keys,fp16);
    if(wide_range){
        for(int t=0;t<tokens;++t)query[t*512]=512.F;
        for(int g=0;g<groups;++g)keys[g*128]=(g&1)?-512.F:512.F;
    }
    auto dq = to_device_a16(query,fp16), dk = to_device_a16(keys,fp16);
    GuardedDeviceBuffer scores(groups * tokens * sizeof(float));
    const auto dtype=fp16?DType::FP16:DType::BF16;
    Tensor tq(dq.p, dtype, {128, 4, tokens});
    Tensor tk(dk.p, dtype, {128, groups});
    Tensor ts(scores.data(), DType::FP32, {groups, tokens});
    ops::positive_multihead_scores(tq, tk, ts, nullptr);
    cuda_synchronize();
    std::vector<float> actual(groups * tokens);
    scores.copy_to_host(actual.data(), scores.bytes());
    std::vector<double> expected(actual.size());
    for (int t = 0; t < tokens; ++t) {
        for (int g = 0; g < groups; ++g) {
            double score = 0;
            for (int h = 0; h < 4; ++h) {
                double dot = 0;
                for (int d = 0; d < 128; ++d) {
                    dot += static_cast<double>(query[(t * 4 + h) * 128 + d]) * keys[g * 128 + d];
                }
                score += std::max(0.0, dot);
            }
            expected[t * groups + g] = score / std::sqrt(128.0);
        }
    }
    int failures=verify_pointwise("positive multihead QK FP64", std::vector<double>(actual.begin(), actual.end()), expected, {1e-6, 2e-6}) +
           scores.verify_guards("positive multihead scores");
    if(fp16){
        cudaStream_t stream;cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"score stream");
        cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"score capture");
        ops::positive_multihead_scores(tq,tk,ts,stream);
        cudaGraph_t graph;cudaGraphExec_t exec;
        cuda_check(cudaStreamEndCapture(stream,&graph),"score capture end");
        cuda_check(cudaGraphInstantiate(&exec,graph,0),"score instantiate");
        for(auto& value:query)value=-value;
        std::vector<std::uint16_t> bits(query.size());
        for(std::size_t i=0;i<bits.size();++i)bits[i]=a16_bits(query[i],true);
        dq.copy_from_host(bits.data(),bits.size()*2);
        cuda_check(cudaGraphLaunch(exec,stream),"score changed-input replay");cuda_synchronize(stream);
        std::vector<float> replay(actual.size());scores.copy_to_host(replay.data(),scores.bytes());
        for(int t=0;t<tokens;++t)for(int g=0;g<groups;++g){
            double score=0;
            for(int h=0;h<4;++h){double dot=0;for(int d=0;d<128;++d)dot+=static_cast<double>(query[(t*4+h)*128+d])*keys[g*128+d];score+=std::max(0.,dot);}
            expected[t*groups+g]=score/std::sqrt(128.);
        }
        failures+=verify_pointwise("changed-input score Graph FP64",std::vector<double>(replay.begin(),replay.end()),expected,{1e-6,2e-6});
        for(int width:{1,3,7}){
            for(int first=0;first<tokens;first+=width){
                const int count=std::min(width,tokens-first);
                Tensor part(static_cast<std::uint16_t*>(dq.p)+first*512,dtype,{128,4,count});
                Tensor out(static_cast<float*>(scores.data())+first*groups,DType::FP32,{groups,count});
                ops::positive_multihead_scores(part,tk,out,stream);
            }
            cuda_synchronize(stream);std::vector<float> pieces(replay.size());scores.copy_to_host(pieces.data(),scores.bytes());
            failures+=verify_exact("score query partition invariance",pieces,replay);
        }
        failures+=scores.verify_guards("changed score guards");
        cuda_check(cudaGraphExecDestroy(exec),"score exec destroy");cuda_check(cudaGraphDestroy(graph),"score graph destroy");cuda_check(cudaStreamDestroy(stream),"score stream destroy");
    }
    return failures;
}

int common_max_case(int tokens,int groups){
    std::vector<float> query(512*tokens),keys(128*groups);
    fill_uniform(query,942,-1,1);fill_uniform(keys,1062,-1,1);
    round_to_a16(query,true);round_to_a16(keys,true);
    auto dq=to_device_a16(query,true),dk=to_device_a16(keys,true);
    std::vector<int> positions(tokens);std::iota(positions.begin(),positions.end(),groups*4-7);
    auto dp=to_device(positions);GuardedDeviceBuffer ds(groups*tokens*4);
    Tensor q(dq.p,DType::FP16,{128,4,tokens}),k(dk.p,DType::FP16,{128,groups});
    Tensor pos(dp.p,DType::I32,{tokens}),out(ds.data(),DType::FP32,{groups,tokens});
    cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t exec;
    cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"common score stream");
    cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"common score capture");
    ops::positive_multihead_common_max_scores(q,k,pos,out,stream);
    cuda_check(cudaStreamEndCapture(stream,&graph),"common score capture end");cuda_check(cudaGraphInstantiate(&exec,graph,0),"common score instantiate");
    int failures=0;
    for(int replay=0;replay<2;++replay){
        if(replay)for(auto& x:query)x=-x;
        std::vector<std::uint16_t> bits(query.size());for(std::size_t i=0;i<bits.size();++i)bits[i]=a16_bits(query[i],true);
        dq.copy_from_host(bits.data(),bits.size()*2);
        std::vector<float> initial(groups*tokens,-991.F);ds.copy_from_host(initial.data(),ds.bytes());
        cuda_synchronize();cuda_check(cudaGraphLaunch(exec,stream),"common score replay");cuda_synchronize(stream);
        const int visible=std::min(groups,(positions[0]+1)/4);
        std::vector<float> actual(groups*tokens);ds.copy_to_host(actual.data(),ds.bytes());
        std::vector<double> observed(visible),expected(visible);
        for(int group=0;group<visible;++group){
            observed[group]=actual[group];double best=0;
            for(int token=0;token<tokens;++token){
                double score=0;for(int h=0;h<4;++h){double dot=0;
                    for(int d=0;d<128;++d)dot+=double(query[(token*4+h)*128+d])*keys[group*128+d];
                    score+=std::max(dot,0.);
                }best=std::max(best,score/std::sqrt(128.));
            }expected[group]=best;
        }
        failures+=verify_pointwise("common-max QK independent FP64",observed,expected,{1e-6,2e-6});
        for(std::size_t i=visible;i<actual.size();++i)if(actual[i]!=initial[i]){++failures;break;}
        failures+=ds.verify_guards("common-max score output");
    }
    cuda_check(cudaGraphExecDestroy(exec),"common score exec destroy");cuda_check(cudaGraphDestroy(graph),"common score graph destroy");cuda_check(cudaStreamDestroy(stream),"common score stream destroy");
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) return 77;
    int failures = score_case();
    for(int tokens=1;tokens<=8;++tokens)failures+=common_max_case(tokens,21250);
    for(auto [groups,tokens]:std::array<std::pair<int,int>,5>{{{1,1},{513,6},{1922,31},{21250,5},{2048,65}}})
        failures+=score_case(true,groups,tokens);
    failures+=score_case(true,33,5,true);
    for (int capacity : {1, 3, 4, 2047, 2048, 2053, 2561, 3072, 3073, 4095, 4096, 4097, 8191, 8192, 8193, 85000, 262144, 372000, 524288, 786432, 1048576}) {
        failures += selection_case(capacity, std::min(capacity, 5));
    }
    for(int capacity:{4,2053,8195,85000})
        failures+=selection_case(capacity,std::min(capacity,5),true);
    failures += selection_case(8195, 129, true, true);
    failures += selection_case(85000, 394, true, true);
    failures += selection_case(1048576, 32, true, true);
    for(bool fp16:{false,true})for(int committed:{3,67,137,523})
        failures+=residency_scores_case(fp16,committed);
    std::cout << (failures ? "FAIL" : "PASS") << " QSA score FP64 and exact causal top-k through 1M\n";
    return failures ? 1 : 0;
}
