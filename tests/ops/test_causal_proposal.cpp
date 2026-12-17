#include "ninfer/ops/causal_proposal.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <span>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

std::vector<std::uint16_t> oracle(std::span<const int> prefix, std::span<const int> query,
    std::span<const int> ids, std::vector<std::uint16_t> scores) {
    std::vector<int> source(prefix.begin(),prefix.end());
    source.push_back(query.front());
    std::vector<int> context(prefix.begin(),prefix.end());
    context.insert(context.end(),query.begin(),query.end());
    for(std::size_t row=0;row<ids.size();++row){
        const double original=bf16_to_f32(scores[row]);
        if(!std::isfinite(original))continue;
        int weight=0;
        for(int length=2;length<=8 && length<=static_cast<int>(context.size());++length){
            for(auto position=source.begin()+std::min<std::size_t>(source.size(),length);
                position!=source.end();++position){
                if(*position==ids[row] && std::equal(position-length,position,context.end()-length))
                    weight+=1<<(length-2);
            }
        }
        if(weight){
            const auto count=std::count(source.begin(),source.end(),ids[row]);
            const double expected=original+3.0*std::log1p(weight/std::sqrt(1.0+count));
            scores[row]=f32_to_bf16(static_cast<float>(expected));
        }
    }
    return scores;
}

int run_case(int capacity,int query_length){
    constexpr int token_count=8195;
    constexpr std::array<int,9> pattern{0,1,4096,2,1,8192,0,1,8194};
    const std::vector<int> rows{0,1,2,3,4096,8192,8194};
    constexpr std::size_t word=sizeof(int);
    GuardedDeviceBuffer history(capacity*word), frequency(token_count*word);
    GuardedDeviceBuffer ids(rows.size()*word), query(query_length*word), committed(4*word);
    GuardedDeviceBuffer commit_at(word), propose_at(word), map_count(word);
    GuardedDeviceBuffer scores(rows.size()*sizeof(std::uint16_t));
    ids.copy_from_host(rows.data(),ids.bytes());
    Tensor th(history.data(),DType::I32,{capacity}),tf(frequency.data(),DType::I32,{token_count});
    Tensor ti(ids.data(),DType::I32,{static_cast<int>(rows.size())}),tq(query.data(),DType::I32,{query_length});
    Tensor tc(committed.data(),DType::I32,{4}),tp(propose_at.data(),DType::I32,{1});
    Tensor ta(commit_at.data(),DType::I32,{1}),tm(map_count.data(),DType::I32,{1});
    Tensor ts(scores.data(),DType::BF16,{static_cast<int>(rows.size())});
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"proposal stream");
    cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"proposal capture");
    ops::append_causal_proposal_history(tc,ta,th,tf,stream);
    ops::rerank_causal_proposals(th,tf,tp,tq,ti,query_length==1?Tensor{}:tm,3.F,ts,stream);
    cudaGraph_t graph;
    cudaGraphExec_t program;
    cuda_check(cudaStreamEndCapture(stream,&graph),"proposal capture end");
    cuda_check(cudaGraphInstantiate(&program,graph,0),"proposal executable");
    int failures=0;
    for(int round=0;round<12;++round){
        const int start=round==0?0:round==11?capacity-2:capacity-9-round;
        const int stop=std::min(capacity,start+4);
        std::vector<int> prefix(capacity,-1), counts(token_count), next_query(query_length);
        std::vector<std::uint16_t> original{0x4000,0x4080,0xbf80,0x8000,0x3f80,0x7f80,0x7fc0};
        std::array<int,4> next{};
        for(int i=0;i<start;++i){
            prefix[i]=pattern[(i+round)%pattern.size()];
            ++counts[prefix[i]];
        }
        for(int i=0;i<4;++i)next[i]=pattern[(start+i+round)%pattern.size()];
        for(int i=0;i<query_length;++i)next_query[i]=pattern[(stop+i+round)%pattern.size()];
        history.copy_from_host(prefix.data(),history.bytes());
        frequency.copy_from_host(counts.data(),frequency.bytes());
        committed.copy_from_host(next.data(),committed.bytes());
        query.copy_from_host(next_query.data(),query.bytes());
        scores.copy_from_host(original.data(),scores.bytes());
        commit_at.copy_from_host(&start,word);
        propose_at.copy_from_host(&stop,word);
        const int kept_rows=static_cast<int>(rows.size())-(query_length==1?0:round%4);
        map_count.copy_from_host(&kept_rows,word);

        for(int i=start;i<stop;++i){
            prefix[i]=next[i-start];
            ++counts[prefix[i]];
        }
        auto expected=stop==capacity?original:
            oracle(std::span(prefix).first(stop),next_query,std::span(rows).first(kept_rows),original);
        cuda_check(cudaGraphLaunch(program,stream),"proposal replay");
        cuda_synchronize(stream);
        std::vector<std::uint16_t> actual(original.size());
        std::vector<int> actual_history(capacity),actual_counts(token_count);
        history.copy_to_host(actual_history.data(),history.bytes());
        frequency.copy_to_host(actual_counts.data(),frequency.bytes());
        scores.copy_to_host(actual.data(),scores.bytes());
        failures+=verify_exact("causal proposal scores/FP64",actual,expected);
        failures+=verify_exact("causal proposal committed prefix",actual_history,prefix);
        failures+=verify_exact("causal proposal unigram",actual_counts,counts);
    }
    failures+=history.verify_guards("causal proposal history");
    failures+=frequency.verify_guards("causal proposal frequencies");
    failures+=scores.verify_guards("causal proposal scores");
    cuda_check(cudaGraphExecDestroy(program),"proposal executable destroy");
    cuda_check(cudaGraphDestroy(graph),"proposal graph destroy");
    cuda_check(cudaStreamDestroy(stream),"proposal stream destroy");
    return failures;
}

int trim_case(int valid,int drop){
    constexpr int capacity=4096,vocabulary=8195;
    std::vector<int> ids(capacity,-17),counts(vocabulary),expected;
    for(int i=0;i<valid;++i){ids[i]=(i*31+i/17)%vocabulary;++counts[ids[i]];}
    auto dh=to_device(ids),df=to_device(counts);
    Tensor history(dh.p,DType::I32,{capacity}),frequency(df.p,DType::I32,{vocabulary});
    cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t program;
    cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"trim stream");
    cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"trim capture");
    ops::trim_causal_proposal_history(history,frequency,valid,drop,stream);
    cuda_check(cudaStreamEndCapture(stream,&graph),"trim capture end");
    cuda_check(cudaGraphInstantiate(&program,graph,0),"trim graph instantiate");
    int failures=0;
    for(int replay=0;replay<3;++replay){
        std::fill(counts.begin(),counts.end(),0);
        for(int i=0;i<valid;++i){ids[i]=(i*31+i/17+replay*73)%vocabulary;++counts[ids[i]];}
        dh.copy_from_host(ids.data(),ids.size()*4);df.copy_from_host(counts.data(),counts.size()*4);
        auto wanted=ids;std::copy(ids.begin()+drop,ids.begin()+valid,wanted.begin());
        for(int i=0;i<drop;++i)--counts[ids[i]];
        cuda_synchronize();cuda_check(cudaGraphLaunch(program,stream),"trim graph replay");cuda_synchronize(stream);
        failures+=verify_exact("rolling history exact retained IDs",from_device<int>(dh.p,capacity),wanted);
        failures+=verify_exact("rolling history exact frequencies",from_device<int>(df.p,vocabulary),counts);
    }
    cuda_check(cudaGraphExecDestroy(program),"trim graph exec destroy");
    cuda_check(cudaGraphDestroy(graph),"trim graph destroy");cuda_check(cudaStreamDestroy(stream),"trim stream destroy");
    return failures;
}

} // namespace

int main(){
    if(cuda_unavailable())return 77;
    int failures=0;
    for(int valid:{0,1024,3072,3076,4096})for(int drop:{0,1,1024})
        if(drop<=valid)failures+=trim_case(valid,drop);
    for(int capacity:{32,2560,ops::kCausalProposalMaxHistory})
        for(int query_length:{1,4,8})failures+=run_case(capacity,query_length);
    std::cout<<(failures?"FAIL":"PASS")<<" causal proposal FP64, committed history and changed-input Graph\n";
    return failures?1:0;
}
