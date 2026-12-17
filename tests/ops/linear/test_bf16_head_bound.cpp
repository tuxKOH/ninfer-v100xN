#include "ninfer/ops/argmax.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/bf16_head_bound.h"
#include "artifact/reader.h"
#include "ops/a16_host.h"
#include "ops/op_tester.h"
#include "core/device.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <cstring>
#include <iostream>
#include <vector>

void bf16_head_oracle(const void*,const void*,void*,int,cudaStream_t);

namespace {
using namespace ninfer;
using namespace ninfer::test;
constexpr int rows=62080,hidden=2048,groups=64,tiles=rows/32,width=8;
int token_for_row(int rank,int row){for(auto band:std::array<std::pair<int,int>,3>{{{0,16384},{16384,98304},{98304,248320}}}){int size=(band.second-band.first)/4;if(row<size)return band.first+rank*size+row;row-=size;}throw std::runtime_error("row");}
std::pair<int,int> location(int token){for(auto band:std::array<std::pair<int,int>,3>{{{0,16384},{16384,98304},{98304,248320}}}){if(token<band.second){int size=(band.second-band.first)/4;return {(token-band.first)/size,band.first/4+(token-band.first)%size};}}return {-1,-1};}

template<typename V>
void read(std::ifstream& in,V* data,std::size_t words) {
    in.read(reinterpret_cast<char*>(data),words*sizeof(V));
    if(!in)throw std::runtime_error("truncated target-head fixture");
}

struct Fixture {
    int start=0,tokens=0;
    std::array<int,width> winners;
    std::array<std::uint16_t,width> maxima;
    std::array<std::uint16_t,width*hidden> input;
};

struct Weights {
    DeviceBuffer original{2ULL*rows*hidden},codes{1ULL*rows*hidden/2},scales{4ULL*rows*groups};
    std::array<std::uint16_t,2*hidden> first_weight;
    DeviceBuffer global_factors{8ULL*rows};
    std::array<std::uint16_t,2*groups*32> first_factor;
    std::vector<std::uint16_t> host_original=std::vector<std::uint16_t>(std::size_t(rows)*hidden);
    std::array<float,4> first_global{};
    int rank=0;
    explicit Weights(const char* artifact) {
        artifact::Reader reader(artifact);
        const auto head=reader.payload("native/lm_head/weight").data;
        for(int row=0;row<rows;++row)
            std::memcpy(host_original.data()+row*hidden,head.data()+2ULL*hidden*token_for_row(0,row),hidden*2);
        original.copy_from_host(host_original.data(),original.bytes);
        for(auto [name,dest]:std::array<std::pair<const char*,DeviceBuffer*>,3>{{
            {"native/lm_head/bound_index/codes",&codes},
            {"native/lm_head/bound_index/factors",&scales},
            {"native/lm_head/bound_index/row_norms",&global_factors}}}){
            const auto payload=reader.payload(name).data;
            if(payload.size()!=dest->bytes*4)throw std::runtime_error("index extent");
            dest->copy_from_host(payload.data(),dest->bytes);
        }
        original.copy_to_host(first_weight.data(),first_weight.size()*2);
        scales.copy_to_host(first_factor.data(),first_factor.size()*2);
        global_factors.copy_to_host(first_global.data(),sizeof(first_global));
    }
    Weight weight() const {
        Weight w{};
        w.qtype=QType::BF16_CTRL;
        w.layout=QuantLayout::Contiguous;
        w.n=rows;
        w.k=hidden;
        w.qdata=original.p;
        return w;
    }
    void extremes(bool update) {
        if(update) {
            auto image=first_weight;
            auto certification=first_factor;
            for(int row=0;row<2;++row){
                std::fill_n(image.begin()+row*hidden,hidden,std::uint16_t{0x7f00});
                certification[2*row+1]=0x7c00;
            }
            original.copy_from_host(image.data(),image.size()*2);
            scales.copy_from_host(certification.data(),certification.size()*2);
            float infinity[4]{INFINITY,INFINITY,INFINITY,INFINITY};global_factors.copy_from_host(infinity,sizeof(infinity));
        }else{
            original.copy_from_host(first_weight.data(),first_weight.size()*2);
            scales.copy_from_host(first_factor.data(),first_factor.size()*2);global_factors.copy_from_host(first_global.data(),sizeof(first_global));
        }
    }
};

struct Buffers {
    DeviceBuffer input{2ULL*width*hidden},image{input.bytes},metadata{width*(groups+1)*12},
        tile_best{width*tiles*8},threshold{width*4},threshold_id{width*4},queue{(rows+1)*4};
    GuardedDeviceBuffer upper{width*rows*4},candidate{width*rows*2};
    DeviceBuffer baseline{width*rows*2},winners{2*width*4};
    WorkspaceArena workspace{256};

    Tensor scores(int tokens,bool trial){
        return Tensor(trial?candidate.data():baseline.p,DType::BF16,{rows,tokens});
    }
    void issue(const Weights& bank,int tokens,int mode,cudaStream_t stream) {
        auto logits=scores(tokens,mode!=0);
        auto* ids=static_cast<int*>(winners.p)+(mode?width:0);
        Tensor output(ids,DType::I32,{tokens});
        if(mode==0) {
            bf16_head_oracle(input.p,bank.original.p,logits.data,tokens,stream);
        }else{
            Tensor x(input.p,DType::FP16,{hidden,tokens}),c(bank.codes.p,DType::U8,{8,32,128,1940}),
                f(bank.scales.p,DType::FP16,{2,32,64,1940}),n(bank.global_factors.p,DType::FP32,{2,rows}),
                a(image.p,DType::FP16,{hidden,tokens}),m(metadata.p,DType::FP32,{3,65,tokens}),
                u(upper.data(),DType::FP32,{rows,tokens}),w(tile_best.p,DType::I32,{2,tiles,tokens}),
                v(threshold.p,DType::FP32,{1,tokens}),b(threshold_id.p,DType::I32,{1,tokens}),threshold_view(threshold_id.p,DType::I32,{tokens}),
                q(queue.p,DType::I32,{rows+1});
            ops::bf16_head_bound_publish(x,bank.weight(),c,f,n,a,m,u,w,v,b,q,stream);
            ops::bf16_head_bound_complete(x,bank.weight(),u,threshold_view,q,logits,stream);
        }
        ops::argmax(logits,output,rows,stream);
    }
};

constexpr std::array modes{0,64};
using Graphs=std::array<cudaGraphExec_t,modes.size()>;

Graphs use_graphs(const Weights& weights,Buffers& buffers,int tokens,cudaStream_t stream) {
    Graphs graphs;
    for(int arm=0;arm<int(modes.size());++arm) {
        cudaGraph_t graph;
        CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        buffers.issue(weights,tokens,modes[arm],stream);
        CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
        CUDA_CHECK(cudaGraphInstantiate(&graphs[arm],graph,0));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    return graphs;
}

void qualify(Buffers& b,const Weights& bank, const Fixture& fixture,const Graphs& graphs,
             cudaStream_t stream,bool real) {
    const int tokens=fixture.tokens;
    b.input.copy_from_host(fixture.input.data(),tokens*hidden*2);
    cuda_synchronize();
    CUDA_CHECK(cudaGraphLaunch(graphs[0],stream));
    cuda_synchronize(stream);
    const auto reference=from_device<std::uint16_t>(b.baseline.p,tokens*rows);
    const auto winners=from_device<int>(b.winners.p,tokens);
    if(real){
        std::vector<double> actual,expected;
        for(int token=0;token<tokens;++token)for(int row:std::array{0,4095,4096,24575,24576,32768,rows-1}){
            double sum=0;for(int k=0;k<hidden;++k){
                const auto bits=fixture.input[token*hidden+k];const double x=static_cast<float>(std::bit_cast<_Float16>(bits));
                sum+=x*bf16_to_f32(bank.host_original[row*hidden+k]);
            }
            actual.push_back(bf16_to_f32(reference[token*rows+row]));expected.push_back(sum);
        }
        if(verify_reduction("certified head represented-input independent FP64",actual,expected,{1./256,1./256,2./256}))
            throw std::runtime_error("independent FP64 head criterion failed");
        for(int token=0;token<tokens;++token){
            const int id=fixture.winners[token];
            const auto [rank,row]=location(id);
            if(id>=0 && bank.rank==rank && (winners[token]!=row || reference[token*rows+row]!=fixture.maxima[token]))
                throw std::runtime_error("captured winner differs from full exact original shard");
        }
    }
    for(int arm=1;arm<int(modes.size());++arm){
        CUDA_CHECK(cudaGraphLaunch(graphs[arm],stream));
        cuda_synchronize(stream);
        const auto current=from_device<int>(static_cast<int*>(b.winners.p)+width,tokens);
        const auto output=from_device<std::uint16_t>(b.candidate.data(),tokens*rows);
        const auto upper=from_device<float>(b.upper.data(),tokens*rows);
        const auto seed=from_device<float>(b.threshold.p,tokens);
        if(current!=winners)throw std::runtime_error("certified greedy result differs from original shard");
        std::vector<double> selected_actual,selected_expected;
        for(int i=0;i<tokens*rows;++i){
            const float score=bf16_to_f32(reference[i]);
            const bool visited=upper[i]>=seed[i/rows];
            if(!std::isnan(score) && upper[i]<score)
                throw std::runtime_error("nonconservative upper bound at mode "+std::to_string(modes[arm])+
                    " start "+std::to_string(fixture.start)+" row "+std::to_string(i%rows)+
                    " score "+std::to_string(score)+" upper "+std::to_string(upper[i]));
            if(visited && std::isfinite(score)){
                selected_actual.push_back(bf16_to_f32(output[i]));selected_expected.push_back(score);
            }
            if(!visited && output[i]!=0xff80)throw std::runtime_error("certified loser not negative infinity");
        }
        if(verify_reduction("selected original-head rows versus independent FP64",selected_actual,selected_expected,
                            {1./256,1./256,2./256}))
            throw std::runtime_error("selected original-head numerical criterion failed");
        if(b.candidate.verify_guards("certified head output") || b.upper.verify_guards("certified head bounds"))
            throw std::runtime_error("output storage corrupted");
    }
}

}

int main(int argc,char** argv) {
    if(cuda_unavailable())return 77;
    const char* path=std::getenv("NINFER_QWEN4_ARTIFACT");
    if(!path || !*path){std::cout<<"SKIP real BF16 indexed artifact required\n";return 77;}
    Weights bank(path);
    std::vector<Fixture> actual;
    for(int t=1;t<=width;++t)for(int variant=0;variant<3;++variant){
        Fixture f;f.tokens=t;f.start=variant;f.winners.fill(-1);
        for(int i=0;i<t*hidden;++i){const float x=std::sin(float(i*17+variant*433)*.013F)*(variant+1)*.35F;
            f.input[i]=std::bit_cast<std::uint16_t>(_Float16(x));}
        actual.push_back(f);
    }
    Buffers buffers;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    std::array<Graphs,width> graphs;for(int t=1;t<=width;++t)graphs[t-1]=use_graphs(bank,buffers,t,stream);
    for(std::size_t i=0;i<actual.size();++i)qualify(buffers,bank,actual[i],graphs[actual[i].tokens-1],stream,true);
    Fixture special;
    special.tokens=5;
    special.input.fill(0);
    qualify(buffers,bank,special,graphs[4],stream,false);
    special.input[0]=0x7e00;
    qualify(buffers,bank,special,graphs[4],stream,false);
    special.input[0]=0x7c00;
    qualify(buffers,bank,special,graphs[4],stream,false);
    special.input[0]=0xfc00;
    qualify(buffers,bank,special,graphs[4],stream,false);
    bank.extremes(true);
    special.input.fill(0x7bff);
    qualify(buffers,bank,special,graphs[4],stream,false);
    bank.extremes(false);
    std::cout<<"PASS full-shard argmax, independent FP64 selected rows, conservative bounds, changed-input Graph, ties, NaN and overflow\n"<<std::flush;
    for(const auto& set:graphs)for(auto graph:set)CUDA_CHECK(cudaGraphExecDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
}
