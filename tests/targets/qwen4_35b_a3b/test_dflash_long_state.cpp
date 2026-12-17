#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "targets/qwen4_35b_a3b/impl/text_decoder.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace ninfer;
namespace target=ninfer::targets::qwen4_35b_a3b;
namespace {
using Words=std::vector<std::uint16_t>;
Words logits(target::TextDecoder& decoder,int col){
    decoder.synchronize();
    Words result(target::Config::vocabulary);
    const auto map=decoder.logit_token_ids();
    for(int rank=0;rank<4;++rank){
        CUDA_CHECK(cudaSetDevice(rank));
        const auto t=decoder.logits()[rank];
        Words local(t.ne[0]);
        CUDA_CHECK(cudaMemcpy(local.data(),static_cast<const std::uint16_t*>(t.data)+col*t.ne[0],t.ne[0]*2,cudaMemcpyDeviceToHost));
        for(int row=0;row<t.ne[0];++row)result[map.empty()?rank*t.ne[0]+row:map[rank*t.ne[0]+row]]=local[row];
    }
    return result;
}
float value(std::uint16_t w){return std::bit_cast<float>(std::uint32_t(w)<<16);}
int winner(const Words& a){int best=0;for(int i=1;i<int(a.size());++i)if(value(a[i])>value(a[best]))best=i;return best;}
void numerical(const Words& a,const Words& b,int count){
    double error=0,norm=0;
    for(std::size_t i=0;i<a.size();++i){const double av=value(a[i]),bv=value(b[i]);error+=(av-bv)*(av-bv);norm+=bv*bv;}
    const double rel=std::sqrt(error/std::max(norm,1e-30));
    std::cout<<"teacher forced count="<<count<<" relative_l2="<<rel<<" winner="<<winner(a)<<'/'<<winner(b)<<std::endl;
    if(!std::isfinite(rel)||rel>.01||winner(a)!=winner(b)){
        throw std::runtime_error("DF2 long committed state differs from chronological verification");
    }
}
void prefill(target::TextDecoder& d,const std::vector<int>& ids){
    d.reset(ids.size());
    for(int i=0;i<int(ids.size());i+=4096)d.prefill(std::span(ids).subspan(i,std::min(4096,int(ids.size())-i)),i);
}
Words verify(target::TextDecoder& d,ExecutionContext& execution,DeviceBuffer& storage,std::span<const int> ids,int first,int col){
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMemcpyAsync(storage.p,ids.data(),ids.size()*sizeof(int),cudaMemcpyHostToDevice,execution.primary().stream));
    const auto result=d.verify_device_candidates(Tensor(storage.p,DType::I32,{int(ids.size())}),first);
    const auto all=logits(d,col);
    if(result.targets[col]!=winner(all))throw std::runtime_error("DF2 long mapped argmax differs from full vocabulary");
    return all;
}
struct Image{Words target,next;bool operator==(const Image&)const=default;};
std::vector<Image> exercise(target::TextDecoder& d,ExecutionContext& execution,const std::vector<int>& prompt,bool suffix){
    CUDA_CHECK(cudaSetDevice(0));DeviceBuffer storage(8*sizeof(int));
    std::vector<Image> images;
    // Deliberate accepted prefixes exercise state transactions regardless of
    // whether the native drafter would naturally produce each accepted count.
    for(int count=0;count<=8;++count){
        prefill(d,prompt);
        const int anchor=winner(logits(d,0));
        std::array<int,8> ids{anchor};
        for(int i=1;i<8;++i)ids[i]=(9707+i*7919)%target::Config::vocabulary;
        if(suffix)for(int i=std::max(1,count);i<8;++i)ids[i]=(ids[i]+17117)%target::Config::vocabulary;
        const auto target=verify(d,execution,storage,ids,prompt.size(),std::max(0,count-1));
        d.commit(count);
        const std::array next{count?winner(target):anchor};
        const auto after=verify(d,execution,storage,next,prompt.size()+count,0);
        d.commit(0);
        images.push_back({count?target:Words{},after});
        if(!suffix){
            prefill(d,prompt);
            Words serial;
            for(int i=0;i<count;++i){
                const std::array one{ids[i]};
                serial=verify(d,execution,storage,one,prompt.size()+i,0);d.commit(1);
            }
            if(count)numerical(target,serial,count);
            numerical(after,verify(d,execution,storage,next,prompt.size()+count,0),count);d.commit(0);
        }
        std::cout<<"PASS accepted="<<count<<" suffix="<<suffix<<std::endl;
    }
    return images;
}
}
int main(int argc,char** argv){try{
    const char* model=argc==3?argv[1]:std::getenv("NINFER_QWEN4_ARTIFACT");
    const char* ids=argc==3?argv[2]:std::getenv("NINFER_QWEN4_LONG_INPUT_IDS");
    if(!model||!ids){std::cout<<"SKIP: set NINFER_QWEN4_ARTIFACT and NINFER_QWEN4_LONG_INPUT_IDS\n";return 77;}
    int devices=0;
    if(cudaGetDeviceCount(&devices)!=cudaSuccess||devices<4){std::cout<<"SKIP: requires four CUDA devices\n";return 77;}
    std::ifstream in(ids);std::vector<int> prompt;for(int id;in>>id;)prompt.push_back(id);
    if(!in.eof()||prompt.size()!=85000)throw std::invalid_argument("requires actual85000 frozen IDs");
    ExecutionContext execution({0,1,2,3});artifact::Reader reader(model);
    const auto storage=target::projection_storage_for_weights(reader.identity().weights_id);
    artifact::Binder binder(reader,4);auto plan=target::bind_model(binder,false,storage,false,true,false,VisionDevice::Gpu,false,true);
    auto image=artifact::materialize(reader,plan.materialization,execution);
    std::vector<target::ModelView> weights;for(int r=0;r<4;++r)weights.push_back(target::model_view(plan.bindings,image,r,storage));
    std::vector<Image> eager;
    for(bool graph:{false,true}){
        target::TextDecoder d(weights,execution,262144,4096,graph,true,false,true,false,false,true,false,false,false,0,{},32768,false,true,nullptr,true,true);
        const auto observed=exercise(d,execution,prompt,false);
        if(graph && observed!=eager)throw std::runtime_error("actual85K eager/Graph full logits or accepted state differ");
        if(!graph)eager=observed;
        if(graph){
            if(exercise(d,execution,prompt,true)!=observed)throw std::runtime_error("rejected suffix changed accepted85K state");
            if(!d.graph_nodes())throw std::runtime_error("no Graph captured");
        }
    }
    std::cout<<"PASS actual85K external accepted0..8, rejected suffix, full logits/argmax, chronological state and eager/Graph reset\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
