#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "targets/qwen4_35b_a3b/impl/text_decoder.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <span>
#include <stdexcept>
#include <vector>

using namespace ninfer;
namespace target=ninfer::targets::qwen4_35b_a3b;
namespace {
using Words=std::vector<std::uint16_t>;
constexpr int chunk=1024,capacity=2176;

Words column(target::TextDecoder& decoder,int col){
    decoder.synchronize();
    const auto map=decoder.logit_token_ids();
    Words output(target::Config::vocabulary,0xff80);
    for(int rank=0;rank<4;++rank){
        CUDA_CHECK(cudaSetDevice(rank));
        const auto tensor=decoder.logits()[rank];
        std::vector<std::uint16_t> local(tensor.ne[0]);
        CUDA_CHECK(cudaMemcpy(local.data(),static_cast<const std::uint16_t*>(tensor.data)+col*tensor.ne[0],
            local.size()*sizeof(std::uint16_t),cudaMemcpyDeviceToHost));
        for(int row=0;row<tensor.ne[0];++row){
            const int token=map.empty()?rank*tensor.ne[0]+row:map[rank*tensor.ne[0]+row];
            output[token]=local[row];
        }
    }
    return output;
}
float value(std::uint16_t word){return std::bit_cast<float>(std::uint32_t(word)<<16);}
int winner(const Words& words){
    int best=0;
    for(int token=1;token<int(words.size());++token)if(value(words[token])>value(words[best]))best=token;
    return best;
}
void numerical(const Words& actual,const Words& expected,const char* label,int round){
    if(actual.size()!=expected.size())throw std::runtime_error("mixed speculation logit shape differs");
    double error=0,norm=0;
    for(std::size_t i=0;i<actual.size();++i){
        const double a=value(actual[i]),b=value(expected[i]);
        error+=(a-b)*(a-b);norm+=b*b;
    }
    const double l2=std::sqrt(error/std::max(norm,1e-30));
    if(!std::isfinite(l2) || l2>.01 || winner(actual)!=winner(expected))
        throw std::runtime_error(std::string(label)+" round="+std::to_string(round)+
            " teacher-forced relative_l2="+std::to_string(l2)+" winner="+
            std::to_string(winner(actual))+"/"+std::to_string(winner(expected)));
    std::cout<<"PASS "<<label<<" round="<<round<<" relative_l2="<<l2<<'\n'<<std::flush;
}
int prefill(target::TextDecoder& decoder,std::span<const int> prompt){
    decoder.reset(prompt.size());
    decoder.set_proposal_vocabulary(prompt);
    for(int first=0;first<int(prompt.size());first+=chunk){
        const int count=std::min(chunk,int(prompt.size())-first);
        const auto ids=prompt.subspan(first,count);
        decoder.prefill(ids,first);
        std::vector<int> shifted;
        shifted.reserve(count);
        for(int i=1;i<count;++i)shifted.push_back(ids[i]);
        shifted.push_back(first+count<int(prompt.size())?prompt[first+count]:winner(column(decoder,0)));
        decoder.prefill_mtp(shifted,first);
        if(first+count==int(prompt.size()))return shifted.back();
    }
    throw std::runtime_error("empty mixed speculation prompt");
}
Words target_probe(target::TextDecoder& decoder,int anchor,int frontier){
    const std::array input{anchor};
    decoder.verify(input,frontier);
    const auto result=column(decoder,0);
    decoder.commit(0);
    return result;
}
struct Round {
    bool native;
    int width,accepted;
};
// Deliberate acceptance frontiers are state-transition tests, independent of
// a drafter's accuracy. Both routes consume exactly these target input IDs.
constexpr std::array rounds{
    Round{false,8,8},Round{true,5,1},Round{false,8,1},Round{true,5,5},
    Round{false,8,2},Round{false,8,3},Round{false,8,4},Round{true,5,2},
    Round{false,8,5},Round{false,8,6},Round{false,8,7},
    Round{false,7,7},Round{false,8,8},Round{true,5,5}};
struct Observation {
    std::vector<int> candidates,proposals,targets;
    int bonus;
    Words target,aligned,next;
    bool operator==(const Observation&)const=default;
};
std::vector<Observation> mixed(target::TextDecoder& decoder,ExecutionContext& execution,
                               std::span<const int> prompt,bool device_input,bool rejected_suffix,
                               bool collect_alignment=true){
    int anchor=prefill(decoder,prompt),frontier=prompt.size();
    CUDA_CHECK(cudaSetDevice(0));DeviceBuffer external(8*sizeof(int));
    // Record a complete external verifier and retire none of its rows. The
    // following real round must still see exactly the original target state.
    std::array<int,8> rejected{anchor};
    for(int row=1;row<8;++row)rejected[row]=(9707+row*7919)%target::Config::vocabulary;
    decoder.verify(rejected,frontier);
    decoder.commit(0);
    std::vector<Observation> result;
    for(int step=0;step<int(rounds.size());++step){
        const auto round=rounds[step];
        decoder.begin_mtp_drafts();
        std::vector<int> candidates{anchor},proposals,targets;
        if(round.native){
            const auto verified=decoder.propose_and_verify(anchor,4);
            proposals=verified.proposals;targets=verified.targets;
            if(proposals.size()!=4 || targets.size()!=5)
                throw std::runtime_error("mixed speculation changed the native MTP4 window");
            candidates.insert(candidates.end(),proposals.begin(),proposals.end());
        }else{
            for(int i=1;i<round.width;++i)candidates.push_back((9707+step*157+i*7919)%target::Config::vocabulary);
            if(rejected_suffix)for(int i=round.accepted;i<round.width;++i)
                candidates[i]=(candidates[i]+17117)%target::Config::vocabulary;
            if(device_input){
                CUDA_CHECK(cudaSetDevice(0));
                CUDA_CHECK(cudaMemcpyAsync(external.p,candidates.data(),candidates.size()*sizeof(int),
                    cudaMemcpyHostToDevice,execution.primary().stream));
                const auto verified=decoder.verify_device_candidates(Tensor(external.p,DType::I32,{round.width}),frontier);
                if(verified.proposals!=std::vector<int>(candidates.begin()+1,candidates.end()))
                    throw std::runtime_error("device verification changed published proposal IDs");
                targets=verified.targets;
            }else decoder.verify(candidates,frontier);
            if(!device_input)targets=decoder.greedy_ids();
        }
        // Read the preceding frontier's anchor distribution as part of the
        // next real verification. An extra target probe here would overwrite
        // the MTP seed logits needed by that next native proposal.
        if(step)result.back().next=column(decoder,0);
        const auto target=column(decoder,round.accepted-1);
        const int bonus=winner(target);
        std::vector<int> shifted(candidates.begin()+1,candidates.begin()+round.accepted);
        shifted.push_back(bonus);
        // Exercise deferred alignment even when the next proposer is external.
        // The no-readback pass lets the next real proposal/verification retire
        // alignment; no diagnostic synchronization separates the two graphs.
        const bool history_only=!collect_alignment && step+1<int(rounds.size()) && !rounds[step+1].native;
        decoder.commit_and_align_mtp(shifted,step%2==0,{},history_only);
        const auto aligned=collect_alignment?column(decoder,0):Words{};
        frontier+=round.accepted;
        // Rejected rows are intentionally excluded from the comparison image.
        candidates.resize(round.accepted);targets.resize(round.accepted);
        result.push_back({std::move(candidates),std::move(proposals),std::move(targets),bonus,target,aligned,{}});
        anchor=bonus;
    }
    result.back().next=target_probe(decoder,anchor,frontier);
    return result;
}
void teacher_forced(target::TextDecoder& decoder,std::span<const int> prompt,
                    const std::vector<Observation>& expected){
    (void)prefill(decoder,prompt);
    int frontier=prompt.size();
    for(int step=0;step<int(rounds.size());++step){
        const auto& round=expected[step];
        Words last;
        for(int i=0;i<int(round.candidates.size());++i){
            const std::array id{round.candidates[i]};
            decoder.prefill(id,frontier++);
            last=column(decoder,0);
            const std::array shifted{i+1<int(round.candidates.size())?round.candidates[i+1]:round.bonus};
            decoder.prefill_mtp(shifted,frontier-1);
        }
        numerical(round.target,last,"target committed frontier",step);
        numerical(round.aligned,column(decoder,0),"MTP full-history alignment",step);
        numerical(round.next,target_probe(decoder,round.bonus,frontier),"subsequent target",step);
    }
}
// Force accepted lengths independently of draft accuracy. The first external
// commit maintains only MTP history. The next must restore the complete seed
// for a real MTP4 step, including the target bonus at the end of each prefix.
struct SwitchReference {
    std::array<std::array<int,8>,2> inputs;
    std::array<target::SpeculativeVerification,2> external;
    Words seed;
    target::SpeculativeVerification native;
    std::array<Words,5> logits;
};

void mixed_batch(std::span<const target::ModelView> weights,ExecutionContext& execution,
                 std::span<const int> fixture,bool optimized){
    using Decoder=target::TextDecoder;
    constexpr int lanes=8,width=8;
    std::array<std::unique_ptr<Decoder>,lanes> owners;
    std::array<Decoder*,lanes> decoders{};
    std::array<SwitchReference,lanes> reference;
    CUDA_CHECK(cudaSetDevice(execution.primary().device));
    DeviceBuffer storage(lanes*width*sizeof(int));
    const auto stage=[&](int i,int step){
        const auto& ids=reference[i].inputs[step];
        auto* dst=static_cast<int*>(storage.p)+width*i;
        CUDA_CHECK(cudaSetDevice(execution.primary().device));
        CUDA_CHECK(cudaMemcpyAsync(dst,ids.data(),width*sizeof(int),cudaMemcpyHostToDevice,execution.primary().stream));
        return Tensor(dst,DType::I32,{width});
    };
    const auto count=[](int i,int step){return step==0?i+1:lanes-i;};
    const auto shifted=[](const target::SpeculativeVerification& result,int n){
        if(result.proposals.size()!=7 || result.targets.size()!=8)
            throw std::runtime_error("C8 external verifier changed its window");
        std::vector<int> ids(result.proposals.begin(),result.proposals.begin()+n-1);
        ids.push_back(result.targets[n-1]);
        return ids;
    };

    // Release the isolated graphs before constructing the shared batch.
    // Prefixes fit in one chunk, so both paths use the same prefill partition.
    const auto create=[&](const Decoder* shared){
        return std::make_unique<Decoder>(weights,execution,1024,256,true,true,optimized,
            false,false,false,true,false,false,false,0,RamKvOptions{},32768,false,true,shared);
    };
    {
        auto isolated=create(nullptr);
        auto& decoder=*isolated;
        for(int lane=0;lane<lanes;++lane){
            auto& ref=reference[lane];
            int frontier=160+lane;
            int anchor=prefill(decoder,fixture.first(frontier));
            for(int step=0;step<2;++step){
                auto& input=ref.inputs[step];
                input[0]=anchor;
                for(int row=1;row<width;++row)
                    input[row]=(9707+lane*137+step*157+row*7919)%target::Config::vocabulary;
                decoder.begin_mtp_drafts();
                auto& result=ref.external[step];
                result=decoder.verify_device_candidates(stage(lane,step),frontier);
                const int n=count(lane,step);
                const auto ids=shifted(result,n);
                if(!std::equal(result.proposals.begin(),result.proposals.end(),input.begin()+1))
                    throw std::runtime_error("C8 isolated verifier changed the staged proposals");
                decoder.commit_and_align_mtp(ids,true,{},step==0);
                frontier+=n;
                anchor=ids.back();
            }
            ref.seed=column(decoder,0);
            decoder.begin_mtp_drafts();
            ref.native=decoder.propose_and_verify(anchor,4);
            if(ref.native.proposals.size()!=4 || ref.native.targets.size()!=5)
                throw std::runtime_error("C8 isolated MTP4 changed its window");
            for(int col=0;col<5;++col)ref.logits[col]=column(decoder,col);
        }
    }
    std::array<int,lanes> anchors;
    for(int i=0;i<lanes;++i){
        owners[i]=create(decoders[0]);
        decoders[i]=owners[i].get();
        anchors[i]=prefill(*decoders[i],fixture.first(160+i));
    }
    for(int step=0;step<2;++step){
        std::array<Tensor,lanes> candidates;
        std::array<int,lanes> counts;
        std::array<std::vector<int>,lanes> ids;
        std::array<Decoder::ExternalAlignment,lanes> alignments{};
        for(int i=0;i<lanes;++i){
            if(anchors[i]!=reference[i].inputs[step][0] || !decoders[i]->can_pack_external())
                throw std::runtime_error("C8 external anchor or pack eligibility changed on lane "+std::to_string(i));
            decoders[i]->begin_mtp_drafts();
            candidates[i]=stage(i,step);
        }
        const auto batch=Decoder::verify_external_batch(decoders,candidates);
        for(int i=0;i<lanes;++i){
            const auto& expected=reference[i].external[step];
            if(batch[i].proposals!=expected.proposals || batch[i].targets!=expected.targets)
                throw std::runtime_error("C8 external IDs differ at step "+std::to_string(step)+" lane "+std::to_string(i));
            counts[i]=count(i,step);
            ids[i]=shifted(batch[i],counts[i]);
            anchors[i]=ids[i].back();
            alignments[i]={std::span<const int>(ids[i]),true,step==0};
        }
        Decoder::commit_external_batch(decoders,counts,[]{},alignments);
        decoders[0]->synchronize();
    }
    for(int i=0;i<lanes;++i){
        auto& decoder=*decoders[i];
        const auto& ref=reference[i];
        const auto lane=std::to_string(i);
        if(column(decoder,0)!=ref.seed)
            throw std::runtime_error("C8 MTP seed logits differ on lane "+lane);
        decoder.begin_mtp_drafts();
        const auto native=decoder.propose_and_verify(anchors[i],4);
        if(native.proposals!=ref.native.proposals || native.targets!=ref.native.targets)
            throw std::runtime_error("C8 native MTP4 proposals or targets differ on lane "+lane);
        for(int col=0;col<5;++col)if(column(decoder,col)!=ref.logits[col])
            throw std::runtime_error("C8 MTP4 target logits differ on lane "+lane+" column "+std::to_string(col));
    }
    std::cout<<"PASS C8 external8 history 1..8 and seed 8..1, exact native MTP4 proposals, targets and BF16 logits\n";
}
} // namespace

int main(int argc,char** argv){try{
    const char* artifact=argc==3?argv[1]:std::getenv("NINFER_QWEN4_ARTIFACT");
    const char* input_ids=argc==3?argv[2]:std::getenv("NINFER_QWEN4_INPUT_IDS");
    if(argc==1 && (!artifact || !input_ids))return 77;
    if(argc!=1 && argc!=3)throw std::invalid_argument("usage: ninfer_qwen4_mixed_speculation_test ARTIFACT FIXTURE_IDS");
    std::ifstream fixture(input_ids);std::vector<int> prompt;
    for(int id;fixture>>id;)prompt.push_back(id);
    if(prompt.size()!=2048 || !fixture.eof())throw std::runtime_error("mixed speculation needs the complete 2048-ID fixture");
    ExecutionContext execution({0,1,2,3});artifact::Reader reader(artifact);
    const auto storage=target::projection_storage_for_weights(reader.identity().weights_id);
    const bool hcx=target::hcx_w16_storage(storage);
    const bool optimized=std::getenv("NINFER_QWEN4_OPTIMIZED_HEAD")!=nullptr;
    artifact::Binder binder(reader,4);
    const auto plan=target::bind_model(binder,true,storage,false,hcx);
    auto image=artifact::materialize(reader,plan.materialization,execution);
    std::vector<target::ModelView> weights;
    for(int rank=0;rank<4;++rank)weights.push_back(target::model_view(plan.bindings,image,rank,storage));
    if(std::getenv("NINFER_QWEN4_C8")){
        if(!hcx)throw std::invalid_argument("C8 mixed speculation requires W16 weights");
        mixed_batch(weights,execution,prompt,optimized);
        return 0;
    }
    std::vector<Observation> expected;
    {
        target::TextDecoder decoder(weights,execution,capacity,chunk,false,true,optimized,false,false,false,hcx,
            false,false,false,0,{},32768,false,true);
        expected=mixed(decoder,execution,prompt,false,false);
        teacher_forced(decoder,prompt,expected);
    }
    {
        target::TextDecoder decoder(weights,execution,capacity,chunk,true,true,optimized,false,false,false,hcx,
            false,false,false,0,{},32768,false,true);
        if(mixed(decoder,execution,prompt,true,false)!=expected)
            throw std::runtime_error("mixed MTP4/external8 device Graph differs from eager host input");
        if(mixed(decoder,execution,prompt,true,true)!=expected)
            throw std::runtime_error("mixed MTP4/external8 rejected suffix or reset changed the next frontier");
        auto asynchronous=expected;
        for(auto& observation:asynchronous)observation.aligned.clear();
        if(mixed(decoder,execution,prompt,true,false,false)!=asynchronous)
            throw std::runtime_error("deferred external alignment changed the following native MTP4 seed or target frontier");
        if(!decoder.graph_nodes())throw std::runtime_error("mixed speculation did not capture CUDA Graphs");
    }
        std::cout<<"PASS external accepted0..8, native MTP4 accepted1/2/5, switches, reset, rejected suffix, eager/Graph and chronological teacher forcing\n";
    return 0;
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}}
