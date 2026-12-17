#include "targets/qwen4_35b_a3b/impl/text_decoder.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <tuple>
#include <vector>
#include <bit>

using namespace ninfer;
namespace target=ninfer::targets::qwen4_35b_a3b;
namespace {
std::vector<std::uint16_t> read(const Tensor& tensor){
    std::vector<std::uint16_t> out(tensor.numel());
    CUDA_CHECK(cudaMemcpy(out.data(),tensor.data,tensor.bytes(),cudaMemcpyDeviceToHost));return out;
}
void save(const std::filesystem::path& path,const std::vector<std::uint16_t>& data){
    std::ofstream stream(path,std::ios::binary);stream.write(reinterpret_cast<const char*>(data.data()),data.size()*2);
    if(!stream)throw std::runtime_error("cannot write Qwen4 decoder qualification output");
}
std::vector<std::uint16_t> column_logits(target::TextDecoder& decoder,int ranks,int column){
    std::vector<std::uint16_t> out;
    const auto map=decoder.logit_token_ids();
    if(!map.empty())out.assign(248320,0xff80);
    for(int r=0;r<ranks;++r){
        CUDA_CHECK(cudaSetDevice(r));const auto& tensor=decoder.logits()[r];
        const auto* last=static_cast<const std::uint16_t*>(tensor.data)+column*tensor.ne[0];
        if(map.empty()){
            const auto offset=out.size();out.resize(offset+tensor.ne[0]);
            CUDA_CHECK(cudaMemcpy(out.data()+offset,last,tensor.ne[0]*2,cudaMemcpyDeviceToHost));
        }else{
            std::vector<std::uint16_t> local(tensor.ne[0]);
            CUDA_CHECK(cudaMemcpy(local.data(),last,local.size()*2,cudaMemcpyDeviceToHost));
            for(int i=0;i<int(local.size());++i)if(local[i]!=0xff80)out[map[r*local.size()+i]]=local[i];
        }
    }
    return out;
}
std::vector<std::uint16_t> tail_logits(target::TextDecoder& decoder,int ranks){return column_logits(decoder,ranks,decoder.logits()[0].ne[1]-1);}
float value(std::uint16_t bits){return std::bit_cast<float>(std::uint32_t(bits)<<16);}
int winner(const std::vector<std::uint16_t>& logits){
    int best=0;for(std::size_t i=1;i<logits.size();++i)if(value(logits[i])>value(logits[best]))best=i;return best;
}
std::vector<std::int32_t> greedy(target::TextDecoder& decoder,int ranks){
    auto ids=decoder.greedy_ids();
    for(int column=0;column<int(ids.size());++column)
        if(ids[column]!=winner(column_logits(decoder,ranks,column)))
            throw std::runtime_error("Qwen4 distributed argmax differs from exact CPU vocabulary oracle");
    return ids;
}
void exact_gather(target::TextDecoder& decoder,int ranks){
    CUDA_CHECK(cudaSetDevice(0));const int count=decoder.logits()[0].ne[1];
    DeviceBuffer storage(248320ULL*count*2);Tensor full(storage.p,DType::BF16,{248320,count});
    decoder.gather_logits(full);decoder.synchronize();CUDA_CHECK(cudaSetDevice(0));const auto actual=read(full);
    for(int column=0;column<count;++column){
        const auto expected=column_logits(decoder,ranks,column);
        if(!std::equal(expected.begin(),expected.end(),actual.begin()+column*248320))
            throw std::runtime_error("Qwen4 gathered vocabulary differs from exact per-rank column oracle");
    }
}
void numerical(const std::vector<std::uint16_t>& actual,const std::vector<std::uint16_t>& expected,const std::string& label){
    if(actual.size()!=expected.size())throw std::runtime_error("Qwen4 state replay logit shapes differ");
    double error=0,reference=0;
    for(std::size_t i=0;i<actual.size();++i){const double a=value(actual[i]),b=value(expected[i]);error+=(a-b)*(a-b);reference+=b*b;}
    if(!std::isfinite(error) || error>reference*1e-4 || winner(actual)!=winner(expected))
        throw std::runtime_error(label+": accepted-prefix state differs from cold teacher forcing: relative_l2="+
            std::to_string(std::sqrt(error/reference))+", greedy="+std::to_string(winner(actual))+"/"+std::to_string(winner(expected)));
}

void test_tp2_aligned_draft(target::TextDecoder& decoder,const std::filesystem::path& output){
    constexpr int ranks=2,drafts=4;
    const std::vector<std::int32_t> prompt{248045,8948,198,9707,248046,198};
    const auto cold_start=[&](bool causal){
        decoder.reset(prompt.size(),causal);
        decoder.set_proposal_vocabulary(prompt);
        decoder.prefill(prompt,0);
        exact_gather(decoder,ranks);
        const int anchor=greedy(decoder,ranks).back();
        std::vector<std::int32_t> shifted(prompt.begin()+1,prompt.end());
        shifted.push_back(anchor);
        decoder.prefill_mtp(shifted,0);
        decoder.begin_mtp_drafts();
        return anchor;
    };
    const auto check_aligned_map=[&]{
        const auto span=decoder.logit_token_ids();
        const int width=decoder.logits()[0].ne[0];
        if(width<target::Config::aligned_proposal_tokens/ranks || width>=target::Config::vocabulary/ranks ||
           span.size()!=ranks*width)
            throw std::runtime_error("TP2 aligned draft rows exceed the bounded rank-local range");
        std::vector<bool> covered(target::Config::aligned_proposal_tokens);
        for(int rank=0;rank<ranks;++rank){
            const auto mapped=span.subspan(rank*width,width);
            for(int column=0;column<target::Config::aligned_proposal_tokens/ranks;++column){
                const int token=mapped[column];
                if(token<0 || token>=target::Config::aligned_proposal_tokens || covered[token] ||
                   target::Config::head_rank(token,ranks)!=rank)
                    throw std::runtime_error("TP2 aligned vocabulary does not map the original balanced prefix");
                covered[token]=true;
            }
        }
        if(std::find(covered.begin(),covered.end(),false)!=covered.end())
            throw std::runtime_error("TP2 aligned draft omitted a token from the prefix");
    };
    const int ordinary_anchor=cold_start(false);
    exact_gather(decoder,ranks);
    const auto ordinary_draft=tail_logits(decoder,ranks);
    const auto ordinary=decoder.propose_and_verify(ordinary_anchor,drafts);
    const std::array<std::int32_t,1> ordinary_alignment{ordinary.targets.front()};
    decoder.commit_and_align_mtp(ordinary_alignment,true);
    exact_gather(decoder,ranks);
    if(cold_start(true)!=ordinary_anchor || tail_logits(decoder,ranks)!=ordinary_draft)
        throw std::runtime_error("TP2 aligned draft changes the full first draft seed");
    std::ofstream ids(output/"tp2-aligned-draft.ids");
    for(int count=1;count<=drafts+1;++count){
        const int anchor=cold_start(true);
        const auto round=decoder.propose_and_verify(anchor,drafts);
        if(round.proposals.size()!=drafts || round.targets.size()!=drafts+1)
            throw std::runtime_error("TP2 aligned draft changes fixed MTP4 verifier width");
        exact_gather(decoder,ranks);
        std::vector<std::int32_t> candidates{anchor};
        candidates.insert(candidates.end(),round.proposals.begin(),round.proposals.end());
        std::vector<std::uint16_t> verified;
        for(int column=0;column<drafts+1;++column){
            const auto all=column_logits(decoder,ranks,column);
            verified.insert(verified.end(),all.begin(),all.end());
        }
        decoder.commit(0);
        if(cold_start(false)!=anchor)throw std::runtime_error("TP2 aligned draft changes the prefill target seed");
        decoder.verify(candidates,prompt.size());
        for(int column=0;column<drafts+1;++column){
            const auto all=column_logits(decoder,ranks,column);
            if(!std::equal(all.begin(),all.end(),verified.begin()+column*target::Config::vocabulary))
                throw std::runtime_error("TP2 causal drafts change the fixed-candidate target logits");
        }
        decoder.commit(0);
        if(cold_start(true)!=anchor)throw std::runtime_error("TP2 aligned draft cold anchor changed");
        const auto repeated=decoder.propose_and_verify(anchor,drafts);
        if(repeated.proposals!=round.proposals || repeated.targets!=round.targets)
            throw std::runtime_error("TP2 aligned draft cold repeat changed MTP IDs");
        const int next=round.targets[count-1];
        std::vector<std::int32_t> alignment(round.proposals.begin(),round.proposals.begin()+count-1);
        alignment.push_back(next);
        decoder.commit_and_align_mtp(alignment,true);
        check_aligned_map();
        const auto aligned=tail_logits(decoder,ranks);
        greedy(decoder,ranks);
        decoder.begin_mtp_drafts();
        const auto following=decoder.propose_and_verify(next,drafts);
        decoder.commit(0);
        for(auto id:following.proposals)ids<<id<<'\n';
        for(auto id:following.targets)ids<<id<<'\n';
        save(output/("tp2-aligned-draft-"+std::to_string(count)+".bf16"),aligned);
    }
    if(!ids)throw std::runtime_error("cannot save TP2 aligned draft IDs");
    std::cout<<"PASS TP2 balanced full target gather, fixed-candidate logits, all five aligned draft frontiers and reranked successor\n";
}

void test_ram_kv_eviction(target::TextDecoder& decoder,int chunk,int capacity,const RamKvOptions& ram,
                          const std::filesystem::path& output){
    const char* fixture=std::getenv("NINFER_QWEN4_INPUT_IDS");
    if(!fixture)throw std::invalid_argument("Qwen4 RAM KV eviction requires the 2048-token fixture");
    std::ifstream input(fixture);
    std::vector<std::int32_t> coding;
    for(std::int32_t id;input>>id;)coding.push_back(id);
    if(!input.eof() || coding.size()!=2048)
        throw std::invalid_argument("Qwen4 RAM KV eviction requires exactly 2048 fixture IDs");
    // Frontiers ending at offset 60 leave the next page outside committed
    // prefill. The decode reservation must cover all five target columns.
    const int frontier=((static_cast<int>(ram.gpu_tokens)+chunk+63)/64)*64+60;
    if(frontier+16>capacity)
        throw std::invalid_argument("Qwen4 RAM KV eviction requires logical capacity above the GPU window");
    std::vector<std::int32_t> prompt;
    prompt.reserve(frontier);
    for(int i=0;i<frontier;++i)prompt.push_back(coding[i%coding.size()]);
    constexpr int ranks=2,drafts=4;
    const auto run=[&](bool reject_first){
        const auto before=decoder.ram_transfer_bytes();
        decoder.reset(prompt.size());
        decoder.set_proposal_vocabulary(prompt);
        int anchor=-1;
        for(int start=0;start<frontier;){
            const int count=std::min(chunk,frontier-start);
            const auto ids=std::span(prompt);
            decoder.prefill(ids.subspan(start,count),start);
            const int end=start+count;
            if(end==frontier)anchor=decoder.greedy_ids().back();
            else anchor=prompt[end];
            std::vector<std::int32_t> shifted(ids.begin()+start+1,ids.begin()+end);
            shifted.push_back(anchor);
            decoder.prefill_mtp(shifted,start);
            start=end;
        }
        const auto prefill_transfers=decoder.ram_transfer_bytes()-before;
        if(prefill_transfers==0)
            throw std::runtime_error("Qwen4 RAM KV long prefill did not exercise eviction");

        int start=frontier;
        std::vector<std::int32_t> round_ids;
        std::vector<std::uint16_t> images;
        // Cover an anchor-only commit and maximum-width commit with the same
        // captured round mapping through proposal, verification and alignment.
        for(int count:{1,5}){
            const auto unmapped=decoder.ram_transfer_bytes();
            decoder.begin_mtp_drafts();
            const auto mapped=decoder.ram_transfer_bytes();
            if(count==1 && mapped==unmapped)
                throw std::runtime_error("Qwen4 RAM KV did not reserve the cross-page MTP4 lookahead");
            const auto round=decoder.propose_and_verify(anchor,drafts);
            if(round.proposals.size()!=drafts || round.targets.size()!=drafts+1)
                throw std::runtime_error("Qwen4 RAM KV MTP4 round has incorrect width");
            round_ids.insert(round_ids.end(),round.proposals.begin(),round.proposals.end());
            round_ids.insert(round_ids.end(),round.targets.begin(),round.targets.end());
            const auto verified=column_logits(decoder,ranks,count-1);
            images.insert(images.end(),verified.begin(),verified.end());
            std::vector<std::int32_t> shifted(round.proposals.begin(),round.proposals.begin()+count-1);
            anchor=round.targets[count-1];
            shifted.push_back(anchor);
            decoder.commit_and_align_mtp(shifted,true);
            decoder.synchronize();
            if(decoder.ram_transfer_bytes()!=mapped)
                throw std::runtime_error("Qwen4 RAM KV transferred pages inside an active MTP round");
            const auto aligned=tail_logits(decoder,ranks);
            images.insert(images.end(),aligned.begin(),aligned.end());
            start+=count;
        }

        std::array<std::int32_t,5> probe{anchor,8948,198,9707,248046};
        if(reject_first){
            const std::array<std::int32_t,5> unwanted{9707,248046,8948,248045,198};
            decoder.verify(unwanted,start);
            decoder.commit(0);
        }
        // Both arms verify the same-width span at the same frontier, keeping
        // residency, causal positions and arithmetic fixed across the probe.
        decoder.verify(probe,start);
        const auto following=tail_logits(decoder,ranks);
        decoder.commit(0);
        images.insert(images.end(),following.begin(),following.end());
        return std::tuple{round_ids,images,decoder.ram_transfer_bytes()-before};
    };
    const auto clean=run(false);
    if(run(true)!=clean)
        throw std::runtime_error("Qwen4 RAM KV changed the committed continuation after rejecting a verifier block");
    save(output/"ram-kv-evicted-round-logits.bf16",std::get<1>(clean));
    std::ofstream ids(output/"ram-kv-evicted-round.ids");
    for(auto id:std::get<0>(clean))ids<<id<<'\n';
    if(!ids)throw std::runtime_error("cannot write Qwen4 RAM KV round IDs");
    std::cout<<"PASS Qwen4 evicted RAM KV MTP4 round, anchor/full commit and exact zero rollback"
             <<" input="<<frontier<<" window="<<ram.gpu_tokens<<" transfer_bytes="<<std::get<2>(clean)<<'\n';
}
}
int main(){
    const char* artifact_path=std::getenv("NINFER_QWEN4_ARTIFACT");
    const char* width=std::getenv("NINFER_QWEN4_RANKS");const char* directory=std::getenv("NINFER_QWEN4_QUALIFICATION_OUT");
    if(!artifact_path || !width || !directory)return 77;
    try{
        const int ranks=std::stoi(width);if(ranks!=2 && ranks!=4)throw std::invalid_argument("Qwen4 text qualification needs two/four ranks");
        const char* capacity_option=std::getenv("NINFER_QWEN4_CAPACITY");
        const int capacity=capacity_option?std::stoi(capacity_option):(ranks==2?262144:1048576);
        std::vector<int> ids(ranks);for(int r=0;r<ranks;++r)ids[r]=r;ExecutionContext execution(ids);
        artifact::Reader reader(artifact_path);
        const auto storage=target::projection_storage_for_weights(reader.identity().weights_id);
        const bool hcx=std::getenv("NINFER_QWEN4_HCX_W16")!=nullptr;
        if(hcx && !target::hcx_w16_storage(storage))
            throw std::invalid_argument("W16 hyper-connection qualification requires the HCX W16 draft artifact");
        const char* chunk_option=std::getenv("NINFER_QWEN4_PREFILL_CHUNK");
        const int chunk=chunk_option?std::stoi(chunk_option):1024;
        const bool graphs=std::getenv("NINFER_QWEN4_GRAPHS")!=nullptr,fast=std::getenv("NINFER_QWEN4_FAST")!=nullptr;
        const bool draft_dense=std::getenv("NINFER_QWEN4_MTP4_DRAFT_DENSE_ATTENTION")!=nullptr;
        const bool short_dense=std::getenv("NINFER_QWEN4_SHORT_DENSE_ATTENTION")!=nullptr;
        const bool target_dense=std::getenv("NINFER_QWEN4_MTP4_TARGET_DENSE_ATTENTION")!=nullptr;
        const bool overlap=ranks==4 && graphs && fast;
        const bool optimized=std::getenv("NINFER_QWEN4_OPTIMIZED_HEAD")!=nullptr;
        RamKvOptions ram;
        if(const char* value=std::getenv("NINFER_QWEN4_RAM_KV_GPU_TOKENS"))
            ram.gpu_tokens=std::stoul(value);
        if(const char* value=std::getenv("NINFER_QWEN4_RAM_KV_BUDGET_BYTES"))
            ram.budget_bytes=std::stoull(value);
        const bool evict=std::getenv("NINFER_QWEN4_RAM_KV_EVICTION")!=nullptr;
        const bool tp2_storage=storage==target::ProjectionStorage::Bf16 ||
            storage==target::ProjectionStorage::VoltaW8RowK8 || storage==target::ProjectionStorage::VoltaW8N8K16 ||
            storage==target::ProjectionStorage::VoltaW8N8K16PackedW13 ||
            storage==target::ProjectionStorage::VoltaW8N8K16PackedW13DraftW2 ||
            storage==target::ProjectionStorage::VoltaHcxW16Draft;
        if((evict && !ram.gpu_tokens) || (ram.gpu_tokens &&
           (ranks!=2 || draft_dense || target_dense || !tp2_storage ||
            ram.gpu_tokens%64 || ram.gpu_tokens<RamKvOptions::minimum_window(chunk) || ram.gpu_tokens>capacity ||
            !ram.budget_bytes)))
            throw std::invalid_argument("Qwen4 RAM KV qualification requires a TP2 artifact and page-aligned window");
        if(ram.gpu_tokens){
            const auto plan=target::plan_decoder_memory(ranks,capacity,chunk,true,short_dense,false,false,hcx,false,false,
                                                        false,0,fast,ram,optimized);
            if(plan.ram_archive>ram.budget_bytes/ranks)
                throw std::invalid_argument("Qwen4 RAM KV qualification exceeds its host archive budget");
        }
        artifact::Binder binder(reader,ranks);auto plan=target::bind_model(binder,true,storage,false,hcx);
        auto image=artifact::materialize(reader,plan.materialization,execution);
        std::vector<target::ModelView> weights;
        for(int r=0;r<ranks;++r)weights.push_back(target::model_view(plan.bindings,image,r,storage));
        target::TextDecoder decoder(weights,execution,capacity,chunk,graphs,fast,
            optimized,short_dense || draft_dense || target_dense,
            overlap,false,hcx,draft_dense,target_dense,false,0,ram);
        std::cout<<"Qwen4 real decoder runtime bytes/rank="<<decoder.bytes_per_rank()<<" context="<<capacity<<'\n'<<std::flush;
        const std::vector<std::int32_t> tokens{248045,8948,198,9707,248046,198};
        const std::filesystem::path output(directory);std::filesystem::create_directories(output);
        if(evict){
            test_ram_kv_eviction(decoder,chunk,capacity,ram,output);
            if(graphs && decoder.graph_nodes()==0)
                throw std::runtime_error("Qwen4 evicted RAM KV qualification did not capture Graphs");
            return 0;
        }
        if(ranks==2 && hcx && optimized){
            test_tp2_aligned_draft(decoder,output);
            if(graphs && decoder.graph_nodes()==0)
                throw std::runtime_error("TP2 aligned draft did not capture Graphs");
        }
        const bool state_trace=std::getenv("NINFER_QWEN4_STATE_TRACE")!=nullptr;
        auto trace_main=[&](const std::string& phase){
            if(!state_trace)return;
            decoder.set_observer([&,phase](int layer,std::string_view stage,std::span<const Tensor> images){
                decoder.synchronize();CUDA_CHECK(cudaSetDevice(0));
                save(output/(phase+"-"+std::string(stage)+"-"+std::to_string(layer)+".a16"),read(images[0]));
            });
        };
        decoder.reset(hcx?tokens.size():0);
        decoder.set_observer([&](int layer,std::string_view stage,std::span<const Tensor> images){
            decoder.synchronize();CUDA_CHECK(cudaSetDevice(0));
            save(output/(std::string(stage)+"-"+std::to_string(layer)+".a16"),read(images[0]));
            if(stage.starts_with("gdn-") || stage.starts_with("attn-"))for(int r=1;r<ranks;++r){
                CUDA_CHECK(cudaSetDevice(r));
                save(output/(std::string(stage)+"-"+std::to_string(layer)+"-rank"+std::to_string(r)+".a16"),read(images[r]));
            }
        });
        decoder.prefill(tokens,0);
        decoder.set_observer({});
        auto logits=tail_logits(decoder,ranks);
        greedy(decoder,ranks);
        exact_gather(decoder,ranks);
        save(output/"prefill-tail-logits.bf16",logits);
        CUDA_CHECK(cudaSetDevice(0));const auto hidden=read(decoder.hidden()[0]);save(output/"prefill-hidden.a16",hidden);
        for(int r=1;r<ranks;++r){CUDA_CHECK(cudaSetDevice(r));if(read(decoder.hidden()[r])!=hidden)throw std::runtime_error("Qwen4 replicated HC residuals differ across ranks");}
        auto shifted=tokens;shifted.erase(shifted.begin());shifted.push_back(winner(logits));
        decoder.prefill_mtp(shifted,0);save(output/"mtp-prefill-tail-logits.bf16",tail_logits(decoder,ranks));
        decoder.reset(hcx?tokens.size():0);decoder.verify(tokens,0);
        greedy(decoder,ranks);
        exact_gather(decoder,ranks);
        const auto verify_logits=tail_logits(decoder,ranks);save(output/"verify-tail-logits.bf16",verify_logits);
        for(int r=0;r<ranks;++r){CUDA_CHECK(cudaSetDevice(r));if(read(decoder.hidden()[r]).size()!=tokens.size()*8192)throw std::runtime_error("Qwen4 verification loses complete HC hidden taps");}
        decoder.commit(0);
        // Zero acceptance must restore the same empty semantic frontier. Main
        // speculative KV may remain allocated but cannot become causally visible.
        decoder.prefill(tokens,0);const auto restored=tail_logits(decoder,ranks);
        if(restored!=logits)throw std::runtime_error("zero accepted candidates change committed main-text state");
        save(output/"zero-accepted-tail-logits.bf16",restored);
        if(ranks==4 && std::getenv("NINFER_QWEN4_FAST") && std::getenv("NINFER_QWEN4_GRAPHS")){
            const auto two_rounds=[&](bool continuing){
                decoder.reset(hcx?tokens.size():0);decoder.prefill(tokens,0);
                const int anchor=greedy(decoder,ranks).back();
                auto input=tokens;input.erase(input.begin());input.push_back(anchor);
                decoder.prefill_mtp(input,0);
                decoder.begin_mtp_drafts();
                const auto first=decoder.propose_and_verify(anchor,4);
                std::size_t accepted=0;
                while(accepted<first.proposals.size() && first.proposals[accepted]==first.targets[accepted])
                    ++accepted;
                const int bonus=first.targets[accepted];
                std::vector<std::int32_t> alignment(first.proposals.begin(),first.proposals.begin()+accepted);
                alignment.push_back(bonus);
                decoder.commit_and_align_mtp(alignment,continuing);
                decoder.begin_mtp_drafts();
                const auto next=decoder.propose_and_verify(bonus,4);
                return std::tuple{next.proposals,next.targets,tail_logits(decoder,ranks)};
            };
            const auto synchronous=two_rounds(false);
            if(two_rounds(true)!=synchronous)
                throw std::runtime_error("deferred Qwen4 alignment changed the next proposals or verifier logits");
            std::cout<<"deferred TP4 MTP alignment and next verification exact PASS\n"<<std::flush;
        }
        if(target_dense){
            const char* fixture=std::getenv("NINFER_QWEN4_INPUT_IDS");
            if(!fixture)throw std::invalid_argument("target dense attention needs the actual 2048-input fixture");
            std::ifstream input(fixture);
            std::vector<std::int32_t> prompt;
            for(std::int32_t id;input>>id;)prompt.push_back(id);
            if(!input.eof() || prompt.size()!=2048 || chunk<1024)
                throw std::invalid_argument("target dense attention needs 2048 fixture IDs and a chunk of at least 1024");
            const auto prefill=[&]{
                decoder.reset(prompt.size());
                const auto ids=std::span(prompt);
                decoder.prefill(ids.first(1024),0);
                decoder.prefill(ids.last(1024),1024);
            };
            const auto seed_draft=[&](int anchor){
                auto draft_input=prompt;
                draft_input.erase(draft_input.begin());
                draft_input.push_back(anchor);
                const auto ids=std::span(draft_input);
                // Reconstruct both prompt chunks with their aligned draft input.
                decoder.reset(prompt.size());
                decoder.prefill(std::span(prompt).first(1024),0);
                decoder.prefill_mtp(ids.first(1024),0);
                decoder.prefill(std::span(prompt).last(1024),1024);
                decoder.prefill_mtp(ids.last(1024),1024);
                decoder.begin_mtp_drafts();
                return decoder.propose_and_verify(anchor,4);
            };
            prefill();
            const int anchor=winner(tail_logits(decoder,ranks));
            const auto expected=seed_draft(anchor);
            if(expected.proposals.size()!=4 || expected.targets.size()!=5)
                throw std::runtime_error("target attention state test needs four draft IDs and five target rows");
            std::vector<std::int32_t> candidates{anchor};
            candidates.insert(candidates.end(),expected.proposals.begin(),expected.proposals.end());
            decoder.commit(0);
            for(int count=1;count<=5;++count){
                const auto round=seed_draft(anchor);
                if(round.proposals!=expected.proposals || round.targets!=expected.targets)
                    throw std::runtime_error("target dense verification changed after request reset");
                const auto hot=column_logits(decoder,ranks,count-1);
                const int next=winner(hot);
                std::vector<std::int32_t> alignment(candidates.begin()+1,candidates.begin()+count);
                alignment.push_back(next);
                decoder.commit_and_align_mtp(alignment);
                const auto draft=tail_logits(decoder,ranks);
                const std::array<std::int32_t,1> probe{next};
                decoder.verify(probe,prompt.size()+count);
                const auto following=tail_logits(decoder,ranks);
                decoder.commit(0);
                decoder.verify(probe,prompt.size()+count);
                if(tail_logits(decoder,ranks)!=following)
                    throw std::runtime_error("target dense rollback changed a committed prefix");
                decoder.commit(0);
                prefill();
                for(int offset=0;offset<count;++offset){
                    const std::array<std::int32_t,1> word{candidates[offset]};
                    decoder.verify(word,prompt.size()+offset);
                    decoder.commit(1);
                }
                const auto label="target dense MTP4 frontier "+std::to_string(count);
                numerical(hot,tail_logits(decoder,ranks),label+" verifier");
                decoder.verify(probe,prompt.size()+count);
                numerical(following,tail_logits(decoder,ranks),label+" subsequent verifier");
                decoder.commit(0);
                // Replay the licensed prefix through the same commit interface.
                (void)seed_draft(anchor);
                decoder.commit_and_align_mtp(alignment);
                if(tail_logits(decoder,ranks)!=draft)
                    throw std::runtime_error(label+" changed draft alignment after reset");
            }
            std::cout<<"PASS actual 2048 input, all five target dense MTP4 frontiers, serial verifier and rollback\n";
            return 0;
        }
        std::vector<int> draft_windows=hcx?std::vector{4}:std::vector{4,5};
        if(const char* requested=std::getenv("NINFER_QWEN4_DRAFTS")){
            const int drafts=std::stoi(requested);
            if((drafts!=4 && drafts!=5) || (hcx && drafts!=4))
                throw std::invalid_argument("Qwen4 W16 state qualification requires MTP4");
            draft_windows={drafts};
        }
        for(int drafts:draft_windows){
            decoder.reset(hcx?tokens.size():0);decoder.prefill(tokens,0);const int base=greedy(decoder,ranks).back();
            shifted=tokens;shifted.erase(shifted.begin());shifted.push_back(base);decoder.prefill_mtp(shifted,0);
            decoder.begin_mtp_drafts();std::vector<std::int32_t> proposed{greedy(decoder,ranks).back()};
            for(int i=1;i<drafts;++i){decoder.draft_mtp(proposed.back());proposed.push_back(greedy(decoder,ranks).back());}
            std::vector<std::int32_t> candidates{base};candidates.insert(candidates.end(),proposed.begin(),proposed.end());
            trace_main("mtp"+std::to_string(drafts)+"-verify");
            decoder.verify(candidates,tokens.size());
            decoder.set_observer({});
            const auto target_ids=greedy(decoder,ranks);
            int accepted=0;for(;accepted<drafts;++accepted)if(proposed[accepted]!=target_ids[accepted])break;
            const auto hot_main=column_logits(decoder,ranks,accepted);
            if(state_trace)std::cout<<"MTP"<<drafts<<" trace accepted="<<accepted<<" base="<<base<<" bonus="<<target_ids[accepted]<<'\n'<<std::flush;
            const int bonus=target_ids[accepted];
            std::vector<std::int32_t> aligned(proposed.begin(),proposed.begin()+accepted);aligned.push_back(bonus);
            decoder.commit_and_align_mtp(aligned);const auto hot=tail_logits(decoder,ranks);
            save(output/("mtp"+std::to_string(drafts)+"-aligned-tail-logits.bf16"),hot);
            std::vector<std::int32_t> complete=tokens;complete.insert(complete.end(),candidates.begin(),candidates.begin()+accepted+1);
            decoder.reset(hcx?tokens.size():0);trace_main("mtp"+std::to_string(drafts)+"-cold");decoder.prefill(complete,0);decoder.set_observer({});
            numerical(hot_main,tail_logits(decoder,ranks),"MTP"+std::to_string(drafts)+" natural main acceptance");
            shifted=complete;shifted.erase(shifted.begin());shifted.push_back(bonus);
            decoder.prefill_mtp(shifted,0);numerical(hot,tail_logits(decoder,ranks),"MTP"+std::to_string(drafts)+" natural acceptance");
            std::cout<<"native MTP"<<drafts<<" accepted="<<accepted<<" bonus="<<bonus<<" teacher-forced replay PASS\n"<<std::flush;
            if(overlap && drafts==4){
                // Reject a device T5 round with GDN records, then issue the
                // same window through the snapshot route.
                decoder.reset(hcx?tokens.size():0);decoder.prefill(tokens,0);
                shifted=tokens;shifted.erase(shifted.begin());shifted.push_back(base);decoder.prefill_mtp(shifted,0);
                decoder.begin_mtp_drafts();
                const auto recorded_round=decoder.propose_and_verify(base,drafts);
                const auto recorded_tail=tail_logits(decoder,ranks);
                decoder.commit(0);
                decoder.verify(candidates,tokens.size());
                if(recorded_round.proposals!=proposed || recorded_round.targets!=target_ids ||
                    tail_logits(decoder,ranks)!=recorded_tail)
                    throw std::runtime_error("zero acceptance of recorded GDN changes the next snapshot");
                decoder.commit(0);
            }
            // Force each legal publication frontier, independently of this
            // fixture's natural acceptance. This covers full acceptance and
            // every raw-key/PLE/convolution/GDN snapshot boundary.
            for(int count=1;count<=drafts+1;++count){
                decoder.reset(hcx?tokens.size():0);decoder.prefill(tokens,0);
                shifted=tokens;shifted.erase(shifted.begin());shifted.push_back(base);decoder.prefill_mtp(shifted,0);
                decoder.begin_mtp_drafts();
                const auto device_round=decoder.propose_and_verify(base,drafts);
                if(device_round.proposals!=proposed || device_round.targets!=target_ids)
                    throw std::runtime_error("Qwen4 device proposal/verification IDs differ from serial teacher forcing");
                const auto hot_main=column_logits(decoder,ranks,count-1);
                const int next=winner(hot_main);
                std::vector<std::int32_t> alignment(candidates.begin()+1,candidates.begin()+count);
                alignment.push_back(next);decoder.commit_and_align_mtp(alignment);
                const auto hot_mtp=tail_logits(decoder,ranks);
                complete=tokens;complete.insert(complete.end(),candidates.begin(),candidates.begin()+count);
                const auto label="MTP"+std::to_string(drafts)+" frontier "+std::to_string(count);
                // Read every forced committed GDN frontier on a subsequent
                // target step. Rejecting that step must leave the preceding
                // state intact even when both snapshot banks have been used.
                const std::array<std::int32_t,1> probe{next};
                decoder.verify(probe,complete.size());const auto hot_next=tail_logits(decoder,ranks);
                decoder.commit(0);
                decoder.verify(probe,complete.size());
                if(tail_logits(decoder,ranks)!=hot_next)
                    throw std::runtime_error(label+" zero acceptance changes the preceding committed state");
                decoder.commit(1);
                decoder.reset(hcx?tokens.size():0);decoder.prefill(complete,0);numerical(hot_main,tail_logits(decoder,ranks),label+" main");
                shifted=complete;shifted.erase(shifted.begin());shifted.push_back(next);decoder.prefill_mtp(shifted,0);
                numerical(hot_mtp,tail_logits(decoder,ranks),label+" draft");
                decoder.prefill(probe,complete.size());numerical(hot_next,tail_logits(decoder,ranks),label+" next main step");
            }
            std::cout<<"native MTP"<<drafts<<" all "<<drafts+1<<" publication frontiers/cold main and MTP replay PASS\n"<<std::flush;
        }
        auto exact_prefill_carrier=[&](const std::vector<std::int32_t>& coding){
            if(!fast || chunk<int(coding.size()))return;
            // Observation requires complete per-rank residuals and executes
            // the replicated route. Compare that complete carrier directly
            // with every rank's published row-owned prefill image.
            decoder.reset(hcx?coding.size():0);
            decoder.set_observer([](int,std::string_view,std::span<const Tensor>){});
            decoder.prefill(coding,0);CUDA_CHECK(cudaSetDevice(0));
            const auto reference=read(decoder.hidden()[0]);
            const auto logits=tail_logits(decoder,ranks);
            auto shifted=coding;
            shifted.erase(shifted.begin());
            shifted.push_back(winner(logits));
            decoder.set_observer({});
            decoder.prefill_mtp(shifted,0);
            const auto draft_logits=tail_logits(decoder,ranks);
            decoder.reset(hcx?coding.size():0);decoder.set_observer({});decoder.prefill(coding,0);
            for(int r=0;r<ranks;++r){
                CUDA_CHECK(cudaSetDevice(r));
                if(read(decoder.hidden()[r])!=reference)
                    throw std::runtime_error("row-owned prefill changed the complete main hidden carrier");
            }
            if(tail_logits(decoder,ranks)!=logits)
                throw std::runtime_error("row-owned prefill changed replicated-route tail logits");
            decoder.prefill_mtp(shifted,0);
            if(tail_logits(decoder,ranks)!=draft_logits)
                throw std::runtime_error("row-owned prefill changed replicated-route MTP seed logits");
            std::cout<<"actual "<<coding.size()<<"-input row-owned/replicated full hidden and main/MTP logits exact PASS\n"<<std::flush;
        };
        // Actual-2K cold prefill across the wide-T route and the accurate
        // narrow route must preserve the represented main-state frontier.
        if(const char* fixture=std::getenv("NINFER_QWEN4_INPUT_IDS")){
            std::ifstream input(fixture);std::vector<std::int32_t> coding;std::int32_t id;
            while(input>>id)coding.push_back(id);
            if(!input.eof() || coding.size()!=2048)throw std::runtime_error("prefill qualification requires 2048 saved IDs");
            if(short_dense && ranks==2){
                // Adjacent frontiers share a graph envelope but have distinct
                // native/head-local query partitions. Compare every column
                // with serial teacher forcing, retaining the same KV/state.
                auto boundary_tokens=coding;
                boundary_tokens.insert(boundary_tokens.end(),coding.begin(),coding.begin()+8);
                for(int frontier:{2049,2050,2051}){
                    const auto prefix=std::span(boundary_tokens).first(frontier);
                    const auto candidates=std::span(boundary_tokens).subspan(frontier,5);
                    decoder.reset(frontier);decoder.prefill(prefix,0);
                    decoder.verify(candidates,frontier);
                    std::array<std::vector<std::uint16_t>,5> verified;
                    for(int i=0;i<5;++i)verified[i]=column_logits(decoder,ranks,i);
                    decoder.commit(0);
                    decoder.reset(frontier);decoder.prefill(prefix,0);
                    for(int i=0;i<5;++i){
                        decoder.verify(candidates.subspan(i,1),frontier+i);
                        numerical(verified[i],tail_logits(decoder,ranks),
                            "TP2 head-local boundary "+std::to_string(frontier+i));
                        decoder.commit(1);
                    }
                }
                std::cout<<"TP2 native/head-local boundary, changed-input Graph and serial verification PASS\n"<<std::flush;
            }
            exact_prefill_carrier(coding);
            std::vector<std::uint16_t> baseline,baseline_next;int anchor=-1;
            // Include a single actual-2K chunk when the supplied capacity
            // permits it; 511 also exercises unequal HC token shards.
            std::vector<int> tiles{1024,511,256,31};
            if(chunk>=2048)tiles.insert(tiles.begin(),2048);
            for(int tile:tiles){
                decoder.reset(hcx?coding.size():0);
                for(int start=0;start<int(coding.size());start+=tile)
                    decoder.prefill(std::span(coding).subspan(start,std::min(tile,int(coding.size())-start)),start);
                const auto hot=tail_logits(decoder,ranks);
                if(baseline.empty()){baseline=hot;anchor=winner(hot);}
                else numerical(hot,baseline,"actual-2K prefill tile "+std::to_string(tile));
                const std::array<std::int32_t,1> continuation{anchor};
                decoder.verify(continuation,coding.size());
                const auto next=tail_logits(decoder,ranks);decoder.commit(1);
                if(baseline_next.empty())baseline_next=next;
                else numerical(next,baseline_next,"actual-2K committed prefill continuation "+std::to_string(tile));
            }
            std::cout<<"actual 2048-input wide/narrow prefill tiles ";
            for(auto tile:tiles)std::cout<<tile<<'/';
            std::cout<<" and committed continuation PASS\n"<<std::flush;
        }
        if(const char* fixture=std::getenv("NINFER_QWEN4_LONG_INPUT_IDS")){
            std::ifstream input(fixture);std::vector<std::int32_t> coding;std::int32_t id;
            while(input>>id)coding.push_back(id);
            if(!input.eof() || coding.size()!=7685 || chunk<8192)
                throw std::runtime_error("single-chunk prefill qualification requires 7685 saved IDs and chunk8192");
            exact_prefill_carrier(coding);
            std::vector<std::uint16_t> baseline,baseline_next;int anchor=-1;
            for(int tile:{8192,1024}){
                decoder.reset(hcx?coding.size():0);
                for(int start=0;start<int(coding.size());start+=tile)
                    decoder.prefill(std::span(coding).subspan(start,std::min(tile,int(coding.size())-start)),start);
                const auto hot=tail_logits(decoder,ranks);
                if(baseline.empty()){baseline=hot;anchor=winner(hot);}
                else numerical(hot,baseline,"actual-7685 prefill tile "+std::to_string(tile));
                const std::array<std::int32_t,1> continuation{anchor};
                decoder.verify(continuation,coding.size());
                const auto next=tail_logits(decoder,ranks);decoder.commit(1);
                if(baseline_next.empty())baseline_next=next;
                else numerical(next,baseline_next,"actual-7685 committed continuation "+std::to_string(tile));
            }
            std::cout<<"actual 7685-input prefill tiles 8192/1024 and committed continuation PASS\n"<<std::flush;
        }
        if(ram.gpu_tokens && decoder.ram_transfer_bytes()!=0)
            throw std::runtime_error("Qwen4 short RAM KV qualification unexpectedly evicted pages");
        std::cout<<"PASS Qwen4 main text prefill/verify/zero acceptance/replicated HC; compare saved logits with independent CPU reference\n";
        return 0;
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
