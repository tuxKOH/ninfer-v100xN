#include "ninfer/ops/argmax.h"
#include "ninfer/ops/argmax_packet.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/speculative_round.h"
#include "core/arena.h"
#include "core/decode_graph.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

using namespace ninfer;
namespace {
struct Allocation {
    int device;void* data=nullptr;
    explicit Allocation(int d):device(d){CUDA_CHECK(cudaSetDevice(d));CUDA_CHECK(cudaMalloc(&data,4096));}
    ~Allocation(){cudaSetDevice(device);cudaFree(data);}
    void* at(int offset){return static_cast<char*>(data)+offset;}
};

int test_mtp4_width_publication(const ExecutionContext& ec, const ops::PeerEvents& qualified,
    DecodeGraphDeviceLauncher& launcher, const std::array<std::unique_ptr<Allocation>,4>& storage,
    const std::array<Tensor,4>& mail, const std::array<Tensor,4>& epochs, int packet_calls) {
    constexpr int ranks = 4, rows = 4672, columns = 5;
    constexpr float threshold = 1.8125F;
    constexpr std::uint16_t negative_inf = 0xff80, positive_inf = 0x7f80, nan = 0x7fc0;
    const auto bf16 = [](float x) { return static_cast<std::uint16_t>(std::bit_cast<unsigned>(x) >> 16); };
    const auto fp32 = [](std::uint16_t x) { return std::bit_cast<float>(static_cast<unsigned>(x) << 16); };
    const auto live_rows = [](int rank) { return rows - 2 - 13 * rank; };

    CUDA_CHECK(cudaSetDevice(0));
    PinnedHostBuffer publication(sizeof(unsigned),true);
    auto* host_word = std::construct_at(static_cast<unsigned*>(publication.data()),0U);
    std::atomic_ref<unsigned> visible(*host_word);
    void* device_word = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&device_word,host_word,0));
    DeviceBuffer device_epoch(sizeof(unsigned));
    std::vector<int> tokens(ranks * rows);
    for (int rank = 0; rank < ranks; ++rank)
        for (int row = 0; row < live_rows(rank); ++row)
            tokens[rank * rows + row] = 10000 * (ranks - rank) + row;
    // A runner may remap lower than its own shard's selected row.
    tokens[257] = 7;
    DeviceBuffer token_map(4 * 32768 * sizeof(int));
    token_map.copy_from_host(tokens.data(),tokens.size()*sizeof(int));
    const Tensor mapped(token_map.p,DType::I32,{4*32768});
    const ops::Mtp4WidthPublication width{
        static_cast<unsigned*>(device_epoch.p),static_cast<unsigned*>(device_word)};

    std::array<DeviceBuffer,ranks> input;
    std::array<Tensor,ranks> logits,wide_values,wide_ids,wide_output,values,ids,early,legacy;
    std::array<DecodeGraphDefinition,ranks> definitions;
    std::array<DecodeGraphExecutable,ranks> executables;
    std::array<DecodeGraphDeviceCapture,ranks> capture;
    std::array<DecodeGraphDeviceLaunch,ranks> launch;
    for (int rank = 0; rank < ranks; ++rank) {
        CUDA_CHECK(cudaSetDevice(rank));
        input[rank] = DeviceBuffer(rows * sizeof(std::uint16_t));
        logits[rank] = Tensor(input[rank].p,DType::BF16,{rows});
        auto& a = *storage[rank];
        wide_values[rank] = Tensor(a.at(32),DType::FP32,{1,columns});
        wide_ids[rank] = Tensor(a.at(80),DType::I32,{1,columns});
        wide_output[rank] = Tensor(a.at(192),DType::I32,{columns});
        values[rank] = Tensor(a.at(32),DType::FP32,{1});
        ids[rank] = Tensor(a.at(80),DType::I32,{1});
        early[rank] = Tensor(a.at(128),DType::I32,{1});
        legacy[rank] = Tensor(a.at(160),DType::I32,{1});
        const auto stream = ec.dev[rank]->stream;
        capture[rank] = {rank,stream,&definitions[rank]};
        launch[rank] = {&executables[rank],stream};
    }
    capture_device_graphs(capture,[&] {
        ops::argmax_packet_tp4(wide_values,wide_ids,wide_output,mail,epochs,0,ec,qualified);
        ops::mtp4_proposal_width_tp4(logits,mapped,early,mail,epochs,threshold,width,ec,qualified);
        for (int rank = 0; rank < ranks; ++rank) {
            CUDA_CHECK(cudaSetDevice(rank));
            const auto stream = ec.dev[rank]->stream;
            ops::argmax_with_value(logits[rank],values[rank],ids[rank],rows,stream);
            ops::proposal_remap_token_ids(ids[rank],static_cast<const int*>(mapped.data)+rank*rows,
                rows,stream);
        }
        ops::argmax_packet_tp4(values,ids,legacy,mail,epochs,0,ec,qualified);
    });
    for (int rank = 0; rank < ranks; ++rank) {
        CUDA_CHECK(cudaSetDevice(rank));
        executables[rank].instantiate(definitions[rank]);
    }

    std::array<std::vector<std::uint16_t>,ranks> scores;
    for (auto& shard : scores) shard.resize(rows);
    int failures = 0;
    for (int request = 0; request < 2; ++request) {
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMemsetAsync(device_epoch.p,0,sizeof(unsigned),ec.dev[0]->stream));
        visible.store(0,std::memory_order_relaxed);
        for (unsigned generation = 1; generation <= 8; ++generation) {
            const int preferred = (request + generation) % ranks;
            const int peer = (preferred + 1) % ranks;
            for (auto& shard : scores) std::fill(shard.begin(),shard.end(),negative_inf);
            switch (generation) {
            case 1:
                scores[preferred][13] = bf16(8.F);
                scores[peer][13] = bf16(8.F - threshold);
                break;
            case 2:
                scores[preferred][13] = bf16(8.F);
                scores[preferred][257] = bf16(6.15625F);
                break;
            case 3:
                scores[0][13] = scores[0][257] = bf16(8.F);
                break;
            case 4:
                scores[0][13] = bf16(-0.F);
                scores[peer == 0 ? 1 : peer][13] = bf16(0.F);
                break;
            case 5:
                scores[preferred][13] = positive_inf;
                scores[peer][13] = bf16(7.F);
                break;
            case 6:
                for (auto& shard : scores) std::fill(shard.begin(),shard.end(),nan);
                break;
            case 7:
                std::fill(scores[0].begin(),scores[0].begin()+live_rows(0),nan);
                scores[preferred == 0 ? 1 : preferred][13] = bf16(-2.F);
                break;
            case 8:
                scores[preferred][13] = scores[peer][13] = positive_inf;
                break;
            }

            float best = -std::numeric_limits<float>::infinity(), runner = best, winning_score = best;
            int winner = std::numeric_limits<int>::max();
            for (int rank = 0; rank < ranks; ++rank) {
                float local_best = -std::numeric_limits<float>::infinity();
                int local_row = rows;
                for (int row = 0; row < rows; ++row) {
                    const float score = fp32(scores[rank][row]);
                    if (score > local_best || (score == local_best && row < local_row)) {
                        local_best = score;
                        local_row = row;
                    }
                    if (score > best) {
                        runner = best;
                        best = score;
                    } else if (score > runner) {
                        runner = score;
                    }
                }
                const int token = local_row < rows ? tokens[rank*rows+local_row]
                                                   : std::numeric_limits<int>::max();
                if (local_best > winning_score || (local_best == winning_score && token < winner)) {
                    winning_score = local_best;
                    winner = token;
                }
            }
            const float margin = best - runner;
            const unsigned choice = !std::isfinite(margin) || margin > threshold;
            for (int rank = 0; rank < ranks; ++rank) {
                const std::array<float,columns> stock_score{float(rank),-float(rank),0.F,1.F,2.F};
                const std::array<int,columns> stock_id{100+rank,110+rank,120+rank,130+rank,140+rank};
                CUDA_CHECK(cudaSetDevice(rank));
                input[rank].copy_from_host(scores[rank].data(),rows*sizeof(scores[rank][0]));
                CUDA_CHECK(cudaMemcpy(wide_values[rank].data,stock_score.data(),sizeof(stock_score),cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(wide_ids[rank].data,stock_id.data(),sizeof(stock_id),cudaMemcpyHostToDevice));
            }
            launcher.launch(launch);
            packet_calls += 3;
            for (int rank = 0; rank < ranks; ++rank) {
                CUDA_CHECK(cudaSetDevice(rank));
                ec.dev[rank]->synchronize();
                int actual, control;
                std::array<int,columns> wide;
                CUDA_CHECK(cudaMemcpy(&actual,early[rank].data,sizeof(actual),cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&control,legacy[rank].data,sizeof(control),cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(wide.data(),wide_output[rank].data,sizeof(wide),cudaMemcpyDeviceToHost));
                failures += actual != winner || control != winner ||
                    wide != std::array<int,columns>{103,110,120,130,140};
                unsigned phase;
                CUDA_CHECK(cudaMemcpy(&phase,epochs[rank].data,sizeof(phase),cudaMemcpyDeviceToHost));
                failures += phase != static_cast<unsigned>(packet_calls&1);
                std::array<unsigned char,512> packets;
                CUDA_CHECK(cudaMemcpy(packets.data(),mail[rank].data,packets.size(),cudaMemcpyDeviceToHost));
                failures += !std::all_of(packets.begin(),packets.end(),[](unsigned char x) { return x == 0xff; });
            }
            failures += visible.load(std::memory_order_acquire) != ((generation << 1) | choice);
        }
    }
    std::cout << (failures ? "FAIL" : "PASS") << " TP4 MTP4 width publication, padded BF16 scores, "
        "exact remapped argmax, threshold, mixed Graph packet reuse and reset epochs\n";
    return failures;
}
}
int main(){
    int available=0;if(cudaGetDeviceCount(&available)!=cudaSuccess || available<4)return 77;
    try{
        ExecutionContext ec({0,1,2,3});ops::PeerEvents qualified(ec,ops::enable_peer_access(ec));
        const std::array<int,4> device_ids{0,1,2,3};DecodeGraphDeviceLauncher launcher(device_ids);
        std::array<std::unique_ptr<Allocation>,4> storage;
        std::array<Tensor,4> values,ids,output,mail,epoch;
        constexpr int rows=17,guard=0xa5;
        std::vector<int> map(rows*4);for(int i=0;i<rows*4;++i)map[i]=(i*23+7)%(rows*4);
        for(int r=0;r<4;++r){
            storage[r]=std::make_unique<Allocation>(r);auto& a=*storage[r];
            CUDA_CHECK(cudaMemset(a.data,guard,4096));
            CUDA_CHECK(cudaMemset(a.at(256),0xff,8*4*2*8));CUDA_CHECK(cudaMemset(a.at(832),0,4));
            CUDA_CHECK(cudaMemcpy(a.at(1024),map.data(),map.size()*4,cudaMemcpyHostToDevice));
            mail[r]=Tensor(a.at(256),DType::I64,{8,4,2});epoch[r]=Tensor(a.at(832),DType::I32,{1});
        }
        int failures=0,calls=0;
        for(bool global:{false,true})for(bool mapped:{false,true})for(int columns:{8,1,5,7,6,1,8}){
            if(global && mapped)continue;
            std::array<DecodeGraphDefinition,4> definitions;std::array<DecodeGraphExecutable,4> executables;
            std::array<DecodeGraphDeviceCapture,4> devices;
            for(int r=0;r<4;++r){
                values[r]=Tensor(storage[r]->at(32),DType::FP32,{1,columns});
                ids[r]=Tensor(storage[r]->at(80),DType::I32,{1,columns});output[r]=Tensor(storage[r]->at(128),DType::I32,{columns});
                devices[r]={r,ec.dev[r]->stream,&definitions[r]};
            }
            capture_device_graphs(devices,[&]{ops::argmax_packet_tp4(values,ids,output,mail,epoch,global?0:rows,ec,qualified,
                mapped?static_cast<const int*>(storage[0]->at(1024)):nullptr);});
            for(int r=0;r<4;++r){CUDA_CHECK(cudaSetDevice(r));executables[r].instantiate(definitions[r]);}
            for(int replay=0;replay<16;++replay){
                std::array<std::array<float,8>,4> scores{};std::array<std::array<int,8>,4> indices{};
                std::array<int,8> expected{};
                for(int r=0;r<4;++r)for(int t=0;t<columns;++t){
                    scores[r][t]=static_cast<float>((r+replay+t)%3)-1.F;
                    if(replay%4==0)scores[r][t]=-std::numeric_limits<float>::infinity();
                    if(replay%4==1)scores[r][t]=std::numeric_limits<float>::infinity();
                    if(replay%4==2 && r==0)scores[r][t]=std::bit_cast<float>(0xffffffffU);
                    indices[r][t]=(replay*7+t*3+r)%rows;
                    if(global)indices[r][t]=((indices[r][t]+r*rows)*23+7)%(rows*4);
                }
                for(int t=0;t<columns;++t){
                    float best=scores[0][t];int winner=indices[0][t];
                    for(int r=1;r<4;++r){const int candidate=indices[r][t]+(global?0:r*rows);
                        if(scores[r][t]>best || (scores[r][t]==best && candidate<winner)){best=scores[r][t];winner=candidate;}}
                    expected[t]=mapped?map[winner]:winner;
                }
                for(int r=0;r<4;++r){
                    CUDA_CHECK(cudaSetDevice(r));const auto stream=ec.dev[r]->stream;
                    CUDA_CHECK(cudaMemcpyAsync(values[r].data,scores[r].data(),columns*4,cudaMemcpyHostToDevice,stream));
                    CUDA_CHECK(cudaMemcpyAsync(ids[r].data,indices[r].data(),columns*4,cudaMemcpyHostToDevice,stream));
                }
                std::array<DecodeGraphDeviceLaunch,4> launches;
                for(int r=0;r<4;++r)launches[r]={&executables[r],ec.dev[r]->stream};
                launcher.launch(launches);
                ++calls;
                for(int r=0;r<4;++r){
                    CUDA_CHECK(cudaSetDevice(r));ec.dev[r]->synchronize();std::array<unsigned char,4096> image;
                    CUDA_CHECK(cudaMemcpy(image.data(),storage[r]->data,image.size(),cudaMemcpyDeviceToHost));
                    for(int t=0;t<columns;++t){int actual;std::memcpy(&actual,image.data()+128+t*4,4);failures+=actual!=expected[t];}
                    unsigned phase;std::memcpy(&phase,image.data()+832,4);failures+=phase!=static_cast<unsigned>(calls&1);
                    for(int at=256;at<768;++at)failures+=image[at]!=0xff;
                    for(auto [first,last]:std::array<std::pair<int,int>,5>{{{112,128},{160,176},{240,256},{768,784},{836,852}}})
                        for(int at=first;at<last;++at)failures+=image[at]!=guard;
                }
            }
        }
        failures += test_mtp4_width_publication(ec,qualified,launcher,storage,mail,epoch,calls);
        std::cout<<(failures?"FAIL":"PASS")<<" exact TP4 packet argmax, ties/NaNs/map, concurrent independent Graphs, changing widths/inputs/epochs/guards\n";
        return failures?1:0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
