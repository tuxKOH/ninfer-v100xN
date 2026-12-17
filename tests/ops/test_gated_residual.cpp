#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/gated_residual_w16.h"
#include "ops/op_tester.h"
#include "ops/a16_host.h"
#include "ninfer/ops/allreduce.h"
#include "core/decode_graph.h"
#include <memory>
#include <string_view>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
namespace {
float rounded(double x) { return bf16_to_f32(f32_to_bf16(static_cast<float>(x))); }
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

struct Reference { std::vector<double> mixed, gates; };
Reference oracle(const std::vector<float>& input, const std::vector<float>& norm,
                 const std::vector<float>& down, const std::vector<float>& up,
                 const std::vector<float>& injection, int tokens,bool fp16=false) {
    const auto rounded=[&](double value){return a16_float(a16_bits(static_cast<float>(value),fp16),fp16);};
    Reference out{std::vector<double>(2048*tokens), std::vector<double>(4*tokens)};
    for (int t=0;t<tokens;++t) {
        std::vector<double> n(8192), d(256), g(8192);
        for(int s=0;s<4;++s) {
            double variance=0;
            for(int i=0;i<2048;++i){double x=input[t*8192+s*2048+i];variance+=x*x;}
            const double inverse=1/std::sqrt(variance/2048+1e-6F);
            for(int i=0;i<2048;++i)n[s*2048+i]=rounded(input[t*8192+s*2048+i]*inverse*(1.0+norm[s*2048+i]));
        }
        for(int row=0;row<256;++row){double value=0;for(int k=0;k<8192;++k)value+=n[k]*down[row*8192+k];value=rounded(rounded(value)/4);d[row]=rounded(value*sigmoid(value));}
        for(int row=0;row<8192;++row){double value=0;for(int k=0;k<256;++k)value+=d[k]*up[row*256+k];g[row]=rounded(sigmoid(rounded(value)));}
        for(int i=0;i<2048;++i){double value=0;for(int s=0;s<4;++s)value+=rounded(g[s*2048+i]*n[s*2048+i]);out.mixed[t*2048+i]=value/4;}
        if(!injection.empty())for(int row=0;row<4;++row){double value=0;for(int k=0;k<8192;++k)value+=n[k]*injection[row*8192+k];out.gates[t*4+row]=2*rounded(sigmoid(rounded(rounded(value)/4)));}
    }
    return out;
}

int run_w16_injection() {
    cudaDeviceProp properties{};
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties,device));
    if(properties.major!=7 || properties.minor!=0)return 0;

    constexpr int hidden=2048,streams=4;
    std::vector<float> branch(hidden),residual(hidden*streams),logits{.75F,-.3F,6.40625F,20.F};
    round_to_a16(logits,true);
    for(int channel=0;channel<hidden;++channel) {
        branch[channel]=((channel%237)-118)*.0234375F;
        for(int stream=0;stream<streams;++stream)
            residual[stream*hidden+channel]=((channel%131)-65)*.03125F;
    }
    branch.back()=65504.F;
    residual.back()=-32752.F;

    auto device_branch=to_device_a16(branch,true);
    auto device_residual=to_device_a16(residual,true);
    auto device_logits=to_device_a16(logits,true);
    const auto finite_half=[](double value) {
        return static_cast<float>(static_cast<_Float16>(std::clamp(value,-65504.,65504.)));
    };
    std::vector<std::uint16_t> expected(residual.size());
    bool detects_fusion=false;
    for(int stream=0;stream<streams;++stream) {
        const double quarter=finite_half(static_cast<double>(logits[stream])/4);
        const double multiplier=2*finite_half(sigmoid(quarter));
        for(int channel=0;channel<hidden;++channel) {
            const int at=stream*hidden+channel;
            const double product=static_cast<double>(branch[channel])*multiplier;
            expected[at]=a16_bits(finite_half(residual[at]+finite_half(product)),true);
            detects_fusion|=expected[at]!=a16_bits(finite_half(residual[at]+product),true);
        }
    }
    if(!detects_fusion)throw std::logic_error("W16 rounding fixture must distinguish a fused update");

    ops::gated_residual_add_w16(Tensor(device_branch.p,DType::FP16,{hidden,1}),
        Tensor(device_logits.p,DType::FP16,{streams,1}),
        Tensor(device_residual.p,DType::FP16,{hidden*streams,1}),nullptr);
    cuda_synchronize();
    return verify_exact("W16 gate, product and finite residual boundaries",
        from_device<std::uint16_t>(device_residual,expected.size()),expected);
}

int run_case(int tokens, bool branch, bool fp16=false) {
    const auto activation=fp16?DType::FP16:DType::BF16;
    std::vector<float> input(8192*tokens), norm(8192), down(8192*256), up(256*8192), injection(branch?8192*4:0);
    fill_uniform(input,621,-2,2);fill_uniform(norm,622,-.1F,.1F);
    fill_uniform(down,623,-.02F,.02F);fill_uniform(up,624,-.02F,.02F);fill_uniform(injection,625,-.02F,.02F);
    for(auto* values:{&input,&norm,&down,&up,&injection})round_to_bf16(*values);
    round_to_a16(input,fp16);
    std::vector<float> packed_up;
    packed_up.reserve(up.size());
    for(int h=0;h<2048;h+=16)for(int k=0;k<256;k+=16)for(int s=0;s<4;++s)
        for(int i=0;i<16;++i)for(int j=0;j<16;++j)packed_up.push_back(up[(s*2048+h+i)*256+k+j]);
    auto di=to_device_a16(input,fp16),dn=to_device_bf16(norm),dd=to_device_bf16(down),du=to_device_bf16(packed_up);
    DeviceBuffer dj;if(branch)dj=to_device_bf16(injection);
    GuardedDeviceBuffer mixed(2048*tokens*2),gates(4*tokens*2);
    const auto bytes=ops::gated_residual_workspace_bytes(tokens);GuardedDeviceBuffer scratch(bytes);
    WorkspaceArena workspace(DeviceSpan{scratch.data(),bytes});
    Tensor ti(di.p,activation,{2048,4,tokens}),tm(mixed.data(),activation,{2048,tokens});
    Tensor tg=branch?Tensor(gates.data(),activation,{4,tokens}):Tensor{};
    ops::GatedResidualWeights weights{Tensor(dn.p,DType::BF16,{2048,4}),Tensor(dd.p,DType::BF16,{8192,256}),Tensor(du.p,DType::BF16,{16,16,4,2048}),branch?Tensor(dj.p,DType::BF16,{8192,4}):Tensor{}};
    cuda_synchronize();cudaStream_t stream;cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"HC stream");
    cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"HC capture");
    ops::gated_residual_mix(ti,weights,1e-6F,tm,tg,workspace,stream);
    cudaGraph_t graph;cudaGraphExec_t executable;cuda_check(cudaStreamEndCapture(stream,&graph),"HC capture end");cuda_check(cudaGraphInstantiate(&executable,graph,0),"HC instantiate");
    int failures=0;
    for(int replay=0;replay<2;++replay){
        if(replay){for(auto& x:input)x=-x;std::vector<std::uint16_t> bits(input.size());for(std::size_t i=0;i<bits.size();++i)bits[i]=a16_bits(input[i],fp16);di.copy_from_host(bits.data(),bits.size()*2);cuda_synchronize();}
        cuda_check(cudaGraphLaunch(executable,stream),"HC replay");cuda_synchronize(stream);
        const auto expected=oracle(input,norm,down,up,injection,tokens,fp16);
        failures+=verify_pointwise("gated residual complete FP64 formula",from_device_a16(tm.data,2048*tokens,fp16),expected.mixed,{.006,.005});
        if(branch){
            failures+=verify_pointwise("gated residual injection FP64",from_device_a16(tg.data,4*tokens,fp16),expected.gates,{.008,.004});
            const auto branch_values=from_device_a16(tm.data,2048*tokens,fp16),gate_values=from_device_a16(tg.data,4*tokens,fp16);
            std::vector<std::uint16_t> expected_bits(input.size());
            for(int t=0;t<tokens;++t)for(int s=0;s<4;++s)for(int i=0;i<2048;++i){int at=t*8192+s*2048+i;float product=a16_float(a16_bits(branch_values[t*2048+i]*gate_values[t*4+s],fp16),fp16);expected_bits[at]=a16_bits(input[at]+product,fp16);}
            ops::gated_residual_add(tm,tg,ti,stream);cuda_synchronize(stream);
            auto actual=from_device<std::uint16_t>(di,input.size());
            failures+=verify_exact("gated residual BF16 multiply/add boundaries",actual,expected_bits);
        }
        // The combined transition must publish the same complete residual,
        // including rows outside this rank's selected normalization range.
        // Reset from represented inputs before its changed-input Graph.
        std::vector<std::uint16_t> input_bits(input.size());
        for(std::size_t i=0;i<input.size();++i)input_bits[i]=a16_bits(input[i],fp16);
        di.copy_from_host(input_bits.data(),input_bits.size()*2);
        auto branch_values=from_device_a16(tm.data,2048*tokens,fp16);
        std::vector<float> old_gate_values(4*tokens);
        for(std::size_t i=0;i<old_gate_values.size();++i)old_gate_values[i]=a16_float(a16_bits(.3125F+float(i%4)*.375F,fp16),fp16);
        auto old_gate=to_device_a16(old_gate_values,fp16);
        Tensor old_gates(old_gate.p,activation,{4,tokens});
        const int first=tokens>=8?tokens/3:0,owned=tokens>=8?(tokens+3)/4:tokens;
        GuardedDeviceBuffer next_mixed(2048*owned*2),next_gate(4*owned*2);
        Tensor nm(next_mixed.data(),activation,{2048,owned});
        const bool alias=branch && replay!=0;
        Tensor ng=branch?Tensor(alias?old_gate.p:next_gate.data(),activation,{4,owned}):Tensor{};
        cuda_synchronize();
        cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"HC add/mix capture");
        ops::gated_residual_add_mix(tm,old_gates,ti,first,weights,1e-6F,nm,ng,workspace,stream);
        cudaGraph_t add_graph;cudaGraphExec_t add_exec;
        cuda_check(cudaStreamEndCapture(stream,&add_graph),"HC add/mix capture end");
        cuda_check(cudaGraphInstantiate(&add_exec,add_graph,0),"HC add/mix instantiate");
        for(int change=0;change<2;++change){
        if(change){
            for(auto& value:branch_values)value=-value;
            std::vector<std::uint16_t> branch_bits(branch_values.size());
            for(std::size_t i=0;i<branch_bits.size();++i)branch_bits[i]=a16_bits(branch_values[i],fp16);
            cuda_check(cudaMemcpy(tm.data,branch_bits.data(),branch_bits.size()*2,cudaMemcpyHostToDevice),"HC changed branch");
            di.copy_from_host(input_bits.data(),input_bits.size()*2);
            std::vector<std::uint16_t> gate_bits(old_gate_values.size());
            for(std::size_t i=0;i<gate_bits.size();++i)gate_bits[i]=a16_bits(old_gate_values[i],fp16);
            old_gate.copy_from_host(gate_bits.data(),gate_bits.size()*2);cuda_synchronize();
        }
        cuda_check(cudaGraphLaunch(add_exec,stream),"HC add/mix replay");cuda_synchronize(stream);
        std::vector<std::uint16_t> expected_residual(input.size());std::vector<float> owned_input(8192*owned);
        for(int t=0;t<tokens;++t)for(int s=0;s<4;++s)for(int d=0;d<2048;++d){
            const int at=t*8192+s*2048+d;
            const auto product=a16_float(a16_bits(branch_values[t*2048+d]*old_gate_values[t*4+s],fp16),fp16);
            expected_residual[at]=a16_bits(input[at]+product,fp16);
            if(t>=first && t<first+owned)owned_input[(t-first)*8192+s*2048+d]=a16_float(expected_residual[at],fp16);
        }
        failures+=verify_exact("HC add/mix complete residual boundaries",from_device<std::uint16_t>(di,input.size()),expected_residual);
        const auto next=oracle(owned_input,norm,down,up,injection,owned,fp16);
        failures+=verify_pointwise("HC add/mix selected FP64 formula",from_device_a16(nm.data,2048*owned,fp16),next.mixed,{.006,.005});
        if(branch)failures+=verify_pointwise("HC add/mix next injection FP64",from_device_a16(ng.data,4*owned,fp16),next.gates,{.008,.004});
        failures+=next_mixed.verify_guards("HC add/mix output");failures+=next_gate.verify_guards("HC add/mix next gates");
        }
        cuda_check(cudaGraphExecDestroy(add_exec),"HC add/mix exec destroy");cuda_check(cudaGraphDestroy(add_graph),"HC add/mix graph destroy");
        failures+=mixed.verify_guards("HC mixed");failures+=gates.verify_guards("HC gates");failures+=scratch.verify_guards("HC scratch");
    }
    cuda_check(cudaGraphExecDestroy(executable),"HC exec destroy");cuda_check(cudaGraphDestroy(graph),"HC graph destroy");cuda_check(cudaStreamDestroy(stream),"HC stream destroy");return failures;
}
int run_tp4(bool outlier=false){
    ExecutionContext execution(std::vector<int>{0,1,2,3});
    ops::PeerEvents events(execution,ops::enable_peer_access(execution));
    if(!events.packet_storage(0))throw std::runtime_error("HC TP4 qualification requires direct packets");
    std::vector<float> norm(8192),down_weights(8192*256),up_weights(256*8192),injection(8192*4);
    fill_uniform(norm,622,-.1F,.1F);fill_uniform(down_weights,623,-.02F,.02F);
    fill_uniform(up_weights,624,-.02F,.02F);fill_uniform(injection,625,-.02F,.02F);
    for(auto* v:{&norm,&down_weights,&up_weights,&injection})round_to_bf16(*v);
    if(outlier)norm[0]=7.F;
    std::vector<float> packed_up;
    packed_up.reserve(up_weights.size());
    for(int h=0;h<2048;h+=16)for(int k=0;k<256;k+=16)for(int s=0;s<4;++s)
        for(int i=0;i<16;++i)for(int j=0;j<16;++j)packed_up.push_back(up_weights[(s*2048+h+i)*256+k+j]);
    struct RankBuffers{
        DeviceBuffer input,branch,old_gates,norm,down,up,injection,packets,epoch;
        std::unique_ptr<GuardedDeviceBuffer> mixed,gates,backing;
        std::unique_ptr<WorkspaceArena> arena;
    };
    std::array<RankBuffers,4> rank;
    std::array<Tensor,4> input,branch,old_gates,mixed,gates,packets,epochs;
    std::array<ops::GatedResidualWeights,4> weights;
    std::array<WorkspaceArena*,4> arenas;
    const auto bytes=ops::gated_residual_workspace_bytes(6);
    for(int r=0;r<4;++r){
        CUDA_CHECK(cudaSetDevice(r));auto& b=rank[r];
        b.input=DeviceBuffer(8192*6*2);b.branch=DeviceBuffer(2048*6*2);b.old_gates=DeviceBuffer(4*6*2);
        b.norm=to_device_bf16(norm);b.down=to_device_bf16(down_weights);b.up=to_device_bf16(packed_up);b.injection=to_device_bf16(injection);
        b.mixed=std::make_unique<GuardedDeviceBuffer>(2048*6*2);b.gates=std::make_unique<GuardedDeviceBuffer>(4*6*2);
        b.backing=std::make_unique<GuardedDeviceBuffer>(bytes);b.arena=std::make_unique<WorkspaceArena>(DeviceSpan{b.backing->data(),bytes});
        b.packets=DeviceBuffer(4*ops::kGatedResidualTp4PacketPacks*4*2*8);b.packets.fill(0xff);b.epoch=DeviceBuffer(4);b.epoch.fill(0);
        packets[r]=Tensor(b.packets.p,DType::I64,{4,ops::kGatedResidualTp4PacketPacks,4,2});epochs[r]=Tensor(b.epoch.p,DType::I32,{1});arenas[r]=b.arena.get();
    }
    DecodeGraphDeviceLauncher launcher(std::array<int,4>{0,1,2,3});
    int failures=0;
    // Width changes reuse the same packet epochs; signed changed inputs replay
    // each independent per-device graph. Add/mix aliases the old output gates.
    for(int tokens:{1,6,2,5,3,4,6,1})for(bool add:{false,true})for(bool has_injection:{false,true}){
        std::vector<float> values(8192*tokens),branches(2048*tokens),old(4*tokens);
        fill_uniform(values,621+tokens,-2,2);fill_uniform(branches,647+tokens,-.2F,.2F);
        for(std::size_t i=0;i<old.size();++i)old[i]=.3125F+float(i%4)*.375F;
        if(outlier)for(int t=0;t<tokens;t+=2)values[t*8192]=128.F;
        round_to_a16(values,true);round_to_a16(branches,true);round_to_a16(old,true);
        for(int r=0;r<4;++r){
            auto& b=rank[r];input[r]=Tensor(b.input.p,DType::FP16,{2048,4,tokens});
            branch[r]=Tensor(b.branch.p,DType::FP16,{2048,tokens});old_gates[r]=Tensor(b.old_gates.p,DType::FP16,{4,tokens});
            mixed[r]=Tensor(b.mixed->data(),DType::FP16,{2048,tokens});
            gates[r]=has_injection?Tensor(add?b.old_gates.p:b.gates->data(),DType::FP16,{4,tokens}):Tensor{};
            weights[r]={Tensor(b.norm.p,DType::BF16,{2048,4}),Tensor(b.down.p,DType::BF16,{8192,256}),
                Tensor(b.up.p,DType::BF16,{16,16,4,2048}),has_injection?Tensor(b.injection.p,DType::BF16,{8192,4}):Tensor{}};
            execution.dev[r]->synchronize();
        }
        std::array<DecodeGraphDefinition,4> definitions;std::array<DecodeGraphExecutable,4> executables;
        std::array<DecodeGraphDeviceCapture,4> captures;
        for(int r=0;r<4;++r)captures[r]={r,execution.dev[r]->stream,&definitions[r]};
        capture_device_graphs(captures,[&]{ops::gated_residual_mix_tp4(input,weights,1e-6F,mixed,gates,packets,epochs,arenas,
            execution,events,add?std::span<const Tensor>(branch):std::span<const Tensor>{},
            add?std::span<const Tensor>(old_gates):std::span<const Tensor>{});});
        for(int r=0;r<4;++r){CUDA_CHECK(cudaSetDevice(r));executables[r].instantiate(definitions[r]);}
        for(int replay=0;replay<2;++replay){
            if(replay)for(auto& x:values)x=-x;
            auto expected_input=values;
            if(add)for(int t=0;t<tokens;++t)for(int s=0;s<4;++s)for(int d=0;d<2048;++d){
                const auto product=a16_float(a16_bits(branches[t*2048+d]*old[t*4+s],true),true);
                const int at=t*8192+s*2048+d;expected_input[at]=a16_float(a16_bits(expected_input[at]+product,true),true);
            }
            const auto expected=oracle(expected_input,norm,down_weights,up_weights,has_injection?injection:std::vector<float>{},tokens,true);
            std::vector<std::uint16_t> input_bits(values.size()),branch_bits(branches.size()),gate_bits(old.size());
            for(std::size_t i=0;i<values.size();++i)input_bits[i]=a16_bits(values[i],true);
            for(std::size_t i=0;i<branches.size();++i)branch_bits[i]=a16_bits(branches[i],true);
            for(std::size_t i=0;i<old.size();++i)gate_bits[i]=a16_bits(old[i],true);
            for(int r=0;r<4;++r){CUDA_CHECK(cudaSetDevice(r));auto& b=rank[r];
                b.input.copy_from_host(input_bits.data(),input_bits.size()*2);b.branch.copy_from_host(branch_bits.data(),branch_bits.size()*2);
                b.old_gates.copy_from_host(gate_bits.data(),gate_bits.size()*2);execution.dev[r]->synchronize();}
            std::array<DecodeGraphDeviceLaunch,4> launches;
            for(int r=0;r<4;++r)launches[r]={&executables[r],execution.dev[r]->stream};
            launcher.launch(launches);
            for(int r=0;r<4;++r){
                CUDA_CHECK(cudaSetDevice(r));execution.dev[r]->synchronize();
                failures+=verify_pointwise("TP4 HC complete FP64",from_device_a16(mixed[r].data,2048*tokens,true),expected.mixed,{.006,.005});
                if(has_injection)failures+=verify_pointwise("TP4 HC injection FP64",from_device_a16(gates[r].data,4*tokens,true),expected.gates,{.008,.004});
                std::vector<std::uint16_t> expected_bits(expected_input.size());
                for(std::size_t i=0;i<expected_bits.size();++i)expected_bits[i]=a16_bits(expected_input[i],true);
                failures+=verify_exact("TP4 HC complete residual boundaries",from_device<std::uint16_t>(rank[r].input,expected_bits.size()),expected_bits);
                failures+=rank[r].mixed->verify_guards("TP4 HC mixed");failures+=rank[r].gates->verify_guards("TP4 HC gates");
                failures+=rank[r].backing->verify_guards("TP4 HC caller scratch");
            }
        }
    }
    return failures;
}
int run_sum_tp4(bool outlier){
    ExecutionContext execution(std::vector<int>{0,1,2,3});
    ops::PeerEvents events(execution,ops::enable_peer_access(execution));
    if(!events.packet_storage(0))throw std::runtime_error("HC TP4 qualification requires direct packets");
    std::vector<float> norm(8192),down_weights(8192*256),up_weights(256*8192),injection(8192*4);
    fill_uniform(norm,622,-.1F,.1F);fill_uniform(down_weights,623,-.02F,.02F);
    fill_uniform(up_weights,624,-.02F,.02F);fill_uniform(injection,625,-.02F,.02F);
    if(outlier)norm[0]=7.F;
    for(auto* v:{&norm,&down_weights,&up_weights,&injection})round_to_bf16(*v);
    std::vector<float> packed_up;
    packed_up.reserve(up_weights.size());
    for(int h=0;h<2048;h+=16)for(int k=0;k<256;k+=16)for(int s=0;s<4;++s)
        for(int i=0;i<16;++i)for(int j=0;j<16;++j)packed_up.push_back(up_weights[(s*2048+h+i)*256+k+j]);
    struct RankBuffers{
        DeviceBuffer input,branch,old_gates,norm,down,up,injection,epoch,staging;
        std::unique_ptr<GuardedDeviceBuffer> packet_guard;
        std::unique_ptr<GuardedDeviceBuffer> mixed,gates,backing;
        std::unique_ptr<WorkspaceArena> arena;
    };
    std::array<RankBuffers,4> rank;
    std::array<Tensor,4> input,branch,old_gates,mixed,gates,packets,epochs,staging;
    std::array<ops::GatedResidualWeights,4> weights;
    std::array<WorkspaceArena*,4> arenas;
    const auto bytes=ops::gated_residual_workspace_bytes(6);
    for(int r=0;r<4;++r){
        CUDA_CHECK(cudaSetDevice(r));auto& b=rank[r];
        b.input=DeviceBuffer(8192*6*2);b.branch=DeviceBuffer(2048*6*2);b.old_gates=DeviceBuffer(4*6*2);
        b.norm=to_device_bf16(norm);b.down=to_device_bf16(down_weights);b.up=to_device_bf16(packed_up);b.injection=to_device_bf16(injection);
        b.mixed=std::make_unique<GuardedDeviceBuffer>(2048*6*2);b.gates=std::make_unique<GuardedDeviceBuffer>(4*6*2);
        b.backing=std::make_unique<GuardedDeviceBuffer>(bytes);b.arena=std::make_unique<WorkspaceArena>(DeviceSpan{b.backing->data(),bytes});
        b.packet_guard=std::make_unique<GuardedDeviceBuffer>(4*ops::kGatedResidualTp4PacketPacks*4*2*8);CUDA_CHECK(cudaMemset(b.packet_guard->data(),0xff,4*ops::kGatedResidualTp4PacketPacks*4*2*8));b.epoch=DeviceBuffer(4);const std::uint32_t initial_epoch=0xfffffffcU;b.epoch.copy_from_host(&initial_epoch,4);
        b.staging=DeviceBuffer(2048*6*4*2);staging[r]=Tensor(b.staging.p,DType::FP16,{2048*6*4});
        packets[r]=Tensor(b.packet_guard->data(),DType::I64,{4,ops::kGatedResidualTp4PacketPacks,4,2});epochs[r]=Tensor(b.epoch.p,DType::I32,{1});arenas[r]=b.arena.get();
    }
    DecodeGraphDeviceLauncher launcher(std::array<int,4>{0,1,2,3});
    int failures=0;
    // Width changes reuse the same packet epochs; signed changed inputs replay
    // each independent per-device graph. Add/mix aliases the old output gates.
    for(int tokens:{1,6,2,5,3,4,6,1})for(bool add:{true})for(bool has_injection:{false,true}){
        std::vector<float> values(8192*tokens),branches(2048*tokens),old(4*tokens);
        fill_uniform(values,621+tokens,-2,2);if(outlier)for(int t=0;t<tokens;t+=2)values[t*8192]=128.F;fill_uniform(branches,647+tokens,-.2F,.2F);
        for(std::size_t i=0;i<old.size();++i)old[i]=.3125F+float(i%4)*.375F;
        round_to_a16(values,true);round_to_a16(branches,true);round_to_a16(old,true);
        for(int r=0;r<4;++r){
            auto& b=rank[r];input[r]=Tensor(b.input.p,DType::FP16,{2048,4,tokens});
            branch[r]=Tensor(b.branch.p,DType::FP16,{2048,tokens});old_gates[r]=Tensor(b.old_gates.p,DType::FP16,{4,tokens});
            mixed[r]=Tensor(b.mixed->data(),DType::FP16,{2048,tokens});
            gates[r]=has_injection?Tensor(add?b.old_gates.p:b.gates->data(),DType::FP16,{4,tokens}):Tensor{};
            weights[r]={Tensor(b.norm.p,DType::BF16,{2048,4}),Tensor(b.down.p,DType::BF16,{8192,256}),
                Tensor(b.up.p,DType::BF16,{16,16,4,2048}),has_injection?Tensor(b.injection.p,DType::BF16,{8192,4}):Tensor{}};
            execution.dev[r]->synchronize();
        }
        std::array<DecodeGraphDefinition,4> definitions;std::array<DecodeGraphExecutable,4> executables;
        std::array<DecodeGraphDeviceCapture,4> captures;
        for(int r=0;r<4;++r)captures[r]={r,execution.dev[r]->stream,&definitions[r]};
        capture_device_graphs(captures,[&]{ops::gated_residual_sum_mix_tp4(input,weights,1e-6F,mixed,gates,packets,epochs,arenas,
            execution,events,add?std::span<const Tensor>(branch):std::span<const Tensor>{},
            add?std::span<const Tensor>(old_gates):std::span<const Tensor>{});});
        for(int r=0;r<4;++r){CUDA_CHECK(cudaSetDevice(r));executables[r].instantiate(definitions[r]);}
        for(int replay=0;replay<2;++replay){
            if(replay)for(auto& x:values)x=-x;
            std::array<std::vector<float>,4> partial_values;
            auto reduced=branches;
            for(int r=0;r<4;++r){partial_values[r]=branches;for(size_t i=0;i<branches.size();++i)
                partial_values[r][i]=a16_float(a16_bits(branches[i]*(.25F+float(r)*.125F)+(float(i%11)-5.F)*float(r)*.001F,true),true);}
            for(size_t i=0;i<reduced.size();++i){double sum=0;for(int r=0;r<4;++r)sum+=partial_values[r][i];reduced[i]=static_cast<float>(static_cast<_Float16>(sum));}
            auto expected_input=values;
            if(add)for(int t=0;t<tokens;++t)for(int s=0;s<4;++s)for(int d=0;d<2048;++d){
                const auto product=a16_float(a16_bits(reduced[t*2048+d]*old[t*4+s],true),true);
                const int at=t*8192+s*2048+d;expected_input[at]=a16_float(a16_bits(expected_input[at]+product,true),true);
            }
            const auto expected=oracle(expected_input,norm,down_weights,up_weights,has_injection?injection:std::vector<float>{},tokens,true);
            std::vector<std::uint16_t> input_bits(values.size()),branch_bits(branches.size()),gate_bits(old.size());
            for(std::size_t i=0;i<values.size();++i)input_bits[i]=a16_bits(values[i],true);
            for(std::size_t i=0;i<branches.size();++i)branch_bits[i]=a16_bits(branches[i],true);
            for(std::size_t i=0;i<old.size();++i)gate_bits[i]=a16_bits(old[i],true);
            for(int r=0;r<4;++r){CUDA_CHECK(cudaSetDevice(r));auto& b=rank[r];
                b.input.copy_from_host(input_bits.data(),input_bits.size()*2);b.branch.copy_from_host(branch_bits.data(),branch_bits.size()*2);
                std::vector<std::uint16_t> partial_bits(partial_values[r].size());for(size_t i=0;i<partial_bits.size();++i)partial_bits[i]=a16_bits(partial_values[r][i],true);
                b.branch.copy_from_host(partial_bits.data(),partial_bits.size()*2);
                b.old_gates.copy_from_host(gate_bits.data(),gate_bits.size()*2);execution.dev[r]->synchronize();}

            std::array<std::vector<std::uint16_t>,4> baseline_mixed,baseline_gates;
            if(add){for(int r=0;r<4;++r)staging[r]=Tensor(rank[r].staging.p,DType::FP16,{2048*tokens*4});ops::allreduce_sum(branch,staging,execution,events);}
            ops::gated_residual_mix_tp4(input,weights,1e-6F,mixed,gates,packets,epochs,arenas,execution,events,
                add?std::span<const Tensor>(branch):std::span<const Tensor>{},add?std::span<const Tensor>(old_gates):std::span<const Tensor>{});
            for(int r=0;r<4;++r){CUDA_CHECK(cudaSetDevice(r));execution.dev[r]->synchronize();
                baseline_mixed[r]=from_device<std::uint16_t>(mixed[r].data,2048*tokens);
                if(has_injection)baseline_gates[r]=from_device<std::uint16_t>(gates[r].data,4*tokens);
                rank[r].input.copy_from_host(input_bits.data(),input_bits.size()*2);rank[r].old_gates.copy_from_host(gate_bits.data(),gate_bits.size()*2);
                std::vector<std::uint16_t> partial_bits(partial_values[r].size());for(size_t i=0;i<partial_bits.size();++i)partial_bits[i]=a16_bits(partial_values[r][i],true);
                rank[r].branch.copy_from_host(partial_bits.data(),partial_bits.size()*2);execution.dev[r]->synchronize();
            }
            std::array<DecodeGraphDeviceLaunch,4> launches;
            for(int r=0;r<4;++r)launches[r]={&executables[r],execution.dev[r]->stream};
            if(!outlier && tokens==1 && !has_injection && replay==1){
                const auto generation=from_device<std::uint32_t>(epochs[0].data,1)[0];
                for(int retired=0;retired<3;++retired)
                    ops::gated_residual_mix_tp4(input,weights,1e-6F,mixed,gates,packets,epochs,arenas,execution,events);
                // Emulate the omitted multiple of old calls through uint32
                // wrap. Its three materialized calls must retire old tags.
                const std::uint32_t wrapped=generation-2U;
                for(int r=0;r<4;++r){CUDA_CHECK(cudaSetDevice(r));execution.dev[r]->synchronize();
                    rank[r].epoch.copy_from_host(&wrapped,4);execution.dev[r]->synchronize();}
            }
            launcher.launch(launches);
            for(int r=0;r<4;++r){
                CUDA_CHECK(cudaSetDevice(r));execution.dev[r]->synchronize();
                failures+=verify_exact("sum HC complete mixed words",from_device<std::uint16_t>(mixed[r].data,2048*tokens),baseline_mixed[r]);
                if(has_injection)failures+=verify_exact("sum HC complete gate words",from_device<std::uint16_t>(gates[r].data,4*tokens),baseline_gates[r]);
                failures+=verify_pointwise("TP4 HC complete FP64",from_device_a16(mixed[r].data,2048*tokens,true),expected.mixed,{.006,.005});
                if(has_injection)failures+=verify_pointwise("TP4 HC injection FP64",from_device_a16(gates[r].data,4*tokens,true),expected.gates,{.008,.004});
                std::vector<std::uint16_t> expected_bits(expected_input.size());
                for(std::size_t i=0;i<expected_bits.size();++i)expected_bits[i]=a16_bits(expected_input[i],true);
                failures+=verify_exact("TP4 HC complete residual boundaries",from_device<std::uint16_t>(rank[r].input,expected_bits.size()),expected_bits);
                failures+=rank[r].mixed->verify_guards("TP4 HC mixed");failures+=rank[r].gates->verify_guards("TP4 HC gates");
                failures+=rank[r].backing->verify_guards("TP4 HC caller scratch");failures+=rank[r].packet_guard->verify_guards("sum HC packet domain");
            }
        }

    }
    return failures;
}
}
int main(int argc,char** argv){if(cuda_unavailable())return 77;if(argc==2 && std::string_view(argv[1])=="--tp4"){const int failures=run_tp4()+run_tp4(true)+run_sum_tp4(false)+run_sum_tp4(true);std::cout<<(failures?"FAIL":"PASS")<<" TP4 HC FP64/independent Graph/widths/epochs/alias/guards\n";return failures?1:0;}if(argc!=1)return 2;int failures=run_w16_injection();for(int tokens:{1,2,3,4,5,6,8,31,65,128})for(bool branch:{false,true})for(bool fp16:{false,true})failures+=run_case(tokens,branch,fp16);std::cout<<(failures?"FAIL":"PASS")<<" gated residual FP64 and changed-input Graph\n";return failures?1:0;}
