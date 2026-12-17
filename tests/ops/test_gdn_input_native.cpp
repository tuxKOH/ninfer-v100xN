#include "ninfer/ops/gdn_input_proj.h"
#include "ops/op_tester.h"
#include "a16_host.h"

#include <array>
#include <cmath>
#include <iostream>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
namespace {
float rounded(double value,bool fp16){return fp16?static_cast<float>(static_cast<_Float16>(value)):bf16_to_f32(f32_to_bf16(static_cast<float>(value)));}
struct Image {
    bool fp16;
    std::vector<float> host;
    DeviceBuffer device;
    Image(int count,unsigned seed,float magnitude,bool half=false):fp16(half),host(count){
        fill_uniform(host,seed,-magnitude,magnitude);round_to_a16(host,fp16);device=to_device_a16(host,fp16);
    }
    Tensor tensor(std::initializer_list<std::int32_t> shape){return Tensor(device.p,fp16?DType::FP16:DType::BF16,shape);}
    Weight weight(int n){Weight w{};w.qtype=QType::BF16_CTRL;w.layout=QuantLayout::Contiguous;w.n=n;w.k=2048;w.qdata=device.p;return w;}
};
double dot(const Image& x,const Image& w,int token,int row){
    double sum=0;for(int k=0;k<2048;++k)sum+=static_cast<double>(x.host[token*2048+k])*w.host[row*2048+k];return sum;
}
int run(int heads,int tokens,bool snapshot,bool fp16){
    const auto dtype=fp16?DType::FP16:DType::BF16;
    const int q=heads*64,v=heads*128,c=v*2,slots=tokens+3;
    Image x(2048*tokens,1,1,fp16),wq(c*2048,2,.04F),wz(v*2048,3,.04F),wa(heads*2048,4,.04F),wb(heads*2048,5,.04F);
    Image conv(c*4,6,.5F),alog(heads,7,.5F),bias(heads,8,.5F),state(c*3*slots,9,.5F,fp16);
    DeviceBuffer projection(c*tokens*2),convolution(c*tokens*2),query(q*tokens*2),key(q*tokens*2),value(v*tokens*2),z(v*tokens*2),g(heads*tokens*4),beta(heads*tokens*4);
    ops::NativeBf16GdnInputWeights weights{wq.weight(c),wz.weight(v),wa.weight(heads),wb.weight(heads),conv.tensor({4,c}),alog.tensor({heads}),bias.tensor({heads})};
    ops::NativeGdnInputOutputs out{Tensor(projection.p,dtype,{c,tokens}),Tensor(convolution.p,dtype,{c,tokens}),
        Tensor(query.p,dtype,{q,tokens}),Tensor(key.p,dtype,{q,tokens}),Tensor(value.p,dtype,{v,tokens}),
        Tensor(z.p,dtype,{v,tokens}),Tensor(g.p,DType::FP32,{heads,tokens}),Tensor(beta.p,DType::FP32,{heads,tokens})};
    auto input=x.tensor({2048,tokens}),states=state.tensor({c,3,slots});
    auto metadata=to_device(std::vector<int>{0,1});
    Tensor initial(metadata.p,DType::I32,{1}),base(static_cast<int*>(metadata.p)+1,DType::I32,{1});
    const auto bytes=ops::gdn_input_proj_native_workspace_bytes(heads,tokens);
    GuardedDeviceBuffer scratch(bytes);WorkspaceArena workspace(DeviceSpan{scratch.data(),bytes});
    cudaStream_t stream;cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"native GDN stream");
    cuda_synchronize();cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"native GDN capture");
    ops::gdn_input_proj_native(input,weights,states,initial,base,snapshot,out,workspace,stream);
    cudaGraph_t graph;cudaGraphExec_t executable;
    cuda_check(cudaStreamEndCapture(stream,&graph),"native GDN capture end");
    cuda_check(cudaGraphInstantiate(&executable,graph,0),"native GDN instantiate");
    int failures=0;
    for(int replay=0;replay<3;++replay){
        if(replay)for(auto& a:x.host)a=-a;
        // The same captured graph must select disjoint and overlapping input
        // slots, and a changed destination interval, from current device data.
        const int source_slot=replay==0?0:replay==1?tokens:tokens+2;
        const int destination_base=replay==2?2:1;
        const std::array<int,2> selected_slots{source_slot,destination_base};
        metadata.copy_from_host(selected_slots.data(),sizeof(selected_slots));
        auto copy=[](Image& image){std::vector<std::uint16_t> bits(image.host.size());for(std::size_t i=0;i<bits.size();++i)bits[i]=a16_bits(image.host[i],image.fp16);image.device.copy_from_host(bits.data(),bits.size()*2);};
        copy(x);copy(state);cuda_synchronize();
        cuda_check(cudaGraphLaunch(executable,stream),"native GDN replay");cuda_synchronize(stream);
        const auto projected=from_device_a16(projection.p,c*tokens,fp16),convolved=from_device_a16(convolution.p,c*tokens,fp16),zs=from_device_a16(z.p,v*tokens,fp16);
        const auto qs=from_device_a16(query.p,q*tokens,fp16),ks=from_device_a16(key.p,q*tokens,fp16),vs=from_device_a16(value.p,v*tokens,fp16);
        const auto gs=from_device<float>(g,heads*tokens),bs=from_device<float>(beta,heads*tokens);
        std::vector<double> actual,expected;
        for(int row:std::array{0,1,q-1,q,q+1,2*q-1,2*q,c-2,c-1}){
            const int first=source_slot*c*3;
            std::array<double,3> history{state.host[first+row],state.host[first+c+row],state.host[first+2*c+row]};
            for(int t=0;t<tokens;++t){
                const auto next=rounded(dot(x,wq,t,row),fp16);actual.push_back(projected[t*c+row]);expected.push_back(next);
                double value=0;for(int j=0;j<3;++j)value+=history[j]*conv.host[row*4+j];value+=next*conv.host[row*4+3];
                actual.push_back(convolved[t*c+row]);expected.push_back(value/(1.+std::exp(-value)));
                history={history[1],history[2],next};
            }
        }
        for(int row:std::array{0,v/2,v-1})for(int t=0;t<tokens;++t){actual.push_back(zs[t*v+row]);expected.push_back(dot(x,wz,t,row));}
        failures+=verify_reduction("native GDN projections/convolution independent FP64",actual,expected,{.002,.001,.004});
        actual.clear();expected.clear();
        for(int h=0;h<heads;++h)for(int t=0;t<tokens;++t){
            const double a=rounded(dot(x,wa,t,h),fp16)+static_cast<double>(bias.host[h]),b=rounded(dot(x,wb,t,h),fp16);
            const double softplus=a>0?a+std::log1p(std::exp(-a)):std::log1p(std::exp(a));
            actual.push_back(gs[t*heads+h]);expected.push_back(-std::exp(static_cast<double>(alog.host[h]))*softplus);
            actual.push_back(bs[t*heads+h]);expected.push_back(1./(1.+std::exp(-b)));
        }
        failures+=verify_pointwise("native GDN represented A16 control FP64",actual,expected,{1e-6,1e-6});
        for(int t=0;t<tokens;++t)for(int row=0;row<c;++row){
            const double separated=row<q?qs[t*q+row]:row<2*q?ks[t*q+row-q]:vs[t*v+row-2*q];
            if(separated!=convolved[t*c+row])++failures;
        }
        std::vector<std::uint16_t> expected_state(state.host.size());
        for(std::size_t i=0;i<expected_state.size();++i)expected_state[i]=a16_bits(state.host[i],fp16);
        for(int row=0;row<c;++row){
            const int first=source_slot*c*3;
            std::array<float,3> history{state.host[first+row],state.host[first+c+row],state.host[first+2*c+row]};
            for(int t=0;t<tokens;++t){
                history={history[1],history[2],static_cast<float>(projected[t*c+row])};
                if(snapshot || t==tokens-1){const int at=(snapshot?destination_base+t:0)*c*3+row;for(int j=0;j<3;++j)expected_state[at+j*c]=a16_bits(history[j],fp16);}
            }
        }
        failures+=verify_exact("native GDN exact state frontiers/untouched slots",from_device<std::uint16_t>(state.device,expected_state.size()),expected_state);
    }
    failures+=scratch.verify_guards("native GDN scratch");
    if(workspace.used()!=0 || workspace.peak_used()>bytes)++failures;
    cuda_check(cudaGraphExecDestroy(executable),"native GDN destroy executable");cuda_check(cudaGraphDestroy(graph),"native GDN destroy graph");cuda_check(cudaStreamDestroy(stream),"native GDN destroy stream");
    return failures;
}
}
int main(){if(cuda_unavailable())return 77;int failures=0;for(int heads:{8,16,32})for(int tokens:{1,5,6})for(bool snapshot:{false,true})for(bool fp16:{false,true})failures+=run(heads,tokens,snapshot,fp16);for(int tokens:{2,3,4})for(bool snapshot:{false,true})failures+=run(8,tokens,snapshot,true);std::cout<<(failures?"FAIL":"PASS")<<" native GDN input FP64/state/changed-input Graph\n";return failures?1:0;}
