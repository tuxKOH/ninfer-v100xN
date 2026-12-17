#include "artifact/materializer.h"
#include "artifact/typed_binding.h"
#include "artifact_fixture.h"

#include <array>
#include <iostream>
#include <vector>

namespace {
__global__ void read_mapped(const unsigned char* source,unsigned char* output,int rank){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<512)output[i]=source[i]^static_cast<unsigned char>(rank*17);
}
}
int main(){
    try{
        int available=0;const auto status=cudaGetDeviceCount(&available);
        if(status==cudaErrorNoDevice || status==cudaErrorInsufficientDriver || available<2)return 77;
        CUDA_CHECK(status);
        using namespace ninfer;
        using Json=test::artifact_fixture::Json;
        auto fixture=test::artifact_fixture::write_fixture({
            {"identity",{{"model_id","mapped-host-fixture"},{"weights_id","original"}}},
            {"objects",Json::array({{{"name","original"},{"kind","tensor"},{"shape",{512}},
                {"format","U8"},{"layout","contiguous-le-v1"},{"offset",0},{"bytes",512}},
                {{"name","device-control"},{"kind","tensor"},{"shape",{1}},
                {"format","I32"},{"layout","contiguous-le-v1"},{"offset",512},{"bytes",4}}})}
        },"multi_gpu_mapped_host");
        // The fixture writes ordinal 1 into every first-object byte.
        artifact::Reader reader(fixture.path);
        for(int count:{2,4}){
            if(available<count)continue;
            std::vector<int> ids(count);for(int i=0;i<count;++i)ids[i]=i;
            ExecutionContext execution(ids);
            artifact::Binder binder(reader,count);
            const auto handle=artifact::bind_tensor(binder,"original",artifact::NumericFormat::U8,
                {512},artifact::TensorPlacement::MappedHost);
            (void)artifact::bind_tensor(binder,"device-control",artifact::NumericFormat::I32,
                {1},artifact::TensorPlacement::Device);
            auto plan=binder.finish();
            auto image=artifact::materialize(reader,plan,execution);
            if(image.stats().retained_host_bytes!=512 || image.stats().h2d_bytes!=std::uint64_t(count*4) ||
                image.stats().device_capacity_bytes!=std::uint64_t(count*4))throw std::runtime_error("mapped tensor was copied or counted more than once");
            for(int rank=0;rank<count;++rank){
                CUDA_CHECK(cudaSetDevice(rank));
                DeviceBuffer output(512);
                const auto* source=static_cast<const unsigned char*>(image.device_data(handle,rank));
                if(image.device_bytes(handle,rank)!=512)throw std::runtime_error("mapped device view has wrong extent");
                cudaGraph_t graph;cudaGraphExec_t executable;
                const auto stream=execution.dev[rank]->stream;
                CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
                read_mapped<<<2,256,0,stream>>>(source,static_cast<unsigned char*>(output.p),rank);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaStreamEndCapture(stream,&graph));CUDA_CHECK(cudaGraphInstantiate(&executable,graph,0));
                for(int replay=0;replay<2;++replay){
                    CUDA_CHECK(cudaGraphLaunch(executable,stream));CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::array<unsigned char,512> actual{};output.copy_to_host(actual.data(),512);
                    for(auto byte:actual)if(byte!=(1^(rank*17)))throw std::runtime_error("GPU read differs from original mapped host words");
                }
                CUDA_CHECK(cudaGraphExecDestroy(executable));CUDA_CHECK(cudaGraphDestroy(graph));
            }
        }
        std::cout<<"PASS one original host tensor, per-device mapped reads and Graph lifetime on TP2/TP4\n";
        return 0;
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
