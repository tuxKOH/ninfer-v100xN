#include "ninfer/ops/device_collective4.h"
#include "core/decode_graph.h"
#include "ops/a16_host.h"
#include <array>
#include <bit>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
namespace {
std::uint16_t rounded(double value,bool half){
    return half?std::bit_cast<std::uint16_t>(static_cast<_Float16>(value)):
        f32_to_bf16(static_cast<float>(value));
}
struct Buffer {
    int device;std::size_t size;void* allocation=nullptr;void* data=nullptr;
    Buffer(int d,std::size_t bytes):device(d),size(bytes){CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaMalloc(&allocation,bytes+256));data=static_cast<char*>(allocation)+128;}
    ~Buffer(){cudaSetDevice(device);cudaFree(allocation);}
    void clear(cudaStream_t stream){CUDA_CHECK(cudaMemsetAsync(allocation,0xa5,size+256,stream));}
    int guards(){std::array<unsigned char,256>x;CUDA_CHECK(cudaSetDevice(device));
        CUDA_CHECK(cudaMemcpy(x.data(),allocation,128,cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(x.data()+128,static_cast<char*>(data)+size,128,cudaMemcpyDeviceToHost));
        int bad=0;for(auto a:x)bad+=a!=0xa5;return bad;}
};
}
int main(){
    int available=0;if(cudaGetDeviceCount(&available)!=cudaSuccess || available<4)return 77;
    try{
        ExecutionContext ec({0,1,2,3});ops::PeerEvents peer(ec,ops::enable_peer_access(ec));
        const std::array<int,4> ids{0,1,2,3};DecodeGraphDeviceLauncher launcher(ids);
        std::array<std::unique_ptr<Buffer>,4> metadata;
        std::array<ops::DeviceCollective4Sync,4> sync;
        for(int r=0;r<4;++r){metadata[r]=std::make_unique<Buffer>(r,256);metadata[r]->clear(ec.dev[r]->stream);
            sync[r].tags=Tensor(metadata[r]->data,DType::I64,{13});
            sync[r].completion=Tensor(static_cast<char*>(metadata[r]->data)+128,DType::I32,{2});
            CUDA_CHECK(cudaMemsetAsync(sync[r].tags.data,0,sync[r].tags.bytes(),ec.dev[r]->stream));
            CUDA_CHECK(cudaMemsetAsync(sync[r].completion.data,0,sync[r].completion.bytes(),ec.dev[r]->stream));}
        std::uint64_t calls=0;int failures=0;
        for(bool half:{false,true})for(int rows:{6,1024,7685,6})for(int channels:{4,1024,2048}){
            // The I32 gather covers the 512 group IDs per TP4 prefill row.
            // Compare the full bit image in 16-bit units for every type.
            const bool index_rows=channels==1024;
            const auto dtype=half?DType::FP16:DType::BF16;const int elements=2048*rows;
            const auto gather_type=index_rows?DType::I32:dtype;
            const int gather_width=index_rows?channels/2:channels;
            std::array<std::unique_ptr<Buffer>,4> buffer,stage,part,gather1,gather2,owned;
            std::array<Tensor,4> values,staging,parts,output1,output2,row_sum;
            std::array<int,4> counts;int contributed=0;
            for(int r=0;r<4;++r){counts[r]=rows*(r+1)/4-rows*r/4;contributed+=counts[r];}
            if(contributed!=rows)throw std::runtime_error("invalid test partition");
            for(int r=0;r<4;++r){
                buffer[r]=std::make_unique<Buffer>(r,elements*2);stage[r]=std::make_unique<Buffer>(r,elements/4*2);
                part[r]=std::make_unique<Buffer>(r,channels*counts[r]*2);
                owned[r]=std::make_unique<Buffer>(r,2048*counts[r]*2);
                gather1[r]=std::make_unique<Buffer>(r,channels*rows*2);gather2[r]=std::make_unique<Buffer>(r,channels*rows*2);
                values[r]=Tensor(buffer[r]->data,dtype,{2048,rows});staging[r]=Tensor(stage[r]->data,dtype,{elements/4});
                parts[r]=Tensor(part[r]->data,gather_type,{gather_width,counts[r]});
                row_sum[r]=Tensor(owned[r]->data,dtype,{2048,counts[r]});
                output1[r]=Tensor(gather1[r]->data,gather_type,{gather_width,rows});
                output2[r]=Tensor(gather2[r]->data,gather_type,{gather_width,rows});
            }
            std::array<DecodeGraphDefinition,4> definitions;std::array<DecodeGraphExecutable,4> executable;
            std::array<DecodeGraphDeviceCapture,4> devices;
            for(int r=0;r<4;++r)devices[r]={r,ec.dev[r]->stream,&definitions[r]};
            capture_device_graphs(devices,[&]{
                // The following in-place allreduce rewrites these sources.
                // Every row-reduction reader must have retired first.
                ops::device_reduce_scatter_rows4(values,row_sum,sync,ec,peer);
                ops::device_allreduce_sum4(values,staging,sync,ec,peer);
                ops::device_allgather_rows4(output1,parts,sync,ec,peer);
                for(int r=0;r<4;++r){CUDA_CHECK(cudaSetDevice(r));
                    CUDA_CHECK(cudaMemsetAsync(parts[r].data,0xab,parts[r].bytes(),ec.dev[r]->stream));}
                ops::device_allgather_rows4(output2,parts,sync,ec,peer);
                ops::device_allreduce_sum4(values,staging,sync,ec,peer);
            });
            for(int r=0;r<4;++r){CUDA_CHECK(cudaSetDevice(r));executable[r].instantiate(definitions[r]);}
            for(int replay=0;replay<4;++replay){
                std::array<std::vector<std::uint16_t>,4> input,local;
                std::vector<std::uint16_t> expected_sum(elements),expected_rows(elements),expected_gather;
                for(int r=0;r<4;++r){
                    input[r].resize(elements);local[r].resize(channels*counts[r]);
                    for(int i=0;i<elements;++i)input[r][i]=a16_bits(((i%31)-15)*.00390625F+(r-2)*.015625F+replay*.0009765625F,half);
                    if(half){
                        // A tiny represented addend decides which side of a
                        // half midpoint wins. A private FP32 accumulator or
                        // FP64->FP32->FP16 staging loses that information.
                        constexpr std::uint16_t cases[3][4]{{0x3c00,0x1000,0x0001,0},
                            {0x3c01,0x1000,0x8001,0},{0x7bff,0x1000,0xfbff,0x0001}};
                        for(int i=0;i<elements;i+=17)input[r][i]=cases[(i/17+replay)%3][r];
                    }
                    for(int i=0;i<int(local[r].size());++i)local[r][i]=a16_bits(((i*7+r+replay)%97)*.0078125F,half);
                    expected_gather.insert(expected_gather.end(),local[r].begin(),local[r].end());
                    CUDA_CHECK(cudaSetDevice(r));const auto stream=ec.dev[r]->stream;
                    for(auto* p:{buffer[r].get(),stage[r].get(),part[r].get(),gather1[r].get(),gather2[r].get(),owned[r].get()})p->clear(stream);
                    CUDA_CHECK(cudaMemcpyAsync(values[r].data,input[r].data(),values[r].bytes(),cudaMemcpyHostToDevice,stream));
                    CUDA_CHECK(cudaMemcpyAsync(parts[r].data,local[r].data(),parts[r].bytes(),cudaMemcpyHostToDevice,stream));
                }
                for(int i=0;i<elements;++i){double sum=0;for(int r=0;r<4;++r)sum+=a16_float(input[r][i],half);
                    const auto first=rounded(sum,half);
                    expected_rows[i]=first;
                    expected_sum[i]=rounded(4.*a16_float(first,half),half);}
                std::array<DecodeGraphDeviceLaunch,4> launches;
                for(int r=0;r<4;++r)launches[r]={&executable[r],ec.dev[r]->stream};
                launcher.launch(launches);calls+=5;
                for(int r=0;r<4;++r){
                    CUDA_CHECK(cudaSetDevice(r));ec.dev[r]->synchronize();
                    std::vector<std::uint16_t> got(elements),g1(expected_gather.size()),g2(g1.size()),rs(2048*counts[r]);
                    CUDA_CHECK(cudaMemcpy(got.data(),values[r].data,got.size()*2,cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(g1.data(),output1[r].data,g1.size()*2,cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(g2.data(),output2[r].data,g2.size()*2,cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(rs.data(),row_sum[r].data,rs.size()*2,cudaMemcpyDeviceToHost));
                    failures+=got!=expected_sum;failures+=g1!=expected_gather;
                    failures+=!std::equal(rs.begin(),rs.end(),expected_rows.begin()+2048*(rows*r/4));
                    for(auto x:g2)failures+=x!=0xabab;
                    std::array<std::uint64_t,13> tags;
                    CUDA_CHECK(cudaMemcpy(tags.data(),sync[r].tags.data,sizeof(tags),cudaMemcpyDeviceToHost));
                    for(int i=0;i<13;++i)failures+=tags[i]!=calls;
                    for(auto* p:{buffer[r].get(),stage[r].get(),part[r].get(),gather1[r].get(),gather2[r].get(),owned[r].get(),metadata[r].get()})failures+=p->guards();
                }
            }
        }
        std::cout<<(failures?"FAIL":"PASS")<<" TP4 device collective independent FP64 sum/row sum/exact gather; widths/changed Graph/overwrite/epochs/guards\n";
        return failures?1:0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
