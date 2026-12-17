#include "targets/qwen4_35b_a3b/impl/model_view.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

using namespace ninfer;
namespace qwen4=ninfer::targets::qwen4_35b_a3b;
namespace {
// Expected bytes come from logical parent rows, independently of PlaneCopy.
// Check the entire resident image with bounded host staging.
void check_words(const artifact::Reader& reader,const artifact::MaterializedArtifact& image,
                 artifact::ObjectHandle handle,int rank,std::uint64_t outer,
                 std::uint64_t source_stride,std::uint64_t begin,std::uint64_t width,
                 int segments=1,std::uint64_t segment_stride=0){
    const auto source=reader.payload(reader.objects()[handle.index]).data;
    const auto packed_width=width*segments;
    if(image.device_bytes(handle,rank)!=outer*packed_width)
        throw std::runtime_error("real intermediate shard has wrong byte extent");
    const auto rows_per_chunk=std::max<std::uint64_t>(1,4ULL*1024*1024/packed_width);
    std::vector<std::byte> actual(std::min(outer,rows_per_chunk)*packed_width);
    CUDA_CHECK(cudaSetDevice(rank));
    for(std::uint64_t row=0;row<outer;row+=rows_per_chunk){
        const auto rows=std::min(rows_per_chunk,outer-row);
        CUDA_CHECK(cudaMemcpy(actual.data(),static_cast<const std::byte*>(image.device_data(handle,rank))+
            row*packed_width,rows*packed_width,cudaMemcpyDeviceToHost));
        for(std::uint64_t r=0;r<rows;++r)for(int segment=0;segment<segments;++segment){
            if(std::memcmp(actual.data()+r*packed_width+segment*width,
                source.data()+(row+r)*source_stride+begin+segment*segment_stride,width)!=0)
                throw std::runtime_error("real intermediate materialization changes native source words");
        }
    }
}
}
int main(){
    const char* path=std::getenv("NINFER_QWEN4_ARTIFACT");
    const char* width=std::getenv("NINFER_QWEN4_RANKS");
    if(!path || !*path || !width || !*width)return 77;
    try{
        const int ranks=std::stoi(width);
        if(ranks!=2 && ranks!=4)throw std::invalid_argument("select two or four ranks");
        std::vector<int> ids(ranks);for(int r=0;r<ranks;++r)ids[r]=r;
        ExecutionContext execution(ids);
        artifact::Reader reader(path);artifact::Binder binder(reader,ranks);
        auto plan=qwen4::bind_model(binder,true);
        auto image=artifact::materialize(reader,plan.materialization,execution);
        std::vector<qwen4::ModelView> views;
        for(int rank=0;rank<ranks;++rank){
            CUDA_CHECK(cudaSetDevice(rank));views.push_back(qwen4::model_view(plan.bindings,image,rank));
            std::size_t free=0,total=0;CUDA_CHECK(cudaMemGetInfo(&free,&total));
            std::cout<<"Qwen4 native MTP weights rank="<<rank<<" reserved="
                <<image.stats().per_device_capacity_bytes[rank]<<" free="<<free<<" total="<<total<<'\n';
        }
        for(int rank=0;rank<ranks;++rank){
            // Independently compare both original vocabulary intervals in
            // bounded chunks; this checks the materialized words, not the map.
            if(ranks==4){
                const auto source=reader.payload(reader.objects()[plan.bindings.head.index]).data;
                std::vector<std::byte> actual(256*2048*2);
                for(int first=0;first<62080;first+=256){
                    const int rows=std::min(256,62080-first);
                    CUDA_CHECK(cudaSetDevice(rank));
                    CUDA_CHECK(cudaMemcpy(actual.data(),static_cast<const std::byte*>(image.device_data(plan.bindings.head,rank))+
                        std::uint64_t(first)*2048*2,std::uint64_t(rows)*2048*2,cudaMemcpyDeviceToHost));
                    for(int row=0;row<rows;++row){const int local=first+row;
                        const int token=local<4096?rank*4096+local:16384+rank*57984+local-4096;
                        if(std::memcmp(actual.data()+row*2048*2,source.data()+std::uint64_t(token)*2048*2,2048*2))
                            throw std::runtime_error("balanced vocabulary changed original BF16 row words");
                    }
                }
            }
            for(auto handle:{plan.bindings.layers[0].attn_hc.up,plan.bindings.mixer.up,
                             plan.bindings.draft.layer.attn_hc.up,plan.bindings.draft.mixer.up})
                check_words(reader,image,handle,rank,1,8192ULL*256*2,0,8192ULL*256*2);
            const auto check_moe=[&](const qwen4::MoeBindings& b,bool draft){
                const std::uint64_t width=512/ranks;
                const auto direct=[&](artifact::ObjectHandle handle,std::uint64_t outer,std::uint64_t stride){
                    check_words(reader,image,handle,rank,outer,stride,rank*(stride/ranks),stride/ranks);
                };
                if(draft){
                    check_words(reader,image,b.gate_up_codes,rank,256,1024ULL*2048*2,
                        rank*width*2048*2,width*2048*2,2,512ULL*2048*2);
                    direct(b.down_codes,256*2048,512*2);
                }else{
                    direct(b.gate_up_codes,256*2,512*1024);
                    direct(b.gate_up_scales,256*2,512*128);
                    direct(b.down_codes,256*64,32*256);
                    direct(b.down_scales,256*64,32*32);
                    for(auto handle:{b.gate_up_multipliers,b.gate_up_input_scales,b.down_multipliers,b.down_input_scales}){
                        const auto bytes=reader.payload(reader.objects()[handle.index]).data.size();
                        check_words(reader,image,handle,rank,1,bytes,0,bytes);
                    }
                }
                direct(b.shared_gate_projection,1,512*2048*2);
                direct(b.shared_up_projection,1,512*2048*2);
                direct(b.shared_down,2048,512*2);
            };
            for(const auto& layer:plan.bindings.layers)check_moe(layer.moe,false);
            check_moe(plan.bindings.draft.layer.moe,true);
            std::uint64_t expected=0;
            for(const auto& object:plan.materialization.device_objects)if(object.device==rank)expected+=object.bytes;
            if(image.stats().per_device_h2d_bytes[rank]!=expected)
                throw std::runtime_error("strided H2D statistics count source gaps instead of selected bytes");
        }
        std::uint64_t expected_host=20480458752ULL+(ranks==2?248320ULL*2048*2:0)+(3+16+16)*8;
        for(auto handle:{plan.bindings.config,plan.bindings.quantization,plan.bindings.tokenizer,
                         plan.bindings.tokenizer_config,plan.bindings.generation_config})
            expected_host+=reader.payload(reader.objects()[handle.index]).data.size();
        if(image.stats().retained_host_bytes!=expected_host)
            throw std::runtime_error("original PLE/embedding/frontend host placement differs from the selected TP domain");
        std::cout<<"PASS Qwen4 real original-word materialization/native model views on "<<ranks<<" GPUs\n";
        return 0;
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
