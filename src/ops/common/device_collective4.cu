#include "ninfer/ops/device_collective4.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops {
namespace {
using Word=unsigned long long;
struct Domain {Word* tags[4];unsigned* completion[4];};
struct Sources {const void* rank[4];};
__device__ __forceinline__ Word acquire(const Word* p){
    Word v;asm volatile("ld.acquire.sys.global.u64 %0, [%1];":"=l"(v):"l"(p):"memory");return v;
}
__device__ __forceinline__ void release(Word* p,Word v){
    asm volatile("st.release.sys.global.u64 [%0], %1;"::"l"(p),"l"(v):"memory");
}
__device__ void wait(Domain d,int rank,int phase){
    const Word epoch=d.tags[rank][12];
    if(threadIdx.x==0)for(int peer=0;peer<4;++peer)
        while(static_cast<long long>(acquire(d.tags[rank]+phase*4+peer)-epoch)<0){}
    __syncthreads();
}
__device__ void wait_source(Domain d,int rank,int phase,int source){
    const Word epoch=d.tags[rank][12];
    if(threadIdx.x==0)
        while(static_cast<long long>(acquire(d.tags[rank]+phase*4+source)-epoch)<0){}
    __syncthreads();
}
__device__ void publish(Domain d,int rank,int phase){
    const Word epoch=d.tags[rank][12];
    for(int peer=0;peer<4;++peer)release(d.tags[peer]+phase*4+rank,epoch);
}
__global__ void begin(Domain d,int rank){
    if(threadIdx.x==0){
        d.completion[rank][0]=0;d.completion[rank][1]=0;
        ++d.tags[rank][12];publish(d,rank,0);
    }
}
__device__ void complete(Domain d,int rank,int phase,int counter){
    // The block barrier collects every writer. The acq_rel RMW chain carries
    // all completed blocks into the final publisher's system release.
    __syncthreads();
    if(threadIdx.x==0){
        unsigned ticket;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
            :"=r"(ticket):"l"(d.completion[rank]+counter):"memory");
        if(ticket==gridDim.x*gridDim.y-1)publish(d,rank,phase);
    }
}
__device__ uint4 read4(const void* p){
    uint4 v;asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
        :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");return v;
}
__device__ uint2 read2(const void* p){
    uint2 v;asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
        :"=r"(v.x),"=r"(v.y):"l"(p):"memory");return v;
}
template<bool Half>
__global__ void reduce_scatter(Sources sources,void* staging,Domain d,int rank,int packs,int first){
    wait(d,rank,0);
    const int at=blockIdx.x*256+threadIdx.x;
    if(at<packs){
        uint4 raw[4];
#pragma unroll
        for(int r=0;r<4;++r)raw[r]=read4(static_cast<const uint4*>(sources.rank[r])+first+at);
        uint4 output;
#pragma unroll
        for(int i=0;i<8;++i){
            using Sum=std::conditional_t<Half,double,float>;
            Sum sum=0;
#pragma unroll
            for(int r=0;r<4;++r){
                const auto bits=reinterpret_cast<const unsigned short*>(&raw[r])[i];
                const float value=Half?__half2float(__ushort_as_half(bits)):
                    __bfloat162float(__ushort_as_bfloat16(bits));
                if(r==0)sum=value;else sum+=value;
            }
            if constexpr(Half)reinterpret_cast<unsigned short*>(&output)[i]=__half_as_ushort(__double2half(sum));
            else reinterpret_cast<unsigned short*>(&output)[i]=__bfloat16_as_ushort(__float2bfloat16_rn(sum));
        }
        static_cast<uint4*>(staging)[at]=output;
    }
    complete(d,rank,1,0);
}
__global__ void gather_quarters(Sources partials,void* output,Domain d,int rank,int packs){
    // A block only reads one immutable shard. Admit it at that source's
    // publication and spread the first read wave over the four owners.
    // The final all-rank barrier still protects every source's reuse.
    const int source=(blockIdx.y+rank)%4;
    wait_source(d,rank,1,source);
    // Four independent vector copies amortize each CTA and overlap its peer
    // reads. The following completion still covers every destination word.
#pragma unroll
    for(int item=0;item<4;++item){
    const int at=(blockIdx.x*4+item)*256+threadIdx.x;
    if(at<packs)static_cast<uint4*>(output)[source*packs+at]=
        read4(static_cast<const uint4*>(partials.rank[source])+at);
    }
    complete(d,rank,2,1);
}
struct Blocks {int ends[4];};
template<bool Wide>
__global__ void gather_rows(Sources sources,void* output,Domain d,int rank,Blocks blocks){
    // Stripe adjacent wide CTAs across all owners. For a fixed x, the
    // four y values still cover every source exactly once, including the
    // final ragged tile. A CTA waits only for its own source epoch.
    const int stripe=Wide?(blockIdx.x&3):0;
    const int source=(blockIdx.y+rank+stripe)%4;
    wait_source(d,rank,0,source);
    constexpr int Items=Wide?4:1;
    const int first=source?blocks.ends[source-1]:0;
    const int count=blocks.ends[source]-first;
#pragma unroll
    for(int item=0;item<Items;++item){
    const int at=(blockIdx.x*Items+item)*256+threadIdx.x;
    if(at<count){
        if constexpr(Wide)static_cast<uint4*>(output)[first+at]=read4(static_cast<const uint4*>(sources.rank[source])+at);
        else static_cast<uint2*>(output)[first+at]=read2(static_cast<const uint2*>(sources.rank[source])+at);
    }
    }
    complete(d,rank,1,0);
}
__global__ void finish(Domain d,int rank,int phase){wait(d,rank,phase);}

bool shape(const Tensor& x,DType dtype,int n){return x.data && x.is_contiguous() && x.dtype==dtype &&
    x.ne[0]==n && x.ne[1]==1 && x.ne[2]==1 && x.ne[3]==1;}
bool matrix(const Tensor& x){return x.data && x.is_contiguous() && x.ne[0]>0 && x.ne[1]>0 && x.ne[2]==1 && x.ne[3]==1;}
bool overlaps(const Tensor& x,const Tensor& y){
    const auto a=reinterpret_cast<std::uintptr_t>(x.data),b=reinterpret_cast<std::uintptr_t>(y.data);
    return a<b+y.bytes() && b<a+x.bytes();
}
Domain domain(std::span<const DeviceCollective4Sync> state,const ExecutionContext& ec,const PeerEvents& peer){
    if(ec.device_count!=4 || !peer.live() || peer.ranks()!=4 || !peer.direct_peer_access() ||
       !peer.packet_storage(0) || state.size()!=4)
        throw std::invalid_argument("device collective requires a qualified SM70 TP4 stream domain");
    Domain d;
    for(int r=0;r<4;++r){
        if(!shape(state[r].tags,DType::I64,13) || !shape(state[r].completion,DType::I32,2))
            throw std::invalid_argument("device collective requires private tags[13] and completion[2]");
        d.tags[r]=static_cast<Word*>(state[r].tags.data);d.completion[r]=static_cast<unsigned*>(state[r].completion.data);
    }
    return d;
}
struct DeviceGuard {
    int saved;DeviceGuard(){CUDA_CHECK(cudaGetDevice(&saved));}~DeviceGuard(){cudaSetDevice(saved);}
};
}
void device_allreduce_sum4(std::span<const Tensor> buffers,std::span<const Tensor> staging,
    std::span<const DeviceCollective4Sync> sync,const ExecutionContext& ec,const PeerEvents& peer){
    const auto d=domain(sync,ec,peer);
    if(buffers.size()!=4 || staging.size()!=4)throw std::invalid_argument("device sum requires four buffer/staging views");
    const auto dtype=buffers[0].dtype;const auto elements=buffers[0].numel();
    if((dtype!=DType::BF16 && dtype!=DType::FP16) || elements<32 || elements%32 ||
       elements>std::numeric_limits<int>::max())throw std::invalid_argument("device sum requires an aligned A16 vector");
    Sources source,parts;
    for(int r=0;r<4;++r){
        if(!buffers[r].data || !buffers[r].is_contiguous() || buffers[r].dtype!=dtype || buffers[r].numel()!=elements ||
           !staging[r].data || !staging[r].is_contiguous() || staging[r].dtype!=dtype || staging[r].numel()<elements/4 ||
           overlaps(buffers[r],staging[r]))throw std::invalid_argument("device sum input/staging shape or overlap");
        source.rank[r]=buffers[r].data;parts.rank[r]=staging[r].data;
    }
    const DeviceGuard guard;const int packs=elements/32;
    for(int r=0;r<4;++r){
        CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));const auto stream=ec.dev[r]->stream;
        begin<<<1,32,0,stream>>>(d,r);
        if(dtype==DType::FP16)reduce_scatter<true><<<(packs+255)/256,256,0,stream>>>(source,staging[r].data,d,r,packs,r*packs);
        else reduce_scatter<false><<<(packs+255)/256,256,0,stream>>>(source,staging[r].data,d,r,packs,r*packs);
        gather_quarters<<<dim3((packs+1023)/1024,4),256,0,stream>>>(parts,buffers[r].data,d,r,packs);
        finish<<<1,32,0,stream>>>(d,r,2);CUDA_CHECK(cudaGetLastError());
    }
}
void device_reduce_scatter_rows4(std::span<const Tensor> inputs,std::span<const Tensor> output,
    std::span<const DeviceCollective4Sync> sync,const ExecutionContext& ec,const PeerEvents& peer){
    const auto d=domain(sync,ec,peer);
    if(inputs.size()!=4 || output.size()!=4)throw std::invalid_argument("device row sum requires four input/output views");
    const auto dtype=inputs[0].dtype;
    if((dtype!=DType::BF16 && dtype!=DType::FP16) || !matrix(inputs[0]) || inputs[0].ne[0]%8 ||
       inputs[0].numel()>std::numeric_limits<int>::max())
        throw std::invalid_argument("device row sum requires aligned A16 rows");
    Sources sources;std::int64_t rows=0;
    for(int r=0;r<4;++r){
        if(!matrix(inputs[r]) || !matrix(output[r]) || inputs[r].dtype!=dtype || output[r].dtype!=dtype ||
           inputs[r].ne[0]!=inputs[0].ne[0] || inputs[r].ne[1]!=inputs[0].ne[1] ||
           output[r].ne[0]!=inputs[0].ne[0] || overlaps(inputs[r],output[r]))
            throw std::invalid_argument("device row sum shape or overlap");
        rows+=output[r].ne[1];sources.rank[r]=inputs[r].data;
    }
    if(rows!=inputs[0].ne[1])throw std::invalid_argument("device row sum outputs do not cover input rows");
    const DeviceGuard guard;int first=0;
    for(int r=0;r<4;++r){
        CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));const auto stream=ec.dev[r]->stream;
        const int packs=output[r].numel()/8;
        begin<<<1,32,0,stream>>>(d,r);
        if(dtype==DType::FP16)reduce_scatter<true><<<(packs+255)/256,256,0,stream>>>(sources,output[r].data,d,r,packs,first);
        else reduce_scatter<false><<<(packs+255)/256,256,0,stream>>>(sources,output[r].data,d,r,packs,first);
        finish<<<1,32,0,stream>>>(d,r,1);CUDA_CHECK(cudaGetLastError());
        first+=packs;
    }
}
void device_allgather_rows4(std::span<const Tensor> destination,std::span<const Tensor> parts,
    std::span<const DeviceCollective4Sync> sync,const ExecutionContext& ec,const PeerEvents& peer,
    std::span<const cudaStream_t> streams){
    const auto d=domain(sync,ec,peer);
    if(destination.size()!=4 || parts.size()!=4 || (!streams.empty() && streams.size()!=4))
        throw std::invalid_argument("device gather requires four input/output views and either zero or four explicit streams");
    const auto dtype=destination[0].dtype;
    const int per_word=dtype==DType::I32?2:4;
    if((dtype!=DType::BF16 && dtype!=DType::FP16 && dtype!=DType::I32) ||
       !matrix(destination[0]) || destination[0].ne[0]%per_word)
        throw std::invalid_argument("device gather requires aligned A16 or I32 rows");
    Blocks blocks{};Sources sources;std::int64_t total=0;
    for(int r=0;r<4;++r){
        if(!matrix(destination[r]) || !matrix(parts[r]) || destination[r].dtype!=dtype || parts[r].dtype!=dtype ||
           destination[r].ne[0]!=destination[0].ne[0] || destination[r].ne[1]!=destination[0].ne[1] ||
           parts[r].ne[0]!=destination[0].ne[0] || overlaps(destination[r],parts[r]))
            throw std::invalid_argument("device gather shape or overlap");
        total+=parts[r].numel()/per_word;
        if(total>std::numeric_limits<int>::max())throw std::invalid_argument("device gather extent exceeds its profile");
        blocks.ends[r]=total;sources.rank[r]=parts[r].data;
    }
    if(total!=destination[0].numel()/per_word)throw std::invalid_argument("device gather rows do not cover destination");
    bool wide=true;
    for(int r=0;r<4;++r)wide&=blocks.ends[r]%2==0 &&
        (reinterpret_cast<std::uintptr_t>(destination[r].data)&15U)==0 &&
        (reinterpret_cast<std::uintptr_t>(parts[r].data)&15U)==0;
    if(wide){for(int r=0;r<4;++r)blocks.ends[r]/=2;total/=2;}
    int maximum=0;
    for(int r=0;r<4;++r)maximum=std::max(maximum,blocks.ends[r]-(r?blocks.ends[r-1]:0));
    const DeviceGuard guard;
    for(int r=0;r<4;++r){
        CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));
        const auto stream=streams.empty()?ec.dev[r]->stream:streams[r];
        begin<<<1,32,0,stream>>>(d,r);
        if(wide)gather_rows<true><<<dim3((maximum+1023)/1024,4),256,0,stream>>>(sources,destination[r].data,d,r,blocks);
        else gather_rows<false><<<dim3((maximum+255)/256,4),256,0,stream>>>(sources,destination[r].data,d,r,blocks);
        finish<<<1,32,0,stream>>>(d,r,1);CUDA_CHECK(cudaGetLastError());
    }
}
}
