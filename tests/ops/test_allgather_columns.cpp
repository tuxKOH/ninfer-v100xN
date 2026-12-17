#include "ninfer/ops/allreduce.h"
#include "core/decode_graph.h"
#include "ops/op_tester.h"
#include <array>
#include <memory>
using namespace ninfer;
namespace {
void sync(const ExecutionContext& ec){for(int r=0;r<4;++r)ec.dev[r]->synchronize();}
int run(ExecutionContext& ec,const ops::PeerEvents& events,int columns,bool ragged){
 std::array<int,4>widths{1536,1536,1536,1536};if(ragged)widths={17,32,41,54};int width=0;for(int v:widths)width+=v;
 std::array<std::unique_ptr<test::GuardedDeviceBuffer>,4> inputs,outputs;std::array<Tensor,4>part,full;std::array<std::vector<std::uint16_t>,4>source;std::vector<std::uint16_t>expected(width*columns);
 for(int r=0;r<4;++r){CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));inputs[r]=std::make_unique<test::GuardedDeviceBuffer>(widths[r]*columns*2);outputs[r]=std::make_unique<test::GuardedDeviceBuffer>(width*columns*2);part[r]={inputs[r]->data(),DType::BF16,{widths[r],columns}};full[r]={outputs[r]->data(),DType::BF16,{width,columns}};source[r].resize(widths[r]*columns);}
 auto publish=[&](int iteration){int offset=0;for(int r=0;r<4;++r){CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));for(int t=0;t<columns;++t)for(int c=0;c<widths[r];++c){const auto value=std::uint16_t(17+iteration*1003+r*641+t*79+c*7);source[r][t*widths[r]+c]=value;expected[t*width+offset+c]=value;}CUDA_CHECK(cudaMemcpyAsync(part[r].data,source[r].data(),part[r].bytes(),cudaMemcpyHostToDevice,ec.dev[r]->stream));offset+=widths[r];}sync(ec);};
 auto check=[&]{sync(ec);int failures=0;for(int r=0;r<4;++r){CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));failures+=test::verify_exact("allgather columns original token/channel order",test::from_device<std::uint16_t>(full[r].data,expected.size()),expected);failures+=test::verify_exact("allgather columns source unchanged",test::from_device<std::uint16_t>(part[r].data,source[r].size()),source[r]);failures+=inputs[r]->verify_guards("column input")+outputs[r]->verify_guards("column output");}return failures;};
 publish(0);ops::allgather_columns(full,part,ec,events);int failures=check();
 std::array<std::unique_ptr<DecodeGraphPeerBridge>,3>bridges;std::array<DecodeGraphPeerCapture,3>peers;
 for(int r=1;r<4;++r){bridges[r-1]=std::make_unique<DecodeGraphPeerBridge>(ec.dev[0]->device,ec.dev[r]->device);peers[r-1]={bridges[r-1].get(),ec.dev[r]->stream};}
 CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));DecodeGraphDefinition graph;graph.capture(ec.dev[0]->stream,[&]{ops::allgather_columns(full,part,ec,events);ops::allgather_columns(full,part,ec,events);},peers);DecodeGraphExecutable replay;replay.instantiate(graph);
 for(int trial=1;trial<=3;++trial){publish(trial);CUDA_CHECK(cudaSetDevice(ec.dev[0]->device));replay.launch(ec.dev[0]->stream);for(int r=1;r<4;++r)bridges[r-1]->gate_followup(ec.dev[r]->stream,ec.dev[0]->stream);failures+=check();}
 return failures;
}
}
int main(){try{int n=0;CUDA_CHECK(cudaGetDeviceCount(&n));if(n<4)return 77;ExecutionContext ec({0,1,2,3});const bool direct=ops::enable_peer_access(ec);int failures=0;for(bool peer:{false,true}){if(peer && !direct)continue;ops::PeerEvents events(ec,peer);for(int t:{1,7,8,33})for(bool ragged:{false,true})failures+=run(ec,events,t,ragged);}std::cout<<"allgather columns byte/Graph/guards failures="<<failures<<'\n';return failures!=0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
