#include "ninfer/ops/dflash2_state.h"
#include "ops/linear/bf16/bf16_launch.h"
#include "ops/op_tester.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <numeric>

using namespace ninfer;
using namespace ninfer::test;
namespace {
constexpr ReductionCriterion criterion{1./256,1./256,2./256};
struct Fixture {
 int n,k,t;
 std::vector<float>x,w;
 DeviceBuffer dx,dw;GuardedDeviceBuffer dy,statistics,scratch;WorkspaceArena workspace;Tensor input,output,stats;
 Weight original;ops::DFlash2LinearWeight weight;
 Fixture(int rows,int cols,int tokens):n(rows),k(cols),t(tokens),x(std::size_t(k)*t),w(std::size_t(n)*k),dx(x.size()*2),dw(w.size()*2),dy(std::size_t(n)*t*2),statistics(n*3*4),scratch(std::max<std::size_t>(256,ops::dflash2_linear_workspace_bytes(n,k,tokens))),workspace(DeviceSpan{scratch.data(),scratch.bytes()}),input(dx.p,DType::BF16,{k,t}),output(dy.data(),DType::BF16,{n,t}),stats(statistics.data(),DType::FP32,{3,n}){
  fill_uniform(x,7107+n,-.2,.2);fill_uniform(w,9001+k,-.08,.08);round_to_bf16(x);round_to_bf16(w);
  original.qtype=QType::BF16_CTRL;original.qdata=original.payload=dw.p;original.payload_bytes=dw.bytes;original.n=n;original.k=k;original.layout=QuantLayout::Contiguous;
  publish_weights();publish();
 }
 void publish(){std::vector<std::uint16_t>b(x.size());for(std::size_t i=0;i<b.size();++i)b[i]=f32_to_bf16(x[i]);dx.copy_from_host(b.data(),b.size()*2);}
 void publish_weights(){std::vector<std::uint16_t>b(w.size());for(std::size_t i=0;i<b.size();++i)b[i]=f32_to_bf16(w[i]);dw.copy_from_host(b.data(),b.size()*2);weight=ops::dflash2_prepare_linear_weight(original,stats,nullptr);cuda_synchronize();}
 int compare(const char* label,bool exact=false){
  auto y=from_device<std::uint16_t>(dy.data(),std::size_t(n)*t);std::vector<double>actual,expected;std::vector<std::uint16_t>bits;
  std::vector<int>tokens;if(t<=32){tokens.resize(t);std::iota(tokens.begin(),tokens.end(),0);}else tokens={0,1,t/2,t-2,t-1};
  for(int token:tokens){const int stride=t<=8?1:std::max(1,n/17);for(int row=0;row<n;row+=stride){double sum=0;for(int j=0;j<k;++j)sum+=double(x[std::size_t(token)*k+j])*w[std::size_t(row)*k+j];actual.push_back(bf16_to_f32(y[std::size_t(token)*n+row]));expected.push_back(sum);if(exact)bits.push_back(f32_to_bf16(float(sum)));}}
  int failures=verify_reduction(label,actual,expected,criterion)+dy.verify_guards(label)+statistics.verify_guards("DFlashLinearstatistics")+scratch.verify_guards("DFlashLinearworkspace");
  if(exact){std::vector<std::uint16_t>got;for(int token:tokens)for(int row=0;row<n;row+=(t<=8?1:std::max(1,n/17)))got.push_back(y[std::size_t(token)*n+row]);failures+=verify_exact("DFlash exact-source BF16 certification",got,bits);}
  return failures;
 }
 void issue(cudaStream_t stream=nullptr){ops::dflash2_linear(input,weight,workspace,output,stream);}
};
float timing(Fixture& f,bool optimized,cudaStream_t stream){
 cudaEvent_t a,b;cuda_check(cudaEventCreate(&a),"event");cuda_check(cudaEventCreate(&b),"event");
 auto call=[&]{if(optimized)f.issue(stream);else ops::detail::launch_bf16_cutlass_sm70(f.input,f.original,f.output,&f.workspace,stream);};
 call();cuda_synchronize(stream);cuda_check(cudaEventRecord(a,stream),"start");const int count=f.t<=8?8:2;for(int i=0;i<count;++i)call();cuda_check(cudaEventRecord(b,stream),"end");cuda_synchronize(stream);float ms;cuda_check(cudaEventElapsedTime(&ms,a,b),"time");cudaEventDestroy(a);cudaEventDestroy(b);return ms*1000/count;
}
int graph(Fixture& f,const char* label){
 cudaGraph_t graph;cudaGraphExec_t replay;cudaStream_t stream;cuda_check(cudaStreamCreate(&stream),"stream");
 f.issue(stream);cuda_synchronize(stream);
 cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal),"capture");f.issue(stream);cuda_check(cudaStreamEndCapture(stream,&graph),"captureend");cuda_check(cudaGraphInstantiate(&replay,graph,nullptr,nullptr,0),"instantiate");
 // Cross the old fixed-scale256 range boundary. Statistics are recomputed
 // inside the Graph and must observe these changed input words.
 for(std::size_t i=0;i<f.x.size();++i)f.x[i]=bf16_to_f32(f32_to_bf16(f.x[i]*(i/f.k%2?4096.F:0x1p-14F)));f.publish();cuda_synchronize();
 cuda_check(cudaGraphLaunch(replay,stream),"changedinput");cuda_synchronize(stream);int failures=f.compare(label);auto saved=from_device<std::uint16_t>(f.output.data,std::size_t(f.n)*f.t);
 f.issue(stream);cuda_synchronize(stream);failures+=verify_exact("DFlash changed-input Graph vs eager",from_device<std::uint16_t>(f.output.data,saved.size()),saved);
 cudaGraphExecDestroy(replay);cudaGraphDestroy(graph);cudaStreamDestroy(stream);return failures;
}
int run(int n,int k,int t){
 Fixture f(n,k,t);f.issue();cuda_synchronize();int failures=f.compare("DFlash BF16 original FP64 dot");
 const float old=timing(f,false,nullptr),fast=timing(f,true,nullptr);std::cout<<"DF2linear n="<<n<<" k="<<k<<" T="<<t<<" SIMT_us="<<old<<" directTC_us="<<fast<<" speedup="<<old/fast<<" workspace="<<f.scratch.bytes()<<"\n";
 if(t<=32)failures+=graph(f,"DFlash large changed-input Graph FP64");return failures;
}
int range(){
 Fixture f(256,2048,8);std::fill(f.w.begin(),f.w.end(),0.F);std::fill(f.x.begin(),f.x.end(),0.F);
 for(int r=0;r<f.n;++r){
  f.w[std::size_t(r)*f.k]=r%4==0?0.F:1.F;f.w[std::size_t(r)*f.k+1]=r%4==0?0.F:-1.F;
  f.w[std::size_t(r)*f.k+2]=std::ldexp(1.F,-35);f.w[std::size_t(r)*f.k+3]=std::ldexp(1.F,-10);
 }
 for(int t=0;t<8;++t){f.x[std::size_t(t)*f.k]=std::ldexp(1.F,t+8);f.x[std::size_t(t)*f.k+1]=std::ldexp(1.F,t+8);f.x[std::size_t(t)*f.k+2]=std::ldexp(1.F,20);f.x[std::size_t(t)*f.k+3]=t%2?1.F:-1.F;}
 f.publish_weights();f.publish();f.issue();cuda_synchronize();int failures=f.compare("DFlash range, subnormal and cancellation FP64",true);
 // A full finite BF16 span forces the conservative error certificate to repair
 // the dot from original words rather than lose tiny scaled operands.
 std::fill(f.x.begin(),f.x.end(),0.F);std::fill(f.w.begin(),f.w.end(),0.F);
 for(int r=0;r<f.n;++r){f.w[std::size_t(r)*f.k]=std::ldexp(1.F,-100);f.w[std::size_t(r)*f.k+1]=std::ldexp(1.F,100);}
 for(int t=0;t<8;++t){f.x[std::size_t(t)*f.k]=std::ldexp(1.F,100);f.x[std::size_t(t)*f.k+1]=std::ldexp(1.F,-100);}
 f.publish_weights();f.publish();f.issue();cuda_synchronize();return failures+f.compare("DFlash original BF16 wide exponent exact repair",true);
}
std::vector<float> bf16_file(const std::filesystem::path& p,std::size_t elements){
 std::ifstream f(p,std::ios::binary);if(!f)throw std::runtime_error("cannot open original operand fixture");std::vector<std::uint16_t>v(elements);f.read(reinterpret_cast<char*>(v.data()),v.size()*2);if(f.gcount()!=std::streamsize(v.size()*2))throw std::runtime_error("original operand fixture truncated");std::vector<float>out(elements);for(std::size_t i=0;i<elements;++i)out[i]=bf16_to_f32(v[i]);return out;
}
int real_weights(){
 const char* checkpoint=std::getenv("NINFER_DFLASH2_CHECKPOINT");const char* stage_path=std::getenv("NINFER_DFLASH2_STAGE_FIXTURES");if(!checkpoint || !stage_path)return 0;
 std::ifstream source(checkpoint,std::ios::binary);std::uint64_t length;source.read(reinterpret_cast<char*>(&length),8);std::string header(length,'\0');source.read(header.data(),header.size());const auto meta=nlohmann::json::parse(header);const std::filesystem::path stages(stage_path);int failures=0;
 struct Case{std::string name;int n,k,position,rank=0;};
 std::vector<Case>cases{{{"layers.0.attention_conv.kernel_projection.weight",512,2048,28},{"layers.0.self_attn.q_proj.weight",2048,2048,30},{"layers.0.self_attn.k_proj.weight",256,2048,32},{"layers.0.mlp.gate_proj.weight",6144,2048,45},{"layers.0.mlp.down_proj.weight",2048,6144,49},{"layers.3.mlp.down_proj.weight",2048,6144,121},{"layers.4.mlp.down_proj.weight",2048,6144,145},{"fc.weight",2048,10240,0}}};
 for(int rank=0;rank<4;++rank){cases.push_back({"fc.weight",512,10240,0,rank});for(int layer:{0,3,4})cases.push_back({"layers."+std::to_string(layer)+".mlp.down_proj.weight",512,6144,layer==0?49:layer==3?121:145,rank});}
 for(const auto& c:cases){
  Fixture f(c.n,c.k,8);auto v=meta.at(c.name);const auto begin=v.at("data_offsets")[0].get<std::uint64_t>();source.seekg(8+length+begin+std::uint64_t(c.rank)*c.n*c.k*2);std::vector<std::uint16_t>words(std::size_t(c.n)*c.k);source.read(reinterpret_cast<char*>(words.data()),words.size()*2);if(source.gcount()!=std::streamsize(words.size()*2))throw std::runtime_error("original checkpoint truncated");for(std::size_t i=0;i<words.size();++i)f.w[i]=bf16_to_f32(words[i]);
  f.x=bf16_file(stages/(std::to_string(c.position)+"-linear-input.bin"),std::size_t(c.k)*8);f.publish_weights();f.publish();f.issue();cuda_synchronize();failures+=f.compare(c.name.c_str());
  const float old=timing(f,false,nullptr),fast=timing(f,true,nullptr);std::cout<<"DF2real name="<<c.name<<" T8_SIMT_us="<<old<<" directTC_us="<<fast<<" speedup="<<old/fast<<'\n';
  failures+=graph(f,"DFlash original checkpoint changed-input Graph FP64");
 }
 return failures;
}
}
int column_partial(){
 Fixture f(2048,1536,8);GuardedDeviceBuffer partial(2048*8*8),gathered(4ULL*2048*8*8),output(2048*8*2);
 Tensor out(output.data(),DType::BF16,{2048,8});int failures=0;
 ops::dflash2_down_partial(f.input,f.weight,f.workspace,DeviceSpan{partial.data(),partial.bytes()},nullptr);
 for(int r=0;r<4;++r)cuda_check(cudaMemcpyAsync(static_cast<std::byte*>(gathered.data())+r*partial.bytes(),partial.data(),partial.bytes(),cudaMemcpyDeviceToDevice,nullptr),"BF16 partial copy");
 ops::dflash2_down_join(DeviceSpan{gathered.data(),gathered.bytes()},out,nullptr);cuda_synchronize();
 const auto y=from_device_bf16(out.data,out.numel());std::vector<double> expected(y.size());
 for(int t=0;t<8;++t)for(int row=0;row<2048;++row){double dot=0;for(int k=0;k<1536;++k)dot+=double(f.x[t*1536+k])*f.w[std::size_t(row)*1536+k];expected[t*2048+row]=4*dot;}
 failures+=verify_reduction("BF16 column partial complete FP64",y,expected,criterion);
 return failures+partial.verify_guards("BF16 partial")+gathered.verify_guards("BF16 joined partial")+output.verify_guards("BF16 final down");
}
int main(){try{if(cuda_unavailable())return 77;int failures=range()+column_partial();for(auto shape:{std::pair{2048,10240},std::pair{6144,2048},std::pair{2048,6144},std::pair{2048,2048},std::pair{256,2048},std::pair{512,2048}})failures+=run(shape.first,shape.second,8);for(auto shape:{std::pair{1536,2048},std::pair{512,6144},std::pair{512,10240}})failures+=run(shape.first,shape.second,8);for(int t:{1,3,7,16,32})failures+=run(256,2048,t);for(auto shape:{std::pair{2048,10240},std::pair{256,2048}})failures+=run(shape.first,shape.second,2048);failures+=real_weights();return failures!=0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
