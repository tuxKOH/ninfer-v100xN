#include "ninfer/ops/dflash2_state.h"
#include "ops/op_tester.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <bit>
using namespace ninfer;using namespace ninfer::test;
namespace {
constexpr ReductionCriterion criterion{1./256,1./256,2./256};
double decode(unsigned code){const unsigned e=(code>>3)&15,m=code&7;if(e==15 && m==7)return NAN;const double value=e?std::ldexp(1.+m/8.,int(e)-7):std::ldexp(double(m),-9);return code&128?-value:value;}
std::int64_t offset(int row,int col,int k){const int r=row%8,q=(row%32)/8,lane=(r%4)+q*4+(r/4)*16;return (((std::int64_t(row/32)*(k/128)+col/128)*8+col%128/16)*32+lane)*16+col%16;}
std::uint8_t quantize(double value){const bool negative=std::signbit(value);value=std::min(std::abs(value),448.);double best=INFINITY;unsigned selected=0;for(unsigned c=0;c<=126;++c){const double error=std::abs(value-decode(c));if(error<best || (error==best && !(c&1))){best=error;selected=c;}}return selected|(negative?128:0);}
struct Fixture{
 int n,k,t;std::vector<float>x;std::vector<std::uint8_t>q;std::vector<std::uint16_t>s;
 DeviceBuffer dx,dw;GuardedDeviceBuffer dy,statistics,scratch;WorkspaceArena workspace;Tensor input,output,stats;Weight original;ops::DFlash2LinearWeight prepared;
 Fixture(int rows,int cols,int tokens):n(rows),k(cols),t(tokens),x(std::size_t(k)*t),q(std::size_t(n)*k),s(n),dx(x.size()*2),dw(q.size()+n*2),dy(std::size_t(n)*t*2),statistics(n*3*4),scratch(std::max<std::size_t>(256,ops::dflash2_linear_workspace_bytes(n,k,t))),workspace(DeviceSpan{scratch.data(),scratch.bytes()}),input(dx.p,DType::BF16,{k,t}),output(dy.data(),DType::BF16,{n,t}),stats(statistics.data(),DType::FP32,{3,n}){
  fill_uniform(x,7107+n,-.2,.2);round_to_bf16(x);for(std::size_t i=0;i<q.size();++i){q[i]=std::uint8_t((i*31+i/k*7)%255);if((q[i]&127)==127)q[i]=0;}for(int i=0;i<n;++i)s[i]=f32_to_bf16(.0005F*(1+i%7));
  original.qtype=QType::FP8_E4M3FN_ROW_BF16S;original.qdata=original.payload=dw.p;original.scales=static_cast<std::byte*>(dw.p)+q.size();original.payload_bytes=dw.bytes;original.n=original.shape[0]=original.padded_shape[0]=n;original.k=original.shape[1]=original.padded_shape[1]=k;original.ndim=2;original.group=original.group_size=k;original.layout=QuantLayout::VoltaQpnPrepacked;original.scale_dtype=DType::BF16;original.scale_ne[0]=n;original.scale_nb[0]=2;for(int i=1;i<4;++i)original.scale_nb[i]=n*2;
  publish_weights();publish();
 }
 void publish(){std::vector<std::uint16_t>b(x.size());for(std::size_t i=0;i<b.size();++i)b[i]=f32_to_bf16(x[i]);dx.copy_from_host(b.data(),b.size()*2);}
 void publish_weights(){std::vector<std::byte>b(dw.bytes);for(int row=0;row<n;++row)for(int col=0;col<k;++col)b[offset(row,col,k)]=std::byte(q[std::size_t(row)*k+col]);std::memcpy(b.data()+q.size(),s.data(),n*2);dw.copy_from_host(b.data(),b.size());prepared=ops::dflash2_prepare_linear_weight(original,stats,nullptr);cuda_synchronize();}
 void issue(cudaStream_t stream=nullptr){ops::dflash2_linear(input,prepared,workspace,output,stream);}
 int compare(const char* label,bool exact=false){const auto y=from_device<std::uint16_t>(output.data,std::size_t(n)*t);std::vector<double>got,want;std::vector<std::uint16_t>expect,actual;int stride=t<=8?1:std::max(1,n/17);for(int token=0;token<t;++token)for(int row=0;row<n;row+=stride){double sum=0;for(int col=0;col<k;++col)sum+=double(x[std::size_t(token)*k+col])*decode(q[std::size_t(row)*k+col]);sum*=bf16_to_f32(s[row]);got.push_back(bf16_to_f32(y[std::size_t(token)*n+row]));want.push_back(sum);if(exact){expect.push_back(f32_to_bf16(float(sum)));actual.push_back(y[std::size_t(token)*n+row]);}}
  int failures=verify_reduction(label,got,want,criterion)+dy.verify_guards(label)+statistics.verify_guards(label)+scratch.verify_guards(label);if(exact)failures+=verify_exact("represented FP8 exact repair",actual,expect);return failures;
 }
};
int graph(Fixture& f){cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t replay;cuda_check(cudaStreamCreate(&stream),"stream");f.issue(stream);cuda_synchronize(stream);cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal),"capture");f.issue(stream);cuda_check(cudaStreamEndCapture(stream,&graph),"captureend");cuda_check(cudaGraphInstantiate(&replay,graph,nullptr,nullptr,0),"instantiate");for(std::size_t i=0;i<f.x.size();++i)f.x[i]=bf16_to_f32(f32_to_bf16(f.x[i]*(i/f.k%2?0x1p80F:0x1p-80F)));f.publish();cuda_synchronize();cuda_check(cudaGraphLaunch(replay,stream),"launch");cuda_synchronize(stream);int failures=f.compare("FP8 large changedinput Graph");const auto saved=from_device<std::uint16_t>(f.output.data,std::size_t(f.n)*f.t);f.issue(stream);cuda_synchronize(stream);failures+=verify_exact("FP8 Graph/eager changed input",from_device<std::uint16_t>(f.output.data,saved.size()),saved);cudaGraphExecDestroy(replay);cudaGraphDestroy(graph);cudaStreamDestroy(stream);return failures;}
int unaligned_input(){
 Fixture f(256,2048,8);
 DeviceBuffer storage(f.x.size()*2+2);
 f.input.data=static_cast<std::byte*>(storage.p)+2;
 if(cudaMemcpy(f.input.data,f.dx.p,f.x.size()*2,cudaMemcpyDeviceToDevice)!=cudaSuccess)return 1;
 f.issue();
 cuda_synchronize();
 return f.compare("unaligned BF16 input");
}
int run(int n,int k,int t){Fixture f(n,k,t);f.issue();cuda_synchronize();int failures=f.compare("represented FP8 naive FP64");cudaEvent_t a,b;cudaEventCreate(&a);cudaEventCreate(&b);cudaEventRecord(a);for(int i=0;i<8;++i)f.issue();cudaEventRecord(b);cuda_synchronize();float ms;cudaEventElapsedTime(&ms,a,b);std::cout<<"FP8linear N="<<n<<" K="<<k<<" T="<<t<<" us="<<ms*1000/8<<"\n";cudaEventDestroy(a);cudaEventDestroy(b);if(t<=32)failures+=graph(f);return failures;}
int ranges(){Fixture f(256,2048,8);std::fill(f.q.begin(),f.q.end(),0);std::fill(f.x.begin(),f.x.end(),0);for(int row=0;row<f.n;++row){f.q[std::size_t(row)*f.k]=row%14<7?row%7+1:128+(row%7+1);f.q[std::size_t(row)*f.k+1]=56;}for(int token=0;token<8;++token){f.x[std::size_t(token)*f.k]=std::ldexp(1.F,100);f.x[std::size_t(token)*f.k+1]=std::ldexp(1.F,-100);}f.publish_weights();f.publish();f.issue();cuda_synchronize();return f.compare("FP8 denormal and BF16 extremes exact repair",true);}
int lost_cancellation(){
 Fixture f(256,2048,8);std::fill(f.q.begin(),f.q.end(),0);std::fill(f.x.begin(),f.x.end(),0);
 for(int row=0;row<f.n;++row){
  f.s[row]=f32_to_bf16(1.F);f.q[std::size_t(row)*f.k]=56;
  f.q[std::size_t(row)*f.k+1]=184;f.q[std::size_t(row)*f.k+2]=56;
 }
 for(int token=0;token<8;++token){
  f.x[std::size_t(token)*f.k]=std::ldexp(1.F,100);
  f.x[std::size_t(token)*f.k+1]=std::ldexp(1.F,100);
  f.x[std::size_t(token)*f.k+2]=std::ldexp(token&1?-1.F:1.F,-100);
 }
 f.publish_weights();f.publish();f.issue();cuda_synchronize();
 return f.compare("FP8 sparse conversion repair after exact cancellation",true);
}
int decode_gate(){
 Fixture f(256,2048,1);std::fill(f.q.begin(),f.q.end(),0);std::fill(f.x.begin(),f.x.end(),0);f.x[0]=1;
 for(int row=0;row<256;++row){f.q[std::size_t(row)*f.k]=(row&127)==127?0:row;f.s[row]=f32_to_bf16(1.F);}
 f.publish_weights();f.publish();f.issue();cuda_synchronize();const auto output=from_device<std::uint16_t>(f.output.data,256);int failures=0;
 for(int row=0;row<256;++row){if((row&127)==127)continue;failures+=bf16_to_f32(output[row])!=float(decode(row));}
 std::cout<<"FP8 every finite code exact public projection mismatches="<<failures<<"\n";return failures;
}
int real(){const char* checkpoint=std::getenv("NINFER_DFLASH2_CHECKPOINT"),*fixtures=std::getenv("NINFER_DFLASH2_STAGE_FIXTURES");if(!checkpoint || !fixtures)return 0;std::ifstream source(checkpoint,std::ios::binary);std::uint64_t size;source.read(reinterpret_cast<char*>(&size),8);std::string header(size,'\0');source.read(header.data(),size);const auto meta=nlohmann::json::parse(header);int failures=0;struct Case{std::string name;int n,k,pos,shard=0;};for(auto c:{Case{"layers.0.self_attn.q_proj.weight",2048,2048,30},Case{"layers.0.self_attn.k_proj.weight",256,2048,32},Case{"layers.0.attention_conv.kernel_projection.weight",512,2048,28},Case{"layers.0.mlp.gate_proj.weight",1536,2048,45,1},Case{"layers.0.mlp.down_proj.weight",512,6144,49,1},Case{"layers.3.mlp.down_proj.weight",512,6144,121,2},Case{"layers.4.mlp.down_proj.weight",512,6144,145,3},Case{"fc.weight",512,10240,0,1}}){Fixture f(c.n,c.k,8);const auto begin=meta.at(c.name).at("data_offsets")[0].get<std::uint64_t>();std::vector<std::uint16_t>w(std::size_t(c.n)*c.k);source.seekg(8+size+begin+std::uint64_t(c.shard)*c.n*c.k*2);source.read(reinterpret_cast<char*>(w.data()),w.size()*2);for(int row=0;row<c.n;++row){double max=0;for(int col=0;col<c.k;++col)max=std::max(max,std::abs(double(bf16_to_f32(w[std::size_t(row)*c.k+col]))));f.s[row]=f32_to_bf16(float(max/448));const double scale=bf16_to_f32(f.s[row]);for(int col=0;col<c.k;++col)f.q[std::size_t(row)*c.k+col]=scale?quantize(bf16_to_f32(w[std::size_t(row)*c.k+col])/scale):0;}std::ifstream in(std::filesystem::path(fixtures)/(std::to_string(c.pos)+"-linear-input.bin"),std::ios::binary);std::vector<std::uint16_t>x(f.x.size());in.read(reinterpret_cast<char*>(x.data()),x.size()*2);if(in.gcount()!=std::streamsize(x.size()*2))throw std::runtime_error("retained input missing");for(std::size_t at=0;at<x.size();++at)f.x[at]=bf16_to_f32(x[at]);f.publish_weights();f.publish();f.issue();cuda_synchronize();failures+=f.compare(c.name.c_str());failures+=graph(f);}return failures;}
}
int qkv_gate(int tokens){
 Fixture q(2048,2048,tokens),key(256,2048,tokens),value(256,2048,tokens);key.x=value.x=q.x;key.publish();value.publish();
 q.issue();key.issue();value.issue();cuda_synchronize();const auto qref=from_device<std::uint16_t>(q.output.data,std::size_t(q.n)*tokens),kref=from_device<std::uint16_t>(key.output.data,std::size_t(key.n)*tokens),vref=from_device<std::uint16_t>(value.output.data,std::size_t(value.n)*tokens);
 auto fused=[&](cudaStream_t stream){ops::dflash2_qkv(q.input,q.prepared,key.prepared,value.prepared,q.workspace,q.output,key.output,value.output,stream);};fused(nullptr);cuda_synchronize();
 int failures=q.compare("fusedFP8 QKVO originalrepresented naiveFP64")+key.compare("fusedFP8 K")+value.compare("fusedFP8 V");failures+=verify_exact("fused Q bits",from_device<std::uint16_t>(q.output.data,qref.size()),qref)+verify_exact("fused K bits",from_device<std::uint16_t>(key.output.data,kref.size()),kref)+verify_exact("fused V bits",from_device<std::uint16_t>(value.output.data,vref.size()),vref);
 cudaEvent_t a,b;cudaEventCreate(&a);cudaEventCreate(&b);auto timing=[&](bool combined){cudaEventRecord(a);for(int i=0;i<16;++i){if(combined)fused(nullptr);else{q.issue();key.issue();value.issue();}}cudaEventRecord(b);cuda_synchronize();float ms;cudaEventElapsedTime(&ms,a,b);return ms*1000/16;};const float separate=timing(false),joined=timing(true);std::cout<<"QKV T="<<tokens<<" separate_us="<<separate<<" fused_us="<<joined<<" speedup="<<separate/joined<<"\n";cudaEventDestroy(a);cudaEventDestroy(b);
 cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t replay;cudaStreamCreate(&stream);fused(stream);cuda_synchronize(stream);cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal);fused(stream);cudaStreamEndCapture(stream,&graph);cudaGraphInstantiate(&replay,graph,nullptr,nullptr,0);for(auto& x:q.x)x=bf16_to_f32(f32_to_bf16(x*0x1p80F));q.publish();key.x=value.x=q.x;key.publish();value.publish();cuda_synchronize();cudaGraphLaunch(replay,stream);cuda_synchronize(stream);failures+=q.compare("fusedQKV changedGraph")+key.compare("fusedQKV changedK")+value.compare("fusedQKV changedV");const auto changed=from_device<std::uint16_t>(q.output.data,qref.size());fused(stream);cuda_synchronize(stream);failures+=verify_exact("fusedQKV changedGraph vs eager",from_device<std::uint16_t>(q.output.data,qref.size()),changed);cudaGraphExecDestroy(replay);cudaGraphDestroy(graph);cudaStreamDestroy(stream);return failures;
}
int gate_up_gate(int tokens){
 Fixture gate(1536,2048,tokens),up(1536,2048,tokens);up.x=gate.x;
 for(auto& q:up.q)q^=128;up.publish_weights();up.publish();
 gate.issue();up.issue();cuda_synchronize();
 const auto gr=from_device<std::uint16_t>(gate.output.data,std::size_t(gate.n)*tokens),ur=from_device<std::uint16_t>(up.output.data,std::size_t(up.n)*tokens);
 auto fused=[&](cudaStream_t stream){ops::dflash2_gate_up(gate.input,gate.prepared,up.prepared,gate.workspace,gate.output,up.output,stream);};
 fused(nullptr);cuda_synchronize();
 int failures=gate.compare("fused gate represented FP64")+up.compare("fused up represented FP64");
 failures+=verify_exact("fused gate words",from_device<std::uint16_t>(gate.output.data,gr.size()),gr)+verify_exact("fused up words",from_device<std::uint16_t>(up.output.data,ur.size()),ur);
 cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t replay;cudaStreamCreate(&stream);cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal);fused(stream);cudaStreamEndCapture(stream,&graph);cudaGraphInstantiate(&replay,graph,nullptr,nullptr,0);
 for(std::size_t i=0;i<gate.x.size();++i)gate.x[i]=bf16_to_f32(f32_to_bf16(gate.x[i]*(i/gate.k%2?0x1p80F:0x1p-80F)));
 gate.publish();up.x=gate.x;up.publish();cuda_synchronize();cudaGraphLaunch(replay,stream);cuda_synchronize(stream);
 failures+=gate.compare("fused gate changed-input Graph")+up.compare("fused up changed-input Graph");
 const auto cg=from_device<std::uint16_t>(gate.output.data,gr.size()),cu=from_device<std::uint16_t>(up.output.data,ur.size());
 gate.issue(stream);up.issue(stream);cuda_synchronize(stream);
 failures+=verify_exact("fused gate changed words",from_device<std::uint16_t>(gate.output.data,gr.size()),cg)+verify_exact("fused up changed words",from_device<std::uint16_t>(up.output.data,ur.size()),cu);
 cudaGraphExecDestroy(replay);cudaGraphDestroy(graph);cudaStreamDestroy(stream);return failures;
}
int context_kv_gate(int tokens){
 auto reference=[&](Fixture& f){
  for(int first=0;first<tokens;first+=8){
   const int count=std::min(tokens-first,8);
   auto output=f.output.slice(1,first,count);
   ops::dflash2_linear(f.input.slice(1,first,count),f.prepared,f.workspace,output,nullptr);
  }
 };
 std::array<std::unique_ptr<Fixture>,10> banks;
 std::array<ops::DFlash2LinearWeight,10> weights;std::array<Tensor,10> outputs;
 std::array<std::vector<std::uint16_t>,10> expected;
 for(int i=0;i<10;++i){
  banks[i]=std::make_unique<Fixture>(256,2048,tokens);auto& f=*banks[i];
  for(auto& q:f.q)q^=(i&1?128:0);
  for(auto& scale:f.s)scale=f32_to_bf16(bf16_to_f32(scale)*(i+1));
  f.publish_weights();reference(f);cuda_synchronize();
  expected[i]=from_device<std::uint16_t>(f.output.data,256*tokens);
  weights[i]=f.prepared;outputs[i]=f.output;
 }
 auto issue=[&](cudaStream_t stream){ops::dflash2_context_kv(banks[0]->input,weights,banks[0]->workspace,outputs,stream);};
 issue(nullptr);cuda_synchronize();int failures=0;
 for(int i=0;i<10;++i){failures+=banks[i]->compare("context K/V represented FP64");failures+=verify_exact("context K/V separate/fused words",from_device<std::uint16_t>(outputs[i].data,256*tokens),expected[i]);}
 cudaStream_t stream;cudaStreamCreate(&stream);cudaGraph_t graph;cudaGraphExec_t replay;
 cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal);issue(stream);cudaStreamEndCapture(stream,&graph);cudaGraphInstantiate(&replay,graph,nullptr,nullptr,0);
 for(int change=0;change<2;++change){
  for(int i=0;i<10;++i){auto& f=*banks[i];for(std::size_t j=0;j<f.x.size();++j)f.x[j]=change?0.F:bf16_to_f32(f32_to_bf16(f.x[j]*(j%2?0x1p80F:0x1p-80F)));f.publish();reference(f);cuda_synchronize();expected[i]=from_device<std::uint16_t>(f.output.data,256*tokens);}
  cudaGraphLaunch(replay,stream);cuda_synchronize(stream);
  for(int i=0;i<10;++i){failures+=banks[i]->compare("context K/V changed-input Graph FP64");failures+=verify_exact("context K/V changed Graph exact words",from_device<std::uint16_t>(outputs[i].data,256*tokens),expected[i]);}
 }
 cudaGraphExecDestroy(replay);cudaGraphDestroy(graph);cudaStreamDestroy(stream);return failures;
}
int down_batch_gate(){
 Fixture f(2048,1536,64);
 constexpr std::size_t bytes=2048*8*sizeof(double);
 GuardedDeviceBuffer packed(8*bytes),single(bytes);
 std::array<DeviceSpan,8> outputs;
 for(int i=0;i<8;++i)outputs[i]={static_cast<std::byte*>(packed.data())+(7-i)*bytes,bytes};
 int failures=0;
 for(int pass=0;pass<2;++pass){
  if(pass){
   for(std::size_t i=0;i<f.x.size();++i)f.x[i]*=(i/f.k%2?0x1p80F:0x1p-80F);
   f.publish();
  }
  ops::dflash2_down_batch(f.input,f.prepared,f.workspace,outputs,nullptr);
  cuda_synchronize();
  for(int i=0;i<8;++i){
   ops::dflash2_down_partial(f.input.slice(1,8*i,8),f.prepared,f.workspace,{single.data(),bytes},nullptr);
   cuda_synchronize();
   failures+=verify_exact("eight independent down partials",from_device<std::uint64_t>(outputs[i].data,bytes/8),
                          from_device<std::uint64_t>(single.data(),bytes/8));
  }
 }
 return failures+packed.verify_guards("packed partials")+single.verify_guards("single partials");
}
int down_columns_gate(int tokens){
 Fixture bank(2048,1536,tokens);
 GuardedDeviceBuffer partial(std::size_t(2048)*tokens*8),gathered(4ULL*2048*tokens*8),output(std::size_t(2048)*tokens*2);
 Tensor out(output.data(),DType::BF16,{2048,tokens});int failures=0;
 cudaStream_t stream;cudaStreamCreate(&stream);cudaGraph_t graph;cudaGraphExec_t replay;
 auto issue=[&]{
  for(int r=0;r<4;++r){ops::dflash2_down_partial(bank.input,bank.prepared,bank.workspace,DeviceSpan{partial.data(),partial.bytes()},stream);
   cuda_check(cudaMemcpyAsync(static_cast<std::byte*>(gathered.data())+r*partial.bytes(),partial.data(),partial.bytes(),cudaMemcpyDeviceToDevice,stream),"partial-plane copy");}
  ops::dflash2_down_join(DeviceSpan{gathered.data(),gathered.bytes()},out,stream);};
 cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal);issue();cudaStreamEndCapture(stream,&graph);cudaGraphInstantiate(&replay,graph,nullptr,nullptr,0);
 for(int changed=0;changed<2;++changed){
  if(changed){for(std::size_t at=0;at<bank.x.size();++at)bank.x[at]=bf16_to_f32(f32_to_bf16(bank.x[at]*(at/bank.k%2?0x1p80F:0x1p-80F)));bank.publish();cuda_synchronize();}
  cudaGraphLaunch(replay,stream);cuda_synchronize(stream);
  const auto words=from_device<std::uint16_t>(out.data,out.numel());std::vector<double> actual,expected;
  for(int t=0;t<tokens;++t)for(int row=0;row<bank.n;++row){double dot=0;for(int k=0;k<bank.k;++k)dot+=double(bank.x[t*bank.k+k])*decode(bank.q[std::size_t(row)*bank.k+k]);
   expected.push_back(4*dot*bf16_to_f32(bank.s[row]));actual.push_back(bf16_to_f32(words[t*bank.n+row]));}
  failures+=verify_reduction("column down complete FP64 formula",actual,expected,criterion);
  issue();cuda_synchronize(stream);failures+=verify_exact("column down changed Graph",from_device<std::uint16_t>(out.data,out.numel()),words);
 }
 // Distinct ordered partials expose an accidental BF16 boundary, plane
 // stride mismatch or rank reordering independently of the projection.
 std::vector<double> planes(4*out.numel());std::vector<std::uint16_t> expected(out.numel());
 for(int at=0;at<out.numel();++at){
  planes[at]=0x1p54;planes[out.numel()+at]=-0x1p54;
  planes[2*out.numel()+at]=std::ldexp(double((at%31)-15),-10);
  planes[3*out.numel()+at]=std::ldexp(double((at%7)-3),-19);
  double sum=0;for(int r=0;r<4;++r)sum+=planes[r*out.numel()+at];expected[at]=f32_to_bf16(float(sum));
 }
 gathered.copy_from_host(planes.data(),planes.size()*8);ops::dflash2_down_join(DeviceSpan{gathered.data(),gathered.bytes()},out,stream);cuda_synchronize(stream);
 failures+=verify_exact("ordered FP64 shard join after cancellation",from_device<std::uint16_t>(out.data,out.numel()),expected);
 failures+=partial.verify_guards("column partial")+gathered.verify_guards("column gathered")+output.verify_guards("column output");
 cudaGraphExecDestroy(replay);cudaGraphDestroy(graph);cudaStreamDestroy(stream);return failures;
}
int real_column_down(){
 const char* checkpoint=std::getenv("NINFER_DFLASH2_CHECKPOINT"),*fixtures=std::getenv("NINFER_DFLASH2_STAGE_FIXTURES");if(!checkpoint || !fixtures)return 0;
 std::ifstream source(checkpoint,std::ios::binary);std::uint64_t size;source.read(reinterpret_cast<char*>(&size),8);std::string header(size,'\0');source.read(header.data(),size);const auto meta=nlohmann::json::parse(header);
 constexpr int N=2048,K=6144,T=8;const std::string name="layers.0.mlp.down_proj.weight";
 const auto begin=meta.at(name).at("data_offsets")[0].get<std::uint64_t>();std::vector<std::uint16_t> original(N*K);source.seekg(8+size+begin);source.read(reinterpret_cast<char*>(original.data()),original.size()*2);
 std::ifstream input(std::filesystem::path(fixtures)/"49-linear-input.bin",std::ios::binary);std::vector<std::uint16_t>x(K*T);input.read(reinterpret_cast<char*>(x.data()),x.size()*2);if(input.gcount()!=std::streamsize(x.size()*2))throw std::runtime_error("column down real fixture missing");
 std::vector<std::uint8_t>codes(N*K);std::vector<std::uint16_t>scales(N);
 for(int row=0;row<N;++row){double maximum=0;for(int k=0;k<K;++k)maximum=std::max(maximum,std::abs(double(bf16_to_f32(original[std::size_t(row)*K+k]))));scales[row]=f32_to_bf16(float(maximum/448));const double scale=bf16_to_f32(scales[row]);for(int k=0;k<K;++k)codes[std::size_t(row)*K+k]=scale?quantize(bf16_to_f32(original[std::size_t(row)*K+k])/scale):0;}
 GuardedDeviceBuffer gathered(4ULL*N*T*8),partial(N*T*8),output(N*T*2);Tensor out(output.data(),DType::BF16,{N,T});
 for(int rank=0;rank<4;++rank){Fixture f(N,K/4,T);f.s=scales;
  for(int row=0;row<N;++row)std::copy_n(codes.begin()+std::size_t(row)*K+rank*K/4,K/4,f.q.begin()+std::size_t(row)*(K/4));
  for(int t=0;t<T;++t)for(int k=0;k<K/4;++k)f.x[t*(K/4)+k]=bf16_to_f32(x[t*K+rank*K/4+k]);
  f.publish_weights();f.publish();ops::dflash2_down_partial(f.input,f.prepared,f.workspace,DeviceSpan{partial.data(),partial.bytes()},nullptr);
  cuda_check(cudaMemcpyAsync(static_cast<std::byte*>(gathered.data())+rank*partial.bytes(),partial.data(),partial.bytes(),cudaMemcpyDeviceToDevice,nullptr),"real column partial gather");cuda_synchronize();
 }
 ops::dflash2_down_join(DeviceSpan{gathered.data(),gathered.bytes()},out,nullptr);cuda_synchronize();
 auto actual=from_device_bf16(out.data,out.numel());std::vector<double>expected(N*T);
 for(int t=0;t<T;++t)for(int row=0;row<N;++row){double dot=0;for(int k=0;k<K;++k)dot+=double(bf16_to_f32(x[t*K+k]))*decode(codes[std::size_t(row)*K+k]);expected[t*N+row]=dot*bf16_to_f32(scales[row]);}
 return verify_reduction("real complete four-column down represented FP64",actual,expected,criterion)+gathered.verify_guards("real column gathered")+partial.verify_guards("real column partial")+output.verify_guards("real column output");
}
int main(){try{if(cuda_unavailable())return 77;int failures=down_batch_gate()+unaligned_input()+decode_gate()+ranges()+lost_cancellation();for(int t:{1,7,8,16,33,64,128})failures+=qkv_gate(t);for(int t:{1,7,8,33,64})failures+=gate_up_gate(t);for(int n:{256,512,2048})for(int t:{1,3,7,8,16,32,33,64})failures+=run(n,2048,t);for(auto shape:{std::pair{256,2048},std::pair{512,2048},std::pair{2048,2048},std::pair{1536,2048},std::pair{512,6144},std::pair{512,10240}})failures+=run(shape.first,shape.second,8);for(int t:{128,2048})failures+=run(256,2048,t);for(int t:{37,64})failures+=context_kv_gate(t);for(int t:{1,7,8}){failures+=down_columns_gate(t);failures+=context_kv_gate(t);}failures+=real()+real_column_down();return failures!=0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
