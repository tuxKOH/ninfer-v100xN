#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/dflash2_state.h"
#include "ops/op_tester.h"
#include <bit>
#include <cmath>
#include <array>
#include <numeric>

using namespace ninfer;
using namespace ninfer::test;
namespace {
float bf(float x){return bf16_to_f32(f32_to_bf16(x));}
std::uint64_t key(float score,int id){auto bits=std::bit_cast<std::uint32_t>(score);return (std::uint64_t((bits&0x80000000U)?~bits:bits^0x80000000U)<<32)|~std::uint32_t(id);}
int feature_prefixes(){
 constexpr int width=10240;
 std::vector<std::uint16_t> input(64*width),expected;
 std::vector<int> positions(64,-1),lengths(8);
 for(int i=0;i<64*width;++i)input[i]=std::bit_cast<std::uint16_t>(_Float16((i%983-491)*.007F));
 auto device=to_device(input),pos=to_device(positions),len=to_device(lengths);
 std::array<ops::DFlash2FeatureLane,8> lanes;
 for(int i=0;i<8;++i){
  const int first=2044+i*101,count=i+1;
  lanes[i]={Tensor(static_cast<std::uint16_t*>(device.p)+i*8*width,DType::FP16,{2048,5,8}),
            Tensor(static_cast<int*>(pos.p)+8*i,DType::I32,{8}),
            Tensor(static_cast<int*>(len.p)+i,DType::I32,{1}),first,count};
  lengths[i]=first+count;
  for(int t=0;t<count;++t)positions[8*i+t]=first+t;
  for(int j=0;j<count*width;++j)
   expected.push_back(f32_to_bf16(float(std::bit_cast<_Float16>(input[i*8*width+j]))));
 }
 GuardedDeviceBuffer storage(expected.size()*2);
 Tensor output(storage.data(),DType::BF16,{width,36});
 ops::dflash2_pack_features(lanes,output,nullptr);
 cuda_synchronize();
 int failures=verify_exact("DF2 concatenated BF16 features",from_device<std::uint16_t>(output.data,expected.size()),expected);
 failures+=verify_exact("DF2 absolute positions and untouched tails",from_device<int>(pos.p,64),positions);
 failures+=verify_exact("DF2 next lengths",from_device<int>(len.p,8),lengths);
 return failures+storage.verify_guards("DF2 packed prefixes");
}
int convolution(int T){
 constexpr int H=2048,G=128;int failures=0;
 std::vector<float>x(H*T),dyn(512*T),base(H*4);fill_uniform(x,11,-2,2);fill_uniform(dyn,12,-.5,.5);fill_uniform(base,13,-.5,.5);round_to_bf16(x);round_to_bf16(dyn);round_to_bf16(base);
 auto dx=to_device_bf16(x),dd=to_device_bf16(dyn),db=to_device_bf16(base);GuardedDeviceBuffer out(H*T*2);
 Tensor tx(dx.p,DType::BF16,{H,T}),td(dd.p,DType::BF16,{512,T}),tb(db.p,DType::BF16,{H,2,2}),to(out.data(),DType::BF16,{H,T});
 for(int side=0;side<2;++side){
  std::vector<std::uint16_t>expected(H*T);
  for(int t=0;t<T;++t)for(int d=0;d<H;++d){
   double sum=0;
   for(int tap=0;tap<2;++tap)if(t%8>=tap){
    // Explicit represented coefficient and product boundaries, independently
    // accumulated inFP64 before each semantic BF16 storage boundary.
    double c=bf(float(double(base[d+tap*H+side*2*H])+dyn[t*512+side*256+tap*G+d/16]));
    double product=bf(float(c*x[(t-tap)*H+d]));sum=bf(float(sum+product));
   }
   expected[t*H+d]=f32_to_bf16(float(sum));
  }
  ops::dflash2_conv_bf16_stages(tx,td,tb,side,to,nullptr);cuda_synchronize();
  failures+=verify_exact("Qwen4 BF16 conv staged oracle",from_device<std::uint16_t>(to.data,H*T),expected);
 }
 return failures+out.verify_guards("Qwen4 conv");
}
int convolution_batch(){
 constexpr int H=2048,T=64;
 std::vector<float> x(H*T),dyn(512*T),base(H*4);
 fill_uniform(x,101,-2,2);fill_uniform(dyn,102,-.5,.5);fill_uniform(base,103,-.5,.5);
 auto dx=to_device_bf16(x),dd=to_device_bf16(dyn),db=to_device_bf16(base);
 auto actual=to_device_bf16(x),reference=to_device_bf16(x);
 Tensor tx(dx.p,DType::BF16,{H,T}),td(dd.p,DType::BF16,{512,T}),tb(db.p,DType::BF16,{H,2,2});
 Tensor a(actual.p,DType::BF16,{H,T}),b(reference.p,DType::BF16,{H,T});
 std::vector<double> values(4*H*T);
 for(std::size_t j=0;j<values.size();++j)values[j]=double(int(j%751)-375)/128;
 auto data=to_device(values);
 std::array<DeviceSpan,8> planes;
 for(int i=0;i<8;++i)planes[i]={static_cast<double*>(data.p)+i*4*8*H,4*8*H*sizeof(double)};
 ops::dflash2_conv_bf16_stages_add(tx,td,tb,a,nullptr);
 ops::dflash2_down_join_conv_batch(planes,td,tb,a,nullptr);
 for(int i=0;i<8;++i){
  auto out=b.slice(1,i*8,8),d=td.slice(1,i*8,8);
  ops::dflash2_conv_bf16_stages_add(tx.slice(1,i*8,8),d,tb,out,nullptr);
  ops::dflash2_down_join_conv_add(planes[i],d,tb,out,nullptr);
 }
 cuda_synchronize();
 return verify_exact("DF2 C8 independent convolution boundaries",from_device<std::uint16_t>(a.data,H*T),
                     from_device<std::uint16_t>(b.data,H*T));
}
int convolution_add(){
 constexpr int H=2048,T=8;int failures=0;
 std::vector<float>x(H*T),dyn(512*T),base(H*4),residual(H*T);
 fill_uniform(x,511,-2,2);fill_uniform(dyn,512,-.5,.5);fill_uniform(base,513,-.5,.5);fill_uniform(residual,514,-3,3);
 for(auto* values:{&x,&dyn,&base,&residual})round_to_bf16(*values);
 auto dx=to_device_bf16(x),dd=to_device_bf16(dyn),db=to_device_bf16(base);
 GuardedDeviceBuffer result(H*T*2);Tensor tx(dx.p,DType::BF16,{H,T}),td(dd.p,DType::BF16,{512,T}),tb(db.p,DType::BF16,{H,2,2}),out(result.data(),DType::BF16,{H,T});
 DeviceBuffer planes(4*H*T*sizeof(double));
 cudaStream_t stream;cudaStreamCreate(&stream);cudaGraph_t graph;cudaGraphExec_t exec;
 cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal);ops::dflash2_down_join_conv_add(DeviceSpan{planes.p,planes.bytes},td,tb,out,stream);cudaStreamEndCapture(stream,&graph);cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0);
 for(int changed=0;changed<2;++changed){
  if(changed){for(auto& value:x)value=-value;std::vector<std::uint16_t> words(x.size());for(std::size_t i=0;i<x.size();++i)words[i]=f32_to_bf16(x[i]);dx.copy_from_host(words.data(),words.size()*2);}
  std::vector<double> parts(4*H*T);
  for(int i=0;i<H*T;++i){
   parts[i]=0x1p40;parts[H*T+i]=x[i];parts[2*H*T+i]=-0x1p40;parts[3*H*T+i]=x[i]*0x1p-12;
  }
  std::vector<std::uint16_t> joined(H*T);
  for(int i=0;i<H*T;++i){
   double sum=0;
   for(int rank=0;rank<4;++rank) sum+=parts[rank*H*T+i];
   joined[i]=f32_to_bf16(float(sum));
  }
  dx.copy_from_host(joined.data(),joined.size()*2);
  std::vector<std::uint16_t> initial(H*T),expected(H*T);
  for(int t=0;t<T;++t)for(int d=0;d<H;++d){double sum=0;
   for(int tap=0;tap<2;++tap)if(t>=tap){
    const double c=bf(float(double(base[d+tap*H+2*H])+dyn[t*512+256+tap*128+d/16]));
    const double product=bf(float(c*bf16_to_f32(joined[(t-tap)*H+d])));sum=bf(float(sum+product));}
   initial[t*H+d]=f32_to_bf16(residual[t*H+d]);expected[t*H+d]=f32_to_bf16(float(sum+residual[t*H+d]));}
  planes.copy_from_host(parts.data(),parts.size()*sizeof(double));
  result.copy_from_host(initial.data(),initial.size()*2);cudaGraphLaunch(exec,stream);cuda_synchronize(stream);
  failures+=verify_exact("staged conv+residual independent exact boundaries",from_device<std::uint16_t>(out.data,H*T),expected);
  result.copy_from_host(initial.data(),initial.size()*2);ops::dflash2_conv_bf16_stages_add(tx,td,tb,out,stream);cuda_synchronize(stream);
  failures+=verify_exact("staged conv+residual changed Graph/eager",from_device<std::uint16_t>(out.data,H*T),expected);
 }
 failures+=result.verify_guards("conv residual");cudaGraphExecDestroy(exec);cudaGraphDestroy(graph);cudaStreamDestroy(stream);return failures;
}
int proposal_qk(){
 constexpr int nq=128*16*8,nk=128*2*8;
 std::vector<float> raw(nq+nk),weights(256);
 fill_uniform(raw,207,-3,3);fill_uniform(weights,208,-2,2);
 auto inputs=to_device_bf16(raw),scales=to_device_bf16(weights);
 DeviceBuffer ref((nq+nk)*2);
 Tensor q(inputs.p,DType::BF16,{128,16,8}),k(static_cast<std::uint16_t*>(inputs.p)+nq,DType::BF16,{128,2,8});
 Tensor rq(ref.p,DType::BF16,{128,16,8}),rk(static_cast<std::uint16_t*>(ref.p)+nq,DType::BF16,{128,2,8});
 Tensor qw(scales.p,DType::BF16,{128}),kw(static_cast<std::uint16_t*>(scales.p)+128,DType::BF16,{128});
 int failures=0;
 for(int start:{0,2045,1048568}){
  std::vector<int> positions(8);std::iota(positions.begin(),positions.end(),start);
  auto dp=to_device_i32(positions);Tensor pos(dp.p,DType::I32,{8});
  ops::rmsnorm(q,qw,1.e-6F,false,rq,nullptr);
  ops::rmsnorm(k,kw,1.e-6F,false,rk,nullptr);
  ops::rope(pos,128,1.e7F,rq,rk,nullptr);
  ops::dflash2_normalize_rotate(q,k,qw,kw,pos,nullptr);
  cuda_synchronize();
  failures+=verify_exact("DF2 in-place proposal Q/K",from_device<std::uint16_t>(inputs.p,nq+nk),
                        from_device<std::uint16_t>(ref.p,nq+nk));
 }
 return failures;
}
int proposal_batch(){
 constexpr int nq=2048*64,nk=256*64;
 std::vector<float> raw(nq+nk),weights(256);
 fill_uniform(raw,213,-3,3);fill_uniform(weights,214,-2,2);
 auto inputs=to_device_bf16(raw),scales=to_device_bf16(weights),reference=to_device_bf16(raw);
 auto* a=static_cast<std::uint16_t*>(inputs.p);
 auto* b=static_cast<std::uint16_t*>(reference.p);
 Tensor q(a,DType::BF16,{2048,64}),k(a+nq,DType::BF16,{256,64});
 Tensor qw(scales.p,DType::BF16,{128}),kw(static_cast<std::uint16_t*>(scales.p)+128,DType::BF16,{128});
 std::vector<int> positions(64);
 for(int i=0;i<8;++i)std::iota(positions.begin()+8*i,positions.begin()+8*i+8,i==7?1048568:i*2045);
 auto dp=to_device_i32(positions);
 std::array<Tensor,8> pos;
 for(int i=0;i<8;++i){
  pos[i]=Tensor(static_cast<int*>(dp.p)+8*i,DType::I32,{8});
  Tensor x(b+i*2048*8,DType::BF16,{128,16,8}),y(b+nq+i*256*8,DType::BF16,{128,2,8});
  ops::dflash2_normalize_rotate(x,y,qw,kw,pos[i],nullptr);
 }
 ops::dflash2_normalize_rotate_batch(q,k,qw,kw,pos,nullptr);
 cuda_synchronize();
 return verify_exact("DF2 independent proposal positions",from_device<std::uint16_t>(a,nq+nk),
                     from_device<std::uint16_t>(b,nq+nk));
}
int commit_context(int t){
 constexpr int plane=2048*256;
 std::vector<float> raw(10*256*t), weights(5*128);
 fill_uniform(raw,201,-3,3);fill_uniform(weights,202,-2,2);
 round_to_bf16(raw);round_to_bf16(weights);
 auto inputs=to_device_bf16(raw), scales=to_device_bf16(weights);
 std::vector<int> positions(t);
 auto dp=to_device_i32(positions);
 Tensor pos(dp.p,DType::I32,{t});
 std::array<Tensor,10> kv;
 std::array<Tensor,5> norms;
 std::array<CyclicKVCacheLayerView,5> rings;
 GuardedDeviceBuffer result(10*plane*2),expected(10*plane*2);
 DeviceBuffer scratch(256*t*2);
 Tensor normalized(scratch.p,DType::BF16,{128,2,t});
 auto ring=[](void* base,int i){
  auto* word=static_cast<std::uint16_t*>(base)+2*i*plane;
  return CyclicKVCacheLayerView{Tensor(word,DType::BF16,{128,2048,2}),
    Tensor(word+plane,DType::BF16,{128,2048,2}),2048,2048,2,128,1};
 };
 for(int i=0;i<10;++i)
  kv[i]=Tensor(static_cast<std::uint16_t*>(inputs.p)+i*256*t,DType::BF16,{256,t});
 for(int i=0;i<5;++i){
  norms[i]=Tensor(static_cast<std::uint16_t*>(scales.p)+128*i,DType::BF16,{128});
  rings[i]=ring(result.data(),i);
 }
 cudaStream_t stream;cudaStreamCreate(&stream);
 cudaGraph_t graph;cudaGraphExec_t exec;
 cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal);
 ops::dflash2_commit_context(kv,norms,pos,rings,stream);
 cudaStreamEndCapture(stream,&graph);cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0);
 int failures=0;
 for(int start:{0,2045,1048576-t}){
  std::iota(positions.begin(),positions.end(),start);
  dp.copy_from_host(positions.data(),t*sizeof(int));
  expected.fill(0xa5);result.fill(0xa5);
  for(int i=0;i<5;++i){
   ops::rmsnorm(kv[2*i].view({128,2,t}),norms[i],1.e-6F,false,normalized,stream);
   ops::rope(pos,128,1.e7F,normalized,stream);
   ops::dflash2_append_context(normalized,kv[2*i+1].view({128,2,t}),pos,t,ring(expected.data(),i),stream);
  }
  if(start)cudaGraphLaunch(exec,stream);
  else ops::dflash2_commit_context(kv,norms,pos,rings,stream);
  cuda_synchronize(stream);
  const auto words=from_device<std::uint16_t>(result.data(),10*plane);
  // Check all committed rows independently with represented BF16 inputs,
  // FP64 RMS and phase, and the explicit BF16 boundary before rotation.
  for(int layer=0;layer<5;++layer)for(int token=0;token<t;++token)for(int h=0;h<2;++h){
   const auto* x=raw.data()+((2*layer*t+token)*2+h)*128;
   const auto* w=weights.data()+layer*128;
   double sum=0;
   for(int d=0;d<128;++d)sum+=double(x[d])*x[d];
   const double inv=1./std::sqrt(sum/128.+1.e-6F);
   const int dst=2*layer*plane+(h*2048+positions[token]%2048)*128;
   for(int d=0;d<64;++d){
    const double lo=bf(float(x[d]*inv*w[d])),hi=bf(float(x[d+64]*inv*w[d+64]));
    const double angle=positions[token]*std::pow(1.e7,-double(d)/64.);
    const double c=std::cos(angle),s=std::sin(angle);
    const double bound=6.9e-3*std::hypot(lo,hi);
    if(!(std::abs(bf16_to_f32(words[dst+d])-(lo*c-hi*s))<=bound &&
         std::abs(bf16_to_f32(words[dst+d+64])-(hi*c+lo*s))<=bound)){
     if(!failures)std::cerr<<"DF2 FP64 key mismatch at position "<<positions[token]<<" pair "<<d<<"\n";
     ++failures;
    }
   }
  }
  failures+=verify_exact("DF2 five-layer committed K/V",words,
                         from_device<std::uint16_t>(expected.data(),10*plane));
 }
 cudaGraphExecDestroy(exec);cudaGraphDestroy(graph);cudaStreamDestroy(stream);
 return failures+result.verify_guards("DF2 committed rings");
}
int ring(){
 constexpr int D=128,H=2,W=2048,T=8;int failures=0;
 std::vector<std::uint16_t>k(D*H*T),v(k.size());for(int i=0;i<int(k.size());++i){k[i]=i;v[i]=i+99;}
 auto dk=to_device(k),dv=to_device(v);std::vector<int>positions(T);std::iota(positions.begin(),positions.end(),2045);auto dp=to_device_i32(positions);
 GuardedDeviceBuffer rk(D*W*H*2),rv(D*W*H*2);rk.fill(0xa5);rv.fill(0xb6);
 Tensor tk(dk.p,DType::BF16,{D,H,T}),tv(dv.p,DType::BF16,{D,H,T}),tp(dp.p,DType::I32,{T});
 CyclicKVCacheLayerView cache{Tensor(rk.data(),DType::BF16,{D,W,H}),Tensor(rv.data(),DType::BF16,{D,W,H}),W,W,H,D,1};
 std::vector<std::uint16_t>ek(D*W*H,0xa5a5),ev(D*W*H,0xb6b6);
 for(int t=0;t<5;++t)for(int h=0;h<H;++h)for(int d=0;d<D;++d){int dst=(h*W+positions[t]%W)*D+d,src=(t*H+h)*D+d;ek[dst]=k[src];ev[dst]=v[src];}
 ops::dflash2_append_context(tk,tv,tp,5,cache,nullptr);cuda_synchronize();
 failures+=verify_exact("Qwen4 cyclic K prefix wrap",from_device<std::uint16_t>(rk.data(),ek.size()),ek);
 failures+=verify_exact("Qwen4 cyclic V rejected tail",from_device<std::uint16_t>(rv.data(),ev.size()),ev);
 return failures+rk.verify_guards("Qwen4 ring K")+rv.verify_guards("Qwen4 ring V");
}
int selector(){
 constexpr int V=248320,R=256,K=7;int failures=0;
 std::vector<float>prev(std::size_t(V)*R,0),next(prev.size(),0),gate(K*R);
 // Sparse vocabulary rows ensure original-ID mapping; all256 ranks contribute.
 std::array<int,64>ids{};for(int i=0;i<64;++i)ids[i]=37+i*3001;
 for(int id:ids)for(int r=0;r<R;++r){prev[std::size_t(id)*R+r]=float((id+3*r)%17-8)/32;next[std::size_t(id)*R+r]=float((id*3+r)%19-9)/32;}
 prev[11*R]=1.F;
 for(int i=0;i<K*R;++i)gate[i]=float(i%13-6)/16;
 round_to_bf16(prev);round_to_bf16(next);round_to_bf16(gate);
 auto dp=to_device_bf16(prev),dn=to_device_bf16(next),dg=to_device_bf16(gate),da=to_device_i32({11});
 Tensor p(dp.p,DType::BF16,{R,V}),n(dn.p,DType::BF16,{R,V}),g(dg.p,DType::BF16,{R,K}),a(da.p,DType::I32,{1});
 for(int ranks:{1,2,4}){
  int width=ranks*16;std::vector<std::uint64_t>keys(width*K);std::vector<int>expected(K);int parent=11;std::vector<std::uint64_t>expected_keys;
  for(int t=0;t<K;++t){
   for(int j=0;j<width;++j)keys[t*width+j]=key(bf(float((j*7+t*3)%11-5)/8),ids[j]);
   std::vector<std::uint64_t>sorted(keys.begin()+t*width,keys.begin()+(t+1)*width);std::sort(sorted.begin(),sorted.end(),std::greater<>());sorted.resize(16);expected_keys.insert(expected_keys.end(),sorted.begin(),sorted.end());
   double best=-1.e300;int selected=V;
   for(auto packed:sorted){
    int id=~std::uint32_t(packed);auto ordered=std::uint32_t(packed>>32);float unary=std::bit_cast<float>((ordered&0x80000000U)?ordered^0x80000000U:~ordered);
    double edge=0;for(int r=0;r<R;++r)edge+=double(bf(prev[std::size_t(parent)*R+r]*gate[t*R+r]))*next[std::size_t(id)*R+r];
    double score=unary+bf(float(edge));if(score>best || (score==best && id<selected)){best=score;selected=id;}
   }
   parent=expected[t]=selected;
  }
  GuardedDeviceBuffer winner_storage(97*4);Tensor winners(winner_storage.data(),DType::I32,{97});
  auto dk=to_device(keys);GuardedDeviceBuffer merged(16*K*8),out(K*4);Tensor tk(dk.p,DType::I64,{width,K}),tm(merged.data(),DType::I64,{16,K}),to(out.data(),DType::I32,{K});
  cudaGraph_t graph;cudaGraphExec_t exec;cudaStream_t stream;cuda_check(cudaStreamCreate(&stream),"stream");
  cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal),"capture");ops::dflash2_select_candidates(tk,g,p,n,a,tm,winners,to,stream);cuda_check(cudaStreamEndCapture(stream,&graph),"endcapture");cuda_check(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"instantiate");
  cuda_check(cudaGraphLaunch(exec,stream),"replay");cuda_synchronize(stream);
  failures+=verify_exact("complete merged key order",from_device<std::uint64_t>(tm.data,16*K),expected_keys);
  failures+=verify_exact("Qwen4 selector original-ID FP64 staged oracle",from_device<int>(to.data,K),expected);
  std::vector<int> reference(97);
  for(int i=0;i<97;++i){
   const int t=(i+15)/16;
   const int predecessor=i?int(~std::uint32_t(expected_keys[i-1])):11;
   double maximum=-1.e300;int selected=V;
   for(int j=0;j<16;++j){
    const auto packed=expected_keys[16*t+j];
    const int id=~std::uint32_t(packed);
    const auto ordered=std::uint32_t(packed>>32);
    const float unary=std::bit_cast<float>((ordered&0x80000000U)?ordered^0x80000000U:~ordered);
    double edge=0;
    for(int r=0;r<R;++r)edge+=double(bf(prev[predecessor*R+r]*gate[t*R+r]))*next[id*R+r];
    const double score=unary+bf(float(edge));
    if(score>maximum || (score==maximum && id<selected)){maximum=score;selected=id;reference[i]=j;}
   }
  }
  failures+=verify_exact("all predecessor winners",from_device<int>(winners.data,97),reference);
  std::fill(gate.begin(),gate.end(),0);dg.copy_from_host(std::vector<std::uint16_t>(gate.size(),0).data(),gate.size()*2);std::fill(expected.begin(),expected.end(),0);
  for(int t=0;t<K;++t){auto begin=keys.begin()+t*width;expected[t]=~std::uint32_t(*std::max_element(begin,begin+width));}
  cuda_check(cudaGraphLaunch(exec,stream),"changedgate replay");cuda_synchronize(stream);failures+=verify_exact("Qwen4 selector changed-gate Graph",from_device<int>(to.data,K),expected);
  std::fill(keys.begin(),keys.end(),key(0.F,ids[0]));dk.copy_from_host(keys.data(),keys.size()*8);std::fill(expected.begin(),expected.end(),ids[0]);
  cuda_check(cudaGraphLaunch(exec,stream),"duplicate keys replay");cuda_synchronize(stream);
  failures+=verify_exact("duplicate candidate stable merged order",from_device<std::uint64_t>(tm.data,16*K),std::vector<std::uint64_t>(16*K,keys[0]));
  failures+=verify_exact("duplicate candidate original IDs",from_device<int>(to.data,K),expected);
  cudaEvent_t begin,end;cudaEventCreate(&begin);cudaEventCreate(&end);cudaEventRecord(begin,stream);
  for(int replay=0;replay<128;++replay)cudaGraphLaunch(exec,stream);
  cudaEventRecord(end,stream);cuda_synchronize(stream);float ms;cudaEventElapsedTime(&ms,begin,end);std::cout<<"selector width="<<width<<" us="<<ms*1000/128<<'\n';cudaEventDestroy(begin);cudaEventDestroy(end);
  failures+=winner_storage.verify_guards("selector transitions")+merged.verify_guards("selector keys")+out.verify_guards("selector IDs");
  cuda_check(cudaGraphExecDestroy(exec),"execdestroy");cuda_check(cudaGraphDestroy(graph),"graphdestroy");cuda_check(cudaStreamDestroy(stream),"streamdestroy");
  // Restore original gate for nextrank geometry.
  for(int i=0;i<K*R;++i)gate[i]=float(i%13-6)/16;auto word=std::vector<std::uint16_t>(gate.size());for(std::size_t i=0;i<word.size();++i)word[i]=f32_to_bf16(gate[i]);dg.copy_from_host(word.data(),word.size()*2);
 }
 return failures;
}
}
int main(){if(cuda_unavailable())return 77;int failures=feature_prefixes()+proposal_qk()+proposal_batch()+commit_context(1)+commit_context(7)+commit_context(8)+convolution(8)+convolution(64)+convolution_batch()+convolution_add()+ring()+selector();if(!failures)std::cout<<"PASS Qwen4 DFlash state, stagedconv,FP64selector,Graph andguards\n";return failures!=0;}
