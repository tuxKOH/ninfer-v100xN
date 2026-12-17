#include "ninfer/ops/sparse_moe.h"
#include "ops/op_tester.h"
#include "ops/a16_host.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
namespace {
constexpr int experts=256;
constexpr int wide_prefill_tokens=8192;
struct Bank {
    std::vector<std::uint8_t> code, scale;
    std::vector<float> multiplier;
    bool dense=false;
};
double e2m1(unsigned code){constexpr std::array<double,8> values{0,.5,1,1.5,2,3,4,6};return (code&8?-1:1)*values[code&7];}
double e4m3(unsigned code){const int exponent=(code>>3)&15,fraction=code&7;return exponent==0?std::ldexp(static_cast<double>(fraction),-9):std::ldexp(1.0+fraction/8.0,exponent-7);}
Bank make_bank(int n,int k,int parents,std::mt19937& random,bool dense){Bank b; b.dense=dense; if(dense){b.code.resize(static_cast<std::size_t>(experts)*n*k*2); b.scale.resize(1);b.multiplier.resize(1);for(std::size_t i=0;i<b.code.size();i+=2){const float x=(int(random()%513)-256)*.00003125F;const auto bits=f32_to_bf16(x);b.code[i]=bits&255;b.code[i+1]=bits>>8;}return b;}b.code.resize(static_cast<std::size_t>(experts)*n*k/2);b.scale.resize(static_cast<std::size_t>(experts)*n*k/16);b.multiplier.resize(experts*parents);for(auto& x:b.code)x=random()&255;for(auto& x:b.scale)x=static_cast<unsigned char>(0x28+random()%16);for(auto& x:b.multiplier)x=.003F+float(random()%32)*.000125F;return b;}
// Test-side scalar placement is independent of the device address helper.
std::vector<std::uint8_t> packed(const std::vector<std::uint8_t>& original,int rows,int columns,int banks,int word_bytes){
 std::vector<std::uint8_t> out(original.size());
 for(int bank=0;bank<banks;++bank)for(int tile=0;tile<rows/32;++tile)
  for(int group=0;group<columns/16;++group)for(int lane=0;lane<32;++lane){
   const int row=tile*32+((lane/4)%4)*8+(lane%4)+(lane/16)*4;
   const auto from=((static_cast<std::size_t>(bank)*rows+row)*(columns/16)+group)*word_bytes;
   const auto to=((((static_cast<std::size_t>(bank)*(rows/32)+tile)*(columns/16)+group)*32)+lane)*word_bytes;
   std::copy_n(original.begin()+from,word_bytes,out.begin()+to);
  }
 return out;
}

// Start at logical parent rows. This tests the rank-local bytes without
// depending on either the production CUDA address or the offline packer.
std::vector<std::uint8_t> pack_w13(const std::vector<std::uint8_t>& source,int width,int word_bytes){
    constexpr int groups=128;
    std::vector<std::uint8_t> output(source.size());
    for(int expert=0;expert<experts;++expert)
        for(int parent=0;parent<2;++parent)
            for(int row=0;row<width;++row)
                for(int group=0;group<groups;++group){
                    const auto from=((static_cast<std::size_t>(expert)*2+parent)*width+row)*groups+group;
                    const int lane=(row%4)+4*(parent*2+(group/16)%2)+16*((row%8)/4);
                    const auto record=(static_cast<std::size_t>(expert)*(width/8)+row/8)*4+group/32;
                    const int part=group%16;
                    const auto to=word_bytes==8
                        ? ((record*8+part/2)*32+lane)*2+part%2
                        : (record*32+lane)*16+part;
                    std::copy_n(source.begin()+from*word_bytes,word_bytes,output.begin()+to*word_bytes);
                }
    return output;
}
double dot(const Bank& b,int expert,int row,int n,int k,int parent,int parents,const double* input){double result=0;const auto base=(static_cast<std::size_t>(expert)*n+row);for(int i=0;i<k;++i){double weight;if(b.dense){const auto index=(base*k+i)*2;weight=bf16_to_f32(std::uint16_t(b.code[index])|(std::uint16_t(b.code[index+1])<<8));}else{const unsigned code=(b.code[base*(k/2)+i/2]>>(4*(i%2)))&15;weight=e2m1(code)*e4m3(b.scale[base*(k/16)+i/16])*b.multiplier[expert*parents+parent];}result+=input[i]*weight;}return result;}
std::vector<double> oracle(const std::vector<float>& x,const std::vector<float>& router,const std::vector<float>& shared_gate,const Bank& gateup,const Bank& down,const std::vector<float>& shared_gu,const std::vector<float>& shared_down,int tokens,int width){
 std::vector<double> result(tokens*2048);
 for(int t=0;t<tokens;++t){std::vector<double> input(x.begin()+t*2048,x.begin()+(t+1)*2048);std::array<double,256> scores{};std::array<int,256> ids;std::iota(ids.begin(),ids.end(),0);
  for(int e=0;e<256;++e)for(int k=0;k<2048;++k)scores[e]+=input[k]*router[e*2048+k];
  std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return scores[a]>scores[b];});double denominator=0;for(int r=0;r<8;++r)denominator+=std::exp(scores[ids[r]]-scores[ids[0]]);
  for(int r=0;r<8;++r){int e=ids[r];std::vector<double> hidden(width);for(int row=0;row<width;++row){double gate=dot(gateup,e,row,2*width,2048,0,2,input.data()),up=dot(gateup,e,row+width,2*width,2048,1,2,input.data());hidden[row]=gate/(1+std::exp(-gate))*up;}
   const double alpha=std::exp(scores[ids[r]]-scores[ids[0]])/denominator;for(int row=0;row<2048;++row)result[t*2048+row]+=alpha*dot(down,e,row,2048,width,0,1,hidden.data());}
  {std::vector<double> hidden(width);double score=0;for(int k=0;k<2048;++k)score+=input[k]*shared_gate[k];const double alpha=1/(1+std::exp(-score));for(int row=0;row<width;++row){double gate=0,up=0;for(int k=0;k<2048;++k){gate+=input[k]*shared_gu[row*2048+k];up+=input[k]*shared_gu[(row+width)*2048+k];}hidden[row]=gate/(1+std::exp(-gate))*up;}for(int row=0;row<2048;++row){double value=0;for(int k=0;k<width;++k)value+=hidden[k]*shared_down[row*width+k];result[t*2048+row]+=alpha*value;}}
 }
 return result;
}

int run_case(int tokens,int width,bool ties,bool dense=false,bool fp16_compute=false,bool fp16=false,
             bool packed_w13=false,bool offline_controls=false) try {
 const auto activation=fp16?DType::FP16:DType::BF16;
 std::mt19937 random(721);auto gu=make_bank(2*width,2048,2,random,dense),down=make_bank(2048,width,1,random,dense);
 std::vector<float> x(2048*tokens),router(2048*256),shared_gate(2048),shared_gu(2048*2*width),shared_down(width*2048);
 fill_uniform(x,722,-1,1);fill_uniform(router,723,-.02F,.02F);fill_uniform(shared_gate,724,-.02F,.02F);fill_uniform(shared_gu,725,-.01F,.01F);fill_uniform(shared_down,726,-.02F,.02F);if(ties)std::fill(router.begin(),router.end(),0);
 for(auto*p:{&x,&router,&shared_gate,&shared_gu,&shared_down})round_to_bf16(*p);
 round_to_a16(x,fp16);
 auto dx=to_device_a16(x,fp16),dr=to_device_bf16(router),dsg=to_device_bf16(shared_gate),dgu=to_device(dense?gu.code:packed(gu.code,width,2048,experts*2,8)),dgs=to_device(dense?gu.scale:packed(gu.scale,width,2048,experts*2,1)),dgm=to_device(gu.multiplier),dd=to_device(dense?down.code:packed(down.code,2048,width,experts,8)),dds=to_device(dense?down.scale:packed(down.scale,2048,width,experts,1)),ddm=to_device(down.multiplier),dshared=to_device_bf16(shared_gu),dshared_down=to_device_bf16(shared_down);
 std::vector<float> input_scales(2*experts,1.F);auto dis=to_device(input_scales);
 ops::Nvfp4SparseMoeWeights w;
 w.router=Tensor(dr.p,DType::BF16,{2048,256});w.shared_gate=Tensor(dsg.p,DType::BF16,{2048});w.gate_up_codes=Tensor(dgu.p,DType::U8,{8,32,128,experts*2*(width/32)});w.gate_up_scales=Tensor(dgs.p,DType::FP8_E4M3FN,{32,128,2*(width/32),experts});w.gate_up_multipliers=Tensor(dgm.p,DType::FP32,{2,experts});w.gate_up_input_scales=Tensor(dis.p,DType::FP32,{2,experts});w.down_codes=Tensor(dd.p,DType::U8,{8,32,width/16,experts*64});w.down_scales=Tensor(dds.p,DType::FP8_E4M3FN,{32,width/16,64,experts});w.down_multipliers=Tensor(ddm.p,DType::FP32,{experts});w.down_input_scales=Tensor(dis.p,DType::FP32,{experts});w.shared_gate_projection=Tensor(dshared.p,DType::BF16,{2048,width});w.shared_up_projection=Tensor(static_cast<std::byte*>(dshared.p)+2048*width*2,DType::BF16,{2048,width});w.shared_down=Tensor(dshared_down.p,DType::BF16,{width,2048});w.intermediate=width;
 GuardedDeviceBuffer bound_storage(2048*256*sizeof(float));
 w.down_l2_bounds=Tensor(bound_storage.data(),DType::FP32,{2048,256});
 const auto qpn=w;
 DeviceBuffer k32_codes,k32_scales;
 const bool packed_draft=dense && fp16_compute && fp16 && (width==128 || width==256) && tokens==1;
 ops::Bf16SparseMoeWeights bf;
 DeviceBuffer packed_draft_down;
 if(dense){
    bf.router=w.router;bf.shared_gate=w.shared_gate;
    bf.gate_up=Tensor(dgu.p,DType::BF16,{2048,2*width,experts});
    bf.down=Tensor(dd.p,DType::BF16,{width,2048,experts});
    bf.shared_gate_projection=w.shared_gate_projection;bf.shared_up_projection=w.shared_up_projection;
    bf.shared_down=w.shared_down;bf.intermediate=width;
 }
 auto draft=bf;
 if(packed_draft){
    std::vector<std::uint16_t> words(down.code.size()/2);
    for(std::size_t k=0;k<words.size();++k){
        const auto raw=std::uint16_t(down.code[2*k])|(std::uint16_t(down.code[2*k+1])<<8);
        const auto at=k/8*8+(k%4)*2+(k/4)%2;
        words[at]=a16_bits(bf16_to_f32(raw),true);
    }
    packed_draft_down=to_device(words);
    draft.down=Tensor(packed_draft_down.p,DType::FP16,{width,2048,experts});
    draft.down_layout=ops::DraftMoeDownLayout::VoltaFp16K4Pairs;
 }
 if(packed_w13){
    k32_codes=to_device(pack_w13(gu.code,width,8));
    k32_scales=to_device(pack_w13(gu.scale,width,1));
    w.gate_up_layout=ops::Nvfp4GateUpLayout::VoltaN8K32;
    w.gate_up_codes=Tensor(k32_codes.p,DType::U8,{16,32,8,experts*(width/8)*4});
    w.gate_up_scales=Tensor(k32_scales.p,DType::FP8_E4M3FN,{16,32,4*(width/8),experts});
 }
 DeviceBuffer control_weights;
 if(offline_controls){
    const int tiles=33+2*(width/8);
    std::vector<std::uint16_t> words(tiles*128*8*16,0);
    constexpr int permutation[16]{0,4,1,5,2,6,3,7,8,12,9,13,10,14,11,15};
    for(int logical=0;logical<264+2*width;++logical){
       if(logical>=257 && logical<264)continue;
       const float* source=logical<256?router.data()+logical*2048:
           logical==256?shared_gate.data():shared_gu.data()+(logical-264)*2048;
       for(int group=0;group<128;++group)for(int k=0;k<16;++k){
           const auto at=((logical/8*128+group)*8+logical%8)*16+k;
           words[at]=a16_bits(source[group*16+permutation[k]]*256.F,true);
       }
    }
    control_weights=to_device(words);
    const auto bind=[&](auto& weights){
       weights.control_instruction=Tensor(control_weights.p,DType::FP16,{16,8,128,tiles});
       weights.router={};weights.shared_gate={};weights.shared_gate_projection={};weights.shared_up_projection={};
    };
    bind(w);bind(bf);bind(draft);
 }
 if(!dense)ops::nvfp4_moe_down_l2_bounds(w.down_codes,w.down_scales,w.down_multipliers,w.down_l2_bounds,nullptr);
 GuardedDeviceBuffer output(tokens*2048*2);auto bytes=ops::sparse_moe_nvfp4_workspace_bytes(tokens,width,fp16_compute);GuardedDeviceBuffer scratch(bytes);WorkspaceArena workspace(DeviceSpan{scratch.data(),bytes});Tensor tx(dx.p,activation,{2048,tokens}),to(output.data(),activation,{2048,tokens});cuda_synchronize();
 const bool persistent_router=!dense && fp16_compute &&
     ((fp16 && width==128 && (tokens==4 || tokens==5)) ||
      (fp16 && width==128 && tokens>=7 && tokens<=8) ||
      (packed_w13 && width==256 && tokens<=6));
 DeviceBuffer router_counter;
 Tensor counter;
 if(persistent_router){
    router_counter=DeviceBuffer(sizeof(unsigned));
    router_counter.fill(0);
    counter=Tensor(router_counter.p,DType::I32,{1});
    cuda_synchronize();
 }
 const bool use_control_image=packed_w13 && width==128 && persistent_router && (tokens==4 || tokens==5);
 DeviceBuffer packed_control_input;
 Tensor control_image;
 const auto update_control_image=[&] {
    std::vector<std::uint16_t> words(x.size());
    for(std::size_t at=0;at<x.size();++at){
       const auto packed_at=at/8*8+(at%4)*2+(at/4)%2;
       words[packed_at]=a16_bits(x[at]*256.F,true);
    }
    packed_control_input.copy_from_host(words.data(),words.size()*sizeof(words[0]));
 };
 if(use_control_image){
    packed_control_input=DeviceBuffer(x.size()*sizeof(std::uint16_t));
    control_image=Tensor(packed_control_input.p,DType::FP16,{2048,tokens});
    update_control_image();
    cuda_synchronize();
 }
 cudaStream_t stream;cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"NVFP4 MoE stream");
 const auto issue=[&](const auto& weights){
    if(persistent_router)ops::sparse_moe(tx,weights,to,workspace,stream,fp16_compute,counter);
    else ops::sparse_moe(tx,weights,to,workspace,stream,fp16_compute);
 };
 cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"NVFP4 MoE capture");
 if(dense)issue(draft);
 else if(use_control_image)ops::sparse_moe(tx,w,to,workspace,stream,fp16_compute,counter,control_image);
 else issue(w);
 cudaGraph_t graph;cudaGraphExec_t executable;cuda_check(cudaStreamEndCapture(stream,&graph),"NVFP4 MoE capture end");cuda_check(cudaGraphInstantiate(&executable,graph,0),"NVFP4 MoE instantiate");
 int failures=0;
 if(!dense){
  const auto bounds=from_device<float>(bound_storage.data(),2048*256);
  for(int expert:{0,63,255})for(int row:{0,317,2047}){
   double norm2=0;
   for(int k=0;k<width;++k){
    const auto index=static_cast<std::size_t>(expert)*2048+row;
    const unsigned code=(down.code[index*(width/2)+k/2]>>(4*(k%2)))&15;
    const double value=e2m1(code)*e4m3(down.scale[index*(width/16)+k/16])*down.multiplier[expert];
    norm2+=value*value;
   }
   const double expected=std::sqrt(norm2),actual=bounds[expert*2048+row];
   if(!(actual>=expected && actual<=expected*(1.+1e-5)+std::numeric_limits<float>::denorm_min())){
    std::cerr<<"NVFP4 immutable down bound fails independent FP64 norm\n";++failures;
   }
  }
 }
 for(int replay=0;replay<2;++replay){
 if(replay){
    for(auto& value:x)value=-value;
    std::vector<std::uint16_t> bits(x.size());
    for(std::size_t i=0;i<bits.size();++i)bits[i]=a16_bits(x[i],fp16);
    dx.copy_from_host(bits.data(),bits.size()*sizeof(bits[0]));
    if(use_control_image)update_control_image();
    cuda_synchronize();
 }
 if(tokens==wide_prefill_tokens){
    cuda_check(cudaMemsetAsync(to.data,0xff,to.bytes(),stream),"NVFP4 MoE poison output");
 }
 cuda_check(cudaGraphLaunch(executable,stream),"NVFP4 MoE replay");
 cuda_synchronize(stream);
 auto actual=from_device_a16(to.data,x.size(),fp16);
 if(tokens==wide_prefill_tokens && !std::all_of(actual.begin(),actual.end(),[](double value){return std::isfinite(value);})){
    std::cerr<<"NVFP4 wide MoE did not write a finite value to every output row\n";
    ++failures;
 }
 if(packed_draft){
    const auto observed=from_device<std::uint16_t>(to.data,x.size());
    issue(bf);
    cuda_synchronize(stream);
    failures+=verify_exact("draft W2 instruction image and BF16-to-FP16 path",
                          observed,from_device<std::uint16_t>(to.data,x.size()));
 }
 if(width==256 && fp16_compute && tokens<=6){
    const auto observed=from_device<std::uint16_t>(to.data,x.size());
    if(dense)issue(draft);
    else issue(w);
    cuda_synchronize(stream);
    failures+=verify_exact("short I256 MoE Graph and eager output",
                          observed,from_device<std::uint16_t>(to.data,x.size()));
 }
 if(packed_w13 || persistent_router){
    const auto observed=from_device<std::uint16_t>(to.data,x.size());
    if(persistent_router){
       if(from_device<unsigned>(counter.data,1)[0]!=0)++failures;
       ops::sparse_moe(tx,w,to,workspace,stream,fp16_compute);
       cuda_synchronize(stream);
       failures+=verify_exact("persistent and per-call short MoE control counters",
                              observed,from_device<std::uint16_t>(to.data,x.size()));
    }
    if(packed_w13){
       issue(qpn);
       cuda_synchronize(stream);
       failures+=verify_exact("K32 and QPN W13 output words",
                              observed,from_device<std::uint16_t>(to.data,x.size()));
    }
 }
 if(fp16_compute && tokens>=7 && tokens<=8){
    const auto observed=from_device<std::uint16_t>(to.data,x.size());
    if(dense)issue(draft);
    else issue(w);
    cuda_synchronize(stream);
    failures+=verify_exact("T7/T8 MoE Graph and eager output",
                          observed,from_device<std::uint16_t>(to.data,x.size()));
 }
 std::vector<float> oracle_input=x;
 int oracle_tokens=tokens;
 if(tokens>128){
  oracle_input.clear();std::vector<double> sampled;
  // Check all 2048 output rows at these tokens, including both sides of the
  // split between output rows 1023 and 1024.
  for(int token:{0,1,tokens/2,tokens-2,tokens-1}){
   oracle_input.insert(oracle_input.end(),x.begin()+token*2048,x.begin()+(token+1)*2048);
   sampled.insert(sampled.end(),actual.begin()+token*2048,actual.begin()+(token+1)*2048);
  }
  actual=std::move(sampled);oracle_tokens=5;
 }
 if(offline_controls){
    const auto observed=from_device<std::uint16_t>(to.data,x.size());
    const auto ordinary=[&](auto weights){
       weights.control_instruction={};weights.router=qpn.router;weights.shared_gate=qpn.shared_gate;
       weights.shared_gate_projection=qpn.shared_gate_projection;weights.shared_up_projection=qpn.shared_up_projection;
       issue(weights);
    };
    if(dense)ordinary(draft);else ordinary(w);
    cuda_synchronize(stream);
    failures+=verify_exact("offline controls and original BF16 operands",observed,from_device<std::uint16_t>(to.data,x.size()));
 }
 auto expected=oracle(oracle_input,router,shared_gate,gu,down,shared_gu,shared_down,oracle_tokens,width);
 failures+=verify_pointwise("native NVFP4/BF16 MoE independent FP64",actual,expected,{2e-5,.006});failures+=output.verify_guards("NVFP4 MoE output");failures+=scratch.verify_guards("NVFP4 MoE workspace");failures+=bound_storage.verify_guards("NVFP4 immutable down bounds");}
 cuda_check(cudaGraphExecDestroy(executable),"MoE graph executable destroy");cuda_check(cudaGraphDestroy(graph),"MoE graph destroy");cuda_check(cudaStreamDestroy(stream),"MoE stream destroy");return failures;
} catch(const std::exception& error){
    std::cerr<<"MoE T="<<tokens<<" I="<<width<<" BF16 weights="<<dense
             <<" FP16 compute="<<fp16_compute<<" FP16 input="<<fp16
             <<" K32 W13="<<packed_w13<<": "<<error.what()<<'\n';
    return 1;
}
int run_fp16_compute(){
    int failures=0;
    for(bool dense:{false,true}){
        failures+=run_case(1,512,false,dense,true);
        failures+=run_case(5,256,false,dense,true);
        failures+=run_case(6,128,true,dense,true);
        failures+=run_case(7,128,false,dense,true);
        failures+=run_case(65,128,false,dense,true);
    }
    failures+=run_case(2049,128,false,false,true);
    for(bool dense:{false,true})for(int tokens:{1,2,3,4,5,6,31,65})failures+=run_case(tokens,128,false,dense,true,true);
    for(bool dense:{false,true})for(int tokens:{1,4,5,6})failures+=run_case(tokens,256,false,dense,true,true);
    for(int tokens:{4,5})failures+=run_case(tokens,128,true,false,true,true);
    failures+=run_case(2049,128,false,false,true,true);
    for(int tokens:{1,4,5,31,65,2049})
        failures+=run_case(tokens,128,false,false,true,true,true);
    for(int tokens:{4,5})for(bool ties:{false,true})
        failures+=run_case(tokens,256,ties,false,true,true,true);
    return failures;
}
}
int main(int argc,char** argv){
    if(argc==2 && std::string_view(argv[1])=="--offline-controls"){
        if(cuda_unavailable())return 77;
        int failures=0;
        for(bool dense:{false,true})for(int tokens:{1,4,5,7,8,31,64,65})
            failures+=run_case(tokens,128,false,dense,true,true,!dense,true);
        for(bool ties:{false,true})failures+=run_case(5,128,ties,false,true,true,true,true);
        failures+=run_case(2049,128,false,false,true,true,true,true);
        std::cout<<(failures?"FAIL":"PASS")<<" offline control operands FP64/exact original controls/changed-input Graph/guards\n";
        return failures?1:0;
    }
    if(argc==2 && std::string_view(argv[1])=="--tp4-verifier8"){
        if(cuda_unavailable())return 77;
        int failures=0;
        for(int tokens:{7,8,64})for(bool ties:{false,true}){
            failures+=run_case(tokens,128,ties,false,true,true,true);
            failures+=run_case(tokens,128,ties,false,true,true);
        }
        // The new narrow route leaves represented BF16 and native draft
        // weights on their existing schedules and public scratch envelopes.
        failures+=run_case(8,128,false,false,true,false,true);
        failures+=run_case(8,128,false,true,true,true);
        std::cout<<(failures?"FAIL":"PASS")<<" TP4 T7/T8/T64 MoE FP64 oracle, ties, layouts, guards, counter reuse and changed-input Graph\n";
        return failures?1:0;
    }
    if(argc==2 && std::string_view(argv[1])=="--i256-w13k32"){
        if(cuda_unavailable())return 77;
        int failures=0;
        for(int tokens:{1,2,3,4,5,6,8,65,2049})
            failures+=run_case(tokens,256,false,false,true,true,true);
        for(int tokens:{1,4,5,6,65})
            failures+=run_case(tokens,256,false,false,true,false,true);
        for(int tokens:{4,5})
            failures+=run_case(tokens,256,true,false,true,true,true);
        failures+=run_case(1,256,false,true,true,true);
        for(int tokens:{1,4,5,31,2049})
            failures+=run_case(tokens,128,false,false,true,true,true);
        std::cout<<(failures?"FAIL":"PASS")<<" I256 W13/W2 exact output, FP64, guards and changed-input Graph\n";
        return failures?1:0;
    }
    const bool fp16_only=argc==2 && std::string_view(argv[1])=="--fp16-compute";
    const bool draft_w2_only=argc==2 && std::string_view(argv[1])=="--packed-draft-w2";
    const bool control_image_only=argc==2 && std::string_view(argv[1])=="--prepared-short-controls";
    const bool wide_prefill_only=argc==2 && std::string_view(argv[1])=="--wide-prefill-8192";
    if(argc!=1 && !fp16_only && !draft_w2_only && !control_image_only && !wide_prefill_only)return 2;
    if(cuda_unavailable())return 77;
    if(wide_prefill_only){
        const int failures=run_case(wide_prefill_tokens,128,false,false,true,true,true);
        std::cout<<(failures?"FAIL":"PASS")<<" wide TP4 MoE output rows, FP64 oracle and changed-input Graph\n";
        return failures?1:0;
    }
    if(control_image_only){
        int failures=0;
        for(int tokens:{4,5})for(bool ties:{false,true})
            failures+=run_case(tokens,128,ties,false,true,true,true);
        std::cout<<(failures?"FAIL":"PASS")<<" packed TP4 MoE control image and changed-input Graph\n";
        return failures?1:0;
    }
    if(draft_w2_only){
        const int failures=run_case(1,128,false,true,true,true);
        std::cout<<(failures?"FAIL":"PASS")<<" packed native draft W2 changed-input Graph\n";
        return failures?1:0;
    }
    if(fp16_only){
        const int failures=run_fp16_compute();
        std::cout<<(failures?"FAIL":"PASS")<<" experimental NVFP4/BF16 MoE FP64/TP intermediate/changed-input Graph\n";
        return failures?1:0;
    }
    int failures=0;
    for(bool dense:{false,true}){
        failures+=run_case(1,512,false,dense);
        failures+=run_case(5,256,false,dense);
        failures+=run_case(6,128,true,dense);
        failures+=run_case(7,128,false,dense);
    }
    failures+=run_case(9,256,false);
    failures+=run_case(31,128,false);
    failures+=run_case(65,128,false);
    failures+=run_case(65,256,false);
    failures+=run_case(7,512,false);
    failures+=run_case(65,128,true);
    failures+=run_case(2049,128,false);
    failures+=run_fp16_compute();
    std::cout<<(failures?"FAIL":"PASS")<<" native NVFP4/BF16 MoE FP64/TP intermediate/changed-input Graph\n";
    return failures?1:0;
}
