#include "ninfer/ops/gdn_input_proj.h"
#include "core/device.h"
#include "core/layout.h"
#include "ops/common/a16.cuh"
#include "ops/common/a16_instruction.cuh"
#include "ops/common/volta_mma.cuh"

#include <cuda_bf16.h>
#include <cmath>
#include <stdexcept>

namespace ninfer::ops {
namespace {
template<class A16>struct Pointers {
    const __nv_bfloat16 *qkv,*z,*a,*b,*conv,*alog,*bias;
    A16 *projection,*convolution,*q,*k,*v,*out_z,*states;
    float *g,*beta;
    const int *initial,*base;
};
template<int T,bool Snapshot>
__global__ void prepare_native(const __nv_bfloat16* input,Pointers<__nv_bfloat16> p,int heads){
    const int lane=threadIdx.x&31,row=blockIdx.x*4+threadIdx.x/32;
    const int qdim=heads*64,vdim=heads*128,channels=vdim*2;
    if(row>=channels+vdim+heads)return;
    const bool control=row>=channels+vdim;
    const int h=row-channels-vdim;
    const auto* weight=control?p.a+h*2048:row<channels?p.qkv+row*2048:p.z+(row-channels)*2048;
    double sums[T]={},other[T]={};
    for(int col=lane*4;col<2048;col+=128){
        const uint2 raw_weight=__ldg(reinterpret_cast<const uint2*>(weight+col));
        const uint2 raw_other=control?__ldg(reinterpret_cast<const uint2*>(p.b+h*2048+col)):make_uint2(0,0);
        const auto* weights=reinterpret_cast<const __nv_bfloat16*>(&raw_weight);
        const auto* controls=reinterpret_cast<const __nv_bfloat16*>(&raw_other);
#pragma unroll
        for(int t=0;t<T;++t){
            const uint2 raw_input=__ldg(reinterpret_cast<const uint2*>(input+t*2048+col));
            const auto* activation=reinterpret_cast<const __nv_bfloat16*>(&raw_input);
#pragma unroll
            for(int j=0;j<4;++j){
                const double x=__bfloat162float(activation[j]);
                sums[t]+=static_cast<double>(__bfloat162float(weights[j]))*x;
                if(control)other[t]+=static_cast<double>(__bfloat162float(controls[j]))*x;
            }
        }
    }
    float current=0,bvalue=0,previous0=0,previous1=0,previous2=0;
    if(row<channels){
        const auto first=static_cast<std::int64_t>(*p.initial)*channels*3;
        if(lane<3)previous0=__bfloat162float(p.states[first+lane*channels+row]);
        if(lane<2)previous1=__bfloat162float(p.states[first+(lane+1)*channels+row]);
        if(lane<1)previous2=__bfloat162float(p.states[first+(lane+2)*channels+row]);
    }
#pragma unroll
    for(int t=0;t<T;++t){
        for(int delta=16;delta;delta/=2){
            sums[t]+=__shfl_down_sync(0xffffffffU,sums[t],delta);
            if(control)other[t]+=__shfl_down_sync(0xffffffffU,other[t],delta);
        }
        const float projected=__shfl_sync(0xffffffffU,__bfloat162float(__float2bfloat16_rn(static_cast<float>(sums[t]))),0);
        if(lane==t)current=projected;
        if(lane==t+1)previous2=projected;
        if(lane==t+2)previous1=projected;
        if(lane==t+3)previous0=projected;
        if(control){
            const float projected_b=__shfl_sync(0xffffffffU,__bfloat162float(__float2bfloat16_rn(static_cast<float>(other[t]))),0);
            if(lane==t)bvalue=projected_b;
        }
    }
    // Publish each token from its own lane: the nonlinear/convolution epilogue
    // runs concurrently instead of serializing T expensive functions in lane 0.
    // Direct mode retires every lane's old-history read before the last token
    // overwrites the selected source window.
    __syncwarp();
    if(lane>=T)return;
    const int t=lane;
    if(control){
        const double value=static_cast<double>(current)+static_cast<double>(__bfloat162float(p.bias[h]));
        const double sp=value>0?value+log1p(exp(-value)):log1p(exp(value));
        p.g[t*heads+h]=static_cast<float>(-exp(static_cast<double>(__bfloat162float(p.alog[h])))*sp);
        p.beta[t*heads+h]=static_cast<float>(1./(1.+exp(-static_cast<double>(bvalue))));
    }else if(row>=channels){
        p.out_z[t*vdim+row-channels]=__float2bfloat16_rn(current);
    }else{
        const double w0=__bfloat162float(p.conv[row*4]),w1=__bfloat162float(p.conv[row*4+1]),
            w2=__bfloat162float(p.conv[row*4+2]),w3=__bfloat162float(p.conv[row*4+3]);
        p.projection[t*channels+row]=__float2bfloat16_rn(current);
        double dot=0;dot+=w0*static_cast<double>(previous0);dot+=w1*static_cast<double>(previous1);
        dot+=w2*static_cast<double>(previous2);dot+=w3*static_cast<double>(current);
        const auto value=__float2bfloat16_rn(static_cast<float>(dot/(1.+exp(-dot))));
        p.convolution[t*channels+row]=value;
        if(row<qdim)p.q[t*qdim+row]=value;
        else if(row<2*qdim)p.k[t*qdim+row-qdim]=value;
        else p.v[t*vdim+row-2*qdim]=value;
        if(Snapshot || t==T-1){
            const auto at=static_cast<std::int64_t>(Snapshot?*p.base+t:0)*channels*3+row;
            p.states[at]=__float2bfloat16_rn(previous1);p.states[at+channels]=__float2bfloat16_rn(previous2);
            p.states[at+2*channels]=__float2bfloat16_rn(current);
        }
    }
}


// QKV/Z K64 producers and both exact control projections share one launch.
// The second launch owns their public rounding, controls, convolution/split
// and history publication. K64 products keep their chronological association;
// cold replay across request widths is checked against the same state criterion.
template<int T>
__global__ __launch_bounds__(128,2) void native_fp16_projection(
    const __half* input,Pointers<__half> p,float* partial,__half* controls,int heads){
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32,channels=heads*256,rows=heads*384;
    if(blockIdx.x>=rows/32){
        if(blockIdx.z!=0)return;
        const int h=blockIdx.x-rows/32;
        double a[T]={},b[T]={};
        for(int k=tid;k<2048;k+=128){
            const double wa=__bfloat162float(p.a[h*2048+k]),wb=__bfloat162float(p.b[h*2048+k]);
#pragma unroll
            for(int t=0;t<T;++t){
                const double x=__half2float(input[t*2048+k]);a[t]+=x*wa;b[t]+=x*wb;
            }
        }
        __shared__ double sums[2][T][4];
#pragma unroll
        for(int t=0;t<T;++t){
            for(int d=16;d;d/=2){a[t]+=__shfl_down_sync(0xffffffffU,a[t],d);b[t]+=__shfl_down_sync(0xffffffffU,b[t],d);}
            if(lane==0){sums[0][t][warp]=a[t];sums[1][t][warp]=b[t];}
        }
        __syncthreads();
        if(warp==0){
#pragma unroll
            for(int t=0;t<T;++t){
                double av=lane<4?sums[0][t][lane]:0,bv=lane<4?sums[1][t][lane]:0;
                for(int d=16;d;d/=2){av+=__shfl_down_sync(0xffffffffU,av,d);bv+=__shfl_down_sync(0xffffffffU,bv,d);}
                if(lane==0){controls[t*heads+h]=__double2half(av);controls[(T+t)*heads+h]=__double2half(bv);}
            }
        }
        return;
    }
    const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0),row=blockIdx.x*32+qp*8+r;
    const int group=blockIdx.z*4+warp;
    const auto* weight=row<channels?p.qkv+static_cast<std::int64_t>(row)*2048:
        p.z+static_cast<std::int64_t>(row-channels)*2048;
    float products[8]={};
#pragma unroll
    for(int part=0;part<4;++part){
        unsigned x[8],w[8];
        if(r<T)detail::volta_scaled_a16_load16(input+r*2048+group*64+part*16,x);
        else{
#pragma unroll
            for(int j=0;j<8;++j)x[j]=0;
        }
        detail::volta_scaled_a16_load16(weight+group*64+part*16,w);
#pragma unroll
        for(int j=0;j<4;++j)volta_mma_qp_n(products,x[j*2],x[j*2+1],w[j*2],w[j*2+1]);
    }
#pragma unroll
    for(int j=0;j<8;++j){
        const int token=(j&2)+((lane&16)?4:0)+(lane&1);
        const int out_row=blockIdx.x*32+qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(token<T)partial[(static_cast<std::int64_t>(group)*T+token)*rows+out_row]=products[j];
    }
}

// Quadpairs own all 32 original K64 groups of one eight-row tile.
// Shared chronological joins feed the original FP16 projection, FP64
// convolution/control formulas and exact history publication in this launch.
template<int T,bool Snapshot>
__global__ __launch_bounds__(256,3) void fused_native_input(
    const __half* input,Pointers<__half> p,int heads){
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const int channels=heads*256,vdim=heads*128,qdim=heads*64,rows=heads*384;
    if(blockIdx.x>=rows/8){
        const int h=blockIdx.x-rows/8;
        double a[T]={},b[T]={};
        __shared__ double sums[2][T][4];
        if(tid<128){
            for(int k=tid;k<2048;k+=128){
                const double wa=__bfloat162float(p.a[h*2048+k]),wb=__bfloat162float(p.b[h*2048+k]);
#pragma unroll
                for(int t=0;t<T;++t){const double x=__half2float(input[t*2048+k]);a[t]+=x*wa;b[t]+=x*wb;}
            }
#pragma unroll
            for(int t=0;t<T;++t){
                for(int d=16;d;d/=2){a[t]+=__shfl_down_sync(0xffffffffU,a[t],d);b[t]+=__shfl_down_sync(0xffffffffU,b[t],d);}
                if(lane==0){sums[0][t][warp]=a[t];sums[1][t][warp]=b[t];}
            }
        }
        __syncthreads();
        if(warp==0){
            double projected_a=0,projected_b=0;
#pragma unroll
            for(int t=0;t<T;++t){
                double av=lane<4?sums[0][t][lane]:0,bv=lane<4?sums[1][t][lane]:0;
                for(int d=16;d;d/=2){av+=__shfl_down_sync(0xffffffffU,av,d);bv+=__shfl_down_sync(0xffffffffU,bv,d);}
                const float ah=__shfl_sync(0xffffffffU,__half2float(__double2half(av)),0);
                const float bh=__shfl_sync(0xffffffffU,__half2float(__double2half(bv)),0);
                if(lane==t){projected_a=ah;projected_b=bh;}
            }
            if(lane<T){
                const double a=projected_a+__bfloat162float(p.bias[h]);
                const double sp=a>0?a+log1p(exp(-a)):log1p(exp(a));
                p.g[lane*heads+h]=static_cast<float>(-exp(static_cast<double>(__bfloat162float(p.alog[h])))*sp);
                p.beta[lane*heads+h]=static_cast<float>(1./(1.+exp(-projected_b)));
            }
        }
        return;
    }
    const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0),group=warp*4+qp,row=blockIdx.x*8+r;
    const auto* weight=row<channels?p.qkv+static_cast<std::int64_t>(row)*2048:
        p.z+static_cast<std::int64_t>(row-channels)*2048;
    float product[8]={};
#pragma unroll
    for(int part=0;part<4;++part){
        unsigned a[8]={},b[8];
        if(r<T)detail::volta_scaled_a16_load16(input+r*2048+group*64+part*16,a);
        detail::volta_scaled_a16_load16(weight+group*64+part*16,b);
#pragma unroll
        for(int step=0;step<4;++step)volta_mma_qp_n(product,a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
    }
    __shared__ float partial[32][8][9];
#pragma unroll
    for(int j=0;j<8;++j){
        const int token=(j&2)|((lane&16)?4:0)|(lane&1),col=(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        partial[group][token][col]=product[j];
    }
    __syncthreads();
    if(tid>=64)return;
    const int output_row=blockIdx.x*8+tid/8,token=tid&7;
    float sum=0;
    if(token<T){
#pragma unroll
        for(int k=0;k<32;++k)sum+=partial[k][token][tid/8];
    }
    sum*=0x1p-16F;
    __half rounded=__float2half_rn(sum);
    if(token<T && !isfinite(sum)){
        const auto* w=output_row<channels?p.qkv+static_cast<std::int64_t>(output_row)*2048:
            p.z+static_cast<std::int64_t>(output_row-channels)*2048;
        double exact=0;for(int k=0;k<2048;++k)exact+=double(__half2float(input[token*2048+k]))*__bfloat162float(w[k]);
        rounded=__double2half(exact);
    }
    if(output_row>=channels){if(token<T)p.out_z[token*vdim+output_row-channels]=rounded;return;}
    const float current=__half2float(rounded);
    const float previous0=__shfl_up_sync(0xffffffffU,current,3,8);
    const float previous1=__shfl_up_sync(0xffffffffU,current,2,8);
    const float previous2=__shfl_up_sync(0xffffffffU,current,1,8);
    const auto first=static_cast<std::int64_t>(*p.initial)*channels*3;
    const float x0=token<3?__half2float(p.states[first+token*channels+output_row]):previous0;
    const float x1=token<2?__half2float(p.states[first+(token+1)*channels+output_row]):previous1;
    const float x2=token<1?__half2float(p.states[first+(token+2)*channels+output_row]):previous2;
    __syncwarp();
    if(token>=T)return;
    double dot=0;
    dot+=double(__bfloat162float(p.conv[output_row*4]))*x0;
    dot+=double(__bfloat162float(p.conv[output_row*4+1]))*x1;
    dot+=double(__bfloat162float(p.conv[output_row*4+2]))*x2;
    dot+=double(__bfloat162float(p.conv[output_row*4+3]))*current;
    const auto value=__double2half(dot/(1.+exp(-dot)));
    p.projection[token*channels+output_row]=rounded;p.convolution[token*channels+output_row]=value;
    if(output_row<qdim)p.q[token*qdim+output_row]=value;
    else if(output_row<2*qdim)p.k[token*qdim+output_row-qdim]=value;
    else p.v[token*vdim+output_row-2*qdim]=value;
    if(Snapshot || token==T-1){
        const auto at=static_cast<std::int64_t>(Snapshot?*p.base+token:0)*channels*3+output_row;
        p.states[at]=__float2half_rn(x1);p.states[at+channels]=__float2half_rn(x2);p.states[at+channels*2]=rounded;
    }
}

template<int T,bool Snapshot>
__global__ void native_fp16_publish(const __half* input,Pointers<__half> p,
    const float* partial,const __half* controls,int heads){
    const int row=(blockIdx.x*128+threadIdx.x)/8,token=threadIdx.x&7;
    const int channels=heads*256,vdim=heads*128,qdim=heads*64,rows=heads*384;
    if(row>=rows+heads)return;
    if(row>=rows){
        if(token>=T)return;
        const int h=row-rows;
        const double a=static_cast<double>(__half2float(controls[token*heads+h]))+__bfloat162float(p.bias[h]);
        const double b=__half2float(controls[(T+token)*heads+h]);
        const double sp=a>0?a+log1p(exp(-a)):log1p(exp(a));
        p.g[token*heads+h]=static_cast<float>(-exp(static_cast<double>(__bfloat162float(p.alog[h])))*sp);
        p.beta[token*heads+h]=static_cast<float>(1./(1.+exp(-b)));
        return;
    }
    float sum=0;
    if(token<T)for(int k64=0;k64<32;++k64)sum+=partial[(static_cast<std::int64_t>(k64)*T+token)*rows+row];
    sum*=0x1p-16F;
    __half rounded=__float2half_rn(sum);
    if(token<T && !isfinite(sum)){
        const auto* w=row<channels?p.qkv+static_cast<std::int64_t>(row)*2048:
            p.z+static_cast<std::int64_t>(row-channels)*2048;
        double exact=0;for(int k=0;k<2048;++k)exact+=static_cast<double>(__half2float(input[token*2048+k]))*__bfloat162float(w[k]);
        rounded=__double2half(exact);
    }
    if(row>=channels){if(token<T)p.out_z[token*vdim+row-channels]=rounded;return;}
    const float current=__half2float(rounded);
    const float previous0=__shfl_up_sync(0xffffffffU,current,3,8);
    const float previous1=__shfl_up_sync(0xffffffffU,current,2,8);
    const float previous2=__shfl_up_sync(0xffffffffU,current,1,8);
    const auto first=static_cast<std::int64_t>(*p.initial)*channels*3;
    const float x0=token<3?__half2float(p.states[first+token*channels+row]):previous0;
    const float x1=token<2?__half2float(p.states[first+(token+1)*channels+row]):previous1;
    const float x2=token<1?__half2float(p.states[first+(token+2)*channels+row]):previous2;
    // Every channel loads its complete source history before a direct or
    // snapshot writer can replace a slot belonging to this same call.
    __syncwarp();
    if(token>=T)return;
    double dot=0;
    dot+=static_cast<double>(__bfloat162float(p.conv[row*4]))*x0;
    dot+=static_cast<double>(__bfloat162float(p.conv[row*4+1]))*x1;
    dot+=static_cast<double>(__bfloat162float(p.conv[row*4+2]))*x2;
    dot+=static_cast<double>(__bfloat162float(p.conv[row*4+3]))*current;
    const auto value=__double2half(dot/(1.+exp(-dot)));
    p.projection[token*channels+row]=rounded;p.convolution[token*channels+row]=value;
    if(row<qdim)p.q[token*qdim+row]=value;
    else if(row<2*qdim)p.k[token*qdim+row-qdim]=value;
    else p.v[token*vdim+row-2*qdim]=value;
    if(Snapshot || token==T-1){
        const auto at=static_cast<std::int64_t>(Snapshot?*p.base+token:0)*channels*3+row;
        p.states[at]=__float2half_rn(x1);p.states[at+channels]=__float2half_rn(x2);p.states[at+channels*2]=rounded;
    }
}

template<class A16>
Pointers<A16> pointers(const NativeBf16GdnInputWeights& w,Tensor& states,
    const Tensor& initial,const Tensor& base,const NativeGdnInputOutputs& o){
    return {static_cast<const __nv_bfloat16*>(w.qkv.qdata),static_cast<const __nv_bfloat16*>(w.z.qdata),
        static_cast<const __nv_bfloat16*>(w.a.qdata),static_cast<const __nv_bfloat16*>(w.b.qdata),
        static_cast<const __nv_bfloat16*>(w.convolution.data),static_cast<const __nv_bfloat16*>(w.a_log.data),
        static_cast<const __nv_bfloat16*>(w.dt_bias.data),static_cast<A16*>(o.projection.data),
        static_cast<A16*>(o.convolution.data),static_cast<A16*>(o.query.data),static_cast<A16*>(o.key.data),
        static_cast<A16*>(o.value.data),static_cast<A16*>(o.z.data),static_cast<A16*>(states.data),
        static_cast<float*>(o.g.data),static_cast<float*>(o.beta.data),
        static_cast<const int*>(initial.data),static_cast<const int*>(base.data)};
}

bool shape(const Tensor& x,DType dtype,int a,int b=1,int c=1){
    return x.data && x.dtype==dtype && x.is_contiguous() && x.ne[0]==a && x.ne[1]==b && x.ne[2]==c && x.ne[3]==1;
}
bool weight(const Weight& w,int rows){return w.qtype==QType::BF16_CTRL && w.layout==QuantLayout::Contiguous && w.qdata && w.k==2048 && w.n==rows;}
}
std::size_t gdn_input_proj_native_workspace_bytes(int heads,int tokens){
    if((heads!=8 && heads!=16 && heads!=32) || tokens<1 || tokens>6)
        throw std::invalid_argument("native GDN workspace requires V8/16/32 and T1..6");
    // The fused path uses no scratch, but the workspace contract requires a
    // nonempty arena. Reserve one alignment unit for either activation dtype.
    if(heads==8)return 256;
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::FP32,{heads*384,tokens,32});
    (void)layout.alloc(DType::FP16,{heads,tokens,2});
    return layout.peak_bytes(1);
}
void gdn_input_proj_native(const Tensor& input,const NativeBf16GdnInputWeights& w,
    Tensor& states,const Tensor& initial,const Tensor& base,bool snapshot,
    const NativeGdnInputOutputs& o,WorkspaceArena& workspace,cudaStream_t stream){
    const auto dtype=input.dtype;
    const int t=input.ne[1],heads=o.g.ne[0],qdim=heads*64,vdim=heads*128,c=vdim*2;
    if(t<1 || t>6 || (heads!=8 && heads!=16 && heads!=32) || !detail::is_a16(dtype) || !shape(input,dtype,2048,t) ||
       !weight(w.qkv,c) || !weight(w.z,vdim) || !weight(w.a,heads) || !weight(w.b,heads) ||
       !shape(w.convolution,DType::BF16,4,c) || !shape(w.a_log,DType::BF16,heads) || !shape(w.dt_bias,DType::BF16,heads) ||
       !shape(states,dtype,c,3,states.ne[2]) || states.ne[2]<(snapshot?t:1) ||
       !shape(initial,DType::I32,1) || !shape(base,DType::I32,1) ||
       !shape(o.projection,dtype,c,t) || !shape(o.convolution,dtype,c,t) ||
       !shape(o.query,dtype,qdim,t) || !shape(o.key,dtype,qdim,t) ||
       !shape(o.value,dtype,vdim,t) || !shape(o.z,dtype,vdim,t) ||
       !shape(o.g,DType::FP32,heads,t) || !shape(o.beta,DType::FP32,heads,t))
        throw std::invalid_argument("native GDN input requires H2048/T1..6 with A16 activations and original BF16 projections, controls and tap-contiguous weights");
    if(dtype==DType::FP16){
        if(heads==8){
            const auto p=pointers<__half>(w,states,initial,base,o);
            const auto launch=[&]<int T>(){
                const auto* x=static_cast<const __half*>(input.data);
                if(snapshot)fused_native_input<T,true><<<heads*48+heads,256,0,stream>>>(x,p,heads);
                else fused_native_input<T,false><<<heads*48+heads,256,0,stream>>>(x,p,heads);
            };
            switch(t){case 1:launch.template operator()<1>();break;case 2:launch.template operator()<2>();break;
            case 3:launch.template operator()<3>();break;case 4:launch.template operator()<4>();break;
            case 5:launch.template operator()<5>();break;case 6:launch.template operator()<6>();break;}
            CUDA_CHECK(cudaGetLastError());return;
        }
        auto scope=workspace.scope();
        auto partial=workspace.alloc(DType::FP32,{heads*384,t,32});
        auto controls=workspace.alloc(DType::FP16,{heads,t,2});
        auto p=pointers<__half>(w,states,initial,base,o);
        const auto launch=[&]<int T>(){
            const auto* x=static_cast<const __half*>(input.data);
            native_fp16_projection<T><<<dim3(heads*12+heads,1,8),128,0,stream>>>(x,p,
                static_cast<float*>(partial.data),static_cast<__half*>(controls.data),heads);
            const int blocks=(heads*384+heads+15)/16;
            if(snapshot)native_fp16_publish<T,true><<<blocks,128,0,stream>>>(x,p,
                static_cast<const float*>(partial.data),static_cast<const __half*>(controls.data),heads);
            else native_fp16_publish<T,false><<<blocks,128,0,stream>>>(x,p,
                static_cast<const float*>(partial.data),static_cast<const __half*>(controls.data),heads);
        };
        switch(t){case 1:launch.template operator()<1>();break;case 2:launch.template operator()<2>();break;
        case 3:launch.template operator()<3>();break;case 4:launch.template operator()<4>();break;
        case 5:launch.template operator()<5>();break;case 6:launch.template operator()<6>();break;}
    }else{
        auto p=pointers<__nv_bfloat16>(w,states,initial,base,o);
        const auto launch=[&]<int T>(){
            const int blocks=(c+vdim+heads+3)/4;
            if(snapshot)prepare_native<T,true><<<blocks,128,0,stream>>>(static_cast<const __nv_bfloat16*>(input.data),p,heads);
            else prepare_native<T,false><<<blocks,128,0,stream>>>(static_cast<const __nv_bfloat16*>(input.data),p,heads);
        };
        switch(t){case 1:launch.template operator()<1>();break;case 2:launch.template operator()<2>();break;
        case 3:launch.template operator()<3>();break;case 4:launch.template operator()<4>();break;
        case 5:launch.template operator()<5>();break;case 6:launch.template operator()<6>();break;}
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops
