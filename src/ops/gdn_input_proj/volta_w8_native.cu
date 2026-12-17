#include "ninfer/ops/volta_w8_gdn.h"

#include <cstdint>
#include <stdexcept>

#ifdef NINFER_VOLTA_BUILD
#include "core/device.h"
#include "ops/common/a16_instruction.cuh"
#include "ops/common/volta_mma.cuh"
#include "ops/linear/w8/volta_w8_n8k16_short.cuh"

#include <cuda_bf16.h>
#include <cmath>

namespace ninfer::ops {
namespace {
using detail::VoltaW8RowBank;
using detail::w8_codes16;
using detail::w8_value;

struct Pointers {
    VoltaW8RowBank qkv, z;
    const __nv_bfloat16 *a, *b, *conv, *alog, *bias;
    __half *projection, *convolution, *q, *k, *v, *out_z, *states;
    float *g, *beta;
    const int *initial, *base;
};

template<int T,bool Snapshot,bool StoreObservers>
__device__ __forceinline__ void store_projection(const Pointers& p,int heads,int output_row,int token,__half rounded){
    const int channels=heads*256,vdim=heads*128,qdim=heads*64;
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
    if constexpr (StoreObservers) {
        p.projection[token*channels+output_row]=rounded;
        p.convolution[token*channels+output_row]=value;
    }
    if(output_row<qdim)p.q[token*qdim+output_row]=value;
    else if(output_row<2*qdim)p.k[token*qdim+output_row-qdim]=value;
    else p.v[token*vdim+output_row-2*qdim]=value;
    if(Snapshot || token==T-1){
        const auto at=static_cast<std::int64_t>(Snapshot?*p.base+token:0)*channels*3+output_row;
        p.states[at]=__float2half_rn(x1);p.states[at+channels]=__float2half_rn(x2);p.states[at+channels*2]=rounded;
    }
}

template<int T,bool GroupedWarps>
__device__ __forceinline__ void control_body(const __half* input,const Pointers& p,int heads,int control){
        // Each 128-thread cohort retains one original control reduction.
        const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
        const int cohort=tid/128, cohorts=GroupedWarps?2:1;
        const int h=control%heads, token=(control/heads)*cohorts+cohort;
        double a=0.,b=0.;
        for(int k=tid%128;token<T && k<2048;k+=128){
            const double x=__half2float(input[token*2048+k]);
            a+=x*__bfloat162float(p.a[h*2048+k]);
            b+=x*__bfloat162float(p.b[h*2048+k]);
        }
        for(int d=16;d;d/=2){
            a+=__shfl_down_sync(0xffffffffU,a,d);
            b+=__shfl_down_sync(0xffffffffU,b,d);
        }
        __shared__ double partial_a[4*cohorts],partial_b[4*cohorts];
        if(lane==0){partial_a[warp]=a;partial_b[warp]=b;}
        __syncthreads();
        if(warp%4!=0 || token>=T)return;
        a=lane<4?partial_a[cohort*4+lane]:0.;
        b=lane<4?partial_b[cohort*4+lane]:0.;
        for(int d=16;d;d/=2){
            a+=__shfl_down_sync(0xffffffffU,a,d);
            b+=__shfl_down_sync(0xffffffffU,b,d);
        }
        if(lane==0){
            const double projected_a=__half2float(__double2half(a));
            const double projected_b=__half2float(__double2half(b));
            const double u=projected_a+__bfloat162float(p.bias[h]);
            const double sp=u>0?u+log1p(exp(-u)):log1p(exp(u));
            p.g[token*heads+h]=static_cast<float>(-exp(static_cast<double>(__bfloat162float(p.alog[h])))*sp);
            p.beta[token*heads+h]=static_cast<float>(1./(1.+exp(-projected_b)));
        }
}

template<int T,bool Snapshot,bool Tiled,bool GroupedWarps=false,bool Prepared=false,bool StoreObservers=true>
__device__ __forceinline__ void input_body(
    const __half* input,Pointers p,int heads,const __half* instruction_image=nullptr){
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const int channels=heads*256,rows=heads*384;
    constexpr int Tile = Tiled ? detail::kW8PairWidth : 8;
    if(blockIdx.x>=rows/Tile){
        control_body<T,GroupedWarps>(input,p,heads,blockIdx.x-rows/Tile);
        return;
    }
    const int first_row = blockIdx.x * Tile;
    const int output_row = first_row + tid / 8, token = tid & 7;
    __half rounded;
    if constexpr (Tiled) {
        const bool qkv = first_row < channels;
        const auto bank = qkv ? p.qkv : p.z;
        const int bank_first = qkv ? first_row : first_row - channels;
        __shared__ float partial[16 * T * detail::kW8PairPitch];
        if constexpr (GroupedWarps) {
            __shared__ float scales[16 * 16];
            detail::w8_n8k16_grouped_pair<T,Prepared>(Prepared?instruction_image:input,bank,bank_first,partial,scales);
            if (tid >= 128) return;
            rounded = detail::w8_n8k16_grouped_join<T>(input,bank,bank_first,partial,scales,token,tid/8);
        } else {
            detail::w8_n8k16_pair<2048,T,true>(input,bank,bank_first,partial);
            rounded = detail::w8_n8k16_join<2048,T>(input,bank,partial,bank_first,token,tid/8);
        }
    } else {
        const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0),group=warp*4+qp,row=blockIdx.x*8+r;
        const auto bank=row<channels?p.qkv:p.z;
        const int bank_row=row<channels?row:row-channels;
        float product[8]={};
#pragma unroll
        for(int part=0;part<8;++part){
            unsigned a[8]={},b[8];
            if(r<T)detail::volta_scaled_a16_load16(input+r*2048+group*128+part*16,a);
            w8_codes16<2048>(bank,bank_row,group*128+part*16,b);
#pragma unroll
            for(int step=0;step<4;++step)volta_mma_qp_n(product,a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
        }
        __shared__ float partial[16][8][9];
#pragma unroll
        for(int j=0;j<8;++j){
            const int token=(j&2)|((lane&16)?4:0)|(lane&1),col=(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
            const int output_row=blockIdx.x*8+col;
            const auto selected=output_row<channels?p.qkv:p.z;
            const int selected_row=output_row<channels?output_row:output_row-channels;
            const auto* scales=selected.scales;
            partial[group][token][col]=product[j]*(__half2float(scales[selected_row*16+group])*0x1p-8F);
        }
        __syncthreads();
        if(tid>=64)return;
        float sum=0;
        if(token<T){
#pragma unroll
            for(int k=0;k<16;++k)sum+=partial[k][token][tid/8];
        }
        rounded=__float2half_rn(sum);
        if(token<T && !isfinite(sum)){
            const auto w=output_row<channels?p.qkv:p.z;
            const int local=output_row<channels?output_row:output_row-channels;
            double exact=0;for(int k=0;k<2048;++k)exact+=double(__half2float(input[token*2048+k]))*w8_value<2048>(w,local,k);
            rounded=__double2half(exact);
        }
    }
    store_projection<T,Snapshot,StoreObservers>(p,heads,output_row,token,rounded);
}

template<int T,bool Snapshot,bool Tiled,bool GroupedWarps=false,bool Prepared=false,bool StoreObservers=true>
__global__ __launch_bounds__(GroupedWarps?256:128,4) void fused_native_input(
    const __half* input,Pointers p,int heads,const __half* instruction_image=nullptr){
    input_body<T,Snapshot,Tiled,GroupedWarps,Prepared,StoreObservers>(input,p,heads,instruction_image);
}
struct GdnBatch {
    Pointers state[8];
    const __half* input[8];
    const __half* image[8];
};
// Each projection tile decodes the same N8/K16 codes for two T8 lanes.
// Each half of the CTA joins one lane in the original K128 group order.
__global__ __launch_bounds__(256,3) void batch_input(const __grid_constant__ GdnBatch batch){
    constexpr int tiles=3072/16;
    const int tid=threadIdx.x,lane=tid&31,first=blockIdx.x*2;
    if(blockIdx.y>=tiles){
        const int i=first+(blockIdx.y-tiles)/32;
        const auto& p=batch.state[i];
        control_body<8,true>(batch.input[i],p,8,(blockIdx.y-tiles)%32);
        return;
    }
    const int start=blockIdx.y*16;
    const auto bank=start<2048?batch.state[0].qkv:batch.state[0].z;
    const int bank_first=start%2048;
    const int quad=(lane>>2)&3,group=(tid/32)*2+quad/2,row=(lane&3)+((lane&16)?4:0);
    const int offset=(quad&1)*8,weight_row=bank_first+offset+row;
    const auto* codes=reinterpret_cast<const uint4*>(bank.codes+detail::w8_code_offset<2048,true>(weight_row,group*128));
    __shared__ float scales[256],partial[2][16*8*detail::kW8PairPitch];
    scales[group*16+offset+row]=__half2float(__ldg(bank.scales+weight_row*16+group))*0x1p-8F;
    float product[2][8]{};
#pragma unroll 2
    for(int step=0;step<8;++step){
        const auto raw=__ldcs(codes+step*8);
        const unsigned encoded[4]={raw.x,raw.y,raw.z,raw.w};
        unsigned act[2][8];
#pragma unroll
        for(int l=0;l<2;++l)
            detail::volta_instruction_load16(batch.image[first+l]+row*2048+group*128+step*16,act[l]);
        const auto bias=__half2half2(__ushort_as_half(0x6480));
#pragma unroll
        for(int k=0;k<4;++k){
            const unsigned lo=__byte_perm(encoded[k],0x64646464U,0x4140U);
            const unsigned hi=__byte_perm(encoded[k],0x64646464U,0x4342U);
            const auto b0=__hsub2(*reinterpret_cast<const __half2*>(&lo),bias);
            const auto b1=__hsub2(*reinterpret_cast<const __half2*>(&hi),bias);
#pragma unroll
            for(int l=0;l<2;++l)volta_mma_qp_n(product[l],act[l][2*k],act[l][2*k+1],
                *reinterpret_cast<const unsigned*>(&b0),*reinterpret_cast<const unsigned*>(&b1));
        }
    }
#pragma unroll
    for(int j=0;j<8;++j){
        const int t=(j&2)|((lane&16)?4:0)|(lane&1);
        const int col=offset+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
#pragma unroll
        for(int l=0;l<2;++l)partial[l][(group*8+t)*detail::kW8PairPitch+col]=product[l][j];
    }
    __syncthreads();
    const int l=tid/128,token=tid%8,col=(tid%128)/8;
    const auto result=detail::w8_n8k16_grouped_join<8>(batch.input[first+l],bank,bank_first,partial[l],scales,token,col);
    store_projection<8,true,false>(batch.state[first+l],8,start+col,token,result);
}

template<int M,int N>
__global__ __launch_bounds__(M==128?256:128,1) void native_wide_projection(
    const __half* input,Pointers p,int heads,int tokens){
    constexpr int Threads=M==128?256:128,Rows=M==128?4:1,NWarps=N/32;
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0),wm=warp/NWarps,wn=warp%NWarps;
    const int channels=heads*256,vdim=heads*128;
    __shared__ __align__(16) __half xs[M][72],ws[N][72];
    float total[Rows][8]={},product[Rows][8]={};
    for(int first=0;first<2048;first+=64){
        for(int pack=tid;pack<(M+N)*8;pack+=Threads){
            const bool weight=pack>=M*8;
            const int local=pack-(weight?M*8:0),row=local/8,col=(local%8)*8;
            if(weight){
                const int output=blockIdx.x*N+row;
                const auto source=output<channels?p.qkv:p.z;
                const int local_row=output<channels?output:output-channels;
                unsigned raw[8];w8_codes16<2048>(source,local_row,first+(col&~15),raw);
                const auto* pair=reinterpret_cast<const __half*>(raw);
                __align__(16) __half image[8];
#pragma unroll
                for(int j=0;j<8;++j){const int x=(col&15)+j;image[j]=pair[(x&~7)+(x%4)*2+(x%8)/4];}
                *reinterpret_cast<uint4*>(&ws[row][col])=*reinterpret_cast<const uint4*>(image);
            }else{
                const int token=blockIdx.y*M+row;
                const uint4 raw=token<tokens?__ldg(reinterpret_cast<const uint4*>(input+token*2048+first+col)):make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&xs[row][col])=raw;
            }
        }
        __syncthreads();
        if((first&127)==0){
#pragma unroll
            for(int m=0;m<Rows;++m)for(int j=0;j<8;++j)product[m][j]=0.F;
        }
#pragma unroll
        for(int part=0;part<4;++part){
            const auto w0=detail::volta_instruction_pack8(*reinterpret_cast<const uint4*>(&ws[wn*32+qp*8+r][part*16]));
            const auto w1=detail::volta_instruction_pack8(*reinterpret_cast<const uint4*>(&ws[wn*32+qp*8+r][part*16+8]));
            const unsigned weights[8]{w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w};
#pragma unroll
            for(int m=0;m<Rows;++m){
                const auto a0=detail::volta_scaled_fp16_pack8(*reinterpret_cast<const uint4*>(&xs[wm*Rows*8+m*8+r][part*16]));
                const auto a1=detail::volta_scaled_fp16_pack8(*reinterpret_cast<const uint4*>(&xs[wm*Rows*8+m*8+r][part*16+8]));
                const unsigned values[8]{a0.x,a0.y,a0.z,a0.w,a1.x,a1.y,a1.z,a1.w};
#pragma unroll
                for(int step=0;step<4;++step)volta_mma_qp_n(product[m],values[step*2],values[step*2+1],weights[step*2],weights[step*2+1]);
            }
        }
        if((first&127)==64){
#pragma unroll
            for(int m=0;m<Rows;++m)for(int j=0;j<8;++j){
                const int row=blockIdx.x*N+wn*32+qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
                const auto bank=row<channels?p.qkv:p.z;
                const int local=row<channels?row:row-channels;
                const auto* scales=bank.scales;
                const float factor=__half2float(scales[local*16+first/128])*0x1p-8F;
                total[m][j]=__fadd_rn(total[m][j],__fmul_rn(product[m][j],factor));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int m=0;m<Rows;++m)for(int j=0;j<8;++j){
        const int token=blockIdx.y*M+wm*Rows*8+m*8+((j&2)|((lane&16)?4:0)|(lane&1));
        const int row=blockIdx.x*N+wn*32+qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(token>=tokens)continue;
        const float value=total[m][j];
        __half image=__float2half_rn(value);
        if(!isfinite(value)){
            const auto w=row<channels?p.qkv:p.z;
            const int local=row<channels?row:row-channels;
            double exact=0;for(int k=0;k<2048;++k)exact+=double(__half2float(input[token*2048+k]))*w8_value<2048>(w,local,k);
            image=__double2half(exact);
        }
        if(row<channels)p.projection[token*channels+row]=image;
        else p.out_z[token*vdim+row-channels]=image;
    }
}

template<int M,int N>
__global__ __launch_bounds__(M==32?128:256,1) void native_tiled_wide_projection(
    const __half* input,const __grid_constant__ Pointers p,int heads,int tokens){
    constexpr int Threads=M==32?128:256,NWarps=N/32,Rows=M*NWarps/(Threads/32*8);
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0),wm=warp/NWarps,wn=warp%NWarps;
    const int channels=heads*256,vdim=heads*128;
    const int begin=blockIdx.x*N;
    const bool qkv=begin<channels;
    const int bank_first=qkv?begin:begin-channels;
    const auto selected=qkv?p.qkv:p.z;
    __shared__ uint4 xs[M][9],ws[N][9];
    float total[Rows][8]={},product[Rows][8]={};
    for(int first=0;first<2048;first+=64){
        for(int pack=tid;pack<M*8;pack+=Threads){
            const int row=pack/8,col=pack%8,token=blockIdx.y*M+row;
            const auto raw=token<tokens?__ldg(reinterpret_cast<const uint4*>(input+token*2048+first+col*8)):make_uint4(0,0,0,0);
            xs[row][col]=detail::volta_scaled_fp16_pack8(raw);
        }
        for(int pack=tid;pack<N*4;pack+=Threads){
            const int row=(pack/32)*8+(pack%8);
            const int group=(pack%32)/8;
            unsigned decoded[8];
            w8_codes16<2048,true>(selected,bank_first+row,first+group*16,decoded);
            ws[row][group*2]=make_uint4(decoded[0],decoded[1],decoded[2],decoded[3]);
            ws[row][group*2+1]=make_uint4(decoded[4],decoded[5],decoded[6],decoded[7]);
        }
        __syncthreads();
        if((first&127)==0){
#pragma unroll
            for(int m=0;m<Rows;++m)for(int j=0;j<8;++j)product[m][j]=0.F;
        }
#pragma unroll
        for(int part=0;part<4;++part){
            const auto w0=ws[wn*32+qp*8+r][part*2];
            const auto w1=ws[wn*32+qp*8+r][part*2+1];
            const unsigned weights[8]{w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w};
#pragma unroll
            for(int m=0;m<Rows;++m){
                const auto a0=xs[wm*Rows*8+m*8+r][part*2];
                const auto a1=xs[wm*Rows*8+m*8+r][part*2+1];
                const unsigned values[8]{a0.x,a0.y,a0.z,a0.w,a1.x,a1.y,a1.z,a1.w};
#pragma unroll
                for(int step=0;step<4;++step)volta_mma_qp_n(product[m],values[step*2],values[step*2+1],weights[step*2],weights[step*2+1]);
            }
        }
        if((first&127)==64){
#pragma unroll
            for(int m=0;m<Rows;++m)for(int j=0;j<8;++j){
                const int col=wn*32+qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
                const int local=bank_first+col;
                const auto* scales=selected.scales;
                const float factor=__half2float(scales[local*16+first/128])*0x1p-8F;
                total[m][j]=__fadd_rn(total[m][j],__fmul_rn(product[m][j],factor));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int m=0;m<Rows;++m)for(int j=0;j<8;++j){
        const int token=blockIdx.y*M+wm*Rows*8+m*8+((j&2)|((lane&16)?4:0)|(lane&1));
        const int row=blockIdx.x*N+wn*32+qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(token>=tokens)continue;
        const float value=total[m][j];
        __half image=__float2half_rn(value);
        if(!isfinite(value)){
            const auto w=row<channels?p.qkv:p.z;
            const int local=row<channels?row:row-channels;
            double exact=0;for(int k=0;k<2048;++k)exact+=double(__half2float(input[token*2048+k]))*w8_value<2048,true>(w,local,k);
            image=__double2half(exact);
        }
        if(row<channels)p.projection[token*channels+row]=image;
        else p.out_z[token*vdim+row-channels]=image;
    }
}

__global__ __launch_bounds__(128,2) void native_wide_controls(
    const __half* input,Pointers p,__half* history,int heads,int tokens){
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32,h=blockIdx.x,first=blockIdx.y*8;
    if(h==0 && first==0){
        const int channels=heads*256;
        const auto start=static_cast<std::int64_t>(*p.initial)*channels*3;
        for(int i=tid;i<channels*3;i+=128)history[i]=p.states[start+i];
    }
    double a[8]={},b[8]={};
    for(int k=tid;k<2048;k+=128){
        const double wa=__bfloat162float(p.a[h*2048+k]),wb=__bfloat162float(p.b[h*2048+k]);
#pragma unroll
        for(int t=0;t<8;++t){
            const double x=first+t<tokens?__half2float(input[(first+t)*2048+k]):0.;
            a[t]+=x*wa;b[t]+=x*wb;
        }
    }
    __shared__ double partial[2][8][4];
#pragma unroll
    for(int t=0;t<8;++t){
        for(int d=16;d;d>>=1){a[t]+=__shfl_down_sync(0xffffffffU,a[t],d);b[t]+=__shfl_down_sync(0xffffffffU,b[t],d);}
        if(lane==0){partial[0][t][warp]=a[t];partial[1][t][warp]=b[t];}
    }
    __syncthreads();
    if(warp!=0)return;
    double current=0,other=0;
#pragma unroll
    for(int t=0;t<8;++t){
        double av=lane<4?partial[0][t][lane]:0.,bv=lane<4?partial[1][t][lane]:0.;
        for(int d=16;d;d>>=1){av+=__shfl_down_sync(0xffffffffU,av,d);bv+=__shfl_down_sync(0xffffffffU,bv,d);}
        av=__shfl_sync(0xffffffffU,av,0);bv=__shfl_sync(0xffffffffU,bv,0);
        if(lane==t){current=__half2float(__double2half(av));other=__half2float(__double2half(bv));}
    }
    if(lane>=8 || first+lane>=tokens)return;
    const double value=current+__bfloat162float(p.bias[h]);
    const double sp=value>0?value+log1p(exp(-value)):log1p(exp(value));
    p.g[(first+lane)*heads+h]=static_cast<float>(-exp(static_cast<double>(__bfloat162float(p.alog[h])))*sp);
    p.beta[(first+lane)*heads+h]=static_cast<float>(1./(1.+exp(-other)));
}

__global__ void native_wide_publish(Pointers p,const __half* history,int heads,int tokens){
    const int channels=heads*256,qdim=heads*64,vdim=heads*128;
    const int row=blockIdx.x*32+threadIdx.x%32,token=blockIdx.y*4+threadIdx.x/32;
    if(row>=channels || token>=tokens)return;
    const float x0=token<3?__half2float(history[token*channels+row]):__half2float(p.projection[(token-3)*channels+row]);
    const float x1=token<2?__half2float(history[(token+1)*channels+row]):__half2float(p.projection[(token-2)*channels+row]);
    const float x2=token<1?__half2float(history[(token+2)*channels+row]):__half2float(p.projection[(token-1)*channels+row]);
    const float current=__half2float(p.projection[token*channels+row]);
    double dot=0;
    dot+=static_cast<double>(__bfloat162float(p.conv[row*4]))*x0;
    dot+=static_cast<double>(__bfloat162float(p.conv[row*4+1]))*x1;
    dot+=static_cast<double>(__bfloat162float(p.conv[row*4+2]))*x2;
    dot+=static_cast<double>(__bfloat162float(p.conv[row*4+3]))*current;
    const __half value=__double2half(dot/(1.+exp(-dot)));
    p.convolution[token*channels+row]=value;
    if(row<qdim)p.q[token*qdim+row]=value;
    else if(row<2*qdim)p.k[token*qdim+row-qdim]=value;
    else p.v[token*vdim+row-2*qdim]=value;
    if(token==tokens-1){p.states[row]=__float2half_rn(x1);p.states[channels+row]=__float2half_rn(x2);p.states[2*channels+row]=__float2half_rn(current);}
}

bool shape(const Tensor& x, DType dtype, int a, int b = 1, int c = 1) {
    return x.data && x.dtype == dtype && x.is_contiguous() && x.ne[0] == a &&
        x.ne[1] == b && x.ne[2] == c && x.ne[3] == 1;
}

bool control(const Weight& weight, int heads) {
    return weight.qtype == QType::BF16_CTRL && weight.layout == QuantLayout::Contiguous &&
        weight.qdata && weight.k == 2048 && weight.n == heads;
}
Pointers checked_input(const Tensor& input,const NativeW8GdnInputWeights& w,const Tensor& states,
                       const Tensor& initial,const Tensor& base,bool snapshot,const NativeGdnInputOutputs& o,
                       const Tensor& instruction_image,VoltaW8GdnObserverStores observers){
    const int heads = w.a.n;
    if (heads != 8 && heads != 16) {
        throw std::invalid_argument("Volta W8 GDN requires eight or sixteen local value heads");
    }
    const int channels = heads * 256, qdim = heads * 64, vdim = heads * 128;
    const int tokens = input.ne[1];
    const auto layout = w.qkv.layout;
    const bool tiled = layout == QuantLayout::VoltaW8N8K16;
    if (observers == VoltaW8GdnObserverStores::Omit && !instruction_image.data) {
        throw std::invalid_argument("Volta W8 GDN may omit observer stores only with an instruction image");
    }
    if (instruction_image.data && (heads != 8 || !tiled || !snapshot || (tokens != 4 && tokens != 5 && tokens != 7 && tokens != 8) ||
        !shape(instruction_image, DType::FP16, 2048, tokens) ||
        reinterpret_cast<std::uintptr_t>(instruction_image.data) % 16 != 0)) {
        throw std::invalid_argument("Volta W8 GDN instruction image requires an N8/K16 T4/T5/T7/T8 snapshot");
    }
    if (tokens < 1 || tokens > 8192 || (snapshot && tokens > 8) ||
        !shape(input, DType::FP16, 2048, tokens) ||
        !detail::volta_w8_projection_weight(w.qkv, channels, 2048, layout) ||
        !detail::volta_w8_projection_weight(w.z, vdim, 2048, layout) || !control(w.a, heads) || !control(w.b, heads) ||
        !shape(w.convolution, DType::BF16, 4, channels) || !shape(w.a_log, DType::BF16, heads) ||
        !shape(w.dt_bias, DType::BF16, heads) || !shape(states, DType::FP16, channels, 3, states.ne[2]) ||
        states.ne[2] < (snapshot ? tokens : 1) || !shape(initial, DType::I32, 1) || !shape(base, DType::I32, 1) ||
        !shape(o.projection, DType::FP16, channels, tokens) || !shape(o.convolution, DType::FP16, channels, tokens) ||
        !shape(o.query, DType::FP16, qdim, tokens) || !shape(o.key, DType::FP16, qdim, tokens) ||
        !shape(o.value, DType::FP16, vdim, tokens) || !shape(o.z, DType::FP16, vdim, tokens) ||
        !shape(o.g, DType::FP32, heads, tokens) || !shape(o.beta, DType::FP32, heads, tokens)) {
        throw std::invalid_argument("Volta W8 GDN requires H2048 with FP16 input and W8G128 QKV/Z");
    }
    return Pointers{detail::volta_w8_row_bank(w.qkv), detail::volta_w8_row_bank(w.z),
        static_cast<const __nv_bfloat16*>(w.a.qdata), static_cast<const __nv_bfloat16*>(w.b.qdata),
        static_cast<const __nv_bfloat16*>(w.convolution.data), static_cast<const __nv_bfloat16*>(w.a_log.data),
        static_cast<const __nv_bfloat16*>(w.dt_bias.data), static_cast<__half*>(o.projection.data),
        static_cast<__half*>(o.convolution.data), static_cast<__half*>(o.query.data),
        static_cast<__half*>(o.key.data), static_cast<__half*>(o.value.data), static_cast<__half*>(o.z.data),
        static_cast<__half*>(states.data), static_cast<float*>(o.g.data), static_cast<float*>(o.beta.data),
        static_cast<const int*>(initial.data), static_cast<const int*>(base.data)};
}
}  // namespace
}  // namespace ninfer::ops
#endif

namespace ninfer::ops {
void volta_w8_gdn_batch(const std::array<W8GdnLane,8>& lanes,const NativeW8GdnInputWeights& w,
                        cudaStream_t stream){
#ifdef NINFER_VOLTA_BUILD
    GdnBatch batch{};
    for(int i=0;i<8;++i){
        const auto& l=lanes[i];
        if(l.input.ne[1]!=8)throw std::invalid_argument("GDN batch requires eight-token snapshots");
        batch.state[i]=checked_input(l.input,w,l.states,l.initial,l.base,true,l.outputs,l.image,
                                     VoltaW8GdnObserverStores::Omit);
        batch.input[i]=static_cast<const __half*>(l.input.data);
        batch.image[i]=static_cast<const __half*>(l.image.data);
    }
    batch_input<<<dim3(4,3072/detail::kW8PairWidth+64),256,0,stream>>>(batch);
    CUDA_CHECK(cudaGetLastError());
#else
    throw std::invalid_argument("W8 GDN batch requires SM70");
#endif
}
void volta_w8_gdn_input(const Tensor& input, const NativeW8GdnInputWeights& w,
                       Tensor& states, const Tensor& initial, const Tensor& base,
                       bool snapshot, const NativeGdnInputOutputs& o,
                       WorkspaceArena& workspace, cudaStream_t stream, const Tensor& instruction_image,
                       VoltaW8GdnObserverStores observers) {
#ifdef NINFER_VOLTA_BUILD
    const auto p=checked_input(input,w,states,initial,base,snapshot,o,instruction_image,observers);
    const int heads=w.a.n,channels=heads*256,tokens=input.ne[1];
    const bool tiled=w.qkv.layout==QuantLayout::VoltaW8N8K16;
    const auto* x = static_cast<const __half*>(input.data);
    if (tokens > 6 && !snapshot) {
        auto scope = workspace.scope();
        auto history = workspace.alloc(DType::FP16, {channels, 3});
        if (tiled && tokens > 64)
            native_tiled_wide_projection<96,64><<<dim3(heads*6,(tokens+95)/96),256,0,stream>>>(x,p,heads,tokens);
        else if (tiled)
            native_tiled_wide_projection<32,32><<<dim3(heads*12,(tokens+31)/32),128,0,stream>>>(x,p,heads,tokens);
        else if (tokens > 64)
            native_wide_projection<128,64><<<dim3(heads*6,(tokens+127)/128),256,0,stream>>>(x,p,heads,tokens);
        else
            native_wide_projection<32,32><<<dim3(heads*12,(tokens+31)/32),128,0,stream>>>(x,p,heads,tokens);
        auto* prior = static_cast<__half*>(history.data);
        native_wide_controls<<<dim3(heads,(tokens+7)/8),128,0,stream>>>(x,p,prior,heads,tokens);
        native_wide_publish<<<dim3(heads*8,(tokens+3)/4),128,0,stream>>>(p,prior,heads,tokens);
    } else {
        const auto issue = [&]<int T, bool Tiled>() {
            const int projection_blocks = heads * 384 / (Tiled ? detail::kW8PairWidth : 8);
            if (!snapshot) {
                fused_native_input<T,false,Tiled><<<projection_blocks+heads*T,128,0,stream>>>(x,p,heads);
            } else if constexpr (Tiled && (T == 4 || T == 5)) {
                const int blocks = projection_blocks+heads*((T+1)/2);
                if (instruction_image.data) {
                    const auto* image = static_cast<const __half*>(instruction_image.data);
                    if (observers == VoltaW8GdnObserverStores::Omit)
                        fused_native_input<T,true,Tiled,true,true,false><<<blocks,256,0,stream>>>(x,p,heads,image);
                    else
                        fused_native_input<T,true,Tiled,true,true><<<blocks,256,0,stream>>>(x,p,heads,image);
                } else
                    fused_native_input<T,true,Tiled,true><<<blocks,256,0,stream>>>(x,p,heads);
            } else if constexpr (Tiled && (T == 7 || T == 8)) {
                // TP4's eight local value heads benefit from doubling the K128
                // group cohorts. At sixteen heads the extra block footprint
                // loses occupancy; retain that profile's original pair route.
                if (heads == 8){
                    const int blocks=projection_blocks+heads*((T+1)/2);
                    if(instruction_image.data){
                        const auto* image=static_cast<const __half*>(instruction_image.data);
                        if(observers==VoltaW8GdnObserverStores::Omit)
                            fused_native_input<T,true,Tiled,true,true,false><<<blocks,256,0,stream>>>(x,p,heads,image);
                        else fused_native_input<T,true,Tiled,true,true><<<blocks,256,0,stream>>>(x,p,heads,image);
                    }else fused_native_input<T,true,Tiled,true><<<blocks,256,0,stream>>>(x,p,heads);
                }else
                    fused_native_input<T,true,Tiled><<<projection_blocks+heads*T,128,0,stream>>>(x,p,heads);
            } else {
                fused_native_input<T,true,Tiled><<<projection_blocks+heads*T,128,0,stream>>>(x,p,heads);
            }
        };
        const auto launch = [&]<int T>() {
            if (tiled) issue.template operator()<T,true>();
            else issue.template operator()<T,false>();
        };
        switch (tokens) {
            case 1: launch.template operator()<1>(); break;
            case 2: launch.template operator()<2>(); break;
            case 3: launch.template operator()<3>(); break;
            case 4: launch.template operator()<4>(); break;
            case 5: launch.template operator()<5>(); break;
            case 6: launch.template operator()<6>(); break;
            case 7: launch.template operator()<7>(); break;
            case 8: launch.template operator()<8>(); break;
        }
    }
    CUDA_CHECK(cudaGetLastError());
#else
    (void)input; (void)w; (void)states; (void)initial; (void)base; (void)snapshot;
    (void)o; (void)workspace; (void)stream; (void)instruction_image; (void)observers;
    throw std::invalid_argument("Volta W8 GDN requires an sm_70 build");
#endif
}
}  // namespace ninfer::ops
