#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
// Independent mathematical reference: chronological FP64 contraction of the
// represented FP16 activation and original BF16 weight, rounded once to BF16.
// No compressed index, candidate search, production layout helpers or MMA.
__global__ void reference(const __half* x,const __nv_bfloat16* w,
                          __nv_bfloat16* out,int tokens){
    const int row=blockIdx.x*128+threadIdx.x,token=blockIdx.y;
    if(row>=62080 || token>=tokens)return;
    double sum=0;
    for(int k=0;k<2048;++k)
        sum+=double(__half2float(x[token*2048+k]))*double(__bfloat162float(w[row*2048+k]));
    out[token*62080+row]=__double2bfloat16(sum);
}
}
void bf16_head_oracle(const void* input,const void* weight,void* output,int tokens,cudaStream_t stream){
    reference<<<dim3((62080+127)/128,tokens),128,0,stream>>>(
        static_cast<const __half*>(input),static_cast<const __nv_bfloat16*>(weight),
        static_cast<__nv_bfloat16*>(output),tokens);
}
