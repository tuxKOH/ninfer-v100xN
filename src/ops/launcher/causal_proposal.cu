#include "ninfer/ops/causal_proposal.h"
#include "core/device.h"
#include "ops/common/causal_proposal_device.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <stdexcept>

namespace ninfer::ops {
namespace {

bool vector(const Tensor& tensor, DType dtype) {
    return tensor.data && tensor.dtype==dtype && tensor.is_contiguous() && tensor.ne[0]>0 &&
        tensor.ne[1]==1 && tensor.ne[2]==1 && tensor.ne[3]==1;
}

__global__ void append_history(const int* committed_ids, int size, const int* frontier,
    int* history, int capacity, unsigned* frequency) {
    const int start = *frontier;
    if(start<0 || start>=capacity)return;
    for(int slot=threadIdx.x; slot<min(size,capacity-start); slot+=blockDim.x){
        const int token = committed_ids[slot];
        history[start+slot] = token;
        atomicAdd(frequency+token,1U);
    }
}

__global__ void trim_history(int* history,unsigned* frequency,int valid,int drop){
    __shared__ int kept[kCausalProposalMaxHistory];
    for(int i=threadIdx.x;i<valid;i+=blockDim.x)kept[i]=history[i];
    __syncthreads();
    for(int i=threadIdx.x;i<drop;i+=blockDim.x)atomicSub(frequency+kept[i],1U);
    for(int i=threadIdx.x;i<valid-drop;i+=blockDim.x)history[i]=kept[i+drop];
}

__global__ void rerank_history(detail::CausalRerankInput input,
                              int rows, std::uint16_t* scores) {
    __shared__ int tokens[detail::causal_hash_slots];
    __shared__ unsigned weights[detail::causal_hash_slots];
    __shared__ int suffix[detail::causal_suffix_limit];
    detail::score_causal_proposals<false>(input,rows,scores,nullptr,nullptr,suffix,tokens,weights);
}

}

void append_causal_proposal_history(const Tensor& committed_ids, const Tensor& frontier,
    Tensor& history, Tensor& frequency, cudaStream_t stream) {
    if(!vector(committed_ids,DType::I32) || !vector(frontier,DType::I32) || frontier.ne[0]!=1 ||
       !vector(history,DType::I32) || history.ne[0]>kCausalProposalMaxHistory || !vector(frequency,DType::I32))
        throw std::invalid_argument("causal proposal history requires contiguous I32 prefix, frontier and vocabulary counts");
    append_history<<<1,32,0,stream>>>(static_cast<const int*>(committed_ids.data),committed_ids.ne[0],
        static_cast<const int*>(frontier.data),static_cast<int*>(history.data),history.ne[0],
        static_cast<unsigned*>(frequency.data));
    CUDA_CHECK(cudaGetLastError());
}

void trim_causal_proposal_history(Tensor& history,Tensor& frequency,int valid,int drop,cudaStream_t stream){
    if(!vector(history,DType::I32) || history.ne[0]>kCausalProposalMaxHistory ||
       !vector(frequency,DType::I32) || valid<0 || valid>history.ne[0] || drop<0 || drop>valid)
        throw std::invalid_argument("invalid rolling causal history extent");
    trim_history<<<1,256,0,stream>>>(static_cast<int*>(history.data),static_cast<unsigned*>(frequency.data),valid,drop);
    CUDA_CHECK(cudaGetLastError());
}

void rerank_causal_proposals(const Tensor& history, const Tensor& frequency, const Tensor& frontier,
    const Tensor& query_ids, const Tensor& row_ids, const Tensor& valid_rows,
    float strength, Tensor& scores, cudaStream_t stream) {
    if(!vector(history,DType::I32) || history.ne[0]>kCausalProposalMaxHistory || !vector(frequency,DType::I32) ||
       !vector(frontier,DType::I32) || frontier.ne[0]!=1 || !vector(query_ids,DType::I32) ||
       query_ids.ne[0]>detail::causal_suffix_limit || !vector(row_ids,DType::I32) || !vector(scores,DType::BF16) ||
       (valid_rows.data && (!vector(valid_rows,DType::I32) || valid_rows.ne[0]!=1)) ||
       row_ids.ne[0]!=scores.ne[0] || !std::isfinite(strength) || strength<0.F)
        throw std::invalid_argument("causal proposal reranking requires contiguous token vectors, I32 counts and BF16 scores");
    const detail::CausalRerankInput input{
        static_cast<const int*>(history.data),static_cast<const unsigned*>(frequency.data),
        static_cast<const int*>(frontier.data),static_cast<const int*>(query_ids.data),
        static_cast<const int*>(valid_rows.data),static_cast<const int*>(row_ids.data),
        static_cast<int>(history.ne[0]),static_cast<int>(query_ids.ne[0]),strength};
    rerank_history<<<1,detail::causal_rerank_threads,0,stream>>>(
        input,scores.ne[0],static_cast<std::uint16_t*>(scores.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
