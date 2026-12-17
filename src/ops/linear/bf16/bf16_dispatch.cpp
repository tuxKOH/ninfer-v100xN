#include "ops/linear/bf16/bf16_dispatch.h"

#include "ops/linear/bf16/bf16_config.h"
#include "ops/linear/bf16/bf16_launch.h"

#include "core/layout.h"

#include <cstdint>
#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::detail {

Bf16Launch select_bf16_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
#ifdef NINFER_VOLTA_BUILD
    // Qwen4's original BF16 projection shapes, including TP vocabulary shards.
    // Wide prefill retains GEMM; small blocks reuse rows in up to six columns
    // per tile, including the native MTP hidden projection's four-stream image.
    const bool qwen4=(k==2048 && (n==8 || n==16 || n==32 || n==640 || n==256 || n==512 || n==1024 ||
        n==2048 || n==4096 || n==8192 || n==62080 || n==124160 || n==248320)) ||
        (n==2048 && (k==1024 || k==4096));
    if(qwen4 && t>=1 && t<=64)return launch_bf16_small_exact_sm70;
    const bool hc=(n==256 && k==8192) || (n==8192 && k==256);
    if((qwen4 || hc) && t>64)return launch_bf16_prefill_sm70;
    if (k == 5120 && (n == 62080 || n == 32768) && t >= 1 && t <= 8) {
        return launch_bf16_volta_qpn;
    }
    // Narrow BF16 contractions use direct BF16 operands and FP32 accumulation.
    if (k == 5120 && (n == 1280 || n == 256) && t >= 1 && t <= 16) {
        return t == 1 ? launch_bf16_decode : launch_bf16_small_t;
    }
#endif
    const bool supported_problem = (n == 14336 && k == 5120) || (n == 5120 && k == 6144);
    // TP2 shards of the two registered problems: attention/query_key_gate_value splits
    // column-parallel (14336 -> 7168) and attention/output row-parallel (6144 -> 3072). BF16's
    // decode and small-T launchers are exact-geometry (see bf16_gemv.cu / bf16_small_t.cu), so a
    // shard resolves to the runtime-dimension MMA launcher at every T rather than gaining a second
    // tuned kernel set. See q5_dispatch.cpp for the rules every family follows here.
    const bool tp2_shard = (n == 7168 && k == 5120) || (n == 5120 && k == 3072);
    if ((!supported_problem && !tp2_shard) || t <= 0) {
#ifdef NINFER_VOLTA_BUILD
        // DFlash2 carries BF16 projections at draft-only geometries (6144x5120,
        // 34816x5120, 5120x17408, ...).  Volta's CUTLASS SIMT route is the
        // qualified general BF16 fallback for these contiguous matrices.
        if (n > 0 && k > 0 && t > 0) { return launch_bf16_cutlass_sm70; }
#endif
        throw std::invalid_argument("bf16 linear: unsupported shape or T");
    }
    if (tp2_shard) {
#ifdef NINFER_VOLTA_BUILD
        return launch_bf16_cutlass_sm70;
#else
        return launch_bf16_mma;
#endif
    }
    if (t == 1) { return launch_bf16_decode; }
    const std::int32_t small_t_end =
        n == 5120 ? kBf16SmallTMaxTokens : kBf16LinearSmallTDispatchEnd;
    if (t <= small_t_end) { return launch_bf16_small_t; }
#ifdef NINFER_VOLTA_BUILD
    return launch_bf16_cutlass_sm70;
#else
    return launch_bf16_mma;
#endif
}

Bf16Launch select_bf16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
        return select_bf16_a16_launch(n, k, t);
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
        break;
    }
    throw std::invalid_argument("bf16 linear: unsupported policy");
}

std::size_t bf16_workspace_bytes(int n,int k,int min_tokens,int max_tokens,LinearPolicy policy){
    (void)select_bf16_launch(n,k,min_tokens,policy);
    const auto route=select_bf16_launch(n,k,max_tokens,policy);
    std::size_t bytes=0;
#ifdef NINFER_VOLTA_BUILD
    if(route==launch_bf16_prefill_sm70){
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::FP32,{2,max_tokens});
        (void)layout.alloc(DType::FP32,{2,n});
        (void)layout.alloc(DType::FP16,{k,max_tokens});
        (void)layout.alloc(DType::FP16,{k,n});
        bytes=layout.peak_bytes(1);
    }
    const bool half_partials=(k==2048 && (n==32 || n==256 || n==512 || n==640 || n==1024 || n==2048)) ||
        (n==2048 && (k==1024 || k==4096)) || (n==256 && k==8192);
    if(half_partials && min_tokens<=64){
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::FP32,{n,std::min(max_tokens,64),k/64});
        bytes=std::max(bytes,layout.peak_bytes(1));
    }
    if(n==256 && k==8192 && max_tokens>64 && min_tokens<=512){
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::FP16,{k,std::min(max_tokens,512)});
        (void)layout.alloc(DType::FP16,{k,n});
        (void)layout.alloc(DType::FP32,{n,std::min(max_tokens,512),k/64});
        bytes=std::max(bytes,layout.peak_bytes(1));
    }
#endif
    return bytes;
}

void bf16_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   WorkspaceArena* workspace,cudaStream_t stream) {
#ifdef NINFER_VOLTA_BUILD
    if(x.dtype==DType::FP16){launch_bf16_fp16_sm70(x,weight,out,workspace,stream);return;}
    if(weight.layout==QuantLayout::Bf16HcUp16 && x.ne[1]<=64){
        (void)select_bf16_launch(weight.n,weight.k,x.ne[1],policy);
        launch_bf16_small_exact_sm70(x,weight,out,workspace,stream);return;
    }
#endif
    const Bf16Launch launch = select_bf16_launch(weight.n, weight.k, x.ne[1], policy);
    launch(x, weight, out, workspace, stream);
}

} // namespace ninfer::ops::detail
