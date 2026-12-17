#include "ninfer/ops/gdn_record_batch.h"
#include "ninfer/ops/gated_delta_net.h"

#include "ninfer/ops/l2norm.h"

#include "core/device.h"
#include "core/layout.h"
#include "ops/common/math.h"
#include "ops/linear_attention/gated_delta_net/common.h"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

struct Geometry {
    std::int32_t qk_heads;
    std::int32_t value_heads;
    std::int32_t tokens;
};

void require_dtype(const Tensor& t, DType dtype, const char* name) {
    if (t.dtype != dtype) { throw std::invalid_argument(std::string("gated_delta_net: ") + name); }
}

void require_shape(const Tensor& t, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* name) {
    if (t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 || t.ne[3] != n3) {
        throw std::invalid_argument(std::string("gated_delta_net: invalid shape for ") + name);
    }
}

void require_contiguous_nonnull(const Tensor& t, const char* name) {
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string("gated_delta_net: ") + name +
                                    " must be contiguous");
    }
    if (t.data == nullptr) {
        throw std::invalid_argument(std::string("gated_delta_net: ") + name +
                                    " data must be non-null");
    }
}

Geometry require_geometry(const Tensor& q, const Tensor& v) {
    const Geometry geometry{q.ne[1], v.ne[1], q.ne[2]};
    if (q.ne[0] != detail::gated_delta_net::kStateDim) {
        throw std::invalid_argument("gated_delta_net: state/head dimension must be 128");
    }
    if (!detail::gated_delta_net::are_head_counts_valid(geometry.qk_heads, geometry.value_heads)) {
        throw std::invalid_argument(
            "gated_delta_net: value heads must be at least q/k heads and divisible by them");
    }
    if (geometry.tokens <= 0) {
        throw std::invalid_argument("gated_delta_net: T must be positive");
    }
    return geometry;
}

void require_scale(float scale) {
    const float expected_scale =
        1.0f / std::sqrt(static_cast<float>(detail::gated_delta_net::kStateDim));
    if (!std::isfinite(scale) || scale <= 0.0f || std::abs(scale - expected_scale) > 1.0e-6f) {
        throw std::invalid_argument("gated_delta_net: scale must be 1/sqrt(128)");
    }
}

Geometry validate_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, const Tensor& ssm_state,
                            const Tensor& out) {
    const bool half=q.dtype==DType::FP16 && q.ne[3]==1 &&
        (q.ne[1]==4 || q.ne[1]==8 || q.ne[1]==16) && v.ne[1]==2*q.ne[1];
    require_dtype(q, half?DType::FP16:DType::BF16, "q must use a registered A16 profile");
    require_dtype(k, q.dtype, "k must match q dtype");
    require_dtype(v, q.dtype, "v must match q dtype");
    require_dtype(out, q.dtype, "out must match q dtype");
    require_dtype(g, DType::FP32, "g must be FP32");
    require_dtype(beta, DType::FP32, "beta must be FP32");
    require_dtype(ssm_state, DType::FP32, "ssm_state must be FP32");

    const Geometry geometry = require_geometry(q, v);
    require_shape(q, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, 1,
                  "q");
    require_shape(k, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, 1,
                  "k");
    require_shape(v, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens, 1,
                  "v");
    require_shape(out, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens, 1,
                  "out");
    require_shape(g, geometry.value_heads, geometry.tokens, 1, 1, "g");
    require_shape(beta, geometry.value_heads, geometry.tokens, 1, 1, "beta");
    require_shape(ssm_state, detail::gated_delta_net::kStateDim, detail::gated_delta_net::kStateDim,
                  geometry.value_heads, 1, "ssm_state");

    require_contiguous_nonnull(q, "q");
    require_contiguous_nonnull(k, "k");
    require_contiguous_nonnull(v, "v");
    require_contiguous_nonnull(g, "g");
    require_contiguous_nonnull(beta, "beta");
    require_contiguous_nonnull(ssm_state, "ssm_state");
    require_contiguous_nonnull(out, "out");

    require_scale(scale);
    return geometry;
}

Geometry validate_recurrent_snapshot(const Tensor& q, const Tensor& k, const Tensor& v,
                                     const Tensor& g, const Tensor& beta, float scale,
                                     const Tensor& ssm_states, const Tensor& valid_columns,
                                     const Tensor& initial_state_slots,
                                     const Tensor& snapshot_base_slots, const Tensor& out) {
    constexpr std::int32_t kMaximumBatch = 8;
    constexpr std::int32_t kMaximumWidth = 16;
    const bool masked                    = valid_columns.data != nullptr;
    const bool half=q.dtype==DType::FP16 && q.ne[3]==1 &&
        (q.ne[1]==4 || q.ne[1]==8 || q.ne[1]==16) && v.ne[1]==2*q.ne[1];
    require_dtype(q, half?DType::FP16:DType::BF16, "q must use a registered A16 profile");
    require_dtype(k, q.dtype, "k must match q dtype");
    require_dtype(v, q.dtype, "v must match q dtype");
    require_dtype(out, q.dtype, "out must match q dtype");
    require_dtype(g, DType::FP32, "g must be FP32");
    require_dtype(beta, DType::FP32, "beta must be FP32");
    require_dtype(ssm_states, DType::FP32, "ssm_states must be FP32");
    if (masked) { require_dtype(valid_columns, DType::I32, "valid_columns must be I32"); }
    require_dtype(initial_state_slots, DType::I32, "initial_state_slots must be I32");
    require_dtype(snapshot_base_slots, DType::I32, "snapshot_base_slots must be I32");

    const Geometry geometry  = require_geometry(q, v);
    const std::int32_t batch = q.ne[3];
    if (batch <= 0 || batch > kMaximumBatch || (batch > 1 && geometry.tokens > kMaximumWidth)) {
        throw std::invalid_argument("gated_delta_net: unsupported snapshot B/W domain");
    }
    require_shape(q, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, batch,
                  "q");
    require_shape(k, detail::gated_delta_net::kStateDim, geometry.qk_heads, geometry.tokens, batch,
                  "k");
    require_shape(v, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens,
                  batch, "v");
    require_shape(out, detail::gated_delta_net::kStateDim, geometry.value_heads, geometry.tokens,
                  batch, "out");
    require_shape(g, geometry.value_heads, geometry.tokens, batch, 1, "g");
    require_shape(beta, geometry.value_heads, geometry.tokens, batch, 1, "beta");
    if (ssm_states.ne[0] != detail::gated_delta_net::kStateDim ||
        ssm_states.ne[1] != detail::gated_delta_net::kStateDim ||
        ssm_states.ne[2] != geometry.value_heads || ssm_states.ne[3] < geometry.tokens * batch) {
        throw std::invalid_argument("gated_delta_net: invalid shape for ssm_states snapshot");
    }
    if (masked) { require_shape(valid_columns, batch, 1, 1, 1, "valid_columns"); }
    require_shape(initial_state_slots, batch, 1, 1, 1, "initial_state_slots");
    require_shape(snapshot_base_slots, batch, 1, 1, 1, "snapshot_base_slots");

    require_contiguous_nonnull(q, "q");
    require_contiguous_nonnull(k, "k");
    require_contiguous_nonnull(v, "v");
    require_contiguous_nonnull(g, "g");
    require_contiguous_nonnull(beta, "beta");
    require_contiguous_nonnull(ssm_states, "ssm_states");
    if (masked) { require_contiguous_nonnull(valid_columns, "valid_columns"); }
    require_contiguous_nonnull(initial_state_slots, "initial_state_slots");
    require_contiguous_nonnull(snapshot_base_slots, "snapshot_base_slots");
    require_contiguous_nonnull(out, "out");

    require_scale(scale);
    return geometry;
}

void validate_chunked(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                      const Tensor& beta, float scale, const Tensor& ssm_state_in,
                      const Tensor& ssm_state_out, const Tensor& out) {
    // ssm_state_out carries the running-state contract validated by validate_recurrent;
    // ssm_state_in is an equally-shaped read view (may alias ssm_state_out for in-place).
    const Geometry geometry = validate_recurrent(q, k, v, g, beta, scale, ssm_state_out, out);
    require_dtype(ssm_state_in, DType::FP32, "ssm_state_in must be FP32");
    require_shape(ssm_state_in, detail::gated_delta_net::kStateDim,
                  detail::gated_delta_net::kStateDim, geometry.value_heads, 1, "ssm_state_in");
    require_contiguous_nonnull(ssm_state_in, "ssm_state_in");
}

void require_short_replay_tensor(const Tensor& t,DType dtype,int n0,int n1,int n2,int n3,
    const char* name,std::uintptr_t alignment){
    require_dtype(t,dtype,name);
    require_shape(t,n0,n1,n2,n3,name);
    require_contiguous_nonnull(t,name);
    if(reinterpret_cast<std::uintptr_t>(t.data)%alignment)
        throw std::invalid_argument(std::string("gated_delta_net short replay: misaligned ")+name);
}

struct ChunkedWorkspace {
    Tensor normalized_q;
    Tensor normalized_k;
    DeviceSpan stage;
};

bool native_prefill(int qk_heads,int value_heads,int tokens,bool normalize_qk){
    return normalize_qk && tokens>=64 && (qk_heads==4 || qk_heads==8 || qk_heads==16) && value_heads==2*qk_heads;
}

template <class Allocator>
ChunkedWorkspace allocate_chunked_workspace(Allocator& allocator, std::int32_t qk_heads,
                                            std::int32_t value_heads, std::int32_t tokens,
                                            bool normalize_qk) {
    ChunkedWorkspace out;
#ifdef NINFER_VOLTA_BUILD
    if(native_prefill(qk_heads,value_heads,tokens,normalize_qk)){
        out.stage=allocator.alloc_bytes(detail::gated_delta_net::native_prefill_workspace_bytes(qk_heads,value_heads,tokens));
        return out;
    }
    if (normalize_qk && tokens >= detail::gated_delta_net::kChunkSize) {
        out.normalized_q =
            allocator.alloc(DType::FP32, {detail::gated_delta_net::kStateDim, qk_heads, tokens});
        out.normalized_k =
            allocator.alloc(DType::FP32, {detail::gated_delta_net::kStateDim, qk_heads, tokens});
    }
    (void)value_heads;
#else
    const std::int32_t full =
        (tokens / detail::gated_delta_net::kChunkSize) * detail::gated_delta_net::kChunkSize;
    if (full == 0) { return out; }
    if (normalize_qk) {
        out.normalized_q =
            allocator.alloc(DType::BF16, {detail::gated_delta_net::kStateDim, qk_heads, tokens});
        out.normalized_k =
            allocator.alloc(DType::BF16, {detail::gated_delta_net::kStateDim, qk_heads, tokens});
    }
    out.stage =
        allocator.alloc_bytes(detail::gated_delta_net::chunked_workspace_bytes(value_heads, full));
#endif
    return out;
}

} // namespace

std::size_t gated_delta_net_workspace_capacity_bytes(std::int32_t qk_heads,
                                                     std::int32_t value_heads, bool normalize_qk,
                                                     std::int32_t min_tokens,
                                                     std::int32_t max_tokens) {
    if (!detail::gated_delta_net::are_head_counts_valid(qk_heads, value_heads) || min_tokens <= 0 ||
        max_tokens < min_tokens) {
        throw std::invalid_argument("gated_delta_net workspace: invalid profile or interval");
    }
    WorkspaceLayoutBuilder layout;
    (void)allocate_chunked_workspace(layout, qk_heads, value_heads, max_tokens, normalize_qk);
    return layout.peak_bytes(1);
}

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     Tensor& ssm_state, Tensor& out, cudaStream_t stream) {
    if (q.ne[2] != 1) {
        gated_delta_net(q, k, v, g, beta, scale, normalize_qk, ws, ssm_state, ssm_state, out,
                        stream);
        return;
    }
    validate_recurrent(q, k, v, g, beta, scale, ssm_state, out);

    (void)ws;
    detail::gated_delta_net::launch_recurrent(q, k, v, g, beta, scale, normalize_qk, ssm_state, out,
                                              stream);
}

void gated_delta_net_snapshot(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                              const Tensor& beta, float scale, bool normalize_qk,
                              Tensor& ssm_states, const Tensor& valid_columns,
                              const Tensor& initial_state_slots, const Tensor& snapshot_base_slots,
                              Tensor& out, cudaStream_t stream) {
    validate_recurrent_snapshot(q, k, v, g, beta, scale, ssm_states, valid_columns,
                                initial_state_slots, snapshot_base_slots, out);

    detail::gated_delta_net::launch_recurrent_snapshot(
        q, k, v, g, beta, scale, normalize_qk, ssm_states, valid_columns, initial_state_slots,
        snapshot_base_slots, out, stream);
}

static void validate_record(const Tensor& q,const Tensor& k,const Tensor& v,
    const Tensor& g,const Tensor& beta,float scale,const Tensor& states,const Tensor& initial,
    const Tensor& record,const Tensor& out){
    constexpr int dim=detail::gated_delta_net::kStateDim;
    if(q.dtype!=DType::FP16 || q.ne[1]*2!=v.ne[1] || (v.ne[1]!=8 && v.ne[1]!=16) ||
        q.ne[2]<kGdnShortReplayMinTokens || q.ne[2]>kGdnShortReplayCapacity || states.ne[3]<1 ||
        record.ne[2]<q.ne[2] || record.ne[2]>kGdnShortReplayCapacity ||
        ((reinterpret_cast<std::uintptr_t>(q.data)|reinterpret_cast<std::uintptr_t>(k.data))&7U))
        throw std::invalid_argument("gated_delta_net short recording requires aligned Hq4/Hv8 or Hq8/Hv16 FP16 at T4..8 and matching record capacity");
    require_short_replay_tensor(states,DType::FP32,dim,dim,v.ne[1],states.ne[3],"state banks",16);
    const Tensor state_view(states.data,states.dtype,{dim,dim,v.ne[1]});
    validate_recurrent(q,k,v,g,beta,scale,state_view,out);
    require_short_replay_tensor(initial,DType::I32,1,1,1,1,"initial slot",4);
    require_short_replay_tensor(record,DType::FP32,kGdnShortReplayRowWords,v.ne[1],
        record.ne[2],1,"record",16);
}

namespace detail {
namespace gated_delta_net {
void launch_record_batch(const GdnRecordBatch&,float,cudaStream_t);
void launch_commit_batch(const GdnCommitBatch&,const Tensor&,cudaStream_t);
}
void launch_gdn_norm_batch(const GdnRecordBatch&,const Tensor&,float,cudaStream_t);
}

void gdn_commit_batch(const GdnCommitBatch& lanes,const Tensor& counts,cudaStream_t stream){
    const int layers=lanes.front().records.ne[3];
    if(layers<1 || layers>65535/8)throw std::invalid_argument("invalid GDN batch layer count");
    require_short_replay_tensor(counts,DType::I32,8,1,1,1,"accepted counts",4);
    for(const auto& a:lanes){
        require_short_replay_tensor(a.state_table,DType::I64,layers,1,1,1,"layer pointer table",8);
        require_short_replay_tensor(a.records,DType::FP32,kGdnShortReplayRowWords,8,8,layers,"records",16);
        require_short_replay_tensor(a.initial,DType::I32,1,1,1,1,"initial slot",4);
        require_short_replay_tensor(a.base,DType::I32,1,1,1,1,"destination base",4);
    }
    detail::gated_delta_net::launch_commit_batch(lanes,counts,stream);
}

void gdn_record_norm_batch(const GdnRecordBatch& lanes,float scale,const Tensor& gain,float eps,cudaStream_t stream){
    require_short_replay_tensor(gain,DType::BF16,128,1,1,1,"gain",2);
    if(!std::isfinite(eps) || eps<=0)throw std::invalid_argument("invalid GDN norm epsilon");
    for(const auto& a:lanes){
        validate_record(a.q,a.k,a.v,a.g,a.beta,scale,a.states,a.initial,a.record,a.out);
        if(a.v.ne[1]!=8 || a.v.ne[2]!=8)throw std::invalid_argument("expected TP4 T8 GDN lanes");
        require_short_replay_tensor(a.gate,DType::FP16,128,8,8,1,"gate",2);
        require_short_replay_tensor(a.norm,DType::FP16,128,8,8,1,"norm",2);
    }
    detail::gated_delta_net::launch_record_batch(lanes,scale,stream);
    detail::launch_gdn_norm_batch(lanes,gain,eps,stream);
}

void gated_delta_net_record_short_fp16(const Tensor& q,const Tensor& k,const Tensor& v,
    const Tensor& g,const Tensor& beta,float scale,const Tensor& states,const Tensor& initial,
    Tensor& record,Tensor& out,cudaStream_t stream){
    validate_record(q,k,v,g,beta,scale,states,initial,record,out);
    detail::gated_delta_net::launch_recurrent_record_short_fp16(q,k,v,g,beta,scale,states,initial,record,out,stream);
}

void gated_delta_net_commit_short_fp16(const Tensor& table,const Tensor& records,
    const Tensor& initial,const Tensor& base,int recorded_tokens,int accepted,cudaStream_t stream){
    const int layers=records.ne[3],heads=records.ne[1];
    if(recorded_tokens<kGdnShortReplayMinTokens || recorded_tokens>kGdnShortReplayCapacity ||
        records.ne[2]<recorded_tokens || records.ne[2]>kGdnShortReplayCapacity ||
        accepted<0 || accepted>recorded_tokens || layers<1 || layers>65535 || (heads!=8 && heads!=16))
        throw std::invalid_argument("gated_delta_net short replay: invalid recorded width, accepted width or layer count");
    require_short_replay_tensor(table,DType::I64,layers,1,1,1,"layer pointer table",8);
    require_short_replay_tensor(records,DType::FP32,kGdnShortReplayRowWords,heads,
        records.ne[2],layers,"records",16);
    require_short_replay_tensor(initial,DType::I32,1,1,1,1,"initial slot",4);
    require_short_replay_tensor(base,DType::I32,1,1,1,1,"destination base",4);
    if(accepted)detail::gated_delta_net::launch_recurrent_commit_short_fp16(table,records,initial,base,accepted,stream);
}

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                     cudaStream_t stream) {
    validate_chunked(q, k, v, g, beta, scale, ssm_state_in, ssm_state_out, out);

    auto scratch_scope   = ws.scope();
    const std::int32_t T = q.ne[2];
#ifdef NINFER_VOLTA_BUILD
    if(native_prefill(q.ne[1],v.ne[1],T,normalize_qk)){
        auto stage=ws.alloc_bytes(detail::gated_delta_net::native_prefill_workspace_bytes(q.ne[1],v.ne[1],T));
        detail::gated_delta_net::launch_native_prefill(q,k,v,g,beta,scale,ssm_state_in,ssm_state_out,out,stage.data,stage.bytes,stream);
        return;
    }
    if(q.dtype==DType::FP16){
        detail::gated_delta_net::launch_recurrent_inout(q,k,v,g,beta,scale,normalize_qk,ssm_state_in,ssm_state_out,out,stream);
        return;
    }
    // The SM70 route retains the FP32 sequential state transition. For wide normalized
    // inputs, prepare Q/K once instead of repeating their norms for every state tile.
    ChunkedWorkspace scratch = allocate_chunked_workspace(ws, q.ne[1], v.ne[1], T, normalize_qk);
    if (normalize_qk && T >= detail::gated_delta_net::kChunkSize) {
        detail::gated_delta_net::launch_recurrent_prepared(
            q, k, v, g, beta, scale, scratch.normalized_q, scratch.normalized_k,
            ssm_state_in, ssm_state_out, out, stream);
    } else {
        detail::gated_delta_net::launch_recurrent_inout(
            q, k, v, g, beta, scale, normalize_qk, ssm_state_in, ssm_state_out, out, stream);
    }
#else
    const std::int32_t T_full =
        (T / detail::gated_delta_net::kChunkSize) * detail::gated_delta_net::kChunkSize;
    ChunkedWorkspace scratch = allocate_chunked_workspace(ws, q.ne[1], v.ne[1], T, normalize_qk);
    Tensor q_compute         = q;
    Tensor k_compute         = k;
    bool recurrent_normalize = normalize_qk;
    if (normalize_qk && T_full > 0) {
        q_compute = scratch.normalized_q;
        k_compute = scratch.normalized_k;
        l2norm(q, 1.0e-6f, q_compute, stream);
        l2norm(k, 1.0e-6f, k_compute, stream);
        recurrent_normalize = false;
    }
    if (T_full > 0) {
        Tensor q_full    = q_compute.slice(2, 0, T_full);
        Tensor k_full    = k_compute.slice(2, 0, T_full);
        Tensor v_full    = v.slice(2, 0, T_full);
        Tensor g_full    = g.slice(1, 0, T_full);
        Tensor beta_full = beta.slice(1, 0, T_full);
        Tensor out_full  = out.slice(2, 0, T_full);
        detail::gated_delta_net::launch_chunked(q_full, k_full, v_full, g_full, beta_full, scale,
                                                ssm_state_in, ssm_state_out, out_full,
                                                scratch.stage.data, scratch.stage.bytes, stream);
    }

    const std::int32_t tail = T - T_full;
    if (tail > 0) {
        Tensor q_tail    = q_compute.slice(2, T_full, tail);
        Tensor k_tail    = k_compute.slice(2, T_full, tail);
        Tensor v_tail    = v.slice(2, T_full, tail);
        Tensor g_tail    = g.slice(1, T_full, tail);
        Tensor beta_tail = beta.slice(1, T_full, tail);
        Tensor out_tail  = out.slice(2, T_full, tail);
        // After full chunks the running state lives in ssm_state_out; a tail-only run (no full
        // chunks) reads the caller-provided ssm_state_in. Either way the tail publishes to
        // ssm_state_out.
        const Tensor& tail_in = (T_full > 0) ? ssm_state_out : ssm_state_in;
        detail::gated_delta_net::launch_recurrent_inout(q_tail, k_tail, v_tail, g_tail, beta_tail,
                                                        scale, recurrent_normalize, tail_in,
                                                        ssm_state_out, out_tail, stream);
    }
#endif
}

} // namespace ninfer::ops
