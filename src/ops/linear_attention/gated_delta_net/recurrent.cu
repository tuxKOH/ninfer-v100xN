#include "ninfer/ops/gdn_record_batch.h"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include "core/device.h"
#include "ops/linear_attention/gated_delta_net/recurrent.cuh"
#include "ops/linear_attention/gated_delta_net/recurrent_native.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail::gated_delta_net {
namespace {

static_assert(sizeof(GdnReplayFoldKernelRow) == 8);
static_assert(alignof(GdnReplayFoldKernelRow) == 8);
static_assert(sizeof(GdnReplayFoldKernelRows) == 64);
static_assert(alignof(GdnReplayFoldKernelRows) == 16);
static_assert(std::is_trivially_copyable_v<GdnReplayFoldKernelRows>);

__device__ __forceinline__ void commit_short_body(float* const* states,const float* records,
    const int* initial,const int* base,int accepted,int heads,int capacity,int layer){
    const int state_words=heads*kStateDim*kStateDim;
    const int layer_words=capacity*heads*kGdnShortReplayRowWords;
    const int head=blockIdx.x;
    const int column=(threadIdx.x%32)*4,value=blockIdx.y*4+threadIdx.x/32;
    const int offset=(head*kStateDim+value)*kStateDim+column;
    auto* bank=states[layer]+offset;
    auto state=*reinterpret_cast<const float4*>(bank+*initial*state_words);
    const float* record=records+layer*layer_words+head*kGdnShortReplayRowWords;
    for(int token=0;token<accepted;++token){
        const auto key=*reinterpret_cast<const float4*>(record+column);
        const float delta=record[kStateDim+value],decay=record[2*kStateDim];
        state.x=short_fp16_state_update(state.x,key.x,delta,decay);
        state.y=short_fp16_state_update(state.y,key.y,delta,decay);
        state.z=short_fp16_state_update(state.z,key.z,delta,decay);
        state.w=short_fp16_state_update(state.w,key.w,delta,decay);
        record+=heads*kGdnShortReplayRowWords;
    }
    *reinterpret_cast<float4*>(bank+(*base+accepted-1)*state_words)=state;
}

__global__ void recurrent_commit_short_fp16(float* const* states,const float* records,
    const int* initial,const int* base,int accepted,int heads,int capacity){
    commit_short_body(states,records,initial,base,accepted,heads,capacity,blockIdx.z);
}

struct CommitArgs {
    float* const* states;
    const float* records;
    const int *initial,*base;
};
struct Commits {CommitArgs lane[8];};

__global__ void commit_batch(const __grid_constant__ Commits batch,const int* counts){
    const int lane=blockIdx.z%8,layer=blockIdx.z/8;
    const auto& a=batch.lane[lane];
    commit_short_body(a.states,a.records,a.initial,a.base,counts[lane],8,8,layer);
}

bool native_heads(const Tensor& q,const Tensor& v){
    return q.ne[3]==1 && (q.ne[1]==4 || q.ne[1]==8 || q.ne[1]==16) && v.ne[1]==2*q.ne[1];
}
template<bool Snapshot=false>
void launch_native(const Tensor& q,const Tensor& k,const Tensor& v,const Tensor& g,
    const Tensor& beta,float scale,const Tensor& input,Tensor& state,Tensor& out,
    cudaStream_t stream,const Tensor& initial={},const Tensor& base={}){
    const auto launch=[&]<class A16>(){
    if constexpr(std::is_same_v<A16,__half>){
        const auto state_alignment=reinterpret_cast<std::uintptr_t>(input.data)|
            reinterpret_cast<std::uintptr_t>(state.data);
        const auto qk_alignment=reinterpret_cast<std::uintptr_t>(q.data)|
            reinterpret_cast<std::uintptr_t>(k.data);
#ifdef NINFER_VOLTA_BUILD
        const bool verifier8=Snapshot && v.ne[1]==8 && q.ne[2]>=7 && q.ne[2]<=8;
#else
        constexpr bool verifier8=false;
#endif
        if((v.ne[1]==8 || (Snapshot && v.ne[1]==16)) && q.ne[2]>=2 && (q.ne[2]<=6 || verifier8) &&
           (state_alignment&15U)==0 && (qk_alignment&7U)==0){
            const auto short_recurrence=[&]<int FixedTokens, int Warps,bool PairedRows=false>(){
                recurrent_native_short_fp16<Snapshot,FixedTokens,Warps,false,PairedRows>
                    <<<dim3(v.ne[1],1,128/(Warps*(PairedRows?2:1))),32*Warps,0,stream>>>(
                        static_cast<const __half*>(q.data),static_cast<const __half*>(k.data),
                        static_cast<const __half*>(v.data),static_cast<const float*>(g.data),
                        static_cast<const float*>(beta.data),static_cast<const float*>(input.data),
                        static_cast<float*>(state.data),static_cast<__half*>(out.data),q.ne[2],q.ne[1],v.ne[1],
                        scale,static_cast<const int*>(initial.data),static_cast<const int*>(base.data));
            };
#ifdef NINFER_VOLTA_BUILD
            if constexpr(Snapshot){
                // The TP4 seven/eight-row verifier normalizes all token Q/K
                // once in parallel. Fixed width owns its complete shared
                // image, rather than the ordinary short route's six rows.
                // Two value rows share each warp while retaining the original
                // distance-16 join and every chronological FP32 state image.
                if(verifier8){
                    if(q.ne[2]==7)short_recurrence.template operator()<7,8,true>();
                    else short_recurrence.template operator()<8,8,true>();
                    return;
                }
                if(q.ne[2]==5){
                    short_recurrence.template operator()<5,8>();
                    return;
                }
            }
#endif
            short_recurrence.template operator()<0,4>();
            return;
        }
    }
    constexpr int Values=std::is_same_v<A16,__half> ? 1 : 2;
    recurrent_native_kernel<Snapshot,Values,A16><<<dim3(v.ne[1],1,128/(4*Values)),128,0,stream>>>(
        static_cast<const A16*>(q.data),static_cast<const A16*>(k.data),
        static_cast<const A16*>(v.data),static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),static_cast<const float*>(input.data),
        static_cast<float*>(state.data),static_cast<A16*>(out.data),q.ne[2],q.ne[1],v.ne[1],
        scale,static_cast<const int*>(initial.data),static_cast<const int*>(base.data));
    };
    if(q.dtype==DType::FP16)launch.template operator()<__half>();else launch.template operator()<__nv_bfloat16>();
    CUDA_CHECK(cudaGetLastError());
}

void launch_recurrent_fp32_fixed(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                                 const Tensor& beta, float scale, Tensor& ssm_state, Tensor& out,
                                 cudaStream_t stream) {
    const std::int64_t T = q.ne[2];
    const auto heads     = head_map::of(q.ne[1], v.ne[1]);
    const dim3 grid(static_cast<unsigned>(v.ne[1]), 1, static_cast<unsigned>(kStateDim / kBlockDv));
    const dim3 block(kWarpSize, kNumWarps, 1);

    recurrent_fp32_kernel<<<grid, block, 0, stream>>>(
        static_cast<const float*>(q.data), static_cast<const float*>(k.data),
        static_cast<const float*>(v.data), static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data), static_cast<float*>(ssm_state.data),
        static_cast<float*>(out.data), T, heads, scale);
    CUDA_CHECK(cudaGetLastError());
}

template <bool NormalizeQK, typename QK = __nv_bfloat16>
void launch_recurrent_direct_fixed(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& state_read, Tensor& state_write, Tensor& out,
                                   cudaStream_t stream) {
    const auto heads = head_map::of(q.ne[1], v.ne[1]);
    const dim3 grid(static_cast<unsigned>(v.ne[1]), 1, static_cast<unsigned>(kStateDim / kBlockDv));
    const dim3 block(kWarpSize, kNumWarps, 1);
    recurrent_direct_kernel<NormalizeQK><<<grid, block, 0, stream>>>(
        static_cast<const QK*>(q.data), static_cast<const QK*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data), static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data), static_cast<const float*>(state_read.data),
        static_cast<float*>(state_write.data), static_cast<__nv_bfloat16*>(out.data), q.ne[2],
        heads, scale);
    CUDA_CHECK(cudaGetLastError());
}

// Each Q/K row is shared by multiple value heads and all their state tiles. Computing
// its norm once removes repeated warp reductions from the sequential token loop. FP32
// storage retains the fused route's normalized values without a BF16 rounding boundary.
__global__ void prepare_recurrent_qk_kernel(const __nv_bfloat16* q, const __nv_bfloat16* k,
                                            float* normalized_q, float* normalized_k,
                                            std::int64_t rows) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * kNumWarps + threadIdx.y;
    if (row >= rows) { return; }
    const int lane = threadIdx.x;
    const std::uint32_t dqk_base = lane * kQkPerLane;
    QkLane qr = load_recurrent_qk(q + row * kStateDim, dqk_base);
    QkLane kr = load_recurrent_qk(k + row * kStateDim, dqk_base);
    normalize_qk_lane<true>(qr.value, lane);
    normalize_qk_lane<true>(kr.value, lane);
    store_qk_lane(qr.value, normalized_q + row * kStateDim, dqk_base);
    store_qk_lane(kr.value, normalized_k + row * kStateDim, dqk_base);
}

template <bool NormalizeInputs, bool Batched, bool Masked>
void launch_recurrent_snapshot_fixed(const Tensor& q, const Tensor& k, const Tensor& v,
                                     const Tensor& g, const Tensor& beta, float scale,
                                     Tensor& ssm_states, const Tensor& valid_columns,
                                     const Tensor& initial_state_slots,
                                     const Tensor& snapshot_base_slots, Tensor& out,
                                     cudaStream_t stream) {
    const auto heads = head_map::of(q.ne[1], v.ne[1]);
    const dim3 grid(static_cast<unsigned>(v.ne[1]), Batched ? static_cast<unsigned>(q.ne[3]) : 1U,
                    static_cast<unsigned>(kStateDim / kBlockDv));
    const dim3 block(kWarpSize, kNumWarps, 1);
    const std::int64_t state_slot_stride =
        static_cast<std::int64_t>(kStateDim) * kStateDim * ssm_states.ne[2];
    const SnapshotAccess<Batched, Masked> access{
        static_cast<const __nv_bfloat16*>(q.data),
        static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        static_cast<float*>(ssm_states.data),
        Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        static_cast<const std::int32_t*>(initial_state_slots.data),
        static_cast<const std::int32_t*>(snapshot_base_slots.data),
        static_cast<__nv_bfloat16*>(out.data),
        heads,
        q.ne[2],
        state_slot_stride,
        scale,
    };
    recurrent_snapshot_kernel<NormalizeInputs, Batched, Masked><<<grid, block, 0, stream>>>(access);
    CUDA_CHECK(cudaGetLastError());
}

template <bool Masked>
__global__ void prepare_replay_qk_inverse(const __nv_bfloat16* q, const __nv_bfloat16* k,
    const int* valid_columns, float* output, int width) {
    const int lane = threadIdx.x & 31;
    const int index = blockIdx.x * 4 + threadIdx.x / 32;
    const int token = index / 4 % width;
    const int batch = index / (4 * width);
    float qs = 0.0f, ks = 0.0f;
    if (!Masked || token < valid_columns[batch]) {
        const auto qr = load_raw_qk_lane(q + index * kStateDim, lane * kQkPerLane);
        const auto kr = load_raw_qk_lane(k + index * kStateDim, lane * kQkPerLane);
        qs = qk_inverse_norm(qr.value, lane);
        ks = qk_inverse_norm(kr.value, lane);
    }
    if (lane == 0) { reinterpret_cast<float2*>(output)[index] = make_float2(qs, ks); }
}

template <bool Masked, int Dv = 2>
void launch_recurrent_record_fixed(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& ssm_states, const Tensor& valid_columns,
                                   const Tensor& initial_state_slots, Tensor& key_record,
                                   Tensor& value_record, Tensor& gate_record, Tensor& out,
                                   cudaStream_t stream, const GdnReplayGatedNorm* norm = nullptr) {
    // Independent value columns retain the same per-column warp reduction.
    // The narrow record tile reduces live state and exposes twice as many CTAs.
    constexpr int Warps = 4;
    const auto heads = head_map::of(q.ne[1], v.ne[1]);
    const dim3 grid(static_cast<unsigned>(v.ne[1]), static_cast<unsigned>(q.ne[3]),
                    static_cast<unsigned>(kStateDim / (Dv * Warps)));
    const dim3 block(kWarpSize, Warps, 1);
    const std::int64_t state_slot_stride =
        static_cast<std::int64_t>(kStateDim) * kStateDim * ssm_states.ne[2];
    const RecordAccess<Masked, Dv, Warps> access{
        static_cast<const __nv_bfloat16*>(q.data),
        static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        static_cast<const float*>(ssm_states.data),
        Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        static_cast<const std::int32_t*>(initial_state_slots.data),
        static_cast<__nv_bfloat16*>(key_record.data),
        static_cast<__nv_bfloat16*>(value_record.data),
        reinterpret_cast<uint2*>(gate_record.data),
        static_cast<__nv_bfloat16*>(out.data),
        heads,
        q.ne[2],
        state_slot_stride,
        scale,
    };
    if (norm != nullptr) {
        const auto launch = [&]<bool Fp16Image, bool SharedQkNorm, bool PackedImage = false,
                                int CtaNormalizedWidth = 0>() {
            recurrent_record_norm_kernel<Masked, Fp16Image, Dv, SharedQkNorm, PackedImage,
                                         CtaNormalizedWidth>
                <<<grid, block, 0, stream>>>(
                access, static_cast<const __nv_bfloat162*>(norm->weight.data),
                static_cast<const __nv_bfloat162*>(norm->z.data),
                static_cast<RmsOutputPair<Fp16Image>*>(norm->out.data), norm->eps,
                static_cast<unsigned*>(norm->completion_counts.data),
                static_cast<const float*>(norm->query_key_inverse.data));
        };
        const auto output = [&]<bool SharedQkNorm>() {
            if (norm->out.ne[0] == 16) {
                launch.template operator()<true, SharedQkNorm, true>();
            } else if (norm->out.dtype == DType::FP16) {
                launch.template operator()<true, SharedQkNorm>();
            } else {
                launch.template operator()<false, SharedQkNorm>();
            }
        };
#ifdef NINFER_VOLTA_BUILD
        if (q.ne[1] == 4 && v.ne[1] == 12 && (q.ne[2] == 5 || q.ne[2] == 8) && q.ne[3] == 1 &&
            norm->query_key_inverse.data == nullptr) {
            const auto normalized = [&]<int Width>() {
                if (norm->out.dtype == DType::FP16) {
                    launch.template operator()<true, false, false, Width>();
                } else {
                    launch.template operator()<false, false, false, Width>();
                }
            };
            if (q.ne[2] == 5) {
                normalized.template operator()<5>();
            } else {
                normalized.template operator()<8>();
            }
        } else
#endif
        if (norm->query_key_inverse.data != nullptr) {
            prepare_replay_qk_inverse<Masked><<<q.ne[2] * q.ne[3], 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
                static_cast<const int*>(valid_columns.data),
                static_cast<float*>(norm->query_key_inverse.data), q.ne[2]);
            output.template operator()<true>();
        } else {
            output.template operator()<false>();
        }
    } else {
        recurrent_record_kernel<Masked, Dv, Warps><<<grid, block, 0, stream>>>(access);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, bool Candidate = false>
void launch_replay_fold_fixed(const GdnReplayRecords& records,
                              LinearAttentionStateAllLayersView states,
                              const GdnReplayFoldKernelRows& rows, std::int32_t active_rows,
                              cudaStream_t stream, const std::int32_t* source_slot = nullptr,
                              const std::int32_t* licensed_columns = nullptr,
                              std::int32_t alternate_slot = 0) {
    const auto issue = [&]<int Dv>() {
        using Access = FoldAccess<Geometry, Dv, Candidate>;
        const Access access{
            static_cast<const __nv_bfloat16*>(records.key.data),
            static_cast<const __nv_bfloat16*>(records.value.data),
            reinterpret_cast<const uint2*>(records.gate.data),
            static_cast<const __nv_bfloat16*>(records.conv.data),
            static_cast<float*>(states.recurrent_layer0.data),
            static_cast<__nv_bfloat16*>(states.conv_layer0.data),
            states.recurrent_layer_stride_bytes / static_cast<std::int64_t>(sizeof(float)),
            states.conv_layer_stride_bytes / static_cast<std::int64_t>(sizeof(__nv_bfloat16)),
            records.spec.record_capacity,
            records.spec.width,
            rows,
            source_slot,
            licensed_columns,
            alternate_slot,
        };
        const dim3 grid(static_cast<unsigned>(Geometry::kValueHeads),
                        static_cast<unsigned>(active_rows),
                        static_cast<unsigned>(Geometry::kLayers * Access::kTiles));
        const dim3 block(kWarpSize, kNumWarps, 1);
        recurrent_fold_kernel<Geometry, Dv, Candidate><<<grid, block, 0, stream>>>(access);
    };
    if constexpr (Geometry::kValueHeads == 12) {
        // More state columns per warp amortize key normalization and the
        // per-block metadata work at the wide TP4 commit frontier.
        if (active_rows >= 4) {
            issue.template operator()<8>();
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    issue.template operator()<kDvPerWarp>();
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

struct RecordArgs {
    const __half *q,*k,*v;
    const float *g,*beta,*states;
    const int* initial;
    float* record;
    __half* output;
};
struct Records { RecordArgs lane[8]; };

__global__ void record_batch(const __grid_constant__ Records batch,float scale){
    const auto& a=batch.lane[blockIdx.y];
    recurrent_short_body<false,8,8,true,true,true>(a.q,a.k,a.v,a.g,a.beta,a.states,nullptr,
        a.output,8,4,8,scale,a.initial,nullptr,a.record);
}

void launch_commit_batch(const GdnCommitBatch& lanes,const Tensor& counts,cudaStream_t stream){
    Commits batch;
    for(int i=0;i<8;++i){
        const auto& a=lanes[i];
        batch.lane[i]={static_cast<float* const*>(a.state_table.data),static_cast<const float*>(a.records.data),
            static_cast<const int*>(a.initial.data),static_cast<const int*>(a.base.data)};
    }
    commit_batch<<<dim3(8,kStateDim/4,8*lanes.front().records.ne[3]),128,0,stream>>>(
        batch,static_cast<const int*>(counts.data));
    CUDA_CHECK(cudaGetLastError());
}

void launch_record_batch(const GdnRecordBatch& lanes,float scale,cudaStream_t stream){
    Records batch;
    for(int i=0;i<8;++i){
        const auto& a=lanes[i];
        batch.lane[i]={static_cast<const __half*>(a.q.data),static_cast<const __half*>(a.k.data),
            static_cast<const __half*>(a.v.data),static_cast<const float*>(a.g.data),
            static_cast<const float*>(a.beta.data),static_cast<const float*>(a.states.data),
            static_cast<const int*>(a.initial.data),static_cast<float*>(a.record.data),static_cast<__half*>(a.out.data)};
    }
    record_batch<<<dim3(8,8,8),256,0,stream>>>(batch,scale);
    CUDA_CHECK(cudaGetLastError());
}

void launch_recurrent_record_short_fp16(const Tensor& q,const Tensor& k,const Tensor& v,
    const Tensor& g,const Tensor& beta,float scale,const Tensor& states,const Tensor& initial,
    Tensor& record,Tensor& out,cudaStream_t stream){
    const auto launch = [&]<int Tokens>() {
#ifdef NINFER_VOLTA_BUILD
        constexpr bool paired_rows=true;
#else
        constexpr bool paired_rows=false;
#endif
        constexpr int warps=8;
        constexpr int values_per_block=warps*(paired_rows?2:1);
        recurrent_native_short_fp16<false,Tokens,warps,true,paired_rows,paired_rows>
            <<<dim3(v.ne[1],1,kStateDim/values_per_block),32*warps,0,stream>>>(
                static_cast<const __half*>(q.data),static_cast<const __half*>(k.data),
                static_cast<const __half*>(v.data),static_cast<const float*>(g.data),
                static_cast<const float*>(beta.data),static_cast<const float*>(states.data),
                nullptr,static_cast<__half*>(out.data),Tokens,q.ne[1],
                v.ne[1],scale,static_cast<const int*>(initial.data),nullptr,static_cast<float*>(record.data));
    };
    switch(q.ne[2]){
        case 4:launch.template operator()<4>();break;
        case 5:launch.template operator()<5>();break;
        case 6:launch.template operator()<6>();break;
        case 7:launch.template operator()<7>();break;
        case 8:launch.template operator()<8>();break;
        default:throw std::invalid_argument("short GDN recording requires T4..8");
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_recurrent_commit_short_fp16(const Tensor& table,const Tensor& records,
    const Tensor& initial,const Tensor& base,int accepted,cudaStream_t stream){
    recurrent_commit_short_fp16<<<dim3(records.ne[1],kStateDim/4,records.ne[3]),128,0,stream>>>(
        static_cast<float* const*>(table.data),static_cast<const float*>(records.data),
        static_cast<const int*>(initial.data),static_cast<const int*>(base.data),accepted,records.ne[1],records.ne[2]);
    CUDA_CHECK(cudaGetLastError());
}

void launch_recurrent_fp32(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                           const Tensor& beta, float scale, Tensor& ssm_state, Tensor& out,
                           cudaStream_t stream) {
    launch_recurrent_fp32_fixed(q, k, v, g, beta, scale, ssm_state, out, stream);
}

void launch_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                      const Tensor& beta, float scale, bool normalize_qk, Tensor& ssm_state,
                      Tensor& out, cudaStream_t stream) {
    if (normalize_qk && native_heads(q,v)) {
        launch_native(q,k,v,g,beta,scale,ssm_state,ssm_state,out,stream);
    } else if (normalize_qk) {
        launch_recurrent_direct_fixed<true>(q, k, v, g, beta, scale, ssm_state, ssm_state, out,
                                            stream);
    } else {
        launch_recurrent_direct_fixed<false>(q, k, v, g, beta, scale, ssm_state, ssm_state, out,
                                             stream);
    }
}

void launch_recurrent_inout(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, bool normalize_qk,
                            const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                            cudaStream_t stream) {
    if (normalize_qk && native_heads(q,v)) {
        launch_native(q,k,v,g,beta,scale,ssm_state_in,ssm_state_out,out,stream);
    } else if (normalize_qk) {
        launch_recurrent_direct_fixed<true>(q, k, v, g, beta, scale, ssm_state_in, ssm_state_out,
                                            out, stream);
    } else {
        launch_recurrent_direct_fixed<false>(q, k, v, g, beta, scale, ssm_state_in, ssm_state_out,
                                             out, stream);
    }
}

void launch_recurrent_prepared(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                               const Tensor& beta, float scale, Tensor& normalized_q,
                               Tensor& normalized_k, const Tensor& state_in, Tensor& state_out,
                               Tensor& out, cudaStream_t stream) {
    if(native_heads(q,v)){
        launch_native(q,k,v,g,beta,scale,state_in,state_out,out,stream);
        return;
    }
    const std::int64_t rows = q.ne[1] * q.ne[2];
    prepare_recurrent_qk_kernel<<<static_cast<unsigned>((rows + kNumWarps - 1) / kNumWarps),
                                  dim3(kWarpSize, kNumWarps), 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
        static_cast<float*>(normalized_q.data), static_cast<float*>(normalized_k.data), rows);
    CUDA_CHECK(cudaGetLastError());
    launch_recurrent_direct_fixed<false, float>(normalized_q, normalized_k, v, g, beta, scale,
                                                state_in, state_out, out, stream);
}

void launch_recurrent_snapshot(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                               const Tensor& beta, float scale, bool normalize_qk,
                               Tensor& ssm_states, const Tensor& valid_columns,
                               const Tensor& initial_state_slots, const Tensor& snapshot_base_slots,
                               Tensor& out, cudaStream_t stream) {
    const bool dense_single = q.ne[3] == 1 && valid_columns.data == nullptr;
    if (dense_single && normalize_qk && native_heads(q,v)) {
        launch_native<true>(q,k,v,g,beta,scale,ssm_states,ssm_states,out,stream,initial_state_slots,snapshot_base_slots);
    } else if (dense_single && normalize_qk) {
        launch_recurrent_snapshot_fixed<true, false, false>(q, k, v, g, beta, scale, ssm_states,
                                                            valid_columns, initial_state_slots,
                                                            snapshot_base_slots, out, stream);
    } else if (dense_single) {
        launch_recurrent_snapshot_fixed<false, false, false>(q, k, v, g, beta, scale, ssm_states,
                                                             valid_columns, initial_state_slots,
                                                             snapshot_base_slots, out, stream);
    } else if (valid_columns.data == nullptr && normalize_qk) {
        launch_recurrent_snapshot_fixed<true, true, false>(q, k, v, g, beta, scale, ssm_states,
                                                           valid_columns, initial_state_slots,
                                                           snapshot_base_slots, out, stream);
    } else if (valid_columns.data == nullptr) {
        launch_recurrent_snapshot_fixed<false, true, false>(q, k, v, g, beta, scale, ssm_states,
                                                            valid_columns, initial_state_slots,
                                                            snapshot_base_slots, out, stream);
    } else if (normalize_qk) {
        launch_recurrent_snapshot_fixed<true, true, true>(q, k, v, g, beta, scale, ssm_states,
                                                          valid_columns, initial_state_slots,
                                                          snapshot_base_slots, out, stream);
    } else {
        launch_recurrent_snapshot_fixed<false, true, true>(q, k, v, g, beta, scale, ssm_states,
                                                           valid_columns, initial_state_slots,
                                                           snapshot_base_slots, out, stream);
    }
}

void launch_recurrent_record(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                             const Tensor& beta, float scale, const Tensor& ssm_states,
                             const Tensor& valid_columns, const Tensor& initial_state_slots,
                             Tensor& key_record, Tensor& value_record, Tensor& gate_record,
                             Tensor& out, cudaStream_t stream) {
    if (valid_columns.data == nullptr) {
        launch_recurrent_record_fixed<false>(q, k, v, g, beta, scale, ssm_states, valid_columns,
                                             initial_state_slots, key_record, value_record,
                                             gate_record, out, stream);
    } else {
        launch_recurrent_record_fixed<true>(q, k, v, g, beta, scale, ssm_states, valid_columns,
                                            initial_state_slots, key_record, value_record,
                                            gate_record, out, stream);
    }
}

void launch_recurrent_record_norm(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& g, const Tensor& beta, float scale,
                                  const Tensor& ssm_states, const Tensor& valid_columns,
                                  const Tensor& initial_state_slots, Tensor& key_record,
                                  Tensor& value_record, Tensor& gate_record, Tensor& out,
                                  const GdnReplayGatedNorm& norm, cudaStream_t stream) {
#ifdef NINFER_VOLTA_BUILD
    if (v.ne[1] == 12 && q.ne[2] == 5 && q.ne[3] >= 4) {
        const auto launch = [&]<bool Masked>() {
            if (q.ne[3] >= 8) {
                launch_recurrent_record_fixed<Masked, 8>(q, k, v, g, beta, scale, ssm_states,
                    valid_columns, initial_state_slots, key_record, value_record, gate_record,
                    out, stream, &norm);
            } else {
                launch_recurrent_record_fixed<Masked, 4>(q, k, v, g, beta, scale, ssm_states,
                    valid_columns, initial_state_slots, key_record, value_record, gate_record,
                    out, stream, &norm);
            }
        };
        if (valid_columns.data == nullptr) { launch.template operator()<false>(); }
        else { launch.template operator()<true>(); }
        return;
    }
#endif
    if (valid_columns.data == nullptr) {
        launch_recurrent_record_fixed<false>(q, k, v, g, beta, scale, ssm_states, valid_columns,
                                             initial_state_slots, key_record, value_record,
                                             gate_record, out, stream, &norm);
    } else {
        launch_recurrent_record_fixed<true>(q, k, v, g, beta, scale, ssm_states, valid_columns,
                                            initial_state_slots, key_record, value_record,
                                            gate_record, out, stream, &norm);
    }
}

void launch_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                        const GdnReplayFoldKernelRows& rows, std::int32_t active_rows,
                        cudaStream_t stream) {
    // Generated from NINFER_GDN_FOLD_GEOMETRIES (recurrent.cuh) so registering a geometry reaches
    // this dispatch by construction; the trailing throw is preserved.
#define NINFER_GDN_FOLD_DISPATCH_ARM(Geometry)                                                     \
    if (records.spec.layers == Geometry::kLayers &&                                                \
        records.spec.qk_heads == Geometry::kQkHeads &&                                             \
        records.spec.value_heads == Geometry::kValueHeads &&                                       \
        records.spec.conv_channels == Geometry::kConvChannels) {                                   \
        launch_replay_fold_fixed<Geometry>(records, states, rows, active_rows, stream);            \
        return;                                                                                    \
    }
    NINFER_GDN_FOLD_GEOMETRIES(NINFER_GDN_FOLD_DISPATCH_ARM)
#undef NINFER_GDN_FOLD_DISPATCH_ARM
    throw std::invalid_argument("GDN replay fold launcher received an unregistered geometry");
}

void launch_replay_fold_candidate(const GdnReplayRecords& records,
    LinearAttentionStateAllLayersView states, const Tensor& source_slot,
    const Tensor& licensed_columns, std::int32_t alternate_slot, cudaStream_t stream) {
    launch_replay_fold_fixed<FoldGeometry48x12Tp4, true>(
        records, states, {}, 1, stream, static_cast<const std::int32_t*>(source_slot.data),
        static_cast<const std::int32_t*>(licensed_columns.data), alternate_slot);
}

} // namespace ninfer::ops::detail::gated_delta_net
