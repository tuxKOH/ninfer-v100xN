#pragma once
#include "core/tensor.h"
#include "core/cyclic_kv_cache.h"
#include <cuda_runtime.h>
#include <array>

namespace ninfer::ops {
// Closed Qwen4 companion projections, BF16 [K,T]→[N,T], T1..2048.
// A prepared view binds one immutable delivered matrix and caller-owned
// FP32 [3,N] metadata. Original contiguous BF16 preparation writes an outward
// norm, conversion/FTZ error norm and binary exponent. Explicit offline FP8
// E4M3FN/BF16-row-scale QPN weights need no immutable preparation and leave
// this metadata unused. Neither route retains a second weight image.
// BF16 T<=32 uses scaled private FP16 fragments, FP32 K128 products and ordered
// joins, then BF16 output; wider context retains BF16 SIMT. The FP8 route
// decodes exact represented finite E4M3FN values into normal FP16 operands,
// prepares transient scaled activations and uses tiled FP32 products/joins at
// every T. Conversion/FTZ loss or nonfinite values repair from original BF16
// activations and the delivered represented weights in FP64. FP8 finite
// conversion losses zero their transient instruction element and add only the
// missing represented products in FP64; nonfinite rows retain complete repair.
// Normal FP32
// association can change BF16 words. FP8 quantization error relative to the
// source BF16 companion is separate from this represented-dot contract.
struct DFlash2LinearWeight { Weight original;Tensor row_statistics; };
DFlash2LinearWeight dflash2_prepare_linear_weight(const Weight& weight,Tensor row_statistics,
                                                 cudaStream_t stream);
std::size_t dflash2_linear_workspace_bytes(int output_rows,int input_rows,int tokens);
void dflash2_linear(const Tensor& input,const DFlash2LinearWeight& weight,WorkspaceArena& workspace,
                    Tensor& output,cudaStream_t stream);
// Qwen4 H2048/K2048 Q2048/KV256 projection triple. Same individual dot
// contracts and BF16 outputs. Offline FP8 weights share one input image and
// one projection launch; original BF16 weights retain their independent Ops.
void dflash2_qkv(const Tensor& input,const DFlash2LinearWeight& query,
    const DFlash2LinearWeight& key,const DFlash2LinearWeight& value,
    WorkspaceArena& workspace,Tensor& query_output,Tensor& key_output,
    Tensor& value_output,cudaStream_t stream);
// Five layers' committed-context K/V projections from the same BF16 H2048
// image, T1..64. Banks/outputs are ordered K0,V0,...,K4,V4, all N256.
// Each dot retains the individual projection's represented-weight contract.
void dflash2_context_kv(const Tensor& input,
    const std::array<DFlash2LinearWeight,10>& weights,WorkspaceArena& workspace,
    std::array<Tensor,10>& output,cudaStream_t stream);
// Qwen4 row-sharded I1536/K2048 gate/up pair. Each contraction retains
// its independent BF16 output boundary. Offline FP8 weights share one input
// image and projection launch; original BF16 weights use their individual Ops.
void dflash2_gate_up(const Tensor& input,const DFlash2LinearWeight& gate,
    const DFlash2LinearWeight& up,WorkspaceArena& workspace,
    Tensor& gate_output,Tensor& up_output,cudaStream_t stream);
// Column-sharded down projection, BF16 [1536,T] times [2048,1536], T1..8.
// Partial dots stay in caller-owned aligned FP64 words. Only the ordered
// four-shard join rounds the complete result to BF16 [2048,T].
void dflash2_down_partial(const Tensor& input,const DFlash2LinearWeight& weight,
    WorkspaceArena& workspace,DeviceSpan partial,cudaStream_t stream);
// Eight consecutive BF16 T8 blocks write independent FP64 partial planes.
void dflash2_down_batch(const Tensor& input,const DFlash2LinearWeight& weight,
    WorkspaceArena& workspace,const std::array<DeviceSpan,8>& partial,cudaStream_t stream);
// gathered contains four consecutive FP64 [2048,T] partial planes, in rank
// order. No intermediate BF16 rounding is introduced before this final join.
void dflash2_down_join(DeviceSpan gathered,Tensor& output,cudaStream_t stream);
// T8 ordered join followed by side1 convolution and residual add.
void dflash2_down_join_conv_add(DeviceSpan gathered,const Tensor& dynamic,const Tensor& base,
                                Tensor& residual,cudaStream_t stream);
// Exact representation conversion of contiguous FP16/BF16 source to BF16.
// Shapes and logical order are identical. No overlap. FP16 values round BF16 RNE.
void dflash2_bf16_image(const Tensor& source,Tensor& out,cudaStream_t stream);
// Concatenate accepted FP16 T8 prefixes as BF16, staging the absolute
// positions and the next draft length for each independent lane.
struct DFlash2FeatureLane {
    Tensor features,positions,length;
    int start,count;
};
void dflash2_pack_features(const std::array<DFlash2FeatureLane,8>& lanes,Tensor& image,cudaStream_t stream);
// In-place D128 Q16/KV2 W8 proposal. Same BF16 norm and rotation as committed keys.
void dflash2_normalize_rotate(Tensor& query,Tensor& key,const Tensor& query_norm,
                               const Tensor& key_norm,const Tensor& positions,cudaStream_t stream);
// Eight contiguous W8 proposals with independent absolute positions.
void dflash2_normalize_rotate_batch(Tensor& query,Tensor& key,const Tensor& query_norm,
    const Tensor& key_norm,const std::array<Tensor,8>& positions,cudaStream_t stream);
// Five K,V pairs [256,T], T=1..8. Normalize keys per head (eps 1e-6),
// round to BF16, rotate at theta 1e7 and publish into disjoint cyclic slots.
// Positions are absolute committed offsets with unique low 11 bits.
void dflash2_commit_context(const std::array<Tensor,10>& kv,const std::array<Tensor,5>& norms,
                            const Tensor& positions,const std::array<CyclicKVCacheLayerView,5>& rings,
                            cudaStream_t stream);
// Exact copied BF16 D128/KV2 prefix, [128,2,T], to2048-slot head-major ring.
// count<=T and<=2048; positions I32[T] are sequential absolute positions.
void dflash2_append_context(const Tensor& key,const Tensor& value,const Tensor& positions,
                            int count,CyclicKVCacheLayerView ring,cudaStream_t stream);
// Qwen4 companion's explicit BF16 stage boundaries: coefficient addition,
// each product, and chronological tap accumulation roundBF16 separately.
// H2048/W8, one or eight independent contiguous blocks, noalias.
void dflash2_down_join_conv_batch(const std::array<DeviceSpan,8>& gathered,const Tensor& dynamic,
    const Tensor& base,Tensor& residual,cudaStream_t stream);
void dflash2_conv_bf16_stages(const Tensor& hidden,const Tensor& dynamic,const Tensor& base,
                            int side,Tensor& out,cudaStream_t stream);
// Side1 staged convolution followed by BF16-rounded addition into residual.
// The convolution's explicit BF16 boundaries are retained before the addition.
void dflash2_conv_bf16_stages_add(const Tensor& hidden,const Tensor& dynamic,
    const Tensor& base,Tensor& residual,cudaStream_t stream);
// Greedy checkpoint lattice over seven contiguous slot candidate lists.
// gathered_keys I64[16*TP,7], TP1/2/4; gateBF16[256,7], codebooksBF16[256,248320],
// anchorI32[1],global_keysI64[16,7],winnersI32[97],outI32[7]. Key ordering is original globalID
// tie-broken BF16 unary score. Product predecessor*gate rounds BF16, edge dot
// rounds BF16, then unary+edge comparesFP32 with lower originalID on ties.
void dflash2_select_candidates(const Tensor& gathered_keys,const Tensor& gate,
    const Tensor& predecessor,const Tensor& successor,const Tensor& anchor,
    Tensor& global_keys,Tensor& winners,Tensor& out,cudaStream_t stream);
}
