#pragma once

#include "ninfer/ops/gdn_input_proj.h"
#include <array>

namespace ninfer::ops {

struct NativeW8GdnInputWeights {
    Weight qkv, z, a, b;
    Tensor convolution, a_log, dt_bias;
};

inline constexpr std::size_t kVoltaW8GdnWorkspaceBytes = 4096 * 3 * sizeof(std::uint16_t);

enum class VoltaW8GdnObserverStores { Publish, Omit };

// H2048, V8/Q4 or V16/Q8, with FP16 input and projection/state boundaries. QKV and Z
// consume matching RowK8 or N8/K16 W8G128 views. A/B, convolution taps and controls are BF16.
// T1..8 snapshot calls publish one history per input token. Non-snapshot
// T7..8192 publishes only the final history to slot zero and stages the prior
// history in caller scratch.
// The N8/K16 T4/T5/T7/T8 snapshot route can consume a caller-owned scaled K4
// instruction image of input, retaining input for controls and fallback.
// Only this prepared route may omit the projection and convolution outputs
// when the caller has no observer. Other outputs and state are still published.
void volta_w8_gdn_input(const Tensor& input, const NativeW8GdnInputWeights& weights,
                       Tensor& states, const Tensor& initial_state_slot,
                       const Tensor& snapshot_base_slot, bool snapshot,
                       const NativeGdnInputOutputs& outputs,
                       WorkspaceArena& workspace, cudaStream_t stream,
                       const Tensor& instruction_image = {},
                       VoltaW8GdnObserverStores observers = VoltaW8GdnObserverStores::Publish);

// Independent TP4 T8 snapshots. All eight lanes use the same N8/K16 bank
// and private convolution slots. Observer images are not needed by replay.
struct W8GdnLane {
    Tensor input,states,initial,base,image;
    NativeGdnInputOutputs outputs;
};
void volta_w8_gdn_batch(const std::array<W8GdnLane,8>& lanes,const NativeW8GdnInputWeights& weights,
                        cudaStream_t stream);

}  // namespace ninfer::ops
