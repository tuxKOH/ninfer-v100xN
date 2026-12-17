#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "ninfer/ops/allreduce.h"
#include <span>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace ninfer::targets::qwen4_35b_a3b {

struct DFlashConfig {
    static constexpr int hidden=2048, layers=5, intermediate=6144;
    static constexpr int query_heads=16, kv_heads=2, head_dim=128;
    static constexpr int window=2048, width=8, drafts=7, features=5*hidden;
    static constexpr int selector_rank=256, candidates=16, vocabulary=248320;
    static constexpr int mask_token=248077;
    static constexpr float eps=1e-6F, theta=1e7F;
    static constexpr std::array<int,5> target_layers{20,24,28,32,36};
};
struct DFlashConvWeights { Weight projection; Tensor base; };
struct DFlashLayerWeights {
    Weight query,key,value,output;
    Tensor query_norm,key_norm,input_norm,post_attention_norm;
    Weight gate,up,down;
    DFlashConvWeights attention_conv,mlp_conv;
};
struct DFlashWeights {
    Weight feature_projection,selector_hidden;
    Tensor context_norm,output_norm;
    // Original source row-major [vocabulary,rank], dimension zero is rank.
    Tensor predecessor,successor;
    std::array<DFlashLayerWeights,DFlashConfig::layers> layers;
};

struct DFlashProposal {
    // Borrowed device views, valid until the next propose/reset call.
    Tensor hidden;       // BF16 [2048,7], block rows1..7 (mask-slot labels)
    Tensor selector_gate;// BF16 [256,7]
};

// Single-sequence four-rank companion. Each view owns its original FC/MLP
// gate/up output-row and down input-column shard; only rank0 provides the other immutable controls. Each lane owns its rings on the attention rank.
// Immutable weights, embedding, execution and qualified peer events are borrowed;
// every mutable byte is suballocated from its owning rank's persistent arena.
// Supplied scratch arenas are temporary and restored before methods return.
// No artifact loading, hidden tensor allocation, target mutation or target
// vocabulary projection occurs here. Optional Graph objects belong to this
// companion; the owner verifies all proposal tokens independently.
class DFlash {
public:
    // TP4 W16 admits only direct-peer domains. Keep a lane's rings on the
    // same device even when an incomplete batch uses individual proposals.
    static constexpr int attention_owner(int lane,int concurrency,bool graph,bool w16){
        return concurrency==8 && graph && w16?lane/2:0;
    }
    static std::size_t persistent_bytes(int rank,int attention_rank=0);
    static std::size_t workspace_bytes(int rank,int maximum_context_chunk=2048);
    DFlash(std::span<const DFlashWeights> weights,const Weight& embedding,ExecutionContext& execution,
           const ops::PeerEvents& events,std::span<DeviceArena*> persistent,
           std::span<WorkspaceArena*> scratch,bool cuda_graph=false,int attention_rank=0);
    ~DFlash();
    DFlash(const DFlash&)=delete;
    DFlash& operator=(const DFlash&)=delete;
    static constexpr std::size_t prefix_bytes=2ULL*DFlashConfig::layers*DFlashConfig::kv_heads*
        DFlashConfig::window*DFlashConfig::head_dim*sizeof(std::uint16_t);
    void save_prefix(std::span<std::byte> image,int frontier);
    void restore_prefix(std::span<const std::byte> image,int frontier);
    void reset();
    // Original target HC inputs, [2048,5,T] or [10240,T]. FP16 target images
    // explicitly round to BF16 before the original-BF16 feature projection.
    // positions are exact contiguous I32[T]. Only the last2048 rows are needed
    // if a wide prefill call exceeds the cyclic history window.
    void append(const Tensor& features,const Tensor& positions,int count);
    [[nodiscard]] DFlashProposal propose(std::int32_t anchor,std::int32_t committed_length);
    // The eight lanes own disjoint state and share one rank workspace.
    static void append_batch(const std::array<DFlash*,8>& lanes,const std::array<Tensor,8>& features,
        const std::array<Tensor,8>& positions,const std::array<int,8>& counts);
    bool supports_batch()const noexcept;
    static std::array<DFlashProposal,8> propose_batch(const std::array<DFlash*,8>& lanes,
        const std::array<int,8>& anchors,const std::array<int,8>& frontiers);
    // Asynchronous device-input variant. Each input is a contiguous I32 scalar.
    // The caller guarantees a valid anchor and committed_length == frontier(),
    // in [0,1048576-width]. Inputs are copied before eager execution/Graph replay.
    [[nodiscard]] DFlashProposal propose_device(const Tensor& anchor,const Tensor& committed_length);
    // Packed keys are [16*TP,7], with original-ID ties and BF16-rounded unary
    // logits. Rank0 merges all candidates, then executes the checkpoint lattice.
    // Returns device I32[7], borrowed until the next selection.
    [[nodiscard]] Tensor select(const Tensor& gathered_keys);
    [[nodiscard]] int frontier() const noexcept;
    [[nodiscard]] std::size_t graph_node_count() const noexcept;
    // Observed free-device-memory decrease at capture/instantiate/upload, after
    // the eager warmup. Driver granularity may make this zero; tensor arenas
    // remain accounted by persistent_bytes()/workspace_bytes().
    [[nodiscard]] std::size_t graph_memory_bytes() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::targets::qwen4_35b_a3b
