// Four-rank quarter projections checked directly against independent FP64 formulas.
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/gdn_gating_proj.h"
#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ops/input_projection_test_common.h"

#include <cuda_fp16.h>

#include <array>
#include <iostream>
#include <memory>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::input_projection;

namespace {
constexpr int kControlHeads = 12;
constexpr int kHidden = 5120;

Weight control_weight(const DeviceBuffer& storage, int heads = kControlHeads) {
    Weight weight{};
    weight.qtype = QType::BF16_CTRL;
    weight.layout = QuantLayout::Contiguous;
    weight.payload = weight.qdata = storage.p;
    weight.payload_bytes = storage.bytes;
    weight.ndim = 2;
    weight.n = weight.shape[0] = weight.padded_shape[0] = 2 * heads;
    weight.k = weight.shape[1] = weight.padded_shape[1] = kHidden;
    return weight;
}

int check_control(const std::string& label, const std::vector<float>& activation,
                  const std::vector<float>& weight, const std::vector<float>& logs,
                  const std::vector<float>& bias, const DeviceBuffer& g, const DeviceBuffer& beta,
                  int heads = kControlHeads) {
    const auto tokens = activation.size() / kHidden;
    std::vector<double> reference_g(heads * tokens), reference_beta(heads * tokens);
    for (std::size_t token = 0; token < tokens; ++token) {
        for (int head = 0; head < heads; ++head) {
            double a = 0, b = 0;
            for (int k = 0; k < kHidden; ++k) {
                const double value = activation[token * kHidden + k];
                a += value * weight[head * kHidden + k];
                b += value * weight[(heads + head) * kHidden + k];
            }
            const double v = a + bias[head];
            reference_g[token * heads + head] =
                -std::exp(double(logs[head])) * (std::max(v, 0.0) + std::log1p(std::exp(-std::abs(v))));
            reference_beta[token * heads + head] = 1 / (1 + std::exp(-b));
        }
    }
    const ReductionCriterion criterion{1.4e-6, 5e-7, 2.5e-6};
    const auto actual_g = from_device<float>(g, reference_g.size());
    const auto actual_beta = from_device<float>(beta, reference_beta.size());
    return compare(label + " g", {actual_g.begin(), actual_g.end()}, reference_g, criterion) +
           compare(label + " beta", {actual_beta.begin(), actual_beta.end()}, reference_beta, criterion);
}

int run_control(const ExecutionContext& ec, int tokens) {
    constexpr int heads=kControlHeads, hidden=kHidden;
    std::array<DeviceBuffer,4> dx,dw,da,dd,dg,db,scratch;
    std::array<std::unique_ptr<WorkspaceArena>,4> arenas;
    std::array<Tensor,4> x,a_log,dt_bias,g,beta;
    std::array<Weight,4> weights;
    std::array<WorkspaceArena*,4> workspace;
    std::array<std::vector<float>,4> activation,weight,logs,bias;
    const auto bytes=ops::gdn_gating_proj_column_parallel_workspace_capacity_bytes(tokens,tokens);
    for(int rank=0;rank<4;++rank) {
        CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
        activation[rank]=make_bf16_activation(hidden,tokens,2111+rank);
        weight[rank]=make_bf16_activation(hidden,2*heads,2121+rank);
        logs[rank].resize(heads);bias[rank].resize(heads);
        fill_uniform(logs[rank],2131+rank,-2,1);
        fill_uniform(bias[rank],2141+rank,-1,1);
        dx[rank]=to_device_bf16(activation[rank]);dw[rank]=to_device_bf16(weight[rank]);
        da[rank]=to_device(logs[rank]);dd[rank]=to_device(bias[rank]);
        dg[rank]=DeviceBuffer(heads*tokens*sizeof(float));
        db[rank]=DeviceBuffer(heads*tokens*sizeof(float));
        scratch[rank]=DeviceBuffer(std::max<std::size_t>(bytes,256));
        arenas[rank]=std::make_unique<WorkspaceArena>(
            DeviceSpan{scratch[rank].p,std::max<std::size_t>(bytes,256)});
        workspace[rank]=arenas[rank].get();
        x[rank]=Tensor(dx[rank].p,DType::BF16,{hidden,tokens});
        a_log[rank]=Tensor(da[rank].p,DType::FP32,{heads});
        dt_bias[rank]=Tensor(dd[rank].p,DType::FP32,{heads});
        g[rank]=Tensor(dg[rank].p,DType::FP32,{heads,tokens});
        beta[rank]=Tensor(db[rank].p,DType::FP32,{heads,tokens});
        weights[rank] = control_weight(dw[rank]);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    ops::gdn_gating_proj_column_parallel(x,weights,a_log,dt_bias,workspace,g,beta,ec);
    int failures=0;
    for(int rank=0;rank<4;++rank) {
        CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));ec.dev[rank]->synchronize();
        const std::string label="TP4 GDN control rank="+std::to_string(rank)+
                                " T="+std::to_string(tokens);
        failures += check_control(label, activation[rank], weight[rank], logs[rank], bias[rank],
                                  dg[rank], db[rank]);
        if(workspace[rank]->used()!=0 || workspace[rank]->peak_used()>bytes) {++failures;}
    }
    return failures;
}

int run_attention(const ExecutionContext& ec, QType type, int tokens, bool prepack = false,
                   bool fast = false) {
    std::array<std::unique_ptr<DevicePackedWeight>,4> weights;
    std::array<std::unique_ptr<GuardedBf16Tensor>,4> inputs,q,k,g,v;
    std::array<std::unique_ptr<DeviceBuffer>,4> storage;
    std::array<std::unique_ptr<WorkspaceArena>,4> arenas;
    std::array<Tensor,4> xv,qv,kv,gv,vv;
    std::array<Weight,4> wv;
    std::array<WorkspaceArena*,4> ws;
    std::array<std::vector<float>,4> activation;
    const auto bytes=ops::attn_input_proj_column_parallel_workspace_capacity_bytes(
        type,ops::LinearPolicy::A16Only,tokens,tokens,4);
    for(int r=0;r<4;++r) {
        CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));
        quantized_weight::PatternedWeightOptions options;
        if(type==QType::NVFP4) {options.weight_scale_divisor=.125F;options.input_scale_divisor=3.5F;}
        weights[r]=std::make_unique<DevicePackedWeight>(quantized_weight::make_patterned_weight(
            type,3584,5120,2011+r,options), prepack);
        inputs[r]=std::make_unique<GuardedBf16Tensor>(5120,tokens);
        q[r]=std::make_unique<GuardedBf16Tensor>(1536,tokens);
        k[r]=std::make_unique<GuardedBf16Tensor>(256,tokens);
        g[r]=std::make_unique<GuardedBf16Tensor>(1536,tokens);
        v[r]=std::make_unique<GuardedBf16Tensor>(256,tokens);
        activation[r]=make_bf16_activation(5120,tokens,2021+r);
        std::vector<std::uint16_t> bits(activation[r].size());
        std::transform(activation[r].begin(),activation[r].end(),bits.begin(),f32_to_bf16);
        inputs[r]->copy_from_bits(bits);
        storage[r]=std::make_unique<DeviceBuffer>(std::max<std::size_t>(bytes,256));
        arenas[r]=std::make_unique<WorkspaceArena>(
            DeviceSpan{storage[r]->p,std::max<std::size_t>(bytes,256)});
        xv[r]=inputs[r]->tensor();qv[r]=q[r]->tensor();kv[r]=k[r]->tensor();
        gv[r]=g[r]->tensor();vv[r]=v[r]->tensor();wv[r]=weights[r]->view();ws[r]=arenas[r].get();
        wv[r].volta_fp32_scale = fast;
        // Fixtures use the legacy default stream; the Op uses nonblocking rank streams.
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    ops::attn_input_proj_column_parallel(xv,wv,qv,gv,kv,vv,ops::LinearPolicy::A16Only,ws,ec);
    int failures=0;
    for(int r=0;r<4;++r) {
        CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));ec.dev[r]->synchronize();
        const std::string label="TP4 attention type="+std::to_string(static_cast<int>(type))+
            " rank="+std::to_string(r)+" T="+std::to_string(tokens);
        const ReductionCriterion criterion{1.0/256,1.0/256,2.0/256};
        for(const auto section:{std::array{0,1536,0},std::array{1536,256,1},
                                std::array{1792,1536,2},std::array{3328,256,3}}) {
            const GuardedBf16Tensor* output=section[2]==0?q[r].get():section[2]==1?k[r].get():
                                            section[2]==2?g[r].get():v[r].get();
            failures+=compare(label,gather_rows(output->values(),section[1],0,section[1],tokens),
                projection_oracle(weights[r]->host,section[0],section[1],activation[r],5120,tokens),criterion);
            failures+=output->verify_guards(label);
            failures+=output->verify_fully_written(label);
        }
        failures+=weights[r]->verify_preserved(label);
        if(ws[r]->used()!=0 || ws[r]->peak_used()>bytes) {++failures;}
    }
    return failures;
}

int run_projection(const ExecutionContext& ec, QType type, int tokens, bool prepack = false,
                    bool fast = false) {
    std::array<std::unique_ptr<DevicePackedWeight>, 4> weights;
    std::array<std::unique_ptr<GuardedBf16Tensor>, 4> inputs, qkv, z;
    std::array<std::unique_ptr<DeviceBuffer>, 4> storage;
    std::array<std::unique_ptr<WorkspaceArena>, 4> arenas;
    std::array<Tensor, 4> x_view, qkv_view, z_view;
    std::array<Weight, 4> w_view;
    std::array<WorkspaceArena*, 4> ws;
    std::array<std::vector<float>, 4> activation;
    const auto bytes = ops::gdn_input_proj_column_parallel_workspace_capacity_bytes(
        type, ops::LinearPolicy::A16Only, tokens, tokens, 4);
    for (int r = 0; r < 4; ++r) {
        CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));
        quantized_weight::PatternedWeightOptions options;
        if (type == QType::NVFP4) {
            options.weight_scale_divisor = 0.125F;
            options.input_scale_divisor = 3.5F;
        }
        weights[r] = std::make_unique<DevicePackedWeight>(
            quantized_weight::make_patterned_weight(type, 4096, 5120, 1911U + r, options), prepack);
        inputs[r] = std::make_unique<GuardedBf16Tensor>(5120, tokens);
        qkv[r] = std::make_unique<GuardedBf16Tensor>(2560, tokens);
        z[r] = std::make_unique<GuardedBf16Tensor>(1536, tokens);
        activation[r] = make_bf16_activation(5120, tokens, 1917U + r);
        std::vector<std::uint16_t> bits(activation[r].size());
        std::transform(activation[r].begin(), activation[r].end(), bits.begin(), f32_to_bf16);
        inputs[r]->copy_from_bits(bits);
        storage[r] = std::make_unique<DeviceBuffer>(std::max<std::size_t>(bytes, 256));
        arenas[r] = std::make_unique<WorkspaceArena>(DeviceSpan{storage[r]->p, bytes});
        x_view[r] = inputs[r]->tensor();
        qkv_view[r] = qkv[r]->tensor();
        z_view[r] = z[r]->tensor();
        w_view[r] = weights[r]->view();
        w_view[r].volta_fp32_scale = fast;
        ws[r] = arenas[r].get();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    ops::gdn_input_proj_column_parallel(x_view, w_view, qkv_view, z_view,
                                         ops::LinearPolicy::A16Only, ws, ec);
    int failures = 0;
    for (int r = 0; r < 4; ++r) {
        CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));
        ec.dev[r]->synchronize();
        const std::string label = "TP4 GDN type=" + std::to_string(static_cast<int>(type))+
                                  " rank=" + std::to_string(r) +
                                  " T=" + std::to_string(tokens);
        const ReductionCriterion criterion = type == QType::NVFP4
            ? ReductionCriterion{3.0e-3, 4.0e-3, 3.5e-3}
            : ReductionCriterion{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
        const auto values = qkv[r]->values();
        for (const auto section : {std::array{0, 512}, std::array{512, 512},
                                    std::array{1024, 1536}}) {
            failures += compare(label, gather_rows(values, 2560, section[0], section[1], tokens),
                projection_oracle(weights[r]->host, section[0], section[1], activation[r],
                                  5120, tokens), criterion);
        }
        failures += compare(label + " z", gather_rows(z[r]->values(), 1536, 0, 1536, tokens),
            projection_oracle(weights[r]->host, 2560, 1536, activation[r], 5120, tokens), criterion);
        failures += qkv[r]->verify_guards(label);
        failures += z[r]->verify_guards(label);
        failures += qkv[r]->verify_fully_written(label);
        failures += z[r]->verify_fully_written(label);
        failures += weights[r]->verify_preserved(label);
        if (ws[r]->used() != 0 || ws[r]->peak_used() > bytes) { ++failures; }
    }
    return failures;
}

// The FP64 oracle decodes the original signed codes/scales and evaluates the entire
// projection/convolution/SiLU formula. The record Op exposes a BF16 projection consumed by
// convolution, so that named boundary is rounded in the oracle. The composed snapshot route
// is an additional exact regression check, including the read-only source-state contract.
template <int Ranks = 4>
int run_record(const ExecutionContext& ec, int tokens, bool fast, int batch = 1,
               const ops::PeerEvents* published = nullptr) {
    constexpr int hidden = 5120, channels = 10240 / Ranks, query_rows = 2048 / Ranks, value_rows = 6144 / Ranks;
    constexpr int down_input_rows = 6144 / Ranks;
    constexpr int control_heads = 48 / Ranks;
    constexpr float norm_eps = 1e-6F;
    const int columns = tokens * batch;
    const int slots = columns + batch + 3;
    std::vector<std::int32_t> initial_slots(batch), snapshot_slots(batch);
    for (int row = 0; row < batch; ++row) {
        initial_slots[row] = 2 + row;
        snapshot_slots[row] = 2 + batch + row * tokens;
    }
    std::array<std::unique_ptr<DevicePackedWeight>, Ranks> weights;
    std::array<DeviceBuffer, Ranks> dx, dc, ds, snapshot_state, di, db, dv, images;
    std::array<Tensor, Ranks> record_input;
    const bool test_fp16_image = fast && (tokens == 5 || tokens == 6 || tokens == 8) &&
                                 batch == 1 && ec.dev[0]->sm() == 70;
    std::array<std::unique_ptr<WorkspaceArena>, Ranks> arenas;
    std::array<std::unique_ptr<GuardedBf16Tensor>, Ranks> record, q, k, v, z, sq, sk, sv, sz;
    std::array<Tensor, Ranks> x, conv, state, snapshot, initial, base, valid, rec, query, key,
        value, gate, snapshot_query, snapshot_key, snapshot_value, snapshot_gate;
    std::array<Weight, Ranks> w;
    std::array<WorkspaceArena*, Ranks> ws;
    std::array<std::vector<float>, Ranks> activation, conv_host, state_host;
    struct PublishedRank {
        std::unique_ptr<DevicePackedWeight> down_weight;
        DeviceBuffer zero, residual, staging, gamma, normalized;
        DeviceBuffer control, log, bias, g, beta;
        std::vector<float> control_host, log_host, bias_host;
    };
    std::array<PublishedRank, Ranks> handoff_rank;
    std::array<Tensor, Ranks> zero, residual, staging, gamma, normalized;
    std::array<Weight, Ranks> down_weight;
    std::array<ops::GdnRecordControl, Ranks> controls;
    std::array<std::vector<std::int32_t>, Ranks> valid_count;
    const auto bytes = std::max({
        ops::gdn_input_proj_conv_record_column_parallel_workspace_capacity_bytes(
            QType::NVFP4, ops::LinearPolicy::A16Only, batch, tokens, tokens, Ranks),
        ops::gdn_input_proj_conv_snapshot_column_parallel_workspace_capacity_bytes(
            QType::NVFP4, ops::LinearPolicy::A16Only, batch, tokens, tokens, Ranks),
        published ? ops::linear_add_workspace_capacity_bytes(QType::NVFP4, hidden, down_input_rows,
            ops::LinearPolicy::A16Only, tokens, tokens) : 0U});
    for (int r = 0; r < Ranks; ++r) {
        CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));
        quantized_weight::PatternedWeightOptions options;
        options.weight_scale_divisor = .125F;
        options.input_scale_divisor = 3.5F;
        weights[r] = std::make_unique<DevicePackedWeight>(quantized_weight::make_patterned_weight(
            QType::NVFP4, 16384 / Ranks, hidden, 2211U + r, options), true);
        activation[r] = make_bf16_activation(hidden, columns, 2221U + r);
        conv_host[r].resize(channels * 4);
        state_host[r].resize(channels * 3 * slots);
        fill_uniform(conv_host[r], 2231U + r, -.02F, .02F);
        fill_uniform(state_host[r], 2241U + r, -.05F, .05F);
        round_to_bf16(conv_host[r]);
        round_to_bf16(state_host[r]);
        dx[r] = to_device_bf16(activation[r]);
        dc[r] = to_device_bf16(conv_host[r]);
        ds[r] = to_device_bf16(state_host[r]);
        snapshot_state[r] = to_device_bf16(state_host[r]);
        di[r] = to_device(initial_slots);
        db[r] = to_device(snapshot_slots);
        valid_count[r].resize(batch);
        for (int row = 0; row < batch; ++row) {
            valid_count[r][row] = r == 0 ? tokens :
                batch == 1 ? std::max(1, tokens - r) : (row + 2 * r) % (tokens + 1);
        }
        if (r != 0) {
            dv[r] = to_device(valid_count[r]);
            valid[r] = Tensor(dv[r].p, DType::I32, {batch});
        }
        record[r] = std::make_unique<GuardedBf16Tensor>(channels, columns);
        q[r] = std::make_unique<GuardedBf16Tensor>(query_rows, columns);
        k[r] = std::make_unique<GuardedBf16Tensor>(query_rows, columns);
        v[r] = std::make_unique<GuardedBf16Tensor>(value_rows, columns);
        z[r] = std::make_unique<GuardedBf16Tensor>(value_rows, columns);
        sq[r] = std::make_unique<GuardedBf16Tensor>(query_rows, columns);
        sk[r] = std::make_unique<GuardedBf16Tensor>(query_rows, columns);
        sv[r] = std::make_unique<GuardedBf16Tensor>(value_rows, columns);
        sz[r] = std::make_unique<GuardedBf16Tensor>(value_rows, columns);
        arenas[r] = std::make_unique<WorkspaceArena>(std::max<std::size_t>(bytes, 256));
        ws[r] = arenas[r].get();
        x[r] = Tensor(dx[r].p, DType::BF16, {hidden, tokens, batch});
        record_input[r] = x[r];
        if (test_fp16_image) {
            std::vector<__half> image(activation[r].size());
            std::transform(activation[r].begin(), activation[r].end(), image.begin(),
                           [](float value) { return __float2half_rn(value); });
            images[r] = DeviceBuffer(image.size() * sizeof(__half));
            images[r].copy_from_host(image.data(), image.size() * sizeof(__half));
            record_input[r] = Tensor(images[r].p, DType::FP16, {hidden, tokens, batch});
        }
        conv[r] = Tensor(dc[r].p, DType::BF16, {channels, 4});
        state[r] = Tensor(ds[r].p, DType::BF16, {channels, 3, slots});
        snapshot[r] = Tensor(snapshot_state[r].p, DType::BF16, {channels, 3, slots});
        initial[r] = Tensor(di[r].p, DType::I32, {batch});
        base[r] = Tensor(db[r].p, DType::I32, {batch});
        rec[r] = Tensor(record[r]->data(), DType::BF16, {channels, tokens, batch});
        query[r] = q[r]->tensor().view({query_rows, tokens, batch}); key[r] = k[r]->tensor().view({query_rows, tokens, batch});
        value[r] = v[r]->tensor().view({value_rows, tokens, batch}); gate[r] = z[r]->tensor().view({value_rows, tokens, batch});
        snapshot_query[r] = sq[r]->tensor().view({query_rows, tokens, batch}).view({query_rows, tokens, batch}); snapshot_key[r] = sk[r]->tensor().view({query_rows, tokens, batch}).view({query_rows, tokens, batch});
        snapshot_value[r] = sv[r]->tensor().view({value_rows, tokens, batch}).view({value_rows, tokens, batch}); snapshot_gate[r] = sz[r]->tensor().view({value_rows, tokens, batch}).view({value_rows, tokens, batch});
        w[r] = weights[r]->view();
        w[r].volta_fp32_scale = fast;
        if (published) {
            auto& rank = handoff_rank[r];
            // Zero projection contributions preserve the seeded rank-zero residual.
            // This gives the standalone norm and the published consumer the same input.
            rank.down_weight = std::make_unique<DevicePackedWeight>(
                quantized_weight::make_patterned_weight(QType::NVFP4, hidden, down_input_rows,
                                                        2311U + r, options), true);
            down_weight[r] = rank.down_weight->view();
            down_weight[r].volta_fp32_scale = true;
            rank.zero = to_device_bf16(std::vector<float>(down_input_rows * tokens));
            rank.residual = to_device_bf16(make_bf16_activation(hidden, tokens, 2321U));
            rank.staging = DeviceBuffer((Ranks == 4 ? 4 : 1) * columns * hidden * sizeof(std::uint16_t));
            std::vector<float> norm_weight(hidden);
            fill_uniform(norm_weight, 2331U, -.75F, .75F);
            round_to_bf16(norm_weight);
            rank.gamma = to_device_bf16(norm_weight);
            rank.normalized = DeviceBuffer(columns * hidden * sizeof(std::uint16_t));
            zero[r] = Tensor(rank.zero.p, DType::BF16, {down_input_rows, tokens});
            residual[r] = Tensor(rank.residual.p, DType::BF16, {hidden, tokens});
            staging[r] = Tensor(rank.staging.p, DType::BF16, {hidden, tokens, Ranks == 4 ? 4 : 1});
            gamma[r] = Tensor(rank.gamma.p, DType::BF16, {hidden});
            normalized[r] = Tensor(rank.normalized.p, DType::BF16, {hidden, tokens});
            rank.control_host = make_bf16_activation(hidden, 2 * control_heads, 2341U + r);
            rank.log_host.resize(control_heads);
            rank.bias_host.resize(control_heads);
            fill_uniform(rank.log_host, 2351U + r, -2.0F, 1.0F);
            fill_uniform(rank.bias_host, 2361U + r, -1.0F, 1.0F);
            rank.control = to_device_bf16(rank.control_host);
            rank.log = to_device(rank.log_host);
            rank.bias = to_device(rank.bias_host);
            rank.g = DeviceBuffer(control_heads * tokens * sizeof(float));
            rank.beta = DeviceBuffer(control_heads * tokens * sizeof(float));
            controls[r] = {control_weight(rank.control, control_heads),
                           Tensor(rank.log.p, DType::FP32, {control_heads}),
                           Tensor(rank.bias.p, DType::FP32, {control_heads}),
                           Tensor(rank.g.p, DType::FP32, {control_heads, tokens}),
                           Tensor(rank.beta.p, DType::FP32, {control_heads, tokens})};
            CUDA_CHECK(cudaDeviceSynchronize());
            ops::rmsnorm(residual[r], gamma[r], norm_eps, true, x[r], ec.dev[r]->stream);
            ec.dev[r]->synchronize();
            const auto bits = from_device<std::uint16_t>(x[r].data, hidden * tokens);
            std::transform(bits.begin(), bits.end(), activation[r].begin(), bf16_to_f32);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    const auto run = [&](const ops::GdnInputNormHandoff* handoff) {
        ops::gdn_input_proj_conv_record_column_parallel(record_input, w, conv, state, valid, initial,
            rec, query, key, value, gate, ops::LinearPolicy::A16Only, ws, ec, handoff);
    };
    if (published) {
        const ops::ReplicatedRmsNorm norm{.weight = gamma, .output = normalized, .eps = norm_eps,
            .unit_offset = true, .fp16_image = record_input, .defer_to_projection = true};
        const ops::GdnInputNormHandoff handoff{residual, norm, *published,
            tokens == 5 ? std::span<const ops::GdnRecordControl>(controls) : std::span<const ops::GdnRecordControl>{}};
        ops::linear_add_row_parallel(zero, down_weight, residual, staging,
                                     ops::LinearPolicy::A16Only, ws, ec, *published, &norm);
        run(&handoff);
    } else {
        run(nullptr);
    }
    ops::gdn_input_proj_conv_snapshot_column_parallel(x, w, conv, snapshot, valid, initial,
        base, snapshot_query, snapshot_key, snapshot_value, snapshot_gate,
        ops::LinearPolicy::A16Only, ws, ec);
    int failures = 0;
    for (int r = 0; r < Ranks; ++r) {
        CUDA_CHECK(cudaSetDevice(ec.dev[r]->device));
        ec.dev[r]->synchronize();
        const std::string label = "TP" + std::to_string(Ranks) + " GDN record rank=" + std::to_string(r) +
            " T=" + std::to_string(tokens) + " B=" + std::to_string(batch) + " fast=" + std::to_string(fast);
        if (published) {
            const auto& rank = handoff_rank[r];
            failures += verify_exact(label.c_str(),
                from_device<std::uint16_t>(rank.normalized, hidden * tokens), bf16_bits(activation[r]));
            if (tokens == 5) failures += check_control(label + " published", activation[r], rank.control_host,
                                      rank.log_host, rank.bias_host, rank.g, rank.beta, control_heads);
        }
        const ReductionCriterion criterion{3.15e-3, 4.0e-3, 3.2e-3};
        const auto record_values = record[r]->values();
        for (auto section : {std::array{0, query_rows}, std::array{query_rows, query_rows},
                             std::array{2 * query_rows, value_rows}}) {
            const GuardedBf16Tensor* output = section[0] == 0 ? q[r].get() :
                section[0] == query_rows ? k[r].get() : v[r].get();
            const auto actual = output->values();
            const auto actual_bits = output->bits();
            std::vector<double> expected, observed, expected_record, observed_record;
            for (int batch_row = 0; batch_row < batch; ++batch_row) {
                const int valid = valid_count[r][batch_row];
                for (int t = valid; t < tokens; ++t) {
                    const int column = batch_row * tokens + t;
                    if (!std::all_of(actual_bits.begin() + column * section[1],
                                     actual_bits.begin() + (column + 1) * section[1],
                                     [](std::uint16_t bits) { return bits == 0; })) {
                        std::cerr << label << ": masked output is not exact zero\n";
                        ++failures;
                    }
                }
                for (int local : sampled_rows(section[1])) {
                    const int row = section[0] + local;
                    double history[3];
                    for (int h = 0; h < 3; ++h) {
                        history[h] = state_host[r][(initial_slots[batch_row] * 3 + h) * channels + row];
                    }
                    for (int t = 0; t < tokens; ++t) {
                        const int column = batch_row * tokens + t;
                        const double projected = quantized_weight::dot_fp64(
                            weights[r]->host, row, activation[r].data() + column * hidden, hidden);
                        double result = 0.0;
                        if (t < valid) {
                            const double represented = bf16_to_f32(
                                f32_to_bf16(static_cast<float>(projected)));
                            double sum = conv_host[r][3 * channels + row] * represented;
                            for (int h = 0; h < 3; ++h) {
                                sum += conv_host[r][h * channels + row] * history[h];
                            }
                            result = sum / (1.0 + std::exp(-sum));
                            history[0] = history[1]; history[1] = history[2]; history[2] = represented;
                            expected_record.push_back(projected);
                            observed_record.push_back(record_values[column * channels + row]);
                        }
                        expected.push_back(result);
                        observed.push_back(actual[column * section[1] + local]);
                    }
                }
            }
            failures += compare(label + " conv", observed, expected, criterion);
            failures += compare(label + " record", observed_record, expected_record, criterion);
        }
        failures += compare(label + " z", gather_rows(z[r]->values(), value_rows, 0,
            value_rows, columns), projection_oracle(weights[r]->host, channels,
            value_rows, activation[r], hidden, columns), criterion);
        for (const auto pair : {std::pair{q[r].get(), sq[r].get()},
                               std::pair{k[r].get(), sk[r].get()},
                               std::pair{v[r].get(), sv[r].get()},
                               std::pair{z[r].get(), sz[r].get()}}) {
            if (pair.first->bits() != pair.second->bits()) {
                std::cerr << label << ": composed and fused output bits differ\n";
                ++failures;
            }
            failures += pair.first->verify_guards(label);
            failures += pair.first->verify_fully_written(label);
        }
        const auto history = from_device<std::uint16_t>(snapshot_state[r],
                                                       state_host[r].size());
        const auto bits = record[r]->bits();
        for (int batch_row = 0; batch_row < batch; ++batch_row) {
            for (int t = 0; t < valid_count[r][batch_row]; ++t) {
                const int column = batch_row * tokens + t;
                const int slot = snapshot_slots[batch_row] + t;
                if (!std::equal(bits.begin() + column * channels,
                                bits.begin() + (column + 1) * channels,
                                history.begin() + (slot * 3 + 2) * channels)) {
                    std::cerr << label << ": record and snapshot newest history differ\n";
                    ++failures;
                }
            }
        }
        failures += record[r]->verify_guards(label);
        failures += verify_preserved(label, ds[r], bf16_bits(state_host[r]));
        failures += verify_preserved(label, dx[r], bf16_bits(activation[r]));
        failures += weights[r]->verify_preserved(label);
        if (ws[r]->used() != 0 || ws[r]->peak_used() > bytes) { ++failures; }
    }
    return failures;
}
// The represented norm image is public FP16; the independent projection oracle
// decodes original NVFP4 codes/scales, while the norm itself is checked in FP64.
int run_attention_published_tp2(const ExecutionContext& ec, const ops::PeerEvents& events,
                                int tokens) {
    constexpr int hidden = 5120, down_k = 3072;
    constexpr float eps = 1e-6F;
    struct Rank {
        std::unique_ptr<DevicePackedWeight> down, projection;
        DeviceBuffer zero, residual, staging, gamma, image;
        std::array<std::unique_ptr<GuardedBf16Tensor>, 4> output;
        std::vector<float> residual_host, gamma_host;
        std::unique_ptr<WorkspaceArena> workspace;
    };
    std::array<Rank, 2> storage;
    std::array<Tensor, 2> zero, residual, staging, gamma, image, q, gate, k, v;
    std::array<Weight, 2> down, projection;
    std::array<WorkspaceArena*, 2> work;
    const auto bytes = std::max(
        ops::linear_add_workspace_capacity_bytes(QType::NVFP4, hidden, down_k,
            ops::LinearPolicy::A16Only, tokens, tokens),
        ops::attn_input_proj_column_parallel_workspace_capacity_bytes(QType::NVFP4,
            ops::LinearPolicy::A16Only, tokens, tokens, 2));
    for (int rank = 0; rank < 2; ++rank) {
        CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device));
        auto& r = storage[rank];
        quantized_weight::PatternedWeightOptions options;
        options.weight_scale_divisor = .125F;
        options.input_scale_divisor = 3.5F;
        r.down = std::make_unique<DevicePackedWeight>(quantized_weight::make_patterned_weight(
            QType::NVFP4, hidden, down_k, 2501U + rank, options), true);
        r.projection = std::make_unique<DevicePackedWeight>(quantized_weight::make_patterned_weight(
            QType::NVFP4, 7168, hidden, 2511U + rank, options), true);
        down[rank] = r.down->view(); down[rank].volta_fp32_scale = true;
        projection[rank] = r.projection->view(); projection[rank].volta_fp32_scale = true;
        r.residual_host = make_bf16_activation(hidden, tokens, 2521U);
        r.gamma_host.resize(hidden);
        fill_uniform(r.gamma_host, 2531U, -.75F, .75F); round_to_bf16(r.gamma_host);
        r.zero = to_device_bf16(std::vector<float>(down_k * tokens));
        r.residual = to_device_bf16(r.residual_host);
        r.gamma = to_device_bf16(r.gamma_host);
        r.staging = DeviceBuffer(2ULL * hidden * tokens);
        r.image = DeviceBuffer(2ULL * hidden * tokens);
        zero[rank] = Tensor(r.zero.p, DType::BF16, {down_k, tokens});
        residual[rank] = Tensor(r.residual.p, DType::BF16, {hidden, tokens});
        staging[rank] = Tensor(r.staging.p, DType::BF16, {hidden, tokens});
        gamma[rank] = Tensor(r.gamma.p, DType::BF16, {hidden});
        image[rank] = Tensor(r.image.p, DType::FP16, {hidden, tokens});
        for (int i = 0; i < 4; ++i) {
            r.output[i] = std::make_unique<GuardedBf16Tensor>(i < 2 ? 3072 : 512, tokens);
        }
        q[rank] = r.output[0]->tensor(); gate[rank] = r.output[1]->tensor();
        k[rank] = r.output[2]->tensor(); v[rank] = r.output[3]->tensor();
        r.workspace = std::make_unique<WorkspaceArena>(std::max<std::size_t>(bytes, 256));
        work[rank] = r.workspace.get();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    const ops::ReplicatedRmsNorm norm{.weight = gamma, .output = image,
        .eps = eps, .unit_offset = true, .defer_to_projection = true};
    const ops::AttnInputNormHandoff handoff{residual, norm, &events};
    ops::linear_add_row_parallel(zero, down, residual, staging,
        ops::LinearPolicy::A16Only, work, ec, events, &norm);
    ops::attn_input_proj_column_parallel(image, projection, q, gate, k, v,
        ops::LinearPolicy::A16Only, work, ec, &handoff);
    int failures = 0;
    for (int rank = 0; rank < 2; ++rank) {
        CUDA_CHECK(cudaSetDevice(ec.dev[rank]->device)); ec.dev[rank]->synchronize();
        auto& r = storage[rank];
        const auto bits = from_device<std::uint16_t>(r.image, hidden * tokens);
        std::vector<float> input(bits.size());
        std::vector<double> actual(bits.size()), expected(bits.size());
        for (int token = 0; token < tokens; ++token) {
            double ss = 0;
            for (int row = 0; row < hidden; ++row) {
                const double x = r.residual_host[token * hidden + row]; ss += x * x;
            }
            const double inv = 1.0 / std::sqrt(ss / hidden + double(eps));
            for (int row = 0; row < hidden; ++row) {
                const auto i = token * hidden + row;
                input[i] = quantized_weight::detail::f16_to_f32(bits[i]); actual[i] = input[i];
                expected[i] = r.residual_host[i] * inv * (1.0 + r.gamma_host[row]);
            }
        }
        const auto label = "TP2 published attention T=" + std::to_string(tokens);
        failures += compare(label + " norm FP64", actual, expected, {1.85e-3, 1e-5, 1.0 / 256});
        for (const auto section : {std::array{0, 3072, 0}, std::array{3584, 3072, 1},
                                   std::array{3072, 512, 2}, std::array{6656, 512, 3}}) {
            auto& output = *r.output[section[2]];
            failures += compare(label, gather_rows(output.values(), section[1], 0, section[1], tokens),
                projection_oracle(r.projection->host, section[0], section[1], input, hidden, tokens),
                {1.0 / 256, 1.0 / 256, 2.0 / 256});
            failures += output.verify_guards(label);
            failures += output.verify_fully_written(label);
        }
        failures += r.projection->verify_preserved(label);
    }
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    const bool nvfp4_decode = argc == 2 && std::string_view(argv[1]) == "--nvfp4-decode";
    const bool tp2_published = argc == 2 && std::string_view(argv[1]) == "--tp2-published";
    const bool controls_only = argc == 2 && std::string_view(argv[1]) == "--controls-only";
    const bool gdn_decode = argc == 2 && std::string_view(argv[1]) == "--gdn-decode";
    if (argc != 1 && !nvfp4_decode && !controls_only && !gdn_decode && !tp2_published) { return 2; }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < (tp2_published ? 2 : 4)) {
        std::cout << "SKIP: four CUDA devices required\n";
        return 77;
    }
    try {
        ExecutionContext ec(tp2_published ? std::vector<int>{0, 1} : std::vector<int>{0, 1, 2, 3});
        int failures = 0;
        if (tp2_published) {
            if (!ops::enable_peer_access(ec)) return 77;
            const ops::PeerEvents events(ec, true);
            for (int tokens : {5, 6, 8}) {
                failures += run_record<2>(ec, tokens, true, 1, &events);
                failures += run_attention_published_tp2(ec, events, tokens);
            }
            std::cout << (failures ? "FAIL" : "OK") << " TP2 published GDN FP64/state checks\n";
            return failures ? 1 : 0;
        }
        if (gdn_decode) {
            for (bool fast : {false, true}) {
                for (int tokens : {1, 2, 4, 5, 6, 8}) {
                    failures += run_projection(ec, QType::NVFP4, tokens, true, fast);
                    if (tokens >= 2) { failures += run_record(ec, tokens, fast); }
                }
                failures += run_record(ec, 5, fast, 8);
            }
            if (std::all_of(ec.dev.begin(), ec.dev.begin() + ec.device_count, [](const auto& dev) {
                    return dev->sm() == 70 && dev->props.cooperativeLaunch &&
                           dev->props.multiProcessorCount >= 80;
                }) && ops::enable_peer_access(ec)) {
                const ops::PeerEvents events(ec, true);
                failures += run_record(ec, 5, true, 1, &events);
            }
            std::cout << (failures ? "FAIL" : "OK")
                      << " TP4 prepacked GDN projection/record (FP64 and composed checks)\n";
            return failures ? 1 : 0;
        }
        if (nvfp4_decode) {
            for (bool fast : {false, true}) {
                for (int tokens : {1, 4, 5, 6}) {
                    failures += run_projection(ec, QType::NVFP4, tokens, true, fast);
                    failures += run_attention(ec, QType::NVFP4, tokens, true, fast);
                }
            }
            std::cout << (failures ? "FAIL" : "OK")
                      << " TP4 prepacked NVFP4 normal/fast decode projections\n";
            return failures ? 1 : 0;
        }
        for (const int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9, 40, 128, 2560}) {
            failures += run_control(ec, tokens);
        }
        if (controls_only) {
            std::cout << (failures ? "FAIL" : "OK")
                      << " TP4 BF16 controls (independent FP64 oracle)\n";
            return failures ? 1 : 0;
        }
        for (const auto type : {QType::NVFP4, QType::FP8_E4M3FN_ROW_BF16S,
                                QType::FP8_E4M3FN_BLOCK128_BF16S}) {
            for (const int tokens : {1, 4, 128}) {
                failures += run_projection(ec, type, tokens);
                failures += run_attention(ec, type, tokens);
            }
        }
        std::cout << (failures ? "FAIL" : "OK") << " four-rank GDN/attention projection\n";
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
