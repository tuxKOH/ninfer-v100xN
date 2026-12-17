#include "ninfer/ops/grouped_sparse_index.h"
#include "ninfer/ops/gqa_attention.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ops/op_tester.h"
#include "ops/a16_host.h"

#include <cmath>
#include <numeric>

using namespace ninfer;
using namespace ninfer::test;
namespace {
int run_short_attention(int tokens,bool index_queries=true,bool multimodal=false,
                        int heads=4,bool sparse=false,bool history_only=false) {
    constexpr float eps = 1e-6F, theta = 10000000.F;
    constexpr auto fp16 = DType::FP16;
    constexpr int groups = 1027;
    std::vector<float> query_gate(tokens * heads * 512), key(tokens * 256), index(tokens * 640), history(384);
    std::vector<float> q_weight(256), k_weight(256), iq_weight(128), ik_weight(128);
    int seed = 710;
    for (auto* image : {&query_gate, &key, &index, &history}) {
        fill_uniform(*image, seed++, -4, 4);
        round_to_a16(*image, true);
    }
    for (auto* image : {&q_weight, &k_weight, &iq_weight, &ik_weight}) {
        fill_uniform(*image, seed++, -.4F, .4F);
        round_to_a16(*image, false);
    }
    auto dq = to_device_a16(query_gate, true), dk = to_device_a16(key, true);
    auto di = to_device_a16(index, true), dh = to_device_a16(history, true);
    auto qw = to_device_a16(q_weight, false), kw = to_device_a16(k_weight, false);
    auto iqw = to_device_a16(iq_weight, false), ikw = to_device_a16(ik_weight, false);
    std::vector<int> positions(tokens);
    auto dp = to_device(positions);
    auto ds = to_device(std::vector<int>{0});
    constexpr int prompt_tokens = 7, delta = -2;
    std::vector<int> axes_words(prompt_tokens * 3);
    for (int t = 0; t < prompt_tokens; ++t) {
        axes_words[t * 3] = t / 2;
        axes_words[t * 3 + 1] = t / 2 + 2 + t % 2;
        axes_words[t * 3 + 2] = t / 2 + 4 - t % 2;
    }
    const auto prompt_axes = to_device(axes_words);
    const auto extent = to_device(std::vector<int>{prompt_tokens, delta});
    const Tensor axis_table(prompt_axes.p, DType::I32, {3, prompt_tokens});
    const Tensor prompt_extent(extent.p, DType::I32, {2});
    auto position = Tensor(dp.p, DType::I32, {tokens});
    const auto start_position = Tensor(ds.p, DType::I32, {1});
    GuardedDeviceBuffer rope(ops::short_indexed_attention_rope_bytes(tokens));
    const DeviceSpan rope_image{rope.data(), rope.bytes()};
    GuardedDeviceBuffer q(tokens * heads * 512), gate(q.bytes()), k(tokens * 512);
    GuardedDeviceBuffer iq(tokens * 1024), records(tokens * 256), cache(groups * 256);
    const std::vector<std::uint16_t> untouched_index_query(tokens * 512, 0x427c);
    iq.copy_from_host(untouched_index_query.data(), iq.bytes());
    GuardedDeviceBuffer previous_cache(cache.bytes()), compressed(tokens * 256);
    GuardedDeviceBuffer normal(tokens * 256), grouped_positions(tokens * (multimodal ? 3 : 1) * sizeof(int));
    GuardedDeviceBuffer rotary_positions(tokens * 3 * sizeof(int));
    const ops::ShortIndexedAttentionInput input{
        Tensor(dq.p, fp16, {512, heads, tokens}), Tensor(dk.p, fp16, {256, 1, tokens}),
        Tensor(di.p, fp16, {640, tokens}), Tensor(dh.p, fp16, {128, 3}),
        position, rope_image};
    const ops::ShortIndexedAttentionNorms norms{
        Tensor(qw.p, DType::BF16, {256}), Tensor(kw.p, DType::BF16, {256}),
        Tensor(iqw.p, DType::BF16, {128}), Tensor(ikw.p, DType::BF16, {128})};
    const ops::ShortIndexedAttentionOutput output{
        Tensor(q.data(), fp16, {256, heads, tokens}), Tensor(gate.data(), fp16, {256, heads, tokens}),
        Tensor(k.data(), fp16, {256, 1, tokens}), index_queries ? Tensor(iq.data(), fp16, {128, 4, tokens}) : Tensor{},
        Tensor(records.data(), fp16, {128, tokens}), Tensor(cache.data(), fp16, {128, groups})};
    constexpr int logical_pages=65,page_size=kPagedKVPageSize;
    const int pages=sparse?4:logical_pages;
    std::vector<int> table(logical_pages);
    std::iota(table.rbegin(), table.rend(), 0);
    auto page_table = to_device(table);
    auto cache_view = [&](GuardedDeviceBuffer& keys, GuardedDeviceBuffer& values,
                          GuardedDeviceBuffer& key_scales, GuardedDeviceBuffer& value_scales) {
        return PagedKVLayerView{
            Tensor(keys.data(), DType::I8, {256, page_size, 1, pages}),
            Tensor(values.data(), DType::I8, {256, page_size, 1, pages}),
            Tensor(key_scales.data(), fp16, {4, page_size, 1, pages}),
            Tensor(value_scales.data(), fp16, {4, page_size, 1, pages}),
            Tensor(page_table.p, DType::I32, {logical_pages}), 256, 1, DType::I8, 64};
    };
    GuardedDeviceBuffer appended_key(256 * page_size * pages), appended_value(appended_key.bytes()),
        appended_key_scales(4 * page_size * pages * 2), appended_value_scales(appended_key_scales.bytes());
    GuardedDeviceBuffer reference_key(appended_key.bytes()), reference_value(appended_value.bytes()),
        reference_key_scales(appended_key_scales.bytes()), reference_value_scales(appended_value_scales.bytes());
    constexpr int mirror_tokens=2560;
    constexpr int mirror_plane=mirror_tokens*256;
    GuardedDeviceBuffer mirror_storage(2*mirror_plane*sizeof(std::uint16_t));
    const Tensor mirror(mirror_storage.data(),DType::FP16,{256,mirror_tokens,2});
    auto appended = cache_view(appended_key, appended_value, appended_key_scales, appended_value_scales);
    const auto reference = cache_view(reference_key, reference_value, reference_key_scales, reference_value_scales);
    GuardedDeviceBuffer compact_indices(logical_pages*sizeof(int)),compact_table(logical_pages*sizeof(int));
    if(sparse){
        appended.read_indices=Tensor(compact_indices.data(),DType::I32,{logical_pages});
        appended.read_table=Tensor(compact_table.data(),DType::I32,{logical_pages});
        appended.read_capacity=pages*page_size;
    }
    const bool dense=heads==4 && !sparse && !history_only;
    auto source = input;
    auto destination = output;
    if (history_only) {
        source.query_gate = Tensor{};
        destination.query = destination.gate = Tensor{};
        const std::vector<std::uint16_t> poison(q.bytes()/2, 0xffff);
        q.copy_from_host(poison.data(), q.bytes());
        gate.copy_from_host(poison.data(), gate.bytes());
    }
    auto legacy_cache = Tensor(previous_cache.data(), fp16, {128, groups});
    auto mean = Tensor(compressed.data(), fp16, {128, tokens});
    auto normalized_key = Tensor(normal.data(), fp16, {128, tokens});
    auto group_start = Tensor(grouped_positions.data(), DType::I32, {tokens, multimodal ? 3 : 1});
    auto rotary = Tensor(rotary_positions.data(), DType::I32, {tokens, 3});
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "short preparation stream");
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "short preparation capture");
    if (multimodal) {
        Tensor unused_rotary, unused_grouped;
        ops::stage_multimodal_indexed_attention_positions(start_position, 1, axis_table,
            prompt_extent, theta, position, unused_rotary, unused_grouped, rope_image, stream);
    } else {
        ops::stage_short_indexed_attention_positions(start_position, 1, theta, position, rope_image, stream);
    }
    ops::prepare_short_indexed_attention(source,norms,eps,destination,input.key,appended,stream,
                                         dense?mirror:Tensor{});
    cuda_check(cudaStreamEndCapture(stream, &graph), "short preparation end");
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "short preparation instantiate");

    int failures = 0;
    const auto rotary_position = [&](int logical, int axis) {
        if (!multimodal) return logical;
        return logical < prompt_tokens ? axes_words[logical * 3 + axis] : logical + delta;
    };
    const auto check = [&](const char* label, const GuardedDeviceBuffer& buffer,
                           const std::vector<std::uint16_t>& expected) {
        std::vector<std::uint16_t> actual(expected.size());
        buffer.copy_to_host(actual.data(), buffer.bytes());
        failures += verify_exact(label, actual, expected);
        failures += buffer.verify_guards(label);
    };
    const auto normalized_rotated = [&](const float* x, const std::vector<float>& weight, int pos,
                                        std::uint16_t* bits) {
        const int dim = static_cast<int>(weight.size());
        double square_sum = 0;
        for (int d = 0; d < dim; ++d) square_sum += static_cast<double>(x[d]) * x[d];
        const double inverse = 1. / std::sqrt(square_sum / dim + eps);
        std::vector<double> normalized(dim);
        for (int d = 0; d < dim; ++d)
            normalized[d] = static_cast<_Float16>(x[d] * inverse * (1. + weight[d]));
        for (int d = 0; d < 32; ++d) {
            const double phase = rotary_position(pos, d % 3) * std::pow(static_cast<double>(theta), -d / 32.);
            const double cosine = std::cos(phase), sine = std::sin(phase);
            bits[d] = std::bit_cast<std::uint16_t>(
                static_cast<_Float16>(normalized[d] * cosine - normalized[d + 32] * sine));
            bits[d + 32] = std::bit_cast<std::uint16_t>(
                static_cast<_Float16>(normalized[d] * sine + normalized[d + 32] * cosine));
        }
        for (int d = 64; d < dim; ++d) bits[d] = a16_bits(static_cast<float>(normalized[d]), true);
    };
    for (int start : {1, 2, 3, 4, 63, 2558, 2559, 2560, 4095}) {
        for (int t = 0; t < tokens; ++t) positions[t] = start + t;
        const int before_offset = start - 1;
        ds.copy_from_host(&before_offset, sizeof(before_offset));
        if(sparse){
            std::fill(table.begin(),table.end(),-1);
            std::vector<int> indices(logical_pages,-1),compact(logical_pages);
            int count=0;
            for(int page=positions.front()/page_size;page<=positions.back()/page_size;++page){
                const int physical=(start+3+count)%pages;
                indices[page]=count;
                table[page]=physical;
                compact[count++]=physical;
            }
            std::fill(compact.begin()+count,compact.end(),compact[count-1]);
            page_table.copy_from_host(table.data(),table.size()*sizeof(int));
            compact_indices.copy_from_host(indices.data(),indices.size()*sizeof(int));
            compact_table.copy_from_host(compact.data(),compact.size()*sizeof(int));
        }
        for (auto& value : index) value = -value;
        std::vector<std::uint16_t> index_words(index.size());
        for (std::size_t i = 0; i < index.size(); ++i) index_words[i] = a16_bits(index[i], true);
        di.copy_from_host(index_words.data(), index_words.size() * sizeof(std::uint16_t));
        std::vector<std::uint16_t> bank(groups * 128, 0x3e80);
        cache.copy_from_host(bank.data(), cache.bytes());
        previous_cache.copy_from_host(bank.data(), previous_cache.bytes());
        for (auto* buffer : {&appended_key, &appended_value, &appended_key_scales, &appended_value_scales,
                             &reference_key, &reference_value, &reference_key_scales, &reference_value_scales})
            cuda_check(cudaMemsetAsync(buffer->data(), 0x93, buffer->bytes(), stream), "reset paged KV");
        cuda_check(cudaMemsetAsync(mirror.data,0xa5,mirror.bytes(),stream),"poison dense mirror");
        cuda_check(cudaGraphLaunch(exec, stream), "short preparation replay");
        ops::gqa_kv_append(output.key, input.key, input.positions, reference, stream);
        ops::four_key_mean(output.index_records, input.history, mean, stream);
        ops::rmsnorm(mean, norms.index_key, eps, true, normalized_key, stream);
        if (multimodal) {
            ops::stage_multimodal_indexed_attention_positions(start_position, 1, axis_table,
                prompt_extent, theta, position, rotary, group_start, {}, stream);
        } else {
            ops::four_key_group_positions(input.positions, group_start, stream);
        }
        auto rotated = normalized_key.view({128, 1, tokens});
        ops::rope(group_start, 64, theta, rotated, stream);
        ops::compressed_key_store(normalized_key, input.positions, legacy_cache, stream);
        cuda_synchronize(stream);
        failures += verify_exact("short attention staged positions", from_device<int>(dp.p, tokens), positions);
        failures += rope.verify_guards("short attention RoPE image");
        if (multimodal) {
            std::vector<int> expected_rotary(tokens * 3), expected_groups(tokens * 3);
            for (int axis = 0; axis < 3; ++axis) for (int t = 0; t < tokens; ++t) {
                expected_rotary[axis * tokens + t] = rotary_position(positions[t], axis);
                expected_groups[axis * tokens + t] = rotary_position(positions[t] & ~3, axis);
            }
            failures += verify_exact("QSA prompt and generated MRoPE axes",
                from_device<int>(rotary_positions.data(), expected_rotary.size()), expected_rotary);
            failures += verify_exact("QSA group-first MRoPE axes across frontier",
                from_device<int>(grouped_positions.data(), expected_groups.size()), expected_groups);
            failures += rotary_positions.verify_guards("QSA rotary positions");
            failures += grouped_positions.verify_guards("QSA grouped rotary positions");
        }

        std::vector<std::uint16_t> query_bits(tokens * heads * 256, 0xffff), gate_bits(query_bits.size(), 0xffff);
        std::vector<std::uint16_t> key_bits(tokens * 256), index_bits(tokens * 512), raw_bits(tokens * 128);
        for (int t = 0; t < tokens; ++t) {
            const int position = positions[t];
            normalized_rotated(&key[t * 256], k_weight, position, &key_bits[t * 256]);
            for (int h = 0; !history_only && h < heads; ++h) {
                const int query_start=(t*heads+h)*512;
                const int output_start=(t*heads+h)*256;
                normalized_rotated(&query_gate[query_start], q_weight, position,
                                   &query_bits[output_start]);
                for (int d = 0; d < 256; ++d)
                    gate_bits[output_start + d] = a16_bits(query_gate[query_start + 256 + d], true);
            }
            for(int h=0;h<4;++h)
                normalized_rotated(&index[t*640+h*128],iq_weight,position,&index_bits[(t*4+h)*128]);
            for (int d = 0; d < 128; ++d) raw_bits[t * 128 + d] = index_words[t * 640 + 512 + d];
            if (position % 4 == 3) {
                float mean[128];
                for (int d = 0; d < 128; ++d) {
                    double sum = 0;
                    for (int p = t - 3; p <= t; ++p)
                        sum += p < 0 ? history[(p + 3) * 128 + d] : index[p * 640 + 512 + d];
                    mean[d] = static_cast<_Float16>(sum / 4.);
                }
                normalized_rotated(mean, ik_weight, position - 3, &bank[position / 4 * 128]);
            }
        }
        check("short attention query", q, query_bits);
        check("short attention gate", gate, gate_bits);
        check("short attention key", k, key_bits);
        for (auto [packed, standalone] : {std::pair{&appended_key, &reference_key},
                                          {&appended_value, &reference_value},
                                          {&appended_key_scales, &reference_key_scales},
                                          {&appended_value_scales, &reference_value_scales}}) {
            std::vector<std::uint8_t> actual(packed->bytes()), expected(standalone->bytes());
            packed->copy_to_host(actual.data(), actual.size());
            standalone->copy_to_host(expected.data(), expected.size());
            failures += verify_exact("short attention exact KV write and untouched pages", actual, expected);
            failures += packed->verify_guards("short attention paged KV");
        }
        check("short attention index query", iq, index_queries ? index_bits : untouched_index_query);
        check("short attention raw index keys", records, raw_bits);
        std::vector<std::uint16_t> expected_mirror(2*mirror_plane,0xa5a5);
        if(dense)for(int plane=0;plane<2;++plane) {
            const auto& cache_codes=plane==0?reference_key:reference_value;
            const auto& cache_scales=plane==0?reference_key_scales:reference_value_scales;
            const auto codes=from_device<std::int8_t>(cache_codes.data(),cache_codes.bytes());
            const auto scales=from_device<std::uint16_t>(cache_scales.data(),cache_scales.bytes()/2);
            for(int position:positions){
                if(position>=mirror_tokens)continue;
                const int cache_row=table[position/page_size]*page_size+position%page_size;
                for(int column=0;column<256;++column) {
                    const float scale=a16_float(scales[cache_row*4+column/64],true);
                    expected_mirror[plane*mirror_plane+position*256+column]=
                        a16_bits(static_cast<float>(codes[cache_row*256+column])*scale,true);
                }
            }
        }
        check("short preparation exact original Q8 mirror and untouched rows",mirror_storage,expected_mirror);
        std::vector<std::uint16_t> legacy_bank(bank.size()), actual_bank(bank.size());
        previous_cache.copy_to_host(legacy_bank.data(), previous_cache.bytes());
        cache.copy_to_host(actual_bank.data(), cache.bytes());
        check("short attention complete and untouched groups against standalone Ops", cache, legacy_bank);
        std::vector<double> actual, expected;
        for (int position : positions) {
            if (position % 4 != 3) continue;
            const int first = (position / 4) * 128;
            for (int d = 0; d < 128; ++d) {
                actual.push_back(a16_float(actual_bank[first + d], true));
                expected.push_back(a16_float(bank[first + d], true));
            }
        }
        if (!expected.empty())
            failures += verify_pointwise("short attention compressed keys against FP64",
                                         actual, expected, {1e-6, .001});
    }
    cuda_check(cudaGraphExecDestroy(exec), "short preparation exec destroy");
    cuda_check(cudaGraphDestroy(graph), "short preparation graph destroy");
    cuda_check(cudaStreamDestroy(stream), "short preparation stream destroy");
    return failures;
}

// The scalar path above checks the FP64 formula and represented KV.
// Check the complete packed state against that path, including all unused
// rows, changed positions and distinct per-lane logical page maps.
int run_short_batch(bool dense) {
    constexpr int lanes=8, tokens=8, pages=65, page_size=kPagedKVPageSize;
    constexpr int groups=pages*page_size/4;
    constexpr float eps=1.e-6F, theta=10000000.F;
    constexpr auto fp16=DType::FP16;
    using Batch=std::array<ops::ShortIndexedAttentionLane,lanes>;
    Batch batch, reference;
    DeviceArena inputs(1U<<20);
    GuardedDeviceBuffer packed(lanes*(dense?6U:3U)*(1U<<20)), scalar(packed.bytes());
    DeviceArena outputs(DeviceSpan{packed.data(),packed.bytes()});
    DeviceArena expected(DeviceSpan{scalar.data(),scalar.bytes()});
    int seed=614;
    auto initialize=[&](Tensor x) {
        std::vector<float> values(x.numel());
        fill_uniform(values,seed++,-.75F,.75F);
        std::vector<std::uint16_t> words(x.numel());
        for(std::size_t j=0;j<values.size();++j)words[j]=a16_bits(values[j],x.dtype==fp16);
        cuda_check(cudaMemcpy(x.data,words.data(),x.bytes(),cudaMemcpyHostToDevice),"QSA batch image");
        return x;
    };
    const ops::ShortIndexedAttentionNorms norms{
        initialize(inputs.alloc(DType::BF16,{256})),initialize(inputs.alloc(DType::BF16,{256})),
        initialize(inputs.alloc(DType::BF16,{128})),initialize(inputs.alloc(DType::BF16,{128}))};
    auto starts=inputs.alloc(DType::I32,{lanes});
    for(int i=0;i<lanes;++i){
        const ops::ShortIndexedAttentionInput input{
            initialize(inputs.alloc(fp16,{512,4,tokens})),initialize(inputs.alloc(fp16,{256,1,tokens})),
            initialize(inputs.alloc(fp16,{640,tokens})),initialize(inputs.alloc(fp16,{128,3})),
            inputs.alloc(DType::I32,{tokens}),inputs.alloc_bytes(ops::short_indexed_attention_rope_bytes(tokens))};
        const auto value=initialize(inputs.alloc(fp16,{256,1,tokens}));
        const auto table=inputs.alloc(DType::I32,{pages});
        std::array<int,pages> map{};
        for(int j=0;j<pages;++j)map[j]=(pages-1-j+i*3)%pages;
        cuda_check(cudaMemcpy(table.data,map.data(),table.bytes(),cudaMemcpyHostToDevice),"QSA batch page map");
        const auto lane=[&](DeviceArena& arena){
            return ops::ShortIndexedAttentionLane{input,
                {arena.alloc(fp16,{256,4,tokens}),arena.alloc(fp16,{256,4,tokens}),
                 arena.alloc(fp16,{256,1,tokens}),dense?Tensor{}:arena.alloc(fp16,{128,4,tokens}),
                 arena.alloc(fp16,{128,tokens}),arena.alloc(fp16,{128,groups})},
                value,
                {arena.alloc(DType::I8,{256,page_size,1,pages}),arena.alloc(DType::I8,{256,page_size,1,pages}),
                 arena.alloc(fp16,{4,page_size,1,pages}),arena.alloc(fp16,{4,page_size,1,pages}),
                 table,256,1,DType::I8,64},
                dense?arena.alloc(fp16,{256,ops::kGqaShortDensePositionLimit,2}):Tensor{}};
        };
        batch[i]=lane(outputs);
        reference[i]=lane(expected);
    }
    int failures=0;
    auto invalid=batch;
    invalid.back().input.positions=invalid.back().input.positions.slice(0,0,7);
    try{
        ops::prepare_short_indexed_attention_batch(invalid,norms,eps,nullptr);
        ++failures;
    }catch(const std::invalid_argument&){}
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"QSA batch stream");
    cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"QSA batch capture");
    for(int i=0;i<lanes;++i){
        auto& x=batch[i].input;
        ops::stage_short_indexed_attention_positions(starts.slice(0,i,1),0,theta,x.positions,x.rope,stream);
    }
    ops::prepare_short_indexed_attention_batch(batch,norms,eps,stream);
    cuda_check(cudaStreamEndCapture(stream,&graph),"QSA batch capture end");
    cuda_check(cudaGraphInstantiate(&exec,graph,0),"QSA batch instantiate");
    for(int base:{57,dense?2545:4090}){
        std::array<int,lanes> positions{};
        for(int i=0;i<lanes;++i){
            positions[i]=base+i;
            initialize(batch[i].input.index);
        }
        cuda_check(cudaMemcpy(starts.data,positions.data(),starts.bytes(),cudaMemcpyHostToDevice),"QSA batch starts");
        cuda_check(cudaMemsetAsync(packed.data(),0x9a,outputs.used(),stream),"QSA batch poison");
        cuda_check(cudaMemsetAsync(scalar.data(),0x9a,expected.used(),stream),"QSA scalar poison");
        cuda_check(cudaGraphLaunch(exec,stream),"QSA batch replay");
        for(const auto& a:reference)
            ops::prepare_short_indexed_attention(a.input,norms,eps,a.output,a.value,a.cache,stream,a.dense_kv);
        cuda_synchronize(stream);
        failures+=verify_exact("C8 short QSA state and untouched rows",
            from_device<std::uint8_t>(packed.data(),outputs.used()),
            from_device<std::uint8_t>(scalar.data(),expected.used()));
        failures+=packed.verify_guards("C8 short QSA state");
    }
    cuda_check(cudaGraphExecDestroy(exec),"QSA batch exec destroy");
    cuda_check(cudaGraphDestroy(graph),"QSA batch graph destroy");
    cuda_check(cudaStreamDestroy(stream),"QSA batch stream destroy");
    return failures;
}

int run_proposal_history(int heads=4) {
    constexpr float eps = 1e-6F, theta = 10000000.F;
    constexpr int channels = 128, groups = 12;
    constexpr auto fp16 = DType::FP16;
    std::vector<float> query_gate(heads*512, 1.F), key(256, 1.F), index(640), history_words(384);
    std::vector<float> q_weight(256, 0.F), iq_weight(128, 0.F);
    auto query_data = to_device_a16(query_gate, true), key_data = to_device_a16(key, true);
    auto index_data = to_device_a16(index, true), committed_data = to_device_a16(history_words, true);
    auto q_weight_data = to_device_a16(q_weight, false), iq_weight_data = to_device_a16(iq_weight, false);
    auto start_data = to_device(std::vector<int>{0}), position_data = to_device(std::vector<int>{0});
    const Tensor start(start_data.p, DType::I32, {1});
    Tensor position(position_data.p, DType::I32, {1});
    GuardedDeviceBuffer rope(ops::short_indexed_attention_rope_bytes(1));
    GuardedDeviceBuffer q(heads*512), gate(heads*512), k(512), iq(1024), records(256),
        cache(groups * channels * 2), private_data(channels * 3 * 2);
    const Tensor committed(committed_data.p, fp16, {channels, 3});
    const Tensor private_history(private_data.data(), fp16, {channels, 3});
    ops::ShortIndexedAttentionInput input{
        Tensor(query_data.p, fp16, {512, heads, 1}), Tensor(key_data.p, fp16, {256, 1, 1}),
        Tensor(index_data.p, fp16, {640, 1}), committed, position, {rope.data(), rope.bytes()}};
    const ops::ShortIndexedAttentionNorms weights{
        Tensor(q_weight_data.p, DType::BF16, {256}), Tensor(q_weight_data.p, DType::BF16, {256}),
        Tensor(iq_weight_data.p, DType::BF16, {128}), Tensor(iq_weight_data.p, DType::BF16, {128})};
    const ops::ShortIndexedAttentionOutput output{
        Tensor(q.data(), fp16, {256, heads, 1}), Tensor(gate.data(), fp16, {256, heads, 1}),
        Tensor(k.data(), fp16, {256, 1, 1}), Tensor(iq.data(), fp16, {128, 4, 1}),
        Tensor(records.data(), fp16, {128, 1}), Tensor(cache.data(), fp16, {128, groups}), private_history};
    cudaStream_t stream;
    std::array<cudaGraph_t, 2> graphs{};
    std::array<cudaGraphExec_t, 2> execs{};
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "proposal history stream");
    for (int variant = 0; variant < 2; ++variant) {
        input.history = variant ? private_history : committed;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "proposal history capture");
        ops::stage_short_indexed_attention_positions(start, 0, theta, position, {rope.data(), rope.bytes()}, stream);
        ops::prepare_short_indexed_attention(input, weights, eps, output, stream);
        cuda_check(cudaStreamEndCapture(stream, &graphs[variant]), "proposal history capture end");
        cuda_check(cudaGraphInstantiate(&execs[variant], graphs[variant], 0), "proposal history instantiate");
    }

    int failures = 0;
    for (int begin : {1, 2, 3, 4, 31}) {
        for (int d = 0; d < channels * 3; ++d) history_words[d] = .03125F * ((begin + d * 7) % 71 - 35);
        std::vector<std::uint16_t> committed_words(history_words.size());
        for (std::size_t i = 0; i < history_words.size(); ++i) committed_words[i] = a16_bits(history_words[i], true);
        committed_data.copy_from_host(committed_words.data(), committed_words.size() * 2);
        std::vector<std::uint16_t> expected_cache(groups * channels, 0x3e80);
        cache.copy_from_host(expected_cache.data(), cache.bytes());
        auto history = committed_words;
        for (int step = 0; step < 4; ++step) {
            const int token = begin + step;
            for (int d = 0; d < channels; ++d) index[512 + d] = .0625F * ((token * 7 + d * 11) % 87 - 43);
            std::vector<std::uint16_t> represented_index(index.size());
            for (std::size_t i = 0; i < index.size(); ++i) represented_index[i] = a16_bits(index[i], true);
            index_data.copy_from_host(represented_index.data(), represented_index.size() * 2);
            start_data.copy_from_host(&token, sizeof(token));
            cuda_synchronize();
            cuda_check(cudaGraphLaunch(execs[step == 0 ? 0 : 1], stream), "proposal history replay");
            cuda_synchronize(stream);
            if (token % 4 == 3) {
                std::array<double, channels> average{};
                double squares = 0;
                for (int d = 0; d < channels; ++d) {
                    double sum = 0;
                    for (int slot = 0; slot < 3; ++slot) sum += a16_float(history[slot * channels + d], true);
                    sum += index[512 + d];
                    average[d] = static_cast<_Float16>(sum * .25);
                    squares += average[d] * average[d];
                }
                const double inverse = 1. / std::sqrt(squares / channels + eps);
                std::array<double, channels> normalized{};
                for (int d = 0; d < channels; ++d) normalized[d] = static_cast<_Float16>(average[d] * inverse);
                auto* result = expected_cache.data() + (token / 4) * channels;
                for (int d = 0; d < 32; ++d) {
                    const double phase = (token - 3) * std::pow(static_cast<double>(theta), -d / 32.);
                    const double cosine = std::cos(phase), sine = std::sin(phase);
                    result[d] = std::bit_cast<std::uint16_t>(
                        static_cast<_Float16>(normalized[d] * cosine - normalized[d + 32] * sine));
                    result[d + 32] = std::bit_cast<std::uint16_t>(
                        static_cast<_Float16>(normalized[d] * sine + normalized[d + 32] * cosine));
                }
                for (int d = 64; d < channels; ++d) result[d] = a16_bits(static_cast<float>(normalized[d]), true);
            }
            history.erase(history.begin(), history.begin() + channels);
            history.insert(history.end(), represented_index.begin() + 512, represented_index.end());
            std::vector<std::uint16_t> actual(history.size());
            private_data.copy_to_host(actual.data(), private_data.bytes());
            failures += verify_exact("proposal raw key history", actual, history);
            committed_data.copy_to_host(actual.data(), actual.size() * 2);
            failures += verify_exact("committed history during proposals", actual, committed_words);
            actual.resize(expected_cache.size());
            cache.copy_to_host(actual.data(), cache.bytes());
            failures += verify_exact("proposal compressed history independent FP64", actual, expected_cache);
            failures += private_data.verify_guards("proposal history") + cache.verify_guards("proposal cache");
        }
    }
    for (int variant = 0; variant < 2; ++variant) {
        cuda_check(cudaGraphExecDestroy(execs[variant]), "proposal history exec destroy");
        cuda_check(cudaGraphDestroy(graphs[variant]), "proposal history graph destroy");
    }
    cuda_check(cudaStreamDestroy(stream), "proposal history stream destroy");
    return failures;
}

int run_case(int tokens,int start,bool fp16=false){
    const auto activation=fp16?DType::FP16:DType::BF16;
    const int groups=(start+tokens+3)/4+1;
    std::vector<float> keys(tokens*128),previous(3*128),normalized(keys.size());
    fill_uniform(keys,499,-3,3);fill_uniform(previous,500,-3,3);fill_uniform(normalized,501,-2,2);
    for(auto* x:{&keys,&previous,&normalized})round_to_a16(*x,fp16);
    auto dk=to_device_a16(keys,fp16),dh=to_device_a16(previous,fp16),dn=to_device_a16(normalized,fp16);
    std::vector<int> positions(tokens);for(int t=0;t<tokens;++t)positions[t]=start+t;
    auto dp=to_device(positions);std::vector<int> accepted{0};auto da=to_device(accepted);
    GuardedDeviceBuffer starts(tokens*4);
    GuardedDeviceBuffer means(keys.size()*2),next(3*128*2),bank(groups*128*2);
    Tensor tk(dk.p,activation,{128,tokens}),th(dh.p,activation,{128,3}),tn(dn.p,activation,{128,tokens}),
        tp(dp.p,DType::I32,{tokens}),ta(da.p,DType::I32,{1}),tm(means.data(),activation,{128,tokens}),
        to(next.data(),activation,{128,3}),tc(bank.data(),activation,{128,groups}),tg(starts.data(),DType::I32,{tokens});
    cuda_synchronize();cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t exec;
    cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"compressed key stream");
    cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"compressed key capture");
    ops::four_key_mean(tk,th,tm,stream);ops::compressed_key_store(tn,tp,tc,stream);
    ops::indexer_key_history(tk,ta,to,stream);
    ops::four_key_group_positions(tp,tg,stream);
    cuda_check(cudaStreamEndCapture(stream,&graph),"compressed key end");cuda_check(cudaGraphInstantiate(&exec,graph,0),"compressed key instantiate");
    int failures=0;
    for(int count=0;count<=tokens;++count){
        if(tokens>10 && count>1 && count<tokens)continue;
        accepted[0]=count;da.copy_from_host(accepted.data(),4);
        for(auto& v:keys)v=-v;
        std::vector<std::uint16_t> bits(keys.size());for(std::size_t i=0;i<bits.size();++i)bits[i]=a16_bits(keys[i],fp16);
        dk.copy_from_host(bits.data(),bits.size()*2);
        std::vector<std::uint16_t> original_history(previous.size());
        for(std::size_t i=0;i<previous.size();++i)original_history[i]=a16_bits(previous[i],fp16);
        next.copy_from_host(original_history.data(),next.bytes());
        std::vector<std::uint16_t> expected_bank(groups*128,0x3e80);bank.copy_from_host(expected_bank.data(),bank.bytes());
        cuda_synchronize();cuda_check(cudaGraphLaunch(exec,stream),"compressed key replay");cuda_synchronize(stream);
        std::vector<double> expected(keys.size());std::vector<std::uint16_t> expected_bits(keys.size());
        for(int d=0;d<128;++d){
            std::vector<double> chronology;
            for(int t=0;t<3;++t)chronology.push_back(previous[t*128+d]);
            for(int t=0;t<tokens;++t){
                chronology.push_back(keys[t*128+d]);
                double sum=0;for(int j=0;j<4;++j)sum+=chronology[t+j];
                expected[t*128+d]=sum/4;
                expected_bits[t*128+d]=a16_bits(static_cast<float>(sum/4),fp16);
            }
        }
        failures+=verify_pointwise("four-key mean independent FP64",from_device_a16(tm.data,keys.size(),fp16),expected,{1e-6,.004});
        std::vector<std::uint16_t> actual(keys.size());means.copy_to_host(actual.data(),means.bytes());
        failures+=verify_exact("four-key mean BF16 boundary",actual,expected_bits);
        for(int t=0;t<tokens;++t)if(positions[t]%4==3)
            for(int d=0;d<128;++d)expected_bank[(positions[t]/4)*128+d]=a16_bits(normalized[t*128+d],fp16);
        actual.resize(expected_bank.size());bank.copy_to_host(actual.data(),bank.bytes());
        failures+=verify_exact("compressed complete-group writes and untouched bank",actual,expected_bank);
        std::vector<std::uint16_t> expected_history(384);
        for(int t=0;t<3;++t)for(int d=0;d<128;++d){const int p=count-3+t;expected_history[t*128+d]=a16_bits(p<0?previous[(p+3)*128+d]:keys[p*128+d],fp16);}
        actual.resize(384);next.copy_to_host(actual.data(),next.bytes());
        failures+=verify_exact("compressed key accepted frontier",actual,expected_history);
        std::vector<int> expected_starts(tokens),actual_starts(tokens);
        for(int t=0;t<tokens;++t)expected_starts[t]=4*(positions[t]/4);
        starts.copy_to_host(actual_starts.data(),starts.bytes());
        failures+=verify_exact("exact compressed group RoPE positions",actual_starts,expected_starts);
        failures+=starts.verify_guards("group RoPE positions");
        failures+=means.verify_guards("compressed means");failures+=next.verify_guards("compressed history");failures+=bank.verify_guards("compressed cache");
    }
    cuda_check(cudaGraphExecDestroy(exec),"compressed key exec destroy");cuda_check(cudaGraphDestroy(graph),"compressed key graph destroy");cuda_check(cudaStreamDestroy(stream),"compressed key stream destroy");
    return failures;
}
}
int run_batched_history() {
    constexpr int layers = 10, tokens = 6, channels = 128;
    constexpr int history_columns = 3;
    std::vector<std::uint16_t> records(layers * tokens * channels);
    std::vector<std::uint16_t> prior(layers * history_columns * channels);
    for (std::size_t i = 0; i < records.size(); ++i) records[i] = static_cast<std::uint16_t>(i + 1);
    for (std::size_t i = 0; i < prior.size(); ++i) prior[i] = static_cast<std::uint16_t>(0xf000 + i);
    auto candidate = to_device(records);
    auto accepted = to_device(std::vector<int>{0});
    GuardedDeviceBuffer backing(prior.size() * sizeof(std::uint16_t));
    Tensor keys(candidate.p,DType::BF16,{channels,tokens,layers});
    Tensor count(accepted.p,DType::I32,{1});
    Tensor history(backing.data(),DType::BF16,{channels,history_columns,layers});
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"history stream");
    cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"history capture");
    ops::indexer_key_history(keys,count,history,stream);
    cuda_check(cudaStreamEndCapture(stream,&graph),"history capture end");
    cuda_check(cudaGraphInstantiate(&exec,graph,0),"history graph instantiate");

    int failures = 0;
    for (int prefix = 0; prefix <= tokens; ++prefix) {
        accepted.copy_from_host(&prefix,sizeof(prefix));
        backing.copy_from_host(prior.data(),backing.bytes());
        cuda_check(cudaGraphLaunch(exec,stream),"history graph replay");
        cuda_synchronize(stream);
        std::vector<std::uint16_t> expected(prior.size()), actual(prior.size());
        for (int layer = 0; layer < layers; ++layer) {
            for (int slot = 0; slot < history_columns; ++slot) {
                const int chronological = prefix + slot;
                const auto row = chronological < history_columns
                    ? prior.begin() + (layer * history_columns + chronological) * channels
                    : records.begin() + (layer * tokens + chronological - history_columns) * channels;
                std::copy_n(row,channels,expected.begin() + (layer * history_columns + slot) * channels);
            }
        }
        backing.copy_to_host(actual.data(),backing.bytes());
        failures += verify_exact("complete multi-layer accepted history",actual,expected);
        failures += backing.verify_guards("multi-layer accepted history");
    }
    cuda_check(cudaGraphExecDestroy(exec),"history graph exec destroy");
    cuda_check(cudaGraphDestroy(graph),"history graph destroy");
    cuda_check(cudaStreamDestroy(stream),"history stream destroy");
    return failures;
}
int main(){
    if(cuda_unavailable())return 77;
    int failures=0;
    for(int start:{0,1,2,3,84997,1047552})for(int tokens:{1,5,6,31,1024})failures+=run_case(tokens,start);
    for(int start:{0,1,2,3,84997})for(int tokens:{1,5,31,1024})failures+=run_case(tokens,start,true);
    for (int width = 1; width <= 8; ++width) {
        failures += run_short_attention(width);
        failures += run_short_attention(width, false, false, 4, false, true);
    }
    failures += run_short_attention(5, false);
    failures += run_short_attention(8, false);
    failures += run_short_batch(false);
    failures += run_short_batch(true);
    failures += run_short_attention(6, true, true);
    for(int width:{1,4,5,6}){
        failures+=run_short_attention(width,true,false,8);
        failures+=run_short_attention(width,true,false,8,true);
    }
    failures+=run_short_attention(5,false,false,8,true);
    failures += run_batched_history();
    failures += run_proposal_history();
    failures += run_proposal_history(8);
    std::cout<<(failures?"FAIL":"PASS")<<" QSA compression FP64/exact store/accepted history/C8 prepare/Graph\n";
    return failures?1:0;
}
