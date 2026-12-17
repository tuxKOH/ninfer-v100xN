#include "core/device.h"
#include "ninfer/ops/gqa_attention.h"
#include "ninfer/ops/sigmoid_mul.h"
#include "ninfer/ops/grouped_sparse_index.h"
#include "ops/gqa_attention_fixture.h"
#include "ops/a16_host.h"
#include "ops/gqa_selected_midpoint.h"

#include <numeric>
#include <memory>
#include <random>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::gqa;
namespace {
std::vector<double> oracle(const std::vector<float>& q,const HostCache& cache,
                           const std::vector<int>& selected,const std::vector<int>& positions){
    const auto geometry=cache.geometry;
    std::vector<double> result(q.size());
    const auto selection_width=selected.size()/positions.size();
    for(std::size_t t=0;t<positions.size();++t){
        std::vector<int> visible;
        for(std::size_t i=0;i<selection_width;++i){const int p=selected[t*selection_width+i];if(p>=0 && p<=positions[t])visible.push_back(p);}
        if(visible.empty())continue;
        for(int h=0;h<geometry.q_heads;++h){
            const int kv=h/geometry.query_group();
            std::vector<double> scores(visible.size());
            for(std::size_t i=0;i<visible.size();++i){
                double dot=0;
                for(int d=0;d<256;++d)dot+=double(q[q_index(geometry,h,d,t)])*cache_value(cache,true,kv,visible[i],d);
                scores[i]=dot*.0625;
            }
            const double maximum=*std::max_element(scores.begin(),scores.end());double sum=0;
            for(auto& score:scores){score=std::exp(score-maximum);sum+=score;}
            for(int d=0;d<256;++d){
                double value=0;
                for(std::size_t i=0;i<visible.size();++i)value+=scores[i]/sum*cache_value(cache,false,kv,visible[i],d);
                result[q_index(geometry,h,d,t)]=value;
            }
        }
    }
    return result;
}

int run_case(int heads,int context,int tokens,DType dtype,bool uniform_scores=false,int reserved_tokens=0,bool fp16=false,
             bool nonsequential=false,bool sparse=false){
    const auto activation=fp16?DType::FP16:DType::BF16;
    Geometry geometry{"Qwen4 sparse",heads,heads==16?2:1};
    auto host=make_cache(geometry,dtype,context,177);
    DeviceCache device(host,MappingPattern::Fragmented);
    auto cache=device.view();
    std::vector<int> logical_pages,resident_pages;
    DeviceBuffer compact_indices,compact_table;
    if(sparse){
        logical_pages=from_device<int>(cache.block_table.data,cache.block_table.ne[0]);
        const auto pages=static_cast<int>(logical_pages.size());
        compact_indices=DeviceBuffer(pages*sizeof(int));
        compact_table=DeviceBuffer(pages*sizeof(int));
        cache.read_indices=Tensor(compact_indices.p,DType::I32,{pages});
        cache.read_table=Tensor(compact_table.p,DType::I32,{pages});
        cache.read_capacity=static_cast<std::uint32_t>(pages)*kPagedKVPageSize;
    }
    const auto stage_residency=[&](int replay){
        resident_pages=logical_pages;
        std::vector<int> indices(logical_pages.size(),-1),table(logical_pages.size(),0);
        int next=0;
        for(std::size_t page=0;page<resident_pages.size();++page){
            if(replay==2 || (page+replay)%3==0){
                resident_pages[page]=-1;
            }else{
                indices[page]=next;
                table[next++]=resident_pages[page];
            }
        }
        if(next!=0)std::fill(table.begin()+next,table.end(),table[next-1]);
        cuda_check(cudaMemcpy(cache.block_table.data,resident_pages.data(),cache.block_table.bytes(),
            cudaMemcpyHostToDevice),"selected logical residency");
        compact_indices.copy_from_host(indices.data(),indices.size()*sizeof(int));
        compact_table.copy_from_host(table.data(),table.size()*sizeof(int));
    };
    if(sparse)stage_residency(0);
    std::vector<float> query(256*heads*tokens);fill_uniform(query,178,-1,1);round_to_bf16(query);
    if(uniform_scores)std::fill(query.begin(),query.end(),0.F);
    round_to_a16(query,fp16);auto dq=to_device_a16(query,fp16);
    std::vector<int> positions(tokens),selected(tokens*2051,-1);
    for(int t=0;t<tokens;++t){
        positions[t]=nonsequential?context-1-t:context-tokens+t;
        std::vector<int> groups((positions[t]+1)/4);std::iota(groups.begin(),groups.end(),0);
        std::mt19937 random(179+t);std::shuffle(groups.begin(),groups.end(),random);
        for(int g=0;g<std::min(512,int(groups.size()));++g)
            for(int d=0;d<4;++d)selected[t*2051+g*4+d]=groups[g]*4+d;
        for(int tail=0;tail<(positions[t]+1)%4;++tail)selected[t*2051+2048+tail]=(positions[t]+1)/4*4+tail;
    }
    auto dp=to_device(positions),di=to_device(selected);
    GuardedDeviceBuffer output(query.size()*2);
    const auto bytes=ops::gqa_attention_selected_workspace_bytes(heads,reserved_tokens?reserved_tokens:tokens);
    // Keep a valid borrowed backing span even for a route needing no scratch.
    GuardedDeviceBuffer scratch(std::max<std::size_t>(bytes, 1));
    WorkspaceArena workspace(DeviceSpan{scratch.data(),std::max<std::size_t>(bytes,1)});
    Tensor tq(dq.p,activation,{256,heads,tokens}),tp(dp.p,DType::I32,{tokens}),
        ti(di.p,DType::I32,{2051,tokens}),to(output.data(),activation,{256,heads,tokens});
    cuda_synchronize();cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t exec;
    cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"selected attention stream");
    cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"selected attention capture");
    ops::gqa_attention_selected(tq,tp,ti,.0625F,cache,workspace,to,stream);
    cuda_check(cudaStreamEndCapture(stream,&graph),"selected attention end capture");
    cuda_check(cudaGraphInstantiate(&exec,graph,0),"selected attention instantiate");
    int failures=0;
    for(int replay=0;replay<(fp16?3:2);++replay){
        if(replay){
            for(auto& value:query)value=-value;
            std::vector<std::uint16_t> bits(query.size());for(std::size_t i=0;i<bits.size();++i)bits[i]=a16_bits(query[i],fp16);
            dq.copy_from_host(bits.data(),bits.size()*2);
            std::fill(selected.begin(),selected.end(),-1);
            for(int t=1;t<tokens;++t)for(int slot=0;slot<std::min(129,positions[t]+1);++slot)selected[t*2051+slot]=positions[t]-slot;
            if(replay==2){
                std::fill(selected.begin(),selected.end(),-1);
                for(int t=0;t<tokens;++t)for(int g=0;g<std::min(512,(positions[t]+1)/4);++g)
                    for(int j=0;j<4;++j)selected[t*2051+g*4+j]=((positions[t]+1)/4-g-1)*4+j;
            }
            if(sparse)stage_residency(replay);
            di.copy_from_host(selected.data(),selected.size()*4);cuda_synchronize();
        }
        cuda_check(cudaGraphLaunch(exec,stream),"selected attention replay");cuda_synchronize(stream);
        auto visible=selected;
        if(sparse)for(auto& position:visible){
            if(position>=0 && resident_pages[position/kPagedKVPageSize]<0)position=-1;
        }
        const auto expected=oracle(query,host,visible,positions);
        failures+=verify_reduction("Qwen4 selected original paged KV FP64",from_device_a16(to.data,query.size(),fp16),expected,
            dtype==DType::I8?kAttentionInt8Criterion:kAttentionBf16Criterion);
        if(uniform_scores){
            // Zero queries give exact unit probabilities. The FP64 mean of
            // represented cache words is an independent rounding oracle for
            // cancellation and BF16 midpoints in the bounded PV route.
            std::vector<std::uint16_t> rounded(expected.size());
            for(std::size_t i=0;i<expected.size();++i)rounded[i]=a16_bits(static_cast<float>(expected[i]),fp16);
            failures+=verify_exact("selected PV exact uniform-probability rounding",
                from_device<std::uint16_t>(to.data,query.size()),rounded);
        }
        failures+=output.verify_guards("selected attention output");failures+=scratch.verify_guards("selected attention scratch");
    }
    if(workspace.used()!=0 || workspace.peak_used()>bytes)++failures;
    cuda_check(cudaGraphExecDestroy(exec),"selected attention executable destroy");cuda_check(cudaGraphDestroy(graph),"selected attention graph destroy");cuda_check(cudaStreamDestroy(stream),"selected attention stream destroy");
    return failures;
}
int real_midpoint_case(int tokens){
    Geometry geometry{"Qwen4 layer19 midpoint",4,1};
    auto host=make_cache(geometry,DType::I8,tokens+3,931);
    std::vector<float> keys(midpoint::key.size()),values(midpoint::value.size());
    for(std::size_t i=0;i<keys.size();++i){keys[i]=bf16_to_f32(midpoint::key[i]);values[i]=bf16_to_f32(midpoint::value[i]);}
    append_cache(host,keys,values,{0,1,2,3});
    DeviceCache device(host,MappingPattern::Fragmented);
    std::vector<float> query(tokens*4*256);
    for(int t=0;t<tokens;++t)for(int h=0;h<4;++h)for(int d=0;d<256;++d)
        query[(t*4+h)*256+d]=bf16_to_f32(midpoint::query[d]);
    std::vector<int> positions(tokens),selected(tokens*2051,-1);
    std::iota(positions.begin(),positions.end(),3);
    for(int t=0;t<tokens;++t)for(int key=0;key<4;++key)selected[t*2051+key]=key;
    auto dq=to_device_bf16(query),dp=to_device(positions),di=to_device(selected);
    GuardedDeviceBuffer output(query.size()*2);
    const auto bytes=ops::gqa_attention_selected_workspace_bytes(4,tokens);
    GuardedDeviceBuffer scratch(bytes);WorkspaceArena workspace(DeviceSpan{scratch.data(),bytes});
    Tensor q(dq.p,DType::BF16,{256,4,tokens}),pos(dp.p,DType::I32,{tokens}),ids(di.p,DType::I32,{2051,tokens}),out(output.data(),DType::BF16,{256,4,tokens});
    cuda_synchronize();cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t executable;
    cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"QSA midpoint stream");
    cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"QSA midpoint capture");
    ops::gqa_attention_selected(q,pos,ids,.0625F,device.view(),workspace,out,stream);
    cuda_check(cudaStreamEndCapture(stream,&graph),"QSA midpoint capture end");
    cuda_check(cudaGraphInstantiate(&executable,graph,0),"QSA midpoint instantiate");
    int failures=0;
    for(int replay=0;replay<(tokens>=64?3:2);++replay){
        if(replay){for(auto& v:query)v=-v;
            if(replay==2)for(int row=0;row<tokens*4;++row){
                // These represented BF16 inputs exceed an FP16 image's range
                // and include tiny terms that disappear from that image.
                query[row*256]=256.F;query[row*256+1]=0x1p-30F;
                query[row*256+2]=1.F;query[row*256+3]=-0x1p-8F;
            }
            std::vector<std::uint16_t> bits(query.size());
            for(std::size_t i=0;i<bits.size();++i)bits[i]=f32_to_bf16(query[i]);dq.copy_from_host(bits.data(),bits.size()*2);cuda_synchronize();}
        cuda_check(cudaGraphLaunch(executable,stream),"QSA midpoint replay");cuda_synchronize(stream);
        const auto expected=oracle(query,host,selected,positions);
        std::vector<std::uint16_t> rounded(expected.size());
        for(std::size_t i=0;i<expected.size();++i)rounded[i]=f32_to_bf16(static_cast<float>(expected[i]));
        failures+=verify_exact("real Qwen4 QSA BF16 midpoint / complete FP64 formula",from_device<std::uint16_t>(out.data,rounded.size()),rounded);
        failures+=output.verify_guards("QSA midpoint output");failures+=scratch.verify_guards("QSA midpoint workspace");
    }
    cuda_check(cudaGraphExecDestroy(executable),"QSA midpoint exec destroy");cuda_check(cudaGraphDestroy(graph),"QSA midpoint graph destroy");cuda_check(cudaStreamDestroy(stream),"QSA midpoint stream destroy");return failures;
}

int half_append_case(int kvheads,int tokens){
    Geometry geometry{"FP16 Q8 append",kvheads==2?16:4,kvheads};
    auto expected=make_cache(geometry,DType::I8,tokens+67,821);
    DeviceCache device(expected,MappingPattern::Fragmented);
    std::vector<float> keys(256*kvheads*tokens),values(keys.size());
    fill_uniform(keys,822,-2,2);fill_uniform(values,823,-3,3);
    round_to_a16(keys,true);round_to_a16(values,true);
    auto dk=to_device_a16(keys,true),dv=to_device_a16(values,true);
    std::vector<int> positions(tokens);std::iota(positions.begin(),positions.end(),63);auto dp=to_device(positions);
    Tensor k(dk.p,DType::FP16,{256,kvheads,tokens}),v(dv.p,DType::FP16,{256,kvheads,tokens}),pos(dp.p,DType::I32,{tokens});
    cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t executable;
    cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"half append stream");cuda_synchronize();
    cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"half append capture");
    ops::gqa_kv_append(k,v,pos,device.view(),stream);
    cuda_check(cudaStreamEndCapture(stream,&graph),"half append capture end");
    cuda_check(cudaGraphInstantiate(&executable,graph,0),"half append instantiate");
    int failures=0;
    for(int replay=0;replay<2;++replay){
        if(replay){
            for(auto& value:keys)value=-value;for(auto& value:values)value=-value;
            std::vector<std::uint16_t> bits(keys.size());
            for(std::size_t i=0;i<bits.size();++i)bits[i]=a16_bits(keys[i],true);dk.copy_from_host(bits.data(),bits.size()*2);
            for(std::size_t i=0;i<bits.size();++i)bits[i]=a16_bits(values[i],true);dv.copy_from_host(bits.data(),bits.size()*2);
            cuda_synchronize();
        }
        cuda_check(cudaGraphLaunch(executable,stream),"half append replay");cuda_synchronize(stream);
        append_cache(expected,keys,values,positions);
        failures+=verify_cache("FP16 append exact Q8 codes/scales",device.snapshot(),expected);
        failures+=device.verify_guards("FP16 append guards");
    }
    cuda_check(cudaGraphExecDestroy(executable),"half append destroy");cuda_check(cudaGraphDestroy(graph),"half append graph destroy");
    cuda_check(cudaStreamDestroy(stream),"half append stream destroy");return failures;
}

int half_partition_case(int context){
    constexpr int heads=4,tokens=65;
    Geometry geometry{"FP16 selected partition",heads,1};
    auto host=make_cache(geometry,DType::I8,context,811);
    DeviceCache device(host,MappingPattern::Fragmented);
    std::vector<float> query(tokens*heads*256);fill_uniform(query,812,-1,1);round_to_a16(query,true);
    std::vector<int> positions(tokens),selected(tokens*2051,-1);
    for(int t=0;t<tokens;++t){
        positions[t]=context-tokens+t;
        std::vector<int> groups((positions[t]+1)/4);std::iota(groups.begin(),groups.end(),0);
        std::mt19937 random(813+t);std::shuffle(groups.begin(),groups.end(),random);
        for(int g=0;g<std::min(512,int(groups.size()));++g)for(int j=0;j<4;++j)
            selected[t*2051+g*4+j]=groups[g]*4+j;
        for(int j=0;j<(positions[t]+1)%4;++j)selected[t*2051+2048+j]=(positions[t]+1)/4*4+j;
    }
    auto dq=to_device_a16(query,true),dp=to_device(positions),di=to_device(selected);
    GuardedDeviceBuffer whole(query.size()*2),partitioned(query.size()*2);
    const auto bytes=ops::gqa_attention_selected_workspace_bytes(heads,tokens);
    GuardedDeviceBuffer backing(bytes);WorkspaceArena workspace(DeviceSpan{backing.data(),bytes});
    const auto run=[&](int first,int count,void* output){
        Tensor q(static_cast<std::uint16_t*>(dq.p)+first*heads*256,DType::FP16,{256,heads,count});
        Tensor p(static_cast<int*>(dp.p)+first,DType::I32,{count});
        Tensor s(static_cast<int*>(di.p)+first*2051,DType::I32,{2051,count});
        Tensor out(static_cast<std::uint16_t*>(output)+first*heads*256,DType::FP16,{256,heads,count});
        ops::gqa_attention_selected(q,p,s,.0625F,device.view(),workspace,out,nullptr);
    };
    run(0,tokens,whole.data());cuda_synchronize();
    const auto expected=from_device<std::uint16_t>(whole.data(),query.size());int failures=0;
    for(int chunk:{1,7,31,64}){
        for(int first=0;first<tokens;first+=chunk)run(first,std::min(chunk,tokens-first),partitioned.data());
        cuda_synchronize();
        failures+=verify_exact("FP16 selected attention independent query partitions",
            from_device<std::uint16_t>(partitioned.data(),query.size()),expected);
    }
#ifdef NINFER_VOLTA_BUILD
    const int groups=context/4;
    constexpr int top=ops::kGqaSelectedCompleteGroups;
    Tensor q(dq.p,DType::FP16,{256,heads,tokens}),p(dp.p,DType::I32,{tokens});
    Tensor actual(partitioned.data(),DType::FP16,{256,heads,tokens});
    if(groups<=top){
        ops::gqa_attention_prefill_quads(q,p,{},groups,.0625F,device.view(),workspace,actual,nullptr);
        cuda_synchronize();
        failures+=verify_exact("score-free complete Page4 prefill",
            from_device<std::uint16_t>(actual.data,query.size()),expected);
    }
    if(groups>ops::kGqaShortScoreMaximumGroups){
        std::vector<float> scores(groups*tokens);
        std::vector<int> winners(top*tokens,0);
        for(int row=0;row<tokens;++row){
            const int visible=(positions[row]+1)/4;
            auto* values=scores.data()+row*groups;
            // Include cutoff ties, an entirely tied row, and large
            // invisible scores to catch a noncausal partition boundary.
            for(int g=0;g<groups;++g)
                values[g]=g>=visible?1000.F:row%5?float((g*67+row*17)%401):0.F;
            std::vector<int> order(visible);
            std::iota(order.begin(),order.end(),0);
            std::stable_sort(order.begin(),order.end(),[&](int a,int b){return values[a]>values[b];});
            order.resize(std::min(visible,top));
            std::sort(order.begin(),order.end());
            std::copy(order.begin(),order.end(),winners.begin()+row*top);
        }
        auto ds=to_device(scores);
        const Tensor score(ds.p,DType::FP32,{groups,tokens});
        GuardedDeviceBuffer ids(winners.size()*sizeof(int));
        Tensor quads(ids.data(),DType::I32,{top,tokens});
        const auto capacity=ops::gqa_attention_long_scores_workspace_bytes(groups*tokens,tokens);
        GuardedDeviceBuffer storage(capacity);WorkspaceArena scratch(DeviceSpan{storage.data(),capacity});
        for(int rank=0;rank<4;++rank){
            const int first=tokens*rank/4,count=tokens*(rank+1)/4-first;
            auto part=quads.slice(1,first,count);
            ops::gqa_prefill_select_quads(score.slice(1,first,count),p.slice(0,first,count),part,scratch,nullptr);
        }
        cuda_synchronize();
        failures+=verify_exact("prefill score shards vs CPU stable top-512",
            from_device<int>(quads.data,winners.size()),winners);
        Tensor control(whole.data(),DType::FP16,{256,heads,tokens});
        for(int count:{1,5,32,tokens}){
            const int first=tokens-count;
            const auto qt=q.slice(2,first,count),pt=p.slice(0,first,count);
            auto baseline=control.slice(2,first,count),output=actual.slice(2,first,count);
            ops::gqa_attention_long_scores(qt,pt,score.slice(1,first,count),.0625F,
                device.view(),scratch,baseline,nullptr);
            ops::gqa_attention_prefill_quads(qt,pt,quads.slice(1,first,count),groups,.0625F,
                device.view(),workspace,output,nullptr);
            cuda_synchronize();
            failures+=verify_exact("prefill restored Page4 vs original long scores",
                from_device<std::uint16_t>(output.data,output.numel()),
                from_device<std::uint16_t>(baseline.data,baseline.numel()));
        }
        failures+=storage.verify_guards("prefill score shard workspace");
        failures+=ids.verify_guards("prefill score shard IDs");
    }
#endif
    failures+=whole.verify_guards("selected partition whole");
    failures+=partitioned.verify_guards("selected partition output");
    failures+=backing.verify_guards("selected partition workspace");
    return failures;
}

#ifdef NINFER_VOLTA_BUILD
int short_score_case(int tokens, int groups, int first, bool dense, int heads=4) {
    Geometry geometry{"short-score QSA", heads, 1};
    auto host = make_cache(geometry, DType::I8, first + tokens + 3, 841);
    DeviceCache device(host, MappingPattern::Fragmented);
    const auto cache = device.view();
    const bool test_dense = ((tokens<=8 && heads==4) || (tokens<=6 && heads==8)) && first + tokens + 2 < ops::kGqaShortDensePositionLimit;
    std::vector<float> query(256 * heads * tokens);
    fill_uniform(query, 377, -1, 1);
    round_to_a16(query, true);
    std::vector<int> positions(tokens), selection(tokens * 2051, -1);
    std::vector<float> scores(groups * tokens, 0.F);
    auto gpu_query = to_device_a16(query, true);
    auto gpu_positions = to_device(positions), gpu_selection = to_device(selection);
    auto gpu_scores = to_device(scores);
    Tensor q(gpu_query.p, DType::FP16, {256, heads, tokens});
    Tensor pos(gpu_positions.p, DType::I32, {tokens});
    Tensor score(gpu_scores.p, DType::FP32, {groups, tokens});
    Tensor indices(gpu_selection.p, DType::I32, {2051, tokens});
    GuardedDeviceBuffer expected(query.size() * 2), actual(query.size() * 2);
    GuardedDeviceBuffer gated_expected(expected.bytes()), gated_actual(actual.bytes());
    GuardedDeviceBuffer dense_actual(actual.bytes());
    GuardedDeviceBuffer head_local_actual(actual.bytes());
    GuardedDeviceBuffer dense_storage(4ULL * 256 * ops::kGqaShortDensePositionLimit);
    const Tensor dense_image(dense_storage.data(), DType::FP16, {256, ops::kGqaShortDensePositionLimit, 2});
    std::vector<float> gates(query.size());
    fill_uniform(gates, 419, -8, 8);
    round_to_a16(gates, true);
    auto gpu_gates = to_device_a16(gates, true);
    Tensor gate(gpu_gates.p, DType::FP16, {256, heads, tokens});
    Tensor gated_control(gated_expected.data(), DType::FP16, {256, heads, tokens});
    Tensor gated_output(gated_actual.data(), DType::FP16, {256, heads, tokens});
    Tensor dense_output(dense_actual.data(), DType::FP16, {256, heads, tokens});
    Tensor head_local_output(head_local_actual.data(), DType::FP16, {256, heads, tokens});
    Tensor control(expected.data(), DType::FP16, {256, heads, tokens});
    Tensor output(actual.data(), DType::FP16, {256, heads, tokens});
    constexpr auto partials=ops::ShortDensePartials::NumeratorFp32;
    const bool batch_dense=test_dense && heads==4 && tokens==8;
    GuardedDeviceBuffer packed_dense(batch_dense?8*q.bytes():16);
    const auto bytes = std::max(ops::gqa_attention_selected_workspace_bytes(heads, tokens),
        ops::gqa_attention_short_dense_head_local_workspace_bytes(partials));
    const auto capacity=batch_dense?std::max<std::size_t>(bytes,8*ops::gqa_attention_short_dense_head_local_workspace_bytes(partials)):bytes;
    GuardedDeviceBuffer scratch(capacity);
    WorkspaceArena workspace(DeviceSpan{scratch.data(), capacity});
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "short QSA stream");
    cuda_synchronize();
    const int copied_rows = std::min(first + tokens + 3, ops::kGqaShortDensePositionLimit);
    std::vector<int> dense_positions(test_dense ? copied_rows : 0);
    std::iota(dense_positions.begin(), dense_positions.end(), 0);
    const auto dense_position_storage = to_device(dense_positions);
    const Tensor dense_position(dense_position_storage.p, DType::I32, {test_dense ? copied_rows : 1});
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "short QSA capture");
    ops::causal_group_topk(score, pos, indices, workspace, stream);
    ops::gqa_attention_selected(q, pos, indices, .0625F, cache, workspace, control, stream);
    if(heads==4){
        ops::gqa_attention_short_scores(q,pos,dense?Tensor{}:score,.0625F,cache,workspace,output,stream);
        cuda_check(cudaMemcpyAsync(gated_control.data,control.data,control.bytes(),
                                  cudaMemcpyDeviceToDevice,stream),"short QSA gated reference");
        ops::sigmoid_mul(gate,gated_control,stream);
        ops::gqa_attention_short_scores(q,pos,dense?Tensor{}:score,.0625F,cache,
                                        workspace,gated_output,stream,gate);
    }else{
        ops::gqa_attention_short_grouped_h8(q,pos,dense?Tensor{}:score,.0625F,cache,workspace,output,stream);
    }
    if(test_dense){
        cuda_check(cudaMemsetAsync(scratch.data(),0x7e,bytes,stream),"dense QSA scratch poison");
        ops::copy_short_dense_kv_image(cache,dense_position,dense_image,stream);
        if(heads==4)ops::gqa_attention_short_dense(q,pos,.0625F,cache,dense_image,workspace,dense_output,stream,gate);
        cuda_check(cudaMemsetAsync(scratch.data(),0xa3,bytes,stream),"head-local QSA scratch poison");
        ops::gqa_attention_short_dense_head_local(q,pos,.0625F,cache,dense_image,workspace,
            head_local_output,stream,gate,partials);
        if(batch_dense){
            std::array<ops::ShortDenseLane,8> lanes;
            for(int lane=0;lane<8;++lane){
                auto* dst=static_cast<std::byte*>(packed_dense.data())+lane*q.bytes();
                lanes[lane]={q,pos,dense_image,gate,Tensor(dst,DType::FP16,{256,4,8})};
            }
            ops::gqa_attention_dense_batch(lanes,workspace,stream);
        }
    }
    cuda_check(cudaStreamEndCapture(stream, &graph), "short QSA capture end");
    cuda_check(cudaGraphInstantiate(&executable, graph, 0), "short QSA instantiate");
    int failures = 0;
    for (int replay = 0; replay < 3; ++replay) {
        // Include common zero scores, tied positive scores, and a replay that
        // crosses an eight-query Page4 alignment boundary.
        std::iota(positions.begin(), positions.end(), first + (replay == 1 ? 3 : 0));
        for (int t = 0; t < tokens; ++t)
            for (int g = 0; g < groups; ++g)
                scores[t * groups + g] = replay ? float((g * 47 + t * 13) % 31) :
                    (tokens>=7 && (g&1)?-0.F:0.F);
        if(tokens>=7 && replay){
            for(auto& value:query)value=-value;
            for(auto& value:gates)value=-value;
            std::vector<std::uint16_t> words(query.size());
            for(std::size_t i=0;i<words.size();++i)words[i]=a16_bits(query[i],true);
            gpu_query.copy_from_host(words.data(),words.size()*2);
            for(std::size_t i=0;i<words.size();++i)words[i]=a16_bits(gates[i],true);
            gpu_gates.copy_from_host(words.data(),words.size()*2);
        }
        gpu_positions.copy_from_host(positions.data(), positions.size() * sizeof(int));
        gpu_scores.copy_from_host(scores.data(), scores.size() * sizeof(float));
        cuda_synchronize();
        cuda_check(cudaGraphLaunch(executable, stream), "short QSA replay");
        cuda_synchronize(stream);
        failures += verify_exact("short score attention Page4 words",
            from_device<std::uint16_t>(output.data, query.size()),
            from_device<std::uint16_t>(control.data, query.size()));
        if(heads==4){
            failures += verify_exact("short score attention gated Page4 words",
                from_device<std::uint16_t>(gated_output.data, query.size()),
                from_device<std::uint16_t>(gated_control.data, query.size()));
        }
        std::fill(selection.begin(), selection.end(), -1);
        for (int t = 0; t < tokens; ++t) {
            const int complete = (positions[t] + 1) / 4;
            std::vector<int> group_order(complete);
            std::iota(group_order.begin(), group_order.end(), 0);
            std::stable_sort(group_order.begin(), group_order.end(), [&](int a, int b) {
                return scores[t * groups + a] > scores[t * groups + b];
            });
            for (int g = 0; g < std::min(ops::kGqaSelectedCompleteGroups, complete); ++g)
                for (int k = 0; k < 4; ++k)
                    selection[t * 2051 + 4 * g + k] = 4 * group_order[g] + k;
            for (int k = 0; k < (positions[t] + 1) % 4; ++k)
                selection[t * 2051 + 2048 + k] = 4 * complete + k;
        }
        failures += verify_exact("short score attention complete selector order",
            from_device<int>(indices.data, selection.size()), selection);
        auto reference = oracle(query, host, selection, positions);
        failures += verify_reduction("short score attention FP64",
            from_device_a16(output.data, query.size(), true), reference, kAttentionInt8Criterion);
        if(heads==4){
            for(std::size_t i=0;i<reference.size();++i)
                reference[i]/=1.+std::exp(-static_cast<double>(gates[i]));
            failures+=verify_reduction("short score attention gated FP64",
                from_device_a16(gated_output.data,query.size(),true),reference,kAttentionInt8Criterion);
        }
        if(test_dense){
            const auto width=positions.back()+1;
            std::vector<int> all_visible(tokens*width,-1);
            for(int t=0;t<tokens;++t)
                std::iota(all_visible.begin()+t*width,all_visible.begin()+t*width+positions[t]+1,0);
            auto complete=oracle(query,host,all_visible,positions);
            for(std::size_t i=0;i<complete.size();++i)
                complete[i]/=1.+std::exp(-static_cast<double>(gates[i]));
            if(heads==4)failures+=verify_reduction("short dense attention gated FP64",
                from_device_a16(dense_output.data,query.size(),true),complete,kAttentionInt8Criterion);
            const auto head_local_words=from_device<std::uint16_t>(head_local_output.data,query.size());
            if(batch_dense){
                for(int lane=0;lane<8;++lane)
                    failures+=verify_exact("packed dense vs isolated Graph",
                        from_device<std::uint16_t>(static_cast<std::byte*>(packed_dense.data())+lane*q.bytes(),
                                                  query.size()),head_local_words);
                failures+=packed_dense.verify_guards("packed dense output");
            }
            failures+=verify_reduction("head-local dense attention gated FP64",
                from_device_a16(head_local_output.data,query.size(),true),complete,kAttentionInt8Criterion);
            auto* const queries=static_cast<std::uint16_t*>(q.data);
            auto* const gate_words=static_cast<std::uint16_t*>(gate.data);
            auto* const position_words=static_cast<int*>(pos.data);
            auto* outputs=static_cast<std::uint16_t*>(head_local_output.data);
            for(int token=0;token<tokens;++token){
                const auto offset=token*heads*256;
                const Tensor q1(queries+offset,DType::FP16,{256,heads,1});
                const Tensor gate1(gate_words+offset,DType::FP16,{256,heads,1});
                const Tensor pos1(position_words+token,DType::I32,{1});
                Tensor out1(outputs+offset,DType::FP16,{256,heads,1});
                ops::gqa_attention_short_dense_head_local(q1,pos1,.0625F,cache,dense_image,workspace,
                    out1,stream,gate1,partials);
            }
            cuda_synchronize(stream);
            failures+=verify_exact("head-local verifier query partition and Graph",
                from_device<std::uint16_t>(head_local_output.data,query.size()),head_local_words);
            if(dense && heads==4)failures+=verify_exact("short dense attention complete-set Page4 words",
                from_device<std::uint16_t>(dense_output.data,query.size()),
                from_device<std::uint16_t>(gated_output.data,query.size()));
        }
    }
    failures += expected.verify_guards("short score attention baseline");
    failures += actual.verify_guards("short score attention output");
    failures += gated_actual.verify_guards("short score attention gated output");
    if(test_dense) {
        failures += dense_actual.verify_guards("short dense attention gated output");
        failures += head_local_actual.verify_guards("head-local dense attention gated output");
        failures += dense_storage.verify_guards("short dense dequantized cache");
    }
    failures += scratch.verify_guards("short score attention workspace");
    failures += device.verify_guards("short score attention original paged KV");
    cuda_check(cudaGraphExecDestroy(executable), "short QSA executable destroy");
    cuda_check(cudaGraphDestroy(graph), "short QSA graph destroy");
    cuda_check(cudaStreamDestroy(stream), "short QSA stream destroy");
    return failures;
}

int short_score_cases() {
    return short_score_case(1, 513, 2050, false) + short_score_case(5, 1024, 2046, false)
        + short_score_case(3, 1024, 2050, false) + short_score_case(4, 512, 29, true)
        + short_score_case(6, 1024, 2557, false) + short_score_case(6, 1024, 4089, false)
        + short_score_case(5, 512, 2042, true)
        + short_score_case(5, 1024, 2046, false) + short_score_case(5, 1024, 2078, false)
        + short_score_case(6, 1024, 2551, false)
        + short_score_case(5, 2048, 7685, false) + short_score_case(6, 2048, 8186, false)
        + short_score_case(5,512,6,true,8) + short_score_case(5,512,254,true,8)
        + short_score_case(5,512,256,true,8)
        + short_score_case(6,512,2042,true,8) + short_score_case(1,1024,2233,false,8)
        + short_score_case(5,1024,2048,false,8) + short_score_case(6,2048,8184,false,8);
}

int short_batch_case(){
    Geometry geometry{"TP4 eight-lane QSA",4,1};
    std::array<ops::ShortScoreLane,8> lanes;
    std::array<ops::VisibleScoreLane,8> scores;
    GuardedDeviceBuffer expected_scores(8*8192*sizeof(float));
    std::array<std::unique_ptr<DeviceCache>,8> caches;
    std::vector<DeviceBuffer> storage;
    GuardedDeviceBuffer result(8*8192*2),reference(8*8192*2);
    GuardedDeviceBuffer scratch(ops::gqa_attention_selected_workspace_bytes(4,128));
    WorkspaceArena work(DeviceSpan{scratch.data(),scratch.bytes()});
    for(int i=0;i<8;++i){
        const auto host=make_cache(geometry,DType::I8,4096,403+i);
        caches[i]=std::make_unique<DeviceCache>(host,i%2?MappingPattern::Offset:MappingPattern::Fragmented);
        auto& l=lanes[i];l.cache=caches[i]->view();
        std::vector<float> values(8192);
        fill_uniform(values,97+i,-1,1);
        storage.push_back(to_device_a16(values,true));
        l.query=Tensor(storage.back().p,DType::FP16,{256,4,8});
        fill_uniform(values,197+i,-8,8);
        storage.push_back(to_device_a16(values,true));
        l.gate=Tensor(storage.back().p,DType::FP16,{256,4,8});
        fill_uniform(values,297+i,0,1);
        storage.push_back(to_device(values));
        l.scores=Tensor(storage.back().p,DType::FP32,{1024,8});
        storage.push_back(to_device(std::vector<int>(8)));
        l.positions=Tensor(storage.back().p,DType::I32,{8});
        values.resize(128*1024);
        fill_uniform(values,597+i,-1,1);
        storage.push_back(to_device_a16(values,true));
        scores[i]={Tensor(l.query.data,DType::FP16,{128,4,8}),
                   Tensor(storage.back().p,DType::FP16,{128,1024}),l.positions,l.scores};
        l.output=Tensor(static_cast<std::uint16_t*>(result.data())+8192*i,DType::FP16,{256,4,8});
    }
    cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    ops::positive_multihead_visible_batch(scores,stream);
    ops::gqa_attention_short_batch(lanes,work,stream);
    CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    int failures=0;
    // All eight alignment residues at short, selector-boundary and near-full
    // histories. The last pass exercises the final bucket tiles and the
    // second QK worker iteration through the maximum admitted group.
    for(auto [base,stride]:{std::pair{2048,65},std::pair{2057,65},std::pair{9,1},std::pair{4081,1}}){
        std::array<std::array<int,8>,8> positions;
        for(int i=0;i<8;++i){
            const auto& l=lanes[i];
            std::iota(positions[i].begin(),positions[i].end(),base+stride*i);
            CUDA_CHECK(cudaMemcpyAsync(l.positions.data,positions[i].data(),8*sizeof(int),cudaMemcpyHostToDevice,stream));
            Tensor out(static_cast<std::uint16_t*>(reference.data())+8192*i,DType::FP16,{256,4,8});
            Tensor ref(static_cast<float*>(expected_scores.data())+8192*i,DType::FP32,{1024,8});
            CUDA_CHECK(cudaMemsetAsync(l.scores.data,0x7f,l.scores.bytes(),stream));
            CUDA_CHECK(cudaMemsetAsync(ref.data,0x7f,ref.bytes(),stream));
            ops::positive_multihead_visible_scores(scores[i].query,scores[i].keys,l.positions,ref,stream);
            ops::gqa_attention_short_scores(l.query,l.positions,ref,.0625F,l.cache,work,out,stream,l.gate);
        }
        CUDA_CHECK(cudaGraphLaunch(exec,stream));
        cuda_synchronize(stream);
        for(int i=0;i<8;++i)
            failures+=verify_exact("TP4 C8 private visible scores",from_device<unsigned>(lanes[i].scores.data,8192),
                from_device<unsigned>(static_cast<unsigned*>(expected_scores.data())+8192*i,8192));
        failures+=verify_exact("TP4 C8 private Page4 words",from_device<std::uint16_t>(result.data(),65536),
                              from_device<std::uint16_t>(reference.data(),65536));
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec));CUDA_CHECK(cudaGraphDestroy(graph));CUDA_CHECK(cudaStreamDestroy(stream));
    return failures+scratch.verify_guards("batch scratch")+result.verify_guards("batch output");
}

int long_head_verifier8_case(int tokens,int first,ops::LongHeadLocalProfile profile=ops::LongHeadLocalProfile::Shared40){
    std::cout<<"long-head-case T="<<tokens<<" first="<<first<<std::endl;
    Geometry geometry{"long-head DF2",4,1};
    const bool mtp_union=profile==ops::LongHeadLocalProfile::MtpQueryUnion40;
    auto host=make_cache(geometry,DType::I8,first+tokens+4,841);
    DeviceCache device(host,MappingPattern::Fragmented);
    const int groups=(first+tokens+4)/4;
    std::vector<float> query(256*4*tokens),scores(groups*tokens),gate(query.size());
    fill_uniform(gate,917,-3,3);round_to_a16(gate,true);
    fill_uniform(query,377,-1,1);round_to_a16(query,true);
    const int selection_width=mtp_union?2048+tokens+3:2051;
    std::vector<int> positions(tokens),selection(selection_width*tokens,-1);
    auto dq=to_device_a16(query,true),dp=to_device(positions),ds=to_device(scores);
    auto dg=to_device_a16(gate,true);Tensor gating(dg.p,DType::FP16,{256,4,tokens});
    auto retained=to_device(std::vector<int>(513));Tensor saved(retained.p,DType::I32,{513});
    Tensor q(dq.p,DType::FP16,{256,4,tokens}),pos(dp.p,DType::I32,{tokens}),score(ds.p,DType::FP32,{groups,tokens});
    const auto capacity=ops::gqa_attention_long_head_local_workspace_bytes(groups*tokens,tokens,profile);
    GuardedDeviceBuffer scratch(capacity),result(query.size()*2);
    WorkspaceArena work(DeviceSpan{scratch.data(),capacity});Tensor output(result.data(),DType::FP16,{256,4,tokens});
    cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    ops::gqa_attention_long_head_local(q,pos,score,.0625F,device.view(),work,output,stream,mtp_union?ops::LongHeadLocalSelection::Refresh:ops::LongHeadLocalSelection::Fresh,mtp_union?saved:Tensor{},profile,mtp_union?gating:Tensor{});
    CUDA_CHECK(cudaStreamEndCapture(stream,&graph));CUDA_CHECK(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
    cudaGraph_t reuse_graph=nullptr;cudaGraphExec_t reuse_exec=nullptr;
    if(mtp_union){
        CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        ops::gqa_attention_long_head_local(q,pos,score,.0625F,device.view(),work,output,stream,
            ops::LongHeadLocalSelection::Reuse,saved,profile,gating);
        CUDA_CHECK(cudaStreamEndCapture(stream,&reuse_graph));CUDA_CHECK(cudaGraphInstantiate(&reuse_exec,reuse_graph,0));
    }
    const auto expected=[&]{
        auto values=oracle(query,host,selection,positions);
        if(mtp_union)for(std::size_t i=0;i<values.size();++i)
            values[i]/=1.+std::exp(-double(gate[i]));
        return values;
    };
    int failures=0;
    for(int replay=0;replay<3;++replay){
        std::iota(positions.begin(),positions.end(),first+(replay==1?3:0));
        for(int t=0;t<tokens;++t)for(int g=0;g<groups;++g)
            scores[t*groups+g]=g>=(positions[t]+1)/4?1000.F:replay?float((g*47+t*13)%31):0.F;
        if(replay)for(auto& value:query)value=-value;
        std::vector<std::uint16_t> words(query.size());
        for(std::size_t i=0;i<words.size();++i)words[i]=a16_bits(query[i],true);
        dq.copy_from_host(words.data(),words.size()*2);dp.copy_from_host(positions.data(),positions.size()*4);ds.copy_from_host(scores.data(),scores.size()*4);
        cuda_synchronize(); // Complete default-stream uploads before the nonblocking replay stream.
        CUDA_CHECK(cudaGraphLaunch(exec,stream));cuda_synchronize(stream);
        std::fill(selection.begin(),selection.end(),-1);
        for(int t=0;t<tokens;++t){
            const int complete=(positions[t]+1)/4;
            const int selection_complete=mtp_union?(positions[0]+1)/4:complete;
            std::vector<int> order(selection_complete);std::iota(order.begin(),order.end(),0);
            std::stable_sort(order.begin(),order.end(),[&](int a,int b){return scores[(mtp_union?0:t)*groups+a]>scores[(mtp_union?0:t)*groups+b];});
            order.resize(std::min(512,selection_complete));std::sort(order.begin(),order.end());int at=t*selection_width;
            for(int group:order)for(int j=0;j<4;++j)selection[at++]=group*4+j;
            for(int j=selection_complete*4;j<=positions[t];++j)selection[at++]=j;
        }
        failures+=verify_reduction("T7/T8 long head FP64",from_device_a16(output.data,query.size(),true),expected(),kAttentionInt8Criterion);
        if(mtp_union){
            CUDA_CHECK(cudaGraphLaunch(reuse_exec,stream));cuda_synchronize(stream);
            const auto retained_reference=from_device<std::uint16_t>(output.data,query.size());
            failures+=verify_reduction("MTP retained original scores independent FP64",
                from_device_a16(output.data,query.size(),true),expected(),kAttentionInt8Criterion);
            std::fill(scores.begin(),scores.end(),-1000.F);ds.copy_from_host(scores.data(),scores.size()*4);
            cuda_synchronize();CUDA_CHECK(cudaGraphLaunch(reuse_exec,stream));cuda_synchronize(stream);
            failures+=verify_exact("MTP retained selection ignores overwritten scores",retained_reference,
                from_device<std::uint16_t>(output.data,query.size()));
            failures+=verify_reduction("MTP retained gated attention independent FP64",
                from_device_a16(output.data,query.size(),true),expected(),kAttentionInt8Criterion);
        }
        if(profile==ops::LongHeadLocalProfile::PerQuery16){
            // A verifier row must use exactly the same selected history and
            // arithmetic as chronological one-row verification. Compare words,
            // independently of the floating-point oracle above.
            GuardedDeviceBuffer serial(query.size()*2);
            for(int t=0;t<tokens;++t){
                Tensor one_q(static_cast<std::uint16_t*>(q.data)+1024*t,DType::FP16,{256,4,1});
                Tensor one_pos(static_cast<int*>(pos.data)+t,DType::I32,{1});
                Tensor one_score(static_cast<float*>(score.data)+groups*t,DType::FP32,{groups,1});
                Tensor one_out(static_cast<std::uint16_t*>(serial.data())+1024*t,DType::FP16,{256,4,1});
                ops::gqa_attention_long_head_local(one_q,one_pos,one_score,.0625F,device.view(),work,
                    one_out,stream,ops::LongHeadLocalSelection::Fresh,{},profile);
            }
            cuda_synchronize(stream);
            failures+=verify_exact("per-query batch/chronological words",
                from_device<std::uint16_t>(output.data,query.size()),
                from_device<std::uint16_t>(serial.data(),query.size()));
            failures+=serial.verify_guards("per-query chronological output");
        }
    }
    failures+=scratch.verify_guards("long head workspace")+result.verify_guards("long head output")+device.verify_guards("long head KV");
    if(reuse_exec){CUDA_CHECK(cudaGraphExecDestroy(reuse_exec));CUDA_CHECK(cudaGraphDestroy(reuse_graph));}
    CUDA_CHECK(cudaGraphExecDestroy(exec));CUDA_CHECK(cudaGraphDestroy(graph));CUDA_CHECK(cudaStreamDestroy(stream));
    return failures;
}

int short_score_verifier8_cases(){
    int failures=0;
    // Every first-query residue exercises the one/two Page4 query groups.
    // Each fixture replays with zeros, positive ties and a shifted causal tail
    // against fragmented physical pages, the exact original selected route,
    // and the represented-input FP64 softmax/PV oracle.
    for(int tokens:{7,8})for(int alignment=0;alignment<8;++alignment)
        failures+=short_score_case(tokens,1024,2048+alignment,false);
    for(int tokens:{7,8}){
        failures+=short_score_case(tokens,512,2040,true);
        failures+=short_score_case(tokens,2048,7685,false);
        failures+=short_score_case(tokens,2048,8184,false);
    }
    return failures;
}
#endif
} // namespace
int main(int argc,char** argv){
#ifdef NINFER_VOLTA_BUILD
    if(argc==2 && std::string_view(argv[1])=="--long-head-mtp-union"){
        if(cuda_unavailable())return 77;
        int failures=0;
        for(int tokens=1;tokens<=8;++tokens)for(int position:{32769,85000})
            failures+=long_head_verifier8_case(tokens,position,ops::LongHeadLocalProfile::MtpQueryUnion40);
        std::cout<<(failures?"FAIL":"PASS")<<" MTP query-union T1..8 FP64/ties/causality/fragmented/changed-input Graph/guards\n";
        return failures?1:0;
    }
    if(argc==2 && std::string_view(argv[1])=="--long-head-per-query"){
        if(cuda_unavailable())return 77;
        int failures=0;
        for(int tokens=1;tokens<=8;++tokens)for(int position:{32769,85000})
            failures+=long_head_verifier8_case(tokens,position,ops::LongHeadLocalProfile::PerQuery16);
        failures+=long_head_verifier8_case(8,1048500,ops::LongHeadLocalProfile::PerQuery16);
        std::cout<<(failures?"FAIL":"PASS")<<" per-query16 T1..8 FP64/exact chronological rows/ties/causality/fragmented pages/changed-input Graph/guards\n";
        return failures?1:0;
    }
    if(argc==2 && std::string_view(argv[1])=="--long-head-verifier8"){
        if(cuda_unavailable())return 77;
        int failures=0;
        for(int tokens:{1,5,6,7,8})for(int position:{32769,85000})failures+=long_head_verifier8_case(tokens,position);
        std::cout<<(failures?"FAIL":"PASS")<<" long-head T1/5/6/7/8 FP64/ties/causality/fragmented pages/changed-input Graph/guards\n";
        return failures?1:0;
    }
    if(argc==2 && std::string_view(argv[1])=="--short-scores-verifier8"){
        if(cuda_unavailable())return 77;
        const int failures=short_score_verifier8_cases()+short_batch_case();
        std::cout<<(failures?"FAIL":"PASS")<<" T7/T8 short score attention exact Page4/FP64/all alignments/ties/tails/fragmented pages/changed-input Graph\n";
        return failures?1:0;
    }
#endif
    if(cuda_unavailable())return 77;
    if(argc==2 && std::string_view(argv[1])=="--resident"){
        const int failures=run_case(8,2051,5,DType::I8,false,0,true,false,true)
            +run_case(8,8500,65,DType::I8,false,0,true,false,true)
            +run_case(8,2051,5,DType::I8,false,0,false,false,true);
        std::cout<<(failures?"FAIL":"PASS")<<" resident selected GQA logical positions and changed-map Graph\n";
        return failures?1:0;
    }
#ifdef NINFER_VOLTA_BUILD
    if(argc==2 && std::string_view(argv[1])=="--short-scores"){
        const int failures=short_score_cases();
        std::cout<<(failures?"FAIL":"PASS")<<" short score attention exact/FP64/changed-input Graph\n";
        return failures?1:0;
    }
#endif
    if(argc==2 && std::string_view(argv[1])=="--half-partitions")
        return half_partition_case(2051)+half_partition_case(7685)+half_partition_case(85000)?1:0;
    if(argc==2 && std::string_view(argv[1])=="--midpoint"){
        const int failures=real_midpoint_case(1)+real_midpoint_case(6)+real_midpoint_case(65);
        std::cout<<(failures?"FAIL":"PASS")<<" real Qwen4 QSA midpoint FP64/changed-input Graph\n";
        return failures?1:0;
    }
    if(argc==2 && std::string_view(argv[1])=="--half-append"){
        int failures=0;for(int heads:{1,2})for(int tokens:{1,6,65,129})failures+=half_append_case(heads,tokens);return failures?1:0;
    }
    if(argc==2 && (std::string_view(argv[1])=="--half-prefill" || std::string_view(argv[1])=="--bf16-prefill")){
        const bool half=std::string_view(argv[1])=="--half-prefill";
        int failures=0;
        for(int heads:{4,8,16})failures+=run_case(heads,2051,65,DType::I8,false,0,half);
        failures+=run_case(4,7685,65,DType::I8,false,0,half);
        failures+=run_case(4,16384,65,DType::I8,false,0,half);
        failures+=run_case(4,16401,65,DType::I8,false,0,half);
        failures+=run_case(4,2051,6,DType::I8,false,0,half);
        failures+=run_case(16,2051,6,DType::I8,false,0,half);
        failures+=run_case(4,2051,1,DType::I8,false,0,half);
        failures+=run_case(16,2051,1,DType::I8,false,0,half);
        failures+=run_case(4,85000,5,DType::I8,false,0,half);
        if(half){
            failures+=half_partition_case(2051);
            failures+=half_partition_case(7685);
            // Partial Page4 query groups and the direct/split publication edge.
            // The second replay uses non-grouped reverse selections, exercising
            // the same Op's generic path after the grouped plan was populated.
            for(int tokens:{7,8,9,15,16,17,63,64})failures+=run_case(4,2051,tokens,DType::I8,false,0,true);
            failures+=run_case(4,1048576,8,DType::I8,false,0,true);
            failures+=run_case(4,4097,9,DType::I8,false,0,true,true);
        }
        return failures?1:0;
    }
    if(argc!=1)return 2;
    int failures=real_midpoint_case(1)+real_midpoint_case(6)+real_midpoint_case(65);
    for(int heads:{4,8,16})for(auto dtype:{DType::BF16,DType::I8}){
        failures+=run_case(heads,63,1,dtype);
        failures+=run_case(heads,2051,6,dtype);
        failures+=run_case(heads,4097,31,dtype);
    }
    for(int heads:{4,8,16})failures+=run_case(heads,2051,65,DType::I8);
    failures+=run_case(16,2051,65,DType::BF16);
    failures+=run_case(4,2048,65,DType::I8,true);
    failures+=run_case(16,2051,65,DType::BF16,true);
    // One capacity reservation must also serve the shorter query blocks that
    // cross from a complete prefill row to the split attention route.
    failures+=run_case(4,4097,31,DType::I8,false,65);
    failures+=run_case(8,85000,5,DType::I8);
    failures+=run_case(4,1048576,6,DType::I8);
    for(int heads:{4,8,16})for(int tokens:{1,6,31,65})failures+=run_case(heads,2051,tokens,DType::I8,false,0,true);
    failures+=run_case(4,85000,5,DType::I8,false,0,true);
    for(int tokens:{1,4,5,6})
        failures+=run_case(8,85000,tokens,DType::I8,false,0,true);
    failures+=run_case(8,1048576,5,DType::I8,false,0,true);
    failures+=run_case(8,85000,5,DType::I8,false,0,true,false,true);
    failures+=run_case(8,2051,5,DType::I8,false,0,true,false,true);
    failures+=run_case(8,8500,65,DType::I8,false,0,true,false,true);
    failures+=run_case(8,2051,5,DType::I8,false,0,false,false,true);
    for(int kvheads:{1,2})for(int tokens:{1,6,65,129})failures+=half_append_case(kvheads,tokens);
#ifdef NINFER_VOLTA_BUILD
    failures+=short_score_cases();
#endif
    std::cout<<(failures?"FAIL":"PASS")<<" selected GQA FP64/BF16/Q8/fragmented cache/1M/changed-input Graph\n";
    return failures?1:0;
}
