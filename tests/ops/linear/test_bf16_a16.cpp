#include "ninfer/ops/linear.h"
#include "ninfer/ops/indexed_linear.h"
#include "ops/a16_host.h"

#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::direct_bf16_weight;

constexpr ReductionCriterion kA16Tolerance{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};

std::vector<std::uint16_t> make_activation_bits(std::int32_t hidden, std::int32_t tokens) {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(hidden) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t column = 0; column < hidden; ++column) {
            const int centered = ((column * 29 + token * 71 + 17) & 0xff) - 128;
            result[static_cast<std::size_t>(token) * hidden + column] =
                f32_to_bf16(static_cast<float>(centered) * (1.0F / 512.0F));
        }
    }
    return result;
}

std::vector<float> materialize(std::span<const std::uint16_t> bits) {
    std::vector<float> result(bits.size());
    for (std::size_t index = 0; index < bits.size(); ++index) {
        result[index] = bf16_to_f32(bits[index]);
    }
    return result;
}

std::vector<double> oracle_all_rows(const HostWeight& weight, std::span<const float> activation) {
    std::vector<double> result(static_cast<std::size_t>(weight.n));
    const unsigned available   = std::min(8U, std::max(1U, std::thread::hardware_concurrency()));
    const std::int32_t threads = std::min(weight.n, static_cast<std::int32_t>(available));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (std::int32_t thread = 0; thread < threads; ++thread) {
        const std::int32_t begin =
            static_cast<std::int32_t>((static_cast<std::int64_t>(weight.n) * thread) / threads);
        const std::int32_t end = static_cast<std::int32_t>(
            (static_cast<std::int64_t>(weight.n) * (thread + 1)) / threads);
        workers.emplace_back([&, begin, end] {
            for (std::int32_t row = begin; row < end; ++row) {
                result[static_cast<std::size_t>(row)] = dot_fp64(weight, row, activation);
            }
        });
    }
    for (std::thread& worker : workers) { worker.join(); }
    return result;
}

std::vector<std::int32_t> sampled_rows(std::int32_t rows) {
    std::vector<std::int32_t> result{0, 1, rows / 4, rows / 2, (3 * rows) / 4, rows - 2, rows - 1};
    if (rows == 14336) {
        result.insert(result.end(), {1023, 6143, 6144, 7167, 7168, 13311, 13312});
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

std::vector<std::int32_t> sampled_tokens(std::int32_t tokens) {
    if (tokens <= 32) {
        std::vector<std::int32_t> result(static_cast<std::size_t>(tokens));
        for (std::int32_t token = 0; token < tokens; ++token) {
            result[static_cast<std::size_t>(token)] = token;
        }
        return result;
    }
    std::vector<std::int32_t> result{0, 1, tokens / 2, tokens - 2, tokens - 1};
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

int run_bf16_linear_case(DeviceWeight& weight, std::int32_t tokens) {
    const std::int32_t rows                          = weight.host.n;
    const std::int32_t hidden                        = weight.host.k;
    const std::vector<std::uint16_t> activation_bits = make_activation_bits(hidden, tokens);
    const std::vector<float> activation              = materialize(activation_bits);
    DeviceBuffer device_activation                   = to_device(activation_bits);
    GuardedDeviceBuffer guarded_output(static_cast<std::size_t>(rows) * tokens *
                                       sizeof(std::uint16_t));
    guarded_output.fill(0xff);

    Tensor x(device_activation.p, DType::BF16, {hidden, tokens});
    Tensor output(guarded_output.data(), DType::BF16, {rows, tokens});
    DeviceArena workspace(std::max<std::size_t>(256,ops::linear_workspace_capacity_bytes(
        QType::BF16_CTRL,rows,hidden,ops::LinearPolicy::A16Only,tokens,tokens)));
    ops::linear(x, weight.view(), output, ops::LinearPolicy::A16Only, workspace, nullptr);
    cuda_synchronize();

    const std::string suffix = " T=" + std::to_string(tokens);
    int failures             = guarded_output.verify_guards("BF16_A16 Linear output" + suffix);
    const std::vector<std::uint16_t> output_bits =
        from_device<std::uint16_t>(guarded_output.data(), static_cast<std::size_t>(rows) * tokens);
    for (std::size_t index = 0; index < output_bits.size(); ++index) {
        const std::uint16_t bits = output_bits[index];
        if (!std::isfinite(bf16_to_f32(bits))) {
            std::cerr << "BF16_A16 Linear output" << suffix << " element " << index
                      << " is not finite\n";
            ++failures;
            break;
        }
    }

    std::vector<double> actual;
    std::vector<double> expected;
    if (tokens == 1) {
        const std::vector<double> complete =
            oracle_all_rows(weight.host, std::span<const float>(activation));
        actual.reserve(rows);
        for (const std::uint16_t bits : output_bits) { actual.push_back(bf16_to_f32(bits)); }
        expected = complete;
    } else {
        const std::vector<std::int32_t> sampled       = sampled_rows(rows);
        const std::vector<std::int32_t> token_samples = sampled_tokens(tokens);
        actual.reserve(sampled.size() * token_samples.size());
        expected.reserve(actual.capacity());
        for (const std::int32_t row : sampled) {
            for (const std::int32_t token : token_samples) {
                actual.push_back(
                    bf16_to_f32(output_bits[static_cast<std::size_t>(token) * rows + row]));
                expected.push_back(dot_fp64(
                    weight.host, row,
                    std::span<const float>(
                        activation.data() + static_cast<std::size_t>(token) * hidden, hidden)));
            }
        }
    }
    failures += verify_reduction("BF16_A16 Linear [" + std::to_string(rows) + "," +
                                     std::to_string(hidden) + "]" + suffix,
                                 actual, expected, kA16Tolerance);
    const std::vector<std::uint16_t> activation_after =
        from_device<std::uint16_t>(device_activation, activation_bits.size());
    if (activation_after != activation_bits) {
        std::cerr << "BF16_A16 Linear" << suffix << " modified its activation\n";
        ++failures;
    }
    failures += weight.verify_preserved("BF16_A16 Linear weight" + suffix);
    return failures;
}

int guarded_rounding_case(int tokens){
    constexpr int n=2048,k=2048;
    auto host=make_patterned(n,k,7701U);
    for(std::size_t i=0;i<host.bits.size();++i)
        host.bits[i]=f32_to_bf16(std::ldexp(bf16_to_f32(host.bits[i])*1.203125F,int(i%19)-9));
    DeviceWeight weight(std::move(host));
    auto bits=make_activation_bits(k,tokens);
    for(std::size_t i=0;i<bits.size();++i)
        bits[i]=f32_to_bf16(std::ldexp(bf16_to_f32(bits[i])*1.3671875F,int(i%13)-6));
    // Mixed valid/invalid instruction images must still execute every masked
    // warp exchange. These tiny represented words require original-dot repair.
    bits[17]=f32_to_bf16(0x1p-30F);
    if(tokens>1)bits[k+35]=f32_to_bf16(-0x1p-28F);
    const auto activation=materialize(bits);auto device=to_device(bits);
    GuardedDeviceBuffer output(n*tokens*2);Tensor x(device.p,DType::BF16,{k,tokens}),y(output.data(),DType::BF16,{n,tokens});
    DeviceArena scratch(std::max<std::size_t>(256,ops::linear_workspace_capacity_bytes(QType::BF16_CTRL,n,k,ops::LinearPolicy::A16Only,tokens,tokens)));ops::linear(x,weight.view(),y,ops::LinearPolicy::A16Only,scratch,nullptr);cuda_synchronize();
    std::vector<std::uint16_t> expected(n*tokens);
    for(int t=0;t<tokens;++t){
        const auto values=oracle_all_rows(weight.host,std::span(activation).subspan(t*k,k));
        for(int row=0;row<n;++row)expected[t*n+row]=f32_to_bf16(static_cast<float>(values[row]));
    }
    return verify_exact("BF16 projection cancellation/rounding FP64",from_device<std::uint16_t>(output.data(),expected.size()),expected)+output.verify_guards("BF16 projection rounding guards");
}

int run_half_activation_case(int n,int k,int tokens,bool bf16_output=false,bool wide_range=false){
    DeviceWeight weight(make_patterned(n,k,4801U+n));
    std::vector<float> activation(static_cast<std::size_t>(k)*tokens);
    fill_uniform(activation,4802,-.5F,.5F);
    // Finite public inputs whose scaled instruction image overflows. The
    // original represented-input FP64 oracle must still govern the output.
    if(wide_range)for(int t=0;t<tokens;++t)activation[static_cast<std::size_t>(t)*k]=512.F;
    std::vector<std::uint16_t> input(activation.size());
    for(std::size_t i=0;i<input.size();++i){const _Float16 value=static_cast<_Float16>(activation[i]);
        input[i]=std::bit_cast<std::uint16_t>(value);activation[i]=static_cast<float>(value);}
    auto dx=to_device(input);GuardedDeviceBuffer dy(static_cast<std::size_t>(n)*tokens*2);
    const auto capacity=ops::linear_workspace_capacity_bytes(QType::BF16_CTRL,n,k,ops::LinearPolicy::A16Only,tokens,tokens);
    GuardedDeviceBuffer guarded(std::max<std::size_t>(capacity,256));WorkspaceArena scratch(DeviceSpan{guarded.data(),std::max<std::size_t>(capacity,256)});
    Tensor x(dx.p,DType::FP16,{k,tokens}),out(dy.data(),bf16_output?DType::BF16:DType::FP16,{n,tokens});
    cudaStream_t stream;CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));cuda_synchronize();
    CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    ops::linear(x,weight.view(),out,ops::LinearPolicy::A16Only,scratch,stream);
    cudaGraph_t graph;cudaGraphExec_t exec;CUDA_CHECK(cudaStreamEndCapture(stream,&graph));CUDA_CHECK(cudaGraphInstantiate(&exec,graph,0));
    int failures=0;
    for(int replay=0;replay<2;++replay){
        if(replay){for(std::size_t i=0;i<input.size();++i){activation[i]=-activation[i];input[i]^=0x8000;}
            dx.copy_from_host(input.data(),input.size()*2);cuda_synchronize();}
        CUDA_CHECK(cudaGraphLaunch(exec,stream));cuda_synchronize(stream);
        const auto bits=from_device<std::uint16_t>(dy.data(),static_cast<std::size_t>(n)*tokens);
        std::vector<double> actual,reference;
        for(int token:sampled_tokens(tokens))for(int row:sampled_rows(n)){
            const auto word=bits[static_cast<std::size_t>(token)*n+row];
            actual.push_back(bf16_output?bf16_to_f32(word):static_cast<float>(std::bit_cast<_Float16>(word)));
            reference.push_back(dot_fp64(weight.host,row,std::span(activation).subspan(static_cast<std::size_t>(token)*k,k)));
        }
        failures+=verify_reduction("FP16 activation/original BF16 weight ["+std::to_string(n)+","+std::to_string(k)+"] T="+std::to_string(tokens),
            actual,reference,bf16_output?kA16Tolerance:ReductionCriterion{1./1024,1e-6,2./1024});
        failures+=dy.verify_guards("FP16 Linear output");failures+=guarded.verify_guards("FP16 Linear workspace");
        failures+=weight.verify_preserved("FP16 Linear original BF16 weight");
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec));CUDA_CHECK(cudaGraphDestroy(graph));CUDA_CHECK(cudaStreamDestroy(stream));
    return failures;
}

int run_packed_hc_case(int tokens,bool half,bool wide_range=false){
    constexpr int n=8192,k=256;
    const auto host=make_patterned(n,k,4801U+n);
    std::vector<std::uint16_t> packed;
    packed.reserve(host.bits.size());
    // Enumerate physical axes independently of the production address helper;
    // the oracle below continues to consume the original logical row matrix.
    for(int h=0;h<2048;h+=16)for(int col=0;col<k;col+=16)for(int s=0;s<4;++s)
        for(int i=0;i<16;++i)for(int j=0;j<16;++j)packed.push_back(host.bits[(s*2048+h+i)*k+col+j]);
    GuardedDeviceBuffer dw(packed.size()*2);
    CUDA_CHECK(cudaMemcpy(dw.data(),packed.data(),packed.size()*2,cudaMemcpyHostToDevice));
    auto weight=host.device_weight(dw.data());weight.layout=QuantLayout::Bf16HcUp16;
    std::vector<float> activation(static_cast<std::size_t>(k)*tokens);
    fill_uniform(activation,4802,-.5F,.5F);
    if(wide_range)for(int t=0;t<tokens;++t)activation[t*k]=512.F;
    round_to_a16(activation,half);
    std::vector<std::uint16_t> input(activation.size());
    for(std::size_t i=0;i<input.size();++i)input[i]=a16_bits(activation[i],half);
    auto dx=to_device(input);GuardedDeviceBuffer dy(static_cast<std::size_t>(n)*tokens*2);
    const auto capacity=std::max<std::size_t>(256,ops::linear_workspace_capacity_bytes(
        QType::BF16_CTRL,n,k,ops::LinearPolicy::A16Only,tokens,tokens));
    GuardedDeviceBuffer guarded(capacity);WorkspaceArena scratch(DeviceSpan{guarded.data(),capacity});
    Tensor x(dx.p,half?DType::FP16:DType::BF16,{k,tokens}),out(dy.data(),x.dtype,{n,tokens});
    if(!half && tokens==1){
        for(auto policy:{ops::LinearPolicy::AllowA8,ops::LinearPolicy::AllowA4}){
            bool rejected=false;
            try{ops::linear(x,weight,out,policy,scratch,nullptr);}
            catch(const std::invalid_argument&){rejected=true;}
            if(!rejected)throw std::runtime_error("packed HC incorrectly admits a non-A16 control policy");
        }
    }
    cudaStream_t stream;CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));cuda_synchronize();
    CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    ops::linear(x,weight,out,ops::LinearPolicy::A16Only,scratch,stream);
    cudaGraph_t graph;cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamEndCapture(stream,&graph));CUDA_CHECK(cudaGraphInstantiate(&exec,graph,0));
    int failures=0;
    for(int replay=0;replay<2;++replay){
        if(replay){
            for(std::size_t i=0;i<input.size();++i){activation[i]=-activation[i];input[i]^=0x8000;}
            dx.copy_from_host(input.data(),input.size()*2);cuda_synchronize();
        }
        dy.fill(0xff);
        CUDA_CHECK(cudaGraphLaunch(exec,stream));cuda_synchronize(stream);
        const auto bits=from_device<std::uint16_t>(dy.data(),static_cast<std::size_t>(n)*tokens);
        std::vector<double> actual,reference;
        std::vector<std::uint16_t> exact,rounded_bits;
        const std::vector<int> selected=tokens<=6?sampled_tokens(tokens):std::vector<int>{0,tokens/2,tokens-1};
        for(int token:selected)for(int row=0;row<n;++row){
            const auto word=bits[static_cast<std::size_t>(token)*n+row];
            const double dot=dot_fp64(host,row,std::span(activation).subspan(static_cast<std::size_t>(token)*k,k));
            actual.push_back(a16_float(word,half));reference.push_back(dot);
            if(!half){rounded_bits.push_back(word);exact.push_back(f32_to_bf16(static_cast<float>(dot)));}
        }
        failures+=verify_reduction("packed HC Linear represented-input FP64 T="+std::to_string(tokens),
            actual,reference,half?ReductionCriterion{1./1024,1e-6,2./1024}:kA16Tolerance);
        if(!half)failures+=verify_exact("packed HC BF16 original-dot rounding",rounded_bits,exact);
        failures+=verify_exact("packed HC immutable original words",from_device<std::uint16_t>(dw.data(),packed.size()),packed);
        failures+=verify_exact("packed HC immutable input",from_device<std::uint16_t>(dx,input.size()),input);
        failures+=dy.verify_guards("packed HC output");failures+=dw.verify_guards("packed HC weight");
        failures+=guarded.verify_guards("packed HC workspace");
    }
    CUDA_CHECK(cudaGraphExecDestroy(exec));CUDA_CHECK(cudaGraphDestroy(graph));CUDA_CHECK(cudaStreamDestroy(stream));
    return failures;
}

int run_packed_hc_linear(){
    int failures=0;
    for(int tokens:{1,5,6,64,65,256,1922})for(bool half:{false,true})
        failures+=run_packed_hc_case(tokens,half);
    failures+=run_packed_hc_case(5,true,true);
    failures+=run_packed_hc_case(65,true,true);
    return failures;
}

int run_indexed_case(int tokens,bool half){
    DeviceWeight weight(make_patterned(259,2048,7011));
    std::vector<float> input(2048*tokens);fill_uniform(input,7012,-.5F,.5F);round_to_a16(input,half);
    std::vector<int> rows{0,1,7,31,32,128,257,258,-1,-1};
    auto dx=to_device_a16(input,half),di=to_device(rows);
    GuardedDeviceBuffer output(rows.size()*tokens*2);
    Tensor x(dx.p,half?DType::FP16:DType::BF16,{2048,tokens}),ids(di.p,DType::I32,{int(rows.size())});
    Tensor out(output.data(),DType::BF16,{int(rows.size()),tokens});
    cudaStream_t stream;cudaGraph_t graph;cudaGraphExec_t executable;
    cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"indexed Linear stream");cuda_synchronize();
    cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"indexed Linear capture");
    ops::indexed_linear(x,weight.view(),ids,out,stream);
    cuda_check(cudaStreamEndCapture(stream,&graph),"indexed Linear capture end");
    cuda_check(cudaGraphInstantiate(&executable,graph,0),"indexed Linear instantiate");
    int failures=0;
    for(int replay=0;replay<2;++replay){
        if(replay){for(auto& v:input)v=-v;std::vector<std::uint16_t> bits(input.size());
            for(std::size_t i=0;i<bits.size();++i)bits[i]=a16_bits(input[i],half);dx.copy_from_host(bits.data(),bits.size()*2);
            rows[1]=2;di.copy_from_host(rows.data(),rows.size()*4);cuda_synchronize();}
        cuda_check(cudaGraphLaunch(executable,stream),"indexed Linear replay");cuda_synchronize(stream);
        const auto actual=from_device<std::uint16_t>(output.data(),rows.size()*tokens);
        std::vector<std::uint16_t> expected(actual.size());
        std::vector<double> values,reference;
        for(int t=0;t<tokens;++t)for(int i=0;i<int(rows.size());++i){
            if(rows[i]<0)expected[t*rows.size()+i]=0xff80;
            else{
                const double dot=dot_fp64(weight.host,rows[i],std::span(input).subspan(t*2048,2048));
                reference.push_back(dot);values.push_back(bf16_to_f32(actual[t*rows.size()+i]));
                expected[t*rows.size()+i]=f32_to_bf16(static_cast<float>(dot));
            }
        }
        failures+=verify_reduction("indexed Linear complete represented-input FP64 formula",values,reference,kA16Tolerance);
        failures+=verify_exact("indexed original BF16 head / FP64 output and padding",actual,expected);
        failures+=output.verify_guards("indexed Linear output");failures+=weight.verify_preserved("indexed Linear weight");
    }
    cuda_check(cudaGraphExecDestroy(executable),"indexed Linear exec destroy");cuda_check(cudaGraphDestroy(graph),"indexed Linear destroy");
    cuda_check(cudaStreamDestroy(stream),"indexed Linear stream destroy");return failures;
}

int run_vocabulary_linear(){
    int failures=0;
#ifdef NINFER_VOLTA_BUILD
    for(int n:{62080,124160,248320})for(int tokens:{1,6})
        failures+=run_half_activation_case(n,2048,tokens,true);
#endif
    return failures;
}

int run_fp16_linear() {
    int failures = 0;
#ifdef NINFER_VOLTA_BUILD
    for(auto [n,k]:std::vector<std::pair<int,int>>{{8,2048},{640,2048},{1024,2048},{2048,1024},{2048,2048},{256,8192},{8192,256},{62080,2048}})
        for(int tokens:{1,2,3,4,5,6,31,65,1024})failures+=run_half_activation_case(n,k,tokens);
    failures+=run_half_activation_case(62080,2048,5,true);
    failures+=run_half_activation_case(640,2048,65,false,true);
    failures+=run_half_activation_case(640,2048,65,true,true);
    failures+=run_half_activation_case(640,2048,7685);
    failures+=run_half_activation_case(2048,1024,7685);
    failures+=run_vocabulary_linear();
#endif
    return failures;
}

int run_bf16_linear() {
    int failures = run_fp16_linear()+run_packed_hc_linear();
    for(int t:{1,5,6})for(bool half:{false,true})failures+=run_indexed_case(t,half);
#ifdef NINFER_VOLTA_BUILD
    failures+=guarded_rounding_case(6);
    failures+=guarded_rounding_case(65);
    for(const auto [rows,columns]:std::vector<std::pair<int,int>>{{8,2048},{32,2048},{256,2048},{512,2048},{640,2048},{2048,1024},
            {2048,2048},{2048,4096},{256,8192},{8192,256},{8192,2048},{62080,2048},{124160,2048}}){
        DeviceWeight weight(make_patterned(rows,columns,390U+rows));
        for(int tokens:{1,4,5,6,8,24,32,65,128,1024})failures+=run_bf16_linear_case(weight,tokens);
        // Cold MTP replay expands each token to four HC columns: a six-token
        // prompt plus all six verifier columns reaches T48. Cover its partial
        // tile and the widened dispatch boundary with the same FP64 oracle.
        if(rows==2048 && columns==2048)
            for(int tokens:{36,40,44,48,64})failures+=run_bf16_linear_case(weight,tokens);
    }
    DeviceWeight conv_projection(make_patterned(1280, 5120, 397U));
    DeviceWeight selector_projection(make_patterned(256, 5120, 399U));
    for (const std::int32_t tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                                    17, 32, 128}) {
        failures += run_bf16_linear_case(conv_projection, tokens);
        failures += run_bf16_linear_case(selector_projection, tokens);
    }
    for (const std::int32_t rows : {32768, 62080}) {
        HostWeight host = make_patterned(rows, 5120, 403U);
        // Cover BF16 significands and exponents, including values below FP16's
        // normal range. The oracle still consumes the original BF16 values.
        for (std::size_t i = 0; i < host.bits.size(); ++i) {
            const float value = bf16_to_f32(host.bits[i]);
            host.bits[i] = f32_to_bf16(std::ldexp(value * 1.203125F,
                                               -static_cast<int>((i * 17) % 15)));
        }
        DeviceWeight head(std::move(host));
        for (const std::int32_t tokens : {1, 2, 3, 4, 7, 8, 9}) {
            failures += run_bf16_linear_case(head, tokens);
        }
    }
#endif
    DeviceWeight attention_weight(make_patterned(14336, 5120, 401U));
    for (const std::int32_t tokens : {1, 2, 4, 8, 16, 17, 27, 28, 32, 33, 128, 129, 1024}) {
        failures += run_bf16_linear_case(attention_weight, tokens);
    }
    DeviceWeight output_weight(make_patterned(5120, 6144, 409U));
    for (const std::int32_t tokens : {1, 2, 4, 8, 16, 27, 28, 32, 33, 127, 128, 129, 1024, 1536}) {
        failures += run_bf16_linear_case(output_weight, tokens);
    }
    DeviceWeight attention_shard(make_patterned(7168, 5120, 419U));
    DeviceWeight output_shard(make_patterned(5120, 3072, 421U));
    for (const std::int32_t tokens : {1, 8, 33}) {
        failures += run_bf16_linear_case(attention_shard, tokens);
        failures += run_bf16_linear_case(output_shard, tokens);
    }
    return failures;
}

} // namespace

int main(int argc,char** argv) {
    if(argc!=1 && !(argc==2 && (std::string(argv[1])=="--fp16" || std::string(argv[1])=="--packed-hc" || std::string(argv[1])=="--vocabulary")))return 2;
    if (ninfer::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    try {
        const bool packed=argc==2 && std::string(argv[1])=="--packed-hc";
        const bool vocabulary=argc==2 && std::string(argv[1])=="--vocabulary";
        const int failures = vocabulary?run_vocabulary_linear():packed?run_packed_hc_linear():argc==2?run_fp16_linear():run_bf16_linear();
        std::cout << (failures == 0 ? "OK" : "FAIL")
                  << (vocabulary?" vocabulary original BF16 / FP16 input / BF16 output Linear\n":packed?" packed HC BF16/FP16 Linear\n":argc==2?" FP16 activations / original BF16 Linear\n":" BF16_A16 Linear\n");
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "BF16_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
