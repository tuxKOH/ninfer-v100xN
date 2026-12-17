#pragma once

// Private SM70 A16/FP32 MoE implementation. Included inside nvfp4.cu's
// implementation namespace, after the shared exact router and routing planner.
// E2M1 * E4M3 has at most seven significant bits and is represented exactly
// by normal FP16. The original FP32 tensor multiplier is applied after the
// contraction. Neither checkpoint codes nor scales are changed or duplicated.

#include "ops/sparse_moe/nvfp4_router_tile.cuh"

// Scores are exact promotions of FP32 K64 joins. FP32 comparisons select
// the top eight and the FP64 softmax uses the original score and sum order.
// Packed short W13 takes the ordered IDs and owns the rest of the route plan.
template<bool TileSelection,bool DeferRoutePlan>
__device__ void fast_moe_short_select_plan(
    const volatile double* scores,int* ids,double* alpha,double* shared,
    int* groups,int* group_count,int tokens,const uint4* tiles){
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
    // Eight warps own eight token rows and the two slot masks cover all
    // 8*8 routes. Each expert occurs at most once per token, so an expert's
    // group still fits its eight-row payload (two header words + eight slots).
    __shared__ float selected[8][8];
    __shared__ int route_ids[64],warp_ends[8];
    __shared__ unsigned route_mask[2][256];
    __shared__ unsigned candidates[TileSelection ? 8 : 1][32];
    route_mask[0][tid] = 0;
    route_mask[1][tid] = 0;
    if(warp<tokens){
        bool selected_from_tiles = false;
        if constexpr(TileSelection)
            selected_from_tiles = select_short_router_tiles(tiles + warp * 32, scores + warp * 257,
                lane, ids + warp * 8, route_ids + warp * 8, selected[warp], candidates[warp]);
        if(!selected_from_tiles){
            float values[8];
#pragma unroll
            for(int i=0;i<8;++i)values[i]=scores[warp*257+lane+i*32];
            for(int route=0;route<8;++route){
                float best=-CUDART_INF_F;int id=0x7fffffff;
#pragma unroll
                for(int i=0;i<8;++i){
                    const int candidate=lane+i*32;
                    if(values[i]>best || (values[i]==best && candidate<id)){best=values[i];id=candidate;}
                }
                for(int d=16;d;d/=2){
                    const float other=__shfl_down_sync(0xffffffffU,best,d);
                    const int other_id=__shfl_down_sync(0xffffffffU,id,d);
                    if(other>best || (other==best && other_id<id)){best=other;id=other_id;}
                }
                id=__shfl_sync(0xffffffffU,id,0);
                if(lane==0){ids[warp*8+route]=id;route_ids[warp*8+route]=id;selected[warp][route]=best;}
                if(lane==id%32)values[id/32]=-CUDART_INF_F;
                __syncwarp();
            }
        }
        if constexpr(!DeferRoutePlan){
            const double exponential=lane<8?exp(static_cast<double>(selected[warp][lane])-static_cast<double>(selected[warp][0])):0.;
            double denominator=warp_sum(exponential);denominator=__shfl_sync(0xffffffffU,denominator,0);
            if(lane<8)alpha[warp*8+lane]=exponential/denominator;
            if(lane==0)shared[warp]=1./(1.+exp(-scores[warp*257+256]));
        }
    }
    __syncthreads();
    if constexpr(DeferRoutePlan)return;
    // Each warp covers a disjoint 32-slot range. Only the first
    // lane for a given expert publishes the bitset for that range.
    const unsigned valid = __ballot_sync(0xffffffffU, tid < tokens * 8);
    if (tid < tokens * 8) {
        const int expert = route_ids[tid];
        const unsigned matches = __match_any_sync(valid, expert);
        if (lane == __ffs(matches) - 1 && static_cast<unsigned>(expert) < 256) {
            route_mask[warp][expert] = matches;
        }
    }
    __syncthreads();
    unsigned first = route_mask[0][tid];
    unsigned second = route_mask[1][tid];
    const int count = __popc(first) + __popc(second);
    const int active=count!=0;
    int scan=active;
    for(int d=1;d<32;d*=2){
        const int previous=__shfl_up_sync(0xffffffffU,scan,d);
        if(lane>=d)scan+=previous;
    }
    if(lane==31)warp_ends[warp]=scan;
    __syncthreads();
    if(warp==0){
        int sum=lane<8?warp_ends[lane]:0;
        for(int d=1;d<8;d*=2){
            const int previous=__shfl_up_sync(0xffffffffU,sum,d);
            if(lane>=d)sum+=previous;
        }
        if(lane<8)warp_ends[lane]=sum;
    }
    __syncthreads();
    const int index=(warp?warp_ends[warp-1]:0)+scan-active;
    if(active){
        int* group=groups+index*10;group[0]=count;group[1]=tid;
        int row = 0;
        while (first) {
            group[2 + row++] = __ffs(first) - 1;
            first &= first - 1;
        }
        while (second) {
            group[2 + row++] = 32 + __ffs(second) - 1;
            second &= second - 1;
        }
    }
    if(tid==255)*group_count=index+active;
}

// Nonnegative finite E4M3FN scale words, converted exactly after scaling by 2^7.
__device__ __forceinline__ __half2 compensated_group_scale(unsigned code) {
    const unsigned normal = (code << 7) + 0x3c00U;
    const unsigned subnormal =
        (__byte_perm(0x3a383400U, 0x3f3e3d3cU, code & 7U) & 0xffU) << 8;
    const auto bits = static_cast<unsigned short>(code >= 8 ? normal : subnormal);
    return __half2half2(__ushort_as_half(bits));
}

template<bool Quantized,int I,bool PackedW13=false>
__device__ void fast_moe_weight(const void* bank,const unsigned char* scales,
    int expert,int row,int parent,int first,__half (&out)[16]){
    const auto index=static_cast<std::int64_t>(expert)*(2*I)+parent*I+row;
    if constexpr(Quantized){
        detail::PackedW13Position position;
        if constexpr (PackedW13) {
            position=detail::packed_w13_group<I>(expert,parent,row,first/16);
        } else {
            const auto group=detail::nvfp4_qpn_group<I,2048>(expert*2+parent,row,first/16);
            position={group,group};
        }
        const auto* codes=static_cast<const uint2*>(bank)+position.code_word;
        const uint2 raw=__ldg(codes);
        __align__(16) __half2 pairs[8];
        auto& first_half = *reinterpret_cast<__half2(*)[4]>(&pairs[0]);
        auto& second_half = *reinterpret_cast<__half2(*)[4]>(&pairs[4]);
        code_pairs(raw.x, first_half);
        code_pairs(raw.y, second_half);
        const __half2 scale=__float2half2_rn(qpn_scale(scales[position.scale_byte]));
#pragma unroll
        for (int j = 0; j < 8; ++j) pairs[j] = __hmul2(pairs[j], scale);
        // Volta QPN consumes (k,k+4) pairs, as shared_activation_pairs does.
        *reinterpret_cast<uint4*>(&out[0])=*reinterpret_cast<const uint4*>(&pairs[0]);
        *reinterpret_cast<uint4*>(&out[8])=*reinterpret_cast<const uint4*>(&pairs[4]);
    }else{
        const auto* weight=static_cast<const __nv_bfloat16*>(bank)+index*2048+first;
        const uint4 raw[2]{__ldg(reinterpret_cast<const uint4*>(weight)),__ldg(reinterpret_cast<const uint4*>(weight+8))};
        const auto* values=reinterpret_cast<const __nv_bfloat16*>(raw);
        __align__(16) __half sequential[16];
#pragma unroll
        for(int j=0;j<16;++j)sequential[j]=__float2half_rn(__bfloat162float(values[j]));
        __align__(16) unsigned packed[8];shared_activation_pairs(sequential,packed);
        *reinterpret_cast<uint4*>(&out[0])=*reinterpret_cast<const uint4*>(&packed[0]);
        *reinterpret_cast<uint4*>(&out[8])=*reinterpret_cast<const uint4*>(&packed[4]);
    }
}

// 1Cat's short W13 schedule splits K over eight producer warps. Each warp
// contracts the same K256 span used by wide prefill, whose eight partial
// joins follow the identical order. Original packed weights decode in registers.
template<bool Quantized,int I,class A16,int N=32,bool PackedW13=false,bool VectorDraftInput=false>
__global__ __launch_bounds__(N*8,N==8?8:2) void fast_moe_short_up_split8(
    const A16* input,const int* groups,const int* group_count,const void* weights,
    const unsigned char* scales,const float* multipliers,__half* hidden,const __half* input_instruction){
    if(blockIdx.y>=*group_count)return;
    const auto* group=groups+blockIdx.y*10;
    const int count=group[0],expert=group[1],lane=threadIdx.x&31,warp=threadIdx.x/32;
    const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0);
    static_assert(N==8 || N==32);
    static_assert(!VectorDraftInput || (!Quantized && I==128 && N==8 && std::is_same_v<A16,__half>));
    // A single active query needs more independent output tiles. Quadpairs
    // then divide K256 products rather than output rows, retaining all eight
    // original products and their chronological join.
    const int split=warp*(32/N)+qp/(N/8),row=blockIdx.x*N+(qp%(N/8))*8+r;
    float accum[2][8]={};
    for(int first=split*256;first<(split+1)*256;first+=16){
        unsigned a[8]={};
        // Vector reads preserve the unscaled A16 -> FP16 image and K8 order.
        // Native BF16 I128/I256 retains the faster scalar-load schedule.
        if constexpr(Quantized && I==128){
            if(r<count){
                const auto* image=input_instruction+static_cast<std::int64_t>(group[2+r]/8)*2048+first;
#pragma unroll
                for(int part=0;part<2;++part){
                    const uint4 word=__ldg(reinterpret_cast<const uint4*>(image+part*8));
                    a[part*4]=word.x;a[part*4+1]=word.y;a[part*4+2]=word.z;a[part*4+3]=word.w;
                }
            }
        }else if constexpr(VectorDraftInput){
            if(r<count){
                const auto* source=input+static_cast<std::int64_t>(group[2+r]/8)*2048+first;
#pragma unroll
                for(int part=0;part<2;++part){
                    const auto raw=__ldg(reinterpret_cast<const uint4*>(source+part*8));
                    const auto pairs=detail::volta_instruction_pack8(raw);
                    a[part*4]=pairs.x;a[part*4+1]=pairs.y;a[part*4+2]=pairs.z;a[part*4+3]=pairs.w;
                }
            }
        }else if constexpr(Quantized || I==512){
            if(r<count){
                const auto* source=input+static_cast<std::int64_t>(group[2+r]/8)*2048+first;
                const uint4 raw[2]{__ldg(reinterpret_cast<const uint4*>(source)),__ldg(reinterpret_cast<const uint4*>(source+8))};
                const auto* values=reinterpret_cast<const A16*>(raw);
                __align__(16) __half image[16];
#pragma unroll
                for(int j=0;j<16;++j)image[j]=__float2half_rn(detail::a16_value(values[j]));
                shared_activation_pairs(image,a);
            }
        }else{
            __align__(16) __half image[16];
#pragma unroll
            for(int j=0;j<16;++j)image[j]=r<count?__float2half_rn(detail::a16_value(
                input[static_cast<std::int64_t>(group[2+r]/8)*2048+first+j])):__float2half_rn(0.F);
            shared_activation_pairs(image,a);
        }
#pragma unroll
        for(int parent=0;parent<2;++parent){
            __align__(16) __half w[16];
            fast_moe_weight<Quantized,I,PackedW13>(weights,scales,expert,row,parent,first,w);
            const auto* b=reinterpret_cast<const unsigned*>(w);
#pragma unroll
            for(int step=0;step<4;++step)volta_mma_qp_n(accum[parent],a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
        }
    }
    __shared__ float partial[2][8][8*N];
#pragma unroll
    for(int parent=0;parent<2;++parent)for(int i=0;i<8;++i){
        const int token=(i&2)|((lane&16)?4:0)|(lane&1);
        const int col=(qp%(N/8))*8+(i&1)+(((lane>>1)&1)<<1)+((i>>2)<<2);
        partial[parent][split][token*N+col]=accum[parent][i];
    }
    __syncthreads();
    const int token=threadIdx.x/N,col=threadIdx.x%N;
    if(token>=count)return;
    float gate=0,up=0;
#pragma unroll
    for(int split=0;split<8;++split){gate+=partial[0][split][threadIdx.x];up+=partial[1][split][threadIdx.x];}
    if constexpr(Quantized){gate*=multipliers[expert*2];up*=multipliers[expert*2+1];}
    hidden[static_cast<std::int64_t>(group[2+token])*I+blockIdx.x*N+col]=__float2half_rn(gate/(1.F+expf(-gate))*up);
}

// Prefetch the next K16 operands before decoding and accumulating the current tile.
struct ShortW13Operand {
    uint2 codes;
    unsigned scale;
    uint4 activation[2];
};

__device__ __forceinline__ ShortW13Operand load_short_w13_operand(
    const uint2* codes, const unsigned char* scales, const uint4* activation, int part) {
    ShortW13Operand operands;
    operands.codes = __ldg(codes + part * 32);
    operands.scale = scales[part * 32];
    operands.activation[0] = activation ? __ldg(activation + part * 2) : uint4{};
    operands.activation[1] = activation ? __ldg(activation + part * 2 + 1) : uint4{};
    return operands;
}

__device__ __forceinline__ void accumulate_short_w13_operand(
    const ShortW13Operand& operand, float (&products)[8]) {
    const auto scale = compensated_group_scale(operand.scale);
    __align__(16) __half2 pairs[8];
    qpn_scale_code_pairs(operand.codes.x, scale, *reinterpret_cast<__half2(*)[4]>(&pairs[0]));
    qpn_scale_code_pairs(operand.codes.y, scale, *reinterpret_cast<__half2(*)[4]>(&pairs[4]));
    const auto* weights = reinterpret_cast<const unsigned*>(pairs);
    const uint4 a0 = operand.activation[0];
    const uint4 a1 = operand.activation[1];
    volta_mma_qp_n(products, a0.x, a0.y, weights[0], weights[1]);
    volta_mma_qp_n(products, a0.z, a0.w, weights[2], weights[3]);
    volta_mma_qp_n(products, a1.x, a1.y, weights[4], weights[5]);
    volta_mma_qp_n(products, a1.z, a1.w, weights[6], weights[7]);
}

// For FP16 I128 at T4 and T5, each warp splits its quadpairs between gate and up.
// Each parent retains all eight original K256 accumulators and their
// chronological Split8 join before the common FP16 SwiGLU publication.
__global__ __launch_bounds__(128, 2) void fast_moe_short_up_split8_i128(
    const int* groups, const int* group_count, const void* weights,
    const unsigned char* scales, const float* multipliers, __half* hidden,
    const __half* input_instruction) {
    if (blockIdx.y >= *group_count) return;
    constexpr int rows = 8;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid / 32;
    const int quadpair = (lane >> 2) & 3;
    const int parent = quadpair / 2;
    const int split = warp * 2 + quadpair % 2;
    const int lane_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int first_col = blockIdx.x * rows;
    const int row = first_col + lane_row;
    const auto* group = groups + blockIdx.y * 10;
    const int routes = group[0];
    const int expert = group[1];
    const auto* operand = lane_row < routes
        ? input_instruction + static_cast<std::int64_t>(group[2 + lane_row] / 8) * 2048
        : nullptr;

    float products[8]{};
    const auto first = detail::nvfp4_qpn_group<128,2048>(expert*2+parent,row,split*16);
    const auto* code_source = static_cast<const uint2*>(weights) + first;
    const auto* scale_source = scales + first;
    const auto* activation = operand ? reinterpret_cast<const uint4*>(operand + split*256) : nullptr;
    ShortW13Operand current = load_short_w13_operand(code_source, scale_source, activation, 0);
#pragma unroll 1
    for (int part = 1; part < 16; ++part) {
        const auto next = load_short_w13_operand(code_source, scale_source, activation, part);
        accumulate_short_w13_operand(current, products);
        current = next;
    }
    accumulate_short_w13_operand(current, products);

    __shared__ float partials[2][8][8 * rows];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col = (i & 1) + (((lane >> 1) & 1) << 1) + ((i >> 2) << 2);
        partials[parent][split][token * rows + col] = products[i];
    }
    __syncthreads();

    const int token = tid / rows;
    const int col = tid % rows;
    if (token >= routes) return;
    float gate = 0;
    float up = 0;
#pragma unroll
    for (int split_index = 0; split_index < 8; ++split_index) {
        gate += partials[0][split_index][tid];
        up += partials[1][split_index][tid];
    }
    // Compensated weights enter MMA divided by 2^7. Restore the two
    // original FP32 projections before the checkpoint multipliers.
    gate *= 0x1p7F;
    up *= 0x1p7F;
    gate *= multipliers[expert * 2];
    up *= multipliers[expert * 2 + 1];
    // W2 reads each rounded FP16 K8 tile in its Volta K4 pair order.
    const int hidden_col = (col & 3) * 2 + col / 4;
    hidden[static_cast<std::int64_t>(group[2 + token]) * 128 + first_col + hidden_col] =
        __float2half_rn(gate / (1.F + expf(-gate)) * up);
}

struct ShortW13Activation {
    uint4 lo;
    uint4 hi;
};

__device__ __forceinline__ ShortW13Activation load_short_w13_activation(const uint4* base, int part) {
    if (!base) return {};
    return {__ldg(base + part * 2), __ldg(base + part * 2 + 1)};
}

__device__ __forceinline__ void accumulate_w13_packed_pair(
    uint4 codes, unsigned scales, ShortW13Activation even, ShortW13Activation odd,
    float (&products)[8]) {
    accumulate_short_w13_operand({{codes.x, codes.y}, scales & 0xffU, {even.lo, even.hi}}, products);
    accumulate_short_w13_operand({{codes.z, codes.w}, (scales >> 8) & 0xffU, {odd.lo, odd.hi}}, products);
}

__device__ __forceinline__ uint4 advance_short_w13_scales(uint4 scales) {
    return {__byte_perm(scales.x, scales.y, 0x5432),
            __byte_perm(scales.y, scales.z, 0x5432),
            __byte_perm(scales.z, scales.w, 0x5432),
            scales.w >> 16};
}

struct ShortW13Control {
    const volatile double* scores;
    const int* ids;
    double* alpha;
    double* shared_scale;
    int tokens;
};

__device__ __forceinline__ void publish_short_route_weights(const ShortW13Control& control) {
    const auto lane = threadIdx.x & 31;
    for (int token = threadIdx.x / 32; token < control.tokens; token += 4) {
        const auto* ids = control.ids + token * 8;
        const auto* scores = control.scores + token * 257;
        const double largest = scores[ids[0]];
        const double exponential = lane < 8 ? exp(scores[ids[lane]] - largest) : 0.;
        double denominator = warp_sum(exponential);
        denominator = __shfl_sync(0xffffffffU, denominator, 0);
        if (lane < 8) control.alpha[token * 8 + lane] = exponential / denominator;
        if (lane == 0) control.shared_scale[token] = 1. / (1. + exp(-scores[256]));
    }
}

__device__ __forceinline__ bool find_short_w13_group(
    const ShortW13Control& control, int slot, int* group) {
    const int lane = threadIdx.x & 31;
    if (threadIdx.x < 32) {
        const int expert = control.ids[slot];
        const bool match_first = control.ids[lane] == expert;
        const bool match_second = lane + 32 < control.tokens * 8 &&
                                  control.ids[lane + 32] == expert;
        unsigned first = __ballot_sync(0xffffffffU, match_first);
        unsigned second = __ballot_sync(0xffffffffU, match_second);
        const int leader = first ? __ffs(first) - 1 : 32 + __ffs(second) - 1;
        // One lane per matching route. Prefix popcounts preserve the
        // original ascending slot order across both 32-slot halves.
        const unsigned below = (1U << lane) - 1U;
        if (lane == 0) {
            group[0] = leader == slot ? __popc(first) + __popc(second) : 0;
            group[1] = expert;
        }
        if (match_first) group[2 + __popc(first & below)] = lane;
        if (match_second) group[2 + __popc(first) + __popc(second & below)] = lane + 32;
    }
    __syncthreads();
    return group[0] != 0;
}

template<int I,bool DeferPlan>
__global__ __launch_bounds__(128, 2) void fast_moe_short_up_split8_packed_k32(
    const void* weights, const unsigned char* scales, const float* multipliers,
    __half* hidden, const __half* input_instruction, ShortW13Control control,
    const int* groups, const int* group_count) {
    // W13 needs the ordered expert IDs. Its independent CTA normalizes the
    // scores while the expert CTAs contract the original weight shards.
    if constexpr (DeferPlan) {
        if (blockIdx.y == gridDim.y - 1) {
            if (blockIdx.x == 0) publish_short_route_weights(control);
            return;
        }
    } else if (blockIdx.y >= *group_count) return;
    constexpr int rows = 8;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid / 32;
    const int quadpair = (lane >> 2) & 3;
    const int parent = quadpair / 2;
    const int split = warp * 2 + quadpair % 2;
    const int lane_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int first_col = blockIdx.x * rows;
    const int* group;
    if constexpr (DeferPlan) {
        __shared__ int local_group[10];
        if (!find_short_w13_group(control, blockIdx.y, local_group)) return;
        group = local_group;
    } else {
        group = groups + blockIdx.y * 10;
    }
    const int routes = group[0];
    const int expert = group[1];
    const auto* operand = lane_row < routes
        ? input_instruction + static_cast<std::int64_t>(group[2 + lane_row] / 8) * 2048
        : nullptr;

    float products[8]{};
    const auto warp_record = (static_cast<std::int64_t>(expert) * (I / rows) + blockIdx.x) * 4 + warp;
    const auto* pairs = static_cast<const uint4*>(weights) + warp_record * 8 * 32 + lane;
    auto scale_raster = __ldg(reinterpret_cast<const uint4*>(scales) + warp_record * 32 + lane);
    const auto* activation = operand ? reinterpret_cast<const uint4*>(operand + split * 256) : nullptr;
    // Stream the packed code plane while the scale and activation loads
    // retain the ordinary cache policy.
    auto codes = __ldcs(pairs);
    auto even = load_short_w13_activation(activation, 0);
#pragma unroll 1
    for (int pair = 0; pair < 7; ++pair) {
        const auto next_codes = __ldcs(pairs + (pair + 1) * 32);
        const auto odd = load_short_w13_activation(activation, pair * 2 + 1);
        accumulate_short_w13_operand({{codes.x, codes.y}, scale_raster.x & 0xffU, {even.lo, even.hi}}, products);
        const auto next_even = load_short_w13_activation(activation, pair * 2 + 2);
        accumulate_short_w13_operand({{codes.z, codes.w}, (scale_raster.x >> 8) & 0xffU, {odd.lo, odd.hi}}, products);
        scale_raster = advance_short_w13_scales(scale_raster);
        codes = next_codes;
        even = next_even;
    }
    accumulate_w13_packed_pair(codes, scale_raster.x, even, load_short_w13_activation(activation, 15), products);

    __shared__ float partials[2][8][8 * rows];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col = (i & 1) + (((lane >> 1) & 1) << 1) + ((i >> 2) << 2);
        // The eight-row warp store otherwise selects only four banks.
        // Fold row bit 2, parent and split parity into three unused bank
        // bits. A contiguous warp read remains a permutation of all banks.
        const int index=token*rows+col;
        const int mask=DeferPlan?0:((token&4)<<2)^(parent<<2)^(split&1);
        partials[parent][split][index^mask]=products[i];
    }
    __syncthreads();

    const int token = tid / rows;
    const int col = tid % rows;
    if (token >= routes) return;
    float gate = 0;
    float up = 0;
#pragma unroll
    for (int split_index = 0; split_index < 8; ++split_index) {
        const int index=DeferPlan?tid:tid^((tid&32)>>1)^(split_index&1);
        gate += partials[0][split_index][index];
        up += partials[1][split_index][index^(DeferPlan?0:4)];
    }
    // Compensated weights enter MMA divided by 2^7. Restore the two
    // original FP32 projections before the checkpoint multipliers.
    gate *= 0x1p7F;
    up *= 0x1p7F;
    gate *= multipliers[expert * 2];
    up *= multipliers[expert * 2 + 1];
    // W2 reads each rounded FP16 K8 tile in its Volta K4 pair order.
    const int hidden_col = (col & 3) * 2 + col / 4;
    hidden[static_cast<std::int64_t>(group[2 + token]) * I + first_col + hidden_col] =
        __float2half_rn(gate / (1.F + expf(-gate)) * up);
}

// 1Cat's four-warp W13 prefill tile: two N32 producer groups and two M
// groups reuse each register-decoded original weight over 16/32 tokens.
// K256 FP32 joins match the short Split8 route exactly in association.
template<bool Quantized,int I,int Rows,bool PackedW13=false>
__global__ __launch_bounds__(128,2) void fast_moe_prefill_up_n64(
    const __half* input_image,const int* groups,const int* group_count,
    const void* weights,const unsigned char* scales,const float* multipliers,__half* hidden){
    if(blockIdx.y>=*group_count)return;
    constexpr int M=Rows/16;
    const auto* group=groups+blockIdx.y*(Rows+2);
    const int count=group[0],expert=group[1],tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const int wm=warp/2,wn=warp%2,qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0);
    const int output_row=blockIdx.x*64+wn*32+qp*8+r;
    __shared__ __align__(16) __half activation[Rows][72];
    float total[2][M][8]={};
    for(int chunk=0;chunk<2048;chunk+=256){
        float products[2][M][8]={};
        for(int first=chunk;first<chunk+256;first+=64){
            for(int pack=tid;pack<Rows*8;pack+=128){
                const int token=pack/8,col=(pack%8)*8;
                const auto* source=token<count?input_image+static_cast<std::int64_t>(group[token+2]/8)*2048+first+col:nullptr;
                const uint4 raw=source?__ldg(reinterpret_cast<const uint4*>(source)):make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&activation[token][col])=raw;
            }
            __syncthreads();
            if constexpr (PackedW13) {
                // Consume both K16 code words of each aligned K32 vector.
                // Each K32 pair consumes its two original scale bytes together.
                // Parent iterations use independent accumulators. Each one
                // retains its original K16 and K4 order.
#pragma unroll 1
                for (int pair=0; pair<2; ++pair) {
#pragma unroll
                    for (int parent=0; parent<2; ++parent) {
                        const auto location=detail::packed_w13_group<I>(expert,parent,output_row,first/16+pair*2);
                        const auto* packed=static_cast<const uint4*>(weights)+location.code_word/2;
                        const unsigned scale_pair=__ldg(reinterpret_cast<const unsigned short*>(scales+location.scale_byte));
                        const uint4 code=__ldg(packed);
#pragma unroll
                        for (int part=0; part<2; ++part) {
                            const unsigned char scale_byte=(scale_pair>>(8*part))&0xffU;
                            const __half2 scale=__float2half2_rn(qpn_scale(scale_byte));
                            __align__(16) __half2 weight[8];
                            code_pairs(part?code.z:code.x,*reinterpret_cast<__half2(*)[4]>(&weight[0]));
                            code_pairs(part?code.w:code.y,*reinterpret_cast<__half2(*)[4]>(&weight[4]));
#pragma unroll
                            for (int j=0; j<8; ++j) weight[j]=__hmul2(weight[j],scale);
                            const auto* b=reinterpret_cast<const unsigned*>(weight);
#pragma unroll
                            for (int m=0; m<M; ++m) {
                                unsigned a[8];
                                detail::volta_instruction_load16(&activation[wm*(Rows/2)+m*8+r][(pair*2+part)*16],a);
#pragma unroll
                                for (int step=0; step<4; ++step)
                                    volta_mma_qp_n(products[parent][m],a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
                            }
                        }
                    }
                }
            } else {
#pragma unroll
                for(int g=0;g<4;++g){
                    unsigned a[M][8];
#pragma unroll
                    for(int m=0;m<M;++m)detail::volta_instruction_load16(&activation[wm*(Rows/2)+m*8+r][g*16],a[m]);
#pragma unroll
                    for(int parent=0;parent<2;++parent){
                        __align__(16) __half image[16];
                        fast_moe_weight<Quantized,I>(weights,scales,expert,output_row,parent,first+g*16,image);
                        const auto* b=reinterpret_cast<const unsigned*>(image);
#pragma unroll
                        for(int m=0;m<M;++m)for(int step=0;step<4;++step)
                            volta_mma_qp_n(products[parent][m],a[m][step*2],a[m][step*2+1],b[step*2],b[step*2+1]);
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for(int parent=0;parent<2;++parent)for(int m=0;m<M;++m)for(int i=0;i<8;++i)
            total[parent][m][i]+=products[parent][m][i];
    }
#pragma unroll
    for(int m=0;m<M;++m)for(int i=0;i<8;++i){
        const int token=wm*(Rows/2)+m*8+((i&2)|((lane&16)?4:0)|(lane&1));
        if(token>=count)continue;
        const int col=wn*32+qp*8+(i&1)+(((lane>>1)&1)<<1)+((i>>2)<<2);
        float gate=total[0][m][i],up=total[1][m][i];
        if constexpr(Quantized){gate*=multipliers[expert*2];up*=multipliers[expert*2+1];}
        // Wide down consumes these exact FP16 words in the same K8 pair order
        // as its prepared input. Each producer owns one distinct physical word.
        const int encoded=(col&~7)+((col&3)*2)+((col&4)/4);
        hidden[static_cast<std::int64_t>(group[token+2])*I+blockIdx.x*64+encoded]=__float2half_rn(gate/(1.F+expf(-gate))*up);
    }
}

// Split the independent gate and up parents across warps. Both
// retain the K4 sequence within each K256 span and the eight ordered
// span additions. The shared exchange precedes the one FP16 SwiGLU cast.
__global__ __launch_bounds__(256,2) void fast_moe_prefill_up_parent_split(
    const __half* input_image,const int* groups,const int* group_count,
    const uint4* weights,const unsigned char* scales,const float* multipliers,__half* hidden){
    constexpr int Rows=64;
    constexpr int M=Rows/16;
    if(blockIdx.y>=*group_count)return;
    const auto* group=groups+blockIdx.y*(Rows+2);
    const int count=group[0],expert=group[1],tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const int parent=warp/4,wm=(warp/2)&1,wn=warp&1;
    const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0);
    const int output_row=blockIdx.x*64+wn*32+qp*8+r;
    union Shared {
        __half activation[Rows][72];
        float parents[2][Rows][64];
    };
    __shared__ __align__(16) Shared shared;
    float total[M][8]={};
    for(int chunk=0;chunk<2048;chunk+=256){
        float products[M][8]={};
        for(int first=chunk;first<chunk+256;first+=64){
#pragma unroll
            for(int pack=tid;pack<Rows*8;pack+=256){
                const int token=pack/8,col=(pack%8)*8;
                const auto* source=token<count
                    ? input_image+static_cast<std::int64_t>(group[token+2]/8)*2048+first+col : nullptr;
                const uint4 raw=source?__ldg(reinterpret_cast<const uint4*>(source)):make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&shared.activation[token][col])=raw;
            }
            __syncthreads();
#pragma unroll 1
            for(int pair=0;pair<2;++pair){
                const auto location=detail::packed_w13_group<128>(expert,parent,output_row,first/16+pair*2);
                const unsigned scale_pair=__ldg(reinterpret_cast<const unsigned short*>(scales+location.scale_byte));
                const uint4 code=__ldg(weights+location.code_word/2);
#pragma unroll
                for(int part=0;part<2;++part){
                    const unsigned char scale_byte=(scale_pair>>(8*part))&0xffU;
                    const __half2 scale=__float2half2_rn(qpn_scale(scale_byte));
                    __align__(16) __half2 weight[8];
                    code_pairs(part?code.z:code.x,*reinterpret_cast<__half2(*)[4]>(&weight[0]));
                    code_pairs(part?code.w:code.y,*reinterpret_cast<__half2(*)[4]>(&weight[4]));
#pragma unroll
                    for(int j=0;j<8;++j)weight[j]=__hmul2(weight[j],scale);
                    const auto* b=reinterpret_cast<const unsigned*>(weight);
#pragma unroll
                    for(int m=0;m<M;++m){
                        unsigned a[8];
                        detail::volta_instruction_load16(&shared.activation[wm*(Rows/2)+m*8+r][(pair*2+part)*16],a);
#pragma unroll
                        for(int step=0;step<4;++step)
                            volta_mma_qp_n(products[m],a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for(int m=0;m<M;++m)for(int i=0;i<8;++i)total[m][i]+=products[m][i];
    }
    const float multiplier=multipliers[expert*2+parent];
#pragma unroll
    for(int m=0;m<M;++m)for(int i=0;i<8;++i){
        const int token=wm*(Rows/2)+m*8+((i&2)|((lane&16)?4:0)|(lane&1));
        const int col=wn*32+qp*8+(i&1)+(((lane>>1)&1)<<1)+((i>>2)<<2);
        // MMA fixes column bits 0 and 2 for each store instruction.
        // The varying token bits occupy those banks on the shared exchange.
        shared.parents[parent][token][col^(token&5)]=total[m][i]*multiplier;
    }
    __syncthreads();
    for(int at=tid;at<count*64;at+=256){
        const int token=at/64,col=at%64;
        const int slot=col^(token&5);
        const float gate=shared.parents[0][token][slot],up=shared.parents[1][token][slot];
        const int encoded=(col&~7)+((col&3)*2)+((col&4)/4);
        hidden[static_cast<std::int64_t>(group[token+2])*128+blockIdx.x*64+encoded]=
            __float2half_rn(gate/(1.F+expf(-gate))*up);
    }
}

// Router/shared BF16 banks remain original. Wide experimental controls use
// K64 FP32 Tensor Core products over exact power-of-two operand images rather
// than repeating the scalar FP64 dot for every token. Scores and the shared
// SwiGLU image are private; their existing double carriers do not prescribe
// contraction precision. No represented weight or public activation changes.
__device__ __forceinline__ const half* control_fragment(const half* image,int width,int logical,int k){
    const int row=logical<257?logical:logical+7;
    return image+((row/8)*128+k/16)*128+(row%8)*16;
}
__device__ __forceinline__ void packed_control_scaled16(const half* image,int width,int logical,int k,unsigned (&words)[8]){
    detail::volta_instruction_load16(control_fragment(image,width,logical,k),words);
}

template<class A16,int I>
__global__ void prepare_fast_moe_controls(const A16* input,const __nv_bfloat16* router,
    const __nv_bfloat16* shared_gate,const __nv_bfloat16* shared_first,
    const __nv_bfloat16* shared_second,__half* input_image,__half* weight_image,int tokens,const half* controls){
    const auto input_packs=static_cast<std::int64_t>(tokens)*2048/8;
    const auto pack=static_cast<std::int64_t>(blockIdx.x)*256+threadIdx.x;
    if(pack>=input_packs+static_cast<std::int64_t>(257+2*I)*2048/8)return;
    __align__(16) __half converted[8];
    if(pack<input_packs){
        const uint4 raw=__ldg(reinterpret_cast<const uint4*>(input+pack*8));
        const auto* source=reinterpret_cast<const A16*>(&raw);
#pragma unroll
        for(int j=0;j<8;++j)converted[j]=__float2half_rn(detail::a16_value(source[j])*256.F);
    }else{
        const auto at=pack-input_packs;
        const int row=at/(2048/8),col=(at%(2048/8))*8;
        if(controls){
            const auto* source=control_fragment(controls,I,row,col)+(col%16);
            *reinterpret_cast<uint4*>(weight_image+at*8)=__ldg(reinterpret_cast<const uint4*>(source));
            return;
        }
        const auto* source=row<256?router+static_cast<std::int64_t>(row)*2048+col:
            row==256?shared_gate+col:row<257+I?shared_first+static_cast<std::int64_t>(row-257)*2048+col:
            shared_second+static_cast<std::int64_t>(row-257-I)*2048+col;
        const uint4 raw=__ldg(reinterpret_cast<const uint4*>(source));
        const auto* values=reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
        for(int j=0;j<8;++j)converted[j]=__float2half_rn(__bfloat162float(values[j])*256.F);
    }
    auto* destination=pack<input_packs?input_image+pack*8:weight_image+(pack-input_packs)*8;
    *reinterpret_cast<uint4*>(destination)=detail::volta_instruction_pack8(*reinterpret_cast<const uint4*>(converted));
}

// The control consumers have retired before this launch reuses their input
// image. Routed experts need the original unscaled FP16 conversion instead.
template<class A16>
__global__ void prepare_fast_moe_expert_input(const A16* input,__half* image,std::int64_t packs){
    const auto pack=static_cast<std::int64_t>(blockIdx.x)*256+threadIdx.x;
    if(pack>=packs)return;
    const uint4 raw=__ldg(reinterpret_cast<const uint4*>(input+pack*8));
    const auto* source=reinterpret_cast<const A16*>(&raw);
    __align__(16) __half converted[8];
#pragma unroll
    for(int j=0;j<8;++j)converted[j]=__float2half_rn(detail::a16_value(source[j]));
    *reinterpret_cast<uint4*>(image+pack*8)=detail::volta_instruction_pack8(*reinterpret_cast<const uint4*>(converted));
}

// T64 router logits are exact FP32 promotions. Compare their ordered
// float keys, with the lower expert ID breaking ties. Each warp scatters
// eight distinct winners while independent CTAs pack the expert inputs.
__global__ void route_t64(const double* scores,double* alpha,double* shared,
    int* counts,int* slots,const __half* input,__half* image){
    const int lane=threadIdx.x,token=blockIdx.x;
    if(token>=64){
        const int pack=(token-64)*32+lane;
        reinterpret_cast<uint4*>(image)[pack]=detail::volta_instruction_pack8(
            __ldg(reinterpret_cast<const uint4*>(input)+pack));
        return;
    }
    unsigned keys[8];
#pragma unroll
    for(int i=0;i<8;++i){
        const float x=static_cast<float>(scores[token*257+lane+i*32]);
        const unsigned bits=x==0.F?0U:__float_as_uint(x);
        keys[i]=bits^((bits>>31)?0xffffffffU:0x80000000U);
    }
    int winner=0;
    for(int route=0;route<8;++route){
        unsigned best=0;
#pragma unroll
        for(int i=0;i<8;++i)best=max(best,keys[i]);

#pragma unroll
        for(int d=16;d;d/=2)best=max(best,__shfl_xor_sync(0xffffffffU,best,d));
        int id=256;
#pragma unroll
        for(int i=7;i>=0;--i)if(keys[i]==best)id=lane+i*32;
        {
#pragma unroll
            for(int d=16;d;d/=2)id=min(id,__shfl_xor_sync(0xffffffffU,id,d));
        }
        if(lane==route)winner=id;
#pragma unroll
        for(int i=0;i<8;++i)if(id==lane+i*32)keys[i]=0;
    }
    const int first=__shfl_sync(0xffffffffU,winner,0);
    const double value=lane<8?exp(scores[token*257+winner]-scores[token*257+first]):0.;
    const double sum=warp_sum(value);
    const double denominator=__shfl_sync(0xffffffffU,sum,0);
    if(lane<8){
        const int slot=token*8+lane;
        alpha[slot]=value/denominator;
        slots[winner*64+atomicAdd(counts+winner,1)]=slot;
    }
    if(lane==0)shared[token]=1./(1.+exp(-scores[token*257+256]));
}

// Eight warps compute consecutive K64 slices of one 8x32 tile.
// Each warp owns one fragment element for the ordered FP32 join.
template<bool Shared,int I>
__device__ __forceinline__ void control_tile_t64(
    const __half* input_image,const __half* first_weight,
    const __half* second_weight,double* output,int tile){
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    constexpr int parents=Shared?2:1;
    __shared__ float slices[8][8][2][32];
    const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0);
    constexpr int N=Shared?I:257;
    const int token_base=blockIdx.y*8;
    const int row_base=tile*32+qp*8;
    const auto* x=input_image+(token_base+r)*2048;
    const int weight_offset=(row_base+r)*2048;
    float total[parents]={};
#pragma unroll 1
    for(int first=warp*64;first<2048;first+=512){
        float products[Shared?2:1][8]={};
#pragma unroll
        for(int group=0;group<4;++group){
            unsigned a[8];detail::volta_instruction_load16(x+first+group*16,a);
#pragma unroll
            for(int parent=0;parent<(Shared?2:1);++parent){
                unsigned b[8]={};
                if(row_base+r<N)detail::volta_instruction_load16(
                    (parent?second_weight:first_weight)+weight_offset+first+group*16,b);
#pragma unroll
                for(int step=0;step<4;++step)
                    volta_mma_qp_n(products[parent],a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
            }
        }
#pragma unroll
        for(int parent=0;parent<parents;++parent)for(int j=0;j<8;++j)
            slices[warp][j][parent][lane]=products[parent][j];
        __syncthreads();
#pragma unroll
        for(int k=0;k<8;++k)for(int parent=0;parent<parents;++parent)
            total[parent]+=slices[k][warp][parent][lane];
        __syncthreads();
    }
    {
        const int j=warp;
        const int token=token_base+((j&2)|((lane&16)?4:0)|(lane&1));
        const int row=row_base+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(row<N){
            double value=total[0]*0x1p-16F;
            if constexpr(Shared)value=(value/(1.+exp(-value)))*(total[1]*0x1p-16F);
            output[static_cast<std::int64_t>(token)*N+row]=value;
        }
    }
}

// Independent router and shared expert tiles share a grid. Their
// destinations are disjoint and selection reads the completed router rows.
__global__ __launch_bounds__(256,2) void controls_t64(const __half* input,const __half* image,
    double* scores,double* shared_hidden){
    if(blockIdx.x<9)
        control_tile_t64<false,128>(input,image,nullptr,scores,blockIdx.x);
    else
        control_tile_t64<true,128>(input,image+257*2048,image+385*2048,shared_hidden,blockIdx.x-9);
}

template<bool Shared,int I>
__global__ __launch_bounds__(128,2) void fast_moe_prefill_controls(
    const __half* input_image,const __half* first_weight,
    const __half* second_weight,double* output,int tokens){
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0);
    constexpr int N=Shared?I:257;
    __shared__ __align__(16) __half activation[32][72],weights[Shared?2:1][32][72];
    float total[Shared?2:1][8]={};
    for(int first=0;first<2048;first+=64){
        for(int pack=tid;pack<32*8;pack+=128){
            const int row=pack/8,col=(pack%8)*8;
            const int token=blockIdx.y*32+row,out_row=blockIdx.x*32+row;
            const uint4 raw_x=token<tokens?__ldg(reinterpret_cast<const uint4*>(
                input_image+static_cast<std::int64_t>(token)*2048+first+col)):make_uint4(0,0,0,0);
            *reinterpret_cast<uint4*>(&activation[row][col])=raw_x;
#pragma unroll
            for(int parent=0;parent<(Shared?2:1);++parent){
                const __half* source=nullptr;
                if(out_row<N){
                    if constexpr(Shared)source=(parent?second_weight:first_weight)+
                        static_cast<std::int64_t>(out_row)*2048+first+col;
                    else source=first_weight+static_cast<std::int64_t>(out_row)*2048+first+col;
                }
                const uint4 raw_w=source?__ldg(reinterpret_cast<const uint4*>(source)):make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&weights[parent][row][col])=raw_w;
            }
        }
        __syncthreads();
        float products[Shared?2:1][8]={};
#pragma unroll
        for(int group=0;group<4;++group){
            unsigned a[8];detail::volta_instruction_load16(&activation[warp*8+r][group*16],a);
#pragma unroll
            for(int parent=0;parent<(Shared?2:1);++parent){
                unsigned b[8];detail::volta_instruction_load16(&weights[parent][qp*8+r][group*16],b);
#pragma unroll
                for(int step=0;step<4;++step)
                    volta_mma_qp_n(products[parent],a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
            }
        }
#pragma unroll
        for(int parent=0;parent<(Shared?2:1);++parent)for(int j=0;j<8;++j)total[parent][j]+=products[parent][j];
        __syncthreads();
    }
#pragma unroll
    for(int j=0;j<8;++j){
        const int token=blockIdx.y*32+warp*8+((j&2)|((lane&16)?4:0)|(lane&1));
        const int row=blockIdx.x*32+qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(token<tokens && row<N){
            double value=total[0][j]*0x1p-16F;
            if constexpr(Shared)value=(value/(1.+exp(-value)))*(total[1][j]*0x1p-16F);
            output[static_cast<std::int64_t>(token)*N+row]=value;
        }
    }
}

// Short controls expose K64 producers in parallel. Their chronological join
// matches wide controls, including the private shared SwiGLU boundary.
template<bool Shared,int I,class A16>
__device__ void fast_moe_control_products(
    const A16* input,const __nv_bfloat16* first_weight,
    const __nv_bfloat16* second_weight,float* partial,int tokens,int tile,int first_token,int group,const half* controls){
    const int lane=threadIdx.x&31;
    const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0);
    const int row=tile*32+qp*8+r;
    constexpr int N=Shared?I:257;
    float products[Shared?2:1][8]={};
#pragma unroll
    for(int k16=0;k16<4;++k16){
        unsigned a[8]={};
        if(first_token+r<tokens)detail::volta_scaled_a16_load16(input+static_cast<std::int64_t>(first_token+r)*2048+group*64+k16*16,a);
#pragma unroll
        for(int parent=0;parent<(Shared?2:1);++parent){
            const __nv_bfloat16* source=nullptr;
            if(!controls && row<N){
                if constexpr(Shared)source=(parent?second_weight:first_weight)+static_cast<std::int64_t>(row)*2048;
                else source=row==256?second_weight:first_weight+static_cast<std::int64_t>(row)*2048;
            }
            unsigned b[8]={};
            if(controls && row<N)packed_control_scaled16(controls,I,Shared?257+parent*I+row:row,group*64+k16*16,b);
            else if(source)detail::volta_scaled_a16_load16(source+group*64+k16*16,b);
#pragma unroll
            for(int step=0;step<4;++step)
                volta_mma_qp_n(products[parent],a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
        }
    }
#pragma unroll
    for(int parent=0;parent<(Shared?2:1);++parent)for(int j=0;j<8;++j){
        const int token=first_token+((j&2)|((lane&16)?4:0)|(lane&1));
        const int out_row=tile*32+qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(token<tokens && out_row<N)
            partial[((static_cast<std::int64_t>(parent)*32+group)*tokens+token)*N+out_row]=products[parent][j];
    }
}
template<bool Shared,int I,class A16>
__global__ __launch_bounds__(128,2) void fast_moe_control_partials(
    const A16* input,const __nv_bfloat16* first_weight,
    const __nv_bfloat16* second_weight,float* partial,int tokens,const half* controls){
    fast_moe_control_products<Shared,I>(input,first_weight,second_weight,partial,tokens,
        blockIdx.x,blockIdx.y*8,blockIdx.z*4+threadIdx.x/32,controls);
}
template<bool Shared,int I>
__global__ void fast_moe_control_reduce(const float* partial,double* output,int tokens){
    constexpr int N=Shared?I:257;
    const int at=blockIdx.x*128+threadIdx.x;
    if(at>=tokens*N)return;
    float sums[Shared?2:1]={};
#pragma unroll
    for(int group=0;group<32;++group){
#pragma unroll
        for(int parent=0;parent<(Shared?2:1);++parent)
            sums[parent]+=partial[(static_cast<std::int64_t>(parent)*32+group)*tokens*N+at];
    }
    double value=sums[0]*0x1p-16F;
    if constexpr(Shared)value=(value/(1.+exp(-value)))*(sums[1]*0x1p-16F);
    output[at]=value;
}

// Each quadpair owns one original K64 group and the same eight output
// rows. All 32 groups finish in one CTA; their original chronological
// join uses shared memory instead of global partials and tile counters.
template<int I,bool PrepareInput,bool ReuseCompletion,bool TileSelection,bool DeferRoutePlan,bool Prepared,bool PackedControls,class A16>
__global__ __launch_bounds__(256,2) void fast_moe_short_controls(
    const A16* input,const __nv_bfloat16* router,const __nv_bfloat16* shared_gate,
    const __nv_bfloat16* shared_first,const __nv_bfloat16* shared_second,
    unsigned* completion,double* scores,int* ids,double* alpha,double* shared_scale,
    int* groups,int* group_count,double* shared_hidden,int tokens,__half* input_instruction,uint4* router_tiles_output,const __half* prepared_input,const __half* packed_weights){
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32,tile=blockIdx.x;
    const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0),group=warp*4+qp;
    constexpr int router_tiles=33;
    if constexpr(PrepareInput){
        constexpr int control_tiles=router_tiles+I/8;
        if(tile>=control_tiles){
            // One CTA per input row publishes the unscaled expert operand.
            // The separate gate/up launch already waits for these CTAs and
            // the original router and shared controls to finish.
            const int pack=(tile-control_tiles)*256+tid;
            const uint4 raw=__ldg(reinterpret_cast<const uint4*>(input+pack*8));
            const auto* words=reinterpret_cast<const A16*>(&raw);
            __align__(16) __half represented[8];
#pragma unroll
            for(int i=0;i<8;++i)represented[i]=__float2half_rn(detail::a16_value(words[i]));
            *reinterpret_cast<uint4*>(input_instruction+pack*8)=
                detail::volta_instruction_pack8(*reinterpret_cast<const uint4*>(represented));
            return;
        }
    }
    const bool shared=tile>=router_tiles;
    const int row=(shared?tile-router_tiles:tile)*8+r;
    float product[2][8]={};
    const __nv_bfloat16* first_source=PackedControls?nullptr:shared?shared_first+static_cast<std::int64_t>(row)*2048:
        row<257?(row==256?shared_gate:router+static_cast<std::int64_t>(row)*2048):nullptr;
    const __nv_bfloat16* second_source=PackedControls?nullptr:shared?shared_second+static_cast<std::int64_t>(row)*2048:nullptr;
    uint4 next0=first_source?__ldg(reinterpret_cast<const uint4*>(first_source+group*64)):uint4{};
    uint4 next1=first_source?__ldg(reinterpret_cast<const uint4*>(first_source+group*64+8)):uint4{};
    uint4 other0=second_source?__ldg(reinterpret_cast<const uint4*>(second_source+group*64)):uint4{};
    uint4 other1=second_source?__ldg(reinterpret_cast<const uint4*>(second_source+group*64+8)):uint4{};
#pragma unroll
    for(int k16=0;k16<4;++k16){
        const uint4 weights[2][2]{{next0,next1},{other0,other1}};
        if(k16+1<4){
            int at=group*64+(k16+1)*16;
            if(first_source){next0=__ldg(reinterpret_cast<const uint4*>(first_source+at));next1=__ldg(reinterpret_cast<const uint4*>(first_source+at+8));}
            if(second_source){other0=__ldg(reinterpret_cast<const uint4*>(second_source+at));other1=__ldg(reinterpret_cast<const uint4*>(second_source+at+8));}
        }
        unsigned a[8]={};
        if(r<tokens){
            const int at=r*2048+group*64+k16*16;
            if constexpr(Prepared)detail::volta_instruction_load16(prepared_input+at,a);
            else detail::volta_scaled_a16_load16(input+at,a);
        }
#pragma unroll
        for(int parent=0;parent<2;++parent){
            if(parent && !shared)continue;
            unsigned b[8];
            if constexpr(PackedControls){
                const int packed_tile=shared?tile+parent*(I/8):tile;
                detail::volta_instruction_load16(packed_weights+(packed_tile*128+group*4+k16)*128+r*16,b);
            }else{
                const auto* values=reinterpret_cast<const __nv_bfloat16*>(weights[parent]);
                __align__(16) __half image[16];
#pragma unroll
                for(int j=0;j<16;++j)image[j]=__float2half_rn(__bfloat162float(values[j])*256.F);
#pragma unroll
                for(int part=0;part<2;++part){
                    const uint4 packed=detail::volta_instruction_pack8(*reinterpret_cast<const uint4*>(image+part*8));
                    b[part*4]=packed.x;b[part*4+1]=packed.y;b[part*4+2]=packed.z;b[part*4+3]=packed.w;
                }
            }
#pragma unroll
            for(int step=0;step<4;++step)volta_mma_qp_n(product[parent],a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
        }
    }
    __shared__ float partial[2][32][8][8];
#pragma unroll
    for(int parent=0;parent<2;++parent){
        if(parent && !shared)continue;
#pragma unroll
        for(int j=0;j<8;++j){
            const int token=(j&2)|((lane&16)?4:0)|(lane&1);
            const int col=(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
            partial[parent][group][token][col]=product[parent][j];
        }
    }
    __syncthreads();
    if(shared){
        for(int at=tid;at<tokens*8;at+=256){
            const int token=at/8,col=at%8;float sum[2]={};
#pragma unroll
            for(int k=0;k<32;++k){sum[0]+=partial[0][k][token][col];sum[1]+=partial[1][k][token][col];}
            const double value=sum[0]*0x1p-16F;
            shared_hidden[token*I+(tile-router_tiles)*8+col]=(value/(1.+exp(-value)))*(sum[1]*0x1p-16F);
        }
    }else{
        volatile double* published=scores;
        for(int at=tid;at<tokens*8;at+=256){
            const int token=at/8,col=at%8,row=tile*8+col;
            if(row>=257)continue;
            float sum=0;
#pragma unroll
            for(int k=0;k<32;++k)sum+=partial[0][k][token][col];
            const float score = sum * 0x1p-16F;
            published[token*257+row] = score;
            if constexpr(TileSelection)
                if(tile<32)publish_short_router_tile(score,tile,token,col,router_tiles_output);
        }
        __threadfence();
        __syncthreads();
        __shared__ int last;
        if(tid==0){
            const unsigned count = ReuseCompletion ? atomicInc(completion, router_tiles - 1)
                                                    : atomicAdd(completion, 1U);
            last = count == router_tiles - 1;
        }
        __syncthreads();
        if(last)fast_moe_short_select_plan<TileSelection,DeferRoutePlan>(scores,ids,alpha,shared_scale,groups,
            group_count,tokens,router_tiles_output);
    }
}

constexpr int fast_moe_rows(int tokens,bool verifier8=false){return tokens<=6 || verifier8?8:prefill_expert_rows(tokens);}
constexpr int fast_moe_output_rows(int expert_rows){return expert_rows==8?2048:1024;}

// A routed T8 tile has a single consumer warp. Keep its K4-paired
// activations and decoded weights in registers in increasing K16 order.
__global__ __launch_bounds__(128,3) void fast_moe_down_t8(
    const __half* hidden,const int* groups,const int* group_count,const void* weights,
    const unsigned char* scales,const float* multipliers,float* contributions){
    if(blockIdx.y>=*group_count)return;
    const int* group=groups+blockIdx.y*10;
    const int count=group[0],expert=group[1];
    const int lane=threadIdx.x%32,r=(lane&3)+((lane&16)?4:0);
    const int first=blockIdx.x*128+(threadIdx.x/32)*32+((lane>>2)&3)*8;
    const auto* source=hidden+(r<count?group[2+r]:0)*128;
    float accum[8]{};
#pragma unroll 4
    for(int g=0;g<8;++g){
        unsigned a[8];
        detail::volta_instruction_load16(source+16*g,a);
        const auto at=detail::nvfp4_qpn_group<2048,128>(expert,first+r,g);
        const uint2 raw=__ldg(static_cast<const uint2*>(weights)+at);
        const auto scale=__float2half2_rn(qpn_scale(scales[at]));
        __half2 pairs[8];
        code_pairs(raw.x,*reinterpret_cast<__half2(*)[4]>(pairs));
        code_pairs(raw.y,*reinterpret_cast<__half2(*)[4]>(pairs+4));
#pragma unroll
        for(int j=0;j<8;j+=2){
            const auto b0=__hmul2(pairs[j],scale),b1=__hmul2(pairs[j+1],scale);
            volta_mma_qp_n(accum,a[j],a[j+1],*reinterpret_cast<const unsigned*>(&b0),*reinterpret_cast<const unsigned*>(&b1));
        }
    }
#pragma unroll
    for(int j=0;j<8;++j){
        const int token=(j&2)|((lane&16)?4:0)|(lane&1);
        const int col=first+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(token<count)contributions[group[2+token]*2048+col]=accum[j]*multipliers[expert];
    }
}

template<bool Quantized,int I,int Rows,class A16,bool WideColumns=false>
__global__ __launch_bounds__(Rows*4,2) void fast_moe_prefill_down(const __half* hidden,
    const int* groups,const int* group_count,const void* weights,const unsigned char* scales,
    const float* multipliers,float* contributions,int first_row){
    if(blockIdx.y>=*group_count)return;
    const auto* group=groups+blockIdx.y*(Rows+2);
    const int count=group[0],expert=group[1],tid=threadIdx.x,lane=tid&31,warp=tid/32;
    static_assert(!WideColumns || (Quantized && I==128 && Rows==64));
    constexpr int MTiles=Rows>=32?2:1;
    constexpr int NTiles=WideColumns?2:1;
    constexpr int N=MTiles*NTiles*32;
    constexpr int output_rows=fast_moe_output_rows(Rows);
    const int tile_row=blockIdx.x*N;
    const int weight_row=output_rows==2048?tile_row:first_row+tile_row;
    const int wm=warp/MTiles,wn=warp%MTiles;
    const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0);
    __shared__ __align__(16) __half activation[Rows][72];
    // Two contiguous 16-byte planes avoid the stride-eight shared words
    // between adjacent W2 lanes. The K16 contraction order is unchanged.
    __shared__ uint4 weight_image[4][2][N];
    float accum[NTiles][MTiles][8]={};
    for(int first=0;first<I;first+=64){
        for(int pack=tid;pack<Rows*8;pack+=Rows*4){
            const int token=pack/8,col=(pack%8)*8;
            if constexpr (WideColumns) {
                const uint4 image=token<count
                    ? __ldg(reinterpret_cast<const uint4*>(hidden+static_cast<std::int64_t>(group[2+token])*I+first+col))
                    : make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&activation[token][col])=image;
            } else {
                __align__(16) __half image[8];
#pragma unroll
                for(int j=0;j<8;++j)image[j]=token<count?hidden[static_cast<std::int64_t>(group[2+token])*I+first+col+j]:__float2half_rn(0.F);
                *reinterpret_cast<uint4*>(&activation[token][col])=*reinterpret_cast<const uint4*>(image);
            }
        }
        for(int weight_group=wm;weight_group<4;weight_group+=Rows/(8*MTiles)){
#pragma unroll
          for(int n=0;n<NTiles;++n){
            const int column_tile=wn+n*MTiles;
            const int row=weight_row+column_tile*32+qp*8+r;
            __align__(16) __half image[16];
            const int start=first+weight_group*16;
            if constexpr(Quantized){
                const auto at=detail::nvfp4_qpn_group<2048,I>(expert,row,start/16);
                const auto* codes=static_cast<const unsigned char*>(weights)+at*8;
                const uint2 raw=__ldg(reinterpret_cast<const uint2*>(codes));
                __align__(16) __half2 pairs[8];code_pairs(raw.x,*reinterpret_cast<__half2(*)[4]>(&pairs[0]));
                code_pairs(raw.y,*reinterpret_cast<__half2(*)[4]>(&pairs[4]));
                const auto scale=__float2half2_rn(qpn_scale(scales[at]));
#pragma unroll
                for(int j=0;j<8;++j)pairs[j]=__hmul2(pairs[j],scale);
                *reinterpret_cast<uint4*>(image)=*reinterpret_cast<const uint4*>(pairs);
                *reinterpret_cast<uint4*>(image+8)=*reinterpret_cast<const uint4*>(pairs+4);
            }else{
                __align__(16) __half sequential[16];
                const auto* source=static_cast<const __nv_bfloat16*>(weights)+(static_cast<std::int64_t>(expert)*2048+row)*I+start;
#pragma unroll
                for(int j=0;j<16;++j)sequential[j]=__float2half_rn(__bfloat162float(source[j]));
                __align__(16) unsigned packed[8];shared_activation_pairs(sequential,packed);
                *reinterpret_cast<uint4*>(image)=*reinterpret_cast<const uint4*>(packed);
                *reinterpret_cast<uint4*>(image+8)=*reinterpret_cast<const uint4*>(packed+4);
            }
            weight_image[weight_group][0][column_tile*32+lane]=*reinterpret_cast<const uint4*>(image);
            weight_image[weight_group][1][column_tile*32+lane]=*reinterpret_cast<const uint4*>(image+8);
          }
        }
        __syncthreads();
#pragma unroll
        for(int g=0;g<4;++g){
#pragma unroll
            for(int m=0;m<MTiles;++m){
                unsigned a[8];
                if constexpr(Rows>=32 || (Rows==8 && I==128 && Quantized && std::is_same_v<A16,__half>))detail::volta_instruction_load16(&activation[wm*8*MTiles+m*8+r][g*16],a);
                else shared_activation_pairs(&activation[wm*8*MTiles+m*8+r][g*16],a);
#pragma unroll
                for(int n=0;n<NTiles;++n){
                    const int col=(wn+n*MTiles)*32+lane;
                    const auto lo=weight_image[g][0][col],hi=weight_image[g][1][col];
                    volta_mma_qp_n(accum[n][m],a[0],a[1],lo.x,lo.y);
                    volta_mma_qp_n(accum[n][m],a[2],a[3],lo.z,lo.w);
                    volta_mma_qp_n(accum[n][m],a[4],a[5],hi.x,hi.y);
                    volta_mma_qp_n(accum[n][m],a[6],a[7],hi.z,hi.w);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int m=0;m<MTiles;++m)for(int j=0;j<8;j+=2){
        const int token=wm*8*MTiles+m*8+((j&2)|((lane&16)?4:0)|(lane&1));
        const int col=qp*8+(((lane>>1)&1)<<1)+((j>>2)<<2);
        if(token<count){
            auto* destination=contributions+static_cast<std::int64_t>(group[2+token])*output_rows+tile_row;
#pragma unroll
            for(int n=0;n<NTiles;++n){
                float lo=accum[n][m][j],hi=accum[n][m][j+1];
                if constexpr(Quantized){lo*=multipliers[expert];hi*=multipliers[expert];}
                *reinterpret_cast<float2*>(destination+(wn+n*MTiles)*32+col)=make_float2(lo,hi);
            }
        }
    }
}

// The short I128/I256 down transition keeps all eight route products and the
// chronological FP64 shared-expert dot in one CTA. The original routed FP32
// boundary and ordered FP64 merge remain explicit.
template<int I,bool Quantized,class A16,int TilesPerToken=64,bool PackedHidden=false,
         bool PackedDraftDown=false,bool StreamCodes=false>
__global__ __launch_bounds__(288,2) void fast_moe_short_down_merge(
    const __half* hidden,const int* ids,const void* weights,const unsigned char* scales,
    const float* multipliers,const double* alpha,const double* shared_scale,
    const double* shared_hidden,const __nv_bfloat16* shared_weight,A16* output){
    static_assert(I==128 || I==256);
    static_assert(!PackedHidden || (Quantized && std::is_same_v<A16,__half>));
    static_assert(!PackedDraftDown || (!Quantized && std::is_same_v<A16,__half>));
    static_assert(!StreamCodes || PackedHidden);
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
    int token = blockIdx.y;
    int tile = blockIdx.x;
    if constexpr(TilesPerToken != 64) {
        token = blockIdx.x / TilesPerToken;
        tile = blockIdx.y * TilesPerToken + blockIdx.x % TilesPerToken;
    }
    __shared__ float routed[8][32];
    __shared__ double shared_result[32];
    if(warp<8){
        const int expert=ids[token*8+warp],qp=(lane>>2)&3;
        const int r=(lane&3)+((lane&16)?4:0),row=tile*32+qp*8+r;
        const auto* activation=hidden+(static_cast<std::int64_t>(token)*8+warp)*I;
        float sum[8]={};
        for(int first=0;first<I;first+=16){
            unsigned a[8]{};
            if constexpr (PackedHidden) {
                if (r == 0) {
#pragma unroll
                    for (int pack = 0; pack < 2; ++pack) {
                        const uint4 value = __ldg(reinterpret_cast<const uint4*>(activation+first+pack*8));
                        a[pack*4] = value.x;
                        a[pack*4+1] = value.y;
                        a[pack*4+2] = value.z;
                        a[pack*4+3] = value.w;
                    }
                }
            } else {
                __align__(16) __half x[16];
#pragma unroll
                for(int k=0;k<16;++k)x[k]=r==0?activation[first+k]:__float2half_rn(0.F);
                shared_activation_pairs(x,a);
            }
            __align__(16) __half w[16];
            if constexpr(Quantized){
                const auto at=detail::nvfp4_qpn_group<2048,I>(expert,row,first/16);
                const auto* codes=reinterpret_cast<const uint2*>(static_cast<const unsigned char*>(weights)+at*8);
                const auto raw=StreamCodes?__ldcs(codes):__ldg(codes);
                __align__(16) __half2 pairs[8];
                auto& even = *reinterpret_cast<__half2(*)[4]>(&pairs[0]);
                auto& odd = *reinterpret_cast<__half2(*)[4]>(&pairs[4]);
                if constexpr (PackedHidden) {
                    const auto scale = compensated_group_scale(scales[at]);
                    qpn_scale_code_pairs(raw.x, scale, even);
                    qpn_scale_code_pairs(raw.y, scale, odd);
                } else {
                    code_pairs(raw.x, even);
                    code_pairs(raw.y, odd);
                    const auto scale=__float2half2_rn(qpn_scale(scales[at]));
#pragma unroll
                    for(int j=0;j<8;++j)pairs[j]=__hmul2(pairs[j],scale);
                }
                *reinterpret_cast<uint4*>(w)=*reinterpret_cast<const uint4*>(pairs);
                *reinterpret_cast<uint4*>(w+8)=*reinterpret_cast<const uint4*>(pairs+4);
            }else if constexpr(PackedDraftDown){
                const auto* source=static_cast<const __half*>(weights)+
                    (static_cast<std::int64_t>(expert)*2048+row)*I+first;
                *reinterpret_cast<uint4*>(w)=__ldg(reinterpret_cast<const uint4*>(source));
                *reinterpret_cast<uint4*>(w+8)=__ldg(reinterpret_cast<const uint4*>(source+8));
            }else{
                __align__(16) __half sequential[16];
                const auto* source=static_cast<const __nv_bfloat16*>(weights)+
                    (static_cast<std::int64_t>(expert)*2048+row)*I+first;
#pragma unroll
                for(int j=0;j<16;++j)sequential[j]=__float2half_rn(__bfloat162float(source[j]));
                unsigned packed[8];shared_activation_pairs(sequential,packed);
                *reinterpret_cast<uint4*>(w)=*reinterpret_cast<const uint4*>(packed);
                *reinterpret_cast<uint4*>(w+8)=*reinterpret_cast<const uint4*>(packed+4);
            }
            const auto* b=reinterpret_cast<const unsigned*>(w);
#pragma unroll
            for(int step=0;step<4;++step)volta_mma_qp_n(sum,a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
        }
        if(!(lane&17)){
#pragma unroll
            for(int j=0;j<8;++j)if(!(j&2)){
                const int col=qp*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
                float value=sum[j];
                // Restore the represented FP32 dot before the original parent factor.
                if constexpr (PackedHidden) value *= 0x1p7F;
                if constexpr (Quantized) value *= multipliers[expert];
                routed[warp][col]=value;
            }
        }
    }else{
        const auto* activation=shared_hidden+static_cast<std::int64_t>(token)*I;
        const auto* weight=shared_weight+(static_cast<std::int64_t>(tile)*32+lane)*I;
        double value=0;
#pragma unroll 1
        for(int first=0;first<I;first+=8){
            const uint4 raw=__ldg(reinterpret_cast<const uint4*>(weight+first));
            const auto* words=reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
            for(int i=0;i<8;++i){
                value+=activation[first+i]*__bfloat162float(words[i]);
            }
        }
        shared_result[lane]=value;
    }
    __syncthreads();
    if(tid<32){
        double value=shared_result[tid]*shared_scale[token];
#pragma unroll 1
        for(int route=0;route<8;++route)value+=routed[route][tid]*alpha[token*8+route];
        output[static_cast<std::int64_t>(token)*2048+tile*32+tid]=detail::a16_round<A16>(value);
    }
}


// One 16-row output tile owns all selected routes. Equal experts share the original
// decoded weights across their eight token rows, without a global route image.
__global__ __launch_bounds__(512,2) void short_down_grouped_fused(
 const __half* hidden,const int* ids,const void* weights,const unsigned char* scales,
 const float* multipliers,const double* alpha,const double* shared_scale,
 const double* shared_hidden,const __nv_bfloat16* shared_weight,__half* output,int tokens){
 const int tid=threadIdx.x,lane=tid&31,warp=tid/32,tile=blockIdx.x;
 const int qp=(lane>>2)&3,r=(lane&3)+((lane&16)?4:0),row=tile*16+(qp%2)*8+r;
 __shared__ unsigned masks[2][256];
 __shared__ int expert_list[64],leader_counts[2];
 __shared__ float routed[64][16];
 __shared__ double shared_parts[8][16];
 // Each warp publishes a disjoint half of the route masks. Elect one
 // writer per expert within each half, then compact leaders in warp order.
 int selected_expert=0;
 unsigned matching=0;
 if(warp<2){
  selected_expert=tid<tokens*8?ids[tid]:256;
  matching=__match_any_sync(0xffffffffU,selected_expert);
#pragma unroll
  for(int i=lane;i<256;i+=32)masks[warp][i]=0;
  __syncwarp();
  if(tid<tokens*8 && lane==__ffs(matching)-1)masks[warp][selected_expert]=matching;
 }
 __syncthreads();
 if(warp<2){
  const bool leader=tid<tokens*8 && lane==__ffs(matching)-1 &&
                    (!warp || !masks[0][selected_expert]);
  const unsigned selected=__ballot_sync(0xffffffffU,leader);
  if(!lane)leader_counts[warp]=__popc(selected);
  if(leader)expert_list[warp*32+__popc(selected&((1U<<lane)-1U))]=selected_expert;
 }
 __syncthreads();
 if(warp<12){
  for(int first_expert=warp*2;first_expert<leader_counts[0]+leader_counts[1];first_expert+=24){
   const int expert_index=first_expert+qp/2;
   const bool active=expert_index<leader_counts[0]+leader_counts[1];
   const int index=expert_index<leader_counts[0]?expert_index:32+expert_index-leader_counts[0];
   const int expert=active?expert_list[index]:0;
   unsigned lo=active?masks[0][expert]:0,hi=active?masks[1][expert]:0;
   const int count=__popc(lo)+__popc(hi);
   int slot=0;unsigned a_mask=lo,b_mask=hi;
   for(int i=0;i<r && (a_mask || b_mask);++i){if(a_mask)a_mask&=a_mask-1;else b_mask&=b_mask-1;}
   if(r<count)slot=a_mask?__ffs(a_mask)-1:32+__ffs(b_mask)-1;
   const auto* activation=r<count?hidden+slot*128:nullptr;
   float result[8]{};
#pragma unroll
   for(int k16=0;k16<8;++k16){
    unsigned a[8]{};
    if(activation)detail::volta_instruction_load16(activation+k16*16,a);
    const auto at=detail::nvfp4_qpn_group<2048,128>(expert,row,k16);
    const uint2 raw=__ldcs(static_cast<const uint2*>(weights)+at);
    const auto scale=compensated_group_scale(scales[at]);
    __align__(16) __half2 pairs[8];
    qpn_scale_code_pairs(raw.x,scale,*reinterpret_cast<__half2(*)[4]>(&pairs[0]));
    qpn_scale_code_pairs(raw.y,scale,*reinterpret_cast<__half2(*)[4]>(&pairs[4]));
    const auto* b=reinterpret_cast<const unsigned*>(pairs);
#pragma unroll
    for(int step=0;step<4;++step)volta_mma_qp_n(result,a[step*2],a[step*2+1],b[step*2],b[step*2+1]);
   }
#pragma unroll
   for(int j=0;j<8;++j){
    const int token=(j&2)|((lane&16)?4:0)|(lane&1);
    const int col=(qp%2)*8+(j&1)+(((lane>>1)&1)<<1)+((j>>2)<<2);
    const int source_lane=(qp/2)*8+(token&3)+((token&4)?16:0);
    const int out_slot=__shfl_sync(0xffffffffU,slot,source_lane);
    if(token<count)routed[out_slot][col]=(result[j]*0x1p7F)*multipliers[expert];
   }
  }
 }else{
  const int token=(warp-12)*2+lane/16;
  if(token<tokens){
   const auto* activation=shared_hidden+token*128;
   const auto* weight=shared_weight+(tile*16+lane%16)*128;
   double value=0;
#pragma unroll 4
   for(int first=0;first<128;first+=8){
    const uint4 raw=__ldg(reinterpret_cast<const uint4*>(weight+first));
    const auto* words=reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for(int k=0;k<8;++k)value+=activation[first+k]*__bfloat162float(words[k]);
   }
   shared_parts[token][lane%16]=value;
  }
 }
 __syncthreads();
 if(tid<tokens*16){
  const int token=tid/16,col=tid%16;
  double sum=double(shared_parts[token][col])*shared_scale[token];
#pragma unroll 1
  for(int route=0;route<8;++route)sum+=double(routed[token*8+route][col])*alpha[token*8+route];
  output[token*2048+tile*16+col]=__double2half(sum);
 }
}

// T64: each warp computes four tokens for the same 32 output rows.
// Keep the ordered FP64 shared dot and eight route additions in registers.
__global__ __launch_bounds__(128,3) void merge_shared_t64(
    const double* hidden,const __nv_bfloat16* weight,const float* contributions,
    const double* alpha,const double* scale,__half* output){
    const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const int row=blockIdx.x*32+lane,first_token=blockIdx.y*16;
    __shared__ double x[16][33];
    __shared__ float w[32][33];
    double sums[4]{};
#pragma unroll 1
    for(int k=0;k<128;k+=32){
#pragma unroll
        for(int t=0;t<16;t+=4)
            x[t+warp][lane]=hidden[(first_token+t+warp)*128+k+lane];
        const int col=(tid%4)*8;
        const auto raw=__ldg(reinterpret_cast<const uint4*>(weight+(blockIdx.x*32+tid/4)*128+k+col));
        const auto* values=reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
        for(int j=0;j<8;++j)w[col+j][tid/4]=__bfloat162float(values[j]);
        __syncthreads();
#pragma unroll
        for(int j=0;j<32;++j){
            const double value=w[j][lane];
#pragma unroll
            for(int t=0;t<4;++t)sums[t]+=x[warp*4+t][j]*value;
        }
        __syncthreads();
    }
#pragma unroll
    for(int t=0;t<4;++t){
        const int token=first_token+warp*4+t;
        double sum=sums[t]*scale[token];
#pragma unroll
        for(int route=0;route<8;++route)
            sum+=contributions[(token*8+route)*2048+row]*alpha[token*8+route];
        output[token*2048+row]=detail::a16_round<__half>(sum);
    }
}

template<class A16,int OutputRows>
__global__ void fast_moe_prefill_merge(const float* contributions,const double* shared_output,
    const double* alpha,const double* shared_scale,A16* output,int first_row){
    const int row=blockIdx.x*256+threadIdx.x,token=blockIdx.y;
    const int destination_row=OutputRows==2048?row:first_row+row;
    double sum=shared_output[static_cast<std::int64_t>(token)*OutputRows+row]*shared_scale[token];
    for(int route=0;route<8;++route)sum+=contributions[(static_cast<std::int64_t>(token)*8+route)*OutputRows+row]*alpha[token*8+route];
    output[static_cast<std::int64_t>(token)*2048+destination_row]=detail::a16_round<A16>(sum);
}

struct FastMoeScratch {
    DeviceSpan scores,alpha,shared_scale,shared_hidden,shared_output,control_partials,router_tiles;
    // The specialized FP16/NVFP4 short route and wide groups store K8
    // instruction pairs. Other short groups store sequential FP16.
    Tensor ids,hidden,groups,counts,slots,group_count,contributions,control_completion;
    // Stream-ordered control consumers retire before input_instruction is
    // rewritten with the routed experts' unscaled FP16 operands.
    Tensor input_instruction,control_instruction;
};
int fast_moe_groups(int tokens,bool verifier8=false){
    const int rows=fast_moe_rows(tokens,verifier8);
    // Each active expert consumes one route before it can need a second
    // tile. Every additional tile costs at least another rows routes.
    const int routes=tokens*8,active=std::min(routes,256);
    return active+(routes-active)/rows;
}
constexpr bool short_router_tile_width(int tokens,int intermediate) {
    return ((tokens==4 || tokens==5) && (intermediate==128 || intermediate==256)) ||
           ((tokens==7 || tokens==8) && intermediate==128);
}

template<class Allocator>FastMoeScratch allocate_fast_moe(Allocator& arena,int tokens,int intermediate,
    bool ephemeral_completion=true,bool tile_selection=true,bool defer_route_plan=false,bool verifier8=false,bool batch64=false){
    const bool short_route=tokens<=6 || verifier8;
    FastMoeScratch s;
    s.scores=arena.alloc_bytes(257ULL*tokens*sizeof(double));s.ids=arena.alloc(DType::I32,{8,tokens});
    s.alpha=arena.alloc_bytes(8ULL*tokens*sizeof(double));s.shared_scale=arena.alloc_bytes(tokens*sizeof(double));
    s.hidden=arena.alloc(DType::FP16,{intermediate,8*tokens});
    s.shared_hidden=arena.alloc_bytes(static_cast<std::size_t>(intermediate)*tokens*sizeof(double));
    if(!short_route){s.counts=arena.alloc(DType::I32,{256});s.slots=arena.alloc(DType::I32,{tokens,256});}
    if(!defer_route_plan){
        s.groups=arena.alloc(DType::I32,{fast_moe_rows(tokens,verifier8 || batch64)+2,fast_moe_groups(tokens,verifier8 || batch64)});
        s.group_count=arena.alloc(DType::I32,{1});
    }
    if(!short_route || intermediate>256){
        const int output_rows=fast_moe_output_rows(fast_moe_rows(tokens,verifier8 || batch64));
        s.contributions=arena.alloc(DType::FP32,{output_rows,8*tokens});
        if(!batch64)s.shared_output=arena.alloc_bytes(static_cast<std::size_t>(tokens)*output_rows*sizeof(double));
    }
    if(!short_route && tokens<64)s.control_partials=arena.alloc_bytes(
        static_cast<std::size_t>(std::max(257,2*intermediate))*tokens*32*sizeof(float));
    if(tile_selection && short_router_tile_width(tokens,intermediate))
        s.router_tiles=arena.alloc_bytes(32ULL*tokens*sizeof(uint4));
    if(short_route && ephemeral_completion)s.control_completion=arena.alloc(DType::I32,{1});
    if(!short_route || intermediate==128 || (intermediate==256 && (tokens==4 || tokens==5)))s.input_instruction=arena.alloc(DType::FP16,{2048,tokens});
    if(tokens>=64)s.control_instruction=arena.alloc(DType::FP16,{2048,257+2*intermediate});
    return s;
}

template<bool Shared,int I,class A16>
void launch_fast_moe_controls(const A16* input,const Tensor& first,const Tensor& second,
    double* output,const FastMoeScratch& scratch,int tokens,cudaStream_t stream,const half* controls){
    constexpr int N=Shared?I:257;
    const auto* w=static_cast<const __nv_bfloat16*>(first.data);
    const auto* other=static_cast<const __nv_bfloat16*>(second.data);
    if(tokens>=64){
        const auto* image=static_cast<const __half*>(scratch.control_instruction.data);
        const auto* first_image=image+(Shared?257*2048:0);
        const auto* second_image=Shared?first_image+I*2048:nullptr;
        fast_moe_prefill_controls<Shared,I><<<dim3((N+31)/32,(tokens+31)/32),128,0,stream>>>(
            static_cast<const __half*>(scratch.input_instruction.data),first_image,second_image,output,tokens);
    }
    else{
        auto* products=static_cast<float*>(scratch.control_partials.data);
        fast_moe_control_partials<Shared,I><<<dim3((N+31)/32,(tokens+7)/8,8),128,0,stream>>>(
            input,w,other,products,tokens,controls);
        fast_moe_control_reduce<Shared,I><<<(N*tokens+127)/128,128,0,stream>>>(products,output,tokens);
    }
}

template<int I,class A16,class Weights>
void execute_fast_moe_typed(const Tensor& x,const Weights& w,Tensor& destination,
    WorkspaceArena& workspace,cudaStream_t stream,unsigned* control_counter,const __half* prepared_input){
    constexpr bool Quantized=std::is_same_v<Weights,Nvfp4SparseMoeWeights>;
    constexpr bool PrepareShortInput=Quantized && I==128;
    auto scope=workspace.scope();const int tokens=x.ne[1];
    // Native TP4 DF2's seven/eight-row target verifier has only 56/64
    // routing slots. Keep those in the short eight-row expert schedule,
    // instead of planning mostly empty 32-row prefill tiles. Other public
    // dtypes/weight families and intermediate widths keep their prior route.
    const bool verifier8=Quantized && I==128 && std::is_same_v<A16,__half> && tokens>=7 && tokens<=8;
    const bool short_route=tokens<=6 || verifier8;
    bool packed_i256=false;
    if constexpr(Quantized && I==256 && std::is_same_v<A16,__half>)
        packed_i256=(tokens==4 || tokens==5) && w.gate_up_layout==Nvfp4GateUpLayout::VoltaN8K32;
    const bool tile_selection=Quantized && (I==128 || I==256) && std::is_same_v<A16,__half> && short_router_tile_width(tokens,I);
    const bool defer_route_plan=[&]{
        if constexpr(Quantized && (I==128 || I==256) && std::is_same_v<A16,__half>)
            return tile_selection && w.gate_up_layout==Nvfp4GateUpLayout::VoltaN8K32;
        return false;
    }();
    // Eight requests of eight rows use the ordinary router and an eight-row
    // expert plan. W13 publishes the instruction order consumed by W2.
    bool batch64=false;
    if constexpr(Quantized && I==128 && std::is_same_v<A16,__half>)
        batch64=tokens==64 && w.gate_up_layout==Nvfp4GateUpLayout::VoltaN8K32;
    auto scratch=allocate_fast_moe(workspace,tokens,I,control_counter==nullptr,tile_selection,defer_route_plan,verifier8,batch64);
    const int rows=fast_moe_rows(tokens,verifier8 || batch64),maximum_groups=fast_moe_groups(tokens,verifier8 || batch64);
    const auto* input=static_cast<const A16*>(x.data);
    if(tokens>=64){
        const auto packs=static_cast<std::int64_t>(tokens+257+2*I)*2048/8;
        prepare_fast_moe_controls<A16,I><<<(packs+255)/256,256,0,stream>>>(input,
            static_cast<const __nv_bfloat16*>(w.router.data),static_cast<const __nv_bfloat16*>(w.shared_gate.data),
            static_cast<const __nv_bfloat16*>(w.shared_gate_projection.data),static_cast<const __nv_bfloat16*>(w.shared_up_projection.data),
            static_cast<__half*>(scratch.input_instruction.data),static_cast<__half*>(scratch.control_instruction.data),tokens,static_cast<const half*>(w.control_instruction.data));
    }
    if(short_route){
        const auto launch = [&]<bool ReuseCompletion,bool TileSelection,bool DeferRoutePlan=false,bool Prepared=false,bool PackExpertInput=false>(unsigned* counter) {
            const auto issue = [&]<bool PackedControls>() {
                fast_moe_short_controls<I,(PackExpertInput || PrepareShortInput),ReuseCompletion,TileSelection,DeferRoutePlan,Prepared,PackedControls>
                    <<<33+I/8+((PackExpertInput || PrepareShortInput)?tokens:0),256,0,stream>>>(input,
                    static_cast<const __nv_bfloat16*>(w.router.data),static_cast<const __nv_bfloat16*>(w.shared_gate.data),
                    static_cast<const __nv_bfloat16*>(w.shared_gate_projection.data),static_cast<const __nv_bfloat16*>(w.shared_up_projection.data),
                    counter,
                    static_cast<double*>(scratch.scores.data),
                    static_cast<int*>(scratch.ids.data),static_cast<double*>(scratch.alpha.data),static_cast<double*>(scratch.shared_scale.data),
                    static_cast<int*>(scratch.groups.data),static_cast<int*>(scratch.group_count.data),
                    static_cast<double*>(scratch.shared_hidden.data),tokens,static_cast<__half*>(scratch.input_instruction.data),
                    static_cast<uint4*>(scratch.router_tiles.data),prepared_input,static_cast<const half*>(w.control_instruction.data));
            };
            if(w.control_instruction.data)issue.template operator()<true>();
            else issue.template operator()<false>();
        };
        const auto select = [&]<bool ReuseCompletion>(unsigned* counter) {
            if constexpr(Quantized && (I==128 || I==256) && std::is_same_v<A16,__half>) {
                if(tile_selection){
                    if(defer_route_plan){
                        if(prepared_input)launch.template operator()<ReuseCompletion,true,true,true,I==256>(counter);
                        else launch.template operator()<ReuseCompletion,true,true,false,I==256>(counter);
                    }
                    else launch.template operator()<ReuseCompletion,true,false,false,I==256>(counter);
                    return;
                }
            }
            if constexpr(Quantized && I==256 && std::is_same_v<A16,__half>){
                if(packed_i256){
                    launch.template operator()<ReuseCompletion,false,false,false,true>(counter);
                    return;
                }
            }
            launch.template operator()<ReuseCompletion,false>(counter);
        };
        if(control_counter){
            select.template operator()<true>(control_counter);
        }else{
            auto* counter = static_cast<unsigned*>(scratch.control_completion.data);
            CUDA_CHECK(cudaMemsetAsync(counter,0,sizeof(unsigned),stream));
            select.template operator()<false>(counter);
        }
    }else{
        const bool combined=I==128 && tokens==64;
        if(combined)
            controls_t64<<<dim3(13,8),256,0,stream>>>(
                static_cast<const __half*>(scratch.input_instruction.data),
                static_cast<const __half*>(scratch.control_instruction.data),
                static_cast<double*>(scratch.scores.data),static_cast<double*>(scratch.shared_hidden.data));
        else launch_fast_moe_controls<false,I>(input,w.router,w.shared_gate,
            static_cast<double*>(scratch.scores.data),scratch,tokens,stream,static_cast<const half*>(w.control_instruction.data));
        if(batch64){
            CUDA_CHECK(cudaMemsetAsync(scratch.counts.data,0,256*sizeof(int),stream));
            route_t64<<<64+512,32,0,stream>>>(static_cast<const double*>(scratch.scores.data),
                static_cast<double*>(scratch.alpha.data),static_cast<double*>(scratch.shared_scale.data),
                static_cast<int*>(scratch.counts.data),static_cast<int*>(scratch.slots.data),
                static_cast<const __half*>(x.data),static_cast<__half*>(scratch.input_instruction.data));
        }else select_experts<<<tokens,32,0,stream>>>(static_cast<const double*>(scratch.scores.data),static_cast<int*>(scratch.ids.data),
            static_cast<double*>(scratch.alpha.data),static_cast<double*>(scratch.shared_scale.data));
        if(!combined)launch_fast_moe_controls<true,I>(input,w.shared_gate_projection,w.shared_up_projection,
            static_cast<double*>(scratch.shared_hidden.data),scratch,tokens,stream,static_cast<const half*>(w.control_instruction.data));
    }
    const void* up=nullptr;const void* down=nullptr;
    const unsigned char* up_scales=nullptr;const unsigned char* down_scales=nullptr;
    const float* up_multipliers=nullptr;const float* down_multipliers=nullptr;
    if constexpr(Quantized){
        up=w.gate_up_codes.data;down=w.down_codes.data;
        up_scales=static_cast<const unsigned char*>(w.gate_up_scales.data);
        down_scales=static_cast<const unsigned char*>(w.down_scales.data);
        up_multipliers=static_cast<const float*>(w.gate_up_multipliers.data);
        down_multipliers=static_cast<const float*>(w.down_multipliers.data);
    }else{up=w.gate_up.data;down=w.down.data;}
    if(!short_route && !batch64){
        CUDA_CHECK(cudaMemsetAsync(scratch.counts.data,0,256*sizeof(int),stream));
        prefill_expert_scatter<<<(tokens*8+255)/256,256,0,stream>>>(static_cast<const int*>(scratch.ids.data),
            static_cast<int*>(scratch.counts.data),static_cast<int*>(scratch.slots.data),tokens);
        const auto packs=static_cast<std::int64_t>(tokens)*2048/8;
        prepare_fast_moe_expert_input<<<(packs+255)/256,256,0,stream>>>(input,
            static_cast<__half*>(scratch.input_instruction.data),packs);
    }
        const auto project=[&]<int Rows,bool PackedW13>(){
            if constexpr(Rows==64){
                prefill_expert_plan_tiles<Rows><<<1,256,0,stream>>>(static_cast<const int*>(scratch.counts.data),
                    static_cast<int*>(scratch.groups.data),static_cast<int*>(scratch.group_count.data));
                prefill_expert_gather_tiles<Rows><<<(maximum_groups+3)/4,128,0,stream>>>(
                    static_cast<const int*>(scratch.slots.data),static_cast<int*>(scratch.groups.data),
                    static_cast<const int*>(scratch.group_count.data),tokens);
            }else if(!short_route){
                prefill_expert_plan<Rows><<<1,256,0,stream>>>(static_cast<const int*>(scratch.counts.data),
                    static_cast<const int*>(scratch.slots.data),static_cast<int*>(scratch.groups.data),
                    static_cast<int*>(scratch.group_count.data),tokens);
            }
            if constexpr(Rows==8){
                const auto short_project=[&]<int N,bool VectorDraftInput=false>(){
                    fast_moe_short_up_split8<Quantized,I,A16,N,PackedW13,VectorDraftInput><<<dim3(I/N,maximum_groups),N*8,0,stream>>>(input,
                        static_cast<const int*>(scratch.groups.data),static_cast<const int*>(scratch.group_count.data),up,up_scales,up_multipliers,
                        static_cast<__half*>(scratch.hidden.data),static_cast<const __half*>(scratch.input_instruction.data));
                };
                if constexpr(I==128 && std::is_same_v<A16,__half>){
                    if(tokens==1){
                        short_project.template operator()<8,!Quantized>();
                    }
                    else if constexpr(Quantized){
                        if(tokens==4 || tokens==5 || verifier8 || batch64){
                            if constexpr(PackedW13){
                                const ShortW13Control control{static_cast<const double*>(scratch.scores.data),
                                    static_cast<const int*>(scratch.ids.data),static_cast<double*>(scratch.alpha.data),
                                    static_cast<double*>(scratch.shared_scale.data),tokens};
                                if((batch64 || verifier8) && !defer_route_plan)
                                    fast_moe_short_up_split8_packed_k32<I,false><<<dim3(I/8,maximum_groups),128,0,stream>>>(
                                        up,up_scales,up_multipliers,static_cast<__half*>(scratch.hidden.data),
                                        static_cast<const __half*>(scratch.input_instruction.data),control,
                                        static_cast<const int*>(scratch.groups.data),static_cast<const int*>(scratch.group_count.data));
                                else fast_moe_short_up_split8_packed_k32<I,true><<<dim3(I/8,maximum_groups+1),128,0,stream>>>(
                                    up,up_scales,up_multipliers,static_cast<__half*>(scratch.hidden.data),
                                    static_cast<const __half*>(scratch.input_instruction.data),control,nullptr,nullptr);
                            }else
                                fast_moe_short_up_split8_i128<<<dim3(I/8,maximum_groups),128,0,stream>>>(
                                    static_cast<const int*>(scratch.groups.data),
                                    static_cast<const int*>(scratch.group_count.data),up,up_scales,up_multipliers,
                                    static_cast<__half*>(scratch.hidden.data),
                                    static_cast<const __half*>(scratch.input_instruction.data));
                        }else short_project.template operator()<32>();
                    }else short_project.template operator()<32>();
                }else if constexpr(PackedW13 && I==256 && std::is_same_v<A16,__half>){
                    if(packed_i256){
                        const ShortW13Control control{static_cast<const double*>(scratch.scores.data),
                            static_cast<const int*>(scratch.ids.data),static_cast<double*>(scratch.alpha.data),
                            static_cast<double*>(scratch.shared_scale.data),tokens};
                        fast_moe_short_up_split8_packed_k32<I,true><<<dim3(I/8,maximum_groups+1),128,0,stream>>>(
                            up,up_scales,up_multipliers,static_cast<__half*>(scratch.hidden.data),
                            static_cast<const __half*>(scratch.input_instruction.data),control,nullptr,nullptr);
                    }else short_project.template operator()<32>();
                }else short_project.template operator()<32>();
            }
            else if constexpr(PackedW13 && I==128 && Rows==64){
                fast_moe_prefill_up_parent_split<<<dim3(I/64,maximum_groups),256,0,stream>>>(
                    static_cast<const __half*>(scratch.input_instruction.data),
                    static_cast<const int*>(scratch.groups.data),static_cast<const int*>(scratch.group_count.data),
                    static_cast<const uint4*>(up),up_scales,up_multipliers,static_cast<__half*>(scratch.hidden.data));
            }else fast_moe_prefill_up_n64<Quantized,I,Rows,PackedW13><<<dim3(I/64,maximum_groups),128,0,stream>>>(
                static_cast<const __half*>(scratch.input_instruction.data),
                static_cast<const int*>(scratch.groups.data),static_cast<const int*>(scratch.group_count.data),up,up_scales,up_multipliers,
                static_cast<__half*>(scratch.hidden.data));
        };
        const auto dispatch_w13=[&]<bool PackedW13>(){
            if(rows==8)project.template operator()<8,PackedW13>();
            else if(rows==64)project.template operator()<64,PackedW13>();
            else project.template operator()<32,PackedW13>();
        };
        if constexpr(Quantized && (I==128 || I==256)){
            if(w.gate_up_layout==Nvfp4GateUpLayout::VoltaN8K32)dispatch_w13.template operator()<true>();
            else dispatch_w13.template operator()<false>();
        }else dispatch_w13.template operator()<false>();
    if constexpr(Quantized && I==128 && std::is_same_v<A16,__half>){
      if(verifier8){
        short_down_grouped_fused<<<128,512,0,stream>>>(static_cast<const __half*>(scratch.hidden.data),
          static_cast<const int*>(scratch.ids.data),down,down_scales,down_multipliers,
          static_cast<const double*>(scratch.alpha.data),static_cast<const double*>(scratch.shared_scale.data),
          static_cast<const double*>(scratch.shared_hidden.data),static_cast<const __nv_bfloat16*>(w.shared_down.data),
          static_cast<__half*>(destination.data),tokens);CUDA_CHECK(cudaGetLastError());return;
      }
    }
    if constexpr(I==128 || I==256)if(short_route){
        // Keep a short run of adjacent output tiles from one token. The
        // next token can read those same expert banks as its route overlaps.
        const auto issue = [&]<int TilesPerToken,bool PackedHidden=false,bool PackedDraftDown=false,bool StreamCodes=false>() {
            const dim3 grid = TilesPerToken == 64 ? dim3(64,tokens) : dim3(TilesPerToken*tokens,64/TilesPerToken);
            fast_moe_short_down_merge<I,Quantized,A16,TilesPerToken,PackedHidden,PackedDraftDown,StreamCodes><<<grid,288,0,stream>>>(
                static_cast<const __half*>(scratch.hidden.data),static_cast<const int*>(scratch.ids.data),
                down,down_scales,down_multipliers,static_cast<const double*>(scratch.alpha.data),
                static_cast<const double*>(scratch.shared_scale.data),static_cast<const double*>(scratch.shared_hidden.data),
                static_cast<const __nv_bfloat16*>(w.shared_down.data),static_cast<A16*>(destination.data));
        };
        if constexpr(!Quantized && std::is_same_v<A16,__half>){
            if(w.down_layout==DraftMoeDownLayout::VoltaFp16K4Pairs)issue.template operator()<64,false,true>();
            else if(I==256 && tokens>=2 && tokens<=5)issue.template operator()<4>();
            else issue.template operator()<64>();
        }else if constexpr(I==256){
            if constexpr(Quantized && std::is_same_v<A16,__half>){
                if(packed_i256){
                    issue.template operator()<4,true,false,true>();
                    CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
            if(tokens>=2 && tokens<=5)issue.template operator()<4>();
            else issue.template operator()<64>();
        }else if constexpr(Quantized && std::is_same_v<A16,__half>){
            if(tokens==4 || tokens==5 || verifier8){
                // Use the streaming policy in both packed routed projections.
                if(defer_route_plan)issue.template operator()<4,true,false,true>();
                else if(verifier8)issue.template operator()<64,true>();
                else issue.template operator()<4,true>();
            }
            else if(tokens>=2 && tokens<=5)issue.template operator()<4>();
            else issue.template operator()<64>();
        }else issue.template operator()<64>();
        CUDA_CHECK(cudaGetLastError());return;
    }
    const auto contract=[&]<int Rows>(){
        constexpr bool wide_columns=Quantized && I==128 && Rows==64;
        constexpr int columns_per_block=wide_columns?128:Rows>=32?64:32;
        constexpr int output_rows=fast_moe_output_rows(Rows);
        // Each merge retires this slice of the routed and shared products on
        // the same stream before the next slice reuses their storage.
        for(int first_row=0;first_row<2048;first_row+=output_rows){
            if constexpr(Quantized && I==128 && Rows==8 && std::is_same_v<A16,__half>){
                static_assert(output_rows==2048);
                fast_moe_down_t8<<<dim3(16,maximum_groups),128,0,stream>>>(
                    static_cast<const __half*>(scratch.hidden.data),static_cast<const int*>(scratch.groups.data),
                    static_cast<const int*>(scratch.group_count.data),down,down_scales,down_multipliers,
                    static_cast<float*>(scratch.contributions.data));
            }else fast_moe_prefill_down<Quantized,I,Rows,A16,wide_columns>
                <<<dim3(output_rows/columns_per_block,maximum_groups),Rows*4,0,stream>>>(
                    static_cast<const __half*>(scratch.hidden.data),static_cast<const int*>(scratch.groups.data),
                    static_cast<const int*>(scratch.group_count.data),down,down_scales,down_multipliers,
                    static_cast<float*>(scratch.contributions.data),first_row);
            if constexpr(Quantized && I==128 && Rows==8 && std::is_same_v<A16,__half>){
                if(batch64){
                    merge_shared_t64<<<dim3(64,4),128,0,stream>>>(
                        static_cast<const double*>(scratch.shared_hidden.data),static_cast<const __nv_bfloat16*>(w.shared_down.data),
                        static_cast<const float*>(scratch.contributions.data),static_cast<const double*>(scratch.alpha.data),
                        static_cast<const double*>(scratch.shared_scale.data),static_cast<__half*>(destination.data));
                    return;
                }
            }
            prefill_shared_down<I,output_rows><<<dim3(output_rows/32,(tokens+31)/32),128,0,stream>>>(
                static_cast<const double*>(scratch.shared_hidden.data),static_cast<const __nv_bfloat16*>(w.shared_down.data),
                static_cast<double*>(scratch.shared_output.data),tokens,first_row);
            fast_moe_prefill_merge<A16,output_rows><<<dim3(output_rows/256,tokens),256,0,stream>>>(
                static_cast<const float*>(scratch.contributions.data),static_cast<const double*>(scratch.shared_output.data),
                static_cast<const double*>(scratch.alpha.data),static_cast<const double*>(scratch.shared_scale.data),
                static_cast<A16*>(destination.data),first_row);
        }
    };
    if(rows==8)contract.template operator()<8>();else if(rows==64)contract.template operator()<64>();else contract.template operator()<32>();
    CUDA_CHECK(cudaGetLastError());
}

template<int I,class Weights>
void execute_fast_moe(const Tensor& x,const Weights& w,Tensor& destination,WorkspaceArena& workspace,
                      cudaStream_t stream,unsigned* control_counter,const void* prepared_input=nullptr){
    if(x.dtype==DType::FP16)execute_fast_moe_typed<I,__half>(x,w,destination,workspace,stream,control_counter,
        static_cast<const __half*>(prepared_input));
    else execute_fast_moe_typed<I,__nv_bfloat16>(x,w,destination,workspace,stream,control_counter,nullptr);
}
