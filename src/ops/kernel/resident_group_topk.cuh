// Included within grouped_sparse_index.cu's implementation namespace.
constexpr int resident_topk_threads = 256;
constexpr int resident_topk_winners = 512;
constexpr int resident_topk_tile = 2048;
constexpr int resident_topk_samples = 1024;
constexpr int resident_topk_candidates = 2048;
constexpr int resident_topk_rows = 64;
constexpr int resident_topk_bins = 256;
constexpr unsigned resident_topk_maximum_groups = 1U << 18;
constexpr int resident_topk_id_bits = 19;
constexpr int resident_topk_key_bits = 31 + resident_topk_id_bits;
using ResidentSelectionKey = unsigned long long;

struct ResidentGroupHistogram {
    unsigned minimum, maximum;
    unsigned short bins[resident_topk_bins];
};

__device__ __forceinline__ unsigned resident_score_word(float score) {
    return score == 0.F ? 0U : __float_as_uint(score);
}

__device__ __forceinline__ ResidentSelectionKey resident_sort_key(unsigned score, unsigned group) {
    return (static_cast<ResidentSelectionKey>(score) << resident_topk_id_bits) |
        (resident_topk_maximum_groups - group);
}

__device__ __forceinline__ void resident_histogram_add(unsigned* histogram, unsigned digit) {
    const unsigned peers = __match_any_sync(0xffffffffU, digit);
    if (digit < resident_topk_bins && (threadIdx.x & 31) == __ffs(peers) - 1)
        atomicAdd(histogram + digit, __popc(peers));
}

// Sampling only chooses how many candidates to stage. Every fast result
// certifies that at least 512 complete eligible keys meet the pivot.
__global__ void sample_resident_group_pivots(const float* scores, const int* positions,
    const int* table, int pages, int groups, ResidentSelectionKey* pivots, int* counts) {
    constexpr int items = resident_topk_samples / resident_topk_threads;
    using Sort = cub::BlockRadixSort<unsigned, resident_topk_threads, items>;
    __shared__ typename Sort::TempStorage storage;
    const int row = blockIdx.x;
    const int complete = min(groups, (positions[row] + 1) / 4);
    if (threadIdx.x == 0) counts[row] = 0;
    if (complete <= resident_topk_samples) {
        if (threadIdx.x == 0) pivots[row] = 0;
        return;
    }
    const auto* source = scores + static_cast<std::int64_t>(row) * groups;
    unsigned keys[items];
    for (int i = 0; i < items; ++i) {
        const int sample = threadIdx.x * items + i;
        const int group = sample * complete / resident_topk_samples;
        keys[i] = resident_position(table, pages, 4 * group)
            ? resident_score_word(source[group]) : 0;
    }
    Sort(storage).SortDescending(keys, 0, 31);
    const int sample_rank = (resident_topk_samples * 1024 + complete - 1) / complete - 1;
    // The pivot bounds only the candidate count. Include its entire score bin;
    // final selection still sorts complete score/ID keys, with exact fallback.
    if (threadIdx.x == sample_rank / items)
        pivots[row] = static_cast<ResidentSelectionKey>(keys[sample_rank % items]) << resident_topk_id_bits;
}

struct ResidentScoreRange {
    unsigned minimum, maximum;
};

struct JoinResidentScoreRange {
    __device__ ResidentScoreRange operator()(ResidentScoreRange a, ResidentScoreRange b) const {
        return {min(a.minimum, b.minimum), max(a.maximum, b.maximum)};
    }
};

__global__ void collect_resident_group_candidates(const float* scores, const int* positions,
    const int* table, int pages, int groups, const ResidentSelectionKey* pivots,
    ResidentGroupHistogram* histograms, int* counts, ResidentSelectionKey* candidates) {
    constexpr int threads = resident_topk_threads;
    constexpr int items = resident_topk_tile / threads;
    using Scan = cub::BlockScan<int, threads>;
    using Reduce = cub::BlockReduce<ResidentScoreRange, threads>;
    __shared__ union Storage {
        typename Scan::TempStorage scan;
        typename Reduce::TempStorage reduction;
    } storage;
    __shared__ unsigned histogram[resident_topk_bins];
    __shared__ int candidate_base;
    const int tid = threadIdx.x, row = blockIdx.y;
    const int first = blockIdx.x * resident_topk_tile;
    const int complete = min(groups, (positions[row] + 1) / 4);
    if (first >= complete) return;
    const auto* source = scores + static_cast<std::int64_t>(row) * groups;
    const auto pivot = pivots[row];
    histogram[tid] = 0;
    __syncthreads();

    ResidentScoreRange range{~0U, 0U};
    ResidentSelectionKey keys[items];
    int selected[items], offsets[items];
    for (int i = 0; i < items; ++i) {
        const int group = first + i * threads + tid;
        const bool eligible = group < complete && resident_position(table, pages, group * 4);
        const unsigned word = eligible ? resident_score_word(source[group]) : 0U;
        if (eligible) {
            range.minimum = min(range.minimum, word);
            range.maximum = max(range.maximum, word);
        }
        resident_histogram_add(histogram, eligible ? word >> 24 : resident_topk_bins);
        keys[i] = eligible ? resident_sort_key(word, group) : 0;
        selected[i] = keys[i] >= pivot && eligible;
    }
    const auto merged = Reduce(storage.reduction).Reduce(range, JoinResidentScoreRange{});
    __syncthreads();
    auto& tile = histograms[row * gridDim.x + blockIdx.x];
    if (tid == 0) {
        tile.minimum = merged.minimum;
        tile.maximum = merged.maximum;
    }
    tile.bins[tid] = static_cast<unsigned short>(histogram[tid]);
    int tile_count;
    Scan(storage.scan).ExclusiveSum(selected, offsets, tile_count);
    if (tid == 0) candidate_base = tile_count == 0 ? 0 : atomicAdd(counts + row, tile_count);
    __syncthreads();
    auto* output = candidates + row * resident_topk_candidates;
    for (int i = 0; i < items; ++i) {
        const int at = candidate_base + offsets[i];
        if (selected[i] && at < resident_topk_candidates) output[at] = keys[i];
    }
}

__device__ void write_resident_group_selection(const int* table, int pages, int position,
    const ResidentSelectionKey* selected, int count, int* output) {
    constexpr int threads = resident_topk_threads;
    constexpr int items = resident_topk_candidates / threads;
    using Sort = cub::BlockRadixSort<ResidentSelectionKey, threads, items>;
    __shared__ typename Sort::TempStorage storage;
    ResidentSelectionKey keys[items];
    for (int i = 0; i < items; ++i) {
        const int slot = threadIdx.x * items + i;
        keys[i] = slot < count ? selected[slot] : 0;
    }
    Sort(storage).SortDescending(keys, 0, resident_topk_key_bits);
    constexpr unsigned id_mask = (1U << resident_topk_id_bits) - 1;
    for (int i = 0; i < items; ++i) {
        const int slot = threadIdx.x * items + i;
        if (slot >= resident_topk_winners) continue;
        const int group = resident_topk_maximum_groups - (static_cast<unsigned>(keys[i]) & id_mask);
        for (int part = 0; part < 4; ++part)
            output[4 * slot + part] = keys[i] ? 4 * group + part : -1;
    }
    if (threadIdx.x < 3) {
        const int first_tail = (position + 1) / 4 * 4;
        const int tail = first_tail + threadIdx.x;
        output[2048 + threadIdx.x] = tail <= position && resident_position(table, pages, tail) ? tail : -1;
    }
}

// A pivot with a poor survival count always uses the exact four-byte radix
// cutoff. Scan only eligible positions, taking equal scores in ascending
// original group order. Sort the chosen keys for the observable output order.
__global__ void finish_resident_group_selection(const float* scores, const int* positions,
    const int* table, int pages, int groups, int tiles, const ResidentGroupHistogram* coarse,
    const int* counts, const ResidentSelectionKey* candidates, int* selected) {
    constexpr int threads = resident_topk_threads;
    using Scan = cub::BlockScan<unsigned long long, threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ ResidentSelectionKey exact[resident_topk_winners];
    __shared__ unsigned histogram[resident_topk_bins];
    __shared__ unsigned threshold, equal_goal, matches;
    const int tid = threadIdx.x, row = blockIdx.x, position = positions[row];
    const int complete = min(groups, (position + 1) / 4);
    int* output = selected + static_cast<std::int64_t>(row) * 2051;
    const int hits = counts[row];
    if (hits >= resident_topk_winners && hits <= resident_topk_candidates) {
        write_resident_group_selection(table, pages, position, candidates + row * resident_topk_candidates,
                                       hits, output);
        return;
    }
    const auto* input = scores + static_cast<std::int64_t>(row) * groups;
    const auto* tile_histograms = coarse + row * tiles;
    const int valid_tiles = (complete + resident_topk_tile - 1) / resident_topk_tile;
    unsigned sum = 0;
    for (int tile = 0; tile < valid_tiles; ++tile) sum += tile_histograms[tile].bins[tid];
    histogram[tid] = sum;
    __syncthreads();
    if (tid == 0) {
        unsigned above = 0;
        int digit = resident_topk_bins - 1;
        while (digit >= 0 && above + histogram[digit] < resident_topk_winners)
            above += histogram[digit--];
        if (digit < 0) {
            threshold = 0;
            equal_goal = resident_topk_winners;
            matches = 0;
        } else {
            unsigned minimum = ~0U, maximum = 0U;
            for (int tile = 0; tile < valid_tiles; ++tile) {
                minimum = min(minimum, tile_histograms[tile].minimum);
                maximum = max(maximum, tile_histograms[tile].maximum);
            }
            threshold = minimum == maximum ? minimum : static_cast<unsigned>(digit) << 24;
            equal_goal = resident_topk_winners - above;
            matches = minimum != maximum;
        }
    }
    __syncthreads();

    if (matches) {
        for (int shift = 16; shift >= 0; shift -= 8) {
            histogram[tid] = 0;
            __syncthreads();
            const unsigned prefix = threshold;
            const unsigned mask = ~0U << (shift + 8);
            for (int first = 0; first < complete; first += threads) {
                const int group = first + tid;
                const bool eligible = group < complete && resident_position(table, pages, 4 * group);
                const unsigned word = eligible ? resident_score_word(input[group]) : 0U;
                resident_histogram_add(histogram, eligible && (word & mask) == prefix
                    ? (word >> shift) & 255U : resident_topk_bins);
            }
            __syncthreads();
            if (tid == 0) {
                unsigned above = 0;
                int digit = resident_topk_bins - 1;
                while (above + histogram[digit] < equal_goal) above += histogram[digit--];
                threshold |= static_cast<unsigned>(digit) << shift;
                equal_goal -= above;
            }
            __syncthreads();
        }
    }

    // Count ties in the upper word and collected keys in the lower word.
    // The scan assigns ties by original group order and places winners into
    // a bounded array. An all-tied or sparse row stops once its quota is met.
    unsigned long long before = 0;
    for (int first = 0; first < complete; first += threads) {
        const int group = first + tid;
        const bool eligible = group < complete && resident_position(table, pages, 4 * group);
        const unsigned score = eligible ? resident_score_word(input[group]) : 0U;
        const bool tied = eligible && score == threshold;
        const bool above = eligible && score > threshold;
        unsigned long long offset, aggregate;
        Scan(scan).ExclusiveSum(tied ? 1ULL << 32 : 0ULL, offset, aggregate);
        __syncthreads();
        const bool keep = above || (tied && ((before + offset) >> 32) < equal_goal);
        const unsigned long long ties = aggregate;
        Scan(scan).ExclusiveSum(keep ? 1ULL : 0ULL, offset, aggregate);
        if (keep) exact[static_cast<unsigned>(before + offset)] = resident_sort_key(score, group);
        before += ties + aggregate;
        __syncthreads();
        if (static_cast<unsigned>(before) == resident_topk_winners) break;
    }
    write_resident_group_selection(table, pages, position, exact, static_cast<unsigned>(before), output);
}

template<class Allocator>
void allocate_resident_group_selection(Allocator& workspace, int groups, int tokens,
    DeviceSpan& pivots, DeviceSpan& counts, DeviceSpan& histograms, DeviceSpan& candidates) {
    const int rows = std::min(tokens, resident_topk_rows);
    const int tiles = (groups + resident_topk_tile - 1) / resident_topk_tile;
    pivots = workspace.alloc_bytes(rows * sizeof(ResidentSelectionKey));
    counts = workspace.alloc_bytes(rows * sizeof(int));
    histograms = workspace.alloc_bytes(static_cast<std::size_t>(rows) * tiles * sizeof(ResidentGroupHistogram));
    candidates = workspace.alloc_bytes(static_cast<std::size_t>(rows) * resident_topk_candidates *
                                       sizeof(ResidentSelectionKey));
}

void select_resident_groups_batched(const Tensor& scores, const Tensor& positions,
    const Tensor& table, Tensor& indices, WorkspaceArena& workspace, cudaStream_t stream) {
    const int groups = scores.ne[0], tokens = scores.ne[1];
    const int tiles = (groups + resident_topk_tile - 1) / resident_topk_tile;
    auto scope = workspace.scope();
    DeviceSpan pivots, counts, histograms, candidates;
    allocate_resident_group_selection(workspace, groups, tokens, pivots, counts, histograms, candidates);
    for (int first = 0; first < tokens; first += resident_topk_rows) {
        const int rows = std::min(tokens - first, resident_topk_rows);
        const auto* values = static_cast<const float*>(scores.data) + static_cast<std::int64_t>(first) * groups;
        const auto* query_positions = static_cast<const int*>(positions.data) + first;
        const auto* pages = static_cast<const int*>(table.data);
        auto* groups_out = static_cast<int*>(indices.data) + static_cast<std::int64_t>(first) * 2051;
        auto* key_pivots = static_cast<ResidentSelectionKey*>(pivots.data);
        auto* selected_counts = static_cast<int*>(counts.data);
        auto* group_histograms = static_cast<ResidentGroupHistogram*>(histograms.data);
        auto* selected_candidates = static_cast<ResidentSelectionKey*>(candidates.data);
        sample_resident_group_pivots<<<rows, resident_topk_threads, 0, stream>>>(
            values, query_positions, pages, table.ne[0], groups, key_pivots, selected_counts);
        collect_resident_group_candidates<<<dim3(tiles, rows), resident_topk_threads, 0, stream>>>(
            values, query_positions, pages, table.ne[0], groups, key_pivots,
            group_histograms, selected_counts, selected_candidates);
        finish_resident_group_selection<<<rows, resident_topk_threads, 0, stream>>>(
            values, query_positions, pages, table.ne[0], groups, tiles, group_histograms,
            selected_counts, selected_candidates, groups_out);
    }
    CUDA_CHECK(cudaGetLastError());
}
