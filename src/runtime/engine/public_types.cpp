#include "ninfer/types.h"
#include "core/paged_kv_cache.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace ninfer {

std::uint32_t RamKvOptions::resident_window(std::uint32_t occupied_context,
                                           std::uint32_t minimum) const {
    if (!(context_per_gpu_token >= 1.0 && context_per_gpu_token <= 64.0)) {
        throw std::invalid_argument("RAM KV context:resident ratio must be in [1,64]");
    }
    constexpr auto page = static_cast<std::uint64_t>(kPagedKVPageSize);
    const auto pages = static_cast<std::uint64_t>(std::ceil(occupied_context / context_per_gpu_token / page));
    const auto window = std::max<std::uint64_t>(minimum, pages * page);
    if (gpu_tokens != 0) { return static_cast<std::uint32_t>(std::min<std::uint64_t>(window, gpu_tokens)); }
    if (window > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("RAM KV GPU window exceeds uint32 capacity");
    }
    return static_cast<std::uint32_t>(window);
}

std::uint32_t RamKvOptions::minimum_window(std::uint32_t chunk, std::uint32_t chunks) {
    const std::uint64_t minimum = static_cast<std::uint64_t>(chunk) * chunks + 8192;
    if (minimum > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("RAM KV prefill window exceeds uint32 capacity");
    }
    return static_cast<std::uint32_t>(minimum);
}

CancellationView::CancellationView(std::function<bool()> requested)
    : requested_(std::move(requested)) {}

bool CancellationView::requested() const { return requested_ && requested_(); }

} // namespace ninfer
