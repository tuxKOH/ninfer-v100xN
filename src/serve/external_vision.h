#pragma once

#include "ninfer/types.h"
#include "serve/serve_options.h"

#include <chrono>
#include <functional>
#include <string>

namespace ninfer::serve {

std::string external_vision_endpoint(const ServeOptions& options);

std::string describe_image(const ServeOptions& options, const std::string& endpoint,
                           const OwnedMedia& image, std::chrono::steady_clock::time_point deadline,
                           const std::function<bool()>& is_cancelled);

} // namespace ninfer::serve
