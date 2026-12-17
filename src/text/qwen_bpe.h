#pragma once

#include "ninfer/types.h"

#include <chrono>
#include <string_view>
#include <vector>

namespace ninfer::text {

// Shared byte-BPE work accounting. Model frontends own message protocols;
// this mechanism only bounds cancellable/deadlined text preparation.
class EncodingControl {
public:
    explicit EncodingControl(const PreparationControl& control) : control_(control) { check(); }
    void check() const {
        if(control_.cancellation.requested())
            throw RequestError(RequestErrorKind::Cancelled,"inference request was cancelled during tokenization");
        if(control_.deadline!=std::chrono::steady_clock::time_point{} &&
            std::chrono::steady_clock::now()>=control_.deadline)
            throw RequestError(RequestErrorKind::QueueTimeout,"inference request expired during tokenization");
    }
    void step(){if((++work_&1023U)==0)check();}
private:
    const PreparationControl& control_;
    std::size_t work_=0;
};

// Exact shared Qwen3.8/Qwen4 regex segmentation. Views borrow the original
// UTF-8 input. This function neither normalizes text nor recognizes controls.
std::vector<std::string_view> qwen_bpe_words(std::string_view text,EncodingControl& control);

} // namespace ninfer::text
