#pragma once

#include "core/device.h"
#include "core/tensor.h"
#include "inline_python.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace ninfer::dspine_experiment {

inline constexpr std::array<int, 5> target_layers{1, 16, 31, 46, 61};

inline bool enabled() {
    return inline_drafter != nullptr || std::getenv("NINFER_DSPINE_SOCKET") != nullptr;
}

inline const char* socket_path() { return std::getenv("NINFER_DSPINE_SOCKET"); }

class Worker {
public:
    Worker() {
        if (inline_drafter) { return; }
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        const char* path = socket_path();
        if (path == nullptr || std::strlen(path) >= sizeof(address.sun_path)) {
            throw std::invalid_argument("invalid DSpine worker socket path");
        }
        std::strcpy(address.sun_path, path);
        const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd < 0) { throw std::runtime_error("could not create DSpine worker socket"); }
        if (connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
            close(fd);
            throw std::runtime_error("could not connect to DSpine proposal worker");
        }
        fd_ = fd;
    }

    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;
    ~Worker() { if (fd_ >= 0) { close(fd_); } }

    void append(const Tensor& features, std::int32_t offset, std::int32_t start,
                std::int32_t count, cudaStream_t stream) {
        if (count == 0) { return; }
        constexpr std::int32_t rows = 25600;
        if (features.dtype != DType::BF16 || features.ne[0] != rows ||
            offset < 0 || count < 0 || offset + count > features.ne[1] ||
            features.nb[1] != rows * sizeof(std::uint16_t)) {
            throw std::logic_error("invalid DSpine context features");
        }
        const auto* source = static_cast<const std::uint16_t*>(features.data) + rows * offset;
        if (inline_drafter) {
            inline_drafter->append(source, start, count, stream);
            return;
        }
        const auto elements = static_cast<std::size_t>(rows) * count;
        staging_.resize(elements);
        CUDA_CHECK(cudaMemcpyAsync(staging_.data(), source, elements * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::array<std::int32_t, 4> header{1, start, count, 0};
        transfer<true>(header.data(), sizeof(header));
        transfer<true>(staging_.data(), elements * sizeof(std::uint16_t));
        std::int32_t status{};
        transfer<false>(&status, sizeof(status));
        if (status != count) { throw std::runtime_error("DSpine worker did not append context"); }
    }

    void propose(std::int32_t frontier, std::int32_t anchor, std::int32_t count,
                 std::int32_t width, const Tensor& drafts, cudaStream_t stream) {
        if (inline_drafter) {
            inline_drafter->propose(frontier, anchor, count, width, drafts.data, stream);
            return;
        }
        std::array<std::int32_t, 15> proposals{};
        if (count > 0) {
            std::array<std::int32_t, 4> header{2, frontier, anchor, count};
            transfer<true>(header.data(), sizeof(header));
            transfer<false>(proposals.data(), count * sizeof(std::int32_t));
            for (std::int32_t i = 0; i < count; ++i) {
                if (proposals[i] < 0 || proposals[i] >= 248077) {
                    throw std::runtime_error("DSpine worker returned an invalid proposal token");
                }
            }
        }
        // A pageable stack buffer must remain alive until the upload has completed.
        CUDA_CHECK(cudaMemcpyAsync(drafts.data, proposals.data(), width * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

private:
    template <bool Send>
    void transfer(void* data, std::size_t bytes) {
        auto* position = static_cast<char*>(data);
        while (bytes > 0) {
            ssize_t size;
            if constexpr (Send) { size = send(fd_, position, bytes, MSG_NOSIGNAL); }
            else { size = recv(fd_, position, bytes, 0); }
            if (size < 0 && errno == EINTR) { continue; }
            if (size <= 0) { throw std::runtime_error("DSpine worker connection ended"); }
            bytes -= static_cast<std::size_t>(size);
            position += size;
        }
    }

    int fd_ = -1;
    std::vector<std::uint16_t> staging_;
};

inline Worker& worker() {
    static Worker connection;
    return connection;
}

inline void append_prefill(const Tensor& features, const Tensor& positions, cudaStream_t stream) {
    std::int32_t start{};
    CUDA_CHECK(cudaMemcpyAsync(&start, positions.data, sizeof(start), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto end = start + features.ne[1];
    const auto prompt = std::stoi(std::getenv("NINFER_DSPINE_PROMPT_TOKENS"));
    const auto retained = std::max(start, std::max(0, prompt - 8192 + 1));
    if (retained < end) {
        worker().append(features, retained - start, retained, end - retained, stream);
    }
}

} // namespace ninfer::dspine_experiment
