// Implements: src/core/decode_graph.h
//
// THE MULTI-DEVICE CONSTRAINTS THAT ACTUALLY BIND, and what each one forces.
// Measured on CUDA 13.1 / driver 580.178.04 by tools/tp2/capture_probe.cu and
// tools/tp2/transport_probe.cu; re-run both on any new two-GPU topology.
//
//  1. TWO LIVE CAPTURES CANNOT BE LINKED. cudaStreamWaitEvent on an event recorded inside a
//     *different* live capture fails with cudaErrorStreamCaptureMerge. A tensor-parallel
//     event-ordered decode program therefore needs ONE graph holding both devices' nodes, with
//     the peer stream forked into the origin's capture (DecodeGraphPeerBridge). A packet-only
//     domain can instead capture independent device graphs and submit them concurrently.
//
//  2. MEMCPY NODES MUST NAME THEIR MEMORY BY UVA POINTER, not by device id. cudaMemcpyPeerAsync
//     -- the explicit (ptr, device, ptr, device) form -- is rejected inside a capture region with
//     cudaErrorStreamCaptureUnsupported. cudaMemcpyAsync with cudaMemcpyDeviceToDevice over UVA
//     pointers expresses the same cross-device transfer and IS captured, because a UVA pointer
//     already resolves to its device and the node needs no separate context argument. Forces:
//     src/ops/common/allreduce.cu pulls with the UVA form (see its pull_peer()).
//
//  3. cudaGraphExecUpdate REQUIRES THE SAME TOPOLOGY, INCLUDING NODE DEVICE RESIDENCY. Swapping
//     an installed profile into an existing executable only works while every node keeps the
//     device and context it was captured on. That holds here because all profiles of a family
//     are captured from the same body against the same two DeviceContexts; it is why the
//     profile-boundary swap is exercised deliberately in tests/targets/qwen3_6_27b/
//     test_graph_tp2.cpp rather than left to chance.
//
//  4. NO DEVICE-SIDE LAUNCH. cudaGraphInstantiate is deliberately called with flags 0, NOT
//     cudaGraphInstantiateFlagDeviceLaunch: device-launchable graphs must be single-device, so
//     requesting that flag would reject exactly the cross-device graph this file exists to build.
//
//  5. EVENT RECORDS AND WAITS BECOME EDGES, NOT NODES. A captured graph therefore holds only real
//     device work; the collectives' four-event choreography costs zero nodes. This is what makes
//     the node count a usable measurement of "did both devices' work get captured".
#include "core/decode_graph.h"

#include "core/device.h"

#include <cstdio>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace ninfer {
namespace {

void log_cuda_error(const char* op, cudaError_t err) noexcept {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA cleanup failed during %s: %s: %s\n", op, cudaGetErrorName(err),
                     cudaGetErrorString(err));
    }
}

void destroy_graph_exec(cudaGraphExec_t& exec) noexcept {
    if (exec != nullptr) {
        log_cuda_error("cudaGraphExecDestroy", cudaGraphExecDestroy(exec));
        exec = nullptr;
    }
}

void destroy_graph(cudaGraph_t& graph) noexcept {
    if (graph != nullptr) {
        log_cuda_error("cudaGraphDestroy", cudaGraphDestroy(graph));
        graph = nullptr;
    }
}

void destroy_event(cudaEvent_t& event) noexcept {
    if (event != nullptr) {
        log_cuda_error("cudaEventDestroy", cudaEventDestroy(event));
        event = nullptr;
    }
}

// Current-device save/restore. Enrolling and retiring the peer stream requires that device to be
// current for the record and this one for the wait, and the caller's device must survive.
class ScopedDevice {
public:
    ScopedDevice() { CUDA_CHECK(cudaGetDevice(&previous_)); }

    ~ScopedDevice() { log_cuda_error("cudaSetDevice(restore)", cudaSetDevice(previous_)); }

    ScopedDevice(const ScopedDevice&)            = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;

    static void set(int device) { CUDA_CHECK(cudaSetDevice(device)); }

private:
    int previous_ = 0;
};

// Fork the peer stream into the capture that `stream` (the origin) has already begun.
void fork_peer(cudaStream_t stream, const DecodeGraphPeerCapture& peer) {
    const ScopedDevice scope;
    ScopedDevice::set(peer.bridge->origin_device());
    CUDA_CHECK(cudaEventRecord(peer.bridge->fork_event(), stream));
    ScopedDevice::set(peer.bridge->peer_device());
    CUDA_CHECK(cudaStreamWaitEvent(peer.stream, peer.bridge->fork_event(), 0));
}

// Join the peer stream back into the origin. Without this cudaStreamEndCapture reports
// cudaErrorStreamCaptureUnjoined and the whole capture is discarded.
void join_peer(cudaStream_t stream, const DecodeGraphPeerCapture& peer) {
    const ScopedDevice scope;
    ScopedDevice::set(peer.bridge->peer_device());
    CUDA_CHECK(cudaEventRecord(peer.bridge->join_event(), peer.stream));
    ScopedDevice::set(peer.bridge->origin_device());
    CUDA_CHECK(cudaStreamWaitEvent(stream, peer.bridge->join_event(), 0));
}

void discard_capture(cudaStream_t stream, std::span<const DecodeGraphPeerCapture> peers) noexcept {
    // Best effort: rejoin the peer so the origin's EndCapture is well formed. If the capture was
    // already invalidated these calls fail harmlessly and EndCapture then returns a null graph and
    // clears BOTH streams' capture state, which is the outcome that matters. Hand-rolled rather
    // than ScopedDevice because this runs on an exception path and must not throw.
    int caller_device = 0;
    const bool restore = !peers.empty() && cudaGetDevice(&caller_device) == cudaSuccess;
    for (const auto& capture : peers) {
        const auto* peer = &capture;
        log_cuda_error("cudaSetDevice(peer)", cudaSetDevice(peer->bridge->peer_device()));
        log_cuda_error("cudaEventRecord(join)",
                       cudaEventRecord(peer->bridge->join_event(), peer->stream));
        log_cuda_error("cudaSetDevice(origin)", cudaSetDevice(peer->bridge->origin_device()));
        log_cuda_error("cudaStreamWaitEvent(join)",
                       cudaStreamWaitEvent(stream, peer->bridge->join_event(), 0));
    }
    cudaGraph_t discard = nullptr;
    log_cuda_error("cudaStreamEndCapture(discard)", cudaStreamEndCapture(stream, &discard));
    destroy_graph(discard);
    for (const auto& capture : peers) {
        const auto* peer = &capture;
        // A stream left in capture mode would poison every later launch on it, so say so loudly
        // rather than failing mysteriously later.
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(peer->stream, &status) == cudaSuccess &&
            status != cudaStreamCaptureStatusNone) {
            std::fprintf(stderr,
                         "CUDA cleanup failed: peer stream is still capturing after a discarded "
                         "multi-device capture\n");
        }
    }
    if (restore) { log_cuda_error("cudaSetDevice(restore)", cudaSetDevice(caller_device)); }
}

} // namespace

class DecodeGraphDeviceLauncher::Impl {
public:
    explicit Impl(std::span<const int> devices):ranks_(static_cast<int>(devices.size())) {
        if(devices.size()!=2 && devices.size()!=4)
            throw std::invalid_argument("parallel graph launch requires two or four devices");
        for(int r=0;r<ranks_;++r){
            devices_[r]=devices[r];
            for(int p=0;p<r;++p)if(devices_[p]==devices_[r])
                throw std::invalid_argument("parallel graph launch requires distinct devices");
        }
        try{
            for(int r=1;r<ranks_;++r)workers_[r-1]=std::thread([this,r]{worker(r);});
            std::unique_lock lock(mutex_);
            completed_.wait(lock,[&]{return started_==ranks_-1;});
            for(const auto& error:errors_)if(error)std::rethrow_exception(error);
        }catch(...){stop();throw;}
    }
    ~Impl(){stop();}

    void launch(std::span<const DecodeGraphDeviceLaunch> devices){
        if(devices.size()!=static_cast<std::size_t>(ranks_))
            throw std::invalid_argument("parallel graph replay must match its startup device count");
        for(const auto& d:devices)
            if(!d.executable || !d.executable->ready() || !d.stream ||
               (d.input_bytes && (!d.host_input || !d.device_input)))
                throw std::invalid_argument("parallel graph replay requires live graphs, streams and input images");
        const ScopedDevice scope;
        {
            std::lock_guard lock(mutex_);
            for(int r=0;r<ranks_;++r)launches_[r]=devices[r];
            errors_={};remaining_=ranks_-1;++generation_;
        }
        submitted_.notify_all();
        try{ScopedDevice::set(devices_[0]);issue(0);}catch(...){errors_[0]=std::current_exception();}
        {
            std::unique_lock lock(mutex_);
            completed_.wait(lock,[&]{return remaining_==0;});
        }
        for(const auto& error:errors_)if(error)std::rethrow_exception(error);
    }
private:
    void issue(int rank){
        const auto& d=launches_[rank];
        if(d.input_bytes)CUDA_CHECK(cudaMemcpyAsync(d.device_input,d.host_input,d.input_bytes,
                                                   cudaMemcpyHostToDevice,d.stream));
        d.executable->launch(d.stream);
    }
    void worker(int rank){
        std::exception_ptr startup_error;
        try{ScopedDevice::set(devices_[rank]);}catch(...){startup_error=std::current_exception();}
        std::uint64_t seen=0;
        std::unique_lock lock(mutex_);
        errors_[rank]=startup_error;++started_;completed_.notify_one();
        for(;;){
            submitted_.wait(lock,[&]{return stopping_ || generation_!=seen;});
            if(stopping_)return;
            seen=generation_;lock.unlock();
            try{issue(rank);}catch(...){errors_[rank]=std::current_exception();}
            lock.lock();
            if(--remaining_==0)completed_.notify_one();
        }
    }
    void stop()noexcept{
        {std::lock_guard lock(mutex_);stopping_=true;}
        submitted_.notify_all();
        for(auto& worker:workers_)if(worker.joinable())worker.join();
    }
    const int ranks_;
    std::array<int,4> devices_{};
    std::array<DecodeGraphDeviceLaunch,4> launches_{};
    std::array<std::thread,3> workers_;
    std::array<std::exception_ptr,4> errors_;
    std::mutex mutex_;
    std::condition_variable submitted_,completed_;
    std::uint64_t generation_=0;
    int started_=0,remaining_=0;
    bool stopping_=false;
};

DecodeGraphDeviceLauncher::DecodeGraphDeviceLauncher(std::span<const int> devices)
    :impl_(std::make_unique<Impl>(devices)){}
DecodeGraphDeviceLauncher::~DecodeGraphDeviceLauncher()=default;
void DecodeGraphDeviceLauncher::launch(std::span<const DecodeGraphDeviceLaunch> devices){impl_->launch(devices);}

void capture_device_graphs(std::span<const DecodeGraphDeviceCapture> devices,
                           const std::function<void()>& body){
    if(devices.size()!=2 && devices.size()!=4)
        throw std::invalid_argument("independent decode capture requires two or four device streams");
    for(std::size_t i=0;i<devices.size();++i){
        if(!devices[i].stream || !devices[i].definition)throw std::invalid_argument("independent capture requires owned definitions");
        for(std::size_t j=0;j<i;++j)if(devices[j].device==devices[i].device || devices[j].definition==devices[i].definition)
            throw std::invalid_argument("independent captures require distinct devices and definitions");
    }
    const ScopedDevice scope;std::size_t begun=0,ended=0;
    try{
        for(const auto& device:devices){
            ScopedDevice::set(device.device);device.definition->reset();
            CUDA_CHECK(cudaStreamBeginCapture(device.stream,cudaStreamCaptureModeRelaxed));++begun;
        }
        body();
        for(const auto& device:devices){
            ScopedDevice::set(device.device);cudaGraph_t graph=nullptr;
            const auto result=cudaStreamEndCapture(device.stream,&graph);++ended;
            if(result!=cudaSuccess){destroy_graph(graph);CUDA_CHECK(result);}
            device.definition->graph_=graph;
        }
    }catch(...){
        for(std::size_t i=ended;i<begun;++i){
            (void)cudaSetDevice(devices[i].device);cudaGraph_t graph=nullptr;
            (void)cudaStreamEndCapture(devices[i].stream,&graph);destroy_graph(graph);
        }
        for(const auto& device:devices){(void)cudaSetDevice(device.device);device.definition->reset();}
        throw;
    }
}

DecodeGraphPeerBridge::DecodeGraphPeerBridge(int origin_device, int peer_device)
    : origin_device_(origin_device), peer_device_(peer_device) {
    if (origin_device == peer_device) {
        throw std::invalid_argument(
            "DecodeGraphPeerBridge requires two distinct devices; a capture cannot fork a stream "
            "into itself");
    }
    const ScopedDevice scope;
    cudaEvent_t created[4] = {nullptr, nullptr, nullptr, nullptr};
    // fork_ and completed_ are recorded on the origin; join_ and gate_ on the peer.
    const int device_of[4] = {origin_device, peer_device, peer_device, origin_device};
    for (int slot = 0; slot < 4; ++slot) {
        cudaError_t status = cudaSetDevice(device_of[slot]);
        if (status == cudaSuccess) {
            status = cudaEventCreateWithFlags(&created[slot], cudaEventDisableTiming);
        }
        if (status != cudaSuccess) {
            for (int done = 0; done < slot; ++done) { (void)cudaEventDestroy(created[done]); }
            throw std::runtime_error(std::string("DecodeGraphPeerBridge: event creation failed: ") +
                                     cudaGetErrorName(status) + ": " + cudaGetErrorString(status));
        }
    }
    fork_ = created[0];
    join_ = created[1];
    gate_ = created[2];
    completed_ = created[3];
}

DecodeGraphPeerBridge::~DecodeGraphPeerBridge() {
    destroy_event(fork_);
    destroy_event(join_);
    destroy_event(gate_);
    destroy_event(completed_);
}

DecodeGraphPeerBridge::DecodeGraphPeerBridge(DecodeGraphPeerBridge&& other) noexcept
    : origin_device_(other.origin_device_), peer_device_(other.peer_device_), fork_(other.fork_),
      join_(other.join_), gate_(other.gate_), completed_(other.completed_) {
    other.fork_ = nullptr;
    other.join_ = nullptr;
    other.gate_ = nullptr;
    other.completed_ = nullptr;
}

DecodeGraphPeerBridge& DecodeGraphPeerBridge::operator=(DecodeGraphPeerBridge&& other) noexcept {
    if (this == &other) { return *this; }
    destroy_event(fork_);
    destroy_event(join_);
    destroy_event(gate_);
    destroy_event(completed_);
    origin_device_ = other.origin_device_;
    peer_device_   = other.peer_device_;
    fork_          = other.fork_;
    join_          = other.join_;
    gate_          = other.gate_;
    completed_     = other.completed_;
    other.fork_    = nullptr;
    other.join_    = nullptr;
    other.gate_    = nullptr;
    other.completed_ = nullptr;
    return *this;
}

void DecodeGraphPeerBridge::gate_launch(cudaStream_t peer_stream,
                                        cudaStream_t origin_stream) const {
    if (gate_ == nullptr) {
        throw std::logic_error("a moved-from DecodeGraphPeerBridge cannot gate a graph launch");
    }
    const ScopedDevice scope;
    ScopedDevice::set(peer_device_);
    CUDA_CHECK(cudaEventRecord(gate_, peer_stream));
    ScopedDevice::set(origin_device_);
    CUDA_CHECK(cudaStreamWaitEvent(origin_stream, gate_, 0));
}

void DecodeGraphPeerBridge::gate_followup(cudaStream_t peer_stream,
                                          cudaStream_t origin_stream) const {
    if (completed_ == nullptr) {
        throw std::logic_error("a moved-from DecodeGraphPeerBridge cannot order graph followup");
    }
    const ScopedDevice scope;
    ScopedDevice::set(origin_device_);
    CUDA_CHECK(cudaEventRecord(completed_, origin_stream));
    ScopedDevice::set(peer_device_);
    CUDA_CHECK(cudaStreamWaitEvent(peer_stream, completed_, 0));
}

DecodeGraphDefinition::~DecodeGraphDefinition() { reset(); }

DecodeGraphDefinition::DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept
    : graph_(other.graph_) {
    other.graph_ = nullptr;
}

DecodeGraphDefinition& DecodeGraphDefinition::operator=(DecodeGraphDefinition&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    graph_ = other.graph_;

    other.graph_ = nullptr;
    return *this;
}

void DecodeGraphDefinition::capture(cudaStream_t stream, const std::function<void()>& body) {
    capture(stream, body, std::span<const DecodeGraphPeerCapture>{});
}

void DecodeGraphDefinition::capture(cudaStream_t stream, const std::function<void()>& body,
                                    std::span<const DecodeGraphPeerCapture> peers) {
    if (peers.size() != 0 && peers.size() != 1 && peers.size() != 3) {
        throw std::invalid_argument("decode graph capture requires one, two or four devices");
    }
    for (std::size_t i = 0; i < peers.size(); ++i) {
        const auto& peer = peers[i];
        if (peer.bridge == nullptr || !peer.bridge->live() || peer.stream == nullptr) {
            throw std::invalid_argument("multi-device capture requires live peer bridges and streams");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (peers[j].bridge->origin_device() != peer.bridge->origin_device() ||
                peers[j].bridge->peer_device() == peer.bridge->peer_device()) {
                throw std::invalid_argument("decode graph peers require a common origin and distinct devices");
            }
        }
    }
    reset();

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));

    std::size_t forked = 0;
    try {
        for (const auto& peer : peers) {
            fork_peer(stream, peer);
            ++forked;
        }
        body();
        for (const auto& peer : peers) { join_peer(stream, peer); }
    } catch (...) {
        discard_capture(stream, peers.first(forked));
        throw;
    }

    cudaGraph_t graph = nullptr;

    cudaError_t err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess) {
        destroy_graph(graph);
        CUDA_CHECK(err);
    }

    graph_ = graph;
}

bool DecodeGraphDefinition::ready() const noexcept { return graph_ != nullptr; }

std::size_t DecodeGraphDefinition::node_count() const {
    if (graph_ == nullptr) { return 0; }
    std::size_t nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph_, nullptr, &nodes));
    return nodes;
}

void DecodeGraphDefinition::reset() noexcept { destroy_graph(graph_); }

DecodeGraphExecutable::~DecodeGraphExecutable() { reset(); }

DecodeGraphExecutable::DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept
    : exec_(other.exec_) {
    other.exec_ = nullptr;
}

DecodeGraphExecutable& DecodeGraphExecutable::operator=(DecodeGraphExecutable&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    exec_       = other.exec_;
    other.exec_ = nullptr;
    return *this;
}

void DecodeGraphExecutable::instantiate(const DecodeGraphDefinition& definition) {
    if (!definition.ready()) {
        throw std::logic_error("cannot instantiate an empty CUDA Graph definition");
    }
    reset();

    cudaGraphExec_t exec  = nullptr;
    const cudaError_t err = cudaGraphInstantiate(&exec, definition.graph_, 0);
    if (err != cudaSuccess) {
        destroy_graph_exec(exec);
        CUDA_CHECK(err);
    }
    exec_ = exec;
}

void DecodeGraphExecutable::update(const DecodeGraphDefinition& definition) {
    if (!ready() || !definition.ready()) {
        throw std::logic_error("CUDA Graph update requires a definition and executable");
    }

    cudaGraphExecUpdateResultInfo result{};
    const cudaError_t err = cudaGraphExecUpdate(exec_, definition.graph_, &result);
    if (err != cudaSuccess || result.result != cudaGraphExecUpdateSuccess) {
        throw std::runtime_error(
            "CUDA Graph executable update failed: " + std::string(cudaGetErrorName(err)) +
            " (update result " + std::to_string(static_cast<int>(result.result)) + ")");
    }
}

void DecodeGraphExecutable::upload(cudaStream_t stream) {
    if (!ready()) { throw std::logic_error("cannot upload an empty CUDA Graph executable"); }
    CUDA_CHECK(cudaGraphUpload(exec_, stream));
}

void DecodeGraphExecutable::launch(cudaStream_t stream) {
    if (!ready()) { throw std::logic_error("cannot launch an empty CUDA Graph executable"); }
    CUDA_CHECK(cudaGraphLaunch(exec_, stream));
}

bool DecodeGraphExecutable::ready() const noexcept { return exec_ != nullptr; }

void DecodeGraphExecutable::reset() noexcept { destroy_graph_exec(exec_); }

} // namespace ninfer
