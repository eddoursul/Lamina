// include/lamina/core/cuda_owners.hpp - CUDA's objects, each given back when its owner ends, on every return: a device
// allocation, host memory the GPU maps, a stream, an event, an instantiated graph.  The engine may run in the server's
// process (lamina), which starts it again after an unload: what a part takes goes with it.  The handles' owners convert
// to their handles, so a CUDA call takes the owner as it took the handle.
#pragma once

#include "lamina/core/cuda_host.hpp"

#include <cuda_runtime.h>

#include <cstddef>

namespace lamina::core {

/// A device allocation, freed at the owner's end.
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() {
        if (p_ != nullptr) cudaFree(p_);
    }
    /// `bytes` on the current device; false when they cannot be had (nothing held then).
    bool alloc(size_t bytes) {
        if (cudaMalloc(&p_, bytes) == cudaSuccess) return true;
        p_ = nullptr;
        return false;
    }
    void* get() const { return p_; }

private:
    void* p_ = nullptr;
};

/// Zeroed host memory the GPU maps (cuda_host.hpp's `mapped`): `h` the host's pointer, `d` the device's; freed at the
/// owner's end.
template <class T> struct Mapped {
    T* h = nullptr;
    T* d = nullptr;
    Mapped() = default;
    Mapped(const Mapped&) = delete;
    Mapped& operator=(const Mapped&) = delete;
    ~Mapped() {
        if (h != nullptr) cudaFreeHost(h);
    }
    /// `bytes` with cudaHostAlloc's `flags`; false when refused.
    bool alloc(size_t bytes, unsigned flags = cudaHostAllocMapped) {
        return mapped(bytes, (void**) &h, (void**) &d, flags);
    }
};

/// A stream, destroyed at the owner's end.
class Stream {
public:
    Stream() = default;
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() {
        if (s_ != nullptr) cudaStreamDestroy(s_);
    }
    /// One with `flags` on the current device; false when it cannot be made.
    bool create(unsigned flags) {
        if (cudaStreamCreateWithFlags(&s_, flags) == cudaSuccess) return true;
        s_ = nullptr;
        return false;
    }
    cudaStream_t get() const { return s_; }
    operator cudaStream_t() const { return s_; }

private:
    cudaStream_t s_ = nullptr;
};

/// An event, destroyed at the owner's end.
class Event {
public:
    Event() = default;
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() {
        if (e_ != nullptr) cudaEventDestroy(e_);
    }
    /// One with `flags` on the current device; false when it cannot be made.
    bool create(unsigned flags) {
        if (cudaEventCreateWithFlags(&e_, flags) == cudaSuccess) return true;
        e_ = nullptr;
        return false;
    }
    operator cudaEvent_t() const { return e_; }

private:
    cudaEvent_t e_ = nullptr;
};

/// An instantiated graph, destroyed at the owner's end.
class GraphExec {
public:
    GraphExec() = default;
    GraphExec(const GraphExec&) = delete;
    GraphExec& operator=(const GraphExec&) = delete;
    ~GraphExec() {
        if (x_ != nullptr) cudaGraphExecDestroy(x_);
    }
    /// `graph` instantiated (the graph stays the caller's); the error when it is refused (nothing held then).
    cudaError_t instantiate(cudaGraph_t graph) {
        const cudaError_t e = cudaGraphInstantiate(&x_, graph, 0);
        if (e != cudaSuccess) x_ = nullptr;
        return e;
    }
    operator cudaGraphExec_t() const { return x_; }

private:
    cudaGraphExec_t x_ = nullptr;
};

}   // namespace lamina::core
