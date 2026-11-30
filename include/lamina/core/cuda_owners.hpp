// include/lamina/core/cuda_owners.hpp - CUDA's objects, each given back when its owner ends, on every return: a device
// allocation, a stream.  The engine may run in the server's process (lamina), which starts it again after an unload:
// what a part takes goes with it.
#pragma once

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

private:
    cudaStream_t s_ = nullptr;
};

}   // namespace lamina::core
