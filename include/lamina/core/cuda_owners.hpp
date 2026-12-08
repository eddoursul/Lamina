// include/lamina/core/cuda_owners.hpp - CUDA's objects, each given back when its owner ends, on every return: a device
// allocation, host memory the GPU maps, a stream, an event, an instantiated graph.  The engine may run in the server's
// process (lamina), which starts it again after an unload: what a part takes goes with it.  An owner gives its object
// back with the GPU current that was when it took it (a second GPU's, freed from the main GPU's thread), and before it
// takes another; it moves, it does not copy.  The handles' owners convert to their handles, so a CUDA call takes the
// owner as it took the handle.
#pragma once

#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/cuda_host.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <utility>

namespace lamina::core {

/// The current device, or -1 where it cannot be read
inline int current_device() {
    int dev = -1;
    return cudaGetDevice(&dev) == cudaSuccess ? dev : -1;
}

/// A CUDA object `Release` gives back at the owner's end, on the device that was current when it was taken.
template <class Handle, cudaError_t (*Release)(Handle)> class CudaOwned {
public:
    CudaOwned() = default;
    CudaOwned(const CudaOwned&) = delete;
    CudaOwned& operator=(const CudaOwned&) = delete;
    CudaOwned(CudaOwned&& o) noexcept : h_(std::exchange(o.h_, Handle{})), dev_(o.dev_) {}
    CudaOwned& operator=(CudaOwned&& o) noexcept {
        if (this != &o) {
            reset();
            h_ = std::exchange(o.h_, Handle{});
            dev_ = o.dev_;
        }
        return *this;
    }
    ~CudaOwned() { reset(); }
    /// `h` held from now on (taken on the current device), the one held before given back (no call once a fault lost
    /// the process's contexts: its end frees them).
    void reset(Handle h = Handle{}) {
        if (h_ != Handle{} && !cuda_faulted()) {
            const OnDevice on(dev_, dev_ >= 0);
            Release(h_);
        }
        h_ = h;
        dev_ = h != Handle{} ? current_device() : -1;
    }
    Handle get() const { return h_; }
    operator Handle() const { return h_; }

private:
    Handle h_{};
    int dev_ = -1;
};

/// A device allocation, freed at the owner's end.
class DeviceBuffer : public CudaOwned<void*, cudaFree> {
public:
    /// `bytes` on the current device, the allocation held before freed first; false when they cannot be had (nothing
    /// held then).
    bool alloc(size_t bytes) {
        reset();
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return false;
        reset(p);
        return true;
    }
    /// The allocation as `T*`.
    template <class T> T* as() const { return static_cast<T*>(get()); }
};

/// Host memory from cudaHostAlloc (page-locked; mapped where its flags ask), freed at the owner's end.
class HostAlloc : public CudaOwned<void*, cudaFreeHost> {
public:
    /// `bytes` with cudaHostAlloc's `flags`, the memory held before freed first; false when refused (nothing held
    /// then).
    bool alloc(size_t bytes, unsigned flags) {
        reset();
        void* p = nullptr;
        if (cudaHostAlloc(&p, bytes, flags) != cudaSuccess) return false;
        reset(p);
        return true;
    }
    /// The memory as `T*`.
    template <class T> T* as() const { return static_cast<T*>(get()); }
};

/// Zeroed host memory the GPU maps (cuda_host.hpp's `mapped`): `h` the host's pointer, `d` the device's; freed at the
/// owner's end.
template <class T> struct Mapped {
    T* h = nullptr;
    T* d = nullptr;
    Mapped() = default;
    Mapped(const Mapped&) = delete;
    Mapped& operator=(const Mapped&) = delete;
    Mapped(Mapped&& o) noexcept : h(o.h), d(o.d), host_(std::move(o.host_)) { o.h = o.d = nullptr; }
    Mapped& operator=(Mapped&& o) noexcept {
        if (this != &o) {
            host_ = std::move(o.host_);
            h = std::exchange(o.h, nullptr);
            d = std::exchange(o.d, nullptr);
        }
        return *this;
    }
    /// `bytes` with cudaHostAlloc's `flags`, the memory held before freed first; false when refused (what was taken
    /// is freed with the owner).
    bool alloc(size_t bytes, unsigned flags = cudaHostAllocMapped) {
        host_.reset();
        h = d = nullptr;
        void *hp = nullptr, *dp = nullptr;
        const bool ok = mapped(bytes, &hp, &dp, flags);
        host_.reset(hp);
        h = (T*) hp;
        d = ok ? (T*) dp : nullptr;
        return ok;
    }

private:
    HostAlloc host_;
};

/// A stream, destroyed at the owner's end.
class Stream : public CudaOwned<cudaStream_t, cudaStreamDestroy> {
public:
    /// One with `flags` on the current device, the one held before destroyed first; false when it cannot be made.
    bool create(unsigned flags) {
        reset();
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, flags) != cudaSuccess) return false;
        reset(s);
        return true;
    }
};

/// An event, destroyed at the owner's end.
class Event : public CudaOwned<cudaEvent_t, cudaEventDestroy> {
public:
    /// One with `flags` on the current device, the one held before destroyed first; false when it cannot be made.
    bool create(unsigned flags) {
        reset();
        cudaEvent_t e = nullptr;
        if (cudaEventCreateWithFlags(&e, flags) != cudaSuccess) return false;
        reset(e);
        return true;
    }
};

/// An instantiated graph (graph_capture.hpp's capture_graph makes one), destroyed at the owner's end.
using GraphExec = CudaOwned<cudaGraphExec_t, cudaGraphExecDestroy>;

}   // namespace lamina::core
