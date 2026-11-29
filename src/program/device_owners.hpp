// src/program/device_owners.hpp - what Flash-Next's engine holds outside its objects, each given back when its owner
// ends, on every return: a device allocation, a stream, the vision path's position tables, the elastic K/V's ranges.
// The engine may run in the server's process (lamina), which starts it again after an unload.
#pragma once

#include "lamina/core/layer.hpp"
#include "lamina/kernels/mrope.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace lamina::program {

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

/// The vision path's position table (kernels/mrope.hpp: a cell's (t, h, w), which every rope kernel of the GPU reads)
/// on each GPU that runs the model's layers: the main GPU's, then --prompt-split's later stages'.  At the owner's end
/// each GPU's table is unset, then freed, the last one first; the main GPU is the current device after it.
class MropeTables {
public:
    MropeTables() = default;
    MropeTables(const MropeTables&) = delete;
    MropeTables& operator=(const MropeTables&) = delete;
    ~MropeTables() {
        for (auto t = tables_.rbegin(); t != tables_.rend(); ++t) {
            cudaSetDevice(t->second);
            lamina::kernels::mrope_table_set(nullptr);
            cudaFree(t->first);
        }
    }
    /// `host` (3 positions a cell) copied to a table on `dev`, set as that GPU's, which is the current device after it;
    /// false when there is no VRAM for it (nothing held then, the CUDA error left to the caller).
    bool add(int dev, const std::vector<int32_t>& host) {
        const size_t bytes = host.size() * sizeof(int32_t);
        cudaSetDevice(dev);
        int32_t* t = nullptr;
        if (cudaMalloc(&t, bytes) != cudaSuccess) return false;
        if (cudaMemcpy(t, host.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(t);
            return false;
        }
        lamina::kernels::mrope_table_set(t);
        tables_.emplace_back(t, dev);
        return true;
    }
    /// No table: the run has no vision path.
    bool empty() const { return tables_.empty(); }
    /// Whether `dev` holds one.
    bool on(int dev) const {
        for (const auto& t : tables_)
            if (t.second == dev) return true;
        return false;
    }
    /// `host` into every GPU's table, landed when it returns: a pageable copy may return before its DMA lands, and
    /// the rope kernels read the table from non-blocking streams.  The current device stays.
    bool upload(const std::vector<int32_t>& host) const {
        const size_t bytes = host.size() * sizeof(int32_t);
        int cur = 0;
        cudaGetDevice(&cur);
        bool ok = true;
        for (const auto& [t, dev] : tables_) {
            if (!ok) break;
            cudaSetDevice(dev);
            ok = cudaMemcpy(t, host.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaDeviceSynchronize() == cudaSuccess;
        }
        cudaSetDevice(cur);
        return ok;
    }

private:
    std::vector<std::pair<int32_t*, int>> tables_;   // (the table, its GPU), the main GPU's first
};

/// The elastic K/V's ranges (the session's and the drafter's, core/layer.hpp's qsa_kv_elastic_*), unmapped and freed
/// at the owner's end.
struct ElasticKvPools {
    ElasticKvPools() = default;
    ElasticKvPools(const ElasticKvPools&) = delete;
    ElasticKvPools& operator=(const ElasticKvPools&) = delete;
    ~ElasticKvPools() { lamina::core::qsa_kv_elastic_release(); }
};

}   // namespace lamina::program
