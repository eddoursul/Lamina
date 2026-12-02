// include/lamina/core/device_memory.hpp - a GPU's free and total memory as the engine sizes its buffers by.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace lamina::core {

/// The free figure of a GPU that shares the system's memory: what the OS has available (MemAvailable, its page cache
/// counted) less `headroom`, where that is more than cudaMemGetInfo's `cuda_free` (MemFree alone)
inline size_t uma_free(size_t cuda_free, uint64_t avail, uint64_t headroom) {
    return avail > headroom && avail - headroom > cuda_free ? (size_t) (avail - headroom) : cuda_free;
}

/// cudaMemGetInfo of the current device, its free figure as the engine counts it.  On a GPU that shares the system's
/// memory - cudaDevAttrIntegrated, under Linux: the DGX Spark (GB10), Jetson - cudaMemGetInfo counts only MemFree, not
/// the page cache, which with a model read from its GGUF is mostly that file's clean pages and gives way to a device
/// allocation (NVIDIA's DGX Spark Porting Guide, 5.5): there free is uma_free's, MemAvailable less 6 GiB for the OS
/// and the engine's host side (LAMINA_UMA_HEADROOM_GIB).  Elsewhere both are cudaMemGetInfo's.  LAMINA_VRAM_CAP_MIB
/// (tests): every card as one of that many MiB, its free memory less what it lacks.
cudaError_t device_mem_info(size_t* free_b, size_t* total_b);

}   // namespace lamina::core
