// src/prefill/fp4_probe.cu - built with the NVFP4 and MXFP4 MMQ instances' architectures (CMakeLists.txt: the
// lamina_mmq_fp4 objects, an RTX 50's 12Xa): whether their code loads on a GPU is whether this kernel's does.  12Xa
// runs on that compute capability alone, so a 12.0 build's instances have no code for a 12.1 GPU (the DGX Spark's
// GB10) though its compute capability passes the FP4 check.
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace lamina::prefill::mmq {
namespace {

__global__ void fp4_probe_kernel() {}

}   // namespace

bool fp4_code_loads() {
    static std::atomic<int8_t> per_device[64] = {};   // 0 unknown, 1 loads, 2 does not
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int8_t v = per_device[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaFuncAttributes a{};
        v = cudaFuncGetAttributes(&a, fp4_probe_kernel) == cudaSuccess ? 1 : 2;
        (void) cudaGetLastError();   // (no kernel image: not a sticky error)
        per_device[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

}   // namespace lamina::prefill::mmq
