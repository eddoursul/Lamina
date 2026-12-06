// src/kernels/cuda/gr.cu - the gated residual / hyper-connection write, `gr_write` (include/lamina/kernels/gr.hpp).
#include "lamina/kernels/gr.hpp"
#include "lamina/kernels/native_gr_postops.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace lamina::kernels {

void gr_write(const float* R, const float* block_out, const float* inject, const GrShapes& s, float* R_out,
              void* stream) {
    if (s.n_embd <= 0 || s.hc <= 0) return;
    native_gr_post(R, block_out, inject, R_out, (int) s.n_embd, (int) s.hc, stream);
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "gr_write: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

}   // namespace lamina::kernels
