// tests/kernels/hadamard_rows.cuh - the Hadamard-folded experts' rotation (lamina/kernels/cpu/hadamard.hpp) of float
// rows on the GPU, the reference of the kernels that rotate what they quantize.
#pragma once

#include "fwht.cuh"
#include "lamina/kernels/cpu/hadamard.hpp"

#include <cuda_runtime.h>

#include <cstdint>

// a warp a block of 128 values
__global__ static void hadamard_rows_kernel(float* __restrict__ x, const float* __restrict__ signs, float scale,
                                            int64_t blocks, int64_t width) {
    constexpr int kBlock = lamina::kernels::cpu::kHadamardBlock;
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (b >= blocks) return;
    const int lane = threadIdx.x & 31;
    const int64_t at = b * kBlock + lane;
    float v[4];
    for (int j = 0; j < 4; ++j) v[j] = x[at + j * 32] * (signs != nullptr ? signs[(at + j * 32) % width] : 1.0f);
    fwht128_warp(v, lane, scale);
    for (int j = 0; j < 4; ++j) x[at + j * 32] = v[j];
}
/// x = H_128 (signs * x) in place, `rows` rows of `width` floats (a multiple of 128); `signs` `width` floats or null
static inline void hadamard_rows(float* x, int64_t rows, int64_t width, const float* signs, cudaStream_t s) {
    using lamina::kernels::cpu::kHadamardBlock;
    const int64_t blocks = rows * width / kHadamardBlock;
    hadamard_rows_kernel<<<(unsigned) ((blocks + 7) / 8), 256, 0, s>>>(x, signs, lamina::kernels::cpu::hadamard_scale(),
                                                                       blocks, width);
}
