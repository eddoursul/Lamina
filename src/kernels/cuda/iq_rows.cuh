// src/kernels/cuda/iq_rows.cuh - several weight rows against several q8_1 activation rows, each call's weights decoded
// once: what the dense products (iq_mmvq.cu) and the grouped experts (iq_kernels.cu) share.
#pragma once

#include "iq_dot.cuh"

#include <type_traits>

namespace lamina::kernels {
namespace {

// Rows of `calls` calls, G lanes a row, every value llama.cpp's to the bit, whose warp takes one row: its lane l sums
// calls l, l + 32, ... in order and warp_sum folds the lanes.  Lane t of a G-lane group stands for that warp's lanes
// t + G j, keeps each one's sum and folds them in warp_sum's order (its xor 16 .. G steps in registers, the rest by
// shuffles within the group).  A call's weights are decoded once (S: Split) for the NE entries x[c], and an entry's
// activation block is fetched once for the R rows w[r]; `lut` is the format's codebook.  NS: the calls where they are
// compiled in (3-20% faster), or 0; LATE: their loop unrolled after the other passes, which leaves another allocation
// of registers (native_gus_kernel).
template <class S, class F, int G, int NS, bool LATE, int R, int NE>
__device__ __forceinline__ void rows_sub(const uint8_t* const (&w)[R], const block_q8_1* const (&x)[NE], int t,
                                         const void* lut, float (&out)[R][NE], int calls = NS) {
    constexpr int J = 32 / G;
    float acc[J][R][NE];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < NE; ++c) acc[j][r][c] = 0.0f;
    const auto call = [&](int j, int k0) {
        const int k = k0 + t;
        if ((NS == 0 || NS % G != 0) && k >= calls) return;
        // k0 a multiple of the block's calls: the thread's lane alone picks the slice, its block a constant away (not
        // for IQ3_S: see native_gus_kernel)
        constexpr bool aligned = G % F::ipb == 0 && 32 % F::ipb == 0 && !std::is_same_v<F, Fmt<GgmlType::IQ3_S>>;
        const int kbx = aligned ? k0 / F::ipb + t / F::ipb : k / F::ipb;
        const int iqs = F::step * ((aligned ? t : k) % F::ipb);
        typename S::W wv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wv[r] = S::load(w[r], kbx, iqs, lut);
#pragma unroll
        for (int c = 0; c < NE; ++c) {
            const typename S::A a = S::fetch(x[c] + kbx * (F::qk / 32), iqs);
#pragma unroll
            for (int r = 0; r < R; ++r) acc[j][r][c] += S::apply(wv[r], a);
        }
    };
#pragma unroll
    for (int j = 0; j < J; ++j)
        if constexpr (LATE) {
#pragma unroll(NS)
            for (int k0 = G * j; k0 < calls; k0 += 32) call(j, k0);
        } else {
#pragma unroll
            for (int k0 = G * j; k0 < calls; k0 += 32) call(j, k0);
        }
#pragma unroll
    for (int h = J / 2; h >= 1; h /= 2)
#pragma unroll
        for (int j = 0; j < h; ++j)
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NE; ++c) acc[j][r][c] = __fadd_rn(acc[j][r][c], acc[j + h][r][c]);
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NE; ++c) {
            float v = acc[0][r][c];
#pragma unroll
            for (int o = G / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            out[r][c] = v;
        }
}

/// The codebook in shared memory (its scattered lookups 5-15% faster there), or null for a format without one
template <class S, int BYTES> __device__ __forceinline__ const void* stage_grid(uint32_t (&s_grid)[BYTES]) {
    if constexpr (S::grid_bytes > 0) {
        for (int i = threadIdx.x; i < S::grid_bytes / 4; i += blockDim.x) s_grid[i] = ((const uint32_t*) S::grid())[i];
        __syncthreads();
        return s_grid;
    }
    return nullptr;
}
template <class S> constexpr int kGridWords = S::grid_bytes > 0 ? S::grid_bytes / 4 : 1;

}   // namespace
}   // namespace lamina::kernels
