// src/kernels/cuda/small_dot.cuh - one row's dot over 8 weights of a 32-weight block (Q4_0, Q5_0, Q8_0, IQ4_NL) and its
// q8_1 activations: native_mmvq's, and the draft head copy's exact rows (draft_proxy.cu).
#pragma once

#include "lamina/kernels/q8_1_block.hpp"
#include "vecdotq.cuh"

namespace lamina::kernels {
namespace {

// The four 32-element formats use native two-byte loads and VDR=2. The affine
// Q4_0/Q5_0 correction consumes the sum stored in Q8_1 (d times the codes' sum, an
// fp16), exactly as the pinned CUDA dot does; a signed-integer code substitution would round otherwise.
__device__ __forceinline__ float small_q8_dot(const block_q4_0* __restrict__ w, const BlockQ8_1* __restrict__ x,
                                              int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = get_int_b2(w->qs, iqs + i);
        const int vi0 = (v >> 0) & 0x0f0f0f0f;
        const int vi1 = (v >> 4) & 0x0f0f0f0f;
        sumi = LAMINA_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        sumi = LAMINA_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 4 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const block_q5_0* __restrict__ w, const BlockQ8_1* __restrict__ x,
                                              int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = get_int_b2(w->qs, iqs + i);
        const int vh = get_int_b2(w->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = LAMINA_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = LAMINA_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 8 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const block_q8_0* __restrict__ w, const BlockQ8_1* __restrict__ x,
                                              int iqs) {
    return vec_dot_q8_0_q8_1(w, x, 0, iqs);
}

__device__ __forceinline__ float small_q8_dot(const block_iq4_nl* __restrict__ w, const BlockQ8_1* __restrict__ x,
                                              int iqs) {
    return vec_dot_iq4_nl_q8_1(w, x, 0, iqs);
}

}   // namespace
}   // namespace lamina::kernels
