// third_party/ggml-tq/tq_lane.cuh - a trellis lane's 8 codebook points, for the verify kernels (iq_dot.cuh) and the MMQ tile loader
// (tq.cuh).
//
// Lane l of a block is its weights 16l .. 16l+15, a pair a point: 8 steps of TQP, 4 of TQK and TQ2_T.  qs: the block's stream bytes
// (ggml-common-tq.h), 2-byte aligned (every trellis block has an even size).
#pragma once

#include "ggml-common-tq.h"

// TQP: steps 8l .. 8l+7 lie in the bits from S = (56 - 8l) * K, step 8l + j at S + (7 - j) * K.  S is a whole number of bytes, so
// r = S & 15 is 0 or 8, and five u16 words cover them (the fifth only when K > 5).
template<int K>
__device__ __forceinline__ void tqp_states8(const uint8_t* __restrict__ qs, int l, uint32_t (&s)[8]) {
    constexpr int nwords = 4 * K;
    const int S = (56 - 8 * l) * K, wb = S >> 4, r = S & 15;
    const uint16_t* w = (const uint16_t*) qs + wb;
    // only lane 0's window passes the block's end: K = 5, 6 its fourth word, K = 7 its fifth (its fourth is the last of the block)
    const int wrap = l == 0 ? -nwords : 0;
    // 32-bit windows: a 64-bit shift takes three instructions a state (S is a multiple of 16 for even K, r only for odd K)
    uint32_t lo = (uint32_t) w[0] | ((uint32_t) w[1] << 16);
    uint32_t hi = (uint32_t) w[2] | ((uint32_t) w[K > 6 ? 3 : 3 + wrap] << 16);
    if constexpr (K % 2 != 0) {
        lo = (lo >> r) | ((hi << 8) << (24 - r));   // r is 0 or 8: never a shift by 32
        if constexpr (K > 5) hi = (hi >> r) | (((uint32_t) w[4 + wrap] << 8) << (24 - r));
        else hi >>= r;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int sh = (7 - j) * K;
        const uint32_t v = sh >= 32 ? hi >> (sh - 32) : sh + TQ_STATE_BITS <= 32 ? lo >> sh : (lo >> sh) | (hi << (32 - sh));
        s[j] = v & TQ_STATE_MASK;
    }
}

// TQK: steps 4l .. 4l+3 lie in the bits from S = (28 - 4l) * K, step 4l + j at S + (3 - j) * K; r = S & 15 is 12 at most, and
// r + 3 * K + 15 <= 48: three u16 words.
template<int K>
__device__ __forceinline__ void tqk_states4(const uint8_t* __restrict__ qs, int l, uint32_t (&s)[4]) {
    constexpr int nwords = 2 * K;
    const int S = (28 - 4 * l) * K, wb = S >> 4, r = S & 15;
    const uint16_t* w = (const uint16_t*) qs + wb;
    const int wrap = l == 0 ? -nwords : 0;   // only lane 0's window passes the block's end, from its third word at the earliest
    const uint32_t w01 = (uint32_t) w[0] | ((uint32_t) w[1] << 16), w2 = w[2 + wrap];
    const uint32_t lo = __funnelshift_r(w01, w2, r), hi = w2 >> r;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int sh = (3 - j) * K;
        s[j] = (sh + TQ_STATE_BITS <= 32 ? lo >> sh : __funnelshift_r(lo, hi, sh)) & TQ_STATE_MASK;
    }
}

// TQ2_T: step t's state is the bytes t - 1 (high) and t
__device__ __forceinline__ void tq2t_states4(const uint8_t* __restrict__ qs, int l, uint32_t (&s)[4]) {
    const uint16_t* w = (const uint16_t*) qs + 2 * l;
    const uint32_t be = __byte_perm((uint32_t) w[0] | ((uint32_t) w[1] << 16), 0, 0x0123);   // byte 4l the highest
    const uint32_t prev = qs[(4 * l + 31) & 31];
    s[0] = ((prev << 8) | (be >> 24)) & TQ_STATE_MASK;
#pragma unroll
    for (int j = 1; j < 4; ++j) s[j] = (be >> (8 * (3 - j))) & TQ_STATE_MASK;
}

// The points of lane l's weight pairs in order: indices into the codebook
template<int T>
__device__ __forceinline__ void tq_lane_points(const uint8_t* __restrict__ qs, int l, uint32_t (&p)[8]) {
    if constexpr (tq_format<T>::step_weights == 2) {
        tqp_states8<tq_format<T>::bits>(qs, l, p);
#pragma unroll
        for (int j = 0; j < 8; ++j) p[j] = (p[j] * TQ_HASH) >> 21;
    } else {
        uint32_t s[4];
        if constexpr (T == TQ_ID_TQ2_T) tq2t_states4(qs, l, s);
        else tqk_states4<tq_format<T>::bits>(qs, l, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t x = s[j] * TQ_HASH;
            p[2 * j] = x >> 21;
            p[2 * j + 1] = (x >> 10) & 2047u;
        }
    }
}
