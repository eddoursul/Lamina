// third_party/ggml-tq/tq.cuh - the trellis expert types of Agention's Gyro files (TQ2_T, TQK6, TQK7, TQP5, TQP6, TQP7) for
// ggml-cuda's MMQ tile loader.
// Derived from agentionai/llama.cpp ggml/src/ggml-cuda/tq.cuh (MIT, the ggml authors; Laurent Zuijdwijk): only what the MMQ path
// needs, reading the engine's copies of the codebook tables (ggml-common-tq.h, tq_lut_i8.cuh).
//
// A 128-weight block is split into 8 lanes of 16 weights, 8 codebook points each (tq_lane.cuh).
#pragma once

#include "common.cuh"
#include "ggml-common-tq.h"
#include "tq_lut_i8.cuh"
#include "tq_lane.cuh"

#define TQ_LANES      8   // lanes per 128-weight block
#define TQ_INTS_LANE  4   // the lane's 16 int8 weights as ints

#define QR_TQ 4
#define QI_TQ (QK_TQ/QR_TQ)

#define TQ_TYPE_TRAITS(T) \
    template<> struct ggml_cuda_type_traits<T> { \
        static constexpr int qk = QK_TQ; static constexpr int qr = QR_TQ; static constexpr int qi = QI_TQ; \
        static constexpr int bs = sizeof(tq_block<T>); };
TQ_TYPE_TRAITS(GGML_TYPE_TQ2_T)
TQ_TYPE_TRAITS(GGML_TYPE_TQK6)
TQ_TYPE_TRAITS(GGML_TYPE_TQK7)
TQ_TYPE_TRAITS(GGML_TYPE_TQP5)
TQ_TYPE_TRAITS(GGML_TYPE_TQP6)
TQ_TYPE_TRAITS(GGML_TYPE_TQP7)
#undef TQ_TYPE_TRAITS

static constexpr __host__ __device__ bool ggml_cuda_type_is_tq(ggml_type type) {
    return type >= GGML_TYPE_TQ2_T && type <= GGML_TYPE_TQP7;
}

// Lane l of a block as 16 int8 values (4 packed ints, weight order) with one float scale per lane, i.e. weights ~= scale * q.
// The int8 codebook (one global scale) is already int8: no decode to float.
template <ggml_type type>
static __device__ __forceinline__ float tq_lane_to_q8(const tq_block<type> * b, const int l, int q[TQ_INTS_LANE]) {
    uint32_t p[2*TQ_INTS_LANE];
    tq_lane_points<type>(b->qs, l, p);
#pragma unroll
    for (int i = 0; i < TQ_INTS_LANE; ++i) {
        q[i] = (int) ((uint32_t) tq_lut_i8[p[2*i]] | ((uint32_t) tq_lut_i8[p[2*i + 1]] << 16));
    }
    // the block structs here hold the fp16 scale as uint16_t: reinterpret, do not convert
    return __half2float(__ushort_as_half(b->d)) * TQ_LUT_I8_SCALE;
}
