// src/kernels/cpu/tq_states.hpp - the trellis states of one block (third_party/ggml-tq/ggml-common-tq.h), internal to
// src/kernels/cpu/tq_*.cpp.
//
// A lane is 16 weights: 8 steps of TQP, 4 of TQK and TQ2_T.  Words of 64 bits hold the states of consecutive steps, the
// last step's in the lowest bits: 8 steps a word where 7 * K + 15 <= 64 (TQP: a lane; TQK: two lanes), a TQ2_T lane's
// 4.  In the circular stream of TQP and TQK word m starts at a whole byte, and only word 0 runs past the stream's end,
// into its first bytes.
#pragma once

#include "ggml-common-tq.h"

#include <cstdint>
#include <cstring>
#include <type_traits>

namespace lamina::kernels::cpu::tq_detail {
// internal linkage: each object (tq_cpu, tq_avx2, tq_avx512, built for their own ISAs) keeps its own copies, where one
// inline copy the linker kept for all could be the AVX-512 object's, run on an AVX2 CPU
namespace {

inline constexpr int kTqLanes = 8, kTqLaneWeights = QK_TQ / kTqLanes;

inline uint64_t tq_ld64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;   // little-endian: every target this engine builds for
}

/// Where format T's states lie in a block's words
template <int T> struct TqWords {
    static constexpr int kBits = tq_format<T>::bits;
    static constexpr int kLaneSteps = kTqLaneWeights / tq_format<T>::step_weights;
    static constexpr int kSteps = T == TQ_ID_TQ2_T ? kLaneSteps : 8;   // a word's
    static constexpr int kWords = kTqLanes * kLaneSteps / kSteps;
    uint64_t word[kWords];

    explicit TqWords(const uint8_t* qs) {
        if constexpr (T == TQ_ID_TQ2_T) {
            for (int l = 0; l < kWords; ++l) {
                const uint8_t* b = qs + 4 * l;
                word[l] = (uint64_t) qs[(4 * l + 31) & 31] << 32 | (uint32_t) b[0] << 24 | (uint32_t) b[1] << 16 |
                          (uint32_t) b[2] << 8 | b[3];
            }
        } else {
            constexpr int tail = 8 * (8 - kBits);   // word 0: the stream's last K bytes, then its first 8 - K
            word[0] = (tq_ld64(qs + (kWords - 1) * kBits - (8 - kBits)) >> tail) | (tq_ld64(qs) << (8 * kBits));
            for (int m = 1; m < kWords; ++m) word[m] = tq_ld64(qs + (kWords - 1 - m) * kBits);
        }
    }
    /// Lane l's states, for state()
    uint64_t lane(int l) const {
        if constexpr (kSteps == kLaneSteps) return word[l];
        else return word[l >> 1] >> ((~l & 1) * kLaneSteps * kBits);   // a word's first lane in its higher bits
    }
    /// The state of a lane's step j: with j a constant, one shift by a constant
    static uint32_t state(uint64_t lane, int j) {
        return (uint32_t) (lane >> ((kLaneSteps - 1 - j) * kBits)) & TQ_STATE_MASK;
    }
};

/// A state table's entry for format T: a step's weights as int16
template <int T> using TqEntry = std::conditional_t<tq_format<T>::step_weights == 4, uint64_t, uint32_t>;

/// fp16 bits -> float, exact (the block scales and the activation scales).
inline float tq_half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (man << 13);
    } else if (exp != 0) {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    } else if (man == 0) {
        bits = sign;
    } else {   // subnormal: man * 2^-24, exact in float
        const float m = (float) man * (1.0f / 16777216.0f);
        return sign ? -m : m;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t tq_ld16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

/// fn(std::integral_constant<int, T>) for the trellis type `ggml_type`
template <class F> inline void tq_with_type(int ggml_type, F fn) {
    switch (ggml_type) {
        case TQ_ID_TQ2_T: fn(std::integral_constant<int, TQ_ID_TQ2_T>{}); break;
        case TQ_ID_TQK6: fn(std::integral_constant<int, TQ_ID_TQK6>{}); break;
        case TQ_ID_TQK7: fn(std::integral_constant<int, TQ_ID_TQK7>{}); break;
        case TQ_ID_TQP5: fn(std::integral_constant<int, TQ_ID_TQP5>{}); break;
        case TQ_ID_TQP6: fn(std::integral_constant<int, TQ_ID_TQP6>{}); break;
        default: fn(std::integral_constant<int, TQ_ID_TQP7>{}); break;   // (the callers take no other: tq_supported)
    }
}

}   // namespace
}   // namespace lamina::kernels::cpu::tq_detail
