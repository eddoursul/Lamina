// src/kernels/cpu/tq_cpu.cpp - see include/lamina/kernels/cpu/tq_cpu.hpp: the state tables, the scalar reference
// kernel, the activation scales and the run-time ISA choice.  Compiled for the baseline x86-64, so everything here runs
// on any CPU; the AVX2 and AVX-512 kernels are in their own translation units (x86-64 only: arm64 runs the scalar
// kernel).
#include "lamina/kernels/cpu/tq_cpu.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/platform/cpu_arch.hpp"

#include "swiglu.hpp"
#include "tq_states.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace lamina::kernels::cpu {

static_assert(kTqMaxWidth == lamina::core::kCompiledGeometry.n_embd, "the trellis rows' bound is Flash-Next's width");

namespace {

using tq_detail::TqAct;

/// The codebook point of state s's weights 2 * pair and 2 * pair + 1
uint32_t point_of(uint32_t s, int pair) {
    const uint32_t x = s * TQ_HASH;
    return pair == 0 ? x >> 21 : (x >> 10) & 2047u;
}

/// The step's weights that a table's entry holds
template <class Entry> constexpr int kEntryWeights = sizeof(Entry) / sizeof(int16_t);

template <class Entry> void fill_table(Entry* table) {
    for (uint32_t s = 0; s <= TQ_STATE_MASK; ++s) {
        Entry row = 0;
        for (int j = 0; j < kEntryWeights<Entry>; ++j) {
            // fp16 * 2^13 is exact in float; rounded half away from zero, as the fork's ggml-cpu table is
            const float v = tq_detail::tq_half_to_float(tq_lut_f16[2 * point_of(s, j / 2) + j % 2]) * 8192.0f;
            row |= (Entry) (uint16_t) (int16_t) (v < 0.0f ? v - 0.5f : v + 0.5f) << (16 * j);
        }
        table[s] = row;
    }
}

enum class Isa { scalar, avx2, avx512 };

Isa isa() {
    static const Isa v = [] {
        const char* e = std::getenv("LAMINA_TQ_ISA");
        const std::string cap = e != nullptr ? e : "";
        if (cap != "scalar" && cap != "avx2" && cpu_avx512_ok()) return Isa::avx512;
        if (cap != "scalar" && cpu_avx2_ok()) return Isa::avx2;
        return Isa::scalar;
    }();
    return v;
}

template <int T>
void rows_scalar_t(const uint8_t* w, size_t row_bytes, int n, const TqAct* a, int nt, float* const* out, int r0,
                   int r1) {
    const int nb = n / kTqBlock;
    using Words = tq_detail::TqWords<T>;
    using Entry = tq_detail::TqEntry<T>;
    const Entry* tab = tq_detail::tq_state_table<Entry>();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        float acc[kTqMaxTokens][4] = {};
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = x + (size_t) i * sizeof(tq_block<T>);
            const float dx = tq_detail::tq_half_to_float(tq_detail::tq_ld16(blk));
            const Words words(blk + offsetof(tq_block<T>, qs));
            int16_t wv[kTqBlock];
            for (int l = 0; l < tq_detail::kTqLanes; ++l) {
                const uint64_t lane = words.lane(l);
                for (int j = 0; j < Words::kLaneSteps; ++j) {
                    const Entry e = tab[Words::state(lane, j)];
                    std::memcpy(wv + tq_detail::kTqLaneWeights * l + kEntryWeights<Entry> * j, &e, sizeof(e));
                }
            }
            for (int t = 0; t < nt; ++t)
                for (int k = 0; k < 4; ++k) {
                    const int8_t* q = (const int8_t*) a[t].blocks + (size_t) (4 * i + k) * kQ8_1Bytes + 4;
                    int32_t s = 0;
                    for (int j = 0; j < 32; ++j) s += (int32_t) wv[32 * k + j] * q[j];
                    acc[t][k] = std::fma((float) s, dx * a[t].d[4 * i + k], acc[t][k]);
                }
        }
        for (int t = 0; t < nt; ++t) out[t][r] = ((acc[t][0] + acc[t][1]) + (acc[t][2] + acc[t][3])) * (1.0f / 8192.0f);
    }
}

// A block's weights, each state read from the stream's bytes as the format describes it (ggml-common-tq.h)
template <int T> void dequant_block(const uint8_t* qs, float d, float* out) {
    using Format = tq_format<T>;
    constexpr int steps = kTqBlock / Format::step_weights, nbytes = Format::stream_bytes;
    for (int t = 0; t < steps; ++t) {
        uint32_t s;
        if constexpr (T == TQ_ID_TQ2_T) {
            s = (uint32_t) qs[(t + steps - 1) % steps] << 8 | qs[t];
        } else {
            const int off = (steps - 1 - t) * Format::bits, b0 = off >> 3;
            s = ((uint32_t) qs[b0] | (uint32_t) qs[(b0 + 1) % nbytes] << 8 | (uint32_t) qs[(b0 + 2) % nbytes] << 16) >>
                (off & 7);
        }
        s &= TQ_STATE_MASK;
        for (int j = 0; j < Format::step_weights; ++j)
            *out++ = d * tq_detail::tq_half_to_float(tq_lut_f16[2 * point_of(s, j / 2) + j % 2]);
    }
}

// A call's activation scales, once for all its rows (the q8_1 rows themselves are read in place)
struct ActSet {
    TqAct act[kTqMaxTokens];
    alignas(64) float d[kTqMaxTokens][kTqMaxWidth / kQ8Values];
};

ActSet& unpack_all(const void* const* act, int n, int nt) {
    thread_local ActSet set;
    for (int t = 0; t < nt; ++t) {
        const uint8_t* p = (const uint8_t*) act[t];
        for (int b = 0; b < n / kQ8Values; ++b)
            set.d[t][b] = tq_detail::tq_half_to_float(tq_detail::tq_ld16(p + (size_t) b * kQ8_1Bytes));
        set.act[t].blocks = p;
        set.act[t].d = set.d[t];
    }
    return set;
}

void rows_on(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const TqAct* a, int nt, float* const* out,
             int r0, int r1) {
    switch (isa()) {
#if LAMINA_X86
        case Isa::avx512: tq_detail::tq_rows_avx512(ggml_type, w, row_bytes, n, a, nt, out, r0, r1); break;
        case Isa::avx2: tq_detail::tq_rows_avx2(ggml_type, w, row_bytes, n, a, nt, out, r0, r1); break;
#endif
        default: tq_detail::tq_rows_scalar(ggml_type, w, row_bytes, n, a, nt, out, r0, r1); break;
    }
}

}   // namespace

namespace tq_detail {

template <class Entry> const Entry* tq_state_table() {
    alignas(64) static Entry table[TQ_STATE_MASK + 1];
    static std::once_flag once;
    std::call_once(once, [] { fill_table(table); });
    return table;
}
template const uint32_t* tq_state_table<uint32_t>();
template const uint64_t* tq_state_table<uint64_t>();

void tq_rows_scalar(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const TqAct* a, int nt, float* const* out,
                    int r0, int r1) {
    tq_with_type(ggml_type, [&](auto t) { rows_scalar_t<t()>(w, row_bytes, n, a, nt, out, r0, r1); });
}

}   // namespace tq_detail

void tq_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
             float* const* out, int r0, int r1) {
    const ActSet& s = unpack_all(act, n, nt);
    rows_on(ggml_type, w, row_bytes, n, s.act, nt, out, r0, r1);
}

void tq_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                float* const* ff, int r0, int r1) {
    const ActSet& s = unpack_all(act, n, nt);
    // a chunk of rows at a time, the gate dots into ff and the up dots beside them on the stack: nothing allocated
    // (the pool's phases run it, which must not throw), each row's bits its own
    constexpr int kChunk = 64;
    float ub[kTqMaxTokens][kChunk];
    float* gp[kTqMaxTokens];
    float* up[kTqMaxTokens];
    for (int c0 = r0; c0 < r1; c0 += kChunk) {
        const int len = std::min(kChunk, r1 - c0);
        for (int t = 0; t < nt; ++t) {
            gp[t] = ff[t] + c0;
            up[t] = ub[t];
        }
        const uint8_t* g = blob + (size_t) c0 * gu_row;
        rows_on(ggml_type, g, gu_row, n, s.act, nt, gp, 0, len);
        rows_on(ggml_type, g + up_off, gu_row, n, s.act, nt, up, 0, len);
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < len; ++r) gp[t][r] = swiglu(gp[t][r], ub[t][r]);
    }
}

void tq_dequant_row(int ggml_type, const uint8_t* row, int n, float* out) {
    if (!tq_supported(ggml_type)) refuse("tq_dequant_row: type %d is not a trellis type", ggml_type);
    tq_detail::tq_with_type(ggml_type, [&](auto type) {
        constexpr int T = type();
        for (int i = 0; i < n / kTqBlock; ++i) {
            const uint8_t* blk = row + (size_t) i * sizeof(tq_block<T>);
            const float d = tq_detail::tq_half_to_float(tq_detail::tq_ld16(blk));
            dequant_block<T>(blk + offsetof(tq_block<T>, qs), d, out + kTqBlock * i);
        }
    });
}

}   // namespace lamina::kernels::cpu
