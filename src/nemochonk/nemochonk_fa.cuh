// src/nemochonk/nemochonk_fa.cuh - NemoChonk's multi-query attention on the tensor cores (flash attention in
// FlashAttention-2's layout, as Gemma 4's: src/gemma4/gemma4_fa.cuh): a block takes one row's kFaRows query heads,
// which share the row's cells, over the cells the indexer picked for it in tiles of kFaBc.  A warp holds a part of the
// dims of its heads' m-tile: the parts' scores are summed through shared memory, each warp's outputs are its dims'. The
// queries' FP16 fragments in registers, the cells through ldmatrix, the online softmax and the probabilities on a
// head's quad (lamina/kernels/fa_frag.cuh); scores, sums and outputs in FP32.  Included by nemochonk_engine.cu.
#pragma once

#include "nemochonk_kernels.cuh"

#include "lamina/kernels/fa_frag.cuh"
#include "lamina/kernels/fa_q8.cuh"
#include "lamina/kernels/fa_tile64.cuh"

namespace nck {

namespace fa64 = lamina::kernels::fa64;
namespace fa_frag = lamina::kernels::fa_frag;

constexpr int kFaRows = 16;                    // heads a block: an m-tile
constexpr int kFaParts = 4;                    // warps a block, each a part of the heads' dims
constexpr int kFaThreads = 32 * kFaParts;      // threads a block
constexpr int kFaDims = kHeadDim / kFaParts;   // a part's dims
constexpr int kFaSteps = kFaDims / 16;         // the scores' k steps a warp takes
constexpr int kFaOut = kFaDims / 8;            // a warp's 8-dim output tiles
constexpr int kFaScoreRow = kFaBc + 4;   // a head's floats in a part's scores: a half-warp's four rows on banks apart

/// k_attn's dynamic shared memory: the tile's cells as halves (q8_0: K's, then V's in their place, the bytes under way
/// in `raw`; FP16: K's and V's apart, under way into their places) and each part's scores
template <bool Q8> struct __align__(16) FaSmem {
    __half cells[Q8 ? 1 : 2][kFaBc * kHeadDim];
    float s[kFaParts][kFaRows * kFaScoreRow];
    uint8_t raw[Q8 ? kFaBc * kHeadDim : 16];
};

/// The cells row t of a forward attends: its picks sel[t][0 .. k) where it sees more than k (sel not null), else those
/// it sees, [0, pos0 + t]
struct RowCells {
    const int32_t* list;
    int n;
    __device__ __forceinline__ RowCells(const int32_t* sel, int k, const int32_t* pos0, int t) : list(nullptr) {
        n = seen(pos0, t);
        if (sel == nullptr || n <= k) return;
        list = sel + (size_t) t * k;
        n = k;
    }
    __device__ __forceinline__ size_t operator[](int i) const { return (size_t) (list ? list[i] : i); }
};

/// Row t's heads (multi-query: one K and V head) over its cells (RowCells): block x takes `per` of them from x per on
/// (none past them: its partials empty), block z the next kFaRows heads.  One block x a row: the output
/// [t][heads][256]; more: each one's partials (its max, its sum of exponentials, its unnormalized output) for
/// k_attn_combine.  Grid (blocks, rows, ceil(heads / kFaRows)), block kFaThreads, dynamic shared sizeof(FaSmem<Q8>).
template <bool Q8>
__global__ void __launch_bounds__(kFaThreads)
k_attn(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
       const int32_t* __restrict__ sel, int k, const int32_t* __restrict__ pos0, int heads, float scale, int per,
       float* __restrict__ out, float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    extern __shared__ __align__(16) unsigned char fa_raw[];
    FaSmem<Q8>& sm = *reinterpret_cast<FaSmem<Q8>*>(fa_raw);
    constexpr int kStageV = Q8 ? 0 : 1;
    const int part = threadIdx.x >> 5, lane = threadIdx.x & 31, tig = lane & 3;
    const int li = lane >> 3, lr = lane & 7;   // ldmatrix: this lane's matrix and row in it
    const int t = blockIdx.y;
    const RowCells cells(sel, k, pos0, t);
    const int c0 = blockIdx.x * per, c1 = min(cells.n, c0 + per);
    // this thread's two heads of the m-tile
    const int rA = lane >> 2, rB = rA + 8, hA = blockIdx.z * kFaRows + rA, hB = hA + 8;
    const bool okA = hA < heads, okB = hB < heads;
    const float* qt = q + (size_t) t * heads * kHeadDim + part * kFaDims;
    unsigned qa[kFaSteps][4];
    fa_frag::load_queries(qa, qt + (size_t) hA * kHeadDim, qt + (size_t) hB * kHeadDim, okA, okB, tig);
    float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;
    float o[kFaOut][4];   // n-tile n: the part's dims 8 n .. + 7, heads hA (0, 1) and hB (2, 3)
#pragma unroll
    for (int n = 0; n < kFaOut; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    // the tile's K or V from cell b on, under way; land() makes q8_0's bytes the stage's halves
    __half2 d[Q8 ? fa_q8::pieces<kHeadDim, kFaBc, kFaThreads>() : 1];
    const auto fetch = [&](const __half* from, int stage, int b) {
        const int n = min(kFaBc, c1 - b);
        if constexpr (Q8) {
            fa_q8::load_rows<kHeadDim, kFaBc, kFaThreads>(
                sm.raw, [&](int c) { return reinterpret_cast<const uint8_t*>(from) + cells[b + c] * kQ8Row; }, n, d);
        } else {
            constexpr int J = kHeadDim / 8;   // a cell's 16-byte pieces
#pragma unroll
            for (int j = 0; j < kFaBc * J / kFaThreads; ++j) {
                const int i = (int) threadIdx.x + kFaThreads * j;
                __half* to = sm.cells[stage] + fa64::kv_at<kHeadDim>(i / J, i % J);
                if (i / J < n) lamina::kernels::cp_async16(to, from + cells[b + i / J] * kHeadDim + i % J * 8);
                else *reinterpret_cast<uint4*>(to) = make_uint4(0, 0, 0, 0);
            }
        }
        lamina::kernels::cp_commit();
    };
    const auto land = [&] {
        lamina::kernels::cp_wait<0>();
        if constexpr (Q8) fa_q8::store<kHeadDim, kFaBc, kFaThreads>(sm.cells[0], sm.raw, d);
    };
    if (c0 < c1) {
        fetch(kc, 0, c0);
        land();
        fetch(vc, kStageV, c0);
    }
    for (int b = c0; b < c1; b += kFaBc) {
        __syncthreads();      // the tile's K in place
        float s[2][4] = {};   // n-tile n: cells b + 8 n .. + 7
#pragma unroll
        for (int i = 0; i < kFaSteps; ++i) {
            unsigned f[4];
            lamina::kernels::ldsm4(
                f, sm.cells[0] + fa64::kv_at<kHeadDim>(((li >> 1) << 3) + lr, part * (kFaDims / 8) + 2 * i + (li & 1)));
            lamina::kernels::mma16816(s[0], qa[i], f[0], f[1]);
            lamina::kernels::mma16816(s[1], qa[i], f[2], f[3]);
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            float* to = sm.s[part] + 8 * n + 2 * tig;
            *reinterpret_cast<float2*>(to + rA * kFaScoreRow) = make_float2(s[n][0], s[n][1]);
            *reinterpret_cast<float2*>(to + rB * kFaScoreRow) = make_float2(s[n][2], s[n][3]);
        }
        if constexpr (Q8) __syncthreads();   // K read: V in its place
        land();
        __syncthreads();   // K read, V and the parts' scores in place
        const bool more = b + kFaBc < c1;
        if (more) fetch(kc, 0, b + kFaBc);
#pragma unroll
        for (int n = 0; n < 2; ++n) {   // the parts' scores, summed in one order on each
            float2 a = make_float2(0.f, 0.f), e = a;
#pragma unroll
            for (int p = 0; p < kFaParts; ++p) {
                const float* from = sm.s[p] + 8 * n + 2 * tig;
                const float2 x = *reinterpret_cast<const float2*>(from + rA * kFaScoreRow);
                const float2 y = *reinterpret_cast<const float2*>(from + rB * kFaScoreRow);
                a.x += x.x;
                a.y += x.y;
                e.x += y.x;
                e.y += y.y;
            }
            s[n][0] = a.x;
            s[n][1] = a.y;
            s[n][2] = e.x;
            s[n][3] = e.y;
        }
        const auto held = [&](int c) { return c < c1; };
        unsigned pa[1][4];
        fa_frag::online_softmax(s, b, tig, b + kFaBc > c1, scale * lamina::kernels::kLog2e, held, held, mA, mB, lA, lB,
                                pa, o);
#pragma unroll
        for (int n = 0; n < kFaOut / 2; ++n) {
            unsigned f[4];
            lamina::kernels::ldsm4t(
                f, sm.cells[kStageV] +
                       fa64::kv_at<kHeadDim>(((li & 1) << 3) + lr, part * (kFaDims / 8) + 2 * n + (li >> 1)));
            lamina::kernels::mma16816(o[2 * n], pa[0], f[0], f[1]);
            lamina::kernels::mma16816(o[2 * n + 1], pa[0], f[2], f[3]);
        }
        __syncthreads();   // V and the scores read
        if (!more) break;
        land();
        fetch(vc, kStageV, b + kFaBc);
    }
    lA = fa_frag::quad_sum(lA);
    lB = fa_frag::quad_sum(lB);
    const bool one = gridDim.x == 1;
    const float iA = one && lA > 0.f ? 1.f / lA : 1.f, iB = one && lB > 0.f ? 1.f / lB : 1.f;
    const size_t first = ((size_t) t * gridDim.x + blockIdx.x) * heads;
    float* to = (one ? out + (size_t) t * heads * kHeadDim : pacc + first * kHeadDim) + part * kFaDims;
#pragma unroll
    for (int n = 0; n < kFaOut; ++n) {
        const int at = 8 * n + 2 * tig;
        if (okA) *reinterpret_cast<float2*>(to + (size_t) hA * kHeadDim + at) = make_float2(o[n][0] * iA, o[n][1] * iA);
        if (okB) *reinterpret_cast<float2*>(to + (size_t) hB * kHeadDim + at) = make_float2(o[n][2] * iB, o[n][3] * iB);
    }
    if (one || part > 0 || tig > 0) return;
    if (okA) {   // (the maximum in natural units: the scores were in base 2)
        pm[first + hA] = mA / lamina::kernels::kLog2e;
        pl[first + hA] = lA;
    }
    if (okB) {
        pm[first + hB] = mB / lamina::kernels::kLog2e;
        pl[first + hB] = lB;
    }
}

/// k_attn's `parts` partials of row t and head h (a block each, a thread a value) into its output
__global__ void k_attn_combine(const float* pm, const float* pl, const float* pacc, int parts, int heads, float* out) {
    const int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const size_t p0 = (size_t) t * parts * heads + h;
    float mx = -INFINITY;
    for (int p = 0; p < parts; ++p) mx = fmaxf(mx, pm[p0 + (size_t) p * heads]);
    float l = 0.f, a = 0.f;
    for (int p = 0; p < parts; ++p) {
        const size_t i = p0 + (size_t) p * heads;
        if (pl[i] == 0.f) continue;
        const float f = __expf(pm[i] - mx);
        l += pl[i] * f;
        a += pacc[i * kHeadDim + d] * f;
    }
    out[((size_t) t * heads + h) * kHeadDim + d] = l > 0.f ? a / l : 0.f;
}

}   // namespace nck
