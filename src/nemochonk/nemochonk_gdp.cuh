// src/nemochonk/nemochonk_gdp.cuh - the gated DeltaProduct's recurrence over a prompt chunk, kGcTokens tokens at a time
// on the tensor cores (nemochonk_kernels.cuh's k_gdp_scan takes a window's one by one).  A token's kSteps steps are
// rank-1 updates of a head's state S.  For the steps i of a group of tokens, G_i the log decays summed from the group's
// first token to step i's:
//   A[i][j] = b_i exp(G_i - G_j) k_i.k_j (j < i),
//   B_i = b_i (v_i - exp(G_i) S^T k_i),   D = (I + A)^-1 B (the steps' deltas),
//   o_t = exp(G_t) S^T q_t + sum_{j <= t's last step} exp(G_t - G_j) (q_t.k_j) D_j,
//   S = exp(G) S + sum_i exp(G - G_i) k_i D_i^T, G the whole group's.
// The products take halves and sum in FP32, which the state stays in.  Included by nemochonk_engine.cu.
#pragma once

#include "nemochonk_kernels.cuh"

namespace nck {

using lamina::kernels::bar_sync;
using lamina::kernels::ldsm4t;

constexpr int kGcTokens = 8;                    // a group's tokens
constexpr int kGcSteps = kSteps * kGcTokens;    // ... their steps
constexpr int kGcRows = kGcSteps + kGcTokens;   // ... and rows of kSsmState values: the steps' k, then the tokens' q
constexpr int kGcTile = 8;                      // an n-tile's columns, and the steps of a diagonal block of A
constexpr int kGcStepTiles = kGcSteps / kGcTile, kGcRowTiles = kGcRows / kGcTile;
constexpr int kGcCols = 32;       // state columns a block, 16 (an m-tile) a warp of the walk
constexpr int kGcRole = 64;       // the threads of a role: two warps
constexpr int kGcThreads = 256;   // ... and of the four
static_assert(kGcSteps == 24 && kGcRows == 32, "the walk's solve and the dots' two m-tiles are written for these");
static_assert(kGcCols == 32 && kSsmV % kGcCols == 0 && kGcThreads == 4 * kGcRole, "the walk's two warps");

// Shared memory's rows are padded so that ldmatrix's eight rows, and a warp's loads, fall on distinct banks.
constexpr int kGcPad = kSsmState + 8, kGcStepPad = kGcSteps + 8;

/// A group's rows and gates as loaded (rows past the prompt chunk's end: zeros)
struct __align__(16) GcIn {
    float rows[kGcRows][kGcPad];
    float alpha[kGcTokens], beta[kGcSteps];
};
/// The rows' dots with the steps' k, the tokens' G, the steps' b (0 past the end)
struct __align__(16) GcDots {
    float dot[kGcRows][kGcSteps + 1], g[kGcTokens], b[kGcSteps];
};
struct __align__(16) GcSolved {
    __half a[kGcSteps][kGcStepPad];    // -A left of its diagonal blocks, and those blocks' inverses of I + A
    __half p[kGcTokens][kGcStepPad];   // exp(G_t - G_j) q_t.k_j
    float grow[kGcSteps], fade[kGcSteps], b[kGcSteps], all;   // exp(G_i), exp(G - G_i), b_i, exp(G)
};
/// k_gdp_chunk's dynamic shared memory.  Its roles work at once on groups apart, a barrier a period: period p loads
/// group p + 1's rows and group p - 1's values, takes group p's dots, solves group p - 1 and walks group p - 2.
struct __align__(16) GcSmem {
    GcIn in[2];
    __half rows[3][kGcRows][kGcPad];   // the rows as halves: from the dots to the walk
    GcDots dots[2];
    GcSolved solved[2];
    float v[2][kGcSteps][kGcCols + 4];
    float diag[kGcSteps][kGcTile + 1];   // the solve's
};

/// The chunk k_gdp_chunk reads: T tokens of `mixed` (k_gdp_conv's rows of `channels`) and their gates, H heads
struct GcChunk {
    const float* mixed;
    int channels;
    GdpGates gates;
    int H, T;
    __device__ __forceinline__ int groups() const { return (T + kGcTokens - 1) / kGcTokens; }
    __device__ __forceinline__ bool has(int group) const { return group >= 0 && group < groups(); }
    __device__ __forceinline__ int tokens(int group) const { return min(kGcTokens, T - group * kGcTokens); }
    __device__ __forceinline__ const float* row(int t) const { return mixed + (size_t) t * channels; }
};

__device__ __forceinline__ unsigned half_pair(const __half* p) { return *reinterpret_cast<const unsigned*>(p); }

/// 16 bytes on their way from `from` into shared memory, or zeros
__device__ __forceinline__ void gc_put(float* to, const float* from, bool there) {
    if (there) lamina::kernels::cp_async16(to, from);
    else *reinterpret_cast<float4*>(to) = make_float4(0.f, 0.f, 0.f, 0.f);
}

/// Thread `at` of the role: its share of a group's rows and gates of head h
__device__ __forceinline__ void gc_load_rows(const GcChunk& c, int group, int h, GcIn& in, int at) {
    constexpr int kPieces = kSsmState / 4;
    const int t0 = group * kGcTokens, n = c.tokens(group);
#pragma unroll
    for (int j = 0; j < kGcRows * kPieces / kGcRole; ++j) {
        const int i = at + j * kGcRole, r = i / kPieces, d = i % kPieces * 4;
        const bool k = r < kGcSteps;
        const int t = k ? r / kSteps : r - kGcSteps;   // (the steps' k follow the heads' q)
        gc_put(&in.rows[r][d], c.row(t0 + t) + (size_t) ((k ? (1 + r % kSteps) * c.H : 0) + h) * kSsmState + d, t < n);
    }
    if (at < kGcTokens) {
        if (at < n) lamina::kernels::cp_async4(&in.alpha[at], c.gates.alpha + (size_t) (t0 + at) * c.H + h);
    } else if (at < kGcTokens + kGcSteps) {
        const int i = at - kGcTokens;
        if (i / kSteps < n)
            lamina::kernels::cp_async4(&in.beta[i], c.gates.beta + (size_t) (t0 * kSteps + i) * c.H + h);
    }
}

/// ... and of its values, the block's columns from col0 on
__device__ __forceinline__ void gc_load_values(const GcChunk& c, int group, int h, int col0, float (*v)[kGcCols + 4],
                                               int at) {
    constexpr int kPieces = kGcCols / 4;
    const int t0 = group * kGcTokens, n = c.tokens(group);
    const size_t first = (size_t) kGdpVecs * c.H * kSsmState + (size_t) h * kSsmV + col0;
#pragma unroll
    for (int j = 0; j < kGcSteps * kPieces / kGcRole; ++j) {
        const int i = at + j * kGcRole, r = i / kPieces, d = i % kPieces * 4, t = r / kSteps;
        gc_put(&v[r][d], c.row(t0 + t) + first + (size_t) (r % kSteps) * c.H * kSsmV + d, t < n);
    }
}

/// A group of n tokens: its rows as halves and their dots, a warp an m-tile of 16 rows (the first m-tile skips the last
/// steps' tile, all above A's diagonal), then its gates
__device__ __forceinline__ void gc_dots(const GcIn& in, __half (*rows)[kGcPad], GcDots& out, const GdpGates& gates,
                                        int h, int at, int n) {
    const int warp = at >> 5, lane = at & 31, g8 = lane >> 2, pair = lane & 3;
    float acc[kGcStepTiles][4] = {};
#pragma unroll
    for (int k = 0; k < kSsmState / 16; ++k) {
        const int d = 16 * k + 2 * pair;
        const auto halves = [&](int r, int c) {
            const float2 x = *reinterpret_cast<const float2*>(&in.rows[r][c]);
            return h2(x.x, x.y);
        };
        unsigned a[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = warp * 16 + g8 + (i & 1) * 8, c = d + (i >> 1) * 8;
            a[i] = halves(r, c);
            *reinterpret_cast<unsigned*>(&rows[r][c]) = a[i];
        }
#pragma unroll
        for (int nt = 0; nt < kGcStepTiles; ++nt)
            if (nt < 2 || warp == 1)
                mma16816(acc[nt], a, halves(nt * kGcTile + g8, d), halves(nt * kGcTile + g8, d + 8));
    }
#pragma unroll
    for (int nt = 0; nt < kGcStepTiles; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            out.dot[warp * 16 + g8 + 8 * (e >> 1)][nt * kGcTile + 2 * pair + (e & 1)] = acc[nt][e];
    if (warp == 1) {
        if (lane < kGcSteps) out.b[lane] = lane / kSteps < n ? sigmoid_fast(in.beta[lane]) : 0.f;
        return;
    }
    float g = lane < n ? gates.log_decay(in.alpha[lane], h) : 0.f;
#pragma unroll
    for (int d = 1; d < kGcTokens; d <<= 1) {
        const float before = __shfl_up_sync(kFull, g, d);
        if (lane >= d) g += before;
    }
    if (lane < kGcTokens) out.g[lane] = g;
}

/// A group's A, P and scales, then the inverses of I + A's diagonal blocks
__device__ __forceinline__ void gc_solve(const GcDots& in, GcSolved& out, float (*diag)[kGcTile + 1], int at) {
    constexpr int kHalf = kGcSteps / 2;   // a thread's values: half a row, the steps of four tokens
    const int row = at >> 1, side = at & 1, first = side * kHalf;
    const bool steps = row < kGcSteps;   // a row of A, else of P
    const int t = steps ? row / kSteps : row - kGcSteps, end = steps ? row : (t + 1) * kSteps;
    float g[kGcTokens], gt = 0.f, x[kHalf];
#pragma unroll
    for (int i = 0; i < kGcTokens; ++i) {
        g[i] = in.g[i];
        if (i == t) gt = g[i];
    }
    const float b = steps ? in.b[row] : 1.f;
#pragma unroll
    for (int i = 0; i < kHalf; ++i) x[i] = in.dot[row][first + i];
#pragma unroll
    for (int j = 0; j < kGcTokens / 2; ++j) {
        const float gj = side ? g[kGcTokens / 2 + j] : g[j];
        const float e = side * (kGcTokens / 2) + j <= t ? b * __expf(gt - gj) : 0.f;
#pragma unroll
        for (int i = j * kSteps; i < (j + 1) * kSteps; ++i) x[i] = first + i < end ? e * x[i] : 0.f;
    }
    if (steps) {
#pragma unroll
        for (int i = 0; i < kHalf; i += 2) *reinterpret_cast<unsigned*>(&out.a[row][first + i]) = h2(-x[i], -x[i + 1]);
#pragma unroll
        for (int i = 0; i < kHalf; ++i)
            if ((first + i) / kGcTile == row / kGcTile) diag[row][(first + i) % kGcTile] = x[i];
        if (side == 0) {
            out.grow[row] = __expf(gt);
            out.fade[row] = __expf(g[kGcTokens - 1] - gt);
            out.b[row] = b;
        }
        if (at == 0) out.all = __expf(g[kGcTokens - 1]);
    } else {
#pragma unroll
        for (int i = 0; i < kHalf; i += 2) *reinterpret_cast<unsigned*>(&out.p[t][first + i]) = h2(x[i], x[i + 1]);
    }
    bar_sync(1, kGcRole);
    if (at >= kGcSteps) return;
    const int r0 = at / kGcTile * kGcTile, col = at % kGcTile;   // column `col`: y_i = -sum_{j < i} A[i][j] y_j
    float y[kGcTile];
#pragma unroll
    for (int i = 0; i < kGcTile; ++i) y[i] = i == col ? 1.f : 0.f;
#pragma unroll
    for (int j = 0; j < kGcTile - 1; ++j)
#pragma unroll
        for (int i = j + 1; i < kGcTile; ++i) y[i] = fmaf(-diag[r0 + i][j], y[j], y[i]);
#pragma unroll
    for (int i = 0; i < kGcTile; ++i) out.a[r0 + i][at] = __float2half_rn(y[i]);
}

/// A tensor-core A operand, 16 state columns by 16 values of k, from accumulator tiles: k 0-7 from x, 8-15 from y or 0
__device__ __forceinline__ void a_operand(const float (&x)[4], const float (&y)[4], unsigned (&a)[4]) {
    a[0] = h2(x[0], x[1]);
    a[1] = h2(x[2], x[3]);
    a[2] = h2(y[0], y[1]);
    a[3] = h2(y[2], y[3]);
}
__device__ __forceinline__ void a_operand(const float (&x)[4], unsigned (&a)[4]) {
    a[0] = h2(x[0], x[1]);
    a[1] = h2(x[2], x[3]);
    a[2] = a[3] = 0u;
}

/// A walk warp's 16 state columns, S^T [16 x kSsmState], as accumulators: tile nt holds rows 8 nt to 8 nt + 7
using GcState = float[kSsmState / kGcTile][4];

/// One group's outputs from the state before it and its values, and the state after it.  y: the outputs [16 x
/// kGcTokens], unscaled.  An accumulator e of tile nt lies at row 8 nt + 2 (lane & 3) + (e & 1) and column (lane >> 2)
/// + 8 (e >> 1).
__device__ __forceinline__ void gc_walk(GcState& s, const __half (*rows)[kGcPad], const GcSolved& in,
                                        const float (*v)[kGcCols + 4], int lane, int col, float (&y)[4]) {
    const int g8 = lane >> 2, pair = lane & 3, high = (lane >> 3) & 1;
    // S^T [k_i | q_t]: ldmatrix's four tiles are two n-tiles of two halves of k
    float w[kGcRowTiles][4] = {};
#pragma unroll
    for (int k = 0; k < kSsmState / 16; ++k) {
        unsigned a[4], kb[4];
        a_operand(s[2 * k], s[2 * k + 1], a);
#pragma unroll
        for (int nt = 0; nt < kGcRowTiles; nt += 2) {
            ldsm4(kb, &rows[(nt + (lane >> 4)) * kGcTile + (lane & 7)][16 * k + 8 * high]);
            mma16816(w[nt], a, kb[0], kb[1]);
            mma16816(w[nt + 1], a, kb[2], kb[3]);
        }
    }
#pragma unroll
    for (int nt = 0; nt < kGcStepTiles; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int i = nt * kGcTile + 2 * pair + (e & 1);
            w[nt][e] = in.b[i] * (v[i][col + g8 + 8 * (e >> 1)] - in.grow[i] * w[nt][e]);
        }
    // D^T by A's diagonal blocks: the rest of a block's B once the blocks before are solved, times its inverse
    const auto a_row = [&](int nt) { return &in.a[nt * kGcTile + g8][2 * pair]; };
    unsigned a01[4], a2[4];
    float d[kGcStepTiles][4] = {};
    a_operand(w[0], a01);
    mma16816(d[0], a01, half_pair(a_row(0)), 0u);
    a_operand(d[0], a01);
    mma16816(w[1], a01, half_pair(a_row(1)), 0u);
    a_operand(w[1], a01);
    mma16816(d[1], a01, half_pair(a_row(1) + 8), 0u);
    a_operand(d[0], d[1], a01);
    mma16816(w[2], a01, half_pair(a_row(2)), half_pair(a_row(2) + 8));
    a_operand(w[2], a2);
    mma16816(d[2], a2, half_pair(a_row(2) + 16), 0u);
    a_operand(d[2], a2);
#pragma unroll
    for (int e = 0; e < 4; ++e) y[e] = in.grow[kSteps * (2 * pair + (e & 1))] * w[kGcStepTiles][e];
    const __half* p = &in.p[g8][2 * pair];
    mma16816(y, a01, half_pair(p), half_pair(p + 8));
    mma16816(y, a2, half_pair(p + 16), 0u);
#pragma unroll
    for (int nt = 0; nt < kGcStepTiles; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) d[nt][e] *= in.fade[nt * kGcTile + 2 * pair + (e & 1)];
    a_operand(d[0], d[1], a01);
    a_operand(d[2], a2);
    const __half* k = &rows[(lane & 7) + 8 * high][8 * (lane >> 4)];
#pragma unroll
    for (int nt = 0; nt < kSsmState / kGcTile; nt += 2) {
        unsigned kb[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            s[nt][e] *= in.all;
            s[nt + 1][e] *= in.all;
        }
        ldsm4t(kb, k + nt * kGcTile);
        mma16816(s[nt], a01, kb[0], kb[1]);
        mma16816(s[nt + 1], a01, kb[2], kb[3]);
        ldsm4t(kb, k + 16 * kGcPad + nt * kGcTile);   // (the q's rows among them meet a2's zeros)
        mma16816(s[nt], a2, kb[0], kb[1]);
        mma16816(s[nt + 1], a2, kb[2], kb[3]);
    }
}

/// k_gdp_scan over a prompt chunk's T tokens, the state always written: kGcCols columns of a head's state S
/// [kSsmState][kSsmV] a block, o [T][H v].  Grid (H, kSsmV / kGcCols), block kGcThreads, dynamic shared sizeof(GcSmem).
__global__ void __launch_bounds__(kGcThreads, 1) k_gdp_chunk(float* __restrict__ S, const float* __restrict__ mixed,
                                                             int channels, GdpGates gates, int H, float* __restrict__ o,
                                                             int T) {
    extern __shared__ __align__(16) unsigned char gc_raw[];
    GcSmem& sm = *reinterpret_cast<GcSmem*>(gc_raw);
    const GcChunk c{mixed, channels, gates, H, T};
    const int h = blockIdx.x, col0 = blockIdx.y * kGcCols, role = threadIdx.x / kGcRole, at = threadIdx.x % kGcRole;
    const int periods = c.groups() + 2;
    if (role == 0) {
        const int lane = at & 31, pair = lane & 3, col = (at >> 5) * 16;
        const int first = col0 + col + (lane >> 2);   // the lane's lower column in the head
        float* const Sh = S + (size_t) h * kSsmState * kSsmV + first;
        GcState s;
        const auto state = [&](int nt, int e) -> float& {
            return Sh[(size_t) (nt * kGcTile + 2 * pair + (e & 1)) * kSsmV + 8 * (e >> 1)];
        };
#pragma unroll
        for (int nt = 0; nt < kSsmState / kGcTile; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) s[nt][e] = state(nt, e);
        for (int p = 0; p < periods; ++p) {
            __syncthreads();
            const int g = p - 2;
            if (g < 0) continue;
            float y[4];
            gc_walk(s, sm.rows[g % 3], sm.solved[g & 1], sm.v[g & 1], lane, col, y);
            float* const out = o + ((size_t) g * kGcTokens * H + h) * kSsmV + first;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int t = 2 * pair + (e & 1);
                if (t < c.tokens(g)) out[(size_t) t * H * kSsmV + 8 * (e >> 1)] = y[e] * kQkScale;
            }
        }
#pragma unroll
        for (int nt = 0; nt < kSsmState / kGcTile; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) state(nt, e) = s[nt][e];
    } else if (role == 3) {
        gc_load_rows(c, 0, h, sm.in[0], at);
        for (int p = 0; p < periods; ++p) {
            lamina::kernels::cp_commit();
            lamina::kernels::cp_wait<0>();
            __syncthreads();
            if (c.has(p + 1)) gc_load_rows(c, p + 1, h, sm.in[(p + 1) & 1], at);
            if (c.has(p - 1)) gc_load_values(c, p - 1, h, col0, sm.v[(p - 1) & 1], at);
        }
    } else {
        for (int p = 0; p < periods; ++p) {
            __syncthreads();
            if (role == 1 && c.has(p)) gc_dots(sm.in[p & 1], sm.rows[p % 3], sm.dots[p & 1], gates, h, at, c.tokens(p));
            if (role == 2 && c.has(p - 1)) gc_solve(sm.dots[(p - 1) & 1], sm.solved[(p - 1) & 1], sm.diag, at);
        }
    }
}

}   // namespace nck
