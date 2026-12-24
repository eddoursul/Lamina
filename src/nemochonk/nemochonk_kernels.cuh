// src/nemochonk/nemochonk_kernels.cuh - NemoChonk's own kernels, in fast math
// as ggml-cuda: the hyper-connections' reads and writes of the residual streams, the norms, the gated DeltaProduct's
// conv and its recurrence, the attention's cells, the indexer's scores and their top-k, multi-query attention over a
// row's cells, the MLPs' clamped relu^2.  llama.cpp's src/models/nemochonk.cpp is the reference.
#pragma once

#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/fa_q8.cuh"
#include "lamina/kernels/order_key.cuh"
#include "lamina/kernels/q8_rows.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/warp.cuh"
#include "lamina/nemochonk/geometry.hpp"
#include "lamina/nemochonk/kernel_sizes.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace nck {

using namespace lamina::nemochonk::sizes;
using lamina::kernels::canonical_order_key;
using lamina::kernels::h2;
using lamina::kernels::ldsm4;
using lamina::kernels::mma16816;
using lamina::kernels::relu2_soft;
using lamina::kernels::sigmoid_fast;
using lamina::kernels::silu_fast;
using lamina::kernels::warp_max;
using lamina::kernels::warp_sum;
namespace fa_q8 = lamina::kernels::fa_q8;
namespace q8_rows = lamina::kernels::q8_rows;

constexpr int kThreads = 256;
constexpr unsigned kFull = 0xffffffffu;

inline unsigned blocks(int64_t n, int threads = kThreads) { return (unsigned) ((n + threads - 1) / threads); }

/// The sum of v over a block of up to 1024 threads (a multiple of 32), every thread's; `sh` 32 floats
__device__ __forceinline__ float block_sum(float v, float* sh) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();   // (sh's last reads done)
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    return warp_sum(lane < nw ? sh[lane] : 0.f);
}

// ------------------------------------------------------------------------------------------- the residual streams
// The streams are [rows][kStreams][n] floats.  A layer part reads them (the weights' sum of the streams, RMS-normed
// and scaled by its norm) and writes its output back (each stream the mix of the old ones plus the output's weight
// times the output).

/// A write of a part's output `upd` [rows][n], plus `upd2` where it has a second one, back into the streams (upd null:
/// none)
struct HcWrite {
    const float *mix = nullptr, *w = nullptr, *upd = nullptr, *upd2 = nullptr;
};
/// A read of the streams into `out` [rows][n] (out null: none)
struct HcRead {
    const float *w = nullptr, *norm = nullptr;
    float* out = nullptr;
};

/// The small weights of k_hc's write and reads in registers, loaded once: the streams' stores could alias them
struct HcWeights {
    float mix[kStreams * kStreams], w[kStreams], r0[kStreams], r1[kStreams];
    __device__ __forceinline__ HcWeights(const HcWrite& wr, const HcRead& a, const HcRead& b) {
#pragma unroll
        for (int i = 0; i < kStreams * kStreams; ++i) mix[i] = wr.upd ? wr.mix[i] : 0.f;
#pragma unroll
        for (int i = 0; i < kStreams; ++i) {
            w[i] = wr.upd ? wr.w[i] : 0.f;
            r0[i] = a.out ? a.w[i] : 0.f;
            r1[i] = b.out ? b.w[i] : 0.f;
        }
    }
};

/// Stream i's value after a write: llama.cpp's F32 GEMM of the mix, the output's product added after it
__device__ __forceinline__ float hc_mixed(const HcWeights& hw, int i, float s0, float s1, float s2, float u) {
    const float* m = hw.mix + i * kStreams;
    return __fadd_rn(fmaf(m[2], s2, fmaf(m[1], s1, m[0] * s0)), __fmul_rn(hw.w[i], u));
}
/// A read's sum in llama.cpp's MMVF order: lanes 0, 1, 2 folded as (0 + 2) + 1
__device__ __forceinline__ float hc_sum(const float (&w)[kStreams], float s0, float s1, float s2) {
    return __fadd_rn(__fadd_rn(w[0] * s0, w[2] * s2), w[1] * s1);
}

constexpr int kRowThreads = 1024;   // k_hc's and k_layer_norm's block: a row in few passes, each waits for its loads

/// k_hc's dynamic shared memory: the reads' rows of n floats
inline size_t hc_smem(int n, int reads) { return (size_t) reads * n * sizeof(float); }

/// A row a block: the write first, then up to two reads (r1 only beside r0) of the streams it leaves, held in shared
/// memory until their RMS is known.  The squares are summed as kThreads threads a row would.
__global__ void __launch_bounds__(kRowThreads) k_hc(float* hs, int n, HcWrite wr, HcRead r0, HcRead r1, float eps) {
    extern __shared__ float held[];
    __shared__ float sh[32];
    const size_t t = blockIdx.x;
    const int tid = threadIdx.x;
    float* row = hs + t * kStreams * n;
    const float* u = wr.upd ? wr.upd + t * n : nullptr;
    const float* u2 = wr.upd2 ? wr.upd2 + t * n : nullptr;
    float* o0 = r0.out ? r0.out + t * n : nullptr;
    float* o1 = r1.out ? r1.out + t * n : nullptr;
    const HcWeights hw(wr, r0, r1);
    for (int c = tid; c < n; c += blockDim.x) {
        float s0 = row[c], s1 = row[n + c], s2 = row[2 * n + c];
        if (u) {
            const float uc = u2 ? __fadd_rn(u[c], u2[c]) : u[c];
            const float n0 = hc_mixed(hw, 0, s0, s1, s2, uc), n1 = hc_mixed(hw, 1, s0, s1, s2, uc);
            s2 = hc_mixed(hw, 2, s0, s1, s2, uc);
            s0 = n0;
            s1 = n1;
            row[c] = s0;
            row[n + c] = s1;
            row[2 * n + c] = s2;
        }
        if (o0) held[c] = hc_sum(hw.r0, s0, s1, s2);
        if (o1) held[n + c] = hc_sum(hw.r1, s0, s1, s2);
    }
    if (o0 == nullptr) return;   // (the same for the whole block)
    __syncthreads();
    const auto rms_scale = [&](const float* v) {
        float ss = 0.f;
        if (tid < kThreads)
            for (int c = tid; c < n; c += kThreads) ss += v[c] * v[c];
        return rsqrtf(block_sum(ss, sh) / (float) n + eps);
    };
    const float sc0 = rms_scale(held);
    const float sc1 = o1 ? rms_scale(held + n) : 0.f;
    for (int c = tid; c < n; c += blockDim.x) {
        o0[c] = sc0 * held[c] * r0.norm[c];
        if (o1) o1[c] = sc1 * held[n + c] * r1.norm[c];
    }
}

/// The embedding's rows `x` [rows][n] as every stream of theirs
__global__ void k_streams(const float* x, float* hs, int n, int rows) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) rows * n) return;
    const int64_t t = i / n, c = i % n;
    const float v = x[i];
    float* row = hs + t * kStreams * n;
    row[c] = v;
    row[n + c] = v;
    row[2 * n + c] = v;
}

/// y[t] = rms_norm(x[t]) * w over rows of n (a row a block; y may be x)
__global__ void __launch_bounds__(kThreads) k_rms(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[32];
    const size_t t = blockIdx.x;
    const float* xr = x + t * n;
    float ss = 0.f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) ss += xr[c] * xr[c];
    const float sc = rsqrtf(block_sum(ss, sh) / (float) n + eps);
    for (int c = threadIdx.x; c < n; c += blockDim.x) y[t * n + c] = sc * xr[c] * w[c];
}

/// The mean and variance of a row of n as ggml-cuda's norm_f32 takes them (the sums of x and x^2 in one pass, by
/// kThreads threads at most)
__device__ __forceinline__ float2 mean_inv_std(const float* x, int n, float eps, float* sh) {
    const int threads = min((int) blockDim.x, kThreads);
    float s = 0.f, s2 = 0.f;
    if (threadIdx.x < threads)
        for (int c = threadIdx.x; c < n; c += threads) {
            s += x[c];
            s2 += x[c] * x[c];
        }
    s = block_sum(s, sh);
    s2 = block_sum(s2, sh);
    const float mean = s / (float) n, var = s2 / (float) n - mean * mean;
    return make_float2(mean, rsqrtf(var + eps));
}

/// k_layer_norm's dynamic shared memory: a row of n floats
inline size_t layer_norm_smem(int n) { return (size_t) n * sizeof(float); }

/// k_layer_norm's threads a row: a few rows wait for their loads, a chunk's keep the memory busy
inline int layer_norm_threads(int rows) { return rows <= kMaxT ? kRowThreads : kThreads; }

/// y[t] = layer_norm(x[t]) * w + b over rows of n (a row a block, held in shared memory until its mean is known)
__global__ void __launch_bounds__(kRowThreads) k_layer_norm(const float* x, const float* w, const float* b, float* y,
                                                            int n, float eps) {
    extern __shared__ float held[];
    __shared__ float sh[32];
    const size_t t = blockIdx.x;
    for (int c = threadIdx.x; c < n; c += blockDim.x) held[c] = x[t * n + c];
    __syncthreads();
    const float2 mi = mean_inv_std(held, n, eps, sh);
    for (int c = threadIdx.x; c < n; c += blockDim.x) y[t * n + c] = (held[c] - mi.x) * mi.y * w[c] + b[c];
}

/// x = relu(c tanh(x / c))^2 in place (the MLPs' activation)
__global__ void k_relu2(float* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = relu2_soft(x[i], lamina::nemochonk::kReluClamp);
}

/// y += a, or a + b where there is a b
__global__ void k_add(float* y, const float* a, const float* b, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = y[i] + (b ? __fadd_rn(a[i], b[i]) : a[i]);
}

/// The MTP block's input rows (a block a row): cat[t] = [rms(e[t]) enorm | rms(h(t)) hnorm], h(t) row t of h0 for
/// t < nh, else row t - nh of h1
__global__ void __launch_bounds__(kThreads) k_mtp_in(const float* e, const float* h0, int nh, const float* h1,
                                                     const float* enorm, const float* hnorm, float* cat, int n,
                                                     float eps) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const float* er = e + (size_t) t * n;
    const float* hr = t < nh ? h0 + (size_t) t * n : h1 + (size_t) (t - nh) * n;
    float se = 0.f, sq = 0.f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        se += er[c] * er[c];
        sq += hr[c] * hr[c];
    }
    const float ce = rsqrtf(block_sum(se, sh) / (float) n + eps);
    const float ch = rsqrtf(block_sum(sq, sh) / (float) n + eps);
    float* out = cat + (size_t) t * 2 * n;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        out[c] = ce * er[c] * enorm[c];
        out[n + c] = ch * hr[c] * hnorm[c];
    }
}

// ------------------------------------------------------------------------------------------- the gated DeltaProduct
// Its conv's channels are [q (nq) | the steps' k (nk) | the steps' v (nv)], three products' rows; its conv state the
// kConvTail rows before a forward's first, [kConvTail][channels].
constexpr int kConvTaps = 4;
constexpr int kConvTail = kConvTaps - 1;

struct ConvIn {
    const float *q, *k, *v;
    int nq, nk, nv;
    __device__ __forceinline__ int channels() const { return nq + nk + nv; }
    /// Channel c's value of the forward's first row, and the values from a row to the next
    __device__ __forceinline__ const float* column(int c, int& stride) const {
        stride = c < nq ? nq : c < nq + nk ? nk : nv;
        return c < nq ? q + c : c < nq + nk ? k + (c - nq) : v + (c - nq - nk);
    }
};

constexpr int kSteps = (int) lamina::nemochonk::kHouseholder;
constexpr int kGdpVecs = 1 + kSteps;               // a token's head: q, then the steps' k
constexpr float kQkScale = 0.08838834764831845f;   // 1 / sqrt(kSsmState)
constexpr int kConvRows = 16;                      // k_gdp_conv's rows a block in a prompt chunk
constexpr float kSoftplusLinear = 20.f;            // softplus(x) = x from here (ggml's)

/// y[t][c] = silu(sum_j taps[c][j] x[t - 3 + j][c]), the rows before the first from `state` (ggml_ssm_conv's sum);
/// q's and the k's vectors (the first nq + nk channels, kSsmState each) L2-normed (llama.cpp's build_gdn_l2_norm: an
/// RMS norm of eps / 128, then 1 / sqrt(128)).  A block takes R rows of kSsmState channels, loaded together: grid
/// (blocks(C, kSsmState), ceil(T / R)).
template <int R>
__global__ void __launch_bounds__(kSsmState) k_gdp_conv(ConvIn in, const float* taps, const float* state, float* y,
                                                        float eps, int T) {
    constexpr int kWarps = kSsmState / 32;
    __shared__ float part[kWarps][R];
    const int C = in.channels(), c = blockIdx.x * kSsmState + threadIdx.x, t0 = blockIdx.y * R;
    const bool here = c < C, normed = blockIdx.x * kSsmState < in.nq + in.nk;   // (nq and nk: whole blocks)
    int stride;
    const float* from = in.column(c, stride);
    float x[R + kConvTail], w[kConvTaps] = {}, s[R];
#pragma unroll
    for (int i = 0; i < R + kConvTail; ++i) {
        const int r = t0 - kConvTail + i;
        const float* at = r >= 0 ? from + (size_t) r * stride : state + (size_t) (kConvTail + r) * C + c;
        x[i] = here && r < T ? *at : 0.f;
    }
    if (here)
#pragma unroll
        for (int j = 0; j < kConvTaps; ++j) w[j] = taps[(size_t) c * kConvTaps + j];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kConvTaps; ++j) v += x[i + j] * w[j];
        s[i] = silu_fast(v);
    }
    if (normed) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const float sum = warp_sum(s[i] * s[i]);
            if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5][i] = sum;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < R; ++i) {
            float ss = 0.f;
#pragma unroll
            for (int j = 0; j < kWarps; ++j) ss += part[j][i];
            s[i] *= rsqrtf(ss / (float) kSsmState + eps / (float) kSsmState) * kQkScale;
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i)
        if (here && t0 + i < T) y[(size_t) (t0 + i) * C + c] = s[i];
}

/// The conv state after T rows: the last kConvTail rows of [state; x] (a thread a channel)
__global__ void k_gdp_conv_state(ConvIn in, float* state, int T) {
    const int C = in.channels();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int stride;
    const float* from = in.column(c, stride);
    float v[kConvTail];
#pragma unroll
    for (int i = 0; i < kConvTail; ++i) {
        const int r = T - kConvTail + i;
        v[i] = r >= 0 ? from[(size_t) r * stride] : state[(size_t) (kConvTail + r) * C + c];
    }
#pragma unroll
    for (int i = 0; i < kConvTail; ++i) state[(size_t) i * C + c] = v[i];
}

constexpr int kGdpRowGroups = 16;                         // a state column's rows over a half-warp's lanes
constexpr int kGdpLaneRows = kSsmState / kGdpRowGroups;   // a lane's rows: i * kGdpRowGroups + its lane
constexpr int kGdpCols = 16;                              // k_gdp_scan's columns a block: two a warp
constexpr int kGdpScanThreads = kGdpCols * kGdpRowGroups;
constexpr int kGdpLoads = kGdpVecs * kSsmState / kGdpScanThreads;   // a thread's values of a token's q and k
static_assert(kGdpLoads * kGdpScanThreads == kGdpVecs * kSsmState && kSsmV % kGdpCols == 0, "k_gdp_scan's shape");

/// The sum over a half-warp's 16 lanes, each lane's
__device__ __forceinline__ float half_warp_sum(float v) {
#pragma unroll
    for (int o = kGdpRowGroups / 2; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
    return v;
}

/// The DeltaProduct's per-token inputs beside the conv's output: the decay's projection [T][H], the steps' betas'
/// [T][steps H] ([step][head]), the decay's bias and factor [H]
struct GdpGates {
    const float *alpha, *beta, *dt_b, *a;
    float decay_min;   // < 0: the log decay clamped to [decay_min, 0]
    /// Head h's log decay softplus(x + dt_b) a, x its `alpha`
    __device__ __forceinline__ float log_decay(float x, int h) const {
        x += dt_b[h];
        const float lg = (x > kSoftplusLinear ? x : log1pf(__expf(x))) * a[h];
        return decay_min < 0.f ? fminf(fmaxf(lg, decay_min), 0.f) : lg;
    }
};

/// The recurrence over T tokens of `mixed` (k_gdp_conv's: q and the k normed), kGdpCols columns of a head's state
/// S [kSsmState][kSsmV] a block (grid (H, kSsmV / kGdpCols)): a column's rows over a half-warp (kGdpLaneRows a lane, in
/// registers), its sums by shuffles; a token's q and k staged in shared memory (two buffers: one barrier a token).  Per
/// token, the decay g = exp(softplus(alpha + dt_b) a) and the betas' sigmoids, then each step  kv = S^T k,
/// delta = (v - g kv) beta, S = g S + k delta^T (ggml's order; g at the first step alone); after the last,
/// o = S^T q / sqrt(128) into o [T][H v] (k_gdp_norm gates and norms it; null: none).  S is written back with `keep`
/// (a verify window's rows leave it, its kept ones replayed after).
__global__ void __launch_bounds__(kGdpScanThreads) k_gdp_scan(float* S, const float* mixed, int channels, GdpGates gt,
                                                              int H, float* o, int T, bool keep) {
    __shared__ float vec[2][kGdpVecs][kSsmState];
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, rg = lane & (kGdpRowGroups - 1);
    const int col = blockIdx.y * kGdpCols + (tid >> 5) * 2 + (lane >> 4);
    const int nq = H * kSsmState, nk = kSteps * nq;
    float* Sh = S + (size_t) h * kSsmState * kSsmV + col;
    float s[kGdpLaneRows];
#pragma unroll
    for (int i = 0; i < kGdpLaneRows; ++i) s[i] = Sh[(size_t) (i * kGdpRowGroups + rg) * kSsmV];
    // the next token's q and k loaded while this one runs
    float nx[kGdpLoads];
    auto load = [&](int t) {
        const float* m = mixed + (size_t) t * channels;
#pragma unroll
        for (int j = 0; j < kGdpLoads; ++j) {
            const int i = tid + j * kGdpScanThreads, which = i / kSsmState, d = i % kSsmState;
            nx[j] = m[which == 0 ? (size_t) h * kSsmState + d : nq + (size_t) ((which - 1) * H + h) * kSsmState + d];
        }
    };
    if (T > 0) load(0);
    for (int t = 0; t < T; ++t) {
        const int par = t & 1;
#pragma unroll
        for (int j = 0; j < kGdpLoads; ++j) {
            const int i = tid + j * kGdpScanThreads;
            vec[par][i / kSsmState][i % kSsmState] = nx[j];
        }
        const float* m = mixed + (size_t) t * channels;
        float v[kSteps], b[kSteps];
#pragma unroll
        for (int st = 0; st < kSteps; ++st) {
            v[st] = m[nq + nk + (size_t) (st * H + h) * kSsmV + col];
            b[st] = sigmoid_fast(gt.beta[(size_t) t * kSteps * H + st * H + h]);
        }
        const float g = __expf(gt.log_decay(gt.alpha[(size_t) t * H + h], h));
        if (t + 1 < T) load(t + 1);
        __syncthreads();   // (buffer par written; its reads two tokens ago done before the last barrier)
#pragma unroll
        for (int st = 0; st < kSteps; ++st) {
            const float* k = vec[par][1 + st];
            float kv = 0.f;
#pragma unroll
            for (int i = 0; i < kGdpLaneRows; ++i) kv += s[i] * k[i * kGdpRowGroups + rg];
            kv = half_warp_sum(kv);
            const float gs = st == 0 ? g : 1.f;
            const float delta = (v[st] - gs * kv) * b[st];
#pragma unroll
            for (int i = 0; i < kGdpLaneRows; ++i) s[i] = gs * s[i] + k[i * kGdpRowGroups + rg] * delta;
        }
        if (o == nullptr) continue;
        float ov = 0.f;
#pragma unroll
        for (int i = 0; i < kGdpLaneRows; ++i) ov += s[i] * vec[par][0][i * kGdpRowGroups + rg];
        ov = half_warp_sum(ov);
        if (rg == 0) o[(size_t) t * H * kSsmV + (size_t) h * kSsmV + col] = ov * kQkScale;   // (ggml's 1 / sqrt(128))
    }
    if (!keep) return;
#pragma unroll
    for (int i = 0; i < kGdpLaneRows; ++i) Sh[(size_t) (i * kGdpRowGroups + rg) * kSsmV] = s[i];
}

/// y = rms_norm(o silu(z)) * norm over a head's values, in place over o (grid (H, T), kSsmV threads)
__global__ void __launch_bounds__(kSsmV) k_gdp_norm(float* y, const float* z, const float* norm, float eps, int H) {
    __shared__ float sh[32];
    const int h = blockIdx.x, j = threadIdx.x;
    const size_t at = (size_t) blockIdx.y * H * kSsmV + (size_t) h * kSsmV + j;
    const float yv = y[at] * silu_fast(z[at]);
    const float ss = block_sum(yv * yv, sh);
    y[at] = yv * rsqrtf(ss / (float) kSsmV + eps) * norm[(size_t) h * kSsmV + j];
}

// ------------------------------------------------------------------------------------------- attention
/// An attention layer's cells: K and V [cap][kHeadDim] (F16, or q8_0 rows: lamina/kernels/q8_rows.hpp), the
/// indexer's keys [cap][kIdxDim] in F16
struct Cells {
    __half *k = nullptr, *v = nullptr, *ik = nullptr;
    bool q8 = false;
};
constexpr int kQ8Row = (int) q8_rows::row_bytes(kHeadDim);   // a q8_0 cell's K (V) bytes

/// a q8_0 cell's row
__device__ __forceinline__ uint8_t* q8_row(__half* cells, size_t cell) {
    return reinterpret_cast<uint8_t*>(cells) + cell * kQ8Row;
}
/// Row t's K, V (F16, or q8_0 rows: a warp a block of 32 values) and the indexer's key (layer-normed by w, b) into the
/// cells at position pos0 + t (a row a block of kIdxDim threads)
__global__ void __launch_bounds__(kIdxDim) k_put_cells(const float* k, const float* v, const float* ik,
                                                       const float* ikw, const float* ikb, float eps, Cells c,
                                                       const int32_t* pos0) {
    __shared__ float sh[32];
    const size_t t = blockIdx.x, cell = (size_t) *pos0 + t;
    for (int d = threadIdx.x; d < kHeadDim; d += blockDim.x) {
        if (c.q8) {
            fa_q8::put(q8_row(c.k, cell), kHeadDim, d, k[t * kHeadDim + d]);
            fa_q8::put(q8_row(c.v, cell), kHeadDim, d, v[t * kHeadDim + d]);
            continue;
        }
        c.k[cell * kHeadDim + d] = __float2half_rn(k[t * kHeadDim + d]);
        c.v[cell * kHeadDim + d] = __float2half_rn(v[t * kHeadDim + d]);
    }
    const float* x = ik + t * kIdxDim;
    const float2 mi = mean_inv_std(x, kIdxDim, eps, sh);
    const int d = threadIdx.x;
    c.ik[cell * kIdxDim + d] = __float2half_rn((x[d] - mi.x) * mi.y * ikw[d] + ikb[d]);
}

/// The cells row t sees: [0, pos0 + t]
__device__ __forceinline__ int seen(const int32_t* pos0, int t) { return *pos0 + t + 1; }

constexpr int kScoreCells = 64;   // k_scores' cells a tile
constexpr int kScoreSlots = 16;   // ... and query heads an m-tile
constexpr int kScoreMTiles = 8;   // ... and m-tiles a block, at most: a warp each
constexpr int kNanoHeads = 4;     // Mistral 5 Nano's indexer

/// The rows k_scores' block takes with M m-tiles of rows of H heads
template <int M, int H> constexpr int kScoreRows = M * (kScoreSlots / H);

/// The indexer's scores of rows [r0, r0 + nr) over the cells each sees: sum_h relu(q[t][h] . key[c]) w[t][h] wscale
/// (llama.cpp's lightning indexer, its weights scaled first), row t's in scores[t - r0], the dots on the tensor cores
/// (queries and keys as halves, FP32 sums).  `heads` a row, at most H: 4 or 8, the heads' places in an m-tile.  A block
/// takes kScoreRows<M, H> rows over every gridDim.x-th tile of kScoreCells cells, a warp one of its M m-tiles and
/// M / kScoreMTiles of a tile's cells; the tile after is loaded into registers meanwhile.  One whose rows see no more
/// than `top_k` cells ends (they attend every cell).  Grid (blocks a row, ceil(nr / rows)): its size the context's, not
/// the position's (a graph's launch).  `steps` (null: none): each row's record for lamina::kernels::topk_cells.
template <int M, int H>
__global__ void __launch_bounds__(kThreads) k_scores(const float* q, const float* w, int heads, const __half* keys,
                                                     const int32_t* pos0, int top_k, int r0, int nr, float wscale,
                                                     float* scores, size_t ld, int32_t* steps) {
    static_assert(H == kNanoHeads || H == kIdxHeadsMax, "the heads' sum: two or three exchanges");
    constexpr int kPad = kIdxDim + 8;   // a key's row in shared memory: ldmatrix's eight rows on distinct banks
    constexpr int kPieces = kIdxDim / 8, kPer = kScoreCells * kPieces / kThreads;   // 16-byte pieces a key; a thread's
    constexpr int kTiles = kScoreCells / 8 * M / kScoreMTiles;                      // a warp's n-tiles of 8 cells
    constexpr int kSteps = kIdxDim / 16;                                            // the tensor cores' steps of k
    __shared__ __align__(16) __half ks[kScoreCells * kPad];
    const int first = blockIdx.y * kScoreRows<M, H>, rows = min(kScoreRows<M, H>, nr - first),
              n = seen(pos0, r0 + first + rows - 1);
    if (steps && blockIdx.x == 0 && threadIdx.x < rows) {
        namespace k = lamina::kernels;
        int32_t* rec = steps + (size_t) (first + threadIdx.x) * k::kStepCount;
        const int sees = seen(pos0, r0 + first + threadIdx.x);
        rec[k::kStepPos] = sees - 1;
        rec[k::kStepNKv] = rec[k::kStepNBid] = sees;
        rec[k::kStepWidth] = top_k;
    }
    if (n <= top_k || blockIdx.x * kScoreCells >= n) return;   // (the same for the whole block)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, pair = lane & 3, slot = lane >> 2;
    const int row0 = first + warp % M * (kScoreSlots / H);   // the warp's first row
    // the m-tile's slot s: head s % H of row s / H (none: zeros)
    const auto at = [&](int s) { return (size_t) (r0 + row0 + s / H) * heads + s % H; };
    const auto held = [&](int s) { return row0 + s / H < nr && s % H < heads; };
    const auto halves = [&](int s, int d) {
        if (!held(s)) return 0u;
        const float2 v = *reinterpret_cast<const float2*>(q + at(s) * kIdxDim + d);
        return h2(v.x, v.y);
    };
    const float wa = held(slot) ? w[at(slot)] * wscale : 0.f, wb = held(slot + 8) ? w[at(slot + 8)] * wscale : 0.f;
    unsigned qa[kSteps][4];
#pragma unroll
    for (int k = 0; k < kSteps; ++k) {
        const int d = 16 * k + 2 * pair;
        qa[k][0] = halves(slot, d);
        qa[k][1] = halves(slot + 8, d);
        qa[k][2] = halves(slot, d + 8);
        qa[k][3] = halves(slot + 8, d + 8);
    }
    uint4 next[kPer];
    const auto fetch = [&](int c0) {
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int i = threadIdx.x + kThreads * j, c = c0 + i / kPieces;
            next[j] = c < n ? reinterpret_cast<const uint4*>(keys + (size_t) c * kIdxDim)[i % kPieces]
                            : make_uint4(0, 0, 0, 0);
        }
    };
    // a lane's score of an n-tile: the sum over an m-tile's heads halves the rows, then the cells, at each exchange
    const bool low = lane & 4, odd = lane & 8;
    const int row = row0 + (low ? kScoreSlots / H / 2 : 0) + (H == kNanoHeads ? lane >> 4 : 0);
    const bool stores = row < nr && (H == kNanoHeads || lane < 16);
    const int step = gridDim.x * kScoreCells;
    fetch(blockIdx.x * kScoreCells);
    for (int c0 = blockIdx.x * kScoreCells; c0 < n; c0 += step) {
        __syncthreads();   // (the last tile is read)
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int i = threadIdx.x + kThreads * j;
            *reinterpret_cast<uint4*>(ks + i / kPieces * kPad + i % kPieces * 8) = next[j];
        }
        __syncthreads();
        if (c0 + step < n) fetch(c0 + step);
        if (row0 >= nr) continue;
#pragma unroll 1
        for (int b = warp / M * kTiles; b < (warp / M + 1) * kTiles; ++b) {
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            const __half* key = ks + (b * 8 + (lane & 7)) * kPad + (lane >> 3) * 8;
#pragma unroll
            for (int k = 0; k < kSteps; k += 2) {
                unsigned kb[4];
                ldsm4(kb, key + k * 16);
                mma16816(c, qa[k], kb[0], kb[1]);
                mma16816(c, qa[k + 1], kb[2], kb[3]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) c[j] = fmaxf(c[j], 0.f) * (j < 2 ? wa : wb);
            const float even = (low ? c[2] : c[0]) + __shfl_xor_sync(kFull, low ? c[0] : c[2], 4);
            const float uneven = (low ? c[3] : c[1]) + __shfl_xor_sync(kFull, low ? c[1] : c[3], 4);
            float s = (odd ? uneven : even) + __shfl_xor_sync(kFull, odd ? even : uneven, 8);
            if constexpr (H == kIdxHeadsMax) s += __shfl_xor_sync(kFull, s, 16);
            const int cell = c0 + b * 8 + 2 * pair + odd;
            if (stores && cell < n) scores[(size_t) row * ld + cell] = s;
        }
    }
}

/// k_scores' instance for `nr` rows of `heads` heads, fn(M, H as integral constants): the fewest m-tiles a block that
/// hold a window's rows, whose warps then share a tile's cells, and all of them for a chunk's
template <class Fn> void with_score_tiles(int nr, int heads, Fn fn) {
    const auto tiles = [&](auto places) {
        constexpr int H = decltype(places)::value;
        if (nr <= kScoreRows<1, H>) fn(std::integral_constant<int, 1>{}, places);
        else if (nr <= kScoreRows<2, H>) fn(std::integral_constant<int, 2>{}, places);
        else if (nr <= kScoreRows<4, H>) fn(std::integral_constant<int, 4>{}, places);
        else fn(std::integral_constant<int, kScoreMTiles>{}, places);
    };
    if (heads <= kNanoHeads) tiles(std::integral_constant<int, kNanoHeads>{});
    else tiles(std::integral_constant<int, kIdxHeadsMax>{});
}

constexpr int kSelectThreads = 1024;
constexpr int kRadixBits = 8;
constexpr int kRadix = 1 << kRadixBits;

/// The exclusive prefix of v over the block (kSelectThreads), and the block's total in *total; `sh` 32 ints
__device__ __forceinline__ int block_scan(int v, int* sh, int* total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int y = __shfl_up_sync(kFull, x, d);
        if (lane >= d) x += y;
    }
    __syncthreads();
    if (lane == 31) sh[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int s = sh[lane];
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int y = __shfl_up_sync(kFull, s, d);
            if (lane >= d) s += y;
        }
        sh[lane] = s;
    }
    __syncthreads();
    *total = sh[31];
    return x - v + (warp > 0 ? sh[warp - 1] : 0);
}

__device__ __forceinline__ void emit_picks(const float* row, int n, uint32_t prefix, int left, int* sh, int32_t* out) {
    // Scan counts above and equal to the threshold together. Only the first `left` ties occupy output slots.
    constexpr int per = 4;
    constexpr int tie = 1 << 16;
    static_assert(kSelectThreads * per < tie / 2);
    int above = 0, equal = 0;
    for (int c0 = 0; c0 < n; c0 += kSelectThreads * per) {
        const int c = c0 + threadIdx.x * per;
        int flags[per] = {}, count = 0;
#pragma unroll
        for (int i = 0; i < per; ++i) {
            if (c + i >= n) continue;
            const uint32_t key = canonical_order_key(row[c + i]);
            flags[i] = key > prefix ? 1 : key == prefix ? tie : 0;
            count += flags[i];
        }
        int total = 0;
        const int before = block_scan(count, sh, &total);
        int rank = equal + before / tie;
        int at = above + before % tie + min(rank, left);
#pragma unroll
        for (int i = 0; i < per; ++i) {
            if (flags[i] == 1 || (flags[i] == tie && rank < left)) out[at++] = c + i;
            rank += flags[i] == tie;
        }
        above += total % tie;
        equal += total / tie;
    }
}

/// A chunk's selection: row t's top `k` scores among the cells it sees (rows that see no more: skipped), their cells in
/// ascending order into sel[t][0..k): a radix select of the k-th largest score's bits, then the cells above it and, of
/// those equal to it, the first ones.  A row a block.
__global__ void __launch_bounds__(kSelectThreads) k_select(const float* scores, size_t ld, const int32_t* pos0, int k,
                                                           int r0, int32_t* sel) {
    __shared__ int hist[kRadix];
    __shared__ int sh[32];
    __shared__ uint32_t s_prefix;
    __shared__ int s_left;
    const int t = r0 + blockIdx.x, n = seen(pos0, t);
    if (n <= k) return;
    const float* row = scores + (size_t) blockIdx.x * ld;
    uint32_t prefix = 0, mask = 0;
    int left = k;   // the picks still to make among the keys of `prefix`
    for (int shift = 32 - kRadixBits; shift >= 0; shift -= kRadixBits) {
        for (int i = threadIdx.x; i < kRadix; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int c = threadIdx.x; c < n; c += blockDim.x) {
            const uint32_t key = canonical_order_key(row[c]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & (kRadix - 1)], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {   // the digit holding the left-th largest, from the top
            int d = kRadix - 1;
            while (hist[d] < left) left -= hist[d--];
            s_prefix = prefix | ((uint32_t) d << shift);
            s_left = left;
        }
        __syncthreads();
        prefix = s_prefix;
        left = s_left;
        mask |= (uint32_t) (kRadix - 1) << shift;
    }
    emit_picks(row, n, prefix, left, sh, sel + (size_t) t * k);
}

}   // namespace nck
