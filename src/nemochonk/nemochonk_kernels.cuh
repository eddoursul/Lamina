// src/nemochonk/nemochonk_kernels.cuh - NemoChonk's own kernels (nemochonk_engine.cu alone includes it), in fast math
// as ggml-cuda: the hyper-connections' reads and writes of the residual streams, the norms, the gated DeltaProduct's
// conv and its recurrence, the attention's cells, the indexer's scores and their top-k, multi-query attention over a
// row's cells, the MLPs' clamped relu^2.  llama.cpp's src/models/nemochonk.cpp is the reference.
#pragma once

#include "lamina/kernels/activation.cuh"
#include "lamina/kernels/warp.cuh"
#include "lamina/nemochonk/kernel_sizes.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace nck {

using namespace lamina::nemochonk::sizes;
using lamina::kernels::relu2_soft;
using lamina::kernels::sigmoid_fast;
using lamina::kernels::silu_fast;
using lamina::kernels::warp_max;
using lamina::kernels::warp_sum;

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

/// A write of a part's output `upd` [rows][n] back into the streams (upd null: none)
struct HcWrite {
    const float *mix = nullptr, *w = nullptr, *upd = nullptr;
};
/// A read of the streams into `out` [rows][n] (out null: none)
struct HcRead {
    const float *w = nullptr, *norm = nullptr;
    float* out = nullptr;
};

/// A row a block: the write first, then up to two reads of the streams it leaves.  llama.cpp's orders: a read's sum is
/// the MMVF's (lanes 0, 1, 2 folded as (0 + 2) + 1), the mix's an F32 GEMM's, the output's product added after it.
__global__ void __launch_bounds__(kThreads) k_hc(float* hs, int n, HcWrite wr, HcRead r0, HcRead r1, float eps) {
    __shared__ float sh[32];
    const size_t t = blockIdx.x;
    float* row = hs + t * kStreams * n;
    const float* u = wr.upd ? wr.upd + t * n : nullptr;
    float* o0 = r0.out ? r0.out + t * n : nullptr;
    float* o1 = r1.out ? r1.out + t * n : nullptr;
    float ss0 = 0.f, ss1 = 0.f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        float s0 = row[c], s1 = row[n + c], s2 = row[2 * n + c];
        if (u) {
            const float uc = u[c];
            const float* m = wr.mix;
            const float n0 = __fadd_rn(fmaf(m[2], s2, fmaf(m[1], s1, m[0] * s0)), __fmul_rn(wr.w[0], uc));
            const float n1 = __fadd_rn(fmaf(m[5], s2, fmaf(m[4], s1, m[3] * s0)), __fmul_rn(wr.w[1], uc));
            const float n2 = __fadd_rn(fmaf(m[8], s2, fmaf(m[7], s1, m[6] * s0)), __fmul_rn(wr.w[2], uc));
            s0 = n0;
            s1 = n1;
            s2 = n2;
            row[c] = s0;
            row[n + c] = s1;
            row[2 * n + c] = s2;
        }
        if (o0) {
            const float v = __fadd_rn(__fadd_rn(r0.w[0] * s0, r0.w[2] * s2), r0.w[1] * s1);
            o0[c] = v;
            ss0 += v * v;
        }
        if (o1) {
            const float v = __fadd_rn(__fadd_rn(r1.w[0] * s0, r1.w[2] * s2), r1.w[1] * s1);
            o1[c] = v;
            ss1 += v * v;
        }
    }
    if (o0 == nullptr) return;   // (the same for the whole block)
    const float sc0 = rsqrtf(block_sum(ss0, sh) / (float) n + eps);
    const float sc1 = o1 ? rsqrtf(block_sum(ss1, sh) / (float) n + eps) : 0.f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        o0[c] = sc0 * o0[c] * r0.norm[c];
        if (o1) o1[c] = sc1 * o1[c] * r1.norm[c];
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

/// The mean and variance of a row of n as ggml-cuda's norm_f32 takes them (the sums of x and x^2 in one pass)
__device__ __forceinline__ float2 mean_inv_std(const float* x, int n, float eps, float* sh) {
    float s = 0.f, s2 = 0.f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        s += x[c];
        s2 += x[c] * x[c];
    }
    s = block_sum(s, sh);
    s2 = block_sum(s2, sh);
    const float mean = s / (float) n, var = s2 / (float) n - mean * mean;
    return make_float2(mean, rsqrtf(var + eps));
}

/// y[t] = layer_norm(x[t]) * w + b over rows of n (a row a block)
__global__ void __launch_bounds__(kThreads) k_layer_norm(const float* x, const float* w, const float* b, float* y,
                                                         int n, float eps) {
    __shared__ float sh[32];
    const size_t t = blockIdx.x;
    const float* xr = x + t * n;
    const float2 mi = mean_inv_std(xr, n, eps, sh);
    for (int c = threadIdx.x; c < n; c += blockDim.x) y[t * n + c] = (xr[c] - mi.x) * mi.y * w[c] + b[c];
}

/// x = relu(c tanh(x / c))^2 in place (the MLPs' activation)
__global__ void k_relu2(float* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = relu2_soft(x[i], lamina::nemochonk::kReluClamp);
}

/// y += a
__global__ void k_add(float* y, const float* a, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = y[i] + a[i];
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
    __device__ __forceinline__ float at(int t, int c) const {
        if (c < nq) return q[(size_t) t * nq + c];
        c -= nq;
        if (c < nk) return k[(size_t) t * nk + c];
        return v[(size_t) t * nv + (c - nk)];
    }
};

/// y[t][c] = silu(sum_j taps[c][j] x[t - 3 + j][c]), the rows before the first from `state` (ggml_ssm_conv's sum)
__global__ void k_gdp_conv(ConvIn in, const float* taps, const float* state, float* y, int T) {
    const int C = in.channels();
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < kConvTaps; ++j) {
        const int r = t - kConvTail + j;
        const float x = r >= 0 ? in.at(r, c) : state[(size_t) (kConvTail + r) * C + c];
        s += x * taps[(size_t) c * kConvTaps + j];
    }
    y[(size_t) t * C + c] = silu_fast(s);
}

/// The conv state after T rows: the last kConvTail rows of [state; x] (a thread a channel)
__global__ void k_gdp_conv_state(ConvIn in, float* state, int T) {
    const int C = in.channels();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[kConvTail];
#pragma unroll
    for (int i = 0; i < kConvTail; ++i) {
        const int r = T - kConvTail + i;
        v[i] = r >= 0 ? in.at(r, c) : state[(size_t) (kConvTail + r) * C + c];
    }
#pragma unroll
    for (int i = 0; i < kConvTail; ++i) state[(size_t) i * C + c] = v[i];
}

/// The DeltaProduct's per-token inputs: the conv's output [T][channels] (q, the steps' k, their v), the decay's
/// projection [T][H], the steps' betas' [T][steps H] ([step][head]), the output gate's [T][H v]
struct GdpIn {
    const float* mixed;
    int channels;
    const float *alpha, *beta, *z;
    const float *dt_b, *a, *norm;   // the decay's bias and factor [H], the output norm [H v]
    float decay_min;                // < 0: the log decay clamped to [decay_min, 0]
};

constexpr int kGdpThreads = 256;   // k_gdp's block: kSsmV columns x kGdpGroups groups of the state's rows
constexpr int kGdpGroups = kGdpThreads / kSsmV;
constexpr int kGdpRows = kSsmState / kGdpGroups;   // a thread's rows of the state
constexpr int kSteps = (int) lamina::nemochonk::kHouseholder;

/// A head a block over T tokens, its state S [kSsmState][kSsmV] in registers: per token, q and each step's k L2-normed
/// (llama.cpp's build_gdn_l2_norm: an RMS norm of eps / 128, then 1 / sqrt(128)); the decay g = softplus(alpha +
/// dt_b) a at the first step alone; each step  kv = S^T k, delta = (v - g kv) beta, S = g S + k delta^T  (ggml's
/// order); after the last, o = S^T q / sqrt(128), y = rms_norm(o silu(z)) * norm over the head's values.
__global__ void __launch_bounds__(kGdpThreads) k_gdp(float* S, GdpIn in, int H, float eps, float* y, int T) {
    __shared__ float vec[1 + kSteps][kSsmState];   // q, then the steps' k
    __shared__ float vv[kSteps][kSsmV];
    __shared__ float red[kGdpGroups][kSsmV];
    __shared__ float scal[1 + kSteps];   // q's and the k's L2 scales
    __shared__ float gb[1 + kSteps];     // the decay, then the betas
    __shared__ float sh[32];
    const int h = blockIdx.x, tid = threadIdx.x, j = tid % kSsmV, grp = tid / kSsmV;
    const int nq = H * kSsmState, nk = kSteps * nq;
    float* Sh = S + (size_t) h * kSsmState * kSsmV;
    float s[kGdpRows];
#pragma unroll
    for (int i = 0; i < kGdpRows; ++i) s[i] = Sh[(size_t) (grp * kGdpRows + i) * kSsmV + j];
    constexpr float kQkScale = 0.08838834764831845f;   // 1 / sqrt(kSsmState)
    for (int t = 0; t < T; ++t) {
        const float* m = in.mixed + (size_t) t * in.channels;
        for (int i = tid; i < (1 + kSteps) * kSsmState; i += kGdpThreads) {
            const int which = i / kSsmState, d = i % kSsmState;
            vec[which][d] =
                which == 0 ? m[(size_t) h * kSsmState + d] : m[nq + (size_t) ((which - 1) * H + h) * kSsmState + d];
        }
        for (int i = tid; i < kSteps * kSsmV; i += kGdpThreads) {
            const int st = i / kSsmV, d = i % kSsmV;
            vv[st][d] = m[nq + nk + (size_t) (st * H + h) * kSsmV + d];
        }
        if (tid == 0) {
            const float x = in.alpha[(size_t) t * H + h] + in.dt_b[h];
            float g = (x > 20.f ? x : log1pf(__expf(x))) * in.a[h];
            if (in.decay_min < 0.f) g = fminf(fmaxf(g, in.decay_min), 0.f);
            gb[0] = __expf(g);
        }
        if (tid > 0 && tid <= kSteps) gb[tid] = sigmoid_fast(in.beta[(size_t) t * kSteps * H + (tid - 1) * H + h]);
        __syncthreads();
        {   // the L2 scales: a warp a vector
            const int w = tid >> 5, lane = tid & 31;
            if (w < 1 + kSteps) {
                float ss = 0.f;
                for (int d = lane; d < kSsmState; d += 32) ss += vec[w][d] * vec[w][d];
                ss = warp_sum(ss);
                if (lane == 0)
                    scal[w] = rsqrtf(ss / (float) kSsmState + lamina::nemochonk::kL2Eps / (float) kSsmState) * kQkScale;
            }
        }
        __syncthreads();
        for (int st = 0; st < kSteps; ++st) {
            const float* k = vec[1 + st];
            const float ks = scal[1 + st];
            float kv = 0.f;
#pragma unroll
            for (int i = 0; i < kGdpRows; ++i) kv += s[i] * (k[grp * kGdpRows + i] * ks);
            red[grp][j] = kv;
            __syncthreads();
            kv = red[0][j];
#pragma unroll
            for (int g2 = 1; g2 < kGdpGroups; ++g2) kv += red[g2][j];
            const float g = st == 0 ? gb[0] : 1.f;
            const float delta = (vv[st][j] - g * kv) * gb[1 + st];
#pragma unroll
            for (int i = 0; i < kGdpRows; ++i) s[i] = g * s[i] + (k[grp * kGdpRows + i] * ks) * delta;
            __syncthreads();   // (red read before the next step writes it)
        }
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < kGdpRows; ++i) o += s[i] * (vec[0][grp * kGdpRows + i] * scal[0]);
        red[grp][j] = o;
        __syncthreads();
        o = red[0][j];
#pragma unroll
        for (int g2 = 1; g2 < kGdpGroups; ++g2) o += red[g2][j];
        o *= kQkScale;   // (ggml's 1 / sqrt of the padded values, 128)
        const size_t at = (size_t) t * H * kSsmV + (size_t) h * kSsmV + j;
        const float yv = o * silu_fast(in.z[at]);
        const float ss = block_sum(grp == 0 ? yv * yv : 0.f, sh);
        if (grp == 0) y[at] = yv * rsqrtf(ss / (float) kSsmV + eps) * in.norm[(size_t) h * kSsmV + j];
        __syncthreads();   // (vec, vv and red free for the next token)
    }
#pragma unroll
    for (int i = 0; i < kGdpRows; ++i) Sh[(size_t) (grp * kGdpRows + i) * kSsmV + j] = s[i];
}

// ------------------------------------------------------------------------------------------- attention
/// An attention layer's cells: K and V [cap][kHeadDim], the indexer's keys [cap][kIdxDim], all F16
struct Cells {
    __half *k = nullptr, *v = nullptr, *ik = nullptr;
};

/// Row t's K, V and the indexer's key (layer-normed by w, b) into the cells at position pos0 + t (a row a block of
/// kIdxDim threads)
__global__ void __launch_bounds__(kIdxDim) k_put_cells(const float* k, const float* v, const float* ik,
                                                       const float* ikw, const float* ikb, float eps, Cells c,
                                                       const int32_t* pos0) {
    __shared__ float sh[32];
    const size_t t = blockIdx.x, cell = (size_t) *pos0 + t;
    for (int d = threadIdx.x; d < kHeadDim; d += blockDim.x) {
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

constexpr int kScoreCells = 256;   // k_scores' cells a block (a thread each)

/// The indexer's scores of row t over the cells it sees: sum_h relu(q[t][h] . key[c]) w[t][h] wscale (llama.cpp's
/// lightning indexer, its weights scaled first); rows that see no more than `top_k` cells skipped (they attend every
/// cell).  Grid (blocks a row, each taking every gridDim.x-th tile of 256 cells; rows from r0): its size the
/// context's, not the position's (a graph's launch).
__global__ void __launch_bounds__(kScoreCells) k_scores(const float* q, const float* w, int heads, const __half* keys,
                                                        const int32_t* pos0, int top_k, int r0, float wscale,
                                                        float* scores, size_t ld) {
    __shared__ float qs[kIdxHeadsMax][kIdxDim];
    __shared__ float ws[kIdxHeadsMax];
    const int t = r0 + blockIdx.y, n = seen(pos0, t);
    if (n <= top_k || blockIdx.x * kScoreCells >= n) return;   // (the same for the whole block)
    for (int i = threadIdx.x; i < heads * kIdxDim; i += blockDim.x)
        qs[i / kIdxDim][i % kIdxDim] = q[(size_t) t * heads * kIdxDim + i];
    if (threadIdx.x < heads) ws[threadIdx.x] = w[(size_t) t * heads + threadIdx.x] * wscale;
    __syncthreads();
    for (int c = blockIdx.x * kScoreCells + threadIdx.x; c < n; c += gridDim.x * kScoreCells) {
        const __half2* kr = reinterpret_cast<const __half2*>(keys + (size_t) c * kIdxDim);
        float acc[kIdxHeadsMax] = {};
        for (int d2 = 0; d2 < kIdxDim / 2; ++d2) {
            const float2 kv = __half22float2(kr[d2]);
#pragma unroll
            for (int h = 0; h < kIdxHeadsMax; ++h)
                if (h < heads) acc[h] += qs[h][2 * d2] * kv.x + qs[h][2 * d2 + 1] * kv.y;
        }
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < kIdxHeadsMax; ++h)
            if (h < heads) s += fmaxf(acc[h], 0.f) * ws[h];
        scores[(size_t) blockIdx.y * ld + c] = s;
    }
}

/// A float's bits in an order that sorts as the floats do
__device__ __forceinline__ uint32_t order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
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

/// Row t's top `k` scores among the cells it sees (rows that see no more: skipped), their cells in ascending order into
/// sel[t][0..k): a radix select of the k-th largest score's bits, then the cells above it and, of those equal to it,
/// the first ones.  A row a block.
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
            const uint32_t key = order_key(row[c]);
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
    // prefix: the k-th largest key; `left` of the keys equal to it are taken, the first ones
    int base = 0, eq_base = 0;
    int32_t* out = sel + (size_t) t * k;
    for (int c0 = 0; c0 < n; c0 += blockDim.x) {
        const int c = c0 + threadIdx.x;
        const uint32_t key = c < n ? order_key(row[c]) : 0;
        const bool above = c < n && key > prefix, eq = c < n && key == prefix;
        int eq_total = 0;
        const int eq_rank = eq_base + block_scan(eq ? 1 : 0, sh, &eq_total);
        const bool take = above || (eq && eq_rank < left);
        int taken = 0;
        const int at = base + block_scan(take ? 1 : 0, sh, &taken);
        if (take) out[at] = c;
        base += taken;
        eq_base += eq_total;
    }
}

constexpr int kAttnThreads = 256;
constexpr int kAttnWarps = kAttnThreads / 32;
constexpr int kAttnTile = 32;                        // cells a tile: a lane each
constexpr int kHeadsWarp = kHeadsMax / kAttnWarps;   // a warp's heads (w, w + 8, ...)
constexpr int kTileStride = kHeadDim / 2 + 1;        // a tile row's words: rows a bank apart
constexpr int kDimsLane = kHeadDim / 64;             // a lane's value pairs (dims 2l + 64 i)

/// k_attn's dynamic shared memory: q [heads][kHeadDim], the tile's K and V, the tile's probabilities [heads][tile]
inline size_t attn_smem(int heads) {
    return (size_t) heads * kHeadDim * sizeof(float) + 2 * (size_t) kAttnTile * kTileStride * sizeof(uint32_t) +
           (size_t) heads * kAttnTile * sizeof(float);
}

/// Row t's heads (multi-query: one K and V head) over its cells: sel[t]'s k cells where it sees more than k (sel not
/// null), else [0, pos0 + t]; block x takes `per` of them from x per on (none past them: its partials empty).  One
/// block a row: the output [t][heads][256]; more: each one's partials (its max, its sum of exponentials, its
/// unnormalized output) for k_attn_combine.
__global__ void __launch_bounds__(kAttnThreads) k_attn(const float* q, Cells c, const int32_t* sel, int k,
                                                       const int32_t* pos0, int heads, float scale, int per, float* out,
                                                       float* pm, float* pl, float* pacc) {
    extern __shared__ float smem[];
    float* qs = smem;
    uint32_t* ks = reinterpret_cast<uint32_t*>(qs + (size_t) heads * kHeadDim);
    uint32_t* vs = ks + kAttnTile * kTileStride;
    float* ps = reinterpret_cast<float*>(vs + kAttnTile * kTileStride);
    const int t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = seen(pos0, t);
    const bool picked = sel != nullptr && n > k;
    const int total = picked ? k : n, c0 = blockIdx.x * per, c1 = min(total, c0 + per);
    const int32_t* list = picked ? sel + (size_t) t * k : nullptr;
    for (int i = threadIdx.x; i < heads * kHeadDim; i += blockDim.x) qs[i] = q[(size_t) t * heads * kHeadDim + i];
    float m[kHeadsWarp], l[kHeadsWarp], acc[kHeadsWarp][2 * kDimsLane];
#pragma unroll
    for (int i = 0; i < kHeadsWarp; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.f;
#pragma unroll
        for (int d = 0; d < 2 * kDimsLane; ++d) acc[i][d] = 0.f;
    }
    for (int b = c0; b < c1; b += kAttnTile) {
        const int nt = min(kAttnTile, c1 - b);
        __syncthreads();   // (the last tile's reads done; q staged)
        for (int i = threadIdx.x; i < kAttnTile * (kHeadDim / 2); i += blockDim.x) {
            const int r = i / (kHeadDim / 2), w2 = i % (kHeadDim / 2);
            uint32_t kw = 0, vw = 0;
            if (r < nt) {
                const size_t cell = (size_t) (list ? list[b + r] : b + r);
                kw = reinterpret_cast<const uint32_t*>(c.k + cell * kHeadDim)[w2];
                vw = reinterpret_cast<const uint32_t*>(c.v + cell * kHeadDim)[w2];
            }
            ks[r * kTileStride + w2] = kw;
            vs[r * kTileStride + w2] = vw;
        }
        __syncthreads();
        // scores: lane = cell, the warp's heads
#pragma unroll
        for (int i = 0; i < kHeadsWarp; ++i) {
            const int h = warp + kAttnWarps * i;
            if (h >= heads) break;
            float s = -INFINITY;
            if (lane < nt) {
                const float* qh = qs + (size_t) h * kHeadDim;
                const uint32_t* kr = ks + lane * kTileStride;
                float a = 0.f;
                for (int w2 = 0; w2 < kHeadDim / 2; ++w2) {
                    const float2 kv = __half22float2(*reinterpret_cast<const __half2*>(kr + w2));
                    a += qh[2 * w2] * kv.x + qh[2 * w2 + 1] * kv.y;
                }
                s = a * scale;
            }
            const float mt = fmaxf(m[i], warp_max(s));
            const float p = lane < nt ? __expf(s - mt) : 0.f;
            const float corr = __expf(m[i] - mt);
            l[i] = l[i] * corr + warp_sum(p);
            m[i] = mt;
#pragma unroll
            for (int d = 0; d < 2 * kDimsLane; ++d) acc[i][d] *= corr;
            ps[h * kAttnTile + lane] = p;
        }
        __syncwarp();
        // values: lane = its dims, the warp's heads (each value pair read once for them)
        for (int r = 0; r < nt; ++r) {
            float2 vv[kDimsLane];
#pragma unroll
            for (int j = 0; j < kDimsLane; ++j)
                vv[j] = __half22float2(*reinterpret_cast<const __half2*>(vs + r * kTileStride + lane + 32 * j));
#pragma unroll
            for (int i = 0; i < kHeadsWarp; ++i) {
                const int h = warp + kAttnWarps * i;
                if (h >= heads) break;
                const float p = ps[h * kAttnTile + r];
#pragma unroll
                for (int j = 0; j < kDimsLane; ++j) {
                    acc[i][2 * j] += p * vv[j].x;
                    acc[i][2 * j + 1] += p * vv[j].y;
                }
            }
        }
    }
    const bool one = gridDim.x == 1;
#pragma unroll
    for (int i = 0; i < kHeadsWarp; ++i) {
        const int h = warp + kAttnWarps * i;
        if (h >= heads) break;
        const size_t part = ((size_t) t * gridDim.x + blockIdx.x) * heads + h;
        const float inv = one && l[i] > 0.f ? 1.f / l[i] : 1.f;
        float* o = one ? out + ((size_t) t * heads + h) * kHeadDim : pacc + part * kHeadDim;
#pragma unroll
        for (int j = 0; j < kDimsLane; ++j) {
            o[2 * lane + 64 * j] = acc[i][2 * j] * inv;
            o[2 * lane + 64 * j + 1] = acc[i][2 * j + 1] * inv;
        }
        if (!one && lane == 0) {
            pm[part] = m[i];
            pl[part] = l[i];
        }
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
