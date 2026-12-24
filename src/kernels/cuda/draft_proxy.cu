// src/kernels/cuda/draft_proxy.cu - see include/lamina/kernels/draft_proxy.hpp.
//
// Built with --use_fast_math like native_mmvq.cu and native_bf16.cu, whose products the exact rescoring repeats (the
// same thread-to-block mapping, sums in the same order: bitwise their logits).
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/dp4a.hpp"
#include "lamina/kernels/draft_proxy.hpp"
#include "lamina/kernels/k_scales.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/order_key.cuh"
#include "lamina/kernels/q8_1_finite.hpp"
#include "lamina/kernels/warp.cuh"
#include "mmvf_multi.cuh"
#include "small_dot.cuh"
#include "vecdotq.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace lamina::kernels {
namespace {

constexpr int PER = 4;           // candidates a tile of 32 rows keeps
constexpr float WINDOW = 8.0f;   // rescored: a copy score within this of the best one
constexpr int RS_BLOCKS = 64, RS_T = 256, RS_W = RS_T / kWarpSize;   // the rescoring: a fixed 64-block grid
static_assert(RS_BLOCKS == 2 * kWarpSize);   // the last block folds 2 * kWarpSize = RS_BLOCKS shares

/// A row of K weights: the kernels are templates of it
template <int K_> struct Row {
    static constexpr int K = K_;
    static constexpr int G = K / 32;                 // its 32-weight groups (a q8_1 block each)
    static constexpr int W4 = G / 2;                 // its uint4 of codes, two groups each
    static constexpr int WARPS = K > 4096 ? 8 : 4;   // a scored tile's warps, an equal part of the row each
    static constexpr int W4_WARP = W4 / WARPS;
    static_assert(K % 256 == 0 && W4 % WARPS == 0, "whole Q6_K and Q5_K blocks, the row in its warps' equal parts");
};

/// The widths with kernels: Gemma 4's drafters', Qwen4-35B-A3B's and Qwen3.6's, Flash-Next's, Hy4-flash's,
/// Mistral 5 Nano's, Qwen3.8-27B's
constexpr int kWidths[] = {1024, 2048, 2560, 3072, 5120};
/// f(std::integral_constant<int, K>) for the width n_in; false where it has no kernels
template <int I = 0, class Fn> bool with_width(int n_in, Fn&& f) {
    if constexpr (I == (int) (sizeof kWidths / sizeof kWidths[0])) return false;
    else {
        if (n_in != kWidths[I]) return with_width<I + 1>(n_in, f);
        f(std::integral_constant<int, kWidths[I]>{});
        return true;
    }
}
/// f(std::integral_constant<int, TYPE>) for a row type with kernels; false for another
template <class Fn> bool with_type(int type, Fn&& f) {
    switch (type) {
        case GgmlType::Q6_K: f(std::integral_constant<int, GgmlType::Q6_K>{}); return true;
        case GgmlType::Q5_K: f(std::integral_constant<int, GgmlType::Q5_K>{}); return true;
        case GgmlType::Q8_0: f(std::integral_constant<int, GgmlType::Q8_0>{}); return true;
        case GgmlType::Q4_0: f(std::integral_constant<int, GgmlType::Q4_0>{}); return true;
        case GgmlType::BF16: f(std::integral_constant<int, GgmlType::BF16>{}); return true;
        default: return false;
    }
}

int64_t tiles_of(int64_t n_rows) { return (n_rows + 31) / 32; }

template <int K, int TYPE>
constexpr size_t kRowBytes = TYPE == GgmlType::Q6_K   ? K / 256 * sizeof(block_q6_K)
                             : TYPE == GgmlType::Q5_K ? K / 256 * sizeof(block_q5_K)
                             : TYPE == GgmlType::Q8_0 ? K / 32 * sizeof(block_q8_0)
                             : TYPE == GgmlType::Q4_0 ? K / 32 * sizeof(block_q4_0)
                                                      : K * sizeof(uint16_t);

/// Where the copy's row r lies among the head's (`from`: DraftRows::at)
__device__ __forceinline__ size_t head_row(const int32_t* from, int64_t r) {
    return (size_t) (from != nullptr ? from[r] : r);
}

// ---- the copy: codes [tile][w4][lane] uint4 (two groups: 2 x 64 bits of 2-bit codes), then scales [tile][w4][lane]
// uint32 (the two groups' halves).  A warp's 32 rows read 512 contiguous bytes.

// group g's 32 weights of a Q6_K row, in ggml's dequantize_row_q6_K order
__device__ void group_q6k(const uint8_t* row, int g, float* w) {
    const block_q6_K* b = reinterpret_cast<const block_q6_K*>(row) + g / 8;
    const int j = g % 8, h = j / 4, part = j % 4;
    const uint8_t* ql = b->ql + 64 * h;
    const uint8_t* qh = b->qh + 32 * h;
    const int8_t* sc = b->scales + 8 * h;
    const float d = __half2float(b->d);
    for (int l = 0; l < 32; ++l) {
        const int lo = (part & 1) ? ql[l + 32] : ql[l];
        const int q = ((part & 2) ? (lo >> 4) : (lo & 0xF)) | (((qh[l] >> (2 * part)) & 3) << 4);
        w[l] = d * (float) sc[l / 16 + 2 * part] * (float) (q - 32);
    }
}

// ... and of a Q5_K row, in dequantize_row_q5_K's
__device__ void group_q5k(const uint8_t* row, int g, float* w) {
    const block_q5_K* b = reinterpret_cast<const block_q5_K*>(row) + g / 8;
    const int j = g % 8;
    float d, m;
    scale_min_k4(j, b->scales, d, m);
    const float2 dm = __half22float2(b->dm);
    for (int l = 0; l < 32; ++l) {
        const int lo = b->qs[32 * (j / 2) + l] >> (4 * (j & 1)) & 0xF;
        w[l] = dm.x * d * (float) (lo | ((b->qh[l] >> j & 1) << 4)) - dm.y * m;
    }
}

__device__ void group_q80(const uint8_t* row, int g, float* w) {
    const block_q8_0* b = reinterpret_cast<const block_q8_0*>(row) + g;
    const float d = __half2float(b->d);
    for (int l = 0; l < 32; ++l) w[l] = d * (float) b->qs[l];
}

__device__ void group_q40(const uint8_t* row, int g, float* w) {
    const block_q4_0* b = reinterpret_cast<const block_q4_0*>(row) + g;
    const float d = __half2float(b->d);
    for (int l = 0; l < 32; ++l) w[l] = d * (float) (((b->qs[l % 16] >> (l < 16 ? 0 : 4)) & 0xF) - 8);
}

__device__ void group_bf16(const uint8_t* row, int g, float* w) {
    const uint16_t* b = reinterpret_cast<const uint16_t*>(row) + 32 * g;
    for (int l = 0; l < 32; ++l) w[l] = f32_from_bf16(b[l]);
}

// One thread per (row, group): the group's weights at four levels (-1.5, -0.5, 0.5, 1.5) x a half scale, the scale
// (of six) that leaves the least squared error
template <int K, int TYPE>
__global__ void pack_kernel(const uint8_t* __restrict__ rows, const int32_t* __restrict__ from, int64_t n,
                            uint4* __restrict__ wq, uint16_t* __restrict__ sc) {
    constexpr int G = Row<K>::G, W4 = Row<K>::W4;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * G) return;
    const int64_t row = i / G;
    const int g = (int) (i % G);
    float w[32], amax = 1e-9f;
    const uint8_t* at_row = rows + head_row(from, row) * kRowBytes<K, TYPE>;
    if constexpr (TYPE == GgmlType::Q6_K) group_q6k(at_row, g, w);
    else if constexpr (TYPE == GgmlType::Q5_K) group_q5k(at_row, g, w);
    else if constexpr (TYPE == GgmlType::Q8_0) group_q80(at_row, g, w);
    else if constexpr (TYPE == GgmlType::Q4_0) group_q40(at_row, g, w);
    else group_bf16(at_row, g, w);
    for (int l = 0; l < 32; ++l) amax = fmaxf(amax, fabsf(w[l]));
    float best_s = amax / 1.5f, best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.1f * (float) t);
        const float sh = __half2float(__float2half(s));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const int q = min(3, max(0, (int) floorf(w[l] / sh + 2.0f)));
            const float r = ((float) q - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    const __half hs = __float2half(best_s);
    const float sh = __half2float(hs);
    // word c of the group, byte b, bits 2i: weight 16c + 4i + b (the dot pairs byte b of a code word with int i's
    // byte b: weights 16c + 4i .. + 3 of the q8_1 block)
    uint32_t words[2] = {0u, 0u};
    for (int c = 0; c < 2; ++c)
        for (int ii = 0; ii < 4; ++ii)
            for (int bb = 0; bb < 4; ++bb) {
                const int q = min(3, max(0, (int) floorf(w[c * 16 + 4 * ii + bb] / sh + 2.0f)));
                words[c] |= (uint32_t) q << (8 * bb + 2 * ii);
            }
    const int64_t tile = row >> 5;
    const int lane = (int) (row & 31), w4 = g / 2, h = g & 1;
    const size_t at = ((size_t) tile * W4 + w4) * 32 + lane;
    uint32_t* wd = reinterpret_cast<uint32_t*>(wq + at) + 2 * h;
    wd[0] = words[0];
    wd[1] = words[1];
    sc[at * 2 + h] = __half_as_ushort(hs);
}

// One tile of 32 rows a block, its warps splitting the row, lane = row: the approximate scores; the tile's best PER
// (score, row), its softmax partial (max, sum of exp(score - max)) and its max into `gmax`.
template <int K>
__global__ void __launch_bounds__(Row<K>::WARPS* kWarpSize)
score_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc, const BlockQ8_1* __restrict__ x, int n_rows,
             float2* __restrict__ cand, float2* __restrict__ part, unsigned* __restrict__ gmax) {
    constexpr int G = Row<K>::G, W4 = Row<K>::W4, W4_WARP = Row<K>::W4_WARP, WARPS = Row<K>::WARPS;
    static_assert(G <= WARPS * kWarpSize, "a thread a group's sums");
    __shared__ __align__(16) int xi[G * 8];
    __shared__ float xs[G], xdd[G];
    __shared__ float red[WARPS][kWarpSize];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, tile = blockIdx.x;
    const size_t base = ((size_t) tile * W4 + warp * W4_WARP) * 32 + lane;
    uint4 w[W4_WARP];
    uint32_t s[W4_WARP];
#pragma unroll
    for (int j = 0; j < W4_WARP; ++j) {   // read once: streamed
        w[j] = __ldcs(wq + base + (size_t) j * 32);
        s[j] = __ldcs(sc + base + (size_t) j * 32);
    }
    for (int i = tid; i < G * 8; i += WARPS * kWarpSize) xi[i] = reinterpret_cast<const int*>(x[i / 8].qs)[i % 8];
    if (tid < G) {
        const int* q = reinterpret_cast<const int*>(x[tid].qs);
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum = __dp4a(0x01010101, q[i], sum);
        const float d8 = __low2float(x[tid].ds);
        xdd[tid] = d8;
        xs[tid] = d8 * (float) sum;
    }
    __syncthreads();
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < W4_WARP; ++j) {
        const int w4 = warp * W4_WARP + j;
        const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * w4 + h;
            int P = 0;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t v = ww[2 * h + c];
                const int4 x0 = *reinterpret_cast<const int4*>(&xi[g * 8 + c * 4]);
                P = __dp4a((int) (v & 0x03030303u), x0.x, P);
                P = __dp4a((int) ((v >> 2) & 0x03030303u), x0.y, P);
                P = __dp4a((int) ((v >> 4) & 0x03030303u), x0.z, P);
                P = __dp4a((int) ((v >> 6) & 0x03030303u), x0.w, P);
            }
            const float sg = __half2float(__ushort_as_half((unsigned short) (h ? (s[j] >> 16) : (s[j] & 0xffff))));
            acc += sg * (xdd[g] * (float) P - 1.5f * xs[g]);
        }
    }
    red[warp][lane] = acc;
    __syncthreads();
    if (warp != 0) return;
    const float ninf = __int_as_float(0xff800000);
    const int row = tile * 32 + lane;
    float v = red[0][lane];
#pragma unroll
    for (int i = 1; i < WARPS; ++i) v += red[i][lane];
    if (row >= n_rows) v = ninf;
    float m = v;
    m = warp_max(m);
    float e = v > ninf ? __expf(v - m) : 0.0f;
    e = warp_sum(e);
    if (lane == 0) {
        part[tile] = make_float2(m, e);
        atomicMax(gmax, order_key(m));
    }
    for (int k = 0; k < PER; ++k) {   // the best left, the lowest row on a tie
        float bv = v;
        int bi = lane;
        warp_argmax(bv, bi);
        if (lane == 0) cand[tile * PER + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
        if (lane == bi) v = ninf;
    }
}

// ---- the exact rows: native_mmvq's single-column dots, one warp standing for its row's four warps (lane L for
// threads L, L + 32, L + 64, L + 96), each virtual thread's blocks in its order, the four added in the cross-warp
// order before the same xor tree

// Q6_K (native_q6_k_mmvq_kernel, not small-K: thread t's blocks t / 32 + 4k, lane t % 32 of each); the activations
// as {int, its block's scale} in shared memory
__device__ __forceinline__ float q6_dot(const block_q6_K* __restrict__ b, const int2* __restrict__ x, int kby,
                                        int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = get_int_b2(b->ql, iqs);
    const int vh = get_int_b2(b->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    const float sumf = vec_dot_q6_K_sum(vl, vh, b->scales + scale_offset, [&](int i, int& u, float& d8) {
        const int2 e = x[(kby + bq8_offset + 2 * i) * 8 + iqs % 8];
        u = e.x;
        d8 = __int_as_float(e.y);
    });
    return __half2float(b->d) * sumf;
}

template <int K> __device__ float q6k_row(const block_q6_K* __restrict__ w, const int2* __restrict__ x, int lane) {
    float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int kbx = 0; kbx < K / 256; ++kbx) p[kbx % 4] += q6_dot(w + kbx, x, kbx * 8, lane);
    float t = p[0];
#pragma unroll
    for (int v = 1; v < 4; ++v) t += p[v];
    return warp_sum(t);
}

// Q5_K (native_q5_k_mmvq_kernel: thread t's blocks t / 16 + 8k, ints 2 (t % 16))
template <int K> __device__ float q5k_row(const block_q5_K* __restrict__ w, const BlockQ8_1* __restrict__ x, int lane) {
    const int iqs = 2 * (lane % 16);
    float p[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        float tmp = 0.0f;
        for (int kbx = 2 * v + lane / 16; kbx < K / 256; kbx += 8)
            tmp += vec_dot_q5_K_q8_1(w + kbx, x + kbx * 8, 0, iqs);
        p[v] = tmp;
    }
    float t = p[0];
#pragma unroll
    for (int v = 1; v < 4; ++v) t += p[v];
    return warp_sum(t);
}

// Q8_0 and Q4_0 (native_small_mmvq_kernel, Qi 8 and 4: with H = Qi / 2, thread t's blocks t / H + 128 / H k, ints
// 2 (t % H) and the next)
template <int G, class Block>
__device__ float small_row(const Block* __restrict__ w, const BlockQ8_1* __restrict__ x, int lane) {
    constexpr int H = std::is_same_v<Block, block_q8_0> ? 4 : 2;
    const int kqs = 2 * (lane % H);
    float p[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        float tmp = 0.0f;
        for (int kbx = kWarpSize / H * v + lane / H; kbx < G; kbx += 4 * kWarpSize / H)
            tmp += small_q8_dot(w + kbx, x + kbx, kqs);
        p[v] = tmp;
    }
    float t = p[0];
#pragma unroll
    for (int v = 1; v < 4; ++v) t += p[v];
    return warp_sum(t);
}

// ---- the rescoring: every candidate within WINDOW of the best copy score m (the tiles' atomic max), across the GPU.
// Each block sums its share of the tiles' softmax partials relative to m, and of the rescored rows' swaps (the exact
// term for the copy's), and keeps its best exact row (the lowest on a tie); the last block to finish combines the
// blocks in order: the pick, and its probability 1 / (sum * exp(m - best)).  Fixed shares and orders, so the result
// does not depend on timing.  It leaves `gmax` and `ticket` zero for the next launch.

/// What both rescoring kernels take beside the rows and the activations
struct Rescore {
    int n_tiles;
    const int32_t* ids;    // the rows' tokens (null: themselves)
    const int32_t* from;   // where the rows lie in the head (head_row)
    const float2 *cand, *part;
    float4* blk;
    unsigned *gmax, *ticket;
    int32_t* out_id;
    float* out_prob;
};

/// A share of the softmax and its best exact row
struct Best {
    float sum, v;
    int row;

    __device__ __forceinline__ static Best none(float sum) { return {sum, __int_as_float(0xff800000), 0x7fffffff}; }
    __device__ __forceinline__ void take(float y, int r) {
        if (y > v || (y == v && r < row)) {
            v = y;
            row = r;
        }
    }
    /// The candidate of copy score `c`, its exact one y
    __device__ __forceinline__ void swap(float y, float c, int r, float m) {
        sum += __expf(y - m) - __expf(c - m);
        take(y, r);
    }
};

/// This thread's tiles' partials
__device__ __forceinline__ float partial_share(const Rescore& a, float m) {
    float sum = 0.0f;
    for (int t = blockIdx.x + gridDim.x * threadIdx.x; t < a.n_tiles; t += gridDim.x * RS_T) {
        const float2 p = a.part[t];
        if (p.y > 0.0f) sum += p.y * __expf(p.x - m);
    }
    return sum;
}

/// The block's share (thread 0's) to the others', which the last block folds into the pick
__device__ __forceinline__ void fold_blocks(const Rescore& a, const Best& mine, float m) {
    __shared__ bool last;
    const int tid = threadIdx.x;
    if (tid == 0) {
        a.blk[blockIdx.x] = make_float4(mine.sum, mine.v, __int_as_float(mine.row), 0.0f);
        __threadfence();
        last = atomicAdd(a.ticket, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last || tid >= kWarpSize) return;
    __threadfence();
    const float4 qa = __ldcg(a.blk + tid), qb = __ldcg(a.blk + tid + kWarpSize);
    Best b{qa.x + qb.x, qa.y, __float_as_int(qa.z)};
    b.take(qb.y, __float_as_int(qb.z));
#pragma unroll
    for (int o = kWarpSize / 2; o; o >>= 1) {
        b.sum += __shfl_xor_sync(0xffffffffu, b.sum, o);
        const float ov = __shfl_xor_sync(0xffffffffu, b.v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, b.row, o);
        b.take(ov, oi);
    }
    if (tid == 0) {
        const int row = b.row < 0x7fffffff ? b.row : 0;
        *a.out_id = a.ids != nullptr ? a.ids[row] : row;
        *a.out_prob = 1.0f / fmaxf(b.sum * __expf(m - b.v), 1.0f);   // the pick's own term is 1
        *a.gmax = 0u;
        *a.ticket = 0u;
    }
}

// The block-quantized types: a warp a candidate
template <int K, int TYPE>
__global__ void __launch_bounds__(RS_T) rescore_kernel(const uint8_t* __restrict__ rows,
                                                       const BlockQ8_1* __restrict__ x, Rescore a) {
    constexpr int G = Row<K>::G;
    __shared__ __align__(16) int2 xe[G * 8];
    __shared__ Best share[RS_W];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (TYPE == GgmlType::Q6_K)
        for (int i = tid; i < G * 8; i += RS_T) {
            const BlockQ8_1* b = x + i / 8;
            xe[i] = make_int2(reinterpret_cast<const int*>(b->qs)[i % 8], __float_as_int(__low2float(b->ds)));
        }
    const float m = order_key_float(*a.gmax), lo = m - WINDOW;
    Best mine = Best::none(partial_share(a, m));
    __syncthreads();   // xe
    const int nc = a.n_tiles * PER;
    // the candidates grid-stride: any number, in a fixed order (each read from L2 as it comes: loaded ahead, 12 a warp,
    // they took 1-2 us longer a launch)
#pragma unroll 1
    for (int slot = blockIdx.x * RS_W + warp; slot < nc; slot += gridDim.x * RS_W) {
        const float2 c = a.cand[slot];
        if (!(c.x > __int_as_float(0xff800000) && c.x >= lo)) continue;
        const int row = __float_as_int(c.y);
        const uint8_t* w = rows + head_row(a.from, row) * kRowBytes<K, TYPE>;
        float y;
        if (TYPE == GgmlType::Q6_K) y = q6k_row<K>(reinterpret_cast<const block_q6_K*>(w), xe, lane);
        else if (TYPE == GgmlType::Q5_K) y = q5k_row<K>(reinterpret_cast<const block_q5_K*>(w), x, lane);
        else if (TYPE == GgmlType::Q8_0) y = small_row<G>(reinterpret_cast<const block_q8_0*>(w), x, lane);
        else y = small_row<G>(reinterpret_cast<const block_q4_0*>(w), x, lane);
        if (lane == 0) mine.swap(y, c.x, row, m);
    }
    mine.sum = warp_sum(mine.sum);
    if (lane == 0) share[warp] = mine;
    __syncthreads();
    if (tid == 0)
        for (int i = 1; i < RS_W; ++i) {
            mine.sum += share[i].sum;
            mine.take(share[i].v, share[i].row);
        }
    fold_blocks(a, mine, m);
}

// BF16: the block a candidate, as bf16_gemv_fp32_mmvf_multi's
template <int K> constexpr int kProductBlock = mmvf_block_size(K);
template <int K>
__global__ void __launch_bounds__(RS_T) rescore_bf16_kernel(const uint16_t* __restrict__ rows,
                                                            const float* __restrict__ x, Rescore a) {
    static_assert(kProductBlock<K> == RS_T);
    __shared__ float2 list[RS_T];
    __shared__ int n_list, count[RS_W];
    __shared__ float wsum[RS_W];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float m = order_key_float(*a.gmax), lo = m - WINDOW;
    Best mine = Best::none(0.0f);
    const float share = warp_sum(partial_share(a, m));
    if (lane == 0) wsum[warp] = share;
    __syncthreads();
    if (tid == 0)
        for (int i = 0; i < RS_W; ++i) mine.sum += wsum[i];
    const int nc = a.n_tiles * PER;
    // the block's slots RS_T at a time, those to rescore listed in their order (a warp's by its lanes' flags)
    for (int s0 = blockIdx.x; s0 < nc; s0 += gridDim.x * RS_T) {
        const int slot = s0 + gridDim.x * tid;
        const float2 c = slot < nc ? a.cand[slot] : make_float2(__int_as_float(0xff800000), 0.0f);
        const bool near = c.x > __int_as_float(0xff800000) && c.x >= lo;
        const uint32_t flags = __ballot_sync(0xffffffffu, near);
        if (lane == 0) count[warp] = __popc(flags);
        __syncthreads();
        int at = __popc(flags & ((1u << lane) - 1u));
#pragma unroll
        for (int i = 0; i < RS_W; ++i)
            if (i < warp) at += count[i];
        if (near) list[at] = c;
        if (tid == RS_T - 1) n_list = at + (near ? 1 : 0);
        __syncthreads();
        const int n = n_list;
#pragma unroll 1
        for (int i = 0; i < n; ++i) {
            const float2 e = list[i];
            const int row = __float_as_int(e.y);
            float y[1][1];
            mmvf_multi_rows<RS_T, 1, false, 1>(x, rows + head_row(a.from, row) * K, K, 1, 1, y);
            if (tid == 0) mine.swap(y[0][0], e.x, row, m);
            __syncthreads();
        }
    }
    fold_blocks(a, mine, m);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) cuda_failed("%s: %s", what, cudaGetErrorString(e));
}

/// The copy's codes and the scales after them
struct Copy {
    uint4* codes;
    void* scales;
};
Copy copy_at(void* proxy, int64_t n_rows, int n_in) {
    return {(uint4*) proxy, (char*) proxy + draft_proxy_bytes(n_rows, n_in) / 5 * 4};
}

void check_rows(const char* what, const DraftRows& r) {
    if (!draft_proxy_supported(r.type, r.n_in) || r.n <= 0 || r.n > INT32_MAX)   // the kernels' row ids are ints
        refuse("%s: %lld rows of %d values of type %d", what, (long long) r.n, r.n_in, r.type);
    if (r.data == nullptr) refuse("%s: no rows", what);
}

}   // namespace

bool draft_proxy_supported(int ggml_type, int n_in) noexcept {
    return with_width(n_in, [](auto) {}) && with_type(ggml_type, [](auto) {});
}

size_t draft_proxy_bytes(int64_t n_rows, int n_in) {   // 16 bytes of codes and 4 of scales a 64 weights
    return (size_t) tiles_of(n_rows) * 32 * (size_t) (n_in / 64) * (16 + 4);
}

size_t draft_proxy_scratch_bytes(int64_t n_rows) {
    return ((size_t) tiles_of(n_rows) * (PER + 1) * sizeof(float2) + 15) / 16 * 16 + RS_BLOCKS * sizeof(float4) +
           2 * sizeof(unsigned);
}

void draft_proxy_pack(const DraftRows& rows, void* proxy, void* stream) {
    check_rows("draft_proxy_pack", rows);
    const auto s = (cudaStream_t) stream;
    cudaMemsetAsync(proxy, 0, draft_proxy_bytes(rows.n, rows.n_in), s);
    const Copy c = copy_at(proxy, rows.n, rows.n_in);
    with_width(rows.n_in, [&](auto width) {
        with_type(rows.type, [&](auto type) {
            constexpr int K = decltype(width)::value, TYPE = decltype(type)::value;
            pack_kernel<K, TYPE><<<(unsigned) ((rows.n * Row<K>::G + 127) / 128), 128, 0, s>>>(
                (const uint8_t*) rows.data, rows.at, rows.n, c.codes, (uint16_t*) c.scales);
        });
    });
    check("draft_proxy_pack");
}

void draft_proxy_top1(const DraftRows& rows, const void* proxy, const float* x, const void* x_q8_1, int32_t* out_id,
                      float* out_prob, void* scratch, void* stream) {
    check_rows("draft_proxy_top1", rows);
    if (x_q8_1 == nullptr || (rows.type == GgmlType::BF16 && x == nullptr)) refuse("draft_proxy_top1: no activations");
    const int64_t tiles = tiles_of(rows.n);
    const Copy c = copy_at(const_cast<void*>(proxy), rows.n, rows.n_in);
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) tiles * PER;
    float4* blk = (float4*) ((char*) scratch + ((size_t) tiles * (PER + 1) * sizeof(float2) + 15) / 16 * 16);
    unsigned* gmax = (unsigned*) (blk + RS_BLOCKS);
    const Rescore a{(int) tiles, rows.ids, rows.at, cand, part, blk, gmax, gmax + 1, out_id, out_prob};
    const auto s = (cudaStream_t) stream;
    const auto* xb = (const BlockQ8_1*) x_q8_1;
    with_width(rows.n_in, [&](auto width) {
        constexpr int K = decltype(width)::value;
        score_kernel<K><<<(unsigned) tiles, Row<K>::WARPS * kWarpSize, 0, s>>>(c.codes, (const uint32_t*) c.scales, xb,
                                                                               (int) rows.n, cand, part, gmax);
        with_type(rows.type, [&](auto type) {
            constexpr int TYPE = decltype(type)::value;
            if constexpr (TYPE == GgmlType::BF16)
                rescore_bf16_kernel<K><<<RS_BLOCKS, RS_T, 0, s>>>((const uint16_t*) rows.data, x, a);
            else rescore_kernel<K, TYPE><<<RS_BLOCKS, RS_T, 0, s>>>((const uint8_t*) rows.data, xb, a);
        });
    });
    check("draft_proxy_top1");
}

}   // namespace lamina::kernels
