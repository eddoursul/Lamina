// src/qwen35/q36_attn.cuh - the Qwen3.6 path's prompt attention on the tensor cores (flash attention, causal, the cache
// in FP16 or q8_0 rows): a block takes 64 query rows, its tokens' G query heads of one KV head (row r: token r / G,
// head r % G), and walks the cells its last token sees in tiles of 32, double-buffered through cp.async (q8_0: through
// registers, scaled into FP16 tiles).  A tile's step - the scores, the causal mask and the online softmax, the values -
// is lamina/kernels/fa_tile64.cuh's (warp w: the rows of m-tile w & 3, cells (w >> 2) * 16 .. +16 in the scores, dims
// (w >> 2) * 128 .. +128 in the values; Q's FP16 fragments in registers).  The output, divided by the sum and times
// sigmoid(gate), goes to `out` [T][H][256].
#pragma once

#include "lamina/kernels/fa_tile64.cuh"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

namespace q36a {

using lamina::kernels::cp_commit;
using lamina::kernels::cp_wait;
using lamina::kernels::h2;
namespace fa64 = lamina::kernels::fa64;

constexpr int kHD = 256;   // the head size
using fa64::kBc;
using fa64::kRows;
using FaSmem = fa64::Smem<kHD>;

// The cache in q8_0 rows (a cell's 256 values in int8, then its eight blocks' FP16 scales): a tile's 8-value chunks,
// four a thread (blockDim 256), held in registers from their load until they go to the tile as FP16 (value times scale)
constexpr int kQ8Row = kHD + 16;
struct Q8Stage {
    uint2 v[4];
    __half d[4];
};
__device__ __forceinline__ void q8_load(Q8Stage& s, const uint8_t* src, int n) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = (int) threadIdx.x + 256 * k, c = i >> 5, j = i & 31;
        if (c < n) {
            const uint8_t* row = src + (size_t) c * kQ8Row;
            s.v[k] = *reinterpret_cast<const uint2*>(row + j * 8);
            s.d[k] = reinterpret_cast<const __half*>(row + kHD)[j >> 2];
        } else {
            s.v[k] = make_uint2(0, 0);
            s.d[k] = __float2half(0.f);
        }
    }
}
__device__ __forceinline__ void q8_store(__half* dst, const Q8Stage& s) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = (int) threadIdx.x + 256 * k, c = i >> 5, j = i & 31;
        const int8_t* b = reinterpret_cast<const int8_t*>(&s.v[k]);
        const float d = __half2float(s.d[k]);
        *reinterpret_cast<uint4*>(dst + fa64::kv_at<kHD>(c, j)) =
            make_uint4(h2(b[0] * d, b[1] * d), h2(b[2] * d, b[3] * d), h2(b[4] * d, b[5] * d), h2(b[6] * d, b[7] * d));
    }
}

/// A prompt chunk's attention: T tokens at positions p0 + t, the cache (FP16, [HKV][ctx][256], or q8_0 rows with Q8)
/// holding every cell up to p0 + T - 1, queries q and gates [T][H][256] (FP32).  grid (ceil(T / (64 / G)), HKV), block
/// 256, shared sizeof(FaSmem).  With Q8 the next tile waits in registers through the current one's products.
template <int G, bool Q8>
__global__ void __launch_bounds__(256)
k_fa_prompt(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
            const float* __restrict__ gate, float* __restrict__ out, int T, int H, int ctx, int p0, float scale) {
    constexpr int TT = kRows / G;   // tokens a block
    extern __shared__ __align__(16) unsigned char fa_raw[];
    FaSmem& sm = *reinterpret_cast<FaSmem*>(fa_raw);
    const int w = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31, tig = lane & 3;
    const int mt = w & 3, hf = w >> 2;
    const int kvh = (int) blockIdx.y, t0 = (int) blockIdx.x * TT;
    // this thread's two rows of the m-tile, their tokens and positions (a padding row sees nothing)
    const int rA = mt * 16 + (lane >> 2), rB = rA + 8;
    const int tA = t0 + rA / G, tB = t0 + rB / G;
    const bool okA = rA < TT * G && tA < T, okB = rB < TT * G && tB < T;
    const int posA = okA ? p0 + tA : -1, posB = okB ? p0 + tB : -1;
    const size_t qA = okA ? ((size_t) tA * H + kvh * G + rA % G) * kHD : 0;
    const size_t qB = okB ? ((size_t) tB * H + kvh * G + rB % G) * kHD : 0;
    // the queries as A fragments: a0 (row rA, dims 16k + 2 tig, +1), a1 (row rB), a2 / a3 the same 8 dims on
    unsigned qa[16][4];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int d = 16 * k + 2 * tig;
        const float2 x0 = okA ? *reinterpret_cast<const float2*>(q + qA + d) : make_float2(0.f, 0.f);
        const float2 x1 = okB ? *reinterpret_cast<const float2*>(q + qB + d) : make_float2(0.f, 0.f);
        const float2 x2 = okA ? *reinterpret_cast<const float2*>(q + qA + d + 8) : make_float2(0.f, 0.f);
        const float2 x3 = okB ? *reinterpret_cast<const float2*>(q + qB + d + 8) : make_float2(0.f, 0.f);
        qa[k][0] = h2(x0.x, x0.y);
        qa[k][1] = h2(x1.x, x1.y);
        qa[k][2] = h2(x2.x, x2.y);
        qa[k][3] = h2(x3.x, x3.y);
    }
    const int n_cells = p0 + min(t0 + TT, T);   // the block's last token sees the cells below this
    const int n_tiles = (n_cells + kBc - 1) / kBc;
    const __half* kh = kc + (size_t) kvh * ctx * kHD;
    const __half* vh = vc + (size_t) kvh * ctx * kHD;
    const uint8_t* kq = reinterpret_cast<const uint8_t*>(kc) + (size_t) kvh * ctx * kQ8Row;
    const uint8_t* vq = reinterpret_cast<const uint8_t*>(vc) + (size_t) kvh * ctx * kQ8Row;
    float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;
    float o[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    Q8Stage sk, sv;
    if constexpr (Q8) {
        q8_load(sk, kq, min(kBc, n_cells));
        q8_load(sv, vq, min(kBc, n_cells));
        q8_store(sm.k[0], sk);
        q8_store(sm.v[0], sv);
    } else {
        fa64::load_tile<kHD, kHD>(sm.k[0], kh, min(kBc, n_cells));
        fa64::load_tile<kHD, kHD>(sm.v[0], vh, min(kBc, n_cells));
        cp_commit();
    }
    for (int it = 0; it < n_tiles; ++it) {
        const int st = it & 1, base = it * kBc;
        if constexpr (Q8) {
            if (it + 1 < n_tiles) {
                const int nb = base + kBc;
                q8_load(sk, kq + (size_t) nb * kQ8Row, min(kBc, n_cells - nb));
                q8_load(sv, vq + (size_t) nb * kQ8Row, min(kBc, n_cells - nb));
            }
        } else {
            if (it + 1 < n_tiles) {
                const int nb = base + kBc;
                fa64::load_tile<kHD, kHD>(sm.k[st ^ 1], kh + (size_t) nb * kHD, min(kBc, n_cells - nb));
                fa64::load_tile<kHD, kHD>(sm.v[st ^ 1], vh + (size_t) nb * kHD, min(kBc, n_cells - nb));
            }
            cp_commit();
            cp_wait<1>();
        }
        __syncthreads();
        fa64::step<kHD, 16, 8>(
            sm, st, base, qa, scale, [&](int cell) { return cell <= posA; }, [&](int cell) { return cell <= posB; }, mA,
            mB, lA, lB, o, hf * 16, 8);
        if constexpr (Q8) {   // the next tile, into the stage the last iteration
                              // read (all done since the barrier above)
            if (it + 1 < n_tiles) {
                q8_store(sm.k[st ^ 1], sk);
                q8_store(sm.v[st ^ 1], sv);
            }
        }
        __syncthreads();   // the stage's K, V and probabilities are read before they are written again
    }
    // the output: divided by the sum, times sigmoid(gate)
    const float iA = lA > 0.f ? 1.f / lA : 0.f, iB = lB > 0.f ? 1.f / lB : 0.f;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        const int d = hf * 128 + n * 8 + 2 * tig;
        if (okA) {
            const float2 g = *reinterpret_cast<const float2*>(gate + qA + d);
            *reinterpret_cast<float2*>(out + qA + d) =
                make_float2(o[n][0] * iA / (1.0f + expf(-g.x)), o[n][1] * iA / (1.0f + expf(-g.y)));
        }
        if (okB) {
            const float2 g = *reinterpret_cast<const float2*>(gate + qB + d);
            *reinterpret_cast<float2*>(out + qB + d) =
                make_float2(o[n][2] * iB / (1.0f + expf(-g.x)), o[n][3] * iB / (1.0f + expf(-g.y)));
        }
    }
}

}   // namespace q36a
