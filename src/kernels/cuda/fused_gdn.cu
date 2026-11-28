// src/kernels/cuda/fused_gdn.cu - see include/lamina/kernels/fused_gdn.hpp.
#include "lamina/core/geometry.hpp"
#include "lamina/kernels/fused_gdn.hpp"
#include "lamina/kernels/gdn_norm.cuh"
#include "lamina/kernels/warp.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace lamina::kernels {
namespace {

constexpr int S = 128;   // state size (rows = cols = 128)
static_assert(S == lamina::core::kCompiledGeometry.ssm_state_size, "fused_gdn is compiled for core/geometry.hpp");
constexpr int RG = 4;         // row groups
constexpr int RPG = S / RG;   // 32 rows per thread

// The step for T tokens in one launch: a block a V head (128 columns x 4 row groups, state [row][head][col]: a row's
// 128 columns one contiguous load), each thread its column's 32 state rows of its group in registers across the
// tokens.  Token t's q, k and v at q / k / v + t * stride (h_k, h_k and h_v heads of 128), its gate and beta at
// t * h_v + head, its z and y at t * h_v * 128.  y null: no outputs (a commit's replay); write false: the state is not
// written back (a verify window's).  With state_tab, grid y is a group of rows on its own state
// (state_tab[slot_rows[g]]), from row grow0[g] (else g), gcnt[g] of them (else T).  SILU: the output gate SiLU(z)
// (the qwen35 path's models) instead of sigmoid(z) (Flash-Next).
template <bool SILU>
__global__ void __launch_bounds__(S* RG)
gdn_seq_kernel(float* state, const float* q, const float* k, const float* v, int64_t stride, const float* gate,
               const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int T,
               bool write, float* const* state_tab, const int32_t* slot_rows, const int32_t* grow0,
               const int32_t* gcnt) {
    if (state_tab) {
        const int g = blockIdx.y, r = grow0 ? grow0[g] : g;
        state = state_tab[slot_rows[g]];
        if (gcnt) T = gcnt[g];
        q += (size_t) r * stride;
        k += (size_t) r * stride;
        v += (size_t) r * stride;
        gate += (size_t) r * h_v;
        beta += (size_t) r * h_v;
        z += (size_t) r * h_v * S;
        if (y) y += (size_t) r * h_v * S;
    }
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % h_k;
    const int ZV = h_v * S;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < T; ++t) {
        if (tid < S) {
            sk[tid] = k[(size_t) t * stride + qh * S + tid];
            sq[tid] = q[(size_t) t * stride + qh * S + tid];
        }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (v[(size_t) t * stride + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        // RMS over the head's 128 outputs: warps of row group 0 are threads 0..127.
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0 && y != nullptr)
            y[(size_t) t * ZV + head * S + col] = gdn_gated_norm<SILU>(oc, wsum[0] + wsum[1] + wsum[2] + wsum[3], eps,
                                                                       gamma[col], z[(size_t) t * ZV + head * S + col]);
        __syncthreads();   // sk / sq / the reductions are rewritten by the next token
    }
    if (!write) return;
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

__global__ void __launch_bounds__(S) gdn_conv_l2_kernel(float* __restrict__ hist, const float* __restrict__ qkv,
                                                        const float* __restrict__ w, float* __restrict__ h,
                                                        int qk_heads, float eps) {
    __shared__ float part[S / 32];
    const int c = blockIdx.x * S + threadIdx.x;
    const float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2], x = qkv[c];
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    hist[c * 3] = v1;
    hist[c * 3 + 1] = v2;
    hist[c * 3 + 2] = x;
    float y = sum / (1.0f + __expf(-sum));
    if ((int) blockIdx.x < qk_heads) y *= rsqrtf(block128_sum(y * y, part) + eps);
    h[c] = y;
}

__global__ void __launch_bounds__(256) gdn_ab_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                     const uint16_t* __restrict__ wb, const float* __restrict__ dt,
                                                     const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                     float* __restrict__ beta, int n, int h_v) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc = 0.0f;
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
        const float4 xa = *reinterpret_cast<const float4*>(x + j * 8);
        const float4 xb = *reinterpret_cast<const float4*>(x + j * 8 + 4);
        acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc);
        acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, acc);
        acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc);
        acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, acc);
        acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc);
        acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, acc);
        acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc);
        acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, acc);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane != 0) return;
    if (is_beta) {
        beta[r] = 1.0f / (1.0f + __expf(-acc));
    } else {
        const float v = acc + dt[r];
        const float sp = v > 20.0f ? v : log1pf(__expf(v));
        gate[r] = sp * ssm_a[r];
    }
}

}   // namespace

void fused_gdn_conv_l2(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, void* stream) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || qk_heads < 0 || qk_heads > channels / S) {
        std::fprintf(stderr, "fused_gdn_conv_l2: invalid arguments\n");
        std::exit(1);
    }
    gdn_conv_l2_kernel<<<(unsigned) (channels / S), S, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, qk_heads,
                                                                                   eps);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gdn_conv_l2: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void fused_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, void* stream) {
    if (!x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta || n_embd % 8 != 0 || h_v <= 0) {
        std::fprintf(stderr, "fused_gdn_ab: invalid arguments\n");
        std::exit(1);
    }
    gdn_ab_kernel<<<(unsigned) ((2 * h_v + 7) / 8), 256, 0, (cudaStream_t) stream>>>(x, w_alpha, w_beta, dt, ssm_a,
                                                                                     gate, beta, n_embd, h_v);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gdn_ab: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void fused_gdn_seq(float* state, const float* q, const float* k, const float* v, int64_t stride, const float* gate,
                   const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int T,
                   bool write, bool silu, void* stream, int groups, float* const* state_tab, const int32_t* slot_rows,
                   const int32_t* grow0, const int32_t* gcnt) {
    if ((!state && !state_tab) || !q || !k || !v || !gate || !beta || (y && (!z || !gamma)) || h_k <= 0 || h_v <= 0 ||
        h_v % h_k || T < 0 || groups < 1) {
        std::fprintf(stderr, "fused_gdn_seq: invalid arguments\n");
        std::exit(1);
    }
    const dim3 grid((unsigned) h_v, (unsigned) groups);
    if (silu)
        gdn_seq_kernel<true><<<grid, dim3(S, RG), 0, (cudaStream_t) stream>>>(state, q, k, v, stride, gate, beta, z,
                                                                              gamma, eps, y, h_k, h_v, T, write,
                                                                              state_tab, slot_rows, grow0, gcnt);
    else
        gdn_seq_kernel<false><<<grid, dim3(S, RG), 0, (cudaStream_t) stream>>>(state, q, k, v, stride, gate, beta, z,
                                                                               gamma, eps, y, h_k, h_v, T, write,
                                                                               state_tab, slot_rows, grow0, gcnt);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gdn_seq: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void fused_gdn_step_norm(float* state, const float* q, const float* k, const float* v, const float* gate,
                         const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                         void* stream) {
    if (!y) {
        std::fprintf(stderr, "fused_gdn_step_norm: invalid arguments\n");
        std::exit(1);
    }
    fused_gdn_seq(state, q, k, v, 0, gate, beta, z, gamma, eps, y, h_k, h_v, 1, true, false, stream);
}

void fused_gdn_step_norm_silu(float* state, const float* q, const float* k, const float* v, const float* gate,
                              const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k,
                              int h_v, void* stream) {
    if (!y) {
        std::fprintf(stderr, "fused_gdn_step_norm_silu: invalid arguments\n");
        std::exit(1);
    }
    fused_gdn_seq(state, q, k, v, 0, gate, beta, z, gamma, eps, y, h_k, h_v, 1, true, true, stream);
}

}   // namespace lamina::kernels
