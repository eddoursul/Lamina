// src/kernels/cuda/iq_mmvq.cu - the dense products of the i-quants, Q2_K, Q4_1, Q5_1 and the experts' other formats
// against q8_1 activations (iq_kernels.hpp's iq_mmvq and iq_mmvq_il).  A warp takes one row or several and decodes
// each call's weights once for all the columns, whose own work is a few integer dots.
#include "iq_rows.cuh"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/per_device.cuh"
#include "lamina/kernels/warp.cuh"
#include "q8_1_il.cuh"

namespace lamina::kernels {
namespace {

/// A block's warps at R rows a warp: at most 16 rows a block, which share its copy of the codebook
template <int R> constexpr int kWarps = R == 4 ? 4 : 8;

/// The R weight rows from row0 on; past the matrix its last row, whose products are not written
template <int R>
__device__ __forceinline__ void row_group(const uint8_t* w, size_t row_bytes, int row0, int n_out,
                                          const uint8_t* (&rows)[R]) {
#pragma unroll
    for (int r = 0; r < R; ++r) rows[r] = w + (size_t) min(row0 + r, n_out - 1) * row_bytes;
}
template <int R, int NC>
__device__ __forceinline__ void write_group(const float (&v)[R][NC], float* y, int row0, int n_out) {
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (row0 + r < n_out)
#pragma unroll
            for (int c = 0; c < NC; ++c) y[(size_t) c * n_out + row0 + r] = v[r][c];
}

// y[c][r] = W[r] . x[c] for NC columns of q8_1 blocks
template <int TY, int NC, int R>
__global__ void __launch_bounds__(kWarpSize* kWarps<R>) mmvq_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                                    const block_q8_1* __restrict__ xq,
                                                                    float* __restrict__ y, int n_in, int n_out) {
    using S = Split<TY>;
    __shared__ uint32_t s_grid[kGridWords<S>];
    const int lane = threadIdx.x % kWarpSize, row0 = (blockIdx.x * kWarps<R> + threadIdx.x / kWarpSize) * R;
    const void* lut = stage_grid<S>(s_grid);
    if (row0 >= n_out) return;
    const uint8_t* rows[R];
    row_group(w, row_bytes, row0, n_out, rows);
    const block_q8_1* x[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) x[c] = xq + (size_t) c * (n_in / kQ8Values);
    float v[R][NC];
    rows_sub<S, Fmt<TY>, kWarpSize, 0, false>(rows, x, lane, lut, v, n_in / Fmt<TY>::qk * Fmt<TY>::ipb);
    if (lane == 0) write_group(v, y, row0, n_out);
}

// mmvq_kernel's values from the columns' interleaved copy (native_quantize_q8_1_il), four rows a warp: the formats
// whose call takes a whole q8_1 block (Split's `of`), so that a load brings an int of four columns
constexpr int kIlRowsAWarp = 4;
template <int TY, int NC>
__global__ void __launch_bounds__(kWarpSize* kWarps<kIlRowsAWarp>)
mmvq_il_kernel(const uint8_t* __restrict__ w, size_t row_bytes, const int* __restrict__ xq,
               const float* __restrict__ xd, float* __restrict__ y, int n_in, int n_out) {
    using S = Split<TY>;
    using F = Fmt<TY>;
    static_assert(F::qk == F::ipb * kQ8Values, "a call a q8_1 block");
    constexpr int R = kIlRowsAWarp, W = kWarps<R>;
    __shared__ uint32_t s_grid[kGridWords<S>];
    const int lane = threadIdx.x % kWarpSize, row0 = (blockIdx.x * W + threadIdx.x / kWarpSize) * R;
    const void* lut = stage_grid<S>(s_grid);
    if (row0 >= n_out) return;
    const uint8_t* rows[R];
    row_group(w, row_bytes, row0, n_out, rows);
    const Q81Il<NC, true> x{xq, xd, n_in / kQ8Values};
    float v[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) v[r][c] = 0.0f;
    for (int k = lane; k < n_in / kQ8Values; k += kWarpSize) {
        SplitAct<8> a[NC];
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            int u[NC];
            x.u(k, l, u);
#pragma unroll
            for (int c = 0; c < NC; ++c) a[c].u[l] = u[c];
        }
        float d8[NC];
        x.scales(k, d8);
        typename S::W wv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wv[r] = S::load(rows[r], k / F::ipb, F::step * (k % F::ipb), lut);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            a[c].d8 = d8[c];
            const typename S::A act = S::of(a[c]);
#pragma unroll
            for (int r = 0; r < R; ++r) v[r][c] += S::apply(wv[r], act);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) v[r][c] = warp_sum(v[r][c]);
    if (lane == 0) write_group(v, y, row0, n_out);
}

constexpr int kFewRows = 2048;   // below it a matrix has too few rows to fill a card at several a warp

/// The rows a warp of iq_mmvq: the fastest over the models' matrices on an RTX 3090 and an RTX 5070 Ti, whichever the
/// column count, to a few percent
int rows_a_warp(int type, int ncols, int n_out) {
    if (n_out < kFewRows) return ncols <= 2 ? 1 : 2;
    if (ncols == 1) {   // two where the decode is the most of the work
        const bool costly =
            type == GgmlType::IQ1_S || type == GgmlType::TQP5 || type == GgmlType::TQP6 || type == GgmlType::TQP7;
        return costly ? 2 : 1;
    }
    const int fours_from = device_cc("iq_mmvq") >= kCcRtx50 ? 2 : type == GgmlType::IQ2_S ? 5 : 4;
    return ncols >= fours_from ? 4 : 2;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) cuda_failed("%s: %s", what, cudaGetErrorString(e));
}

/// A product as both calls take it
struct Product {
    const uint8_t* w;
    size_t row_bytes;
    float* y;
    int n_in, n_out, ncols;
    cudaStream_t s;

    /// The grid of kernels of R rows a warp
    template <int R> unsigned blocks() const {
        constexpr int rows = R * kWarps<R>;
        return (unsigned) ((n_out + rows - 1) / rows);
    }
};

template <int TY> void launch(const Product& p, const block_q8_1* x) {
    const int r = rows_a_warp(TY, p.ncols, p.n_out);
    with_count<1, kMmvqMaxCols>(p.ncols, [&](auto cols) {
        constexpr int NC = cols;
        const auto at = [&](auto rows) {
            constexpr int R = rows;
            if (r == R)
                mmvq_kernel<TY, NC, R>
                    <<<p.blocks<R>(), kWarps<R> * kWarpSize, 0, p.s>>>(p.w, p.row_bytes, x, p.y, p.n_in, p.n_out);
        };
        // rows_a_warp's answers at this count alone
        if constexpr (NC <= 2) at(std::integral_constant<int, 1>{});
        at(std::integral_constant<int, 2>{});
        if constexpr (NC >= 2) at(std::integral_constant<int, 4>{});
    });
}

constexpr int kIlFrom = 4;   // the fewest columns the interleaved copy's kernels are faster at

template <int TY> void launch_il(const Product& p, const Q81IlParts& x) {
    with_count<kIlFrom, kMmvqMaxCols>(p.ncols, [&](auto cols) {
        constexpr int NC = cols;
        mmvq_il_kernel<TY, NC><<<p.blocks<kIlRowsAWarp>(), kWarps<kIlRowsAWarp> * kWarpSize, 0, p.s>>>(
            p.w, p.row_bytes, x.pm, x.d, p.y, p.n_in, p.n_out);
    });
}

}   // namespace

// clang-format off
/// The formats of a q8_1 block a call, which have the interleaved copy's kernels
#define LAMINA_IQ_IL_FMTS(X)                                                                                           \
    X(GgmlType::IQ1_S) X(GgmlType::IQ1_M) X(GgmlType::IQ2_XXS) X(GgmlType::IQ2_XS) X(GgmlType::IQ2_S)                  \
    X(GgmlType::IQ3_XXS) X(GgmlType::IQ3_S)
/// The types iq_mmvq takes: those native_mmvq hands it, and those neither native_mmvq nor bf16_gemv runs (Inkling 2's
/// dense products)
#define LAMINA_IQ_MMVQ_FMTS(X)                                                                                         \
    LAMINA_IQ_IL_FMTS(X) X(GgmlType::Q5_1) X(GgmlType::Q4_1) X(GgmlType::Q2_K) X(GgmlType::MXFP4) X(GgmlType::NVFP4)   \
    LAMINA_TQP_FMTS(X)
// clang-format on

void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const int qk = fmt_qk(t);
    if (qk <= 0 || n_in <= 0 || n_in % qk != 0 || n_out <= 0 || ncols < 1 || ncols > kMmvqMaxCols)
        refuse("iq_mmvq: type %d over %d x %d values, %d columns", t, n_out, n_in, ncols);
    const Product p{(const uint8_t*) w, iq_row_bytes(t, n_in), y, n_in, n_out, ncols, (cudaStream_t) stream};
    const auto* x = (const block_q8_1*) x_q8_1;
    // clang-format off
    switch (t) {
#define LAMINA_MMVQ(T) case T: launch<T>(p, x); break;
        LAMINA_IQ_MMVQ_FMTS(LAMINA_MMVQ)
#undef LAMINA_MMVQ
        default: refuse("iq_mmvq: type %d is not supported", t);
    }
    // clang-format on
    check("iq_mmvq");
}

bool iq_mmvq_il_takes(int t, int n_out, int ncols) noexcept {
    if (ncols < kIlFrom || ncols > kMmvqMaxCols || n_out < kFewRows) return false;
    // clang-format off
    switch (t) {
#define LAMINA_IL(T) case T:
        LAMINA_IQ_IL_FMTS(LAMINA_IL) return true;
#undef LAMINA_IL
        default: return false;
    }
    // clang-format on
}

void iq_mmvq_il(int t, const void* w, const void* x_il, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!iq_mmvq_il_takes(t, n_out, ncols) || n_in <= 0 || n_in % fmt_qk(t) != 0)
        refuse("iq_mmvq_il: type %d over %d x %d values, %d columns", t, n_out, n_in, ncols);
    const Product p{(const uint8_t*) w, iq_row_bytes(t, n_in), y, n_in, n_out, ncols, (cudaStream_t) stream};
    const Q81IlParts x = q8_1_il_parts(x_il, n_in, ncols);
    // clang-format off
    switch (t) {
#define LAMINA_IL(T) case T: launch_il<T>(p, x); break;
        LAMINA_IQ_IL_FMTS(LAMINA_IL)
#undef LAMINA_IL
    }
    // clang-format on
    check("iq_mmvq_il");
}

}   // namespace lamina::kernels
