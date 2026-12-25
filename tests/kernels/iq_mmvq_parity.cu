// tests/kernels/iq_mmvq_parity.cu - iq_mmvq, and iq_mmvq_il where it takes the product, against llama.cpp's MMVQ of a
// row a warp and a dot a call (iq_dot.cuh's Fmt::dot): bitwise, for every format iq_mmvq has, at 1 to 8 columns, on
// random codes with finite scales.  The row counts: one below the count that takes several rows a warp and one above,
// neither a whole number of blocks.
#include "iq_dot.cuh"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"

#include "parity.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace lamina::kernels::ref {   // (a kernel in an unnamed namespace, as iq_dot.cuh's: ambiguous in nvcc's stubs)

constexpr int kFew = 1003, kMany = 2051;
constexpr int kSkipped = 77;   // ctest's skip: no device

template <int TY>
__global__ void ref_kernel(const uint8_t* w, size_t row_bytes, const block_q8_1* x, float* y, int n_in, int n_out,
                           int ncols) {
    using F = Fmt<TY>;
    const int row = blockIdx.x * (blockDim.x / kWarpSize) + threadIdx.x / kWarpSize, lane = threadIdx.x % kWarpSize;
    if (row >= n_out) return;
    for (int c = 0; c < ncols; ++c) {
        const block_q8_1* xc = x + (size_t) c * (n_in / QK8_1);
        float s = 0.0f;
        for (int k = lane; k < n_in / F::qk * F::ipb; k += kWarpSize) {
            const int kbx = k / F::ipb;
            s += F::dot(w + (size_t) row * row_bytes, xc + kbx * (F::qk / QK8_1), kbx, F::step * (k % F::ipb));
        }
        s = warp_sum(s);
        if (lane == 0) y[(size_t) c * n_out + row] = s;
    }
}

/// Random blocks of `TY`, their scales (and mins) finite: halves in [2^-8, 2^-6)
template <int TY> std::vector<uint8_t> random_rows(size_t bytes, std::mt19937& rng) {
    std::vector<uint8_t> h(bytes);
    for (auto& b : h) b = (uint8_t) rng();
    const size_t block = iq_row_bytes(TY, 256) * Fmt<TY>::qk / 256;
    for (size_t o = 0; o < bytes; o += block) {
        const auto half = [&](size_t at) {
            const uint16_t v = (uint16_t) (0x1c00 + rng() % 0x800);
            std::memcpy(&h[o + at], &v, 2);
        };
        if constexpr (TY == GgmlType::IQ1_M) {   // the scale in the high nibbles of its four 16-bit scale words
            const uint16_t v = (uint16_t) (0x1c00 + rng() % 0x800);
            for (int i = 0; i < 4; ++i) {
                uint8_t& b = h[o + offsetof(block_iq1_m, scales) + 2 * i + 1];
                b = (uint8_t) ((b & 0x0F) | (((v >> (4 * i)) & 0xF) << 4));
            }
        } else if constexpr (TY == GgmlType::MXFP4) {
            h[o] = (uint8_t) (118 + rng() % 8);
        } else if constexpr (TY == GgmlType::NVFP4) {
            for (int i = 0; i < 4; ++i) h[o + i] = (uint8_t) (0x30 + rng() % 0x20);
        } else if constexpr (TY == GgmlType::Q2_K) {
            half(offsetof(block_q2_K, dm));
            half(offsetof(block_q2_K, dm) + 2);
        } else {
            half(0);
            if constexpr (TY == GgmlType::Q4_1 || TY == GgmlType::Q5_1) half(2);
        }
    }
    return h;
}

size_t differing(const std::vector<float>& a, const std::vector<float>& b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += !std::isfinite(a[i]) || std::memcmp(&a[i], &b[i], 4) != 0;
    return d;
}

template <int TY> int check_format(const char* name, cudaStream_t s) {
    constexpr int kIn = 2304;   // nine 256-value blocks: more calls than a warp has lanes in every format
    std::mt19937 rng(100 + TY);
    std::normal_distribution<float> nd;
    std::vector<float> h((size_t) kMmvqMaxCols * kIn);
    for (auto& v : h) v = nd(rng);
    for (size_t i = 0; i < h.size(); i += 97) h[i] *= 20.0f;   // outliers set some blocks' scales
    for (int i = 0; i < 32; ++i) h[(size_t) kIn + i] = 0.0f;   // an all-zero block
    const DevBuf<float> x(h);
    DevBuf<uint8_t> xq(native_q8_1_bytes(kIn, kMmvqMaxCols)), xil(native_q8_1_il_bytes(kIn, kMmvqMaxCols));
    quantize_q8_1_rows(x.p, kMmvqMaxCols, kIn, xq.p, s);
    int bad = 0, il = 0;
    for (const int n_out : {kFew, kMany}) {
        const size_t rb = iq_row_bytes(TY, kIn);
        const DevBuf<uint8_t> w(random_rows<TY>(rb * n_out, rng));
        DevBuf<float> ref((size_t) kMmvqMaxCols * n_out), got(ref.n);
        ref_kernel<TY><<<(unsigned) ((n_out + 3) / 4), 4 * kWarpSize, 0, s>>>(w.p, rb, (const block_q8_1*) xq.p, ref.p,
                                                                              kIn, n_out, kMmvqMaxCols);
        check(cudaStreamSynchronize(s), "the reference");
        const std::vector<float> want = ref.get();
        for (int nc = 1; nc <= kMmvqMaxCols; ++nc) {
            const auto compare = [&](const char* what) {
                check(cudaStreamSynchronize(s), what);
                if (const size_t d = differing(want, got.get(), (size_t) nc * n_out); d != 0) {
                    std::printf("%s, %d rows, %d columns: %zu of %s's values differ\n", name, n_out, nc, d, what);
                    ++bad;
                }
                check(cudaMemsetAsync(got.p, 0xFF, got.n * 4, s), "memset");
            };
            iq_mmvq(TY, w.p, xq.p, got.p, kIn, n_out, nc, s);
            compare("iq_mmvq");
            if (!iq_mmvq_il_takes(TY, n_out, nc)) continue;
            ++il;
            native_q8_1_il_from(xq.p, xil.p, kIn, nc, s);
            iq_mmvq_il(TY, w.p, xil.p, got.p, kIn, n_out, nc, s);
            compare("iq_mmvq_il");
        }
    }
    std::printf("%-8s %s (%d products from the interleaved copy)\n", name, bad ? "FAILED" : "ok", il);
    return bad;
}

}   // namespace lamina::kernels::ref

int main() {
    using namespace lamina::kernels::ref;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return kSkipped;
    cudaStream_t s;
    check(cudaStreamCreate(&s), "cudaStreamCreate");
    int bad = 0;
#define CHECK(T) bad += check_format<lamina::GgmlType::T>(#T, s)
    CHECK(IQ1_S);
    CHECK(IQ1_M);
    CHECK(IQ2_XXS);
    CHECK(IQ2_XS);
    CHECK(IQ2_S);
    CHECK(IQ3_XXS);
    CHECK(IQ3_S);
    CHECK(Q5_1);
    CHECK(Q4_1);
    CHECK(Q2_K);
    CHECK(MXFP4);
    CHECK(NVFP4);
    CHECK(TQ2_T);
    CHECK(TQK6);
    CHECK(TQK7);
    CHECK(TQP5);
    CHECK(TQP6);
    CHECK(TQP7);
#undef CHECK
    std::printf("iq_mmvq_parity: %s\n", bad ? "FAILED" : "ok");
    return bad ? 1 : 0;
}
