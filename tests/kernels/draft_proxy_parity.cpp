// tests/kernels/draft_proxy_parity.cpp - draft_proxy (the drafter's head argmax through a 2-bit copy of its rows)
// against the head's product (native_mmvq, bf16_gemv_fp32_mmvf_multi) on synthetic Q6_K, Q5_K, Q8_0, Q4_0 and BF16
// heads: with one row's logit clearly ahead (the activations lean on its weights), the pick is the exact argmax and the
// probability within 0.05 of the exact one, 0.1 for Q4_0 (the copy's terms for the rows it does not rescore); every
// launch repeats bitwise.  The rows gathered (a token's id apart from its row), a whole head's or part of one.
// Heads of 40,525 rows (a draft subset), 49,184 (6,148 candidates: 13 for some of the 512 rescoring warps) and 106,299
// (upstream's CJK subset) of 2,560 values, then the models' other widths; the copy's top-1 and the exact head timed.
//
// Usage: draft_proxy_parity --selftest
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/bf16_gemv.hpp"
#include "lamina/kernels/draft_proxy.hpp"
#include "lamina/kernels/k_scales.hpp"
#include "lamina/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using lamina::GgmlType;

int K = 0;   // a row's weights

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        const cudaError_t e_ = (x);                                                                                    \
        if (e_ != cudaSuccess) {                                                                                       \
            std::printf("%s: %s\n", #x, cudaGetErrorString(e_));                                                       \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)

constexpr size_t kQ5kBytes = 176;   // a Q5_K block: its scale and min, 12 bytes of theirs, the codes' high bits, low
                                    // ones

float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {   // subnormal
            float f = std::ldexp((float) m, -24);
            return s ? -f : f;
        }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// a row's weights, as ggml's dequantize_row_q6_K / q5_K / q8_0 / q4_0
void dequant(int type, const uint8_t* row, float* w) {
    if (type == GgmlType::BF16) {
        for (int i = 0; i < K; ++i) {
            uint16_t b;
            std::memcpy(&b, row + 2 * i, 2);
            w[i] = lamina::kernels::f32_from_bf16(b);
        }
        return;
    }
    if (type == GgmlType::Q5_K) {
        for (int i = 0; i < K; ++i) {
            const uint8_t* blk = row + (size_t) (i / 256) * kQ5kBytes;
            uint16_t d, m;
            std::memcpy(&d, blk, 2);
            std::memcpy(&m, blk + 2, 2);
            const int j = i % 256 / 32, l = i % 32;
            float sc, mn;
            lamina::kernels::scale_min_k4(j, blk + 4, sc, mn);
            const int code = (blk[48 + 32 * (j / 2) + l] >> (4 * (j % 2)) & 0xF) + (blk[16 + l] >> j & 1) * 16;
            w[i] = half_to_float(d) * sc * (float) code - half_to_float(m) * mn;
        }
        return;
    }
    if (type == GgmlType::Q8_0) {
        for (int b = 0; b < K / 32; ++b) {
            uint16_t d;
            std::memcpy(&d, row + b * 34, 2);
            for (int l = 0; l < 32; ++l) w[b * 32 + l] = half_to_float(d) * (float) (int8_t) row[b * 34 + 2 + l];
        }
        return;
    }
    if (type == GgmlType::Q4_0) {
        for (int b = 0; b < K / 32; ++b) {
            uint16_t d;
            std::memcpy(&d, row + b * 18, 2);
            for (int l = 0; l < 32; ++l) {
                const int byte = row[b * 18 + 2 + l % 16];
                w[b * 32 + l] = half_to_float(d) * (float) ((l < 16 ? byte & 0xF : byte >> 4) - 8);
            }
        }
        return;
    }
    for (int b = 0; b < K / 256; ++b) {
        const uint8_t* blk = row + b * 210;
        const uint8_t *ql = blk, *qh = blk + 128;
        const int8_t* sc = (const int8_t*) (blk + 192);
        uint16_t dh;
        std::memcpy(&dh, blk + 208, 2);
        const float d = half_to_float(dh);
        float* y = w + b * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                y[l + 0] = d * sc[is + 0] * (float) ((int) ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                y[l + 32] = d * sc[is + 2] * (float) ((int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                y[l + 64] = d * sc[is + 4] * (float) ((int) ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                y[l + 96] = d * sc[is + 6] * (float) ((int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

// `rows` random rows of `type`, their logits' scale alike
std::vector<uint8_t> random_head(int type, int rows, size_t row_bytes, std::mt19937& rng) {
    std::vector<uint8_t> h((size_t) rows * row_bytes);
    if (type == GgmlType::BF16) {
        std::normal_distribution<float> nd(0.0f, 0.05f);
        for (size_t i = 0; i < h.size(); i += 2) {
            const uint16_t b = lamina::kernels::bf16_from_f32(nd(rng));
            std::memcpy(&h[i], &b, 2);
        }
        return h;
    }
    for (auto& v : h) v = (uint8_t) rng();
    if (type == GgmlType::Q5_K) {                  // each group's codes about 0: its min 15.5 scales
        const uint16_t dm[2] = {0x2019, 0x2ff0};   // (0.0080, 0.124)
        for (size_t o = 0; o < h.size(); o += kQ5kBytes) {
            std::memcpy(&h[o], dm, 4);
            uint8_t* q = &h[o + 4];
            for (int j = 0; j < 4; ++j) q[j + 4] = q[j];                                  // (groups 0-3, and the
            for (int j = 4; j < 8; ++j) q[j + 4] = (uint8_t) ((q[j + 4] & 0xF) * 0x11);   // others' high bits)
        }
        return h;
    }
    if (type == GgmlType::Q4_0) {   // codes about 8, as weights' are
        std::normal_distribution<float> nd(8.0f, 2.5f);
        const auto code = [&] { return (uint8_t) std::clamp((int) std::lround(nd(rng)), 0, 15); };
        for (auto& v : h) v = (uint8_t) (code() | code() << 4);
    }
    // the scale: a half of ~0.00125 (Q4_0's, whose codes are 16 times smaller, ~0.02)
    const uint16_t dbits = type == GgmlType::Q4_0 ? 0x2419 : 0x1419;
    const size_t block = type == GgmlType::Q6_K   ? 210
                         : type == GgmlType::Q8_0 ? 34
                                                  : 18,
                 at = type == GgmlType::Q6_K ? 208 : 0;
    for (size_t o = 0; o < h.size(); o += block) std::memcpy(&h[o + at], &dbits, 2);
    return h;
}

/// Where the draft's rows lie: alone, one after another; in a whole head, each at its token; in the part of a head that
/// one GPU keeps, the last ones behind the others, away from their tokens
enum class Head { Rows, Whole, Part };
constexpr const char* kHeadNames[] = {"", " in a whole head", " in part of a head"};

struct Case {
    int type;
    const char* name;
    int rows, width;
    Head head;
};

int run(const Case& c) {
    using namespace lamina::kernels;
    K = c.width;
    const int ROWS = c.rows, HEAD = c.head == Head::Rows ? ROWS : ROWS + ROWS / 4, type = c.type;
    std::mt19937 rng(type * 7919 + ROWS + K);
    const size_t rb = type == GgmlType::BF16 ? (size_t) K * 2 : native_mmvq_weight_bytes(type, K, 1);
    const std::vector<uint8_t> hw = random_head(type, HEAD, rb, rng);
    // the rows' places: one after another, or the head's first ones and the last ROWS / 8 of it; and their tokens
    std::vector<int32_t> place(ROWS), hmap(ROWS);
    const int first = ROWS - ROWS / 8;
    for (int i = 0; i < ROWS; ++i) {
        place[i] = c.head == Head::Rows || i < first ? i : HEAD - ROWS + i;
        hmap[i] = c.head == Head::Rows ? 3 * i + 1 : c.head == Head::Whole || i < first ? place[i] : place[i] + ROWS;
    }
    cudaStream_t st;   // native_mmvq takes an explicit stream
    CK(cudaStreamCreate(&st));
    void *w, *copy, *scratch, *xq;
    float *dx, *logits, *prob;
    int32_t *ids, *map, *at;
    CK(cudaMalloc(&w, hw.size()));
    CK(cudaMemcpy(w, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&map, hmap.size() * 4));
    CK(cudaMemcpy(map, hmap.data(), hmap.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&at, place.size() * 4));
    CK(cudaMemcpy(at, place.data(), place.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&copy, draft_proxy_bytes(ROWS, K)));
    CK(cudaMalloc(&scratch, draft_proxy_scratch_bytes(ROWS)));
    CK(cudaMemset(scratch, 0, draft_proxy_scratch_bytes(ROWS)));
    CK(cudaMalloc(&xq, native_q8_1_bytes(K, 1)));
    CK(cudaMalloc(&dx, K * 4));
    CK(cudaMalloc(&logits, (size_t) HEAD * 4));
    CK(cudaMalloc(&prob, 8));
    CK(cudaMalloc(&ids, 8));
    const DraftRows rows{type, K, ROWS, w, map, c.head == Head::Rows ? nullptr : at};
    draft_proxy_pack(rows, copy, st);
    const auto exact = [&] {
        if (type == GgmlType::BF16) bf16_gemv_fp32_mmvf_multi(dx, (const uint16_t*) w, logits, K, HEAD, 1, st);
        else native_mmvq(type, w, xq, logits, K, HEAD, 1, st);
    };
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(K), wr(K), hl(HEAD);
    const auto row_of = [&](int r) { return hw.data() + (size_t) place[r] * rb; };
    // the other rows' logits spread with std ~2 (as the draft head's do): the activations' noise against a row's norm
    dequant(type, row_of(0), wr.data());
    double n0 = 0;
    for (float f : wr) n0 += (double) f * f;
    const float noise = (float) (2.0 / std::sqrt(n0));
    // (Q4_0's rows here are bell-shaped, the others' flat: four even levels miss more of the first)
    const double p_off = type == GgmlType::Q4_0 ? 0.1 : 0.05;
    int bad = 0, close = 0;
    double pmax = 0;
    for (int v = 0; v < 40; ++v) {
        // the activations lean on row r's weights: its logit L = 10 .. 23.7 against the others' ~N(0, 2) (the best of
        // them ~8.5)
        const int r = v % 4 == 3 ? ROWS - 1 - (int) (rng() % (ROWS / 8)) : (int) (rng() % ROWS);
        dequant(type, row_of(r), wr.data());
        double n2 = 0;
        for (float f : wr) n2 += (double) f * f;
        const double L = 10.0 + 0.35 * v;
        for (int i = 0; i < K; ++i) x[i] = nd(rng) * noise + (float) (wr[i] * L / n2);
        CK(cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice));
        native_quantize_q8_1(dx, xq, K, 1, st);
        exact();
        for (int i = 0; i < 2; ++i) draft_proxy_top1(rows, copy, dx, xq, ids + i, prob + i, scratch, st);
        CK(cudaDeviceSynchronize());
        int32_t hid[2];
        float hp[2];
        CK(cudaMemcpy(hid, ids, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hp, prob, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hl.data(), logits, hl.size() * 4, cudaMemcpyDeviceToHost));
        // the exact pick, its lead and its probability among the rows
        float t1 = -INFINITY, t2 = -INFINITY;
        int32_t want = -1;
        double z = 0;
        for (int i = 0; i < ROWS; ++i) {
            const float l = hl[place[i]];
            if (l > t1) {
                t2 = t1;
                t1 = l;
                want = hmap[i];
            } else if (l > t2) t2 = l;
        }
        for (int i = 0; i < ROWS; ++i) z += std::exp((double) hl[place[i]] - t1);
        const double p = 1.0 / z;
        // a clear lead (3 logits, beyond the copy's error) must give the exact pick; within it the copy may pick a
        // near-tie (counted)
        const bool pick = hid[0] == want;
        const bool repeat = hid[1] == hid[0] && std::memcmp(&hp[1], &hp[0], 4) == 0;
        if (pick) pmax = std::max(pmax, std::fabs(hp[0] - p));
        close += !pick && t1 - t2 < 3.0f;
        if (!repeat || (!pick && t1 - t2 >= 3.0f) || (pick && std::fabs(hp[0] - p) > p_off)) {
            ++bad;
            std::printf("  vector %d (lead %.2f): exact %d (p %.4f), copy %d (p %.4f), again %d (p %.4f)\n", v, t1 - t2,
                        want, p, hid[0], hp[0], hid[1], hp[1]);
        }
    }
    std::printf("draft_proxy %s: %s (%d rows of %d%s; 40 vectors; the probability within %.2e of the exact one; %d "
                "near-ties picked otherwise)\n",
                c.name, bad ? "FAIL" : "ok", ROWS, K, kHeadNames[(int) c.head], pmax, close);
    // ---- timing: the copy's top-1 against the head's product alone (the last vector's activations)
    const auto timed = [&](const auto& launch) {
        constexpr int kIters = 200;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int i = 0; i < kIters / 10; ++i) launch();
        cudaEventRecord(e0, st);
        for (int i = 0; i < kIters; ++i) launch();
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        return ms * 1000.0f / kIters;
    };
    const float copy_us = timed([&] { draft_proxy_top1(rows, copy, dx, xq, ids, prob, scratch, st); });
    const float exact_us = timed(exact);
    std::printf("  timing: copy %.1f us, the product over %d rows %.1f us, %.1fx\n", copy_us, HEAD, exact_us,
                exact_us / copy_us);
    for (void* q :
         {w, copy, scratch, xq, (void*) dx, (void*) logits, (void*) prob, (void*) ids, (void*) map, (void*) at})
        cudaFree(q);
    cudaStreamDestroy(st);
    return bad ? 1 : 0;
}

}   // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::strcmp(argv[1], "--selftest") != 0) {
        std::printf("usage: draft_proxy_parity --selftest\n");
        return 2;
    }
    constexpr int kQ6 = GgmlType::Q6_K, kQ5 = GgmlType::Q5_K, kQ8 = GgmlType::Q8_0, kQ4 = GgmlType::Q4_0,
                  kBf = GgmlType::BF16;
    constexpr Head kRows = Head::Rows, kWhole = Head::Whole, kPart = Head::Part;
    const Case cases[] = {
        {kQ6, "Q6_K", 40525, 2560, kRows},  {kQ8, "Q8_0", 40525, 2560, kRows},  {kQ6, "Q6_K", 49184, 2560, kRows},
        {kQ8, "Q8_0", 49184, 2560, kRows},  {kQ6, "Q6_K", 106299, 2560, kRows}, {kQ8, "Q8_0", 106299, 2560, kRows},
        {kQ6, "Q6_K", 40525, 2048, kRows},  {kQ8, "Q8_0", 98330, 2048, kWhole}, {kQ6, "Q6_K", 98330, 5120, kWhole},
        {kQ8, "Q8_0", 98330, 5120, kWhole}, {kBf, "BF16", 120832, 3072, kRows}, {kQ8, "Q8_0", 40525, 3072, kWhole},
        {kBf, "BF16", 40525, 2560, kWhole}, {kQ4, "Q4_0", 262144, 1024, kRows}, {kQ8, "Q8_0", 262144, 1024, kRows},
        {kQ4, "Q4_0", 40525, 2560, kWhole}, {kQ6, "Q6_K", 40525, 2560, kPart},  {kQ8, "Q8_0", 40525, 2560, kPart},
        {kQ8, "Q8_0", 131872, 3072, kPart}, {kQ5, "Q5_K", 131872, 3072, kPart}, {kQ5, "Q5_K", 40525, 2560, kRows},
        {kQ5, "Q5_K", 40525, 5120, kWhole},
    };
    int bad = 0;
    for (const Case& c : cases) bad += run(c);
    std::printf("draft_proxy_parity: %s\n", bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
}
