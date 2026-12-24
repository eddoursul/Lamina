// tests/kernels/dequant_identity.cu - the three ways a format's blocks become FP16, on random blocks (any scale bits):
// dequant_f16's wide kernel (an output 16-byte aligned), its narrow one (the output shifted by an element) and the
// grouped experts' iq_dequant_f16 (the formats it shares), each format's the same FP16 bytes: one dequant8.cuh
// transcription, three addressings; the PLE table's formats in FP32 as the host decodes them.  Prints the wide and
// narrow kernels' times.  Exit 0 when every format matches.
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/dequant_f16.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/ngram.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct Format {
    const char* name;
    int type, block_values, block_bytes;
    bool experts;   // iq_dequant_f16 takes it
};
constexpr Format kFormats[] = {
    {"Q2_0", lamina::GgmlType::Q2_0, 64, 18, true},
    {"Q4_0", lamina::GgmlType::Q4_0, 32, 18, false},
    {"Q5_0", lamina::GgmlType::Q5_0, 32, 22, true},
    {"Q8_0", lamina::GgmlType::Q8_0, 32, lamina::kQ8_0Bytes, true},
    {"IQ4_NL", lamina::GgmlType::IQ4_NL, 32, 18, true},
    {"Q3_K", lamina::GgmlType::Q3_K, 256, 110, true},
    {"Q4_K", lamina::GgmlType::Q4_K, 256, 144, true},
    {"Q5_K", lamina::GgmlType::Q5_K, 256, 176, true},
    {"Q6_K", lamina::GgmlType::Q6_K, 256, 210, true},
    {"IQ4_XS", lamina::GgmlType::IQ4_XS, 256, 136, true},
    // through iq_dequant_f16 alone
    {"IQ1_S", lamina::GgmlType::IQ1_S, 256, 50, true},
    {"IQ1_M", lamina::GgmlType::IQ1_M, 256, 56, true},
    {"IQ2_XXS", lamina::GgmlType::IQ2_XXS, 256, 66, true},
    {"IQ2_XS", lamina::GgmlType::IQ2_XS, 256, 74, true},
    {"IQ2_S", lamina::GgmlType::IQ2_S, 256, 82, true},
    {"IQ3_XXS", lamina::GgmlType::IQ3_XXS, 256, 104, true},
    {"IQ3_S", lamina::GgmlType::IQ3_S, 256, 110, true},
    {"Q4_1", lamina::GgmlType::Q4_1, 32, 20, true},
    {"Q5_1", lamina::GgmlType::Q5_1, 32, 24, true},
    {"Q2_K", lamina::GgmlType::Q2_K, 256, 84, true},
};
constexpr int64_t kRows = 1536, kCols = 2560;
constexpr int kTimed = 20;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

// the FP16 bytes of `run` into `out`, and its time a call (ms; 0: not timed)
template <class F> float take(F&& run, uint8_t* out, size_t bytes, std::vector<uint8_t>& host, bool timed) {
    check(cudaMemset(out, 0, bytes), "memset");
    run();
    check(cudaDeviceSynchronize(), "dequant");
    check(cudaMemcpy(host.data(), out, bytes, cudaMemcpyDeviceToHost), "copy");
    if (!timed) return 0.0f;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int it = 0; it < kTimed; ++it) run();
    cudaEventRecord(e1);
    check(cudaEventSynchronize(e1), "timing");
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms / kTimed;
}

/// The PLE table's formats in FP32 (a prompt chunk's rows, decoded on the GPU as one run of blocks) against the host's
/// decoder of a row: the formats that differ
int table_rows(std::mt19937& rng) {
    namespace k = lamina::kernels;
    constexpr int kTableRows = 64 * k::PLE_N_HEADS;
    int bad = 0;
    for (const int width : {k::PLE_HEAD_DIM, 128})
        for (const int type :
             {lamina::GgmlType::IQ4_NL, lamina::GgmlType::Q5_1, lamina::GgmlType::Q8_0, lamina::GgmlType::BF16}) {
            const size_t row = (size_t) k::ple_row_bytes(type, width), n = (size_t) kTableRows * width;
            std::vector<uint8_t> h(kTableRows * row);
            for (auto& b : h) b = (uint8_t) rng();
            std::vector<float> want(n), got(n);
            for (int r = 0; r < kTableRows; ++r)
                k::ple_dequant_row(type, h.data() + r * row, want.data() + (size_t) r * width, width);
            uint8_t* blocks = nullptr;
            float* out = nullptr;
            check(cudaMalloc(&blocks, h.size()), "rows");
            check(cudaMalloc(&out, n * sizeof(float)), "rows");
            check(cudaMemcpy(blocks, h.data(), h.size(), cudaMemcpyHostToDevice), "rows");
            k::iq_dequant_f32(type, blocks, (int64_t) n, out, nullptr);
            check(cudaMemcpy(got.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost), "rows");
            size_t differ = 0;   // (a NaN of random scale bits is one on both sides)
            for (size_t i = 0; i < n; ++i)
                differ +=
                    std::memcmp(&want[i], &got[i], sizeof(float)) != 0 && !(std::isnan(want[i]) && std::isnan(got[i]));
            std::printf("table rows of %d, type %d: %zu of %zu values differ from the host's\n", width, type, differ,
                        n);
            bad += differ > 0;
            cudaFree(blocks);
            cudaFree(out);
        }
    return bad;
}

}   // namespace

int main() {
    const size_t n = (size_t) (kRows * kCols), bytes = n * 2;
    uint8_t* o = nullptr;
    check(cudaMalloc(&o, bytes + 16), "output");
    std::vector<uint8_t> wide(bytes), narrow(bytes), experts(bytes);
    std::mt19937 rng(7);
    int bad = 0;
    for (const Format& f : kFormats) {
        std::vector<uint8_t> h((size_t) (kRows * kCols / f.block_values * f.block_bytes));
        for (auto& b : h) b = (uint8_t) rng();
        uint8_t* db = nullptr;
        check(cudaMalloc(&db, h.size()), "blocks");
        check(cudaMemcpy(db, h.data(), h.size(), cudaMemcpyHostToDevice), "blocks");
        uint16_t* aligned = (uint16_t*) o;
        uint16_t* shifted = (uint16_t*) (o + 2);
        const float ms_w = take([&] { lamina::kernels::dequant_f16(f.type, db, 0, kRows, kCols, aligned, nullptr); }, o,
                                bytes, wide, true);
        const float ms_n = take([&] { lamina::kernels::dequant_f16(f.type, db, 0, kRows, kCols, shifted, nullptr); },
                                o + 2, bytes, narrow, true);
        bool same = std::memcmp(wide.data(), narrow.data(), bytes) == 0;
        if (f.experts) {
            take([&] { lamina::kernels::iq_dequant_f16(f.type, db, (int64_t) n, aligned, nullptr); }, o, bytes, experts,
                 false);
            same = same && std::memcmp(wide.data(), experts.data(), bytes) == 0;
        }
        std::printf("%-7s %s | wide %.3f ms, narrow %.3f ms\n", f.name, same ? "identical" : "DIFFERENT", ms_w, ms_n);
        bad += same ? 0 : 1;
        cudaFree(db);
    }
    bad += table_rows(rng);
    cudaFree(o);
    std::printf("dequant_identity: %s\n", bad ? "MISMATCH" : "every format's wide, narrow and experts' bytes the same");
    return bad ? 1 : 0;
}
