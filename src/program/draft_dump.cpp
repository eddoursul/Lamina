// src/program/draft_dump.cpp - --dump-draft-data's three files a request (draft_dump.hpp).
#include "draft_dump.hpp"

#include "lamina/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>

namespace lamina::program {

bool DraftDump::open(std::string& err) {
    close();
    const std::string base = dir + "/req" + std::to_string(k++);
    r16 = std::fopen((base + ".r16").c_str(), "wb");
    meta = std::fopen((base + ".meta").c_str(), "wb");
    rounds = std::fopen((base + ".rounds").c_str(), "wb");
    if (!r16 || !meta || !rounds) {
        err = "--dump-draft-data: cannot write " + base + ".*";
        close();
        return false;
    }
    return true;
}

void DraftDump::close() {
    for (std::FILE** f : {&r16, &meta, &rounds})
        if (*f) {
            std::fclose(*f);
            *f = nullptr;
        }
}

void DraftDump::put_rows(const float* dev, int64_t n, int64_t D) {
    rows.resize((size_t) (n * D));
    h16.resize(rows.size());
    cudaMemcpy(rows.data(), dev, rows.size() * 4, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (std::fabs(rows[i]) > 65000.0f) ++overflow;
        h16[i] = lamina::kernels::f16_from_f32(rows[i]);
    }
    std::fwrite(h16.data(), 2, h16.size(), r16);
    positions += n;
}

void DraftDump::put_meta(int32_t pos, int32_t tok, int32_t next, const float* row, int64_t n_vocab) {
    int32_t head[4] = {pos, tok, next, row ? TOP : 0};
    int32_t ids[TOP] = {};
    float lp[TOP] = {};
    if (row != nullptr) {
        idx.resize((size_t) n_vocab);
        for (int64_t i = 0; i < n_vocab; ++i) idx[(size_t) i] = (int32_t) i;
        std::partial_sort(idx.begin(), idx.begin() + TOP, idx.end(),
                          [&](int32_t a, int32_t b) { return row[a] > row[b]; });
        double mx = row[idx[0]], s = 0;
        for (int64_t i = 0; i < n_vocab; ++i) s += std::exp((double) row[i] - mx);
        const double lse = mx + std::log(s);
        for (int j = 0; j < TOP; ++j) {
            ids[j] = idx[(size_t) j];
            lp[j] = (float) ((double) row[idx[(size_t) j]] - lse);
        }
    }
    std::fwrite(head, 4, 4, meta);
    std::fwrite(ids, 4, TOP, meta);
    std::fwrite(lp, 4, TOP, meta);
}

void DraftDump::put_round(int32_t p, int32_t T, int32_t a, const int32_t* d, const float* dp, const float* chance,
                          int32_t kept) {
    const int32_t h[3] = {p, T, a};
    std::fwrite(h, 4, 3, rounds);
    std::fwrite(d, 4, 3, rounds);
    std::fwrite(dp, 4, 3, rounds);
    std::fwrite(chance, 4, 3, rounds);
    std::fwrite(&kept, 4, 1, rounds);
}

}   // namespace lamina::program
