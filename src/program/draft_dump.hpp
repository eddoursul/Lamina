// src/program/draft_dump.hpp - --dump-draft-data: a request's positions for the draft layer's training (DraftDump,
// draft_dump.cpp).
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace lamina::program {

/// --dump-draft-data DIR: a request's positions for the draft layer's training, in three files, req<k>.*:
/// .r16 every position's final residual row (hc * n_embd FP16, the prompt's from the batched path), in order; .meta a
/// record a position (position, token, the next token or -1 for the prompt's, and from a verify window the 64
/// likeliest next tokens: ids, then log-probabilities); .rounds a record a window (its first position, T, the drafts
/// accepted, the next window's first three drafts, their probabilities under the draft layer, what they were kept by,
/// which in a sampled request is their chance to pass, and how many were kept).
struct DraftDump {
    static constexpr int TOP = 64;
    std::string dir;
    int k = 0;
    std::FILE *r16 = nullptr, *meta = nullptr, *rounds = nullptr;
    std::vector<float> rows;
    std::vector<uint16_t> h16;
    std::vector<int32_t> idx;
    int64_t overflow = 0;   // values past FP16's range
    DraftDump() = default;
    DraftDump(const DraftDump&) = delete;
    DraftDump& operator=(const DraftDump&) = delete;
    /// (a request that ends on an error leaves its files open: they are closed here, their last records written)
    ~DraftDump() { close(); }
    bool on() const { return r16 != nullptr; }
    bool open(std::string& err);
    void close();
    /// `n` rows of `D` floats from the device.
    void put_rows(const float* dev, int64_t n, int64_t D);
    /// A position's record; `row` (n_vocab logits) or null for none.
    void put_meta(int32_t pos, int32_t tok, int32_t next, const float* row, int64_t n_vocab);
    /// A round: its window, and the three drafts made after it with their probabilities under the draft layer, what
    /// they were kept by (a sampled request's chances to pass, else the probabilities again) and how many were kept.
    void put_round(int32_t p, int32_t T, int32_t a, const int32_t* d, const float* dp, const float* chance,
                   int32_t kept);
};

}   // namespace lamina::program
