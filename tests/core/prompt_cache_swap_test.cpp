// tests/core/prompt_cache_swap_test.cpp - a conversation switch that copies both ways at once (SequenceCache::kv_spans,
// kv_spans.hpp), on an engine stand-in whose cells are arrays of rows on the device and whose state at a position is
// a checksum of the cells before it:
//
//   1. a short and a long conversation in turns, each taking the other's place: every cell of the one that comes back
//      as it was written, and of the one parked meanwhile when it comes back in its turn;
//   2. a parked conversation that lends its start: the borrower has those cells, the lender comes back whole;
//   3. the state a park saves is read before the other conversation's cells come in;
//   4. each switch is one swap, no cell copied by kv_copy, where the card copies both ways at once (Linux, two copy
//      engines), and the same answers through kv_copy where it does not (LAMINA_KV_SWAP=0 too).
// Needs a CUDA device (exit 77 without one).
#include "lamina/core/prompt_cache.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using lamina::core::KvSpan;
using lamina::core::SequenceCache;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

constexpr int kChain = 4;
constexpr uint64_t kCkptBytes = 4096, kPark = 1ull << 30;
constexpr int64_t kArrays = 4, kCell = 320, kMaxCells = 40000;   // (a long conversation's row: past one piece)
constexpr int64_t kShort = 5001, kLong = 30011, kStart = 4000;   // conversations' cells, and a shared start's

/// Rows of an array: several (a layer's KV heads) and one in turn
constexpr int64_t heads(int64_t a) { return a % 2 == 0 ? 3 : 1; }
constexpr int64_t kRows = 8;   // of every array

class Fake : public SequenceCache {
public:
    Fake() : SequenceCache(kChain, kCkptBytes, kPark, 0, 100) {
        cudaStreamCreate(&st_);
        for (int64_t a = 0; a < kArrays; ++a) cudaMalloc(&arrays_[a], (size_t) (heads(a) * kMaxCells * kCell));
    }
    ~Fake() override {
        for (uint8_t* a : arrays_) cudaFree(a);
        cudaStreamDestroy(st_);
    }
    int copies = 0, bad_states = 0;

    /// A prompt run: the cache's start, the cells from there written, its end checkpointed.
    int64_t run(const std::vector<int64_t>& ids, int64_t mark = 0) {
        const int64_t from = begin(ids, {}), n = (int64_t) ids.size();
        for (int64_t to : {mark, n}) {
            const int64_t at = live_cells();
            if (to <= at) continue;
            write(ids, at, to);
            set(at, ids.data() + at, to - at);
            checkpoint(to);
        }
        return from;
    }
    bool holds(const std::vector<int64_t>& ids) {
        std::vector<uint8_t> row(ids.size() * kCell);
        for (int64_t a = 0; a < kArrays; ++a)
            for (int64_t h = 0; h < heads(a); ++h) {
                cudaMemcpy(row.data(), at(a, h, 0), row.size(), cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < row.size(); ++i)
                    if (row[i] != value(ids, a, h, (int64_t) i / kCell)) return false;
            }
        return true;
    }

protected:
    bool state_save(int64_t pos, void* host, bool) override {
        const uint64_t s = state(pos);
        std::memcpy(host, &s, sizeof s);
        return true;
    }
    bool state_load(int64_t pos, const void* host) override {
        uint64_t s = 0;
        std::memcpy(&s, host, sizeof s);
        bad_states += s != state(pos);
        return true;
    }
    void state_zero() override {}
    uint64_t kv_bytes(int64_t cells) const override { return (uint64_t) (kRows * cells * kCell); }
    std::vector<KvSpan> kv_spans(int64_t cells, int64_t held, uint8_t* host, bool) override {
        std::vector<KvSpan> spans;
        for (int64_t a = 0; a < kArrays; ++a)
            spans.push_back(
                lamina::core::kv_rows_span(arrays_[a], (size_t) heads(a), kMaxCells, kCell, 0, cells, held, host, st_));
        return spans;
    }
    bool kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host) override {
        ++copies;
        return lamina::core::kv_spans_queue(kv_spans(cells, held, host, to_host), to_host) &&
               cudaStreamSynchronize(st_) == cudaSuccess;
    }

private:
    uint8_t* at(int64_t a, int64_t h, int64_t c) const { return arrays_[a] + (h * kMaxCells + c) * kCell; }
    static uint8_t value(const std::vector<int64_t>& ids, int64_t a, int64_t h, int64_t c) {
        return (uint8_t) (ids[(size_t) c] * 31 + a * 7 + h * 3 + c);
    }
    void write(const std::vector<int64_t>& ids, int64_t lo, int64_t hi) {
        std::vector<uint8_t> row((size_t) ((hi - lo) * kCell));
        for (int64_t a = 0; a < kArrays; ++a)
            for (int64_t h = 0; h < heads(a); ++h) {
                for (size_t i = 0; i < row.size(); ++i) row[i] = value(ids, a, h, lo + (int64_t) i / kCell);
                cudaMemcpy(at(a, h, lo), row.data(), row.size(), cudaMemcpyHostToDevice);
            }
    }
    uint64_t state(int64_t pos) const {
        std::vector<uint8_t> row((size_t) (pos * kCell));
        uint64_t sum = 1469598103934665603ull;
        for (const int64_t a : {(int64_t) 0, kArrays - 1}) {
            cudaMemcpy(row.data(), at(a, 0, 0), row.size(), cudaMemcpyDeviceToHost);
            for (const uint8_t b : row) sum = (sum ^ b) * 1099511628211ull;
        }
        return sum;
    }
    cudaStream_t st_ = nullptr;
    uint8_t* arrays_[kArrays] = {};
};

std::vector<int64_t> conversation(int64_t seed, int64_t n) {
    std::vector<int64_t> ids((size_t) n);
    for (int64_t i = 0; i < n; ++i) ids[(size_t) i] = seed + i % 977;
    return ids;
}

void grow(std::vector<int64_t>& ids, int64_t n) {
    for (int64_t i = 0; i < n; ++i) ids.push_back(9000 + i);
}

}   // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("prompt_cache_swap_test: SKIPPED (no CUDA device)\n");
        return 77;
    }
    Fake c;
    std::vector<int64_t> a = conversation(1000, kShort), b = conversation(5000, kLong);
    uint8_t probe = 0;
    uint8_t* p = &probe;
    const bool swaps =
        lamina::core::kv_spans_swap_ready({lamina::core::kv_rows_span(nullptr, 1, 0, 1, 0, 1, 1, p, nullptr)});
    std::printf("switches %s\n", swaps ? "copy both ways at once" : "copy one way after the other");

    c.run(a);
    c.run(b);
    const int parked = c.copies;   // (the first park: nothing comes in)
    bool back = true, whole = true;
    for (int turn = 0; turn < 3; ++turn)
        for (std::vector<int64_t>* s : {&a, &b}) {
            const int64_t had = (int64_t) s->size();
            grow(*s, 10 + turn);
            back = c.run(*s) == had && back;
            whole = c.holds(*s) && whole;
        }
    check(back, "each conversation continues from its end");
    check(whole, "every cell as it was written, short for long and long for short");
    check(c.bad_states == 0, "the states match the cells they were saved with");
    check(c.copies - parked == (swaps ? 0 : 12), "a switch is one swap where the card copies both ways");

    std::vector<int64_t> d = conversation(7000, kLong);
    c.run(d, kStart);   // a checkpoint at the start another conversation shares
    c.run(a);           // d parked
    std::vector<int64_t> e(d.begin(), d.begin() + kStart);
    grow(e, 500);
    const int before = c.copies;
    check(c.run(e) == kStart && c.holds(e), "a borrowed start: its cells, then the borrower's");
    check(c.run(d) >= kStart && c.holds(d), "its lender back whole");
    check(c.run(a) > 0 && c.holds(a), "and the conversation parked for the borrower");
    check(c.copies - before == (swaps ? 0 : 6), "each of these a swap too");
    check(c.bad_states == 0, "the states match");
    std::printf("prompt_cache_swap_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
