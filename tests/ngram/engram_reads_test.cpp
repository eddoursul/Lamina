// tests/ngram/engram_reads_test.cpp - Hy4-flash's Engram rows read a chunk ahead (src/hy4/engram_reads.hpp) over a
// small table whose rows hold their numbers: every chunk's rows are the hash's whether they were named ahead or not,
// a chunk other than the named one gets its own, and a module's place is filled again only once it is idle.
#include "hy4/engram_reads.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>

using namespace lamina::hy4;

namespace {
constexpr int kVocab = 500, kChunk = 64, kDim = 96;
constexpr uint32_t kRows = 20000;
int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

Geometry geometry() {
    Geometry g;
    g.eng_layers = {1, 5, 9};
    g.ngram = 3;
    g.heads_per_ngram = 2;
    g.eng_dim = kDim;
    const size_t modules = g.eng_layers.size(), heads = (size_t) g.eng_heads();
    for (size_t i = 0; i < modules * (size_t) g.ngram; ++i) g.eng_mult.push_back(1000003 * (i + 1) + 7);
    for (size_t i = 0; i < modules * heads; ++i) {
        g.eng_prime.push_back(1009);
        g.eng_off.push_back(i * 1009);
    }
    for (int t = 0; t < kVocab; ++t) g.eng_map.push_back(t % 17 == 3 ? -1 : t);   // (some tokens have no rows)
    return g;
}

void make_table(const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    std::vector<uint32_t> row(kDim / 4);
    for (uint32_t r = 0; r < kRows; ++r) {
        for (uint32_t& v : row) v = r;
        f.write(reinterpret_cast<const char*>(row.data()), kDim);
    }
}

struct Bench {
    Geometry g = geometry();
    lamina::ngram::PleReader reader;
    std::vector<uint8_t> raw;
    explicit Bench(const std::string& path) : raw(g.eng_layers.size() * EngramReads::module_bytes(g, kChunk)) {
        std::string err;
        // (no rows kept in RAM: every chunk reads the file)
        check(reader.open(path, 0, kRows, 64, 0, err, true, kDim), err.c_str());
    }
};

/// The started chunk's rows, the T tokens that end `seq`: modules [lo, hi)'s (all by default) as engram_ids() names
/// them
bool chunk_right(Bench& b, EngramReads& reads, const std::vector<int32_t>& seq, int T, size_t lo = 0,
                 size_t hi = SIZE_MAX) {
    const size_t modules = b.g.eng_layers.size(), heads = (size_t) b.g.eng_heads();
    std::vector<uint32_t> ids(modules * heads);
    bool ok = true;
    for (size_t e = lo; e < std::min(hi, modules); ++e) {
        std::string err;
        const uint8_t* rows = reads.rows((int) e, err);
        if (rows == nullptr) {
            check(false, err.c_str());
            return false;
        }
        for (int t = 0; t < T; ++t) {
            engram_ids(b.g, seq, (int64_t) seq.size() - T + t, ids.data());
            for (size_t h = 0; h < heads; ++h) {
                uint32_t got[2];
                const uint8_t* row = rows + ((size_t) t * heads + h) * kDim;
                std::memcpy(&got[0], row, 4);
                std::memcpy(&got[1], row + kDim - 4, 4);
                ok = ok && got[0] == ids[e * heads + h] && got[1] == got[0];
            }
        }
        reads.done((int) e, [] {});
    }
    return ok;
}

std::vector<int32_t> tokens(int n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int32_t> t((size_t) n);
    for (int32_t& v : t) v = (int32_t) (rng() % (kVocab + 20)) - 10;   // (a few outside the vocabulary)
    return t;
}

void prompts(const std::string& path) {
    Bench b(path);
    EngramReads reads(b.g, b.reader, kChunk, b.raw.data());
    const std::vector<int32_t> text = tokens(kChunk * 4 + 9, 1);
    bool ok = true;
    std::vector<int32_t> seq;
    for (size_t at = 0; at < text.size(); at += kChunk) {
        const int T = (int) std::min<size_t>(kChunk, text.size() - at);
        const size_t end = at + (size_t) T;
        seq.assign(text.begin(), text.begin() + (ptrdiff_t) end);
        reads.start(seq, T, (int64_t) seq.size() - T);
        if (end < text.size()) reads.follow(text.data() + end, (int) std::min<size_t>(kChunk, text.size() - end));
        ok = ok && chunk_right(b, reads, seq, T);
    }
    check(ok, "a prompt's chunks read ahead have their rows");

    // one token at a time from an empty context: the hash's tokens before the chunk come from the chunks before
    ok = true;
    seq.clear();
    for (int i = 0; i < 6; ++i) {
        seq.push_back(text[(size_t) i]);
        reads.start(seq, 1, (int64_t) seq.size() - 1);
        reads.follow(text.data() + i + 1, 1);
        ok = ok && chunk_right(b, reads, seq, 1);
    }
    check(ok, "chunks of a token have their rows");

    // the same tokens at another position (the start of a context), then other tokens than the ones named
    seq.assign(text.begin() + 6, text.begin() + 7);
    reads.start(seq, 1, (int64_t) seq.size() - 1);
    check(chunk_right(b, reads, seq, 1), "a chunk at another position than the named one has its rows");
    reads.follow(text.data(), kChunk);
    seq = tokens(kChunk, 2);
    reads.start(seq, kChunk, (int64_t) seq.size() - kChunk);
    check(chunk_right(b, reads, seq, kChunk), "a chunk of other tokens than the named one has its rows");
    reads.follow(text.data(), kChunk);   // left unread: the destructor ends its reads
}

/// A prompt in two stages: each reads its layers' modules, the later one from its tokens and the few before them that
/// the hash reads; then one stage reads them all again
void stages(const std::string& path) {
    Bench b(path);
    const int modules = (int) b.g.eng_layers.size(), split = modules / 2;
    std::vector<uint8_t> raw((size_t) (modules - split) * EngramReads::module_bytes(b.g, kChunk));
    EngramReads first(b.g, b.reader, kChunk, b.raw.data()), later(b.g, b.reader, kChunk, raw.data());
    first.modules(0, split);
    later.modules(split, modules);
    const std::vector<int32_t> text = tokens(3 * kChunk, 5);
    bool ok = true;
    for (int at = 0; at < 3 * kChunk; at += kChunk) {
        const std::vector<int32_t> seq(text.begin(), text.begin() + at + kChunk);
        const std::vector<int32_t> end(text.begin() + std::max<int64_t>(0, at - (b.g.ngram - 1)),
                                       text.begin() + at + kChunk);
        first.start(seq, kChunk, at);
        later.start(end, kChunk, at);
        if (at < 2 * kChunk) {
            first.follow(text.data() + at + kChunk, kChunk);
            later.follow(text.data() + at + kChunk, kChunk);
        }
        ok = ok && chunk_right(b, first, seq, kChunk, 0, (size_t) split) &&
             chunk_right(b, later, seq, kChunk, (size_t) split);
    }
    check(ok, "two stages read their modules' rows");
    first.modules(0, modules);
    first.start(text, kChunk, 2 * kChunk);
    check(chunk_right(b, first, text, kChunk), "every module's rows again after a prompt in stages");
}

/// While a module's rows are in use (its idle not returned) the chunk after may not take their place
void waits_for_idle(const std::string& path) {
    Bench b(path);
    EngramReads reads(b.g, b.reader, kChunk, b.raw.data());
    const std::vector<int32_t> text = tokens(2 * kChunk, 3);
    std::vector<int32_t> seq(text.begin(), text.begin() + kChunk);
    reads.start(seq, kChunk, (int64_t) seq.size() - kChunk);
    reads.follow(text.data() + kChunk, kChunk);
    std::atomic<bool> release{false};
    std::string err;
    const uint8_t* rows = reads.rows(0, err);
    check(rows != nullptr, "the first module's rows are read");
    if (rows == nullptr) return;
    const std::vector<uint8_t> before(rows, rows + EngramReads::module_bytes(b.g, kChunk));
    reads.done(0, [&] {
        while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    check(std::memcmp(before.data(), rows, before.size()) == 0, "rows in use are not overwritten");
    release = true;
    for (int e = 1; e < (int) b.g.eng_layers.size(); ++e) {
        check(reads.rows(e, err) != nullptr, "the later modules' rows are read");
        reads.done(e, [] {});
    }
    reads.start(text, kChunk, (int64_t) text.size() - kChunk);
    check(chunk_right(b, reads, text, kChunk), "the chunk after has its rows");
}

void closed_reader() {
    const Geometry g = geometry();
    lamina::ngram::PleReader reader;
    std::vector<uint8_t> raw(g.eng_layers.size() * EngramReads::module_bytes(g, kChunk));
    EngramReads reads(g, reader, kChunk, raw.data());
    reads.start(tokens(kChunk, 4), kChunk, 0);
    std::string err;
    check(reads.rows(0, err) == nullptr && !err.empty(), "a table that cannot be read is reported");
}
}   // namespace

int main() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "lamina_engram_reads_test";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "table.bin").string();
    make_table(path);
    prompts(path);
    stages(path);
    waits_for_idle(path);
    closed_reader();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    if (failures == 0) std::printf("engram_reads_test: ok\n");
    return failures ? 1 : 0;
}
