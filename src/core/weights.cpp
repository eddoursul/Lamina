// src/core/weights.cpp - the dense-weight loader.  See the header.
#include "lamina/core/weights.hpp"

#include <cuda_runtime.h>
#include <cinttypes>

#include <algorithm>
#include <cstdio>
#include <vector>

namespace lamina::core {
namespace {

constexpr uint64_t CHUNK = 8ull << 20;   // 8 MiB per staging round
constexpr uint64_t kDefaultAlign = 256;
/// An index row: name, kind (WeightKind), dense.bin offset and bytes, arena offset and bytes, ne0, ne1.
constexpr int kRowFields = 8;

struct IndexRow {
    std::string name;
    WeightKind kind = WeightKind::Native;
    uint64_t src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0;
    int64_t ne0 = 0, ne1 = 0;
};

/// index.txt's lines as `std::fgets` would give them (up to `cap - 1` bytes, through the newline).
class IndexLines {
public:
    explicit IndexLines(const std::string& text) : text_(&text) {}
    bool next(char* line, int cap) {
        if (at_ >= text_->size() || cap < 2) return false;
        size_t n = 0;
        while (n + 1 < (size_t) cap && at_ < text_->size()) {
            const char c = (*text_)[at_++];
            line[n++] = c;
            if (c == '\n') break;
        }
        line[n] = '\0';
        return true;
    }

private:
    const std::string* text_ = nullptr;
    size_t at_ = 0;
};

/// The header line "# align A pool P tensors T" into `align` and `pool`; false for another comment.
bool header(const char* line, int& align, uint64_t& pool) {
    unsigned long long p = 0;
    int a = 0, tensors = 0;
    if (std::sscanf(line, "# align %d pool %llu tensors %d", &a, &p, &tensors) != 3) return false;
    align = a;
    pool = p;
    return true;
}

/// One row of the index: the fields it parsed, -1 for a kind WeightKind does not have.  The format is space-separated
/// with no quoting; a name with a space in it would break the parse, which is why a row that does not parse whole is
/// REFUSED rather than taken as far as it went.
int parse_row(const char* line, IndexRow& r) {
    char name[256] = {0};
    int kind = -1;
    const int n = std::sscanf(line, "%255s %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNd64 " %" SCNd64,
                              name, &kind, &r.src_off, &r.src_bytes, &r.dst_off, &r.dst_bytes, &r.ne0, &r.ne1);
    r.name = name;
    if (n != kRowFields) return n;
    if (kind < (int) WeightKind::Native || kind > (int) WeightKind::F16) return -1;
    r.kind = (WeightKind) kind;
    return n;
}

bool pool_from(IndexLines& lines, const std::string& where, uint64_t& out, std::string& err,
               const std::set<std::string>* skip) {
    char line[1024];
    out = 0;
    uint64_t pool = 0, compact = 0;
    int align = 0;
    while (lines.next(line, sizeof line)) {
        if (line[0] == '#') {
            header(line, align, pool);
            continue;
        }
        IndexRow r;
        if (skip == nullptr || parse_row(line, r) != kRowFields || skip->count(r.name)) continue;
        const uint64_t a = align > 0 ? (uint64_t) align : kDefaultAlign;
        compact += (r.dst_bytes + a - 1) / a * a;
    }
    if (pool == 0) {
        err = "no '# align ... pool ...' header in " + where;
        return false;
    }
    out = skip ? compact : pool;
    return true;
}

/// The pinned staging buffer the rows cross the bus through: pinned because a 5 GB pageable upload spends its time
/// in the driver copying through a bounce buffer, and bounded by CHUNK rather than by the largest tensor.
struct Staging {
    void* p = nullptr;
    Staging() = default;
    Staging(const Staging&) = delete;   // (one owner of the buffer)
    Staging& operator=(const Staging&) = delete;
    ~Staging() {
        if (p) cudaFreeHost(p);
    }
};

/// `r`'s bytes from the pack to `dst` in the arena, CHUNK at a time through the pinned buffer `stage`.
bool upload(const PackContents& pack, const IndexRow& r, uint8_t* dst, void* stage, std::string& err) {
    for (uint64_t done = 0; done < r.src_bytes;) {
        const uint64_t n = std::min(CHUNK, r.src_bytes - done);
        if (!pack.read(r.src_off + done, (size_t) n, stage, err)) return false;
        if (cudaMemcpy(dst + done, stage, n, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cudaMemcpy failed for " + r.name;
            return false;
        }
        done += n;
    }
    return true;
}

}   // namespace

bool WeightTable::pool_bytes(const PackContents& pack, uint64_t& out, std::string& err,
                             const std::set<std::string>* skip) {
    IndexLines lines(pack.index_text());
    return pool_from(lines, pack.where() + "'s index.txt", out, err, skip);
}

bool WeightTable::load(const PackContents& pack, void* arena_base, uint64_t arena_bytes, std::string& err,
                       const std::set<std::string>* skip) {
    IndexLines lines(pack.index_text());

    uint64_t pool = 0;
    int align = 0;
    std::vector<IndexRow> rows;
    char line[1024];
    while (lines.next(line, sizeof line)) {
        if (line[0] == '#') {
            header(line, align, pool);
            continue;
        }
        IndexRow r;
        if (const int n = parse_row(line, r); n != kRowFields) {
            // A malformed index line is a WRONG BYTE OFFSET waiting to happen, and a wrong offset decodes to
            // a plausible weight.  Refuse loudly instead of loading the rows that happened to parse.
            err = "index.txt: could not parse a row (" + (n < 0 ? std::string("an unknown kind") : std::to_string(n)) +
                  " of " + std::to_string(kRowFields) + " fields)";
            return false;
        }
        rows.push_back(r);
    }

    if (pool == 0 || rows.empty()) {
        err = "index.txt has no header or no rows";
        return false;
    }
    // A skip set compacts the arena.  Kept rows are re-placed in index order at the index's
    // alignment; skipped rows keep their metadata and get no bytes.
    std::vector<bool> skipped(rows.size(), false);
    if (skip != nullptr) {
        const uint64_t a = align > 0 ? (uint64_t) align : kDefaultAlign;
        uint64_t at = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (skip->count(rows[i].name)) {
                skipped[i] = true;
                continue;
            }
            rows[i].dst_off = at;
            at += (rows[i].dst_bytes + a - 1) / a * a;
        }
        pool = at;
    }
    if (arena_bytes < pool) {
        err = "arena is " + std::to_string(arena_bytes) + " B but the index needs " + std::to_string(pool);
        return false;
    }
    for (size_t i = 0; i < rows.size(); ++i)   // (each row inside the pool: the arena holds no more)
        if (!skipped[i] && (rows[i].dst_off > pool || rows[i].dst_bytes > pool - rows[i].dst_off)) {
            err = rows[i].name + ": its bytes end past the index's pool of " + std::to_string(pool) + " B";
            return false;
        }

    Staging stage;
    if (cudaHostAlloc(&stage.p, CHUNK, cudaHostAllocDefault) != cudaSuccess) {
        err = "cudaHostAlloc for the staging buffer failed";
        return false;
    }
    uint8_t* dst_base = (uint8_t*) arena_base;
    table_.clear();
    for (size_t i = 0; i < rows.size(); ++i) {
        const IndexRow& r = rows[i];
        WeightRef wr;
        wr.bytes = r.dst_bytes;
        wr.ne0 = r.ne0;
        wr.ne1 = r.ne1;
        wr.kind = r.kind;
        if (skipped[i]) {   // another form serves it: its metadata, `data` null
            table_[r.name] = wr;
            continue;
        }
        if (r.kind == WeightKind::Native) {
            err = r.name + ": this pack holds the tensor only in its GGUF form (run with --native SHARD1)";
            return false;
        }
        if (r.src_bytes != r.dst_bytes) {
            err = r.name + ": " + std::to_string(r.src_bytes) + " B in dense.bin, " + std::to_string(r.dst_bytes) +
                  " B in the arena";
            return false;
        }
        if (!upload(pack, r, dst_base + r.dst_off, stage.p, err)) return false;
        wr.data = dst_base + r.dst_off;
        table_[r.name] = wr;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = "cudaDeviceSynchronize after the load failed";
        return false;
    }
    return true;
}

const WeightRef* WeightTable::find(const std::string& name) const {
    const auto it = table_.find(name);
    return it == table_.end() ? nullptr : &it->second;
}

}   // namespace lamina::core
