// src/core/weights.cpp - the dense-weight loader.  See the header.
#include "lamina/core/weights.hpp"

#include "lamina/core/cuda_owners.hpp"

#include <cuda_runtime.h>
#include <cinttypes>

#include <algorithm>
#include <cstdio>
#include <vector>

namespace lamina::core {
namespace {

constexpr uint64_t CHUNK = 8ull << 20;   // 8 MiB per staging round
constexpr uint64_t kDefaultAlign = 256;

/// The arena's row alignment: the index's, or the default where it gives none
uint64_t align_of(const PackIndex& ix) { return ix.align > 0 ? ix.align : kDefaultAlign; }

/// The index's pool; false, with the reason, for an index that sizes no arena or has no rows
bool usable(const PackContents& pack, std::string& err) {
    const PackIndex& ix = pack.index();
    if (ix.pool > 0 && !ix.rows.empty()) return true;
    err = pack.where() + "'s index has no pool or no rows";
    return false;
}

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
    if (!usable(pack, err)) return false;
    const PackIndex& ix = pack.index();
    out = ix.pool;
    if (skip == nullptr) return true;
    const uint64_t a = align_of(ix);
    out = 0;
    for (const IndexRow& r : ix.rows)
        if (skip->count(r.name) == 0) out += (r.dst_bytes + a - 1) / a * a;
    return true;
}

bool WeightTable::load(const PackContents& pack, void* arena_base, uint64_t arena_bytes, std::string& err,
                       const std::set<std::string>* skip) {
    if (!usable(pack, err)) return false;
    std::vector<IndexRow> rows = pack.index().rows;
    uint64_t pool = pack.index().pool;
    // A skip set compacts the arena.  Kept rows are re-placed in index order at the index's
    // alignment; skipped rows keep their metadata and get no bytes.
    std::vector<bool> skipped(rows.size(), false);
    if (skip != nullptr) {
        const uint64_t a = align_of(pack.index());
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

    // the pinned staging buffer the rows cross the bus through: pinned because a 5 GB pageable upload spends its time
    // in the driver copying through a bounce buffer, and bounded by CHUNK rather than by the largest tensor
    HostAlloc stage;
    if (!stage.alloc(CHUNK, cudaHostAllocDefault)) {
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
        if (!upload(pack, r, dst_base + r.dst_off, stage, err)) return false;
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
