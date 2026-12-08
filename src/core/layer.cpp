// src/core/layer.cpp - the GDN layer, composed.  See the header for the operation order and its traps.
#include "lamina/core/layer.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/native_head.hpp"
#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/bf16_gemv.hpp"
#include "lamina/kernels/fused_gr.hpp"
#include "lamina/kernels/kv_q4.hpp"
#include "lamina/kernels/kv_q8.hpp"
#include "lamina/kernels/mrope.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/native_moe.hpp"
#include "lamina/kernels/native_qsa.hpp"
#include "lamina/kernels/native_qsa_indexer.hpp"
#include "lamina/kernels/native_rope.hpp"
#include "lamina/kernels/native_router.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/qsa_decode_attn.hpp"
#include "lamina/kernels/qsa_select.hpp"
#include "lamina/kernels/quantize_act.hpp"
#include "lamina/kernels/rope.hpp"
#include "lamina/kernels/shared_expert.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <vector>
namespace lamina::core {
namespace {
KvFormat g_kv_format = KvFormat::F16;
}
void qsa_set_kv_format(KvFormat f) { g_kv_format = f; }
KvFormat qsa_kv_format() { return g_kv_format; }
KvFormat qsa_draft_kv_format() { return g_kv_format == KvFormat::F16 ? KvFormat::F16 : KvFormat::Int8; }
// ================================ the QSA layers' state ================================
namespace {
using lamina::kernels::qsa_shapes;
using lamina::kernels::QsaShapes;
// a format's K/V arrays in the arena's order, as bytes per cell and KV head
std::vector<uint64_t> kv_row_bytes(KvFormat kv, uint64_t hd) {
    const uint64_t s8 = hd / lamina::kernels::KV_Q8_GROUP * 2, s4 = hd / lamina::kernels::KV_Q4_GROUP * 2;
    switch (kv) {
        case KvFormat::Int8: return {hd, hd, s8, s8};
        case KvFormat::Q4: return {hd / 2, hd / 2, s4, s4};
        case KvFormat::K8V4: return {hd, s8, hd / 2, s4};
        default: return {hd * 2, hd * 2};
    }
}

/// The state's K/V arrays of format `kv` at `a`, in kv_row_bytes' order; the other formats' pointers null.
void bind_kv_arrays(QsaState& st, KvFormat kv, const std::vector<uint8_t*>& a) {
    st.k_pool = st.v_pool = nullptr;
    st.k_q = st.v_q = nullptr;
    st.k_scale = st.v_scale = st.k_q4s = st.v_q4s = nullptr;
    st.k_q4 = st.v_q4 = nullptr;
    switch (kv) {
        case KvFormat::Int8:
            st.k_q = (int8_t*) a[0];
            st.v_q = (int8_t*) a[1];
            st.k_scale = (uint16_t*) a[2];
            st.v_scale = (uint16_t*) a[3];
            break;
        case KvFormat::Q4:
            st.k_q4 = a[0];
            st.v_q4 = a[1];
            st.k_q4s = (uint16_t*) a[2];
            st.v_q4s = (uint16_t*) a[3];
            break;
        case KvFormat::K8V4:
            st.k_q = (int8_t*) a[0];
            st.k_scale = (uint16_t*) a[1];
            st.v_q4 = a[2];
            st.v_q4s = (uint16_t*) a[3];
            break;
        default: st.k_pool = (uint16_t*) a[0]; st.v_pool = (uint16_t*) a[1];
    }
}

// ---- the elastic K/V (--kv-grow; after Niko1221/Strata 0.1.40): one VMM range per state, each pool array at a chunk
// boundary in it, mapped in whole pages from the first cell on (the page table is the identity).  A state's range holds
// its K/V arrays and the indexer's pooled keys; one more range holds the rotary tables (LAMINA_ROPE_TABLE=1), filled
// as they are mapped.
bool g_kv_elastic = false;
int64_t g_kv_elastic_init = 16384;
struct ElasticPool {
    VmmRange range;
    // each array's offset in the range (whole chunks), bytes per page, and bytes past its pages (the pooled keys' spare
    // rows: the row after the last block)
    std::vector<uint64_t> off, per_page, extra;
    int64_t n_pages = 0, page_size = 0;
    /// Writes array a's bytes [lo, hi) to `dst` as they are mapped; none: they are zeroed.
    std::function<bool(size_t a, uint64_t lo, uint64_t hi, uint8_t* dst)> fill;
    /// Appends an array (after n_pages is set).
    void add(uint64_t page_bytes, uint64_t extra_bytes = 0) {
        off.push_back(bytes());
        per_page.push_back(page_bytes);
        extra.push_back(extra_bytes);
    }
    /// The range's size: every array in whole chunks.
    uint64_t bytes() const {
        const uint64_t G = vmm_granularity();
        return off.empty() ? 0 : off.back() + ((uint64_t) n_pages * per_page.back() + extra.back() + G - 1) / G * G;
    }
};
std::vector<std::unique_ptr<ElasticPool>> g_pools;

int64_t pool_chunks(const ElasticPool& p, size_t a, int64_t pages) {
    const uint64_t G = vmm_granularity();
    return (int64_t) (((uint64_t) pages * p.per_page[a] + p.extra[a] + G - 1) / G);
}
/// Array a's bytes mapped from its start.
uint64_t pool_mapped_bytes(const ElasticPool& p, size_t a) {
    const uint64_t G = vmm_granularity();
    const int64_t c0 = (int64_t) (p.off[a] / G);
    const int64_t end = a + 1 < p.off.size() ? (int64_t) (p.off[a + 1] / G) : p.range.chunks();
    int64_t c = 0;
    while (c0 + c < end && p.range.mapped(c0 + c)) ++c;
    return std::min<uint64_t>((uint64_t) c * G, (uint64_t) p.n_pages * p.per_page[a] + p.extra[a]);
}
int64_t pool_pages(const ElasticPool& p, int64_t cells) {
    return std::min<int64_t>(p.n_pages, std::max<int64_t>((cells + p.page_size - 1) / p.page_size, 1));
}
/// Whole pages every array of the pool has mapped.
int64_t pool_pages_mapped(const ElasticPool& p) {
    int64_t pages = p.n_pages;
    for (size_t a = 0; a < p.off.size(); ++a) {
        const uint64_t m = pool_mapped_bytes(p, a);
        pages = std::min<int64_t>(pages, m < p.extra[a] ? 0 : (int64_t) ((m - p.extra[a]) / p.per_page[a]));
    }
    return pages;
}
int64_t g_fail_fill = 0;   // (qsa_kv_elastic_fail_fill) the clears and fills to go until one fails; 0: none

/// Whether a state of these shapes builds the rotary tables: only for the rope kernels that read them
/// (LAMINA_ROPE_TABLE=1, the rotary width a table serves: mrope.hpp)
bool rope_tables(const QsaShapes& s) {
    return lamina::kernels::rope_table_enabled() && s.n_rot == lamina::kernels::kRopeTableRot;
}

bool pool_grow(ElasticPool& p, int64_t cells, const std::function<VmmChunk()>& take) {
    const uint64_t G = vmm_granularity();
    const int64_t pages = pool_pages(p, cells);
    std::vector<std::vector<int64_t>> fresh(p.off.size());
    size_t most = 0;
    bool mapped_all = true;
    for (size_t a = 0; a < p.off.size() && mapped_all; ++a) {
        const int64_t c0 = (int64_t) (p.off[a] / G), c1 = c0 + pool_chunks(p, a, pages);
        for (int64_t c = c0; c < c1; ++c)
            if (!p.range.mapped(c)) fresh[a].push_back(c);
        if (fresh[a].empty()) continue;
        most = std::max(most, fresh[a].size());
        if (!p.range.map_range(c0, c1, take)) {
            std::fprintf(stderr, "lamina: the elastic K/V could not map %zu chunks (the driver has no VRAM left)\n",
                         fresh[a].size());
            mapped_all = false;   // what was mapped stays mapped, and a later growth skips it: cleared below too
        }
    }
    // what a chunk held before (another pool's cells, an expert) is not K/V: zeroed, as a new session is.  Or filled
    // (the rotary tables): the k-th new chunk of every array in turn, so cos's and sin's of one range follow each
    // other. One that cannot be is unmapped with every new chunk after it in that order: none counts as mapped (nor
    // does a later growth pass it over) while it holds what it held before.
    for (size_t k = 0; k < most; ++k)
        for (size_t a = 0; a < p.off.size(); ++a) {
            if (k >= fresh[a].size() || !p.range.mapped(fresh[a][k])) continue;
            uint8_t* dst = p.range.base() + (uint64_t) fresh[a][k] * G;
            const uint64_t lo = (uint64_t) fresh[a][k] * G - p.off[a];
            const bool fails = (g_fail_fill > 0 && --g_fail_fill == 0) ||
                               (p.fill ? !p.fill(a, lo, lo + G, dst) : cudaMemset(dst, 0, (size_t) G) != cudaSuccess);
            if (!fails) continue;
            std::fprintf(stderr, "lamina: the elastic K/V could not clear or fill a chunk: %s\n",
                         cudaGetErrorString(cudaGetLastError()));
            for (size_t k2 = k; k2 < most; ++k2)
                for (size_t a2 = k2 == k ? a : 0; a2 < p.off.size(); ++a2)
                    if (k2 < fresh[a2].size()) vmm_chunk_free(p.range.unmap(fresh[a2][k2]));
            return false;
        }
    return mapped_all;
}

int64_t kv_pages(int64_t cells, const QsaShapes& s) { return (cells + s.page_size - 1) / s.page_size; }
/// The indexer's pooled keys: a row per block of cells, and the spare's past the last
uint64_t pooled_floats(int64_t max_cells, const QsaShapes& s) {
    return (uint64_t) (max_cells / s.idx_block + 2) * (uint64_t) s.idx_dim;
}

/// The state's K/V arrays for `pages` pages, in kv_row_bytes' order
void carve_kv(Bump& b, const QsaShapes& s, int64_t pages, QsaState& st) {
    std::vector<uint8_t*> a;
    for (const uint64_t row : kv_row_bytes(st.kv, (uint64_t) s.head_dim))
        a.push_back(b.take<uint8_t>((uint64_t) pages * s.n_head_kv * s.page_size * row));
    bind_kv_arrays(st, st.kv, a);
}
/// The indexer's key tail, spare key and block position, and with `pooled` its pooled keys
void carve_indexer(Bump& b, const QsaShapes& s, int64_t max_cells, bool pooled, QsaState& st) {
    st.idx_tail = b.take<float>((uint64_t) (s.idx_block - 1) * s.idx_dim);
    st.idx_dead = b.take<float>((uint64_t) s.idx_dim);
    if (pooled) st.idx_pooled = b.take<float>(pooled_floats(max_cells, s));
    st.idx_block_pos = b.take<int32_t>(1);
}
/// A state's regions in its arena (a counting Bump: their bytes alone): the K/V arrays and the indexer's pooled keys
/// unless the K/V is elastic (in a range of its own), the page table, the indexer's other buffers, and with `rope` the
/// rotary tables
void carve_state(Bump& b, const QsaShapes& s, int64_t max_cells, bool rope, QsaState& st) {
    const int64_t pages = kv_pages(max_cells, s);
    if (!g_kv_elastic) carve_kv(b, s, pages, st);
    st.page_table = b.take<int32_t>((uint64_t) pages);
    carve_indexer(b, s, max_cells, !g_kv_elastic, st);
    if (rope) {
        st.cos_tab = b.take<float>((uint64_t) max_cells * (s.n_rot / 2));
        st.sin_tab = b.take<float>((uint64_t) max_cells * (s.n_rot / 2));
    }
}
/// A prompt state's regions (qsa_state_prompt_init): the K/V arrays for the pages from `first_page` on, the page table
/// for all of them, with `indexer` the indexer's buffers
void carve_prompt_state(Bump& b, const QsaShapes& s, int64_t max_cells, int64_t first_page, bool indexer,
                        QsaState& st) {
    const int64_t pages = kv_pages(max_cells, s);
    st.n_pages = std::max<int64_t>(pages - first_page, 1);
    st.max_cells = max_cells;
    carve_kv(b, s, st.n_pages, st);
    st.page_table = b.take<int32_t>((uint64_t) pages);
    if (indexer) carve_indexer(b, s, max_cells, true, st);
}

/// The elastic K/V of a state: its arrays, then the indexer's pooled keys (a row per idx_block cells, and the spare's
/// past the last), each at a chunk boundary of the state's own range, the first cells mapped
bool elastic_kv(const QsaShapes& s, int64_t pages, QsaState& st) {
    if (s.page_size % s.idx_block != 0) {
        std::fprintf(stderr, "lamina: the elastic K/V needs whole indexer blocks in a page\n");
        return false;
    }
    auto pool = std::make_unique<ElasticPool>();
    pool->n_pages = pages;
    pool->page_size = s.page_size;
    for (const uint64_t row : kv_row_bytes(st.kv, (uint64_t) s.head_dim))
        pool->add((uint64_t) s.n_head_kv * s.page_size * row);
    const uint64_t key = (uint64_t) s.idx_dim * 4;
    pool->add((uint64_t) (s.page_size / s.idx_block) * key, 2 * key);
    if (!pool->range.reserve(pool->bytes()) || !pool_grow(*pool, g_kv_elastic_init, [] { return (VmmChunk) 0; })) {
        std::fprintf(stderr, "lamina: the elastic K/V could not reserve or map its pools\n");
        return false;
    }
    std::vector<uint8_t*> a;
    for (const uint64_t o : pool->off) a.push_back(pool->range.base() + o);
    st.idx_pooled = (float*) a.back();
    a.pop_back();
    bind_kv_arrays(st, st.kv, a);
    st.kv_elastic = (int32_t) g_pools.size();
    g_pools.push_back(std::move(pool));
    return true;
}

/// The elastic rotary tables, cos and sin, in a range of their own: a chunk's positions built on the host as it is
/// mapped (pool_grow fills cos's chunk, then sin's of the same positions, which are built once)
bool elastic_rope(const QsaShapes& s, int64_t pages, QsaState& st) {
    auto pool = std::make_unique<ElasticPool>();
    pool->n_pages = pages;
    pool->page_size = s.page_size;
    const uint64_t row = (uint64_t) (s.n_rot / 2) * 4;
    pool->add((uint64_t) s.page_size * row);
    pool->add((uint64_t) s.page_size * row);
    pool->fill = [n_rot = (int) s.n_rot, sc = lamina::kernels::rope_scaling(), row, hc = std::vector<float>(),
                  hs = std::vector<float>(), at = ~0ull](size_t a, uint64_t lo, uint64_t hi, uint8_t* dst) mutable {
        if (lo != at) {
            hc.resize((size_t) ((hi - lo) / 4));
            hs.resize(hc.size());
            lamina::kernels::build_rope_table(n_rot, sc, (int) (hi / row), hc.data(), hs.data(), (int) (lo / row));
            at = lo;
        }
        return cudaMemcpy(dst, (a == 0 ? hc : hs).data(), (size_t) (hi - lo), cudaMemcpyHostToDevice) == cudaSuccess;
    };
    if (!pool->range.reserve(pool->bytes()) || !pool_grow(*pool, g_kv_elastic_init, [] { return (VmmChunk) 0; })) {
        std::fprintf(stderr, "lamina: the elastic rotary tables could not reserve or map their range\n");
        return false;
    }
    st.cos_tab = (float*) (pool->range.base() + pool->off[0]);
    st.sin_tab = (float*) (pool->range.base() + pool->off[1]);
    g_pools.push_back(std::move(pool));
    return true;
}

/// The rotary tables carved in the arena, BUILT ON THE HOST IN FLOAT64 and uploaded once: the reference computes its
/// frequencies in float64, and reproducing that on the device means double-precision pow/cos that need not agree with
/// the host's libm.  A table shorter than the sequence would have the rotation read past it.
bool upload_rope(const QsaShapes& s, int64_t max_cells, const QsaState& st) {
    std::vector<float> hc((size_t) max_cells * (s.n_rot / 2)), hs(hc.size());
    lamina::kernels::build_rope_table((int) s.n_rot, lamina::kernels::rope_scaling(), (int) max_cells, hc.data(),
                                      hs.data());
    if (cudaMemcpy(st.cos_tab, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(st.sin_tab, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess)
        return true;
    std::fprintf(stderr, "lamina: the rotary tables could not be uploaded\n");
    return false;
}

/// The page table of `pages` logical pages: page p at physical page p - first, the pages before `first` at the first
bool upload_page_table(int32_t* table, int64_t pages, int64_t first) {
    std::vector<int32_t> tab((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) tab[(size_t) i] = (int32_t) std::max<int64_t>(i - first, 0);
    if (cudaMemcpy(table, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess) return true;
    std::fprintf(stderr, "lamina: the K/V page table could not be uploaded\n");
    return false;
}
}   // namespace

void qsa_set_kv_elastic(bool enabled, int64_t init_cells) {
    g_kv_elastic = enabled && vmm_available();
    if (init_cells > 0) g_kv_elastic_init = init_cells;
}
bool qsa_kv_elastic() { return g_kv_elastic; }
int64_t qsa_kv_elastic_cells() {
    int64_t cells = std::numeric_limits<int64_t>::max();
    for (const auto& p : g_pools) cells = std::min<int64_t>(cells, pool_pages_mapped(*p) * p->page_size);
    return cells;
}
int64_t qsa_kv_elastic_need(int64_t cells) {
    const uint64_t G = vmm_granularity();
    int64_t n = 0;
    for (const auto& p : g_pools) {
        const int64_t pages = pool_pages(*p, cells);
        for (size_t a = 0; a < p->off.size(); ++a) {
            const int64_t c0 = (int64_t) (p->off[a] / G), c1 = c0 + pool_chunks(*p, a, pages);
            for (int64_t c = c0; c < c1; ++c) n += !p->range.mapped(c);
        }
    }
    return n;
}
bool qsa_kv_elastic_grow(int64_t cells, const std::function<VmmChunk()>& take) {
    for (auto& p : g_pools)
        if (!pool_grow(*p, cells, take)) return false;
    return cudaDeviceSynchronize() == cudaSuccess;
}
int64_t qsa_kv_elastic_shrink(int64_t cells, const std::function<void(VmmChunk)>& give) {
    const uint64_t G = vmm_granularity();
    int64_t n = 0;
    for (auto& p : g_pools) {
        const int64_t pages = pool_pages(*p, cells);
        for (size_t a = 0; a < p->off.size(); ++a) {
            const int64_t c0 = (int64_t) (p->off[a] / G), c1 = c0 + pool_chunks(*p, a, pages);
            const int64_t end = a + 1 < p->off.size() ? (int64_t) (p->off[a + 1] / G) : p->range.chunks();
            for (int64_t c = c1; c < end; ++c)
                if (const VmmChunk h = p->range.unmap(c)) {
                    give(h);
                    ++n;
                }
        }
    }
    return n;
}
uint64_t qsa_kv_elastic_mapped_bytes() {
    uint64_t n = 0;
    for (const auto& p : g_pools) n += (uint64_t) p->range.mapped_count() * vmm_granularity();
    return n;
}
uint64_t qsa_kv_elastic_full_bytes() {
    uint64_t n = 0;
    for (const auto& p : g_pools) n += (uint64_t) p->range.chunks() * vmm_granularity();
    return n;
}
void qsa_kv_elastic_release() { g_pools.clear(); }
void qsa_kv_elastic_fail_fill(int64_t n) { g_fail_fill = n; }
uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope, KvFormat kv) {
    const QsaShapes s = qsa_shapes(g);
    QsaState st;
    st.kv = kv;
    Bump count;
    carve_state(count, s, max_cells, with_rope && !g_kv_elastic && rope_tables(s), st);
    return count.used;
}
uint64_t qsa_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st, const QsaState* share_rope,
                        KvFormat kv) {
    const QsaShapes s = qsa_shapes(g);
    const int64_t pages = kv_pages(max_cells, s);
    const bool own_rope = share_rope == nullptr && rope_tables(s);
    st = QsaState{};
    st.kv = kv;
    st.n_pages = pages;
    st.max_cells = max_cells;
    Bump b;
    b.base = (uint8_t*) base;
    carve_state(b, s, max_cells, own_rope && !g_kv_elastic, st);
    if (g_kv_elastic && !elastic_kv(s, pages, st)) return 0;
    if (share_rope != nullptr) {
        st.cos_tab = share_rope->cos_tab;
        st.sin_tab = share_rope->sin_tab;
    } else if (own_rope && !(g_kv_elastic ? elastic_rope(s, pages, st) : upload_rope(s, max_cells, st))) {
        return 0;
    }
    // the page table starts as the IDENTITY, which is the simplest legal mapping and what a caller that does
    // not page at all wants.  A real allocator re-points it; only the appends and the readers resolve rows through it.
    return upload_page_table(st.page_table, pages, 0) ? b.used : 0;
}
std::vector<KvArray> qsa_kv_arrays(const QsaState& st, const ModelGeometry& g) {
    const uint64_t hd = (uint64_t) g.head_dim;
    const uint64_t s8 = hd / lamina::kernels::KV_Q8_GROUP * 2, s4 = hd / lamina::kernels::KV_Q4_GROUP * 2;
    std::vector<KvArray> a;
    auto add = [&](void* p, uint64_t row) {
        if (p != nullptr) a.push_back({p, row});
    };
    add(st.k_pool, hd * 2);
    add(st.v_pool, hd * 2);
    add(st.k_q, hd);
    add(st.v_q, hd);
    add(st.k_scale, s8);
    add(st.v_scale, s8);
    add(st.k_q4, hd / 2);
    add(st.v_q4, hd / 2);
    add(st.k_q4s, s4);
    add(st.v_q4s, s4);
    return a;
}
lamina::kernels::QsaAttnPools qsa_attn_pools(const QsaState& st) {
    lamina::kernels::QsaAttnPools p;
    p.page_table = st.page_table;
    switch (st.kv) {
        case KvFormat::Int8:
            p.k_q = st.k_q;
            p.v_q = st.v_q;
            p.k_scale = st.k_scale;
            p.v_scale = st.v_scale;
            break;
        case KvFormat::Q4:
            p.k_q4 = st.k_q4;
            p.v_q4 = st.v_q4;
            p.k_q4s = st.k_q4s;
            p.v_q4s = st.v_q4s;
            break;
        case KvFormat::K8V4:
            p.k_q = st.k_q;
            p.k_scale = st.k_scale;
            p.v_q4 = st.v_q4;
            p.v_q4s = st.v_q4s;
            break;
        default: p.k_pool = st.k_pool; p.v_pool = st.v_pool;
    }
    return p;
}
void qsa_kv_append_steps(const QsaState& st, const ModelGeometry& g, const int32_t* step, int step_stride,
                         const float* kcur, const float* vcur, int n_tok, void* stream) {
    using namespace lamina::kernels;
    const QsaShapes s = qsa_shapes(g);
    switch (st.kv) {
        case KvFormat::Int8:
            kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step, step_stride, kcur, vcur,
                               n_tok, s, stream);
            break;
        case KvFormat::Q4:
            kv_append_q4_steps(st.k_q4, st.k_q4s, st.v_q4, st.v_q4s, st.page_table, step, step_stride, kcur, vcur,
                               n_tok, s, stream);
            break;
        case KvFormat::K8V4:
            kv_append_q8_steps(st.k_q, nullptr, st.k_scale, nullptr, st.page_table, step, step_stride, kcur, vcur,
                               n_tok, s, stream, 1);
            kv_append_q4_steps(nullptr, nullptr, st.v_q4, st.v_q4s, st.page_table, step, step_stride, kcur, vcur, n_tok,
                               s, stream);
            break;
        default:
            for (int t = 0; t < n_tok; ++t)
                kv_append_step(st.k_pool, st.v_pool, st.page_table, step + (size_t) t * step_stride,
                               kcur + (size_t) t * g.n_head_kv * g.head_dim,
                               vcur + (size_t) t * g.n_head_kv * g.head_dim, s, stream);
    }
}
void qsa_state_zero(const QsaState& st, const ModelGeometry& g, void* stream) {
    const QsaShapes s = qsa_shapes(g);
    cudaStream_t cs = (cudaStream_t) stream;
    if (st.kv_elastic >= 0) {
        // an elastic state zeroes what is mapped, the K/V and the pooled keys (the rest is zeroed when it is mapped)
        const ElasticPool& p = *g_pools[(size_t) st.kv_elastic];
        for (size_t a = 0; a < p.off.size(); ++a)
            cudaMemsetAsync(p.range.base() + p.off[a], 0, (size_t) pool_mapped_bytes(p, a), cs);
    } else {
        const size_t rows = (size_t) st.n_pages * s.n_head_kv * s.page_size;
        for (const KvArray& a : qsa_kv_arrays(st, g)) cudaMemsetAsync(a.data, 0, rows * a.row_bytes, cs);
        if (st.idx_pooled != nullptr) cudaMemsetAsync(st.idx_pooled, 0, pooled_floats(st.max_cells, s) * 4, cs);
    }
    if (st.idx_tail == nullptr) return;   // (a prompt state without the indexer)
    cudaMemsetAsync(st.idx_tail, 0, (size_t) (s.idx_block - 1) * s.idx_dim * 4, cs);
    cudaMemsetAsync(st.idx_dead, 0, (size_t) s.idx_dim * 4, cs);
    cudaMemsetAsync(st.idx_block_pos, 0, sizeof(int32_t), cs);
}

uint64_t qsa_kv_cell_bytes(const ModelGeometry& g, KvFormat kv) {
    uint64_t n = 0;
    for (const uint64_t b : kv_row_bytes(kv, (uint64_t) g.head_dim)) n += b;
    return n * (uint64_t) g.n_head_kv;
}

uint64_t qsa_state_prompt_bytes(const ModelGeometry& g, int64_t max_cells, int64_t first_page, bool indexer,
                                KvFormat kv) {
    QsaState st;
    st.kv = kv;
    Bump count;
    carve_prompt_state(count, qsa_shapes(g), max_cells, first_page, indexer, st);
    return count.used;
}

uint64_t qsa_state_prompt_init(const ModelGeometry& g, int64_t max_cells, int64_t first_page, bool indexer, KvFormat kv,
                               void* base, QsaState& st, void* stream) {
    const QsaShapes s = qsa_shapes(g);
    st = QsaState{};
    st.kv = kv;
    Bump b;
    b.base = (uint8_t*) base;
    carve_prompt_state(b, s, max_cells, first_page, indexer, st);
    qsa_state_zero(st, g, stream);
    return upload_page_table(st.page_table, kv_pages(max_cells, s), first_page) ? b.used : 0;
}

// ================================ THE TWO ENDS OF A TOKEN ================================
bool embed_rows(const NativeEmbed& embed, const int32_t* tokens_dev, int64_t n, float* out_dev, void* stream,
                std::string& err) {
    if (n <= 0) return true;
    if (tokens_dev == nullptr || out_dev == nullptr) {
        err = "embed_rows: invalid tokens or output";
        return false;
    }
    embed.gather_dev(tokens_dev, n, out_dev, stream);
    return true;
}

}   // namespace lamina::core
