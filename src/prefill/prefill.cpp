// src/prefill/prefill.cpp - see include/lamina/prefill/prefill.hpp.
#include "lamina/prefill/prefill.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/core/layout.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/kernels/cvec.hpp"
#include "lamina/kernels/dequant_bf16.hpp"
#include "lamina/kernels/kv_q4.hpp"
#include "lamina/kernels/native_ple_postops.hpp"
#include "lamina/kernels/native_qsa_indexer.hpp"
#include "lamina/kernels/ngram.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/qsa_decode_attn.hpp"
#include "lamina/kernels/qsa_select.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/prefill/gemm.hpp"
#include "lamina/prefill/kernels.hpp"
#include "lamina/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace lamina::prefill {
namespace {

using Clock = std::chrono::steady_clock;
constexpr float EPS = 1e-6f;
static_assert(EPS == (float) lamina::core::kCompiledGeometry.rms_eps, "the model's RMS norm epsilon");

// The model's widths (core::ModelGeometry) by the names the prompt path's arithmetic uses: the residual stream N, its
// hc streams D = HC x N, the hyper-connections' rank LR, a token's K experts of NE, the GDN mixer's conv channels C,
// value width ZV and value heads HV, the attention's query and K/V heads NH and NKV of HD, the indexer's IQ heads of
// ID, the shared expert's width FF_SH; `shape` the compiled shape the kernels take (core::kCompiledShapes).
struct Dims {
    int64_t N, HC, D, LR, K, NE, C, ZV, HV, NH, NKV, HD, IQ, ID, FF_SH;
    int shape;
    explicit Dims(const core::ModelGeometry& g)
        : N(g.n_embd), HC(g.hc), D(g.hc * g.n_embd), LR(g.hc_lr), K(g.n_expert_used), NE(g.n_expert),
          C(g.ssm_conv_channels), ZV(g.ssm_value_dim), HV(g.ssm_v_heads), NH(g.n_head), NKV(g.n_head_kv),
          HD(g.head_dim), IQ(g.idx_q_heads), ID(g.idx_key_dim), FF_SH(g.n_ff_shexp), shape(core::compiled_shape(g)) {}
    /// A layer's quantized projections, dequantized to FP16 once for all its sub-chunks: the PLE key, or the mixer's
    /// (GDN: qkv, gate, out; QSA: q, k, v, out) and the shared expert's
    int64_t w16_max() const {
        return std::max(D * N, std::max(C + ZV + ZV, NH * 2 * HD + 2 * NKV * HD + NH * HD) * N + 3 * FF_SH * N);
    }
    /// The widest input a dense projection takes (MMQ's q8_1 rows): the GDN output's, the attention's, the residual's
    int64_t in_max() const { return std::max(N, std::max(ZV, NH * HD)); }
};

constexpr int64_t SUB = ExpertRunner::kInputPieceTokens;   // everything but the routed experts
constexpr int kMarkSlots = 2;        // set_marks: device buffers a layer's part leaves through, in turn
constexpr int64_t SEL_BATCH = 256;   // queries per block-score launch
constexpr int64_t SC = lamina::kernels::kStepCount;   // a position's QSA step record (int32 words)
// a hyper-connection read's up projection and mix in one kernel (gr_upmix) from this many tokens: bitwise the
// product + gr_mix_r pair wherever the product keeps K whole (gr_upmix_parity: every count up to a sub-chunk's on an
// RTX 3090 and an RTX 5070 Ti), and from here the faster of the two on both
constexpr int64_t UPMIX_MIN = 512;
constexpr size_t GEMM_WS = 32u << 20;   // the products' scratch: the partial sums of a K split

// Bump allocation from a region; without one it only counts (bytes_needed).
struct Alloc {
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    bool ok = true;
    template <typename T> T* take(size_t n) {
        const uint64_t bytes = ((uint64_t) n * sizeof(T) + 256 + 255) & ~255ull;
        T* p = base != nullptr ? (T*) (base + used) : nullptr;
        used += bytes;
        if (base != nullptr && used > cap) ok = false;
        return p;
    }
};

// The device buffers of one binding.
struct Bufs {
    uint16_t* w16 = nullptr;
    uint16_t* hc16 = nullptr;   // a layer's hyper-connection down and up matrices without a BF16 copy, dequantized
    void* gemm_ws = nullptr;
    // the chunk's: residual stream, the MoE's input (FP16) and output, the FFN half's injection, routing, steps, PLE
    // rows, the second GPU's sums and each helper's (FP16), its token ids
    float *R = nullptr, *bo_moe = nullptr, *inj_f = nullptr, *w = nullptr, *ple_emb = nullptr;
    uint16_t *mixed_h = nullptr, *sums = nullptr, *hsums[Prefill::kMaxHelpers] = {};
    int32_t *ids = nullptr, *steps = nullptr, *tok = nullptr;
    // a sub-chunk's: the mixer's BF16 input, its output, the mixer half's injection, a read's row scales
    uint16_t* mixed_bf = nullptr;
    float *bo = nullptr, *inj_a = nullptr, *rs = nullptr;
    // the union: what one step needs at a time
    float* emb = nullptr;
    float *xn = nullptr, *lo = nullptr, *gated = nullptr;
    uint16_t *xn16 = nullptr, *lo16 = nullptr;
    float *ple_kp = nullptr, *ple_key = nullptr, *ple_q = nullptr, *ple_gated = nullptr;
    float *qkv = nullptr, *z = nullptr, *ab = nullptr, *gate = nullptr, *beta = nullptr, *hbuf = nullptr, *y = nullptr;
    uint16_t* y_h = nullptr;
    float *Kc = nullptr, *Vc = nullptr, *Qf = nullptr, *q = nullptr, *idx_raw = nullptr, *q_idx = nullptr,
          *attn = nullptr, *sel_scores = nullptr;
    uint16_t* attn_h = nullptr;
    int32_t* sel_ids = nullptr;
    float *logits = nullptr, *sgate = nullptr, *sup = nullptr, *sg = nullptr;
    uint16_t* sh_h = nullptr;
    uint8_t* xq = nullptr;      // a dense projection's input rounded to q8_1 for MMQ
    uint8_t* local = nullptr;   // this GPU's expert runner
    uint64_t local_bytes = 0;
};

bool g_hc_q8 = false;   // set_hc_q8

// Chunks of T tokens: the chunk-long buffers, the sub-chunk ones, then the union of the steps a layer takes one after
// the other on the stream.  (Staging copies run ahead on a copy stream only while the routed experts run, after the
// host has waited for the stream, and the stream waits for them before the next step.)
Bufs layout(Alloc& a, const Dims& d, const lamina::kernels::cpu::ExpertLayout& xl, int64_t T, int64_t cap,
            int64_t max_blocks, bool offload, int helpers) {
    const int64_t N = d.N, HC = d.HC, D = d.D, LR = d.LR, K = d.K, NE = d.NE, C = d.C, ZV = d.ZV, HV = d.HV;
    const size_t t = (size_t) T, p = (size_t) std::min(T, SUB);
    Bufs b;
    b.w16 = a.take<uint16_t>((size_t) d.w16_max());
    if (g_hc_q8) b.hc16 = a.take<uint16_t>((size_t) (4 * LR * D));
    b.gemm_ws = a.take<uint8_t>(GEMM_WS);
    b.R = a.take<float>(t * D);
    b.mixed_h = a.take<uint16_t>(t * N);
    b.bo_moe = a.take<float>(t * N);
    b.inj_f = a.take<float>(t * HC);
    b.ids = a.take<int32_t>(t * K);
    b.tok = a.take<int32_t>(t);
    b.w = a.take<float>(t * K);
    b.steps = a.take<int32_t>(t * lamina::kernels::kStepCount);
    b.ple_emb = a.take<float>(t * N);
    b.sums = offload ? a.take<uint16_t>(t * N) : nullptr;   // read by the next layer's sub-chunks
    for (int h = 0; h < helpers; ++h) b.hsums[h] = a.take<uint16_t>(t * N);
    b.mixed_bf = a.take<uint16_t>(p * N);
    b.bo = a.take<float>(p * N);
    b.inj_a = a.take<float>(p * HC);
    b.rs = a.take<float>(p * HC);
    b.xq = a.take<uint8_t>(mmq::q8_bytes((int64_t) p, d.in_max()));   // the widest input
    const uint64_t u0 = a.used;
    uint64_t u1 = u0;
    auto next = [&] {
        u1 = std::max(u1, a.used);
        a.used = u0;
    };
    b.emb = a.take<float>(p * N);
    next();   // the hyper-connection read
    b.xn = a.take<float>(p * D);
    b.xn16 = a.take<uint16_t>(p * D);
    b.lo = a.take<float>(p * LR);
    b.lo16 = a.take<uint16_t>(p * LR);
    b.gated = a.take<float>(p * D);
    next();   // the PLE block
    b.ple_kp = a.take<float>(p * D);
    b.ple_key = a.take<float>(p * D);
    b.ple_q = a.take<float>(p * D);
    b.ple_gated = a.take<float>(p * D);
    next();   // GDN
    b.qkv = a.take<float>(p * C);
    b.z = a.take<float>(p * ZV);
    b.ab = a.take<float>(p * 2 * HV);
    b.gate = a.take<float>(p * HV);
    b.beta = a.take<float>(p * HV);
    b.hbuf = a.take<float>(p * C);
    b.y = a.take<float>(p * ZV);
    b.y_h = a.take<uint16_t>(p * ZV);
    next();   // QSA
    b.Kc = a.take<float>(p * (size_t) (d.NKV * d.HD));
    b.Vc = a.take<float>(p * (size_t) (d.NKV * d.HD));
    b.Qf = a.take<float>(p * (size_t) (d.NH * 2 * d.HD));
    b.q = a.take<float>(p * (size_t) (d.NH * d.HD));
    b.idx_raw = a.take<float>(p * (size_t) d.ID);
    b.q_idx = a.take<float>(p * (size_t) (d.IQ * d.ID));
    b.attn = a.take<float>(p * (size_t) (d.NH * d.HD));
    b.attn_h = a.take<uint16_t>(p * (size_t) (d.NH * d.HD));
    b.sel_ids = a.take<int32_t>(p * (size_t) cap);
    b.sel_scores = a.take<float>((size_t) SEL_BATCH * (size_t) max_blocks);
    next();   // the router and the shared expert
    b.logits = a.take<float>(p * NE);
    b.sgate = a.take<float>(p * (size_t) d.FF_SH);
    b.sup = a.take<float>(p * (size_t) d.FF_SH);
    b.sh_h = a.take<uint16_t>(p * (size_t) d.FF_SH);
    b.sg = a.take<float>(p);
    next();   // the routed experts
    b.local_bytes = ExpertRunner::bytes_needed(xl, T, NE, false, !offload);
    b.local = a.take<uint8_t>(b.local_bytes);
    next();
    a.used = u1;
    return b;
}

// K and V of T cells from pos0 ([T, n_head_kv, head_dim] each) into a state's pools, in its format (the decode append's
// arithmetic)
void append_kv(const core::QsaState& st, const float* Kr, const float* Vr, int64_t T, int64_t pos0,
               const lamina::kernels::QsaShapes& s, cudaStream_t cs) {
    using lamina::kernels::kv_append_q4_rows;
    const int64_t row = s.n_head_kv * s.head_dim;   // a cell's K (or V) floats
    switch (st.kv) {
        case core::KvFormat::Q4:
            kv_append_q4_rows(st.k_q4, st.k_q4s, st.v_q4, st.v_q4s, st.page_table, pos0, T, Kr, Vr, row, s, cs);
            break;
        case core::KvFormat::K8V4:
            kv_append(Kr, Vr, T, pos0, st.page_table, s.page_size, nullptr, nullptr, st.k_q, nullptr, st.k_scale,
                      nullptr, cs, 1);
            kv_append_q4_rows(nullptr, nullptr, st.v_q4, st.v_q4s, st.page_table, pos0, T, Kr, Vr, row, s, cs);
            break;
        default:
            kv_append(Kr, Vr, T, pos0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, cs);
    }
}

}   // namespace

struct Prefill::Impl {
    const core::WeightTable* wt = nullptr;
    const core::NativeEmbed* embed = nullptr;
    const core::ModelGeometry* g = nullptr;
    core::SessionState* ss = nullptr;
    core::ExpertSource* src = nullptr;
    const core::ExpertCache* cache = nullptr;
    const int32_t* host_res = nullptr;
    ExpertRunner* offload = nullptr;
    std::vector<ExpertRunner*> helpers;   // set_helpers: other GPUs' runners for the experts their caches hold
    int dev = 0;                          // its GPU
    bool host_in = true;   // a runner on another GPU takes the MoE input from host memory (ChunkRun::peer_runners)
    ExpertRunner local;
    int64_t max_chunk = 0, T = 0;   // T: the chunk the buffers are bound for
    lamina::kernels::QsaShapes s;
    int64_t cap = 0, max_blocks = 0;
    cudaStream_t cs = nullptr;
    // the second GPU's share, a sub-chunk at a time: the input goes out on `xfer`, the sums come back on `xsum`
    cudaStream_t xfer = nullptr, xsum = nullptr;
    cudaEvent_t ev_mixed = nullptr, ev_routed = nullptr;   // ev_routed: a layer's routing is in host memory
    std::vector<cudaEvent_t> ev_in, ev_piece;              // a sub-chunk's input is in host
                                                           // memory, its sums on this GPU
    std::vector<int32_t> order;                            // per layer its experts, the likeliest first (set_order)
    std::vector<uint32_t> routed;                          // per layer and expert: the routed
                                                           // entries since clear_routed
    Gemm gemm;
    std::unique_ptr<mmq::Context> mmq;   // the dense projections of 2048+ rows (null: no MMQ in this build)
    void* owned = nullptr;               // the buffers' own allocation (no region)
    uint64_t owned_bytes = 0;
    Bufs b;
    std::vector<std::pair<const void*, const uint16_t*>> w16_have;   // this layer's dequantized weights
    int64_t w16_used = 0;
    int32_t* ids_host = nullptr;   // pinned [max_chunk, K]
    float* w_host = nullptr;
    std::vector<int32_t> steps_host, cnt, off, entry_of;
    std::vector<int32_t> tok_host;   // a chunk's token ids, pageable (its copy is staged at once)
    // a layer's routed rows by runner (run_layer's passes): this GPU's in one; the second GPU's and each helper's in
    // two, the tokens of the first half and of the second
    ExpertPass local_pass, offload_pass[2], helper_pass[Prefill::kMaxHelpers][2];
    std::vector<int32_t> ahead;     // a layer's experts that stream, the likeliest first: copied ahead as they fit
    double shift = 0.0;             // set_shift
    std::vector<uint8_t> shifted;   // per expert of the layer: held here, computed by the second GPU (set_shift)
    std::vector<uint8_t> both;      // per expert of the layer: the second GPU's second pass reads it
    std::vector<int32_t> kept;      // the experts both of its passes read, in the first one's order
    // a chunk's PLE rows, read on a thread while the chunk before runs: two pinned buffers, their row indices
    float* ple_host[2] = {};
    std::vector<uint32_t> ple_rows[2];
    // set_layers: the layers run here; the first stage's residual out (a sub-chunk written, then landed in host
    // memory: the next chunk's embedding of that sub-chunk waits for it), the second stage's in
    int64_t first = 0, last = -1;
    SplitOut* out = nullptr;
    std::vector<cudaEvent_t> ev_written, ev_out;
    bool out_live = false;
    int run_end = -1;   // set_run_end: what out_end is told of a chunk (-1: whether it ends this run() call)
    std::vector<cudaEvent_t> in_ev;
    bool incremental_local = false;   // set_incremental
    TransferWindow transfer_window;
    cudaEvent_t transfer_start = nullptr, transfer_end = nullptr;
    // set_pacing: the sections of work queued on its GPU ahead of it (0: as fast as the host goes), an event a section
    int pacing = 0;
    std::vector<cudaEvent_t> pace_ev;
    uint64_t pace_at = 0;
    // set_checkpoint: the position and buffer the next run fills, its copies' stream, the event they wait for, and
    // whether one failed
    int64_t ck_pos = -1;
    void* ck_host = nullptr;
    cudaStream_t ck_s = nullptr;
    cudaEvent_t ck_ev = nullptr;
    bool ck_failed = false;
    // set_marks: the checkpoints inside the next run (positions ascending)
    std::vector<std::pair<int64_t, void*>> marks;
    cudaEvent_t mk_ev = nullptr;            // a part is in its device buffer (the copy out waits for it)
    cudaEvent_t mk_free[kMarkSlots] = {};   // each device buffer's last copy out has landed
    bool mk_used[kMarkSlots] = {};
    int mk_next = 0;
    // reserve_marks: the device buffers, kMarkSlots of mk_slot bytes, from the VRAM the engine leaves free (the
    // prompt's loans and the expert cache stay as they are)
    uint8_t* mk_ring = nullptr;
    uint64_t mk_slot = 0;
    bool mk_failed = false;
};

Prefill::Prefill() : impl_(new Impl) {}
Prefill::~Prefill() {
    if (!impl_) return;
    Impl& m = *impl_;
    if (m.cs) cudaStreamSynchronize(m.cs);
    if (m.xfer) cudaStreamSynchronize(m.xfer);
    if (m.xsum) cudaStreamSynchronize(m.xsum);
    if (m.ck_s) cudaStreamSynchronize(m.ck_s);
    if (m.transfer_start) cudaEventDestroy(m.transfer_start);
    if (m.transfer_end) cudaEventDestroy(m.transfer_end);
    if (m.ev_mixed) cudaEventDestroy(m.ev_mixed);
    if (m.ev_routed) cudaEventDestroy(m.ev_routed);
    if (m.ck_ev) cudaEventDestroy(m.ck_ev);
    if (m.mk_ev) cudaEventDestroy(m.mk_ev);
    if (m.mk_ring) cudaFree(m.mk_ring);
    for (cudaEvent_t e : m.mk_free)
        if (e) cudaEventDestroy(e);
    if (m.ck_s) cudaStreamDestroy(m.ck_s);
    for (auto* v : {&m.ev_in, &m.ev_piece, &m.ev_written, &m.ev_out, &m.pace_ev})
        for (cudaEvent_t e : *v)
            if (e) cudaEventDestroy(e);
    if (m.xfer) cudaStreamDestroy(m.xfer);
    if (m.xsum) cudaStreamDestroy(m.xsum);
    for (float* h : m.ple_host)
        if (h) cudaFreeHost(h);
    if (m.ids_host) cudaFreeHost(m.ids_host);
    if (m.w_host) cudaFreeHost(m.w_host);
    if (m.owned) cudaFree(m.owned);
}

bool Prefill::init(const core::WeightTable& wt, const core::NativeEmbed& embed, const core::ModelGeometry& g,
                   core::SessionState& ss, core::ExpertSource* src, const core::ExpertCache* cache,
                   const int32_t* host_res, int64_t max_chunk, void* stream, ExpertRunner* offload, std::string& err) {
    Impl& m = *impl_;
    m.wt = &wt;
    m.embed = &embed;
    m.g = &g;
    m.ss = &ss;
    m.src = src;
    m.cache = cache;
    m.host_res = host_res;
    m.offload = offload;
    m.max_chunk = max_chunk;
    m.cs = (cudaStream_t) stream;
    const Dims d(g);
    if (d.shape < 0 || ss.k != d.K) {
        err = "prefill: a geometry the kernels are not compiled for";
        return false;
    }
    const int64_t K = d.K, NE = d.NE, N = d.N;
    m.s = lamina::kernels::qsa_shapes(g);
    m.cap = lamina::kernels::qsa_selection_width(lamina::kernels::kTopkMaxCells, m.s);
    m.max_blocks = ss.qsa_states[0].max_cells / m.s.idx_block + 2;
    m.ev_in.assign((size_t) ((max_chunk + SUB - 1) / SUB), nullptr);
    m.ev_piece.assign(m.ev_in.size(), nullptr);
    m.ev_written.assign(m.ev_in.size(), nullptr);
    m.ev_out.assign(m.ev_in.size(), nullptr);
    m.pace_ev.assign(m.pacing > 0 ? (size_t) m.pacing + 2 : 0, nullptr);
    bool pieces = true;
    for (auto* v : {&m.ev_in, &m.ev_piece, &m.ev_written, &m.ev_out, &m.pace_ev})
        for (cudaEvent_t& e : *v)
            pieces = pieces && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
    if (!pieces || cudaEventCreate(&m.transfer_start) != cudaSuccess ||
        cudaEventCreate(&m.transfer_end) != cudaSuccess ||
        cudaStreamCreateWithFlags(&m.xfer, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&m.xsum, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&m.ck_s, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&m.ck_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&m.mk_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&m.mk_free[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&m.mk_free[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&m.ev_mixed, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&m.ev_routed, cudaEventDisableTiming) != cudaSuccess ||
        cudaHostAlloc((void**) &m.ids_host, (size_t) max_chunk * K * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &m.w_host, (size_t) max_chunk * K * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "prefill: streams, events and pinned routing buffers";
        return false;
    }
    const size_t T = (size_t) max_chunk;
    m.steps_host.resize(T * lamina::kernels::kStepCount);
    m.routed.assign((size_t) (g.n_layers * NE), 0);
    m.cnt.resize(NE);
    m.off.resize(NE + 1);
    m.entry_of.resize(T * K);
    for (int i = 0; i < 2 && m.first <= g.ple_layer; ++i) {   // (a later stage never runs the PLE block: set_layers
                                                              // first)
        m.ple_rows[i].resize(T * lamina::kernels::PLE_N_HEADS);
        if (cudaHostAlloc((void**) &m.ple_host[i], T * N * 4, cudaHostAllocDefault) != cudaSuccess) {
            err = "prefill: pinned PLE row buffers";
            return false;
        }
    }
    int dev = 0;
    cudaGetDevice(&dev);
    m.dev = dev;
    if (mmq::built()) m.mmq = std::make_unique<mmq::Context>();
    m.gemm.init(stream);
    return m.local.init(dev, dev, stream, src, cache, host_res, NE, max_chunk, offload == nullptr, err);
}

void set_hc_q8(bool on) { g_hc_q8 = on; }

void Prefill::set_order(std::vector<int32_t> order) { impl_->order = std::move(order); }
void Prefill::set_shift(double fraction) { impl_->shift = std::min(1.0, std::max(0.0, fraction)); }
void Prefill::set_helpers(const std::vector<ExpertRunner*>& helpers) {
    Impl& m = *impl_;
    m.helpers.assign(helpers.begin(), helpers.begin() + std::min<size_t>(helpers.size(), (size_t) kMaxHelpers));
    // one host copy of the input for every runner on another GPU
    uint16_t* in = m.offload ? m.offload->host_input() : m.helpers.empty() ? nullptr : m.helpers[0]->host_input();
    for (ExpertRunner* h : m.helpers) h->set_host_input(in);
}
const std::vector<uint32_t>& Prefill::routed() const { return impl_->routed; }
void Prefill::clear_routed() { std::fill(impl_->routed.begin(), impl_->routed.end(), 0u); }
void Prefill::add_routed(const std::vector<uint32_t>& counts) {
    std::vector<uint32_t>& r = impl_->routed;
    for (size_t i = 0; i < r.size() && i < counts.size(); ++i) r[i] += counts[i];
}
void Prefill::set_layers(int64_t first, int64_t last, SplitOut* out) {
    Impl& m = *impl_;
    m.first = first;
    m.last = last;
    m.out = out;
    m.out_live = false;
}
void Prefill::set_pacing(int sections) { impl_->pacing = std::max(0, sections); }
void Prefill::set_checkpoint(int64_t pos, void* host) {
    Impl& m = *impl_;
    m.ck_pos = host != nullptr ? pos : -1;
    m.ck_host = host;
    m.ck_failed = false;
}
bool Prefill::reserve_marks() {
    Impl& m = *impl_;
    if (m.mk_ring != nullptr) return true;
    if (m.mk_failed) return false;
    m.mk_slot = core::session_ckpt_layer_bytes(*m.g);
    if (cudaMalloc(&m.mk_ring, (size_t) (kMarkSlots * m.mk_slot)) != cudaSuccess) {
        (void) cudaGetLastError();
        m.mk_ring = nullptr;
        m.mk_failed = true;
        std::fprintf(stderr, "lamina: no VRAM for checkpoints inside a prompt's run (%llu MiB): none are taken\n",
                     (unsigned long long) (kMarkSlots * m.mk_slot) >> 20);
        return false;
    }
    return true;
}
bool Prefill::set_marks(std::vector<std::pair<int64_t, void*>> marks) {
    Impl& m = *impl_;
    m.marks = std::move(marks);
    m.marks.erase(std::remove_if(m.marks.begin(), m.marks.end(), [](const auto& k) { return k.second == nullptr; }),
                  m.marks.end());
    m.ck_failed = false;
    if (!m.marks.empty() && !reserve_marks()) {
        m.marks.clear();
        return false;
    }
    return true;
}
bool Prefill::checkpoint_wait() {
    Impl& m = *impl_;
    const bool ok = !m.ck_failed && cudaStreamSynchronize(m.ck_s) == cudaSuccess;
    m.ck_host = nullptr;
    m.ck_pos = -1;
    m.marks.clear();
    for (bool& u : m.mk_used) u = false;
    return ok;
}
void Prefill::set_transfer(TransferPolicy policy) { impl_->local.set_transfer(policy); }

void Prefill::set_incremental(bool on) {
    impl_->incremental_local = on;
    impl_->local.set_incremental(on);
}
float* Prefill::residual() const { return impl_->b.R; }
void Prefill::set_in_events(const cudaEvent_t* ev, int64_t n) { impl_->in_ev.assign(ev, ev + n); }
void Prefill::set_run_end(bool run_end) { impl_->run_end = run_end ? 1 : 0; }
const core::NativeEmbed& Prefill::embed() const { return *impl_->embed; }
bool Prefill::out_gone(const cudaEvent_t*& gone, std::string& err) {
    Impl& m = *impl_;
    gone = nullptr;
    if (!m.out_live || m.out == nullptr) return true;
    if (!m.out->pulls()) {
        gone = m.ev_out.data();
        return true;
    }
    return m.out->out_taken(gone, err);
}

uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const lamina::kernels::cpu::ExpertLayout& xl,
                               const core::SessionState& ss, int64_t chunk, bool offload, int helpers) {
    const lamina::kernels::QsaShapes s = lamina::kernels::qsa_shapes(g);
    Alloc a;
    layout(a, Dims(g), xl, chunk, lamina::kernels::qsa_selection_width(lamina::kernels::kTopkMaxCells, s),
           ss.qsa_states[0].max_cells / s.idx_block + 2, offload, std::min(helpers, kMaxHelpers));
    return a.used;
}

uint64_t Prefill::bytes_for(int64_t chunk) const {
    const Impl& m = *impl_;
    Alloc a;
    layout(a, Dims(*m.g), m.src->layout(), chunk, m.cap, m.max_blocks, m.offload != nullptr,
           (int) m.helpers.size());   // as bind carves them
    return a.used + (m.offload == nullptr ? m.local.prefetch_area(chunk, nullptr) : 0);
}

bool Prefill::bind(void* region, uint64_t bytes, int64_t chunk, std::string& err) {
    Impl& m = *impl_;
    if (region == nullptr) {   // its own buffers, allocated once for the longest chunk, carved for this one
        if (m.owned == nullptr) {
            // (with room for every helper: set_helpers may come after the first bind)
            const uint64_t need =
                bytes_needed(*m.g, m.src->layout(), *m.ss, m.max_chunk, m.offload != nullptr, kMaxHelpers);
            if (cudaMalloc(&m.owned, need) != cudaSuccess) {
                m.owned = nullptr;
                err = "prefill: " + std::to_string(need >> 20) + " MiB of device buffers";
                return false;
            }
            m.owned_bytes = need;
        }
        region = m.owned;
        bytes = m.owned_bytes;
    }
    if (chunk <= 0 || chunk > m.max_chunk) {
        err =
            "prefill: a chunk of " + std::to_string(chunk) + " tokens (set up for " + std::to_string(m.max_chunk) + ")";
        return false;
    }
    Alloc a;
    a.base = (uint8_t*) region;
    a.cap = bytes;
    m.b = layout(a, Dims(*m.g), m.src->layout(), chunk, m.cap, m.max_blocks, m.offload != nullptr,
                 (int) m.helpers.size());
    if (!a.ok) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
    m.gemm.set_buffers(nullptr, 0, m.b.gemm_ws, GEMM_WS);
    // the rest of a lent region takes this GPU's prefetched experts (outside the union: copies run beside the steps)
    const bool area = region != m.owned && bytes > a.used;
    if (!m.local.bind(m.b.local, m.b.local_bytes, chunk, err, area ? (uint8_t*) region + a.used : nullptr,
                      area ? bytes - a.used : 0))
        return false;
    m.T = chunk;
    return true;
}

namespace {

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
// `data`: the weights in BF16 when the table holds none (null: its own)
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy = 0, const uint16_t* data = nullptr) {
    if (data == nullptr) data = (const uint16_t*) w->data;
    if (w->kind != core::WeightKind::Bf16InF32 || !data) {
        err = "prefill: " + name + " is not a resident BF16 tensor";
        return false;
    }
    gm.bf16(X, data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy);
    return true;
}
// whether a served projection reads its input in BF16 (a BF16 matrix), else in FP16 (native_proj)
bool bf16_in(const core::WeightRef* w) { return w->native_type == GgmlType::BF16; }

// A chunk's PLE rows (one batched SSD request) on a thread: the first chunk's while its layer 0 runs, each next
// chunk's while the one before runs; waited for before the PLE block at layer 1
struct PleRead {
    std::thread th;
    bool ok = true;
    std::string err;
    bool wait(std::string& e) {
        if (th.joinable()) th.join();
        if (!ok) e = err;
        return ok;
    }
    ~PleRead() {
        if (th.joinable()) th.join();
    }
};

}   // namespace

// One run() call: its chunks in order, each through the layers [L0, L1) this path runs, then the draft layer's K/V.
// Its members are the call's state, the chunk's and the layer's; its methods are a chunk's steps, which run(),
// chunk() and layer() call in order.  Under WDDM the host's calls reach a GPU in the order they are made, whatever the
// stream (pace()): a call moved from one step to another changes what the GPUs overlap.
class Prefill::ChunkRun : Dims {
public:
    ChunkRun(Prefill& owner, const int64_t* ids, int64_t count, int64_t start, std::string& error);
    ~ChunkRun();
    ChunkRun(const ChunkRun&) = delete;
    ChunkRun& operator=(const ChunkRun&) = delete;
    /// The chunks in order; false, with `err` set, at the first step that fails, or "cancelled" where should_stop
    /// ends the run between chunks (processed() and stopped() then say so).
    bool run();

private:
    // a chunk, and its layers
    bool chunk();
    bool residual_in(int64_t t0, int64_t P);
    bool ffn_write(int64_t t0, int64_t P, const float* norm);
    bool layer(int64_t l);
    bool chunk_end();
    bool draft_pass();
    // a layer's steps
    bool copy_ahead(int64_t l);
    int helper_of(int64_t l, int32_t e) const;
    bool ple_block();
    bool sub_chunk(int64_t l, const core::LayerView& v, bool qsa, int64_t t0);
    bool hc_read(const core::LayerView& v, int half, int64_t t0);
    bool gdn_mixer(int64_t l, const core::LayerView& v, int64_t t0);
    bool qsa_mixer(int64_t l, const core::LayerView& v, int64_t t0);
    bool router(const core::LayerView& v, int64_t t0);
    void peer_runners();
    bool routing_wait();
    void stage_inputs();
    bool group(int64_t l);
    void split_passes(int64_t l);
    bool run_experts(int64_t l);
    bool helpers_run(int64_t l, int pass, int64_t t_begin, int64_t t_end);
    void moe_out();
    void checkpoint(int64_t l);
    // what the steps share
    const uint16_t* w16(int type, const void* blocks, int64_t rows, int64_t cols);
    bool native_proj(const core::WeightRef* w, const uint16_t* X, float* Y, int64_t P, const std::string& name);
    void new_layer();
    void pace();
    void mark(int section);
    void mark_copy(int64_t pos, void* host, int64_t l, int what);
    void by_marks(int64_t at, int64_t P, int64_t l, int what, const std::function<void(int64_t, int64_t)>& step);
    void ple_start(int64_t c, int buf);

    Prefill& pf;
    Impl& m;
    const Bufs& b;
    const core::ModelGeometry& g;
    core::SessionState& ss;
    const lamina::kernels::QsaShapes& s;
    const int64_t* const tokens;   // positions [pos0, pos0 + n), and with a draft layer tokens[n]
    const int64_t n, pos0;
    std::string& err;
    const Clock::time_point t_start;
    const uint64_t gdn_floats;                     // a GDN layer's state: the recurrence's, then the convolution's
    int32_t prev[2];                               // the two tokens before the next chunk (ss.ple_prev's)
    std::vector<std::pair<int, cudaEvent_t>> ev;   // --prefill-profile: the chunk's events (mark())
    bool paced_ok = true;                          // pace(): false once a wait failed (`err` says why)
    // set_layers: [L0, L1) here; the draft layer's K/V with the last layer
    const int64_t L0, L1;
    core::MtpDrafter* const drafter;
    std::vector<std::pair<int64_t, void*>> marks;   // set_marks: those inside this run
    const core::MtpPromptKv dk;                     // the draft layer's weights and cells
    // the experts this GPU's cache lacks stream to the second GPU (or here): the likeliest are copied ahead while the
    // dense steps run (the second GPU's a piece at a time, routing_wait())
    ExpertRunner* const streamer;
    PleRead ple_read;
    int32_t pa[2];   // the rows' tokens before the next chunk to read
    int ple_cur = 0;
    const bool ple_on;   // the PLE block runs here, at its layer (g.ple_layer)
    // the chunk: tokens [c0, c0 + T) at positions from p0
    int64_t c0 = 0, T = 0, p0 = 0;
    // a first stage that hands its residual on: the events its last chunk's rows had gone out at (out_gone), which
    // this chunk's rows wait for before they take their place (null: none)
    const cudaEvent_t* gone = nullptr;
    // a layer's FFN write, deferred to the sub-chunk that reads its rows next (ffn_write), with that layer's control
    // vector (core/control_vector.hpp) after the write
    bool pending = false;
    const float* pending_cv = nullptr;
    int64_t qsa_index = 0, gdn_index = 0;   // from L0: the session state holds the layers from L0 on
    // the layer's, for its sub-chunks: the router's and the shared expert's weights, the hyper-connection matrices
    // kept only in 8 bits, in BF16 for it ([half][down, up]; null: the table's own), a mark's part of it at its mixer
    // (layer 1's PLE history with it where no PLE block ran)
    const core::WeightRef *wr = nullptr, *wgi = nullptr, *wsg = nullptr, *wsu = nullptr, *wsd = nullptr;
    const uint16_t* hc16[2][2] = {};
    int mark_what = 0;
    // its routed experts: the sub-chunks whose FFN input has gone on to the other GPUs (k_in of n_sub) and a copy's
    // error (stage_inputs), the token where the second GPU's second pass starts (split_passes)
    int64_t n_sub = 0, k_in = 0, th = 0;
    cudaError_t in_err = cudaSuccess;
};

bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    if (impl_->T <= 0) {
        err = "prefill: no buffers bound";
        return false;
    }
    return ChunkRun(*this, tokens, n, pos0, err).run();
}

Prefill::ChunkRun::ChunkRun(Prefill& owner, const int64_t* ids, int64_t count, int64_t start, std::string& error)
    : Dims(*owner.impl_->g), pf(owner), m(*owner.impl_), b(m.b), g(*m.g), ss(*m.ss), s(m.s), tokens(ids), n(count),
      pos0(start), err(error), t_start(Clock::now()),
      gdn_floats((uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                 (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1)),
      prev{ss.ple_prev[0], ss.ple_prev[1]}, L0(m.first), L1(m.last < 0 ? g.n_layers : m.last),
      drafter(L1 == g.n_layers ? owner.draft : nullptr), dk(drafter == nullptr ? core::MtpPromptKv{}
                                                            : owner.draft_kv   ? *owner.draft_kv
                                                                               : drafter->prompt_kv()),
      streamer(m.offload ? m.offload : &m.local), pa{prev[0], prev[1]},
      ple_on(ss.ple.ready() && L0 <= g.ple_layer && g.ple_layer < L1) {
    m.local.set_pace(m.pacing > 0 ? std::function<bool()>([this] {
        pace();
        return paced_ok;
    })
                                  : nullptr);
    for (const auto& k : m.marks)
        if (k.first > pos0 && k.first < pos0 + n) marks.push_back(k);
    if (m.mk_ring == nullptr) marks.clear();   // (set_marks took none)
}

// The local runner's pacing hook cleared; the profile's events of a chunk the run failed in, which its end did not
// destroy, destroyed (the engine may run in the server's process, which runs another engine after a failed request)
Prefill::ChunkRun::~ChunkRun() {
    m.local.set_pace(nullptr);
    for (const auto& e : ev) cudaEventDestroy(e.second);
}

bool Prefill::ChunkRun::run() {
    if (drafter != nullptr && (!dk.norm_emb || !dk.norm_hidden || !dk.fc_emb || !dk.fc_hidden || !dk.hc_norm ||
                               !dk.hc_down || !dk.hc_up || !dk.k_proj || !dk.v_proj || !dk.k_norm || !dk.kv)) {
        err = "prefill: a draft layer weight is missing";
        return false;
    }
    if (ple_on && n > 0) ple_start(0, 0);
    peer_runners();
    if (L0 > 0 && (int64_t) m.in_ev.size() < (std::min(m.T, n) + SUB - 1) / SUB) {
        err = "prefill: the second stage's residual has no events";
        return false;
    }

    static const bool trace = std::getenv("LAMINA_TRACE") != nullptr;
    pf.processed_ = 0;
    pf.stopped_ = false;
    for (; c0 < n; c0 += m.T) {
        if (pf.should_stop && pf.should_stop()) break;   // the chunks before stay: `prev` and the state hold them
        if (trace) {
            std::fprintf(stderr, "lamina trace: prompt chunk %lld of %lld\n", (long long) c0, (long long) n);
            std::fflush(stderr);
        }
        if (!chunk()) return false;
    }
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (m.transfer_window.finish()) {
        streamer->set_overlap(m.transfer_window.us_per_token);
        std::fprintf(stderr, "lamina: prompt dense window %.2f us/token, layers %lld-%lld (next binding)\n",
                     m.transfer_window.us_per_token, (long long) L0, (long long) L1 - 1);
    }
    pf.stats_.experts_streamed = m.local.experts_streamed;
    pf.stats_.experts_prefetched = m.local.experts_prefetched;
    pf.stats_.experts_resident = m.local.experts_resident;
    pf.stats_.ms_experts_host = m.local.ms_host;
    pf.stats_.ms_total += core::ms_since(t_start);
    pf.processed_ = std::min(c0, n);
    if (c0 < n) {
        err = "cancelled";
        pf.stopped_ = true;
        return false;
    }
    return true;
}

// ---- the chunk at c0: its positions' step records and tokens, its layers, then its end
bool Prefill::ChunkRun::chunk() {
    T = std::min(m.T, n - c0);
    p0 = pos0 + c0;
    pending = false;
    pending_cv = nullptr;
    qsa_index = gdn_index = 0;
    ++pf.stats_.chunks;
    if (L0 == 0 && !pf.out_gone(gone, err)) return false;
    // ---- the QSA step records of every position in the chunk
    for (int64_t t = 0; t < T; ++t) lamina::kernels::qsa_step_fill(m.steps_host.data() + t * SC, p0 + t, s);
    cudaMemcpyAsync(b.steps, m.steps_host.data(), (size_t) T * SC * 4, cudaMemcpyHostToDevice, m.cs);
    if (L0 == 0) {   // the chunk's token ids for its embeddings (a picture's positions any valid id: overwritten)
        m.tok_host.resize((size_t) T);
        for (int64_t t = 0; t < T; ++t) {
            const bool image = pf.embd_rows && pf.embd_rows[p0 + t];
            if (!image && tokens[c0 + t] < 0) {
                err = "prefill: a negative token id";
                return false;
            }
            m.tok_host[(size_t) t] = image ? 0 : (int32_t) tokens[c0 + t];
        }
        // (pageable: staged now)
        cudaMemcpyAsync(b.tok, m.tok_host.data(), (size_t) T * 4, cudaMemcpyHostToDevice, m.cs);
    }
    for (int64_t l = L0; l < L1; ++l)
        if (!layer(l)) return false;
    return chunk_end();
}

// ---- a sub-chunk's residual before the first layer here reads it: the embeddings broadcast to the four streams
// (once the last chunk's rows there have gone out to the second stage), or the first stage's rows
bool Prefill::ChunkRun::residual_in(int64_t t0, int64_t P) {
    if (L0 > 0) {
        cudaStreamWaitEvent(m.cs, m.in_ev[(size_t) (t0 / SUB)], 0);
        return true;
    }
    if (gone != nullptr) cudaStreamWaitEvent(m.cs, gone[(size_t) (t0 / SUB)], 0);
    // the sub-chunk's rows in one gather (a launch a token took 117 ms of the 3090 a 16K prompt), a picture's rows
    // copied over theirs
    if (!core::embed_rows(*m.embed, b.tok + t0, P, b.emb, m.cs, err)) return false;
    if (pf.embd_rows)
        for (int64_t t = t0; t < t0 + P; ++t)
            if (const float* row = pf.embd_rows[p0 + t];
                row && cudaMemcpyAsync(b.emb + (t - t0) * N, row, (size_t) N * 4, cudaMemcpyHostToDevice, m.cs) !=
                           cudaSuccess) {
                err = "prefill: the image embedding upload failed";
                return false;
            }
    gr_broadcast(b.emb, b.R + t0 * D, P, m.cs, shape);
    return true;
}

// ---- a layer's FFN write, deferred to the sub-chunk that reads its rows next: the second GPU's sums come back a
// sub-chunk at a time while this GPU works on the sub-chunks before (with `norm`, the next read's norm in the same
// pass)
bool Prefill::ChunkRun::ffn_write(int64_t t0, int64_t P, const float* norm) {
    const uint16_t* part = nullptr;
    float *R = b.R + t0 * D, *bo = b.bo_moe + t0 * N, *inj = b.inj_f + t0 * HC;
    if (m.offload || !m.helpers.empty()) {
        cudaStreamWaitEvent(m.cs, m.ev_piece[(size_t) (t0 / SUB)], 0);
        if (m.offload) part = b.sums + t0 * N;
        for (size_t h = 0; h < m.helpers.size(); ++h) add_f16(bo, b.hsums[h] + t0 * N, P * N, m.cs);
    }
    if (pending_cv != nullptr) {
        lamina::kernels::CvecRows r;
        r.R = R;
        r.T = P;
        r.n_embd = N;
        r.hc = HC;
        r.bo = bo;
        r.partial = part;
        r.inj = inj;
        r.inj_ld = HC;
        r.w_norm = norm;
        r.eps = EPS;
        r.rs = b.rs;
        r.xn16 = b.xn16;
        try {
            lamina::kernels::cvec_apply(r, pending_cv, m.cs);
        } catch (const std::exception& e) {
            err = std::string("prefill control vector: ") + e.what();
            return false;
        }
    } else if (norm) {
        gr_write_norm_rs(R, bo, inj, HC, norm, EPS, b.rs, b.xn16, P, m.cs, part, shape);
    } else {
        gr_write(R, bo, inj, HC, P, m.cs, part, shape);
    }
    return true;
}

// ---- layer l of the chunk: its dense steps a sub-chunk at a time up to the routing, then its routed experts over the
// whole chunk; its FFN write is the next sub-chunk's to do (ffn_write)
bool Prefill::ChunkRun::layer(int64_t l) {
    if (pf.on_progress)
        pf.on_progress(((double) c0 + (double) T * (double) (l - L0) / (double) (L1 - L0)) / (double) n);
    const core::LayerView v(*m.wt, l);
    const bool qsa = core::is_qsa_layer(g, l);
    new_layer();
    if (!copy_ahead(l)) return false;
    // (a full sub-chunk, or the card's whole chunk where it is shorter: TransferWindow)
    const int64_t full = std::min<int64_t>(TransferWindow::kFull, m.max_chunk);
    const bool calibrate = !m.transfer_window.calibrated && T >= full && l >= L0 + 2;
    if (calibrate) cudaEventRecord(m.transfer_start, m.cs);
    mark(kPsPle);
    if (l == g.ple_layer && ple_on && !ple_block()) return false;
    if (!(wr = need(v, "ffn_gate_inp.weight", err)) || !(wgi = need(v, "ffn_gate_inp_shexp.weight", err)) ||
        !(wsg = need(v, "ffn_gate_shexp.weight", err)) || !(wsu = need(v, "ffn_up_shexp.weight", err)) ||
        !(wsd = need(v, "ffn_down_shexp.weight", err)))
        return false;
    if (wgi->kind != core::WeightKind::Bf16InF32) {
        err = "prefill: shared gate is not BF16";
        return false;
    }
    // the hyper-connection matrices kept only in 8 bits, in BF16 for this layer
    for (int h = 0; h < 2; ++h)
        for (int k = 0; k < 2; ++k) {
            hc16[h][k] = nullptr;
            const core::WeightRef* w =
                v.get((std::string(h == 0 ? "hc_attn_" : "hc_ffn_") + (k == 0 ? "down.weight" : "up.weight")).c_str());
            if (w != nullptr && w->data == nullptr && w->hc_codes != nullptr) {
                uint16_t* dst = b.hc16 + (size_t) (2 * h + k) * LR * D;
                q8_to_bf16(w->hc_codes, w->hc_scales, w->ne0 * w->ne1, dst, m.cs);
                hc16[h][k] = dst;
            }
        }
    // ================ per sub-chunk: the mixer half, then the FFN half up to the routing ================
    mark_what = l == g.ple_layer && !ple_on ? core::kCkptAll : core::kCkptState;
    for (int64_t t0 = 0; t0 < T; t0 += SUB)
        if (!sub_chunk(l, v, qsa, t0)) return false;
    pending = false;
    if (!qsa) ++gdn_index;
    else ++qsa_index;
    // ================ the routed experts of the whole chunk ================
    if (calibrate) cudaEventRecord(m.transfer_end, m.cs);
    if (!routing_wait() || !group(l)) return false;
    if (calibrate) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, m.transfer_start, m.transfer_end) == cudaSuccess)
            m.transfer_window.observe(ms, T, full);
    }
    split_passes(l);
    if (!run_experts(l)) return false;
    moe_out();
    checkpoint(l);
    pending = true;
    const core::WeightRef* cv = v.get("cvec");
    pending_cv = cv != nullptr ? (const float*) cv->data : nullptr;
    return true;
}

// ---- the experts this layer streams, the likeliest first, to be copied ahead while its dense steps run
bool Prefill::ChunkRun::copy_ahead(int64_t l) {
    // --prompt-shift: the likeliest of the experts held here go to the second GPU as well, those with a copy in RAM to
    // stream there (not the ones --vram-pin-gib keeps only in this GPU's VRAM)
    m.shifted.assign((size_t) NE, 0);
    if (m.offload && m.shift > 0 && T >= ExpertRunner::kShiftMinTokens && m.host_res && m.cache) {
        int64_t held = 0;
        for (int32_t e = 0; e < NE; ++e) held += m.host_res[(size_t) l * NE + e] >= 0;
        int64_t k = (int64_t) (m.shift * (double) held);
        for (int32_t i = 0; i < NE && k > 0; ++i) {
            const int32_t e = m.order.empty() ? i : m.order[(size_t) l * NE + i];
            if (m.host_res[(size_t) l * NE + e] >= 0 && (m.src == nullptr || m.src->in_ram(l, e))) {
                m.shifted[(size_t) e] = 1;
                --k;
            }
        }
    }
    m.ahead.clear();
    for (int32_t i = 0; i < NE; ++i) {
        const int32_t e = m.order.empty() ? i : m.order[(size_t) l * NE + i];
        const bool held = m.host_res && m.cache && m.host_res[(size_t) l * NE + e] >= 0 && !m.shifted[(size_t) e];
        if (!held && (m.shifted[(size_t) e] || helper_of(l, e) < 0)) m.ahead.push_back(e);
    }
    return streamer->prefetch_begin(l, T, m.ahead, err);
}

// the helper whose cache holds layer l's expert e, or -1
int Prefill::ChunkRun::helper_of(int64_t l, int32_t e) const {
    for (size_t h = 0; h < m.helpers.size(); ++h)
        if (m.helpers[h]->holds(l, e)) return (int) h;
    return -1;
}

// ---- the PLE block at its layer: the key and value projections, then the decode path's per-token arithmetic (the conv
// reads the previous tokens' normalized rows)
bool Prefill::ChunkRun::ple_block() {
    // the chunk's rows, then the next chunk's read on the thread (the other buffer)
    const auto tp = Clock::now();
    if (!ple_read.wait(err)) return false;
    cudaMemcpyAsync(b.ple_emb, m.ple_host[ple_cur], (size_t) T * N * 4, cudaMemcpyHostToDevice, m.cs);
    if (c0 + T < n) ple_start(c0 + T, 1 - ple_cur);
    ple_cur = 1 - ple_cur;
    pf.stats_.ms_ple += core::ms_since(tp);
    const lamina::kernels::PleWeights& pw = ss.ple.w;
    for (int64_t t0 = 0; t0 < T; t0 += SUB) {
        const int64_t P = std::min(SUB, T - t0);
        if (pending && !ffn_write(t0, P, nullptr)) return false;
        const float* ple_emb = b.ple_emb + t0 * N;
        to_bf16(ple_emb, b.mixed_bf, P * N, m.cs);
        if (pw.key_bf16 != nullptr) {
            m.gemm.bf16(b.mixed_bf, pw.key_bf16, b.ple_kp, P, D, N);
        } else if (const uint16_t* W =
                       pw.key_native_data ? w16(pw.key_native_type, pw.key_native_data, D, N) : nullptr) {
            to_f16(ple_emb, b.mixed_h, P * N, m.cs);
            m.gemm.f16(b.mixed_h, W, b.ple_kp, P, D, N);
        } else {
            err = "prefill: the PLE key has neither a BF16 nor a native GGUF form (run with --native)";
            return false;
        }
        m.gemm.bf16(b.mixed_bf, pw.value_bf16, b.bo, P, N, N);
        try {   // (set_marks: in pieces, the history copied out at each mark)
            by_marks(p0 + t0, P, g.ple_layer, core::kCkptPle, [&](int64_t a, int64_t z) {
                float* const R = b.R + (t0 + a) * D;
                lamina::kernels::native_ple_postops_tokens(
                    b.ple_kp + a * D, R, b.bo + a * N, ss.ple.hist, pw,
                    {b.ple_key + a * D, b.ple_q + a * D, b.inj_a + a * HC, b.ple_gated + a * D, b.ple_q + a * D, R},
                    (int) (z - a), m.cs, nullptr, shape);
            });
        } catch (const std::exception& e) {
            err = std::string("prefill PLE: ") + e.what();
            return false;
        }
    }
    pending = false;
    new_layer();
    return true;
}

// ---- a sub-chunk of layer l, rows [t0, t0 + P): its mixer half, then its FFN half up to the routing
bool Prefill::ChunkRun::sub_chunk(int64_t l, const core::LayerView& v, bool qsa, int64_t t0) {
    const int64_t P = std::min(SUB, T - t0);
    uint16_t* mixed_h = b.mixed_h + t0 * N;
    if (l == L0 && !residual_in(t0, P)) return false;
    for (int half = 0; half < 2; ++half) {
        mark(half == 0 ? kPsHcRead : kPsHcFfn);
        if (!hc_read(v, half, t0)) return false;
        if (half == 1) break;

        if (!(qsa ? qsa_mixer(l, v, t0) : gdn_mixer(l, v, t0))) return false;
        // ---- the hyper-connection write of the mixer half, with the FFN half's norm
        mark(kPsHcFfn);
        const core::WeightRef* wfn = need(v, "hc_ffn_norm.weight", err);
        if (!wfn) return false;
        gr_write_norm_rs(b.R + t0 * D, b.bo, b.inj_a, HC, (const float*) wfn->data, EPS, b.rs, b.xn16, P, m.cs, nullptr,
                         shape);
    }
    // ---- the FFN half's input is ready: its trip to the other GPUs starts here, through one host copy, or where
    // each of them has peer access to this GPU by the copies their streams make once it is written (peer_runners)
    if (m.offload || !m.helpers.empty()) {
        if (m.host_in) {
            cudaEventRecord(m.ev_mixed, m.cs);
            cudaStreamWaitEvent(m.xfer, m.ev_mixed, 0);
            cudaMemcpyAsync((m.offload ? m.offload : m.helpers[0])->host_input() + t0 * N, mixed_h, (size_t) P * N * 2,
                            cudaMemcpyDeviceToHost, m.xfer);
            cudaEventRecord(m.ev_in[(size_t) (t0 / SUB)], m.xfer);   // on to the other GPUs (stage_inputs)
        } else {
            cudaEventRecord(m.ev_in[(size_t) (t0 / SUB)], m.cs);
        }
    }
    return router(v, t0);
}

// ---- the hyper-connection read of a half (the FFN half's norm came with the mixer's write)
bool Prefill::ChunkRun::hc_read(const core::LayerView& v, int half, int64_t t0) {
    const int64_t P = std::min(SUB, T - t0);
    uint16_t* mixed_h = b.mixed_h + t0 * N;
    const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
    const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                      su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
    const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                          *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
    if (!wn || !wd || !wu || !wi) return false;
    float* inj = half == 0 ? b.inj_a : b.inj_f + t0 * HC;
    if (half == 0 && pending) {
        mark(kPsCombine);
        if (!ffn_write(t0, P, (const float*) wn->data)) return false;
        mark(kPsHcRead);
    } else if (half == 0) {
        gr_norm_rs(b.R + t0 * D, (const float*) wn->data, EPS, b.rs, b.xn16, P, m.cs, shape);
    }
    if (!bf16_proj(m.gemm, wd, b.xn16, b.lo, P, sd, err, 0, hc16[half][0])) return false;
    gr_silu(b.lo, b.lo16, P, m.cs, shape);
    if (!bf16_proj(m.gemm, wi, b.xn16, inj, P, si, err)) return false;
    const uint16_t* wu16 = hc16[half][1] ? hc16[half][1] : (const uint16_t*) wu->data;
    if (P >= UPMIX_MIN && wu->kind == core::WeightKind::Bf16InF32 && wu16 != nullptr) {
        gr_upmix(b.lo16, wu16, b.R + t0 * D, b.rs, (const float*) wn->data, nullptr, b.mixed_bf, P, m.cs, mixed_h,
                 shape);
    } else {
        if (!bf16_proj(m.gemm, wu, b.lo16, b.gated, P, su, err, 0, hc16[half][1])) return false;
        gr_mix_r(b.R + t0 * D, b.rs, (const float*) wn->data, b.gated, nullptr, b.mixed_bf, P, m.cs, mixed_h, shape);
    }
    return true;
}

// ======================= GDN =======================
bool Prefill::ChunkRun::gdn_mixer(int64_t l, const core::LayerView& v, int64_t t0) {
    const int64_t P = std::min(SUB, T - t0), pp = p0 + t0;
    const uint16_t* mixed_h = b.mixed_h + t0 * N;
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    mark(kPsGdn);
    float* state = ss.gdn_state + (size_t) gdn_index * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    if (!native_proj(wqkv, bf16_in(wqkv) ? b.mixed_bf : mixed_h, b.qkv, P, v.name("attn_qkv.weight"))) return false;
    if (!native_proj(wg, bf16_in(wg) ? b.mixed_bf : mixed_h, b.z, P, v.name("attn_gate.weight"))) return false;
    if (!bf16_proj(m.gemm, wa, b.mixed_bf, b.ab, P, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
    if (!bf16_proj(m.gemm, wb, b.mixed_bf, b.ab + HV, P, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
    gdn_gates(b.ab, (const float*) wdt->data, (const float*) wsa->data, b.gate, b.beta, P, m.cs, shape);
    // (set_marks: in pieces, the layer's state copied out at each mark)
    by_marks(pp, P, l, mark_what, [&](int64_t a, int64_t z) {
        mark(kPsGdnConv);
        gdn_conv(conv, b.qkv + a * C, (const float*) wc->data, b.hbuf + a * C, z - a, EPS, m.cs, shape);
        mark(kPsGdnScan);
        gdn_scan(state, b.hbuf + a * C, b.gate + a * HV, b.beta + a * HV, b.y + a * ZV, z - a, m.cs, shape);
    });
    mark(kPsGdnNorm);
    gdn_out_norm(b.y, b.z, (const float*) wnm->data, EPS, b.y_h, P, m.cs, false, shape, bf16_in(wo));
    mark(kPsGdnOut);
    return native_proj(wo, b.y_h, b.bo, P, v.name("ssm_out.weight"));
}

// ======================= QSA =======================
bool Prefill::ChunkRun::qsa_mixer(int64_t l, const core::LayerView& v, int64_t t0) {
    const int64_t P = std::min(SUB, T - t0), pp = p0 + t0;
    const uint16_t* mixed_h = b.mixed_h + t0 * N;
    const core::QsaState& st = ss.qsa_states[qsa_index];
    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                          *wik = need(v, "indexer.k_proj.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                          *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
    const int32_t* steps = b.steps + t0 * SC;
    mark(kPsQsaProj);
    if (!native_proj(wk, bf16_in(wk) ? b.mixed_bf : mixed_h, b.Kc, P, v.name("attn_k.weight"))) return false;
    if (!native_proj(wv, bf16_in(wv) ? b.mixed_bf : mixed_h, b.Vc, P, v.name("attn_v.weight"))) return false;
    if (!native_proj(wq, bf16_in(wq) ? b.mixed_bf : mixed_h, b.Qf, P, v.name("attn_q.weight"))) return false;
    if (!bf16_proj(m.gemm, wik, b.mixed_bf, b.idx_raw, P, v.name("indexer.k_proj.weight"), err)) return false;
    if (!bf16_proj(m.gemm, wiq, b.mixed_bf, b.q_idx, P, v.name("indexer.q_proj.weight"), err)) return false;
    rms_rows(b.Kc, (const float*) wkn->data, P * NKV, HD, HD, EPS, m.cs);
    rope(b.Kc, P, NKV, HD, NKV * HD, pp, lamina::kernels::rope_scaling(), m.cs);
    append_kv(st, b.Kc, b.Vc, P, pp, s, m.cs);
    split_q(b.Qf, b.q, P, m.cs, shape);
    rms_rows(b.q, (const float*) wqn->data, P * NH, HD, HD, EPS, m.cs);
    rope(b.q, P, NH, HD, NH * HD, pp, lamina::kernels::rope_scaling(), m.cs);
    rms_rows(b.q_idx, (const float*) wiqn->data, P * IQ, ID, ID, EPS, m.cs);
    rope(b.q_idx, P, IQ, ID, IQ * ID, pp, lamina::kernels::rope_scaling(), m.cs);
    // the indexer appends of the sub-chunk; then scores + selection for many queries at once: a query reads completed
    // blocks (final once completed) and `dead` for its own tail block
    const lamina::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
    mark(kPsQsaIndexer);
    try {   // (set_marks: in pieces, the layer's state copied out at each mark)
        by_marks(pp, P, l, mark_what, [&](int64_t a, int64_t z) {
            lamina::kernels::native_qsa_indexer_append_multi(
                b.idx_raw + a * ID, steps + a * SC + lamina::kernels::kStepPos, (int) SC, (int) (z - a), 0,
                (const float*) wikn->data, EPS, ib, s, st.max_cells, lamina::kernels::rope_scaling(), m.cs);
        });
    } catch (const std::exception& e) {
        err = std::string("prefill indexer: ") + e.what();
        return false;
    }
    mark(kPsQsaScores);
    for (int64_t q0 = 0; q0 < P; q0 += SEL_BATCH) {
        const int64_t nb = std::min(SEL_BATCH, P - q0);
        // the batch's last query has completed the most blocks
        const int64_t grid_blocks = m.steps_host[(size_t) (t0 + q0 + nb - 1) * SC + lamina::kernels::kStepNBid] + 1;
        lamina::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, b.q_idx + q0 * IQ * ID, steps + q0 * SC, nb,
                                          m.max_blocks, s, b.sel_scores, m.cs, grid_blocks);
        lamina::kernels::qsa_block_topk(b.sel_scores, steps + q0 * SC, nb, m.max_blocks, m.cap, s,
                                        b.sel_ids + q0 * m.cap, m.cs);
    }
    const lamina::kernels::QsaAttnPools pools = core::qsa_attn_pools(st);
    mark(kPsQsaAttn);
    lamina::kernels::qsa_prefill_attn(b.q, pools, b.sel_ids, steps, m.cap, s, b.attn, P, m.cs);
    mark(kPsQsaOut);
    gate_attn(b.attn, b.Qf, b.attn_h, P, m.cs, shape, bf16_in(wo));
    return native_proj(wo, b.attn_h, b.bo, P, v.name("attn_output.weight"));
}

// ---- the router, and the shared expert (its gated output starts the MoE sum); the routing to host memory
bool Prefill::ChunkRun::router(const core::LayerView& v, int64_t t0) {
    const int64_t P = std::min(SUB, T - t0);
    const uint16_t* mixed_h = b.mixed_h + t0 * N;
    mark(kPsRouter);
    if (!bf16_proj(m.gemm, wr, b.mixed_bf, b.logits, P, v.name("ffn_gate_inp.weight"), err)) return false;
    route(b.logits, b.ids + t0 * K, b.w + t0 * K, P, m.cs, (int) NE, (int) K);
    if (!native_proj(wsg, bf16_in(wsg) ? b.mixed_bf : mixed_h, b.sgate, P, v.name("ffn_gate_shexp.weight")))
        return false;
    if (!native_proj(wsu, bf16_in(wsu) ? b.mixed_bf : mixed_h, b.sup, P, v.name("ffn_up_shexp.weight"))) return false;
    swiglu_pair(b.sgate, b.sup, b.sh_h, P, m.cs, shape, bf16_in(wsd));
    if (!native_proj(wsd, b.sh_h, b.bo_moe + t0 * N, P, v.name("ffn_down_shexp.weight"))) return false;
    m.gemm.bf16(b.mixed_bf, (const uint16_t*) wgi->data, b.sg, P, 1, N);
    moe_shared_gate(b.bo_moe + t0 * N, b.sg, P, m.cs, shape);
    cudaMemcpyAsync(m.ids_host + t0 * K, b.ids + t0 * K, (size_t) P * K * 4, cudaMemcpyDeviceToHost, m.cs);
    cudaMemcpyAsync(m.w_host + t0 * K, b.w + t0 * K, (size_t) P * K * 4, cudaMemcpyDeviceToHost, m.cs);
    return true;
}

// ---- the runners on other GPUs: each one's input and sums by peer copies where its GPU and this one have peer access
// (core::PeerLinks: one buffer straight into the other, made by the card whose context has the other's memory; for
// the sums no new wait - the copy of a layer's piece into this GPU's buffer follows the rows of that layer the pass
// read, which this GPU wrote after it had read the layer before's), else through host memory.  LAMINA_P2P_SHARE=0
// (an A/B): through host memory, as without peer access
void Prefill::ChunkRun::peer_runners() {
    static const bool share_peer = [] {
        const char* v = std::getenv("LAMINA_P2P_SHARE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const core::PeerLinks& pl = core::PeerLinks::get();
    auto direct = [&](const ExpertRunner* r) {
        return share_peer && pl.maker(m.dev, r->device()) >= 0 && pl.maker(r->device(), m.dev) >= 0;
    };
    m.host_in = false;
    if (m.offload) {
        const bool p = direct(m.offload);
        m.offload->set_peer(p ? b.mixed_h : nullptr, p ? b.sums : nullptr);
        m.host_in = m.host_in || !p;
    }
    for (size_t h = 0; h < m.helpers.size(); ++h) {
        const bool p = direct(m.helpers[h]);
        m.helpers[h]->set_peer(p ? b.mixed_h : nullptr, p ? b.hsums[h] : nullptr);
        m.host_in = m.host_in || !p;
    }
}

// ---- until the routing is in host memory: each sub-chunk's input on to the other GPUs once it is in host memory, or
// by peer copies once it is written (peer_runners) - queued ahead, its copy would hold up that GPU's copy engine,
// which runs copies in submission order, whatever their stream - and the copies ahead, at most two pieces queued.  The
// last sub-chunk's input lands there ~1 ms after the routing (a 2K-token sub-chunk's 10 MB over this GPU's x4 link):
// the experts are queued without waiting for it, but for the passes that read it (run_experts)
bool Prefill::ChunkRun::routing_wait() {
    cudaEventRecord(m.ev_routed, m.cs);
    n_sub = (T + SUB - 1) / SUB;
    k_in = m.offload || !m.helpers.empty() ? 0 : n_sub;
    in_err = cudaSuccess;
    for (;;) {
        stage_inputs();
        const cudaError_t r = cudaEventQuery(m.ev_routed);
        if (r != cudaErrorNotReady || in_err != cudaSuccess) break;   // done, or an error group()'s wait reports
        if (streamer->prefetch_left() && streamer->prefetch_pending() < 2) {
            if (!streamer->prefetch_next(err)) return false;
        } else {
            std::this_thread::yield();
        }
    }
    // a local runner in a later pipeline stage has all of its copies ahead out before its experts are queued:
    // their batches would stream the rest behind waits, which hold up every copy queued after them on its GPU's copy
    // engine (the first stage's too)
    while (m.incremental_local && streamer->prefetch_left()) {
        if (streamer->prefetch_pending() < 2) {
            if (!streamer->prefetch_next(err)) return false;
        } else {
            std::this_thread::yield();
        }
    }
    return paced_ok;
}

// the sub-chunks' FFN inputs that have reached host memory (or are written here), in order, on to the other GPUs
void Prefill::ChunkRun::stage_inputs() {
    while (k_in < n_sub) {
        const cudaError_t q = cudaEventQuery(m.ev_in[(size_t) k_in]);
        if (q != cudaSuccess) {
            if (q != cudaErrorNotReady) in_err = q;
            return;
        }
        const int64_t rows = std::min(SUB, T - k_in * SUB);
        if (m.offload) m.offload->stage_input(k_in * SUB, rows, m.ev_in[(size_t) k_in]);
        for (ExpertRunner* h : m.helpers) h->stage_input(k_in * SUB, rows, m.ev_in[(size_t) k_in]);
        ++k_in;
    }
}

// ---- the layer's routing on the host: the (token, k) entries grouped by expert, this GPU's counts (routed())
bool Prefill::ChunkRun::group(int64_t l) {
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    mark(kPsExperts);
    // group the (token, k) entries by expert: this GPU takes the experts its cache holds (all of them without a second
    // GPU), the second GPU the others
    std::fill(m.cnt.begin(), m.cnt.end(), 0);
    for (int64_t i = 0; i < T * K; ++i) {
        const int32_t e = m.ids_host[i];
        if (e < 0 || e >= NE) {
            err = "prefill: routed id out of range";
            return false;
        }
        ++m.cnt[(size_t) e];
    }
    for (int32_t e = 0; e < NE; ++e) m.routed[(size_t) l * NE + (size_t) e] += (uint32_t) m.cnt[(size_t) e];
    m.off[0] = 0;
    for (int64_t e = 0; e < NE; ++e) m.off[(size_t) e + 1] = m.off[(size_t) e] + m.cnt[(size_t) e];
    std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
    for (int64_t i = 0; i < T * K; ++i) m.entry_of[(size_t) fill[(size_t) m.ids_host[i]]++] = (int32_t) i;
    return true;
}

// ---- the layer's rows by runner and pass (Impl's local_pass, offload_pass, helper_pass)
void Prefill::ChunkRun::split_passes(int64_t l) {
    // the second GPU's share in two passes split at a sub-chunk boundary, each sending its half's sums back as it
    // ends: this GPU starts the next layer's first sub-chunks on the first half's while the second GPU computes the
    // second (an expert's entries are in token order)
    th = std::min(T, (((T + SUB - 1) / SUB + 1) / 2) * SUB);
    m.local_pass.clear();
    for (int h = 0; h < 2; ++h) {
        m.offload_pass[h].clear();
        for (auto& passes : m.helper_pass) passes[h].clear();
    }
    // the experts by their row count, most first, where a second GPU takes the experts this one lacks or this one
    // pumps its copies ahead on the host (a later pipeline stage): a batch of consecutive ones
    // (experts.cpp) is then of experts of a size, and MMQ's tile width, which the batch's largest sets, fits them all
    // (the products' GPU time 15-43% below id order's, mmq_expert_bench --dump; a token's experts add up in this
    // order).  A main GPU alone keeps id order: there a batch mixes resident and streamed experts, so the copies into
    // one staging slot overlap the products of the other, while by row count the resident ones, the most used, come
    // first (its 16K IQ3_S prompt +2.6%)
    std::vector<int32_t> by_rows((size_t) NE);
    for (int32_t e = 0; e < NE; ++e) by_rows[(size_t) e] = e;
    if (m.offload || m.incremental_local)
        std::stable_sort(by_rows.begin(), by_rows.end(),
                         [&](int32_t x, int32_t y) { return m.cnt[(size_t) x] > m.cnt[(size_t) y]; });
    for (const int32_t e : by_rows) {
        if (m.cnt[(size_t) e] == 0) continue;
        // held here: this GPU's; else the second GPU's where its cache holds it, else a helper's that does, else it
        // streams (to the second GPU, or here without one)
        const bool held = m.host_res && m.cache && m.host_res[(size_t) l * NE + e] >= 0 && !m.shifted[(size_t) e];
        const int hp = held || m.shifted[(size_t) e] || (m.offload && m.offload->holds(l, e)) ? -1 : helper_of(l, e);
        const bool here = hp < 0 && (!m.offload || held);
        for (int h = 0; h < (here ? 1 : 2); ++h) {
            ExpertPass& to = here ? m.local_pass : hp >= 0 ? m.helper_pass[hp][h] : m.offload_pass[h];
            const size_t n0 = to.src.size();
            for (int32_t p = m.off[(size_t) e]; p < m.off[(size_t) e + 1]; ++p) {
                const int32_t i = m.entry_of[(size_t) p], t = i / (int32_t) K;
                if (!here && (t >= th) != (h == 1)) continue;
                to.src.push_back(t);
                to.w.push_back(m.w_host[i]);
            }
            if (to.src.size() == n0) continue;
            to.experts.push_back(e);
            to.off.push_back((int32_t) to.src.size());
        }
    }
}

// ---- the layer's experts on their runners
bool Prefill::ChunkRun::run_experts(int64_t l) {
    // the experts both of the second GPU's passes read: the first pass's staging copies them into its copy-ahead area
    // where it has room, and the second reads them there (staged, each pass copied them: UD-Q4_K_XL's parts of 3K and
    // 4K tokens 16% and 9% sooner)
    if (m.offload && th < T) {
        m.both.assign((size_t) NE, 0);
        for (const int32_t e : m.offload_pass[1].experts) m.both[(size_t) e] = 1;
        m.kept.clear();
        for (const int32_t e : m.offload_pass[0].experts)
            if (m.both[(size_t) e]) m.kept.push_back(e);
        m.offload->keep_for_pass(m.kept);
    }
    // the first pass where its sub-chunks' inputs have gone out (a part of more than one sub-chunk), this GPU's
    // experts, the rest as the last inputs land
    bool pass0 = false;
    auto run_pass0 = [&]() -> bool {
        pass0 = true;
        return (!m.offload || m.offload->run_layer(l, T, 0, th, m.offload_pass[0], SUB, nullptr, nullptr, err)) &&
               helpers_run(l, 0, 0, th);
    };
    const int64_t sub0 = (th + SUB - 1) / SUB;   // the sub-chunks the first pass reads
    stage_inputs();
    if (k_in >= sub0 && !run_pass0()) return false;
    if (!m.local.run_layer(l, T, 0, T, m.local_pass, SUB, b.mixed_h, b.bo_moe, err)) return false;
    for (stage_inputs(); k_in < n_sub && in_err == cudaSuccess; stage_inputs()) {
        if (!pass0 && k_in >= sub0 && !run_pass0()) return false;
        std::this_thread::yield();
    }
    if (in_err != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(in_err);
        return false;
    }
    if (!pass0 && !run_pass0()) return false;
    if (m.offload && th < T && !m.offload->run_layer(l, T, th, T, m.offload_pass[1], SUB, nullptr, nullptr, err))
        return false;
    if (th < T && !helpers_run(l, 1, th, T)) return false;
    return true;
}

// each helper's share of pass `pass`, tokens [t_begin, t_end)
bool Prefill::ChunkRun::helpers_run(int64_t l, int pass, int64_t t_begin, int64_t t_end) {
    for (size_t h = 0; h < m.helpers.size(); ++h)
        if (!m.helpers[h]->run_layer(l, T, t_begin, t_end, m.helper_pass[h][pass], SUB, nullptr, nullptr, err))
            return false;
    return true;
}

// ---- the MoE output (+ the other GPUs' sums) goes into the residual stream as the next layer reads it: their sums
// come back a sub-chunk at a time
void Prefill::ChunkRun::moe_out() {
    if (m.offload || !m.helpers.empty()) {
        for (int64_t t0 = 0; t0 < T; t0 += SUB) {
            const size_t bytes = (size_t) std::min(SUB, T - t0) * N * 2;
            // (a runner on peer copies has put its sums into this GPU's buffer by then)
            if (m.offload) {
                cudaStreamWaitEvent(m.xsum, m.offload->piece_done(t0 / SUB), 0);
                if (!m.offload->peer())
                    cudaMemcpyAsync(b.sums + t0 * N, m.offload->host_sum() + t0 * N, bytes, cudaMemcpyHostToDevice,
                                    m.xsum);
            }
            for (size_t h = 0; h < m.helpers.size(); ++h) {
                cudaStreamWaitEvent(m.xsum, m.helpers[h]->piece_done(t0 / SUB), 0);
                if (!m.helpers[h]->peer())
                    cudaMemcpyAsync(b.hsums[h] + t0 * N, m.helpers[h]->host_sum() + t0 * N, bytes,
                                    cudaMemcpyHostToDevice, m.xsum);
            }
            cudaEventRecord(m.ev_piece[(size_t) (t0 / SUB)], m.xsum);
        }
    }
}

// ---- set_checkpoint: the run's last chunk is through this layer's mixer half, whose state the checkpoint holds, and
// the layer's inputs have left: its part goes out behind this GPU's work so far
void Prefill::ChunkRun::checkpoint(int64_t l) {
    if (m.ck_host != nullptr && c0 + T >= n && pos0 + n == m.ck_pos) {
        cudaEventRecord(m.ck_ev, m.cs);
        cudaStreamWaitEvent(m.ck_s, m.ck_ev, 0);
        if (!core::session_ckpt_queue_layers(ss, g, m.ck_pos, m.ck_host, m.ck_s, l, l + 1, L0)) m.ck_failed = true;
    }
}

// ---- the chunk's end: the last layer's write, a first stage's residual out, the draft layer's K/V, the profile
bool Prefill::ChunkRun::chunk_end() {
    // the last layer's write; a first stage's residual then goes out a sub-chunk at a time, or (pulls) stays for the
    // stage after to copy
    mark(kPsCombine);
    float* host_out = nullptr;
    const bool pull = m.out != nullptr && m.out->pulls();
    if (m.out != nullptr && !pull && (host_out = m.out->out_begin(err)) == nullptr) return false;
    for (int64_t t0 = 0; t0 < T; t0 += SUB) {
        const int64_t P = std::min(SUB, T - t0);
        if (!ffn_write(t0, P, nullptr)) return false;
        if (m.out == nullptr) continue;
        const size_t k = (size_t) (t0 / SUB);
        cudaEventRecord(m.ev_written[k], m.cs);
        if (pull) continue;
        cudaStreamWaitEvent(m.xfer, m.ev_written[k], 0);
        cudaMemcpyAsync(host_out + t0 * D, b.R + t0 * D, (size_t) P * D * 4, cudaMemcpyDeviceToHost, m.xfer);
        cudaEventRecord(m.ev_out[k], m.xfer);
    }
    if (m.out != nullptr) {
        m.out_live = true;
        if (!m.out->out_end(tokens + c0, T, p0, (pull ? m.ev_written : m.ev_out).data(), SUB,
                            m.run_end >= 0 ? m.run_end != 0 : c0 + T >= n, pull ? b.R : nullptr, m.dev, err))
            return false;
    }
    if (pf.on_final && L1 == g.n_layers) pf.on_final(b.R, T, p0, m.cs);
    if (drafter != nullptr && !draft_pass()) return false;
    if (pf.profile) {
        mark(kPsPle);
        cudaEventSynchronize(ev.back().second);
        for (size_t i = 0; i + 1 < ev.size(); ++i) {
            float ms = 0;
            cudaEventElapsedTime(&ms, ev[i].second, ev[i + 1].second);
            pf.stats_.ms_section[ev[i].first] += ms;
        }
        for (auto& e : ev) cudaEventDestroy(e.second);
        ev.clear();
    }
    pf.stats_.tokens += T;
    for (int64_t t = 0; t < T; ++t) {
        prev[0] = prev[1];
        prev[1] = (int32_t) tokens[c0 + t];
    }
    return true;
}

// ---- the MTP draft layer's K/V over the chunk's cells: its input norms and projections (e = fc_embedding(rms(the
// embedding of the token at t + 1)), h = fc_hidden(rms(R_t)) per stream, h + e on every stream), the attention
// hyper-connection read, then K (normed and rotated) and V into its cells, from the window's first cell on.  The
// chunk's buffers are free once its last layer is done; its residual rows are normed in place.
bool Prefill::ChunkRun::draft_pass() {
    const int64_t* const toks = tokens + c0;
    const int64_t from = std::clamp<int64_t>(dk.first_cell - p0, 0, T);
    if (from == T) return true;
    mark(kPsDraft);
    new_layer();
    const uint16_t *We = w16(GgmlType::Q8_0, dk.fc_emb, N, N), *Wh = w16(GgmlType::Q8_0, dk.fc_hidden, N, N),
                   *Wk = w16(GgmlType::Q8_0, dk.k_proj, NKV * HD, N), *Wv = w16(GgmlType::Q8_0, dk.v_proj, NKV * HD, N);
    if (!We || !Wh || !Wk || !Wv) {
        err = "prefill: the draft layer's projections do not fit the dequantization buffer";
        return false;
    }
    for (int64_t t = from; t < T; ++t) m.ids_host[t - from] = (int32_t) toks[t + 1];
    cudaMemcpyAsync(b.ids, m.ids_host, (size_t) (T - from) * 4, cudaMemcpyHostToDevice, m.cs);
    const core::QsaState& st = *dk.kv;
    for (int64_t t0 = from; t0 < T; t0 += SUB) {
        const int64_t P = std::min(SUB, T - t0), pp = p0 + t0;
        float* R = b.R + t0 * D;
        if (!core::embed_rows(*m.embed, b.ids + (t0 - from), P, b.emb, m.cs, err)) return false;
        rms_rows(b.emb, dk.norm_emb, P, N, N, EPS, m.cs);
        to_f16(b.emb, b.mixed_h, P * N, m.cs);
        m.gemm.f16(b.mixed_h, We, b.bo, P, N, N);
        rms_rows(R, dk.norm_hidden, P, D, D, EPS, m.cs);
        to_f16(R, b.xn16, P * D, m.cs);
        m.gemm.f16(b.xn16, Wh, b.gated, P * HC, N, N);
        lamina::kernels::add_streams_broadcast(b.gated, b.bo, b.gated, N, (int) HC, (int) P, m.cs);
        gr_norm(b.gated, dk.hc_norm, EPS, b.xn, b.xn16, P, m.cs, shape);
        m.gemm.bf16(b.xn16, dk.hc_down, b.lo, P, LR, D);
        gr_silu(b.lo, b.lo16, P, m.cs, shape);
        m.gemm.bf16(b.lo16, dk.hc_up, b.gated, P, D, LR);
        gr_mix(b.xn, b.gated, nullptr, nullptr, P, m.cs, b.mixed_h, shape);
        m.gemm.f16(b.mixed_h, Wk, b.Kc, P, NKV * HD, N);
        m.gemm.f16(b.mixed_h, Wv, b.Vc, P, NKV * HD, N);
        rms_rows(b.Kc, dk.k_norm, P * NKV, HD, HD, EPS, m.cs);
        rope(b.Kc, P, NKV, HD, NKV * HD, pp, lamina::kernels::rope_scaling(), m.cs);
        append_kv(st, b.Kc, b.Vc, P, pp, s, m.cs);
    }
    return true;
}

// Y[P, rows] = X . W^T for a quantized W [rows, cols]: dequantized at its first use in the layer
const uint16_t* Prefill::ChunkRun::w16(int type, const void* blocks, int64_t rows, int64_t cols) {
    for (const auto& [k, p] : m.w16_have)
        if (k == blocks) return p;
    if (m.w16_used + rows * cols > w16_max()) return nullptr;
    uint16_t* p = b.w16 + m.w16_used;
    lamina::kernels::dequant_f16(type, blocks, 0, rows, cols, p, m.cs);
    m.w16_used += (rows * cols + 127) / 128 * 128;
    m.w16_have.emplace_back(blocks, p);
    return p;
}

// X: the input in FP16, in BF16 for a BF16 matrix (bf16_in), whose product is BF16's as llama.cpp's
bool Prefill::ChunkRun::native_proj(const core::WeightRef* w, const uint16_t* X, float* Y, int64_t P,
                                    const std::string& name) {
    if (w->native_data && bf16_in(w)) {
        m.gemm.bf16(X, (const uint16_t*) w->native_data, Y, P, w->ne1, w->ne0);
        return true;
    }
    // a matrix of 2048+ rows: its GGUF blocks on the int8 tensor cores (MMQ, the input rounded to q8_1), faster than
    // the FP16 product on its dequantized copy; smaller ones lose
    if (m.mmq && w->native_data && w->ne1 >= 2048 && w->ne0 <= in_max() && mmq::supported(w->native_type)) {
        mmq::quantize_f16(X, nullptr, b.xq, w->native_type, w->ne0, w->ne0, P, m.cs);
        m.mmq->run_dense(w->native_data, w->native_type, w->ne1, w->ne0, b.xq, P, Y, w->ne1, m.cs);
        return true;
    }
    const uint16_t* W = w->native_data ? w16(w->native_type, w->native_data, w->ne1, w->ne0) : nullptr;
    if (W == nullptr) {
        err = "prefill: " + name +
              (w->native_data ? " does not fit the dequantization buffer"
                              : " has no native GGUF blocks (run with --native)");
        return false;
    }
    m.gemm.f16(X, W, Y, P, w->ne1, w->ne0);
    return true;
}

void Prefill::ChunkRun::new_layer() {
    m.w16_have.clear();
    m.w16_used = 0;
}

// set_pacing: at each section, until the GPU has started the section `pacing` sections back; the copies ahead of a
// local pipeline stage go out meanwhile.  (Work queued on a GPU under WDDM is handed to it as the host calls
// the driver, in submission order whatever the stream: what another stage queues on that GPU after a long queue of
// these waits for all of it.)
void Prefill::ChunkRun::pace() {
    if (m.pacing <= 0 || !paced_ok) return;
    const size_t nev = m.pace_ev.size();
    cudaEventRecord(m.pace_ev[(size_t) (m.pace_at++ % nev)], m.cs);
    if (m.pace_at <= (uint64_t) m.pacing) return;
    const cudaEvent_t wait = m.pace_ev[(size_t) ((m.pace_at - 1 - (uint64_t) m.pacing) % nev)];
    for (;;) {
        const cudaError_t q = cudaEventQuery(wait);
        if (q == cudaSuccess) return;
        if (q != cudaErrorNotReady) {
            err = std::string("prefill: ") + cudaGetErrorString(q);
            paced_ok = false;
            return;
        }
        if (m.incremental_local && m.local.prefetch_left() && m.local.prefetch_pending() < 2) {
            if (!m.local.prefetch_next(err)) {
                paced_ok = false;
                return;
            }
        } else {
            std::this_thread::yield();
        }
    }
}

// --prefill-profile: an event at the start of each section; the time to the next event is charged to it
void Prefill::ChunkRun::mark(int section) {
    pace();
    if (!pf.profile) return;
    cudaEvent_t e;
    cudaEventCreate(&e);
    cudaEventRecord(e, m.cs);
    ev.push_back({section, e});
}

// set_marks: a mark's part of layer l (`what`: its state, or the PLE's history) is copied on this path's stream into
// the next of the device buffers, which goes out to the host on the copy stream: the state changes on right after,
// and nothing waits for the host's copy but that buffer's next use.  (This stream waiting for each copy to the host
// held a video's first read back 0.15 s.)
void Prefill::ChunkRun::mark_copy(int64_t pos, void* host, int64_t l, int what) {
    const int slot = m.mk_next++ % kMarkSlots;
    if (m.mk_used[slot]) cudaStreamWaitEvent(m.cs, m.mk_free[slot], 0);
    uint8_t* const stage = m.mk_ring + (size_t) slot * m.mk_slot;
    const std::vector<core::CkptPart> parts = core::session_ckpt_parts(ss, g, pos, l, l + 1, L0, what);
    uint64_t at = 0;
    for (const core::CkptPart& p : parts) {
        cudaMemcpyAsync(stage + at, p.dev, (size_t) p.bytes, cudaMemcpyDeviceToDevice, m.cs);
        at += (p.bytes + 255) & ~255ull;
    }
    cudaEventRecord(m.mk_ev, m.cs);
    cudaStreamWaitEvent(m.ck_s, m.mk_ev, 0);
    at = 0;
    for (const core::CkptPart& p : parts) {
        if (cudaMemcpyAsync((uint8_t*) host + p.host, stage + at, (size_t) p.bytes, cudaMemcpyDeviceToHost, m.ck_s) !=
            cudaSuccess)
            m.ck_failed = !core::session_copy_failed(m.ck_s);
        at += (p.bytes + 255) & ~255ull;
    }
    cudaEventRecord(m.mk_free[slot], m.ck_s);
    m.mk_used[slot] = true;
}

// the rows [0, P) of the sub-chunk at position `at` through `step(from, to)`, in pieces around the marks among them:
// each one's part of layer l copied between two
void Prefill::ChunkRun::by_marks(int64_t at, int64_t P, int64_t l, int what,
                                 const std::function<void(int64_t, int64_t)>& step) {
    int64_t from = 0;
    for (const auto& [pos, host] : marks) {
        const int64_t r = pos - at;
        if (r < 0 || r >= P) continue;
        if (r > from) step(from, r);
        mark_copy(pos, host, l, what);
        from = r;
    }
    if (P > from) step(from, P);
}

// the PLE rows of the chunk at c (its PLE hashes here, the rows read on the thread) into buffer `buf`
void Prefill::ChunkRun::ple_start(int64_t c, int buf) {
    const int64_t Tc = std::min(m.T, n - c);
    uint32_t* rows = m.ple_rows[buf].data();
    for (int64_t t = 0; t < Tc; ++t) {
        const int32_t tok = (int32_t) tokens[c + t];
        lamina::kernels::ngram_rows(&tok, pa, 1, ss.ple.consts, rows + t * lamina::kernels::PLE_N_HEADS);
        pa[0] = pa[1];
        pa[1] = tok;
    }
    ple_read.ok = true;
    ple_read.th = std::thread([this, rows, Tc, out = m.ple_host[buf]] {
        ple_read.ok = ss.ple.table->gather_batch(rows, (size_t) Tc, out, ple_read.err);
    });
}

const char* prefill_section_name(int section) {
    static const char* const names[kPsCount] = {"PLE block",
                                                "HC read (mixer)",
                                                "GDN projections",
                                                "GDN conv",
                                                "GDN recurrence",
                                                "GDN output norm",
                                                "GDN output projection",
                                                "QSA projections, norms, KV",
                                                "QSA indexer appends",
                                                "QSA block scores + top-k",
                                                "QSA attention",
                                                "QSA gate + output",
                                                "HC write + HC read (FFN)",
                                                "router, shared expert",
                                                "grouping, experts",
                                                "combine + HC write",
                                                "draft layer K/V"};
    return section >= 0 && section < kPsCount ? names[section] : "?";
}

}   // namespace lamina::prefill
