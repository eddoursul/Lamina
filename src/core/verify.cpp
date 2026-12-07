// src/core/verify.cpp - see include/lamina/core/verify.hpp.
#include "lamina/core/verify.hpp"
#if defined(_WIN32)
#include <intrin.h>
#endif

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/core/graph_capture.hpp"
#include "lamina/core/native_head.hpp"
#include "lamina/kernels/bf16_gemv.hpp"
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/hadamard.hpp"
#include "lamina/kernels/cvec.hpp"
#include "lamina/kernels/fused_gr.hpp"
#include "lamina/kernels/gr.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/kv_q8.hpp"
#include "lamina/kernels/mapped_copy.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/native_moe.hpp"
#include "lamina/kernels/native_ple_postops.hpp"
#include "lamina/kernels/native_qsa.hpp"
#include "lamina/kernels/native_qsa_indexer.hpp"
#include "lamina/kernels/native_rope.hpp"
#include "lamina/kernels/native_router.hpp"
#include "lamina/kernels/ngram.hpp"
#include "lamina/kernels/ple.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/qsa_decode_attn.hpp"
#include "lamina/kernels/qsa_select.hpp"
#include "lamina/kernels/quantize_act.hpp"
#include "lamina/kernels/s2_expert_grouped.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/kernels/shared_expert.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "lamina/platform/units.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iterator>
#include <tuple>

namespace lamina::core {
using namespace lamina::kernels;

namespace {

constexpr float EPS = 1e-6f;
static_assert(EPS == (float) lamina::core::kCompiledGeometry.rms_eps, "the model's RMS norm epsilon");
using Clock = std::chrono::steady_clock;
enum : int {                // (prvalues: a duration's constructor binds them, as it did the literals)
    kLayerQueryUs = 2000,   // a wait asks the window's stream and the GPU tiers for a fault this often
    kLayerTimeoutS = 20,    // a layer not rung by then: kVerifyTimedOut
    kTailWaitMs = 5000,     // the last layer's GPU tier rows, and the head's input from the second GPU
    kPredictWaitMs = 50,    // the next layer's prediction, else the GPU tiers prefetch nothing for it
    kLateTimeMs = 50,       // the last layer's late GPU tier rows, timed (ms_late2) this long at most
};
// run() and commit() after a released window: its sequence state is lost, and what came in after the release (a late
// tier share's flag, a DMA's host function, the head's handoff count) would mislead the next window
constexpr const char* kReleased = "verify: a window failed before, and the sequence state is lost";
const bool g_dbg = std::getenv("LAMINA_VERIFY_DEBUG") != nullptr;
#define VDBG(...)                                                                                                      \
    do {                                                                                                               \
        if (g_dbg) {                                                                                                   \
            std::fprintf(stderr, "verify dbg: " __VA_ARGS__);                                                          \
            std::fflush(stderr);                                                                                       \
        }                                                                                                              \
    } while (0)

const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively (run with --native)";
        return false;
    }
    return true;
}

// whether a served projection reads its input as q8_1 rows (quant; MMVQ); a BF16 one reads the FP32 rows (MMVF)
bool reads_q8(const WeightRef* w) { return w->native_type != GgmlType::BF16; }

// --window-profile's stamps of a layer on the window's stream, each where the stage it names ends (kAtStart's: the gap
// since the layer before's last stamp); then the ends of the branches beside, from the ring on: the shared expert's,
// and each GPU tier's rows'
enum LayerStamp : int {
    kAtStart,
    kAtMixerRead,   // the mixer's HC read
    kAtMixer,
    kAtFfnRead,   // the FFN's HC read
    kAtRouter,    // the router, the ring and the hits
    kAtExpertInputs,
    kAtVramExperts,
    kAtPcieWait,   // the wait for the PCIe share's plan
    kAtPcieExperts,
    kAtCpuWait,    // the wait for the CPU's rows
    kAtTierWait,   // the wait for the GPU tiers' rows
    kAtCombine,    // the rows gathered and combined
    kAtHcWrite,    // the last HC write
    kAtShared,     // the shared expert's branch
    kAtTier,       // + t: GPU tier t's rows
};
constexpr int kLayerStamps = kAtShared;   // a layer's on the window's stream
constexpr int kStamps = kAtTier + kMaxGpuTiers;
// ... and the window's own (its row n_layers): its inputs and embeddings, the layers, the head, then one more stamp
enum WindowStamp : int { kAtInputs, kAtEmbedded, kAtLayers, kAtHead, kAtStampCost };

}   // namespace

// --window-profile: GPU timestamps between the stages of every layer of the windows of one token group, a table for
// each window size, rows [layer, then one for the window][stage], summed over the windows by mixer kind.
class Verifier::WindowProfile {
public:
    /// Every window size's stamps on the current device; false when they do not fit.
    bool alloc(int64_t n_layers) {
        n_layers_ = n_layers;
        return stamps_.alloc((size_t) (lamina::kernels::kVerifyMaxT + 1) * (size_t) (n_layers + 1) * kStamps *
                             sizeof(unsigned long long));
    }
    /// Where stamp `i` of row `row` (a layer, or n_layers: the window's own) of the T-token window's graph goes.
    unsigned long long* at(int T, int64_t row, int i) const {
        return (unsigned long long*) stamps_.get() + ((size_t) T * (size_t) (n_layers_ + 1) + (size_t) row) * kStamps +
               i;
    }
    /// The last T-token window's stamps, read back after its graph, into the sums.
    void add(int T, const ModelGeometry& g, int n_tiers);
    /// The table of the sums, per stage and mixer kind (stdout).
    void print(int n_tiers) const;

private:
    DeviceBuffer stamps_;
    int64_t n_layers_ = 0;
    std::vector<unsigned long long> h_stamps_;
    std::vector<double> ns_ = std::vector<double>(2 * kStamps, 0.0);   // [mixer kind (GDN, QSA)][stage], summed
    double window_ns_[4] = {};   // inputs + embeddings, head, whole window, stamp gap
    int64_t windows_ = 0, layers_[2] = {};
    static constexpr int kWaitBuckets = 7;   // the wait for the CPU's rows, by bucket (us)
    static constexpr double kWaitEdges[kWaitBuckets - 1] = {6, 8, 12, 20, 50, 100};
    int64_t wait_hist_[2][kWaitBuckets] = {};
};

void Verifier::WindowProfile::add(int T, const ModelGeometry& g, int n_tiers) {
    const int64_t NL = g.n_layers;
    h_stamps_.resize((size_t) (NL + 1) * kStamps);
    cudaMemcpy(h_stamps_.data(), at(T, 0, 0), h_stamps_.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    const unsigned long long* w = h_stamps_.data() + (size_t) NL * kStamps;
    for (int64_t l = 0; l < NL; ++l) {
        const unsigned long long* st = h_stamps_.data() + (size_t) l * kStamps;
        const int kind = is_qsa_layer(g, l) ? 1 : 0;
        const unsigned long long before = l == 0 ? w[kAtEmbedded] : (st - kStamps)[kAtHcWrite];
        ns_[(size_t) kind * kStamps + kAtStart] += (double) (st[kAtStart] - before);
        for (int i = 1; i < kLayerStamps; ++i) ns_[(size_t) kind * kStamps + i] += (double) (st[i] - st[i - 1]);
        // the shared expert's branch and the GPU tiers' rows', from the doorbell (they fork there) to their ends; a
        // branch that ended before the doorbell (a Q8_0 shared expert beside a rotation and a router) counts as none
        const auto after_ring = [&](unsigned long long end) {
            return end > st[kAtRouter] ? (double) (end - st[kAtRouter]) : 0.0;
        };
        ns_[(size_t) kind * kStamps + kAtShared] += after_ring(st[kAtShared]);
        for (int t = 0; t < n_tiers; ++t) ns_[(size_t) kind * kStamps + kAtTier + t] += after_ring(st[kAtTier + t]);
        {   // the wait for the CPU's rows, by bucket
            const double us = (double) (st[kAtCpuWait] - st[kAtPcieExperts]) / 1e3;
            int b = 0;
            while (b < kWaitBuckets - 1 && us >= kWaitEdges[b]) ++b;
            ++wait_hist_[kind][b];
        }
        ++layers_[kind];
    }
    window_ns_[0] += (double) (w[kAtEmbedded] - w[kAtInputs]);
    window_ns_[1] += (double) (w[kAtHead] - w[kAtLayers]);
    window_ns_[2] += (double) (w[kAtHead] - w[kAtInputs]);
    window_ns_[3] += (double) (w[kAtStampCost] - w[kAtHead]);
    ++windows_;
}

void Verifier::WindowProfile::print(int n_tiers) const {
    if (windows_ == 0) return;
    static const char* const names[] = {"stamp gap",
                                        "HC read, mixer",
                                        "mixer",
                                        "HC read, FFN",
                                        "router, ring, hits",
                                        "expert inputs",
                                        "VRAM experts",
                                        "wait for PCIe plan",
                                        "PCIe experts",
                                        "wait for CPU",
                                        "wait for GPU tiers",
                                        "rows + combine",
                                        "last HC write",
                                        "shared expert, beside",
                                        "2nd GPU rows, beside",
                                        "3rd GPU rows, beside",
                                        "4th GPU rows, beside"};
    static_assert(std::size(names) == kStamps, "a name a stamp");
    const double nw = (double) windows_;
    std::printf("%-24s GPU time over %lld windows, ms per window: inputs %.3f, head %.3f, whole window %.3f; "
                "one stamp %.2f us (each stage below includes one; the branches \"beside\" run from the ring beside "
                "the six before \"rows + combine\")\n",
                "window profile", (long long) windows_, window_ns_[0] / nw / 1e6, window_ns_[1] / nw / 1e6,
                window_ns_[2] / nw / 1e6, window_ns_[3] / nw / 1e3);
    std::printf("  %-22s %12s %12s %14s\n", "stage", "GDN us/layer", "QSA us/layer", "ms per window");
    for (int i = 0; i < kAtTier + n_tiers; ++i) {
        const double a = ns_[(size_t) i], b = ns_[(size_t) kStamps + i];
        std::printf("  %-22s %12.1f %12.1f %14.3f\n", names[i], layers_[0] ? a / (double) layers_[0] / 1e3 : 0.0,
                    layers_[1] ? b / (double) layers_[1] / 1e3 : 0.0, (a + b) / nw / 1e6);
    }
    std::printf("  %-22s", "wait for CPU, layers");
    for (int b = 0; b < kWaitBuckets; ++b) {
        const double f = 100.0 * (double) (wait_hist_[0][b] + wait_hist_[1][b]) /
                         (double) std::max<int64_t>(1, layers_[0] + layers_[1]);
        if (b < kWaitBuckets - 1) std::printf(" <%.0f us %.0f%%,", kWaitEdges[b], f);
        else std::printf(" more %.0f%%\n", f);
    }
}

Verifier::Verifier() = default;

Verifier::~Verifier() {
    // the last graphs and the missed experts' copies done before the owners give back what they hold
    if (cs_) cudaStreamSynchronize(cs_);
    if (copy_) cudaStreamSynchronize(copy_);
}

int Verifier::nonfinite(int T) {
    if (!nan_guard_) return -1;
    ++guard_calls_;
    if (std::find(nan_inject_.begin(), nan_inject_.end(), guard_calls_) != nan_inject_.end()) return 0;
    for (int t = 0; t < T; ++t)
        if (((volatile const uint32_t*) io_.bad.h)[t] != 0 ||
            (shead_ != nullptr && ((volatile const uint32_t*) shead_->nonfinite())[t] != 0))
            return t;
    return -1;
}

bool Verifier::init(const WeightTable& wt, const NativeEmbed& embed, const ModelGeometry& g, SessionState& ss,
                    const VerifyHits& hits, const NativeHead* head, int max_t, std::string& err) {
    if (const char* v = std::getenv("LAMINA_NAN_GUARD")) nan_guard_ = !(v[0] == '0' && v[1] == '\0');
    if (const char* v = std::getenv("LAMINA_NAN_INJECT"))
        for (const char* c = v; *c != '\0';) {
            char* e = nullptr;
            const unsigned long long n = std::strtoull(c, &e, 10);
            if (e == c) break;
            nan_inject_.push_back(n);
            c = *e == ',' ? e + 1 : e;
        }
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
    embed_ = &embed;
    head_ = head;
    max_t_ = max_t;
    static_assert(lamina::kernels::kVerifyMaxT <= lamina::kernels::cpu::MAXT, "the CPU's experts take a whole window");
    if (max_t < 2 || max_t > lamina::kernels::kVerifyMaxT) {
        err = "verify: the window must hold 2.." + std::to_string(lamina::kernels::kVerifyMaxT) + " tokens";
        return false;
    }
    if (hits.res == nullptr || hits.cache_base == nullptr || hits.blob <= 0 || hits.slots <= 0) {
        err = "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache)";
        return false;
    }
    if (!lamina::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != g.n_expert_used ||
        compiled_shape(g) < 0) {
        err = "verify: a geometry the kernels are not compiled for";
        return false;
    }
    if (ss.ple.ready() && ss.ple.w.key_bf16 == nullptr && ss.ple.w.key_native_data == nullptr) {
        err = "verify: the PLE block needs a BF16 or native key";
        return false;
    }
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) {
        err = "verify: output.weight is missing";
        return false;
    }
    n_vocab_ = wo->ne1;

    const lamina::kernels::QsaShapes s = lamina::kernels::qsa_shapes(g);
    cap_ = lamina::kernels::qsa_max_selection_width(s);
    max_blocks_ = ss.qsa_states[0].max_cells / s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) lamina::kernels::qsa_decode_attn_scratch_floats(cap_, s);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    head_rows_ = (head != nullptr && head->loaded()) ? head->rows() : n_vocab_;
    if (head_rows_ != n_vocab_ && (shead_ == nullptr || shead_->split() != head_rows_)) {
        err = "verify: the head holds part of the vocabulary without its other part";
        return false;
    }
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) g.n_gdn_layers(), nQ = (uint64_t) g.n_qsa_layers();
    const uint64_t HS = (uint64_t) lamina::kernels::NG_HIST * HC * N;   // a token's PLE history snapshot
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD);

    // ---- mapped staging (portable where the GPU tiers write: their rows and flags)
    const unsigned portable = cudaHostAllocMapped | cudaHostAllocPortable;
    list2_stride_ = (4 + (int64_t) (T * K) + 3) & ~3ll;
    const auto& lay = *hits.layout;
    xk_layer_.assign((size_t) g.n_layers, 0);
    x1_layer_.assign((size_t) g.n_layers, 0);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        xk_layer_[(size_t) l] = pool_takes_q8k(lay.fmt[(size_t) l]);
        x1_layer_[(size_t) l] = pool_takes_q8_1(lay.fmt[(size_t) l]);
        // the window rotates a Hadamard-folded layer's input into its q8_1 rows alone (the pack folds the trellis
        // formats, which take those): a layer whose experts took Q8_K rows of it would get unrotated ones
        if (xk_layer_[(size_t) l] && x1_layer_[(size_t) l]) {
            err = "verify: layer " + std::to_string(l) +
                  "'s experts take Q8_K rows of a Hadamard-rotated input, which the window does not write";
            return false;
        }
    }
    xk_stride_ = ((int64_t) (N / 256) * kQ8KBytes + 15) & ~15ll;
    bool ok = io_.tok.alloc(T * 4) && io_.step.alloc(T * lamina::kernels::kStepCount * 4) &&
              io_.pos.alloc(T * NH * 4) && io_.commit.alloc((2 + T) * 4 + 16) && io_.ple.alloc(T * N * 4) &&
              io_.out.alloc(T * 4 + 16) && io_.val.alloc(T * 4 + 16) && io_.bad.alloc(T * 4 + 16) &&
              io_.x.alloc(T * N * 4) && io_.ids.alloc(T * K * 4) && io_.w.alloc(T * K * 4) && io_.seq.alloc(64) &&
              io_.flag.alloc(64) && io_.flagA.alloc(64) && io_.flagB.alloc(64) &&
              io_.ymiss.alloc(T * K * N * 4, portable) && io_.flag2.alloc(2 * kMaxGpuTiers * 64, portable) &&
              io_.list2.alloc((size_t) (2 * list2_stride_) * 4) && io_.xk.alloc(T * (uint64_t) xk_stride_) &&
              io_.xq1.alloc(T * (N / 32) * kQ8_1Bytes) && io_.pids.alloc(2 * T * K * 4) &&
              io_.pw.alloc(2 * T * K * 4) && io_.pseq.alloc(64) && io_.pleflag.alloc(64) &&
              io_.rows.alloc(T * HC * N * 4);
    if (!ok) {
        err = "verify: mapped staging allocation failed";
        return false;
    }
    // A plan block, one per token group: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) |
    // ptr2(cap u64) | start2(cap+1).  The main GPU's hits (`verify_hit_plan`, device) fill counts [groups, entries],
    // start, dst, tok and ptr; the pool's PCIe share (mapped, `sink_`) counts [-, entries, groups], dst, tok, ptr2 and
    // start2.
    {
        const int64_t cap = (int64_t) (T * K);
        plan_ptr_off_ = (4 + (cap + 1) + cap + cap + 1) & ~1ll;
        plan_i32_ = (plan_ptr_off_ + 4 * cap + (cap + 1) + 2) & ~1ll;
        plan_stride_ = plan_i32_ + 16;
        if (!io_.plan.alloc((size_t) plan_i32_ * 4 * 2 + 64)) {
            err = "verify: mapped plan allocation failed";
            return false;
        }
        sink_.counts = io_.plan.h;
        sink_.dst = io_.plan.h + 4 + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr2 = (unsigned long long*) (io_.plan.h + plan_ptr_off_) + cap;
        sink_.start2 = io_.plan.h + plan_ptr_off_ + 4 * cap;
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.host_rows_only = true;   // the gather-combine (post) reads the GPUs' from VRAM
        sink_.fetch = &Verifier::fetch_dma;
        sink_.ctx = this;
    }
    // the residency snapshot, rounded up to whole 16-byte copies
    res_words_ = (g.n_layers * g.n_expert + 3) & ~3ll;
    if (!io_.res.alloc((size_t) res_words_ * 4)) {
        err = "verify: mapped residency allocation failed";
        return false;
    }
    std::memcpy(io_.res.h, hits.res, (size_t) (g.n_layers * g.n_expert) * sizeof(int32_t));

    // ---- the device arena: the same sequence counted, then carved
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T);
        step_ = b.take<int32_t>(T * lamina::kernels::kStepCount);
        pos_ = b.take<int32_t>(T * NH);
        commit_ = b.take<int32_t>(2 + T);
        ple_ = b.take<float>(T * N);
        emb_ = b.take<float>(T * N);
        R_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N);
        bo_ = b.take<float>(T * N);
        inj_ = b.take<float>(T * HC);
        inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr);
        rs_ = b.take<float>(T * HC);
        grs_ = (float*) b.take<uint8_t>(lamina::kernels::fused_gr_scratch_bytes());
        xq_ = b.take<uint8_t>(lamina::kernels::native_q8_1_bytes(max_in, (int) T));
        xil_ = b.take<uint8_t>(lamina::kernels::native_q8_1_il_bytes(max_in, (int) T));
        qkv_L_ = b.take<float>(nG * T * C);
        h_L_ = b.take<float>(nG * T * C);
        gate_L_ = b.take<float>(nG * T * HV);
        beta_L_ = b.take<float>(nG * T * HV);
        z_ = b.take<float>(T * ZV);
        y_ = b.take<float>(T * ZV);
        qfull_ = b.take<float>(T * NH * 2 * HD);
        qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD);
        vcur_ = b.take<float>(T * NKV * HD);
        idx_raw_L_ = b.take<float>(nQ * T * ID);
        qidx_ = b.take<float>(T * IQ * ID);
        scores_ = b.take<float>(T * (uint64_t) max_blocks_);
        sel_ = b.take<int32_t>(T * (uint64_t) cap_);
        attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        tail_snap_ = b.take<float>(nQ * TS);
        logits_ = b.take<float>(T * (uint64_t) g.n_expert);
        w_ = b.take<float>(T * K);
        ids_ = b.take<int32_t>(T * K);
        plogits_ = b.take<float>(2 * T * (uint64_t) g.n_expert);
        pw_ = b.take<float>(T * K);
        pids_ = b.take<int32_t>(T * K);
        pmixed_ = b.take<float>(T * N);
        gate_ema_ = b.take<float>((uint64_t) g.n_layers * HC * N);
        pbias_ = b.take<float>((uint64_t) (g.n_layers * g.n_expert));
        shared_ = b.take<float>(T * N);
        hit_out_ = b.take<float>(T * K * N);
        hit_slot_ = b.take<int32_t>(T * K);
        hit_dst_ = b.take<int32_t>(T * K);
        hit_count_ = b.take<int32_t>(4);
        list2_ = b.take<int32_t>(2 * (uint64_t) list2_stride_);
        ring_count_ = b.take<unsigned>(2);
        plan_ = b.take<int32_t>(2 * (uint64_t) plan_stride_);
        dplan_ = b.take<int32_t>(2 * (uint64_t) plan_stride_);
        res_ = b.take<int32_t>((uint64_t) res_words_);
        slot_ptr_ = b.take<unsigned long long>((uint64_t) hits.slots);
        staging_ = b.take<uint8_t>((uint64_t) kStagingBlobs * hits_.layout->max_blob);
        nat_xq_ = b.take<uint8_t>(T * (N / 32) * kQ8_1Bytes);
        const lamina::kernels::cpu::HadamardSpec& had = hits_.layout->rotation();
        const bool rotated = had.any();
        hit_scratch_ =
            b.take<uint8_t>(lamina::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff, rotated));
        if (rotated) {
            xr_ = b.take<float>(T * N);
            had_sx_ = had.signs_of((int) N) != nullptr ? b.take<float>(N) : nullptr;
            had_sh_ = had.signs_of((int) g.n_ff) != nullptr ? b.take<float>((uint64_t) g.n_ff) : nullptr;
        }
        head_mixed_ = b.take<float>(T * N);
        head_inj_ = b.take<float>(HC);
        sh_gate_ = b.take<float>(T * (uint64_t) g.n_ff);
        sh_up_ = b.take<float>(T * (uint64_t) g.n_ff);
        sh_g_ = b.take<float>(T + 4);
        head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
        arg_scratch_ = b.take<uint8_t>(lamina::kernels::argmax_rows_scratch_bytes((int) T));
        if (shead_ != nullptr) head_full_ = b.take<float>(T * (uint64_t) n_vocab_);
        one_ = b.take<int32_t>(4);
        hist_snap_ = b.take<float>(T * HS);
        const uint64_t PD = HC * N;
        ple_key_ = b.take<float>(T * PD);
        ple_val_ = b.take<float>(T * N);
        ple_nkey_ = b.take<float>(T * PD);
        ple_norm_ = b.take<float>(T * PD);
        ple_gated_ = b.take<float>(T * PD);
        ple_gate_ = b.take<float>(T * HC);
    };
    Bump count;
    carve(count);
    if (!arena_.alloc(count.used)) {
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    cudaMemset(arena_.get(), 0, count.used);
    Bump real;
    real.base = (uint8_t*) arena_.get();
    carve(real);
    const auto& fmts = hits_.layout->fmt;   // --expert-math exact: the hits' Q8_K rows
    if (std::any_of(fmts.begin(), fmts.end(), [](const auto& f) { return f.exact; }) &&
        !xk_dev_.alloc((size_t) T * (size_t) (N / 256) * kQ8KBytes)) {
        err = "verify: the exact hits' Q8_K rows";
        return false;
    }
    {
        const int32_t one = 1;
        if (cudaMemcpy(one_, &one, sizeof one, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "verify: the arena could not be set";
            return false;
        }
    }
    sink_.staging = (unsigned long long) staging_;
    sink_.staging_cap = kStagingBlobs;
    (void) TS;
    {   // the gates' running averages start at a gate's middle
        const std::vector<float> half((size_t) (g.n_layers * g.hc * g.n_embd), 0.5f);
        if (cudaMemcpy(gate_ema_, half.data(), half.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "verify: the gates' averages could not be set";
            return false;
        }
    }
    {   // the rotated experts' sign vectors (hadamard.hpp) on this GPU: the arena's, given back with the window's
        const lamina::kernels::cpu::HadamardSpec& had = hits_.layout->rotation();
        for (const auto& [d, width] : {std::pair<float*, int64_t>{had_sx_, (int64_t) N}, {had_sh_, g.n_ff}})
            if (d != nullptr && cudaMemcpy(d, had.signs_of((int) width), (size_t) width * sizeof(float),
                                           cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "verify: the experts' sign vectors could not be set";
                return false;
            }
    }
    {
        std::vector<unsigned long long> sp((size_t) hits.slots);
        for (int64_t i = 0; i < hits.slots; ++i)
            sp[(size_t) i] = (unsigned long long) (hits.cache_base + (hits.slot_off != nullptr
                                                                          ? hits.slot_off[i]
                                                                          : (uint64_t) i * (uint64_t) hits.blob));
        if (cudaMemcpy(slot_ptr_, sp.data(), sp.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            err = "verify: the slot table could not be uploaded";
            return false;
        }
    }
    if (!copy_.create(cudaStreamNonBlocking)) {
        err = "verify: copy stream create failed";
        return false;
    }
    if (!cs_.create(cudaStreamNonBlocking) || !side_.create(cudaStreamNonBlocking) ||
        !shs_.create(cudaStreamNonBlocking) || !ples_.create(cudaStreamNonBlocking) ||
        !plefork_.create(cudaEventDisableTiming) || !plejoin_.create(cudaEventDisableTiming) ||

        !cps_.create(cudaStreamNonBlocking) || !kst_.create(cudaStreamNonBlocking) ||
        !kjoin_.create(cudaEventDisableTiming) || !iproj_.create(cudaEventDisableTiming) ||
        !sgs_.create(cudaStreamNonBlocking) || !sgjoin_.create(cudaEventDisableTiming) ||
        !cpfork_.create(cudaEventDisableTiming) || !cpjoin_[0].create(cudaEventDisableTiming) ||
        !cpjoin_[1].create(cudaEventDisableTiming) || !efork_.create(cudaEventDisableTiming) ||
        !rdone_.create(cudaEventDisableTiming) || !g2fork_.create(cudaEventDisableTiming) ||

        !join_.create(cudaEventDisableTiming) || !bfork_.create(cudaEventDisableTiming) ||
        !bjoin_.create(cudaEventDisableTiming) || !pfork_.create(cudaEventDisableTiming) ||
        !pjoin_.create(cudaEventDisableTiming) || !shfork_.create(cudaEventDisableTiming) ||
        !shjoin_.create(cudaEventDisableTiming) || !res_ready_.create(cudaEventDisableTiming) ||
        !done_.create(cudaEventDisableTiming)) {
        err = "verify: stream create failed";
        return false;
    }
    for (int t = 0; t < kMaxGpuTiers; ++t)
        if (!g2s_[t].create(cudaStreamNonBlocking) || !g2join_[0][t].create(cudaEventDisableTiming) ||
            !g2join_[1][t].create(cudaEventDisableTiming)) {
            err = "verify: stream create failed";
            return false;
        }
    std::fprintf(stderr, "lamina verify: window up to %d tokens, %.1f MiB of device buffers\n", max_t,
                 (double) count.used / kMiB);
    return true;
}

// ================================ THE WINDOW, AS CAPTURED ================================
//
// The split window: with `groups_ == 2` the window's tokens are cut into two groups A = [0, T/2 up) and
// B = the rest, and the stream is ordered
//
//     pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//
// so the CPU computes A's experts of layer l while the GPU runs B's mixer and router of layer l, and B's experts
// while the GPU combines A and runs A's layer l+1.  B's mixer only needs A's mixer of the same layer (K/V, GDN
// state), never A's experts, so nothing waits that did not wait before.  Every token's arithmetic is unchanged.
//
// The window's graph is the capturing thread's sequence of calls, each stream's in the order they are made: events
// are recorded again every layer and each wait takes the latest record, every branch joins the main stream before
// the capture ends, and nothing inside allocates or synchronizes.  WindowRecorder makes them for one window size
// (capture): its methods are the window's steps, record() calls them in order.
class Verifier::WindowRecorder {
public:
    WindowRecorder(Verifier& owner, int window, cudaStream_t stream, std::string& error);
    /// The window's calls in their order; false, with `err` set, at the first that fails.
    bool record();

private:
    float* Rt(int t) const { return ver.R_ + (size_t) t * HC * N; }
    // a control vector after layer l's FFN write (core/control_vector.hpp): its kernel applies the write itself
    const float* cvec(int64_t l) const;
    // --window-profile: row l < n_layers holds layer l's stages, row n_layers the window's own stamps
    void stamp(int64_t row, int i, cudaStream_t st) const;
    // the layer's short branches: `fork` starts stream `to` from the main stream's work so far, `mark` records what
    // `from` has queued, `wait` makes the main stream wait for a mark
    bool fork(cudaStream_t to, cudaEvent_t ev);
    bool mark(cudaStream_t from, cudaEvent_t ev);
    bool wait(cudaEvent_t ev);
    // set_predict: this layer's FFN read also estimates the next layer's FFN input (that layer's read of this state,
    // its gates their running average over the windows), and on a side branch forked after the read the next layer's
    // router runs on it with that layer's logit bias.  When learning, the FFN read of a layer the previous one
    // predicts keeps its gates' average, and the layer corrects its bias by its own logits on that branch.
    bool predicts(int64_t l) const { return ver.predict_ != nullptr && G == 1 && l + 1 < g.n_layers; }
    bool corrects(int64_t l) const { return ver.learn_ && l > 0 && predicts(l - 1); }
    bool branches(int64_t l) const { return predicts(l) || corrects(l); }

    // the window's steps
    bool inputs();
    bool ple_branch();
    void embeddings();
    bool shared(int64_t l, int grp);
    bool pre(int64_t l, int grp);   // a layer of a token group up to the ring
    // pre's: the HC read of a half (the weights of the mixer's, or of the FFN's), the group's projections, layer 1's
    // PLE block, the mixer, the router (its doorbell and the VRAM tier's hits), the branches beside the experts
    struct HcHalf {
        const WeightRef *norm = nullptr, *down = nullptr, *up = nullptr, *inject = nullptr;
    };
    void hc_read(int grp, const HcHalf& w, bool apply, float* inj_prev, float* inj_out, float* gate_ema,
                 const float* est_norm, const float* est_gates);
    void quant(const float* x, int64_t n_in, int n);
    void mm(int type, const void* w, float* y, int64_t n_in, int64_t n_out, int n, cudaStream_t ps);
    void proj(const WeightRef* w, const float* x, float* y, int64_t n_in, int64_t n_out, int n, cudaStream_t ps);
    bool ple_block(int grp, bool pending);
    bool gdn(int64_t l, int grp, const LayerView& v, float* xm);
    bool qsa(int64_t l, int grp, const LayerView& v, float* xm);
    bool router(int64_t l, int grp, const LayerView& v, float* xm);
    bool ring_branches(int64_t l, int grp);
    bool post(int64_t l, int grp);   // its experts and the combine
    bool head();

    Verifier& ver;
    const ModelGeometry& g;
    const WeightTable& wt;
    SessionState& ss;
    const int T;
    const cudaStream_t cs;
    std::string& err;
    const int64_t N, HC, K, C, ZV, HV, HK, NH, HD, NKV, IQ, ID, NE, MT;
    const QsaShapes s;
    const int SH;   // the compiled shape the kernels are instantiated for (core::kCompiledShapes)
    const GrShapes hc_shape;
    const uint64_t gdn_floats;
    const int64_t HS, TS;
    const bool ple_on;
    const int G;                // token groups: 2 in a split window
    const int tb_[2], te_[2];   // each group's tokens [tb, te)
    // the PLE block's key and value projections read only the window's PLE rows: on a branch from the window's start,
    // beside layer 0 (from jesdga95/basalt 2ad5813), for every token at once (each row's bits as in its own call);
    // layer 1 joins it
    const bool ple_beside;
    const bool beside;   // the shared expert on a branch of its own (a window of one token group: shared())
    // per-layer state indices (GDN and QSA layers are numbered separately)
    std::vector<int64_t> gdn_idx, qsa_idx;
};

Verifier::WindowRecorder::WindowRecorder(Verifier& owner, int window, cudaStream_t stream, std::string& error)
    : ver(owner), g(*owner.g_), wt(*owner.wt_), ss(*owner.ss_), T(window), cs(stream), err(error), N(g.n_embd),
      HC(g.hc), K(ss.k), C(g.ssm_conv_channels), ZV(g.ssm_value_dim), HV(g.ssm_v_heads), HK(g.ssm_k_heads),
      NH(g.n_head), HD(g.head_dim), NKV(g.n_head_kv), IQ(g.idx_q_heads), ID(g.idx_key_dim), NE(g.n_expert),
      MT(owner.max_t_), s(qsa_shapes(g)), SH(compiled_shape(g)), hc_shape{g.n_embd, g.hc},
      gdn_floats((uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                 (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1)),
      HS((int64_t) NG_HIST * g.hc_dim()), TS((s.idx_block - 1) * ID), ple_on(ss.ple.ready()),
      G((owner.split_ && T >= 2) ? 2 : 1), tb_{0, (T + 1) / 2}, te_{G == 2 ? (T + 1) / 2 : T, T},
      ple_beside(ple_on && ss.ple.w.key_bf16 != nullptr), beside(G == 1), gdn_idx((size_t) g.n_layers, -1),
      qsa_idx((size_t) g.n_layers, -1) {
    int64_t qi = 0, gi = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (is_qsa_layer(g, l)) qsa_idx[(size_t) l] = qi++;
        else gdn_idx[(size_t) l] = gi++;
    }
}

const float* Verifier::WindowRecorder::cvec(int64_t l) const {
    const WeightRef* w = LayerView(wt, l).get("cvec");
    return w != nullptr ? (const float*) w->data : nullptr;
}

void Verifier::WindowRecorder::stamp(int64_t row, int i, cudaStream_t st) const {
    if (ver.prof_ != nullptr && G == 1) gpu_stamp(ver.prof_->at(T, row, i), st);
}

bool Verifier::WindowRecorder::fork(cudaStream_t to, cudaEvent_t ev) {
    if (cudaEventRecord(ev, cs) == cudaSuccess && cudaStreamWaitEvent(to, ev, 0) == cudaSuccess) return true;
    err = "verify: a branch could not fork";
    return false;
}

bool Verifier::WindowRecorder::mark(cudaStream_t from, cudaEvent_t ev) {
    if (cudaEventRecord(ev, from) == cudaSuccess) return true;
    err = "verify: a branch could not join";
    return false;
}

bool Verifier::WindowRecorder::wait(cudaEvent_t ev) {
    if (cudaStreamWaitEvent(cs, ev, 0) == cudaSuccess) return true;
    err = "verify: a branch could not join";
    return false;
}

// ---- the window's inputs, from mapped staging; the residency snapshot on the shared expert's branch (the first
// hit plan waits for it)
bool Verifier::WindowRecorder::inputs() {
    copy_i32_from_mapped(ver.tok_, ver.io_.tok.d, T, cs);
    copy_i32_from_mapped(ver.step_, ver.io_.step.d, (int64_t) T * kStepCount, cs);
    copy_i32_from_mapped(ver.pos_, ver.io_.pos.d, (int64_t) T * NH, cs);
    if (cudaEventRecord(ver.shfork_, cs) != cudaSuccess ||
        cudaStreamWaitEvent(ver.shs_, ver.shfork_, 0) != cudaSuccess) {
        err = "verify: the residency copy could not fork";
        return false;
    }
    copy_from_mapped((float*) ver.res_, (const float*) ver.io_.res.d, ver.res_words_, ver.shs_);   // int32 words,
                                                                                                   // copied as they are
    if (cudaEventRecord(ver.res_ready_, ver.shs_) != cudaSuccess) {
        err = "verify: the residency copy could not join";
        return false;
    }
    return true;
}

bool Verifier::WindowRecorder::ple_branch() {
    if (ple_beside) {
        if (!fork(ver.ples_, ver.plefork_)) return false;
        wait_flag_ge(ver.io_.pleflag.d, 1, ver.ples_);   // the host reads the rows while layer 0 runs
        copy_from_mapped(ver.ple_, ver.io_.ple.d, (int64_t) T * N, ver.ples_);
        try {
            bf16_gemv_fp32_mmvf_multi(ver.ple_, ss.ple.w.key_bf16, ver.ple_key_, N, HC * N, T, ver.ples_);
            bf16_gemv_fp32_mmvf_multi(ver.ple_, ss.ple.w.value_bf16, ver.ple_val_, N, N, T, ver.ples_);
        } catch (const std::exception& e) {
            err = std::string("verify PLE: ") + e.what();
            return false;
        }
        if (!mark(ver.ples_, ver.plejoin_)) return false;
    }
    return true;
}

// ---- the embeddings, broadcast to the hc streams
void Verifier::WindowRecorder::embeddings() {
    ver.embed_->gather_dev(ver.tok_, T, ver.emb_, cs);   // the GGUF-form table
    broadcast_streams(ver.emb_, ver.R_, N, (int) HC, T, cs);
}

// the shared expert: in a window of one token group on a branch of its own forked after the FFN read (`efork_`),
// beside the router and the routed experts (joined before the combine); in a split window inline.  It ends with
// its down projection: the combine applies its scalar gate, whose logits come from a branch of their own.
bool Verifier::WindowRecorder::shared(int64_t l, int grp) {
    const int tb = tb_[grp], te = te_[grp], n = te - tb;
    const LayerView v(wt, l);
    const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                    *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
    if (!wgi || !wsg || !wsu || !wsd) return false;
    if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
        !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
        return false;
    NativeSharedWeights nsw;
    nsw.gate_type = wsg->native_type;
    nsw.gate_data = wsg->native_data;
    nsw.up_type = wsu->native_type;
    nsw.up_data = wsu->native_data;
    nsw.down_type = wsd->native_type;
    nsw.down_data = wsd->native_data;
    nsw.q8_1 = ver.xq_;   // the main stream's next use is the next layer's mixer
    nsw.q8_1_il = ver.xil_;
    cudaStream_t ws = cs, gs = cs;
    if (beside) {
        if (cudaStreamWaitEvent(ver.shs_, ver.efork_, 0) != cudaSuccess ||
            cudaStreamWaitEvent(ver.sgs_, ver.efork_, 0) != cudaSuccess) {
            err = "verify: the shared expert's branch could not fork";
            return false;
        }
        ws = ver.shs_;
        gs = ver.sgs_;
    }
    try {
        shared_expert_multi(n, ver.mixed_ + tb * N, nsw, (const uint16_t*) wgi->data,
                            ver.sh_gate_ + (size_t) tb * g.n_ff, ver.sh_up_ + (size_t) tb * g.n_ff, ver.sh_g_ + tb,
                            ver.shared_ + tb * N, N, g.n_ff, ws, gs);
    } catch (const std::exception& e) {
        err = std::string("verify shared expert: ") + e.what();
        return false;
    }
    if (beside) {
        stamp(l, kAtShared, ver.shs_);
        if (cudaEventRecord(ver.shjoin_, ver.shs_) != cudaSuccess ||
            cudaEventRecord(ver.sgjoin_, ver.sgs_) != cudaSuccess) {
            err = "verify: the shared expert's branch could not join";
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------- pre(l, group): up to the ring
bool Verifier::WindowRecorder::pre(int64_t l, int grp) {
    const int tb = tb_[grp];
    stamp(l, kAtStart, cs);
    const LayerView v(wt, l);
    const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
    HcHalf hw[2];   // the mixer's read, the FFN's
    for (int h = 0; h < 2; ++h) {
        hw[h].norm = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
        hw[h].down = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
        hw[h].up = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
        hw[h].inject = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
        if (!hw[h].norm || !hw[h].down || !hw[h].up || !hw[h].inject) return false;
    }
    // the previous layer's FFN write, folded into this layer's first read (a control vector after it applied it)
    bool pending = l > 0 && cvec(l - 1) == nullptr;
    if (l == g.ple_layer && ple_on) {
        if (!ple_block(grp, pending)) return false;
        pending = false;
    }
    hc_read(grp, hw[0], pending, ver.inj2_, ver.inj_, nullptr, nullptr, nullptr);
    stamp(l, kAtMixerRead, cs);
    float* xm = ver.mixed_ + tb * N;
    try {
        if (!(is_qsa_layer(g, l) ? qsa(l, grp, v, xm) : gdn(l, grp, v, xm))) return false;
    } catch (const std::exception& e) {
        err = "verify layer " + std::to_string(l) + ": " + e.what();
        return false;
    }
    stamp(l, kAtMixer, cs);
    // the FFN read, and the next layer's estimated FFN input for the prediction (set_predict)
    const WeightRef* wn1 = predicts(l) ? need(LayerView(wt, l + 1), "hc_ffn_norm.weight", err) : nullptr;
    if (predicts(l) && !wn1) return false;
    hc_read(grp, hw[1], true, ver.inj_, ver.inj2_, corrects(l) ? ver.gate_ema_ + (size_t) l * HC * N : nullptr,
            wn1 != nullptr ? (const float*) wn1->data : nullptr,
            wn1 != nullptr ? ver.gate_ema_ + (size_t) (l + 1) * HC * N : nullptr);
    stamp(l, kAtFfnRead, cs);
    if (!router(l, grp, v, xm) || !ring_branches(l, grp)) return false;
    stamp(l, kAtExpertInputs, cs);
    return beside || shared(l, grp);
}

// a token group's HC read of one half, the previous half's write folded in when `apply`
void Verifier::WindowRecorder::hc_read(int grp, const HcHalf& w, bool apply, float* inj_prev, float* inj_out,
                                       float* gate_ema, const float* est_norm, const float* est_gates) {
    const int tb = tb_[grp], te = te_[grp], n = te - tb;
    FusedGrArgs fa[kFusedGrMaxT];
    for (int t = tb; t < te; ++t) {
        FusedGrArgs& a = fa[t - tb];
        a.R = Rt(t);
        a.R_out = Rt(t);
        a.apply = apply;
        a.bo_prev = ver.bo_ + t * N;
        a.inj_prev = inj_prev + t * HC;
        a.w_norm = (const float*) w.norm->data;
        a.w_down = (const uint16_t*) w.down->data;
        a.w_up = (const uint16_t*) w.up->data;
        a.w_inject = (const uint16_t*) w.inject->data;
        a.q_down = w.down->hc_codes;
        a.s_down = w.down->hc_scales;
        a.q_up = w.up->hc_codes;
        a.s_up = w.up->hc_scales;
        a.eps = EPS;
        a.lo = ver.lo_ + t * g.hc_lr;
        a.rs = ver.rs_ + t * HC;
        a.inject_out = inj_out + t * HC;
        a.mixed = ver.mixed_ + t * N;
        a.gate_ema = gate_ema;
        a.est_norm = est_norm;
        a.est_gates = est_gates;
        a.est = ver.pmixed_ + t * N;
    }
    fused_gr_read_multi(fa, n, ver.grs_, cs, SH);
}

// the projections of a group's n tokens: 2+ tokens are quantized with the interleaved copy the multi-token
// kernels read
void Verifier::WindowRecorder::quant(const float* x, int64_t n_in, int n) {
    if (n >= 2) native_quantize_q8_1_il(x, ver.xq_, ver.xil_, (int) n_in, n, cs);
    else native_quantize_q8_1(x, ver.xq_, (int) n_in, n, cs);
}

void Verifier::WindowRecorder::mm(int type, const void* w, float* y, int64_t n_in, int64_t n_out, int n,
                                  cudaStream_t ps) {
    native_mmvq_il(type, w, ver.xq_, ver.xil_, y, (int) n_in, (int) n_out, n, ps);
}

// `x`'s rows: a BF16 matrix reads them as they are, a quantized one their q8_1 copy (quant before)
void Verifier::WindowRecorder::proj(const WeightRef* w, const float* x, float* y, int64_t n_in, int64_t n_out, int n,
                                    cudaStream_t ps) {
    if (!reads_q8(w)) bf16_gemv_fp32_mmvf_multi(x, (const uint16_t*) w->native_data, y, n_in, n_out, n, ps);
    else mm(w->native_type, w->native_data, y, n_in, n_out, n, ps);
}

// layer 1's PLE block over a group's tokens, the previous layer's write first when it is pending
bool Verifier::WindowRecorder::ple_block(int grp, bool pending) {
    const int tb = tb_[grp], te = te_[grp], n = te - tb;
    if (grp == 0 && ple_beside) {
        if (!wait(ver.plejoin_)) return false;
    } else if (grp == 0) {   // the host reads the rows while layer 0 runs
        wait_flag_ge(ver.io_.pleflag.d, 1, cs);
        copy_from_mapped(ver.ple_, ver.io_.ple.d, (int64_t) T * N, cs);
    }
    if (pending)
        for (int t = tb; t < te; ++t) gr_write(Rt(t), ver.bo_ + t * N, ver.inj2_ + t * HC, hc_shape, Rt(t), cs);
    // the PLE block: the group's projections with each weight read once, then the rest of the block over its
    // tokens in order, which leaves the history after each of them for the commit
    const PleWeights& pw = ss.ple.w;
    const float* emb = ver.ple_ + tb * N;
    const int64_t D = HC * N;   // the PLE block's rows: the hyper-connection streams'
    float* key = ver.ple_key_ + (size_t) (tb * D);
    float* norm = ver.ple_norm_ + (size_t) (tb * D);
    try {
        if (!ple_beside) {
            quant(emb, N, n);
            mm(pw.key_native_type, pw.key_native_data, key, N, D, n, cs);
            bf16_gemv_fp32_mmvf_multi(emb, pw.value_bf16, ver.ple_val_ + tb * N, N, N, n, cs);
        }
        const NativePleTokensBuffers pb{ver.ple_nkey_ + (size_t) (tb * D),  norm, ver.ple_gate_ + tb * HC,
                                        ver.ple_gated_ + (size_t) (tb * D), norm, Rt(tb)};
        native_ple_postops_tokens(key, Rt(tb), ver.ple_val_ + tb * N, ss.ple.hist, pw, pb, n, cs,
                                  ver.hist_snap_ + (size_t) tb * HS, SH);
    } catch (const std::exception& e) {
        err = std::string("verify PLE: ") + e.what();
        return false;
    }
    return true;
}

bool Verifier::WindowRecorder::gdn(int64_t l, int grp, const LayerView& v, float* xm) {
    const int tb = tb_[grp], te = te_[grp], n = te - tb;
    const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                    *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                    *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                    *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                    *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
        !native_of(wout, v.name("ssm_out.weight"), err))
        return false;
    const int64_t gi = gdn_idx[(size_t) l];
    float* state = ss.gdn_state + (size_t) gi * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    float* qkv = ver.qkv_L_ + (size_t) gi * MT * C;
    float* hb = ver.h_L_ + (size_t) gi * MT * C;
    float* gate = ver.gate_L_ + (size_t) gi * MT * HV;
    float* beta = ver.beta_L_ + (size_t) gi * MT * HV;
    // beside qkv and the conv: alpha/beta (a few blocks, latency-bound) and the gate projection, joined
    // before the recurrence.  qkv's grid is recorded first, so it is dispatched first and the conv runs
    // beside the gate projection's last blocks.
    if (!fork(ver.side_, ver.bfork_)) return false;
    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N, (int) HV, n,
                 ver.side_);
    if (!mark(ver.side_, ver.bjoin_)) return false;
    if (reads_q8(wqkv) || reads_q8(wg)) quant(xm, N, n);
    if (!fork(ver.shs_, ver.pfork_)) return false;
    proj(wqkv, xm, qkv + (size_t) tb * C, N, C, n, cs);
    proj(wg, xm, ver.z_ + (size_t) tb * ZV, N, ZV, n, ver.shs_);
    if (!mark(ver.shs_, ver.pjoin_)) return false;
    // a one-token window keeps its token: it advances the conv history and the state itself (commit)
    gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb, T == 1);
    if (!wait(ver.bjoin_) || !wait(ver.pjoin_)) return false;
    // the recurrence from the untouched state over tokens [0, te); outputs only for this group's, and their q8_1 rows
    // for a quantized out projection (what quant() writes)
    gdn_step_norm_multi(state, hb, (int) C, gate, beta, ver.z_, (const float*) wnm->data, EPS, ver.y_, (int) HK,
                        (int) HV, te, T == 1 ? ver.one_ : nullptr, cs, tb, reads_q8(wout) ? ver.xq_ : nullptr,
                        ver.xil_);
    proj(wout, ver.y_ + (size_t) tb * ZV, ver.bo_ + tb * N, ZV, N, n, cs);
    return true;
}

bool Verifier::WindowRecorder::qsa(int64_t l, int grp, const LayerView& v, float* xm) {
    const int tb = tb_[grp], n = te_[grp] - tb;
    const int64_t qi = qsa_idx[(size_t) l];
    const QsaState& st = ss.qsa_states[qi];
    const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                    *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                    *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                    *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                    *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
    if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
    if (!native_of(wq, v.name("attn_q.weight"), err) || !native_of(wk, v.name("attn_k.weight"), err) ||
        !native_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
        return false;
    // the rms norm and rope of the group's heads in one launch: rows of `cols` read at in + r * stride,
    // token t's positions at pos_ + t * NH
    auto norm_rope = [&](const float* in, int stride, float* out, const WeightRef* norm, int heads, int cols,
                         cudaStream_t ns) {
        native_qsa_norm_rope_tokens(in, stride, (const float*) norm->data, out, cols, n * heads, EPS, (int) s.n_rot,
                                    rope_scaling(), ver.pos_ + tb * NH, heads, (int) NH, ns);
    };
    // three branches beside the values, joined before the attention: the indexer (its key and query
    // projections in one launch, the keys appended, the queries' block scores and top-k), the keys and the
    // queries.  A grid is dispatched whole before a later kernel's blocks, so the keys' and values'
    // projections go ahead of the queries' grid, and that grid waits for the indexer's projections: the
    // append is dispatched ahead of it, and the indexer's last kernels end about when the queries' do.
    if (!fork(ver.side_, ver.bfork_)) return false;
    float* idx_raw = ver.idx_raw_L_ + (size_t) qi * MT * ID;
    bf16_gemv_fp32_mmvf_multi(xm, (const uint16_t*) wik->data, idx_raw + tb * ID, N, ID, n, ver.side_,
                              (const uint16_t*) wiq->data, ver.qidx_ + tb * IQ * ID, IQ * ID);
    if (!mark(ver.side_, ver.iproj_)) return false;
    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
    native_qsa_indexer_append_multi(idx_raw + tb * ID, ver.step_ + tb * kStepCount + kStepPos, (int) kStepCount, n, 0,
                                    (const float*) wikn->data, EPS, ib, s, st.max_cells, rope_scaling(), ver.side_,
                                    grp == 0 ? ver.tail_snap_ + (size_t) qi * TS : nullptr);
    norm_rope(ver.qidx_ + tb * IQ * ID, (int) ID, ver.qidx_ + tb * IQ * ID, wiqn, (int) IQ, (int) ID, ver.side_);
    qsa_block_scores(st.idx_pooled, st.idx_dead, ver.qidx_ + tb * IQ * ID, ver.step_ + tb * kStepCount, n,
                     ver.max_blocks_, s, ver.scores_ + (size_t) tb * ver.max_blocks_, ver.side_,
                     qsa_score_grid_blocks());
    qsa_block_topk(ver.scores_ + (size_t) tb * ver.max_blocks_, ver.step_ + tb * kStepCount, n, ver.max_blocks_,
                   ver.cap_, s, ver.sel_ + (size_t) tb * ver.cap_, ver.side_);
    if (!mark(ver.side_, ver.bjoin_)) return false;
    if (reads_q8(wk) || reads_q8(wv) || reads_q8(wq)) quant(xm, N, n);
    if (cudaEventRecord(ver.pfork_, cs) != cudaSuccess || cudaStreamWaitEvent(ver.kst_, ver.pfork_, 0) != cudaSuccess ||
        cudaStreamWaitEvent(ver.shs_, ver.pfork_, 0) != cudaSuccess ||
        cudaStreamWaitEvent(ver.shs_, ver.iproj_, 0) != cudaSuccess) {
        err = "verify: a branch could not fork";
        return false;
    }
    proj(wk, xm, ver.kcur_ + tb * NKV * HD, N, NKV * HD, n, ver.kst_);
    norm_rope(ver.kcur_ + tb * NKV * HD, (int) HD, ver.kcur_ + tb * NKV * HD, wkn, (int) NKV, (int) HD, ver.kst_);
    if (!mark(ver.kst_, ver.kjoin_)) return false;
    proj(wv, xm, ver.vcur_ + tb * NKV * HD, N, NKV * HD, n, cs);
    proj(wq, xm, ver.qfull_ + tb * NH * 2 * HD, N, NH * 2 * HD, n, ver.shs_);
    // the query halves of every token's heads (rows of 2 * HD: query, then gate)
    norm_rope(ver.qfull_ + tb * NH * 2 * HD, (int) (2 * HD), ver.qcur_ + tb * NH * HD, wqn, (int) NH, (int) HD,
              ver.shs_);
    if (!mark(ver.shs_, ver.pjoin_) || !wait(ver.kjoin_)) return false;
    qsa_kv_append_steps(st, g, ver.step_ + tb * kStepCount, (int) kStepCount, ver.kcur_ + tb * NKV * HD,
                        ver.vcur_ + tb * NKV * HD, n, cs);
    if (!wait(ver.bjoin_) || !wait(ver.pjoin_)) return false;
    const QsaAttnPools pools = qsa_attn_pools(st);
    qsa_decode_attn_batch(ver.qcur_ + tb * NH * HD, pools, ver.sel_ + (size_t) tb * ver.cap_,
                          ver.step_ + tb * kStepCount, ver.cap_, s,
                          ver.attn_scratch_ + (size_t) tb * ver.attn_scratch_floats_, ver.attn32_ + tb * NH * HD, n, cs,
                          ver.qfull_ + tb * NH * 2 * HD);
    if (reads_q8(wo)) quant(ver.attn32_ + tb * NH * HD, NH * HD, n);
    proj(wo, ver.attn32_ + tb * NH * HD, ver.bo_ + tb * N, NH * HD, N, n, cs);
    return true;
}

// the branches that need only the FFN read fork here; they are recorded after the router, whose blocks are
// then dispatched first, and run beside its routing, the ring and the hit plan
bool Verifier::WindowRecorder::router(int64_t l, int grp, const LayerView& v, float* xm) {
    const int tb = tb_[grp], n = te_[grp] - tb;
    if (beside && cudaEventRecord(ver.efork_, cs) != cudaSuccess) {
        err = "verify: the FFN read's branches could not fork";
        return false;
    }
    // the router, the doorbell and the main GPU's routed experts - the ones its VRAM tier holds, decided here from
    // the residency snapshot the pool reads too (it leaves their rows to the GPU)
    if (l == 0 && grp == 0 && cudaStreamWaitEvent(cs, ver.res_ready_, 0) != cudaSuccess) {
        err = "verify: the residency copy could not join";
        return false;
    }
    int32_t* hit_plan = ver.dplan_ + (size_t) grp * (size_t) ver.plan_stride_;
    // one kernel: logits, top k, ring, hit plan
    const WeightRef* wr = need(v, "ffn_gate_inp.weight", err);
    if (!wr) return false;
    VerifyRouterArgs ra;
    ra.x = xm;
    ra.w = (const uint16_t*) wr->data;
    ra.logits = ver.logits_ + tb * NE;
    ra.ids = ver.ids_ + tb * K;
    ra.weights = ver.w_ + tb * K;
    ra.x_out = ver.xk_layer_[(size_t) l] || ver.x1_layer_[(size_t) l] ? nullptr : ver.io_.x.d + tb * N;
    if (ver.x1_layer_[(size_t) l]) {   // the rows the experts take, from the rotated input
        hadamard_rows(xm, ver.xr_ + tb * N, n, N, ver.had_sx_, cs);
        ra.x_rows = ver.xr_ + tb * N;
    }
    ra.ids_out = ver.io_.ids.d + tb * K;
    ra.w_out = ver.io_.w.d + tb * K;
    ra.seq = ver.io_.seq.d;
    // the q8_1 rows for both GPUs' experts, the Q8_K rows for the CPU's
    ra.xq1 = ver.nat_xq_ + (size_t) tb * (N / 32) * kQ8_1Bytes;
    ra.xq1_out =
        ver.n_tiers_ > 0 || ver.x1_layer_[(size_t) l] ? ver.io_.xq1.d + (size_t) tb * (N / 32) * kQ8_1Bytes : nullptr;
    ra.xk_out = ver.xk_layer_[(size_t) l] ? ver.io_.xk.d + (size_t) tb * (size_t) ver.xk_stride_ : nullptr;
    ra.xk_stride = (int) ver.xk_stride_;
    ra.ring = (uint32_t) (l * G + grp + 1);   // the rings so far (the host waits for this one)
    ra.res = ver.res_ + (size_t) l * NE;
    ra.slot_ptr = ver.slot_ptr_;
    ra.plan = hit_plan;
    ra.cap = (int) (MT * K);
    ra.ptr_off = (int) ver.plan_ptr_off_;
    ra.counter = ver.ring_count_;
    ra.n_tok = n;
    ra.n_embd = (int) N;
    ra.n_expert = (int) NE;
    ra.k = (int) K;
    try {
        verify_router(ra, cs);
    } catch (const std::exception& e) {
        err = "verify layer " + std::to_string(l) + " router: " + e.what();
        return false;
    }
    stamp(l, kAtRouter, cs);
    return true;
}

// after the doorbell: each GPU tier's rows of this token group, taken into VRAM once its flag rises, and the
// wait for the CPU's rows, each on a branch beside the routed experts; then the branches forked after the FFN
// read: the shared expert, and the next layer's prediction
bool Verifier::WindowRecorder::ring_branches(int64_t l, int grp) {
    const int tb = tb_[grp], n = te_[grp] - tb;
    if (ver.n_tiers_ > 0 && cudaEventRecord(ver.g2fork_, cs) != cudaSuccess) {
        err = "verify: a branch could not fork";
        return false;
    }
    for (int t = 0; t < ver.n_tiers_; ++t) {
        if (cudaStreamWaitEvent(ver.g2s_[t], ver.g2fork_, 0) != cudaSuccess) {
            err = "verify: a branch could not fork";
            return false;
        }
        wait_flag_ge(ver.io_.flag2.d + (size_t) (grp * kMaxGpuTiers + t) * 16, (uint32_t) (l * G + grp + 1),
                     ver.g2s_[t]);
        // its rows (a tier with peer access stored them into hit_out before its flag: the list's words alone)
        fetch_listed_rows(ver.io_.list2.d + grp * ver.list2_stride_,
                          ver.tier_peer_[t] ? nullptr : ver.io_.ymiss.d + (size_t) tb * K * N,
                          ver.hit_out_ + (size_t) tb * K * N, ver.list2_ + grp * ver.list2_stride_, (int) (n * K), N,
                          ver.g2s_[t], t);
        stamp(l, kAtTier + t, ver.g2s_[t]);
        if (!mark(ver.g2s_[t], ver.g2join_[grp][t])) return false;
    }
    if (!fork(ver.cps_, ver.cpfork_)) return false;
    wait_flag_ge(ver.io_.flag.d, (uint32_t) (l * G + grp + 1), ver.cps_);   // the CPU's share is in the mapped rows
    if (!mark(ver.cps_, ver.cpjoin_[grp])) return false;
    if (beside && cudaEventRecord(ver.rdone_, cs) != cudaSuccess) {
        err = "verify: the router's end could not be marked";
        return false;
    }
    if (beside && !shared(l, grp)) return false;
    if (branches(l) && cudaStreamWaitEvent(ver.side_, ver.efork_, 0) != cudaSuccess) {
        err = "verify: the prediction branch could not fork";
        return false;
    }
    if (predicts(l)) {
        const WeightRef* wr1 = need(LayerView(wt, l + 1), "ffn_gate_inp.weight", err);
        if (!wr1) return false;
        const size_t half = (size_t) ((l + 1) & 1) * (size_t) (MT * K);
        VerifyRouterArgs pa;
        pa.x = ver.pmixed_;
        pa.w = (const uint16_t*) wr1->data;
        pa.logits = ver.plogits_ + (size_t) ((l + 1) & 1) * MT * NE;
        pa.ids = ver.pids_;
        pa.weights = ver.pw_;
        pa.ids_out = ver.io_.pids.d + half;
        pa.w_out = ver.io_.pw.d + half;
        pa.seq = ver.io_.pseq.d;
        pa.ring = (uint32_t) (l + 1);   // the predictions published so far
        pa.counter = ver.ring_count_ + 1;
        pa.n_tok = n;
        pa.n_embd = (int) N;
        pa.n_expert = (int) NE;
        pa.k = (int) K;
        if (ver.learn_) pa.bias = ver.pbias_ + (size_t) (l + 1) * NE;
        try {
            verify_router(pa, ver.side_);
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + " prediction: " + e.what();
            return false;
        }
    }
    if (corrects(l)) {   // after the prediction and the router, from the prediction the previous layer made
        if (cudaStreamWaitEvent(ver.side_, ver.rdone_, 0) != cudaSuccess) {
            err = "verify: the prediction's bias could not wait for the router";
            return false;
        }
        try {
            verify_router_bias_update(ver.logits_ + tb * NE, ver.plogits_ + (size_t) (l & 1) * MT * NE, n,
                                      ver.pbias_ + (size_t) l * NE, ver.side_, (int) NE);
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + " prediction bias: " + e.what();
            return false;
        }
    }
    if (branches(l) && cudaEventRecord(ver.join_, ver.side_) != cudaSuccess) {
        err = "verify: the prediction branch could not join";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------- post(l, group): experts, combine
bool Verifier::WindowRecorder::post(int64_t l, int grp) {
    const int tb = tb_[grp], te = te_[grp], n = te - tb;
    const uint32_t ring = (uint32_t) (l * G + grp + 1);
    const int64_t cap = (int64_t) n * K, capx = (int64_t) ver.max_t_ * K;
    struct Plan {   // a plan block's fields (`init`)
        const int32_t *counts = nullptr, *start = nullptr, *dst = nullptr, *tok = nullptr, *start2 = nullptr;
        const unsigned long long *ptr = nullptr, *ptr2 = nullptr;
    };
    auto plan_at = [&](const int32_t* pl) {
        Plan p;
        p.counts = pl;
        p.start = pl + 4;
        p.dst = p.start + capx + 1;
        p.tok = p.dst + capx;
        p.ptr = (const unsigned long long*) (pl + ver.plan_ptr_off_);
        p.ptr2 = p.ptr + capx;
        p.start2 = pl + ver.plan_ptr_off_ + 4 * capx;
        return p;
    };
    float* hit_out = ver.hit_out_ + (size_t) tb * K * N;
    const auto& lay = *ver.hits_.layout;
    bool xk_ready = false;   // --expert-math exact: this group's Q8_K rows quantized for the hits
    auto grouped = [&](const Plan& p, const unsigned long long* gp, const int32_t* gs, const int32_t* gn) {
        // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down)
        const auto& f = lay.fmt[(size_t) l];
        NativeExpertLayout L =
            native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.gpu_gu_act(), f.gpu_d_act());
        L.q5k_fma = f.q5k_fma;
        L.shape_rows = true;   // the kernels of every compiled shape's widths (Flash-Next's are the same)
        if (f.had_d) {
            L.had_block = f.had_block;
            L.d_signs = ver.had_sh_;
        }
        // --expert-math exact on a K-quant layer: the CPU's Q8_K rows, quantized here from the FFN input
        // (quantize_q8_K is bitwise ggml's quantize_row_q8_K, as the router kernel's rows for the pool are)
        const uint8_t* xa = ver.nat_xq_ + (size_t) tb * (N / 32) * kQ8_1Bytes;
        int64_t xs = (int64_t) (N / 32) * kQ8_1Bytes;
        if (L.gu_act == GgmlType::Q8_K) {
            xs = (int64_t) (N / 256) * kQ8KBytes;
            xa = (const uint8_t*) ver.xk_dev_.get() + (size_t) tb * (size_t) xs;
            if (!xk_ready)
                quantize_q8_K(ver.mixed_ + (size_t) tb * N, (uint8_t*) ver.xk_dev_.get() + (size_t) tb * (size_t) xs,
                              (int64_t) n * N, cs);
            xk_ready = true;
        }
        native_expert_grouped(L, gp, gs, gn, p.dst, p.tok, cap, cap, xa, xs, ver.hit_scratch_, hit_out, cs);
    };
    // the VRAM groups at once; the PCIe groups once the pool has published them and the copy engine
    // has landed them in staging
    const Plan vram = plan_at(ver.dplan_ + (size_t) grp * (size_t) ver.plan_stride_);
    grouped(vram, vram.ptr, vram.start, vram.counts);
    stamp(l, kAtVramExperts, cs);
    Plan pcie;
    if (ver.pcie_share_) {
        wait_flag_ge(ver.io_.flagA.d, ring, cs);   // the pool published this group's PCIe share
        stamp(l, kAtPcieWait, cs);
        int32_t* pl = ver.plan_ + (size_t) grp * (size_t) ver.plan_stride_;
        copy_i32_from_mapped(pl, ver.io_.plan.d + (size_t) grp * (size_t) ver.plan_i32_, ver.plan_i32_, cs);
        pcie = plan_at(pl);
        wait_flag_ge(ver.io_.flagB.d + grp, ring, cs);   // it is in staging (DMA) or mapped
        if (ver.sink_.pcie_mode == 2) {                  // stage it with a copy kernel, then point at staging
            const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
            uint8_t* stage = ver.staging_ + (size_t) (grp * per) * lay.max_blob;
            fetch_blobs(pcie.ptr2, pcie.counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs);
            rebase_ptrs((unsigned long long*) pcie.ptr2, pcie.counts + 2, stage, (int64_t) lay.blob_bytes(l), cs);
        }
        grouped(pcie, pcie.ptr2, pcie.start2, pcie.counts + 2);
    } else {
        stamp(l, kAtPcieWait, cs);
    }
    stamp(l, kAtPcieExperts, cs);
    if (!wait(ver.cpjoin_[grp])) return false;   // the CPU's share is in the mapped rows
    stamp(l, kAtCpuWait, cs);
    for (int t = 0; t < ver.n_tiers_; ++t)   // the GPU tiers', in `hit_out`
        if (!wait(ver.g2join_[grp][t])) return false;
    stamp(l, kAtTierWait, cs);
    if (beside && (cudaStreamWaitEvent(cs, ver.shjoin_, 0) != cudaSuccess ||
                   cudaStreamWaitEvent(cs, ver.sgjoin_, 0) != cudaSuccess)) {
        err = "verify: the shared expert's branch could not join";
        return false;
    }
    // only the CPU's rows cross PCIe here; the GPUs' come from `hit_out` (the pool leaves their rows unwritten)
    const int32_t* list2 = ver.n_tiers_ > 0 ? ver.list2_ + grp * ver.list2_stride_ : nullptr;
    try {
        native_moe_gather_combine(hit_out, ver.io_.ymiss.d + (size_t) tb * K * N, vram.dst, vram.counts + 1, pcie.dst,
                                  pcie.counts != nullptr ? pcie.counts + 1 : nullptr,
                                  list2 != nullptr ? list2 + 4 : nullptr, list2, ver.w_ + tb * K, ver.shared_ + tb * N,
                                  ver.sh_g_ + tb, ver.bo_ + tb * N, N, K, n, cs);
    } catch (const std::exception& e) {
        err = "verify layer " + std::to_string(l) + " combine: " + e.what();
        return false;
    }
    stamp(l, kAtCombine, cs);
    if (branches(l) && cudaStreamWaitEvent(cs, ver.join_, 0) != cudaSuccess) {
        err = "verify: the prediction branch could not join";
        return false;
    }
    if (const float* cv = cvec(l)) {   // the layer's write and its control vector
        CvecRows r;
        r.R = Rt(tb);
        r.T = n;
        r.n_embd = N;
        r.hc = HC;
        r.bo = ver.bo_ + tb * N;
        r.inj = ver.inj2_ + tb * HC;
        r.inj_ld = HC;
        try {
            cvec_apply(r, cv, cs);
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + " control vector: " + e.what();
            return false;
        }
    } else if (l == g.n_layers - 1) {
        for (int t = tb; t < te; ++t) gr_write(Rt(t), ver.bo_ + t * N, ver.inj2_ + t * HC, hc_shape, Rt(t), cs);
    }
    stamp(l, kAtHcWrite, cs);
    return true;
}

// ---- the head, T columns, and the argmax of each
bool Verifier::WindowRecorder::head() {
    const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                    *hu = wt.find("output_hc_up.weight");
    if (!hn || !hd || !hu) {
        err = "verify: an output_hc_* weight is missing";
        return false;
    }
    if (ver.head_ != nullptr && ver.head_->loaded()) {   // the final mixer, the window's tokens in one read
        if (hn->kind != WeightKind::F32 || hd->kind != WeightKind::Bf16 || hu->kind != WeightKind::Bf16) {
            err = "verify: the output_hc_* weights have the wrong engine forms";
            return false;
        }
        FusedGrArgs fa[kFusedGrMaxT];
        for (int t = 0; t < T; ++t) {
            fa[t].R = Rt(t);
            fa[t].R_out = Rt(t);
            fa[t].apply = false;
            fa[t].w_norm = (const float*) hn->data;
            fa[t].w_down = (const uint16_t*) hd->data;
            fa[t].w_up = (const uint16_t*) hu->data;
            fa[t].eps = EPS;
            fa[t].q_down = hd->hc_codes;
            fa[t].s_down = hd->hc_scales;
            fa[t].q_up = hu->hc_codes;
            fa[t].s_up = hu->hc_scales;
            fa[t].lo = ver.lo_ + t * g.hc_lr;
            fa[t].rs = ver.rs_ + t * HC;
            fa[t].mixed = ver.head_mixed_ + t * N;
        }
        fused_gr_read_multi(fa, T, ver.grs_, cs, SH);
    } else {
        err = "verify: the model's head is not loaded";
        return false;
    }
    if (ver.head_ != nullptr && ver.head_->loaded()) {
        try {
            if (ver.shead_ != nullptr) {   // the second GPU's part starts once the host sees the count
                if (!ver.head_peer_)       // (with peer access it reads this GPU's rows itself)
                    copy_from_mapped(ver.shead_->input(), ver.head_mixed_, (int64_t) T * N, cs);
                mapped_bump(ver.shead_->handoff(), cs);
            }
            if (T >= 2) {
                native_quantize_q8_1_il(ver.head_mixed_, ver.xq_, ver.xil_, (int) N, T, cs);
                native_mmvq_il(ver.head_->type(), ver.head_->weights(), ver.xq_, ver.xil_, ver.head_logits_, (int) N,
                               (int) ver.head_rows_, T, cs);
            } else {
                native_quantize_q8_1(ver.head_mixed_, ver.xq_, (int) N, T, cs);
                native_mmvq(ver.head_->type(), ver.head_->weights(), ver.xq_, ver.head_logits_, (int) N,
                            (int) ver.head_rows_, T, cs);
            }
        } catch (const std::exception& e) {
            err = std::string("verify head: ") + e.what();
            return false;
        }
    }
    argmax_rows(ver.head_logits_, T, (int) ver.head_rows_, ver.arg_scratch_, ver.io_.out.d, cs, ver.io_.val.d,
                ver.nan_guard_ ? ver.io_.bad.d : nullptr);
    return true;
}

bool Verifier::WindowRecorder::record() {
    ver.groups_[T] = G;
    stamp(g.n_layers, kAtInputs, cs);
    if (!inputs() || !ple_branch()) return false;
    embeddings();
    stamp(g.n_layers, kAtEmbedded, cs);
    for (int grp = 0; grp < G; ++grp)
        if (!pre(0, grp)) return false;
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (int grp = 0; grp < G; ++grp) {
            if (!post(l, grp)) return false;
            if (l + 1 < g.n_layers && !pre(l + 1, grp)) return false;
        }
    stamp(g.n_layers, kAtLayers, cs);
    if (!head()) return false;
    if (ver.host_rows_)
        copy_from_mapped(ver.io_.rows.d, ver.R_, (int64_t) T * HC * N, cs);   // a plain copy kernel, here to host
    stamp(g.n_layers, kAtHead, cs);
    stamp(g.n_layers, kAtStampCost, cs);   // right after the last: one stamp's own cost
    return true;
}

bool Verifier::capture(int T, std::string& err) {
    if (exec_[T] != nullptr) return true;
    if (profile_ && prof_ == nullptr) {
        prof_ = std::make_unique<WindowProfile>();
        if (!prof_->alloc(g_->n_layers)) {
            prof_.reset();
            err = "verify: the profile's stamp buffer does not fit";
            return false;
        }
    }
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
    std::string rerr;   // (need() keeps the first error: a fresh one)
    const bool ok = WindowRecorder(*this, T, cs_, rerr).record();
    if (!ok) err = rerr;
    const std::string name = "verify_" + std::to_string(T);
    cudaGraphExec_t x = nullptr;
    if (!end_capture(cs_, ok, x, "verify: the " + std::to_string(T) + "-token window", err, name)) return false;
    exec_[T].reset(x);
    std::fprintf(stderr, "lamina verify: captured the %d-token window\n", T);
    return true;
}

bool Verifier::capture_all(std::string& err) {
    for (int T = 1; T <= max_t_; ++T)
        if (!capture(T, err)) return false;
    return capture_commit(err);
}

bool Verifier::capture_commit(std::string& err) {
    if (commit_exec_ != nullptr) return true;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = lamina::kernels::qsa_shapes(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * g.hc_dim();
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        copy_i32_from_mapped(commit_, io_.commit.d, 2 + MT, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < g.n_layers && ok; ++l) {
            const LayerView v(*wt_, l);
            if (!is_qsa_layer(g, l)) {
                float* state = ss.gdn_state + (size_t) gdn_index * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                const float* qkv = qkv_L_ + (size_t) gdn_index * MT * C;
                gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
                gdn_step_commit(state, h_L_ + (size_t) gdn_index * MT * C, (int) C,
                                gate_L_ + (size_t) gdn_index * MT * HV, beta_L_ + (size_t) gdn_index * MT * HV,
                                (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, cs_);
                ++gdn_index;
            } else {
                const QsaState& st = ss.qsa_states[qsa_index];
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) {
                    ok = false;
                    break;
                }
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qsa_index * TS, TS, cs_);
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                native_qsa_indexer_append_multi(idx_raw_L_ + (size_t) (qsa_index * MT) * ID, commit_ + 2, 1, (int) MT,
                                                0, (const float*) wikn->data, EPS, ib, s, st.max_cells, rope_scaling(),
                                                cs_);
                ++qsa_index;
            }
        }
        if (ok && ss.ple.ready()) copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    cudaGraphExec_t x = nullptr;
    if (!end_capture(cs_, ok, x, "verify: the commit", err, "verify_commit")) return false;
    commit_exec_.reset(x);
    return true;
}

bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    if (released_) {
        err = kReleased;
        return false;
    }
    if (T < 1 || T > max_t_) {
        err = "verify: window size out of range";
        return false;
    }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[0].max_cells) {
        err = "verify: the window runs past the context";
        return false;
    }
    if (!capture(T, err) || !capture_commit(err)) return false;
    VDBG("captured; staging\n");
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = lamina::kernels::qsa_shapes(g);
    for (int t = 0; t < T; ++t) {
        io_.tok.h[t] = tokens[t];
        qsa_step_fill(io_.step.h + t * kStepCount, pos0 + t, s);
        for (int64_t h = 0; h < g.n_head; ++h) io_.pos.h[t * g.n_head + h] = (int32_t) (pos0 + t);
    }
    const bool ple_on = ss.ple.ready();
    if (ple_on) {   // the reads start here unless ple_ahead started them
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            uint32_t rows[PLE_N_HEADS];
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, rows);
            if (!ss.ple.table->ahead_holds(t, rows)) ss.ple.table->ahead(t, rows);
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
    }
    // the residency this window decides the main GPU's hits by, and the pool reads (`residency`)
    std::memcpy(io_.res.h, hits_.res, (size_t) (g.n_layers * g.n_expert) * sizeof(int32_t));
    // the flags this thread raises for the graph's waits: the CPU's rows, the PCIe share's, its staging's two token
    // groups, the PLE rows, each GPU tier's per group (set to 0 for the window; to their top by release())
    uint32_t* host_flags[5 + 2 * kMaxGpuTiers] = {io_.flag.h, io_.flagA.h, io_.flagB.h, io_.flagB.h + 1, io_.pleflag.h};
    int n_host_flags = 5;
    for (int grp = 0; grp < 2; ++grp)
        for (int t = 0; t < kMaxGpuTiers; ++t) host_flags[n_host_flags++] = tier_flag(grp, t);
    for (int i = 0; i < n_host_flags; ++i) *(volatile uint32_t*) host_flags[i] = 0;
    *(volatile uint32_t*) io_.seq.h = 0;   // (the graph's)
    *(volatile uint32_t*) io_.pseq.h = 0;
    for (uint32_t& r : sink_.tier_ring) r = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = T;
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    ms_host += ms_since(t0);
    VDBG("staged; launching\n");
    const cudaError_t le = cudaGraphLaunch(exec_[T], cs_);
    if (le != cudaSuccess || cudaEventRecord(done_, cs_) != cudaSuccess) {
        err = std::string("verify: launch: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamQuery(cs_);
    VDBG("launched\n");
    // on a failure every wait of the graph passes, so it runs to its end before the next window resets the flags: the
    // flags held at their top until it has ended (a GPU tier's share still under way stores its ring over its flag)
    auto release = [&] {
        for (int grp = 0; grp < 2; ++grp)
            for (int i = 0; i < 4; ++i) io_.list2.h[grp * list2_stride_ + i] = 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        platform::device_store_fence();
        release_flags(host_flags, n_host_flags, cs_);
        released_ = true;
        return false;
    };
    if (ple_on) {   // before layer 1: the graph waits for the flag, raised even when a read failed
        const Clock::time_point tp = Clock::now();
        bool ok = true;
        for (int t = 0; t < T && ok; ++t) ok = ss.ple.table->ahead_collect(t, io_.ple.h + (size_t) t * g.n_embd, err);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        platform::device_store_fence();
        *(volatile uint32_t*) io_.pleflag.h = 1;
        ms_host += ms_since(tp);
        if (!ok) return release();
    }
    volatile uint32_t* const seq = io_.seq.h;
    volatile uint32_t* const flag = io_.flag.h;
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    // per GPU tier, a pool whose tier rows came after the CPU's: the host time until they were in
    const volatile uint32_t* late_flag[kMaxGpuTiers] = {};
    uint32_t late_want[kMaxGpuTiers] = {};
    Clock::time_point late_at[kMaxGpuTiers] = {};
    auto settle_tier = [&](int t, bool now) {
        if (late_flag[t] != nullptr && (now || *late_flag[t] >= late_want[t])) {
            ms_late2[t] += ms_since(late_at[t]);
            late_flag[t] = nullptr;
        }
    };
    auto settle = [&](bool now) {
        for (int t = 0; t < n_tiers_; ++t) settle_tier(t, now);
    };
    auto any_late = [&] {
        for (int t = 0; t < n_tiers_; ++t)
            if (late_flag[t] != nullptr) return true;
        return false;
    };
    // whether every GPU tier's rows of ring `want` are in
    auto tiers_in = [&](uint32_t want) {
        for (int t = 0; t < n_tiers_; ++t)
            if (*(volatile uint32_t*) sink_.tier_flag[t] < want) return false;
        return true;
    };
    for (int64_t k = 0; k < g.n_layers * G; ++k) {
        const int64_t l = k / G;
        const int grp = (int) (k % G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        while (*seq < want) {
            settle(false);
            platform::cpu_relax();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(kLayerQueryUs)) {
                last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    err = kVerifyNeverRang + std::to_string(l) + " (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return release();
                }
                if (watch_ != nullptr && !watch_(watch_user_, err)) return release();
            }
            if (now - a > std::chrono::seconds(kLayerTimeoutS)) {
                err = kVerifyTimedOut + std::to_string(l);
                return release();
            }
        }
        platform::device_load_fence();   // (the layer's rows, ids and weights, which the GPU wrote before the count)
        const Clock::time_point b = Clock::now();
        VDBG("layer %lld rang\n", (long long) l);
        cur_layer_ = want - 1;
        cur_group_ = grp;
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        for (int t = 0; t < n_tiers_; ++t)   // a tier with peer access: its rows into the group's own on the GPU
            sink_.tier_out[t] = tier_peer_[t] ? hit_out_ + (size_t) tb * (size_t) ss.k * (size_t) g.n_embd : nullptr;
        sink_.x1 = io_.xq1.h + (size_t) tb * (size_t) (g.n_embd / 32) * kQ8_1Bytes;
        // the rows the pool takes and their stride, chosen together
        sink_.xk = nullptr;
        sink_.xk_stride = xk_stride_;
        if (xk_layer_[(size_t) l]) {
            sink_.xk = io_.xk.h + (size_t) tb * (size_t) xk_stride_;
        } else if (x1_layer_[(size_t) l]) {
            sink_.xk = sink_.x1;
            sink_.xk_stride = (g.n_embd / 32) * kQ8_1Bytes;
        }
        if (pool != nullptr)
            pool(user, io_.x.h + (size_t) tb * g.n_embd, io_.ids.h + (size_t) tb * ss.k, io_.w.h + (size_t) tb * ss.k,
                 n, ss.k, io_.ymiss.h + (size_t) tb * ss.k * g.n_embd, l);
        VDBG("layer %lld served\n", (long long) l);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        platform::device_store_fence();
        if (pcie_share_ && *(volatile uint32_t*) io_.flagA.h != want) {   // no PCIe share published: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            platform::device_store_fence();
            *(volatile uint32_t*) io_.flagA.h = want;
            raise_flag(io_.flagB.h + grp, want);
        }
        bool unsent = false;   // a tier's share did not go out (the pool failed): empty ones, each flag raised
        for (int t = 0; t < n_tiers_; ++t) unsent = unsent || sink_.tier_ring[t] != want;
        if (unsent) {
            for (int i = 0; i < 4; ++i) sink_.gpu2_list[i] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            platform::device_store_fence();
            for (int t = 0; t < n_tiers_; ++t)
                if (sink_.tier_ring[t] != want) *(volatile uint32_t*) sink_.tier_flag[t] = want;
        }
        *flag = want;
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
        for (int t = 0; t < n_tiers_; ++t)
            if (*(volatile uint32_t*) sink_.tier_flag[t] < want) {
                settle_tier(t, true);   // a split window's other token group
                late_flag[t] = sink_.tier_flag[t];
                late_want[t] = want;
                late_at[t] = Clock::now();
                ++late2[t];
            }
        if (tail_ != nullptr && k + 1 == g.n_layers * G) tail_(tail_user_);
        // the next layer's prediction, published during this layer's pool, else microseconds later (its branch is
        // joined before the next layer): waited for, so the experts the GPU tiers take never depend on timing
        if (predict_ != nullptr && G == 1 && l + 1 < g.n_layers) {
            const Clock::time_point c = Clock::now();
            if (*(volatile uint32_t*) io_.pseq.h < (uint32_t) (l + 1)) {
                ++predict_late;
                while (*(volatile uint32_t*) io_.pseq.h < (uint32_t) (l + 1) &&
                       Clock::now() - c < std::chrono::milliseconds(kPredictWaitMs)) {
                    settle(false);
                    platform::cpu_relax();
                }
            }
            if (*(volatile uint32_t*) io_.pseq.h >= (uint32_t) (l + 1)) {
                platform::device_load_fence();
                const size_t half = (size_t) ((l + 1) & 1) * (size_t) max_t_ * (size_t) ss.k;
                predict_(predict_user_, l + 1, io_.pids.h + half, io_.pw.h + half, T, ss.k);
            }
            ms_predict += ms_since(c);
        }
        // a guarded tier's pump never runs while a GPU tier is behind: its enqueue can block on a GPU that is spinning
        // on the tier's flag, and this thread is what launches that tier's next graph (deadlock)
        if (rows_in_ != nullptr && k + 1 < g.n_layers * G && (!rows_after_tiers_ || tiers_in(want)))
            rows_in_(rows_user_, l);
    }
    // the last layer's GPU tier rows: no later doorbell bounds the graph's wait for them, and a spin kernel left
    // running when the engine ends can leave the GPU lost until a power cycle (upstream #267); a fault of the window's
    // stream or of a tier ends the wait with its reason, as a layer's does
    for (Clock::time_point w0 = Clock::now(), asked = w0; !tiers_in((uint32_t) (g.n_layers * G));) {
        settle(false);
        platform::cpu_relax();
        const Clock::time_point now = Clock::now();
        if (now - asked < std::chrono::microseconds(kLayerQueryUs)) continue;
        asked = now;
        if (const cudaError_t q = cudaStreamQuery(cs_); q != cudaSuccess && q != cudaErrorNotReady) {
            err = std::string("verify: the last layer's GPU tier rows: ") + cudaGetErrorString(q);
            return release();
        }
        if (watch_ != nullptr && !watch_(watch_user_, err)) return release();
        if (now - w0 > std::chrono::milliseconds(kTailWaitMs)) {
            err = "verify: a GPU tier's rows of the last layer never came";
            return release();
        }
    }
    for (const Clock::time_point w0 = Clock::now();
         any_late() && Clock::now() - w0 < std::chrono::milliseconds(kLateTimeMs);) {   // the last layer's
        settle(false);
        platform::cpu_relax();
    }
    settle(true);
    const bool sampled = head_sampling_ && ((!sampling_.greedy && sampling_.temperature > 0.0f) || hist_d_ != nullptr);
    const bool whole = shead_ != nullptr && (logits_wanted_ || sampled);
    if (shead_ != nullptr) {   // the head's input is handed over after the last layer: the second GPU's part then
        ++hand_n_;
        const Clock::time_point h0 = Clock::now();
        while (*(volatile uint32_t*) shead_->handoff() < hand_n_) {
            platform::cpu_relax();
            if (Clock::now() - h0 > std::chrono::milliseconds(kTailWaitMs)) {
                err = std::string("verify: the head's input never came (") + cudaGetErrorString(cudaStreamQuery(cs_)) +
                      ")";
                return release();
            }
        }
        if (!shead_->submit(T, whole, err)) return false;
        ++done_n_;
    }
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (se != cudaSuccess) {
        err = std::string("verify: ") + cudaGetErrorString(se);
        return false;
    }
    cudaStreamSynchronize(copy_);   // no host function of this window may raise flag B in the next one
    if (shead_ != nullptr) {        // each token's larger logit; on equality this GPU's, the lower index
        if (!shead_->wait(done_n_, err)) return false;
        for (int t = 0; t < T; ++t) {
            const float v1 = ((volatile float*) io_.val.h)[t], v2 = ((volatile const float*) shead_->val())[t];
            if (v2 > v1) ((volatile int32_t*) io_.out.h)[t] = (int32_t) (shead_->split() + shead_->idx()[t]);
        }
        if (whole) join_rows(head_full_, n_vocab_, head_logits_, head_rows_, shead_->logits(), T, cs_);
    }
    // a sampled or penalized request: the head's sampling again, after the graph (see set_sampling)
    if (sampled) {
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        sample_tokens(shead_ != nullptr ? head_full_ : head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp,
                      io_.out.d, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = "verify: the head sampling failed";
            return false;
        }
    }
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) io_.out.h)[t];
    if (prof_ != nullptr && G == 1) prof_->add(T, g, n_tiers_);
    VDBG("window done\n");
    ++windows;
    return true;
}

bool Verifier::copy_logits(int T, float* out, std::string& err) const {
    if (shead_ != nullptr && !logits_wanted_) {
        err = "verify: the logits need set_logits_wanted";
        return false;
    }
    const float* src = shead_ != nullptr ? head_full_ : head_logits_;
    if (cudaMemcpyAsync(out, src, (size_t) T * (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost, cs_) !=
            cudaSuccess ||
        cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("verify: reading the logits back: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

void Verifier::print_profile() const {
    if (prof_ != nullptr) prof_->print(n_tiers_);
}

void Verifier::ple_ahead(int t, int32_t token) {
    SessionState& ss = *ss_;
    if (!ss.ple.ready() || t < 0 || t >= max_t_) return;
    ahead_tok_[t] = token;
    int32_t prev[2] = {t >= 2 ? ahead_tok_[t - 2] : ss.ple_prev[t], t >= 1 ? ahead_tok_[t - 1] : ss.ple_prev[1]};
    uint32_t rows[PLE_N_HEADS];
    ngram_rows(&token, prev, 1, ss.ple.consts, rows);
    ss.ple.table->ahead(t, rows);
}

void Verifier::set_plan_slot(int grp) {
    const int64_t cap = sink_.cap;
    int32_t* base = io_.plan.h + (size_t) grp * (size_t) plan_i32_;
    sink_.counts = base;
    sink_.dst = base + 4 + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr2 = (unsigned long long*) (base + plan_ptr_off_) + cap;
    sink_.start2 = base + plan_ptr_off_ + 4 * cap;
    const int G = groups_[last_t_] > 0 ? groups_[last_t_] : 1;
    const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
    sink_.staging = (unsigned long long) (staging_ + (size_t) (grp * per) * hits_.layout->max_blob);
    sink_.staging_cap = per;
    if (n_tiers_ > 0) {
        sink_.gpu2_list = io_.list2.h + (size_t) grp * (size_t) list2_stride_;
        for (int t = 0; t < n_tiers_; ++t) sink_.tier_flag[t] = tier_flag(grp, t);
        sink_.ring = cur_layer_ + 1;
    }
}

// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) {
#if defined(_WIN32)
    volatile long* f = (volatile long*) flag;
    long cur = *f;
    while ((uint32_t) cur < value) {
        const long prev = _InterlockedCompareExchange(f, (long) value, cur);
        if (prev == cur) break;
        cur = prev;
    }
#else
    uint32_t cur = __atomic_load_n((uint32_t*) flag, __ATOMIC_SEQ_CST);
    while (cur < value &&
           !__atomic_compare_exchange_n((uint32_t*) flag, &cur, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
#endif
}

// The PCIe share by DMA.  The copy engine moves the blobs while the CPU computes its own share and the
// GPU its VRAM experts; a host function raises flag B when they have landed (the graph waits for it before the PCIe
// groups).  Staging is split between the two token groups of a split window.
void Verifier::fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes) {
    Verifier* v = (Verifier*) ctx;
    const uint32_t want = v->cur_layer_ + 1;
    if (n <= 0) {
        raise_flag(v->io_.flagB.h + v->cur_group_, want);
        return;
    }
    uint8_t* stage = (uint8_t*) v->sink_.staging;   // this group's half in a split window
    for (int i = 0; i < n; ++i)
        cudaMemcpyAsync(stage + (size_t) i * bytes, src[i], bytes, cudaMemcpyHostToDevice, v->copy_);
    FlagSet& fs = v->flag_sets_[v->cur_layer_ % (sizeof v->flag_sets_ / sizeof v->flag_sets_[0])];
    fs.flag = v->io_.flagB.h + v->cur_group_;
    fs.value = want;
    cudaLaunchHostFunc(
        v->copy_,
        [](void* p) {
            FlagSet* s = (FlagSet*) p;
            raise_flag(s->flag, s->value);
        },
        &fs);
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    platform::device_store_fence();
    *(volatile uint32_t*) v->io_.flagA.h = v->cur_layer_ + 1;
}

bool Verifier::commit(int n_keep, std::string& err, bool wait) {
    if (released_) {
        err = kReleased;
        return false;
    }
    if (n_keep < 1 || n_keep > last_t_) {
        err = "verify: commit count out of range";
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    io_.commit.h[0] = n_keep;
    io_.commit.h[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) io_.commit.h[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    if (last_t_ > 1) {   // a one-token window has advanced the state itself (WindowRecorder::gdn)
        std::atomic_thread_fence(std::memory_order_seq_cst);
        const cudaError_t le = cudaGraphLaunch(commit_exec_, cs_);
        if (le != cudaSuccess) {
            err = std::string("verify: commit launch: ") + cudaGetErrorString(le);
            return false;
        }
        (void) cudaStreamQuery(cs_);   // submit now, not at the next driver call
        commit_pending_ = true;
    }
    for (int t = 0; t < n_keep; ++t) {
        ss_->ple_prev[0] = ss_->ple_prev[1];
        ss_->ple_prev[1] = last_tokens_[t];
    }
    ms_commit += ms_since(t0);
    return !wait || wait_commit(err);
}

bool Verifier::wait_commit(std::string& err) {
    if (!commit_pending_) return true;
    const Clock::time_point t0 = Clock::now();
    commit_pending_ = false;
    const cudaError_t se = cudaStreamSynchronize(cs_);
    ms_commit += ms_since(t0);
    if (se != cudaSuccess) {
        err = std::string("verify: commit: ") + cudaGetErrorString(se);
        return false;
    }
    return true;
}

}   // namespace lamina::core
