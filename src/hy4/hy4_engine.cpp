// src/hy4/hy4_engine.cpp - the Hy4-flash engine's host methods (hy4_engine.hpp) but the expert slots'
// (hy4_slots.cpp): its buffers, caches and their growth, the state the conversation cache keeps, a forward's host
// part and the CPU's experts, the drafters' host part; the prompt path's plans and buffers.
#include "hy4_engine.hpp"
#include "hy4_stage.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/poll_wait.hpp"
#include "lamina/core/state_copy.hpp"
#include "lamina/platform/cpu_arch.hpp"

namespace lamina::hy4 {

CopyQueue::CopyQueue(int d, cudaStream_t s, size_t blob) : dev(d), st(s), stage_bytes(blob) {
    th = std::thread([this] { run(); });
}

CopyQueue::~CopyQueue() {
    {
        std::lock_guard<std::mutex> lk(mu);
        quit = true;
    }
    cv.notify_all();
    th.join();
    for (int i = 0; i < kStage; ++i) {
        if (staged[i] != nullptr) {
            (void) cudaEventSynchronize(staged[i]);
            (void) cudaEventDestroy(staged[i]);
        }
        if (stage[i] != nullptr) (void) cudaFreeHost(stage[i]);
    }
}

void Engine::dump_route(int32_t kind, int32_t layer, int32_t rows, const int32_t* ids_) {
    if (!route_dump) return;
    const std::lock_guard<std::mutex> lk(route_mu);
    const int32_t hdr[3] = {kind, layer, rows};
    std::fwrite(hdr, 4, 3, route_dump);
    if (rows > 0) std::fwrite(ids_, 4, (size_t) rows * (size_t) m->g.top_k, route_dump);
    if (kind >= 2) std::fflush(route_dump);
}

void Engine::ph(int k) {
    if (trace < 3 || ph_rows == 0) return;
    CK(cudaStreamSynchronize(st));
    tr.phase[ph_rows][k] += ms_since(ph_t);
    ph_t = Clock::now();
}

double Engine::ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

void Engine::trace_print(const char* what) {
    if (!trace) return;
    Trace::Part all;
    auto line = [&](const char* rows, const Trace::Part& x) {
        const double f = 1.0 / (double) x.n, L = x.layers ? 1.0 / (double) x.layers : 0.0;
        std::fprintf(stderr,
                     "lamina: trace (%s): %s: %lld forwards, %.2f ms each: the table %.2f, the waits for a "
                     "layer's routing %.2f, the holders %.2f, the tiers' launches %.2f, the pool %.2f (in %.0f%% of "
                     "the layers, %.1f experts, %.1f entries), the tiers' rows after it %.2f (a tier in %.0f%%), the "
                     "main GPU after them %.2f, the segments' launches %.2f\n",
                     what, rows, (long long) x.n, x.ms * f, x.table * f, x.route * f, x.scan * f, x.tier_launch * f,
                     x.pool * f, 100.0 * (double) x.pool_layers * L, (double) x.cpu_experts * f,
                     (double) x.cpu_entries * f, x.tier_wait * f, 100.0 * (double) x.tier_layers * L, x.main_tail * f,
                     x.launch * f);
    };
    for (int t = 1; t <= kMaxT; ++t) {
        const Trace::Part& x = tr.by[t];
        if (x.n == 0) continue;
        line((std::to_string(t) + (t == 1 ? " row" : " rows")).c_str(), x);
        all.ms += x.ms, all.table += x.table, all.route += x.route, all.scan += x.scan;
        all.tier_launch += x.tier_launch, all.pool += x.pool, all.tier_wait += x.tier_wait;
        all.main_tail += x.main_tail, all.launch += x.launch;
        all.n += x.n, all.layers += x.layers, all.pool_layers += x.pool_layers, all.tier_layers += x.tier_layers;
        all.cpu_experts += x.cpu_experts, all.cpu_entries += x.cpu_entries;
    }
    if (all.n > 0) {
        line("all", all);
        if (trace >= 3)
            for (int t = 1; t <= kMaxT; ++t) {
                if (tr.by[t].n == 0) continue;
                std::string txt;
                double sum = 0;
                for (int k = 0; k < kPhases; ++k) {
                    char b[96];
                    std::snprintf(b, sizeof b, "%s%s %.2f", k ? ", " : "", kPhaseNames[k],
                                  tr.phase[t][k] / (double) tr.by[t].n);
                    txt += b;
                    sum += tr.phase[t][k];
                }
                std::fprintf(stderr, "lamina: trace (%s): the main GPU's ms a forward of %d row%s, %.2f: %s\n", what, t,
                             t == 1 ? "" : "s", sum / (double) tr.by[t].n, txt.c_str());
            }
        std::fprintf(stderr, "lamina: trace (%s): a forward's logits waited for %.2f ms, its drafts took %.2f\n", what,
                     tr.logits / (double) all.n, tr.draft / (double) all.n);
        std::string by_layer;
        for (int i = 0; i < 64; ++i) {
            if (tr.l_ent[i] == 0) continue;
            char b[32];
            std::snprintf(b, sizeof b, " %d:%.0f", i, 100.0 * (double) tr.l_cpu[i] / (double) tr.l_ent[i]);
            by_layer += b;
        }
        std::fprintf(stderr, "lamina: trace (%s): the CPU's %% of the routed entries by layer:%s\n", what,
                     by_layer.c_str());
    }
    tr = Trace{};
}

int Engine::n_chunks_max() const {
    const auto chunks = [](int64_t cells) { return (int) ((cells + hy4k::kAttnChunk - 1) / hy4k::kAttnChunk); };
    return std::max({chunks(m->g.idx_top_k), chunks(m->g.n_swa), chunks(dfly_ld)});
}

void Engine::init(Model& model, int64_t max_ctx, int threads) {
    m = &model;
    {   // the main GPU's reserve before the K/V's first cells take the free VRAM (place_slots keeps it)
        int dev = 0;
        CK(cudaGetDevice(&dev));
        kReserve = (size_t) lamina::core::gpu_default_reserve(dev);
    }
    if (m->dfly.on)
        dfly_ld = (int) ((m->g.idx_top_k + m->dfly.width + hy4k::kAttnChunk - 1) / hy4k::kAttnChunk * hy4k::kAttnChunk);
    const auto& g = m->g;
    ctx = (max_ctx + g.idx_pool - 1) / g.idx_pool * g.idx_pool;
    ring = g.n_swa + kMaxT;
    make_streams();
    make_buffers();
    const size_t kv_bytes = make_caches();
    attention_smem();
    drafter_buffers();
    std::fprintf(stderr, "lamina: %lld cells of context: K/V (%s) and pooled keys %.2f GiB%s\n", (long long) ctx,
                 kv_q8 ? "q8_0" : "fp16", (double) kv_bytes / (double) (1ull << 30),
                 elastic ? ", mapped as the context grows (the main GPU's expert slots give way)" : "");
    pool = std::make_unique<C::ExpertPool>(threads);
    std::string err;
    if (!reader.open(m->table_path, m->table_off, m->g.eng_rows, 256, (uint64_t) 1 << 20, err, true,
                     (uint32_t) m->g.eng_dim)) {
        std::fprintf(stderr, "lamina: the Engram table: %s\n", err.c_str());
        throw Fatal{1};
    }
    if (ssd_keepalive) reader.set_keepalive(100.0, 30.0);
}

void Engine::make_streams() {
    st = stream_new();
    ev = event_new();
    ev_mtp = event_new();
    for (cudaStream_t* b : {&sb1, &sb2}) {
        *b = stream_new();
    }
    for (cudaEvent_t* e : {&ev_fork, &ev_j1, &ev_j2, &ev_q}) {
        *e = event_new();
    }
    ev_moe = ev;
}

void Engine::make_buffers() {
    const auto& g = m->g;
    const size_t T = kMaxT, N = (size_t) g.n_embd, hc = (size_t) g.hc;
    size_t hmax = 0;
    for (const Layer& ly : m->layers) hmax = std::max<size_t>(hmax, (size_t) ly.H);
    const size_t QH = hmax * (size_t) g.k_head, VH = hmax * (size_t) g.v_head;
    const size_t q81 = kQ8_1Bytes;
    const size_t widest = std::max<size_t>({N, (size_t) g.n_ff, QH, VH});
    X = dalloc<float>(T * hc * N);
    xh = dalloc<float>(T * N);
    xn = dalloc<float>(T * N);
    y = dalloc<float>(T * N);
    sy = dalloc<float>(T * N);
    emb = dalloc<float>(T * N);
    post = dalloc<float>(T * hc);
    hc_part = dalloc<float>(T * hy4k::kHcSlices * 9);
    xq = dalloc<uint8_t>(T * widest / 32 * q81);
    qa = dalloc<float>(T * (size_t) g.q_lora);
    qrq = dalloc<uint8_t>(T * (size_t) g.q_lora / 32 * q81);
    q = dalloc<float>(T * QH);
    qnope = dalloc<float>(T * hmax * (size_t) g.nope());
    qnq = dalloc<uint8_t>(T * hmax * (size_t) g.nope() / 32 * q81);
    qabs = dalloc<float>(T * hmax * (size_t) hy4k::kKvRow);
    kva = dalloc<float>(T * (size_t) g.kv_row());
    gt = dalloc<float>(T * VH);
    part = dalloc<float>(T * (size_t) n_chunks_max() * hmax * (hy4k::kLatent + 2));
    att = dalloc<float>(T * hmax * hy4k::kLatent);
    attq = dalloc<uint8_t>(T * hmax * hy4k::kLatent / 32 * q81);
    o = dalloc<float>(T * VH);
    oq = dalloc<uint8_t>(T * VH / 32 * q81);
    fg = dalloc<float>(T * (size_t) g.n_ff);
    fu = dalloc<float>(T * (size_t) g.n_ff);
    fh = dalloc<float>(T * (size_t) g.n_ff);
    hq = dalloc<uint8_t>(T * (size_t) std::max(g.n_ff, g.n_ff_exp) / 32 * q81);
    logits_r = dalloc<float>(T * (size_t) g.n_expert);
    ids = dalloc<int32_t>(T * (size_t) g.top_k);
    wts = dalloc<float>(T * (size_t) g.top_k);
    rin = dalloc<float>(T * (size_t) g.n_latent);
    sg = dalloc<float>(T * (size_t) g.n_ff_exp);
    su = dalloc<float>(T * (size_t) g.n_ff_exp);
    sh = dalloc<float>(T * (size_t) g.n_ff_exp);
    parts = dalloc<float>(T * (size_t) g.top_k * (size_t) g.n_latent);
    moe = dalloc<float>(T * (size_t) g.n_latent);
    moeq = dalloc<uint8_t>(T * (size_t) g.n_latent / 32 * q81);
    const size_t n_mod = g.eng_layers.size(), eh = (size_t) g.eng_heads(), ed = (size_t) g.eng_dim;
    eraw = dalloc<uint8_t>(n_mod * T * eh * ed);
    erows = dalloc<float>(T * eh * ed);
    erq = dalloc<uint8_t>(T * eh * ed / 32 * q81);
    ekv = dalloc<float>(T * (hc + 1) * N);
    evalid = dalloc<float>(T);
    const size_t ih = (size_t) g.idx_heads, idd = (size_t) g.idx_dim;
    iq = dalloc<float>(T * ih * idd);
    ik = dalloc<float>(T * idd);
    ikq = dalloc<uint8_t>(T * idd / 32 * q81);
    ivg = dalloc<float>(T * 2 * idd);
    iw = dalloc<float>(T * ih);
    scores = dalloc<float>(T * (size_t) score_row());
    sel_steps = dalloc<int32_t>(T * lamina::kernels::kStepCount);
    cells_swa = dalloc<int32_t>(T * (size_t) g.n_swa);
    cells_sel = dalloc<int32_t>(T * (size_t) g.idx_top_k);
    n_swa = dalloc<int32_t>(T);
    n_sel = dalloc<int32_t>(T);
    logits = dalloc<float>(T * (size_t) g.n_vocab);
    tok_d = dalloc<int32_t>(T);
    pos_d = dalloc<int32_t>(T);
    h_rin = halloc<float>(T * (size_t) g.n_latent);
    h_out = hmapped<float>(T * (size_t) g.top_k * (size_t) g.n_latent, &h_out_d);
    h_valid = halloc<float>(T);
    h_ids = halloc<int32_t>(T * (size_t) g.top_k);
    h_tok = halloc<int32_t>(T);
    pick_d = dalloc<int32_t>(2);
    h_pick = halloc<int32_t>(2);
    h_pos = halloc<int32_t>(T);
    if (vision) {
        img_rows_d = dalloc<float>(T * N);
        img_slot_d = dalloc<int32_t>(T);
        h_img = halloc<float>(T * N);
        h_slot = halloc<int32_t>(T);
        mrope_d = dalloc<int32_t>((size_t) ctx * 3);
        mr.s1 = (int) g.mrope[1];
        mr.s2 = (int) g.mrope[2];
        mrope_identity = false;
        mrope_set(nullptr);
        mr.tab = mrope_d;
    }
    for (size_t li = 0; li < m->layers.size(); ++li)
        if (!m->layers[li].dense) moe_layers.push_back((int) li);
    for (const int64_t l : g.eng_layers)   // a segment ends with an MoE layer's front
        eng_seg.push_back((int) (std::lower_bound(moe_layers.begin(), moe_layers.end(), (int) l) - moe_layers.begin()));
    h_raw = halloc<uint8_t>(n_mod * T * eh * ed);
    h_rows = halloc<uint32_t>(n_mod * T * eh);
    acts = (uint8_t*) heap_new(T * C::kNativeActBytes);
    const size_t n_ent = T * (size_t) g.top_k;
    grp_ptr = dalloc<unsigned long long>(n_ent + 1);
    grp_start = dalloc<int32_t>(n_ent + 2);
    n_groups = dalloc<int32_t>(1);
    ent_dst = dalloc<int32_t>(n_ent);
    ent_tok = dalloc<int32_t>(n_ent);
    h_miss = hmapped<int32_t>(n_ent, &h_miss_d);
    rinq = dalloc<uint8_t>(T * (size_t) g.n_latent / 32 * q81);
    escr = dalloc<uint8_t>(K::native_expert_scratch_bytes((int64_t) n_ent, g.n_ff_exp));
}

size_t Engine::make_caches() {
    const auto& g = m->g;
    const size_t idd = (size_t) g.idx_dim;
    // the caches: the window layers' rings; the sparse layers' cells and pooled keys for the whole context, or
    // (grown) address ranges for it that ensure() maps as the positions come
    elastic = elastic && lamina::core::vmm_available();
    cl.assign(m->layers.begin(), m->layers.end());
    if (m->has_mtp) cl.push_back(std::ref(m->mtp));
    size_t kv_bytes = 0;
    for (Layer& l : cl) {
        l.kv_cells = l.swa ? ring : ctx;
        l.kv_q8 = kv_q8 && !l.swa;   // the window layers' rings stay halves (512 cells each)
        const size_t kb = (size_t) l.kv_cells * l.kv_row(), pb = (size_t) (ctx / g.idx_pool) * idd * 4;
        if (!l.swa && elastic) {
            l.kv_vm = std::make_shared<lamina::core::VmmRange>();
            l.pooled_vm = std::make_shared<lamina::core::VmmRange>();
            if (!l.kv_vm->reserve(kb) || !l.pooled_vm->reserve(pb)) {
                std::fprintf(stderr, "lamina: the K/V's address range could not be reserved\n");
                throw Fatal{1};
            }
            l.kv = l.kv_vm->base();
            l.pooled = (float*) l.pooled_vm->base();
        } else {
            l.kv = dalloc<uint8_t>(kb);
            if (l.has_idx) l.pooled = dalloc<float>((size_t) (ctx / g.idx_pool) * idd);
        }
        kv_bytes += kb + (l.has_idx ? pb : 0);
        if (l.has_idx) l.tail = dalloc<float>((size_t) kTail * 2 * idd);
    }
    if (elastic) ensure(std::min<int64_t>(ctx, kKvStep));
    return kv_bytes;
}

void Engine::drafter_buffers() {
    const auto& g = m->g;
    const size_t T = kMaxT, N = (size_t) g.n_embd;
    const size_t q81 = kQ8_1Bytes;
    if (m->dfly.on) {
        const size_t nl = m->dfly.layers.size(), W = (size_t) m->dfly.width;
        snap_cells = dalloc<int32_t>(nl * T * (size_t) g.idx_top_k);
        snap_n = dalloc<int32_t>(nl * T);
        dfly_cells = dalloc<int32_t>(nl * W * (size_t) dfly_ld);
        dfly_n = dalloc<int32_t>(nl * W);
        dfly_h = dalloc<float>(W * N);
        dfly_res = dalloc<float>(W * N);
        dfly_out = dalloc<float>(W * N);
        dfly_cat = dalloc<float>(2 * N);
        dfly_catq = dalloc<uint8_t>(2 * N / 32 * q81);
        dfly_d = dalloc<float>(N);
        dfly_prm_d = dalloc<int32_t>(4);
        h_dfly_prm = halloc<int32_t>(4);
        dfly_ring = dalloc<float>(N);
        for (size_t i = 0; i < nl; ++i) {   // the K/V of its trunk layer; its cells from the block's pass
            Layer& d = m->dfly.layers[i];
            d.kv = m->layers[(size_t) m->dfly.target[i]].kv;
            d.kv_q8 = m->layers[(size_t) m->dfly.target[i]].kv_q8;
            d.ext_cells = dfly_cells + i * W * (size_t) dfly_ld;
            d.ext_n = dfly_n + i * W;
            d.ext_ld = dfly_ld;
        }
    }
    if (m->has_mtp || m->dfly.on) {
        hring = dalloc<float>((size_t) kHRing * N);
        CK(cudaMemset(hring, 0, (size_t) kHRing * N * 4));
    }
    if (drafts_on) {
        draft_head.make({GgmlType::BF16, (int) N, g.n_vocab, m->head}, st);
        if (draft_head.on()) draft_xq = dalloc<uint8_t>(N / 32 * q81);
        else draft_lg = dalloc<float>((size_t) g.n_vocab);
    }
    if (m->has_mtp) {
        mtp_cat = dalloc<float>(T * 2 * N);
        mtp_catq = dalloc<uint8_t>(T * 2 * N / 32 * q81);
        mtp_x = dalloc<float>(T * N);
        mtp_hs = dalloc<float>(T * N);
        mtp_h = dalloc<float>(T * N);
        mtp_src = dalloc<int32_t>(T);
        h_src = halloc<int32_t>(T);
        m->mtp.use.assign((size_t) g.n_expert, 0.f);
        m->mtp.total.assign((size_t) g.n_expert, 0.f);
    }
}

int Engine::dfly_slot(int il) const {
    for (size_t i = 0; i < m->dfly.target.size(); ++i)
        if (m->dfly.target[i] == il) return (int) i;
    return -1;
}

Engine::~Engine() {   // (the ranges free their own chunks with the model)
    if (route_dump) std::fclose(route_dump);
    for (Gpu& gp : gpus)
        if (gp.spare) {
            const lamina::core::OnDevice ds(gp.dev);
            gp.spare->release_all();
        }
    spare.release_all();
}

int64_t Engine::kv_need(int64_t cells) const {
    const uint64_t G = lamina::core::vmm_granularity();
    int64_t n = 0;
    for (const Layer& l : cl) {
        if (!l.kv_vm) continue;
        const int64_t kc = (int64_t) (((uint64_t) cells * l.kv_row() + G - 1) / G);
        const int64_t pc = (int64_t) (((uint64_t) (cells / m->g.idx_pool) * (uint64_t) m->g.idx_dim * 4 + G - 1) / G);
        for (int64_t c = 0; c < std::min(kc, l.kv_vm->chunks()); ++c) n += l.kv_vm->mapped(c) ? 0 : 1;
        for (int64_t c = 0; c < std::min(pc, l.pooled_vm->chunks()); ++c) n += l.pooled_vm->mapped(c) ? 0 : 1;
    }
    return n;
}

void Engine::ensure(int64_t cells) {
    if (!elastic || cells <= kv_mapped) return;
    const int64_t target = std::min<int64_t>(ctx, (cells + kKvStep - 1) / kKvStep * kKvStep);
    const int64_t need = kv_need(target);
    CK(cudaStreamSynchronize(st));
    const uint64_t G = lamina::core::vmm_granularity();
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    const int64_t free_chunks = fr > kReserve ? (int64_t) ((fr - kReserve) / G) : 0;
    if ((int64_t) spare.size() + free_chunks < need) {
        settle(true);   // no copy in flight into a slot that moves or goes
        shrink_slots(0, need - (int64_t) spare.size() - free_chunks);
    }
    auto take = [&] { return spare.take(); };
    for (Layer& l : cl) {
        if (!l.kv_vm) continue;
        const int64_t kc = (int64_t) (((uint64_t) target * l.kv_row() + G - 1) / G);
        const int64_t pc = (int64_t) (((uint64_t) (target / m->g.idx_pool) * (uint64_t) m->g.idx_dim * 4 + G - 1) / G);
        if (!l.kv_vm->map_range(0, kc, take) || !l.pooled_vm->map_range(0, pc, take)) {
            std::fprintf(stderr, "lamina: no VRAM for %lld cells of context\n", (long long) target);
            throw Fatal{1};
        }
    }
    kv_mapped = target;
}

namespace {
/// Layer l's slots' range on GPU gi, null where they cannot lend
lamina::core::VmmRange* slot_vm(const Layer& l, int gi) {
    return l.held.size() > (size_t) gi ? l.held[(size_t) gi].vm.get() : nullptr;
}
}   // namespace

void Engine::shrink_slots(int gi, int64_t chunks) {
    if (gpus.empty() || gpus[(size_t) gi].S <= 0) {
        std::fprintf(stderr, "lamina: no VRAM left for the context\n");
        throw Fatal{1};
    }
    const uint64_t G = lamina::core::vmm_granularity();
    Gpu& gp = gpus[(size_t) gi];
    const lamina::core::OnDevice ds(gp.dev, gi > 0);
    int S = gp.S;
    auto freed = [&](int s2) {   // chunks past s2 slots in every layer
        int64_t n = 0;
        for (const Layer& l : m->layers)
            if (const auto* vm = slot_vm(l, gi))
                for (int64_t c = (int64_t) (((uint64_t) s2 * l.stride + G - 1) / G); c < vm->chunks(); ++c)
                    n += vm->mapped(c) ? 1 : 0;
        return n;
    };
    int s2 = S;
    while (s2 > 0 && freed(s2) < chunks) --s2;
    if (freed(s2) < chunks) {
        std::fprintf(stderr, "lamina: no VRAM left for the context\n");
        throw Fatal{1};
    }
    int moved = 0, gone = 0;
    for (Layer& l : m->layers) {
        if (slot_vm(l, gi) == nullptr) continue;
        SlotSet& sl = l.held[(size_t) gi];
        std::vector<int32_t> res;   // the residents, most used first
        for (int k = 0; k < sl.n; ++k)
            if (sl.slot_expert[(size_t) k] >= 0) res.push_back(sl.slot_expert[(size_t) k]);
        std::stable_sort(res.begin(), res.end(),
                         [&](int32_t a, int32_t b) { return l.use[(size_t) a] > l.use[(size_t) b]; });
        std::vector<char> keep(l.use.size(), 0);
        for (size_t i = 0; i < res.size() && (int) i < s2; ++i) keep[(size_t) res[i]] = 1;
        std::vector<int> holes;   // slots that stay, not holding a kept expert
        for (int k = 0; k < s2; ++k) {
            const int32_t e = sl.slot_expert[(size_t) k];
            if (e < 0 || !keep[(size_t) e]) holes.push_back(k);
        }
        size_t hi = 0;
        for (int k = s2; k < sl.n; ++k) {   // a kept expert above the line moves into a hole
            const int32_t e = sl.slot_expert[(size_t) k];
            if (e < 0) continue;
            if (keep[(size_t) e] && hi < holes.size()) {
                const int h = holes[hi++];
                if (sl.slot_expert[(size_t) h] >= 0) {
                    sl.slot_of[(size_t) sl.slot_expert[(size_t) h]] = -1;
                    ++gone;
                }
                CK(cudaMemcpyAsync(sl.slots + (size_t) h * l.stride, sl.slots + (size_t) k * l.stride, l.fmt.bytes,
                                   cudaMemcpyDeviceToDevice, gp.st));
                sl.slot_expert[(size_t) h] = e;
                sl.slot_of[(size_t) e] = h;
                ++moved;
            } else {
                sl.slot_of[(size_t) e] = -1;
                ++gone;
            }
            sl.slot_expert[(size_t) k] = -1;
        }
        sl.n = s2;
        sl.slot_expert.resize((size_t) s2);
        upload_table(l, gi);
    }
    CK(cudaStreamSynchronize(gp.st));
    for (Layer& l : m->layers)
        if (auto* vm = slot_vm(l, gi))
            spare_of(gi).unmap_from(*vm, (int64_t) (((uint64_t) s2 * l.stride + G - 1) / G), vm->chunks());
    gp.S = s2;
    std::fprintf(stderr,
                 "lamina: the context takes %s expert slots %d -> %d a layer (%d experts moved "
                 "down, %d gone)\n",
                 whose(gi).c_str(), S, s2, moved, gone);
}

int Engine::lent_layers() const {
    int n = 0;
    for (const Layer& l : m->layers) n += slot_vm(l, 0) != nullptr ? 1 : 0;
    return n;
}

bool Engine::lend_chunks(int gi, int64_t n) {
    if (!elastic || gpus.empty() || (gi > 0 && !gpus[(size_t) gi].spare)) return false;
    Gpu& gp = gpus[(size_t) gi];
    const lamina::core::OnDevice ds(gp.dev, gi > 0);
    const lamina::core::VmmPool& pool_ = spare_of(gi);
    if ((int64_t) pool_.size() >= n) return true;
    const uint64_t G = lamina::core::vmm_granularity();
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    const size_t keep = reserve_of(gi);
    const int64_t free_chunks = fr > keep ? (int64_t) ((fr - keep) / G) : 0;
    const int64_t short_by = n - (int64_t) pool_.size() - free_chunks;
    if (short_by <= 0) return true;
    if (gp.S <= 0) return false;
    {   // the slots' chunks past their first quarter at most (a smaller card keeps some of its slots, or declines)
        int64_t can = 0;
        for (const Layer& l : m->layers)
            if (const auto* vm = slot_vm(l, gi))
                for (int64_t c = (int64_t) (((uint64_t) (gp.S / 4) * l.stride + G - 1) / G); c < vm->chunks(); ++c)
                    can += vm->mapped(c) ? 1 : 0;
        if (short_by > can) return false;
    }
    CK(cudaStreamSynchronize(gp.st));
    settle(true);                                // no copy in flight into a slot that moves or goes
    gp.lent_from.assign(m->layers.size(), {});   // the residents, for queue_restore
    for (size_t li = 0; li < m->layers.size(); ++li) {
        const Layer& l = m->layers[li];
        if (l.dense || l.held.empty()) continue;
        for (const int32_t e : l.held[(size_t) gi].slot_expert)
            if (e >= 0) gp.lent_from[li].push_back(e);
    }
    shrink_slots(gi, short_by);
    return true;
}

int Engine::queue_restore(int gi) {
    Gpu& gp = gpus[(size_t) gi];
    gp.restore.clear();
    gp.restore_next = 0;
    for (size_t li = 0; li < gp.lent_from.size() && li < m->layers.size(); ++li) {
        Layer& l = m->layers[li];
        if (gp.lent_from[li].empty() || l.held.empty()) continue;
        std::vector<int32_t> back;
        for (const int32_t e : gp.lent_from[li]) {
            bool held = l.moving[(size_t) e] != 0;
            for (const SlotSet& hs : l.held) held = held || (hs.n > 0 && hs.slot_of[(size_t) e] >= 0);
            if (!held) back.push_back(e);
        }
        std::stable_sort(back.begin(), back.end(),
                         [&](int32_t a, int32_t b) { return l.use[(size_t) a] > l.use[(size_t) b]; });
        const SlotSet& hs = l.held[(size_t) gi];
        size_t bi = 0;
        for (int k = 0; k < hs.n && bi < back.size(); ++k)
            if (hs.slot_expert[(size_t) k] == -1) gp.restore.push_back({1e9f, (int) li, gi, k, back[bi++], -1});
    }
    gp.lent_from.clear();
    const int n = (int) gp.restore.size();
    pump();
    if (!adapt) drain();
    return n;
}

int64_t Engine::slot_chunks_lacking(int gi, int n) const {
    const uint64_t G = lamina::core::vmm_granularity();
    int64_t k = 0;
    for (const Layer& l : m->layers)
        if (const auto* vm = slot_vm(l, gi)) {
            const int64_t hi = (int64_t) (((uint64_t) n * l.stride + G - 1) / G);
            for (int64_t c = 0; c < std::min(hi, vm->chunks()); ++c) k += vm->mapped(c) ? 0 : 1;
        }
    return k;
}

void Engine::grow_slots(int gi, int s2) {
    Gpu& gp = gpus[(size_t) gi];
    const lamina::core::OnDevice ds(gp.dev, gi > 0);
    const int S = gp.S;
    const uint64_t G = lamina::core::vmm_granularity();
    auto take = [&] { return spare_of(gi).take(); };
    for (Layer& l : m->layers) {
        auto* vm = slot_vm(l, gi);
        if (vm == nullptr) continue;
        const int64_t hi = (int64_t) (((uint64_t) s2 * l.stride + G - 1) / G);
        if (!vm->map_range(0, hi, take)) {
            std::fprintf(stderr, "lamina: %s slots could not grow back past %d\n", whose(gi).c_str(), S);
            return;
        }
    }
    for (Layer& l : m->layers) {
        if (slot_vm(l, gi) == nullptr) continue;
        l.held[(size_t) gi].n = s2;
        l.held[(size_t) gi].slot_expert.resize((size_t) s2, -1);
    }
    gp.S = s2;
    std::fprintf(stderr, "lamina: %s expert slots back %d -> %d a layer\n", whose(gi).c_str(), S, s2);
}

void Engine::slots_back(int gi) {
    if (!elastic || gpus.empty()) return;
    Gpu& gp = gpus[(size_t) gi];
    const int top = gp.s_max + (gi == 0 && base_lent ? lend_slots : 0);
    if (gp.S >= top) return;
    const lamina::core::OnDevice ds(gp.dev, gi > 0);
    size_t fr = 0, tot = 0;
    CK(lamina::core::device_mem_info(&fr, &tot));
    const int64_t avail = spare_of(gi).room(fr, reserve_of(gi));
    int s2 = gp.S;
    while (s2 < top && slot_chunks_lacking(gi, s2 + 1) <= avail) ++s2;
    if (s2 > gp.S) grow_slots(gi, s2);
}

void Engine::relax() {
    if (!elastic || gpus.empty()) return;
    const uint64_t G = lamina::core::vmm_granularity();
    const int64_t target = std::min<int64_t>(ctx, (pos() + 2 * kKvStep + kKvStep - 1) / kKvStep * kKvStep);
    if (kv_mapped <= target || gpus[0].S >= gpus[0].s_max) return;
    {
        const lamina::core::WarmUp::Pause wp(&warm);
        CK(cudaDeviceSynchronize());
    }
    for (Layer& l : cl) {
        if (!l.kv_vm) continue;
        const int64_t kc = (int64_t) (((uint64_t) target * l.kv_row() + G - 1) / G);
        const int64_t pc = (int64_t) (((uint64_t) (target / m->g.idx_pool) * (uint64_t) m->g.idx_dim * 4 + G - 1) / G);
        spare.unmap_from(*l.kv_vm, kc, l.kv_vm->chunks());
        spare.unmap_from(*l.pooled_vm, pc, l.pooled_vm->chunks());
    }
    kv_mapped = target;
    // the slots back while the spare chunks cover a whole slot more in every layer
    const int S = gpus[0].S;
    int s2 = S;
    while (s2 < gpus[0].s_max && slot_chunks_lacking(0, s2 + 1) <= (int64_t) spare.size()) ++s2;
    if (s2 > S) grow_slots(0, s2);
    spare.release_all();
}

size_t Engine::snap_bytes() const {
    size_t n = 0;
    for (const Layer& l : cl) {
        if (l.swa) n += (size_t) l.kv_cells * l.kv_row();
        if (l.has_idx) n += (size_t) kTail * 2 * (size_t) m->g.idx_dim * 4;
    }
    if (hring) n += (size_t) kHRing * (size_t) m->g.n_embd * 4;   // the MTP block's states
    return n;
}

bool Engine::state_out(uint8_t* host) {
    size_t at = 0;
    for (const Layer& l : cl) {
        if (l.swa) {
            const size_t n = (size_t) l.kv_cells * l.kv_row();
            CK(cudaMemcpyAsync(host + at, l.kv, n, cudaMemcpyDeviceToHost, st));
            at += n;
        }
        if (l.has_idx) {
            const size_t n = (size_t) kTail * 2 * (size_t) m->g.idx_dim * 4;
            CK(cudaMemcpyAsync(host + at, l.tail, n, cudaMemcpyDeviceToHost, st));
            at += n;
        }
    }
    if (hring) CK(cudaMemcpyAsync(host + at, hring, (size_t) kHRing * m->g.n_embd * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    lamina::core::end_logits_out(host + snap_bytes(), end_logits, m->g.n_vocab);
    return true;
}

bool Engine::state_in(int64_t p, const uint8_t* host) {
    size_t at = 0;
    for (const Layer& l : cl) {
        if (l.swa) {
            const size_t n = (size_t) l.kv_cells * l.kv_row();
            CK(cudaMemcpyAsync(l.kv, host + at, n, cudaMemcpyHostToDevice, st));
            at += n;
        }
        if (l.has_idx) {
            const size_t n = (size_t) kTail * 2 * (size_t) m->g.idx_dim * 4;
            CK(cudaMemcpyAsync(l.tail, host + at, n, cudaMemcpyHostToDevice, st));
            at += n;
        }
    }
    if (hring) CK(cudaMemcpyAsync(hring, host + at, (size_t) kHRing * m->g.n_embd * 4, cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    logits_held = lamina::core::end_logits_in(host + snap_bytes(), m->g.n_vocab, held_logits);
    seq.resize((size_t) p);   // (the tokens: the request's, set once the cache has chosen)
    snap_base = -1;           // DFly's picks are not a checkpoint's
    return true;
}

void Engine::state_reset() {
    seq.clear();
    sfx_ok = 0;
    snap_base = -1;
    logits_held = false;
}

void Engine::cut(int64_t keep) {
    seq.resize((size_t) std::min<int64_t>(keep, pos()));
    sfx_ok = std::min(sfx_ok, seq.size());
}

std::vector<lamina::core::KvSpan> Engine::cells_spans(int64_t lo, int64_t hi, int64_t held, uint8_t* host) {
    const int64_t per = m->g.idx_pool;
    const size_t pk = (size_t) m->g.idx_dim * 4;
    std::vector<lamina::core::KvSpan> spans;
    for (const Layer& l : cl) {
        if (l.swa) continue;
        spans.push_back(lamina::core::kv_rows_span(l.kv, 1, 0, l.kv_row(), lo, hi, held, host, st));
        spans.push_back(lamina::core::kv_rows_span(l.pooled, 1, 0, pk, lo / per, hi / per, held / per, host, st));
    }
    return spans;
}

bool Engine::cells_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host) {
    const bool ok = lamina::core::kv_spans_queue(cells_spans(lo, hi, held, host), to_host);
    return soft(cudaStreamSynchronize(st)) && ok;
}

uint64_t Engine::cells_bytes(int64_t lo, int64_t held) const {
    const int64_t per = m->g.idx_pool;
    uint64_t n = 0;
    for (const Layer& l : cl)
        if (!l.swa) n += (uint64_t) (held - lo) * l.kv_row() + (uint64_t) (held / per - lo / per) * m->g.idx_dim * 4;
    return n;
}

void Engine::cells_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const {
    const int64_t per = m->g.idx_pool, gn = hi / per - lo / per;
    const size_t pk = (size_t) m->g.idx_dim * 4;
    for (const Layer& l : cl) {
        if (l.swa) continue;
        const size_t kr = l.kv_row();
        std::memcpy(out, copy + (size_t) lo * kr, (size_t) (hi - lo) * kr);
        out += (size_t) (hi - lo) * kr;
        copy += (size_t) held * kr;
        std::memcpy(out, copy + (size_t) (lo / per) * pk, (size_t) gn * pk);
        out += (size_t) gn * pk;
        copy += (size_t) (held / per) * pk;
    }
}

void Engine::quant(const float* x, int64_t rows, int64_t n, uint8_t* out, cudaStream_t s_) {
    K::quantize_q8_1_rows(x, rows, n, out, s_ ? s_ : st);
}

void Engine::fork(cudaStream_t a, cudaStream_t b) {
    CK(cudaEventRecord(ev_fork, st));
    CK(cudaStreamWaitEvent(a, ev_fork, 0));
    if (b) CK(cudaStreamWaitEvent(b, ev_fork, 0));
}

void Engine::join(cudaStream_t a, cudaStream_t b) {
    CK(cudaEventRecord(ev_j1, a));
    CK(cudaStreamWaitEvent(st, ev_j1, 0));
    if (b) {
        CK(cudaEventRecord(ev_j2, b));
        CK(cudaStreamWaitEvent(st, ev_j2, 0));
    }
}

void Engine::mmvq(const Mat& w, const uint8_t* xq_, float* y_, int T, cudaStream_t s_) {
    K::native_mmvq(w.type, w.d, xq_, y_, w.n_in, w.n_out, T, s_);
}

void Engine::mmvq(const Mat& w, const uint8_t* xq_, float* y_, int T) {
    K::native_mmvq(w.type, w.d, xq_, y_, w.n_in, w.n_out, T, st);
}

void Engine::mrope_set(const ImgReq* ir) {
    if (mrope_d == nullptr || (ir == nullptr && mrope_identity)) return;
    mrope_h.resize((size_t) ctx * 3);
    const int64_t n = ir != nullptr ? (int64_t) ir->mrope.size() / 3 : 0;
    if (ir != nullptr) std::copy(ir->mrope.begin(), ir->mrope.end(), mrope_h.begin());
    for (int64_t c = n; c < ctx; ++c) {
        const int32_t p = (int32_t) (ir != nullptr ? ir->next + (c - n) : c);
        mrope_h[(size_t) c * 3] = mrope_h[(size_t) c * 3 + 1] = mrope_h[(size_t) c * 3 + 2] = p;
    }
    CK(cudaMemcpyAsync(mrope_d, mrope_h.data(), mrope_h.size() * 4, cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    mrope_identity = ir == nullptr;
}

void Engine::forward(const int32_t* toks, int T) {
    const auto& g = m->g;
    ensure(pos() + T);
    const int64_t p0 = pos();
    snap_base = p0;
    snap_rows = T;
    for (int t = 0; t < T; ++t) seq.push_back(toks[t]);
    // Engram's rows: hashed now, each module's waited for by the segment that mixes them in
    const auto tt = Clock::now();
    const size_t n_mod = g.eng_layers.size(), eh = (size_t) g.eng_heads(), ed = (size_t) g.eng_dim;
    for (int t = 0; t < T; ++t) {
        std::vector<uint32_t> r(n_mod * eh);
        engram_ids(g, seq, p0 + t, r.data());
        h_valid[t] = engram_valid(g, toks[t]) ? 1.f : 0.f;
        for (size_t e = 0; e < n_mod; ++e)
            std::memcpy(h_rows + (e * (size_t) T + (size_t) t) * eh, r.data() + e * eh, eh * 4);
        h_pos[t] = (int32_t) (p0 + t);
        h_tok[t] = toks[t];
    }
    const size_t rows = (size_t) T * eh;   // a module's
    eng_tickets.clear();
    for (size_t e = 0; e < n_mod; ++e)
        eng_tickets.push_back(reader.issue(h_rows + e * rows, rows, h_raw + e * rows * ed));
    CK(cudaMemcpyAsync(tok_d, h_tok, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(pos_d, h_pos, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    if (vision) {   // the forward's image cells: their rows staged, the others' slots -1
        const int N = (int) g.n_embd;
        int any = 0;
        for (int t = 0; t < T; ++t) {
            const int32_t r = img ? img->row(p0 + t) : -1;
            h_slot[t] = r >= 0 ? t : -1;
            if (r >= 0) {
                std::memcpy(h_img + (size_t) t * N, img->rows.data() + (size_t) r * N, (size_t) N * 4);
                any = t + 1;
            }
        }
        CK(cudaMemcpyAsync(img_slot_d, h_slot, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        if (any) CK(cudaMemcpyAsync(img_rows_d, h_img, (size_t) any * N * 4, cudaMemcpyHostToDevice, st));
    }
    CK(cudaMemcpyAsync(evalid, h_valid, (size_t) T * 4, cudaMemcpyHostToDevice, st));
    const int n_seg = (int) moe_layers.size() + 1;
    if (trace >= 3) {
        CK(cudaStreamSynchronize(st));
        ph_rows = T;
        ph_t = Clock::now();
    }
    const bool doors = tier_doorbell && use_graphs && trace < 3 && gpus.size() > 1 && n_seg <= 128;
    if (doors) door_launch(n_seg, T);
    for (int s = 0; s < n_seg; ++s) {
        if (s > 0) {
            door_seg = doors ? s : -1;
            cpu_part(m->layers[(size_t) moe_layers[(size_t) s - 1]], T);
            door_seg = -1;
            ph_t = Clock::now();   // the host's part is not the GPU's time
        }
        for (size_t e = 0; e < n_mod; ++e)
            if (eng_seg[e] == s) engram_in(e, T);
        const auto tl = Clock::now();
        run_segment(s, T);
        if (trace) tr.by[T].launch += ms_since(tl);
    }
    ++forwards;
    ph(13);
    ph_rows = 0;
    if (trace) {
        ++tr.by[T].n;
        tr.by[T].ms += ms_since(tt);
    }
}

void Engine::engram_in(size_t e, int T) {
    const auto t0 = Clock::now();
    std::string err;
    if (!reader.collect(eng_tickets[e], err)) engram_failed(err);
    const double ms = ms_since(t0);
    table_ms += ms;
    if (trace) tr.by[T].table += ms;
    const size_t bytes = EngramReads::module_bytes(m->g, T);
    CK(cudaMemcpyAsync(eraw + e * bytes, h_raw + e * bytes, bytes, cudaMemcpyHostToDevice, st));
}

void Engine::run_segment(int s, int T) {
    if (!use_graphs) {
        enqueue_segment(s, T);
        return;
    }
    const int key = s * 16 + T;
    auto it = graphs.find(key);
    if (it == graphs.end()) it = graphs.emplace(key, graph_capture(st, [&] { enqueue_segment(s, T); })).first;
    CK(cudaGraphLaunch(it->second, st));
}

void Engine::cpu_part(Layer& l, int T) {
    const auto& g = m->g;
    const int Kk = (int) g.top_k, Ld = (int) g.n_latent;
    const auto tw = Clock::now();
    CK(cudaEventSynchronize(ev_moe));
    const auto t0 = Clock::now();
    if (!l.mtp) dump_route(0, l.il, T, h_ids);
    std::fill(tier_used.begin(), tier_used.end(), (char) 0);
    int n_miss = 0;
    for (int e = 0; e < T * Kk; ++e) {
        const int ex = h_ids[e];
        l.use[(size_t) ex] += 1.f;
        l.total[(size_t) ex] += 1.f;
        int holder = -1;
        for (size_t gi = 0; gi < l.held.size() && holder < 0; ++gi)
            if (l.held[gi].n > 0 && l.held[gi].slot_of[(size_t) ex] >= 0) holder = (int) gi;
        // (a tier with peer access stored its rows into `parts` itself: not merged from h_out)
        h_miss[e] = holder != 0 && !(holder > 0 && gpus[(size_t) holder].peer_rows);
        if (holder >= 0) ++gpus[(size_t) holder].hits;
        if (holder > 0) tier_used[(size_t) holder] = 1;
        if (holder < 0) ++n_miss;
    }
    const auto t1 = Clock::now();
    for (size_t gi = 1; gi < tier_used.size(); ++gi)
        if (door_seg > 0) {   // every tier's share is queued: its doorbell (its inputs are in)
            std::atomic_thread_fence(std::memory_order_seq_cst);
            lamina::platform::device_store_fence();
            reinterpret_cast<volatile uint32_t*>(gpus[gi].door)[door_seg] = 1u;
        } else if (tier_used[gi]) {
            tier_launch((int) gi, l, T);
        }
    const auto t2 = Clock::now();
    miss.begin(T, (int) g.n_expert, l.fmt, h_rin, Ld, acts);
    for (int e = 0; e < T * Kk; ++e) {
        const int ex = h_ids[e], t = e / Kk;
        bool held = false;
        for (const SlotSet& s : l.held) held = held || (s.n > 0 && s.slot_of[(size_t) ex] >= 0);
        if (held) continue;
        miss.add(t, ex, l.blob[(size_t) ex], h_out + (size_t) e * Ld);
    }
    lookups += T * Kk;
    hits += T * Kk - n_miss;
    if (n_miss > 0) pool->run_native(l.fmt, miss.jobs.data(), (int) miss.jobs.size());
    const auto t3 = Clock::now();
    bool tiers = false;
    for (size_t gi = 1; gi < tier_used.size(); ++gi)
        if (tier_used[gi] || door_seg > 0) {   // a rung share reads the routing's host copies: done before the next
            lamina::core::OnDevice ds(gpus[gi].dev);
            CK(cudaEventSynchronize(door_seg > 0 ? gpus[gi].door_ev[(size_t) door_seg] : gpus[gi].ev));
            tiers = tiers || tier_used[gi];
        }
    cpu_ms += ms_since(t0);
    if (trace) {
        const auto t4 = Clock::now();
        Trace::Part& x = tr.by[T];
        x.route += ms_between(tw, t0);
        x.scan += ms_between(t0, t1);
        x.tier_launch += ms_between(t1, t2);
        x.pool += ms_between(t2, t3);
        x.tier_wait += ms_between(t3, t4);
        ++x.layers;
        x.pool_layers += n_miss > 0;
        x.tier_layers += tiers;
        x.cpu_experts += (int64_t) miss.jobs.size();
        x.cpu_entries += n_miss;
        if (l.il < 64) {
            tr.l_ent[l.il] += T * Kk;
            tr.l_cpu[l.il] += n_miss;
        }
        if (trace > 1) {
            CK(cudaStreamSynchronize(st));
            x.main_tail += ms_since(t4);
        }
    }
}

void Engine::dfly_dump(int64_t anchor, int32_t bonus, int W, int64_t src) {
    const auto& g = m->g;
    const auto& d = m->dfly;
    const int N = (int) g.n_embd;
    CK(cudaStreamSynchronize(st));
    std::FILE* f = std::fopen(dfly_dump_path, "wb");
    dfly_dump_path = nullptr;
    if (!f) return;
    const int32_t head[12] = {N,
                              W,
                              (int32_t) d.layers.size(),
                              d.layers[0].H,
                              (int32_t) g.nope(),
                              (int32_t) g.n_rot,
                              (int32_t) g.v_head,
                              hy4k::kLatent,
                              (int32_t) anchor,
                              bonus,
                              d.mask,
                              hy4k::kKvRow};
    std::fwrite(head, 4, 12, f);
    std::vector<float> h((size_t) N);
    CK(cudaMemcpy(h.data(), hring + (size_t) ((anchor - 1) % kHRing) * N, (size_t) N * 4, cudaMemcpyDeviceToHost));
    std::fwrite(h.data(), 4, h.size(), f);
    std::fwrite(dfly_dump_emb.data(), 4, dfly_dump_emb.size(), f);
    for (size_t i = 0; i < d.layers.size(); ++i) {
        int32_t n = 0;
        CK(cudaMemcpy(&n, snap_n + i * kMaxT + src, 4, cudaMemcpyDeviceToHost));
        std::vector<int32_t> picks((size_t) n);
        CK(cudaMemcpy(picks.data(), snap_cells + (i * kMaxT + (size_t) src) * g.idx_top_k, (size_t) n * 4,
                      cudaMemcpyDeviceToHost));
        const Layer& dl = d.layers[i];
        const size_t cells = (size_t) (anchor + W);
        std::vector<uint8_t> raw(cells * dl.kv_row());
        CK(cudaMemcpy(raw.data(), dl.kv, raw.size(), cudaMemcpyDeviceToHost));
        std::vector<__half> kv(cells * hy4k::kKvRow);   // the rows as halves (q8_0 ones
                                                        // widened as the attention does)
        if (!dl.kv_q8) std::memcpy(kv.data(), raw.data(), raw.size());
        else
            for (size_t c = 0; c < cells; ++c) {
                const uint8_t* r = raw.data() + c * hy4k::kKvQ8Row;
                for (int j = 0; j < hy4k::kKvRow; ++j) {
                    __half dh;
                    std::memcpy(&dh, r + hy4k::kKvRow + 2 * (j / 32), 2);
                    kv[c * hy4k::kKvRow + (size_t) j] = __float2half((float) (int8_t) r[j] * __half2float(dh));
                }
            }
        const int32_t t = d.target[i];
        std::fwrite(&t, 4, 1, f);
        std::fwrite(&n, 4, 1, f);
        std::fwrite(picks.data(), 4, picks.size(), f);
        std::fwrite(kv.data(), 2, kv.size(), f);
    }
    std::vector<float> rows((size_t) W * N);
    CK(cudaMemcpy(rows.data(), dfly_out, rows.size() * 4, cudaMemcpyDeviceToHost));
    std::fwrite(rows.data(), 4, rows.size(), f);
    CK(cudaMemcpy(h.data(), dfly_d, (size_t) N * 4, cudaMemcpyDeviceToHost));
    std::fwrite(h.data(), 4, h.size(), f);
    std::fclose(f);
    std::fprintf(stderr, "lamina: DFly's pass at %lld written for its reference\n", (long long) anchor);
}

void Engine::mtp_catch_up(const int32_t* toks, int64_t n, int64_t p0) {
    std::vector<int32_t> src;
    for (int64_t i = 0; i < n; i += kMaxT) {
        const int T = (int) std::min<int64_t>(kMaxT, n - i);
        src.resize((size_t) T);
        for (int t = 0; t < T; ++t) src[(size_t) t] = ring_src(p0 + i + t);
        mtp_forward(toks + i, src.data(), T, p0 + i, false);
    }
}

std::vector<int32_t> Engine::look_up(int32_t x, int n) {
    std::vector<int32_t> out;
    if (!sfx || n <= 0) return out;
    out.resize(kMaxT - 1);
    const int k = sfx->propose_after(seq.data(), seq.size(), sfx_ok, x, kMaxT - 1, out.data());
    out.resize(k > n ? (size_t) k : 0);
    return out;
}

void Engine::pick_rows(const lamina::kernels::SamplerParams& sp, int row0, int rows, int64_t at, const int32_t* tail,
                       int64_t n_tail, const int32_t* win, int32_t* out) {
    sampler.pick(sp, logits + (size_t) row0 * m->g.n_vocab, rows, (int) m->g.n_vocab, at, tail, n_tail, win, st, out);
}

int32_t Engine::pick_next(const lamina::kernels::SamplerParams& sp, int row, const std::vector<int32_t>& hist) {
    int32_t t = -1;
    pick_rows(sp, row, 1, pos(), hist.data(), (int64_t) hist.size(), nullptr, &t);
    return t;
}

void Engine::logits_in(const std::vector<float>& lg) {
    CK(cudaMemcpyAsync(logits, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice, st));
}

std::vector<int32_t> Engine::draft(const std::vector<int32_t>& rows, int64_t p0, int n) {
    std::vector<int32_t> out, src(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) src[i] = ring_src(p0 + (int64_t) i);
    mtp_forward(rows.data(), src.data(), (int) rows.size(), p0, true);
    int64_t at = p0 + (int64_t) rows.size();
    double joint = 1.0;
    for (int i = 0; i < n; ++i) {
        const int32_t pick = pick_draft(mtp_h, joint);
        if (pick < 0) break;
        out.push_back(pick);
        if (i + 1 == n) break;
        const int32_t tok = out.back(), own = -1;   // mtp_h row 0
        mtp_forward(&tok, &own, 1, at++, true);
    }
    return out;
}

std::vector<int32_t> Engine::ranking(const Layer& l) const {
    std::vector<int32_t> order(l.use.size());
    for (size_t e = 0; e < order.size(); ++e) order[e] = (int32_t) e;
    std::stable_sort(order.begin(), order.end(),
                     [&](int32_t a, int32_t b) { return l.use[(size_t) a] > l.use[(size_t) b]; });
    return order;
}

void Engine::host_logits(int r, std::vector<float>& out) {
    const auto& g = m->g;
    const auto t0 = Clock::now();
    out.resize((size_t) g.n_vocab);
    CK(cudaMemcpyAsync(out.data(), logits + (size_t) r * g.n_vocab, (size_t) g.n_vocab * 4, cudaMemcpyDeviceToHost,
                       st));
    CK(cudaStreamSynchronize(st));
    if (trace) tr.logits += ms_since(t0);
}

int Engine::feed(const int32_t* toks, int64_t n, const std::function<bool(int64_t)>& on, const Snaps* snaps) {
    int64_t done = 0;
    int last = 0;
    while (done < n) {
        // the prompt path: the rest in pieces as even as chunk_cap allows, a piece that crosses a multiple of
        // snap_every taking its checkpoint there; the decode's forwards: a segment up to the next multiple (a
        // checkpoint there) or the end
        const int64_t p = pos();
        const bool chunks = prompt != nullptr && n - done >= chunk_min;
        if (chunks && base_lent) prompt->base_take();
        const int64_t seg = chunks ? n - done : std::min<int64_t>(n - done, (p / snap_every + 1) * snap_every - p);
        const bool staged = chunks && stage != nullptr && stage->begin(seg);
        const bool passes = chunks && pass_cap > chunk_cap && seg >= 2 * chunk_cap && prompt->pass_begin();
        int64_t step = passes ? pass_cap : chunks ? chunk_cap : kMaxT;
        if (staged) step = std::min(step, (seg + Stage::kPieces - 1) / Stage::kPieces);
        const int64_t pieces = (seg + step - 1) / step, size = (seg + pieces - 1) / pieces;
        struct PartEnd {   // the part's buffers back however it ends
            Stage* s;
            Prompt* p;
            ~PartEnd() {
                if (s) s->end();
                if (p) p->pass_end();
            }
        } part_end{staged ? stage : nullptr, passes ? prompt : nullptr};
        bool stopped = false;
        int T = 0;
        for (int64_t sd = 0; sd < seg && !stopped; sd += T) {
            T = (int) std::min<int64_t>(size, seg - sd);
            if (!staged) settle(false);
            if (!staged && moves_waiting()) {   // the slots it empties idle first: the last piece's work done
                CK(cudaStreamSynchronize(st));
                pump();
            }
            const int64_t p0 = pos();
            const bool more = done + sd + T < n;
            if (chunks) {
                std::vector<int64_t> at;
                if (snaps) {
                    // (in two stages a chunk's end is a snapshot too: the state there is never on one GPU)
                    const int64_t past = p0 + T + (staged && more ? 1 : 0);
                    for (int64_t mk = (p0 / snap_every + 1) * snap_every; mk < past; mk += snap_every) at.push_back(mk);
                    for (const int64_t w : snaps->wanted)
                        if (w > p0 && w < past && w % snap_every != 0) at.push_back(w);
                    std::sort(at.begin(), at.end());
                }
                std::vector<Mark> marks = prompt->marks_for(std::move(at), snaps);
                prompt->run(toks + done + sd, T, (int) std::min<int64_t>(size, seg - sd - T), marks);
                if (staged) marks = stage->landed(false);
                for (const Mark& k : marks) snaps->take(k.at, k.host);   // (in order)
                // the piece ends at a multiple, or where a wanted one is
                if (snaps && !staged && (pos() % snap_every == 0 || snaps->wants(pos())) && more)
                    snaps->take(pos(), nullptr);
            } else {
                forward(toks + done + sd, T);
                if (drafts_on && m->has_mtp) mtp_catch_up(toks + done + sd, T, p0);
            }
            last = chunks ? 0 : T - 1;
            stopped = on && !on(done + sd + T) && more;
        }
        if (staged) {   // (stopped too: what both stages have read is the state)
            for (const Mark& k : stage->landed(true)) snaps->take(k.at, k.host);
            stage->finish();
            if (!stopped) prompt->head(prompt->X, T, pos() - T);
        }
        if (stopped) return -1;
        done += seg;
        if (snaps && !chunks && pos() % snap_every == 0 && done < n) snaps->take(pos(), nullptr);
    }
    return last;
}

void Engine::maybe_lend(int64_t produced) {
    if (lend_after > 0 && !base_lent && produced >= lend_after && prompt) prompt->base_give();
}

int64_t LentRange::chunks() const {
    const uint64_t G = lamina::core::vmm_granularity();
    uint64_t total = 0;
    for (const auto& [pp, z] : plan) total += z;
    return (int64_t) ((total + G - 1) / G);
}

bool LentRange::make() {
    vm = std::make_unique<lamina::core::VmmRange>();
    if (!vm->reserve((uint64_t) std::max<int64_t>(chunks(), 1) * lamina::core::vmm_granularity())) {
        vm.reset();
        return false;
    }
    size_t at = 0;
    for (const auto& [pp, z] : plan) {
        *pp = vm->base() + at;
        at += z;
    }
    return true;
}

void Prompt::base_commit() {
    if (!lend_base) return;
    LentRange& r = ranges[0];
    if (!r.make() || !r.vm->map_range(0, r.chunks(), [] { return (lamina::core::VmmChunk) 0; })) {
        std::fprintf(stderr, "lamina: the prompt path's buffers could not be mapped\n");
        throw Fatal{1};
    }
    E.lend_bytes = (size_t) r.chunks() * lamina::core::vmm_granularity();
}

void Prompt::base_give() {
    if (!lend_base || !base_mapped) return;
    CK(cudaStreamSynchronize(st));
    E.spare.unmap_from(*ranges[0].vm, 0, ranges[0].chunks());
    base_mapped = false;
    E.base_lent = true;
    E.slots_back(0);
    if (E.adapt) E.plan_moves(512, false);   // the new slots filled by the ranking now, not 32 copies per 128 tokens
}

void Prompt::base_take() {
    if (!lend_base || base_mapped) return;
    const int64_t n = ranges[0].chunks();
    E.base_lent = false;
    if (!E.lend_chunks(0, n)) {
        std::fprintf(stderr, "lamina: the prompt path's buffers could not be taken back from the slots\n");
        throw Fatal{1};
    }
    auto take = [&] { return E.spare.take(); };
    if (!ranges[0].vm->map_range(0, n, take)) {
        std::fprintf(stderr, "lamina: the prompt path's buffers could not be mapped again\n");
        throw Fatal{1};
    }
    base_mapped = true;
}

void Prompt::mark(int k) {
    if (!trace) return;
    for (const MoeDev& d : devs) {
        lamina::core::OnDevice ds(d.dev, d.gi != own);
        CK(cudaDeviceSynchronize());
    }
    ph[k] += ms_since(ph_t);
    ph_t = Clock::now();
}

bool Prompt::init(int rows, const std::vector<int>& tier_devs, int pass_rows) {
    if (const char* v = std::getenv("LAMINA_HY4_SUM_F16")) sum_f16 = std::atoi(v) != 0;
    if (const char* v = std::getenv("LAMINA_HY4_HALVES")) halves_on = std::atoi(v) != 0;
    lend_base = E.lend_after > 0 && E.elastic;
    ranges.resize(1);
    all_layers();
    cap = std::max(kMaxT + 1, rows);
    pass = std::max(cap, pass_rows);
    if (!products_fit()) return false;
    CK(cudaGetDevice(&main_dev));
    st = E.st;
    for (cudaEvent_t* e : {&routed, &routed2}) {
        *e = event_new();
    }
    make_buffers();
    if (!snapshot_layout()) return false;
    base_commit();
    std::vector<int> all{main_dev};
    all.insert(all.end(), tier_devs.begin(), tier_devs.end());
    make_devs(all);
    const double best = place_streamer();
    staging_buffers();
    attention_smem();
    base = take();
    rows_now = cap;
    if (pass > cap && E.elastic) {
        lent_vm = std::make_unique<lamina::core::VmmRange>();
        if (!lent_vm->reserve(lent_total())) lent_vm.reset();
    }
    if (pass > cap && !lent_vm) pass = cap;   // no VMM: no passes
    char lend_note[192] = "";
    if (pass > cap)
        std::snprintf(lend_note, sizeof lend_note,
                      " (a part of two or more: of up to %d, the experts' pass over them "
                      "all, %.2f GiB of the main GPU's slots lent to it)",
                      pass, (double) lent_total() / (double) (1ull << 30));
    std::fprintf(stderr, "lamina: prompts in chunks of up to %d rows%s; the experts no GPU holds on GPU %d%s\n", cap,
                 lend_note, devs[(size_t) streamer].dev,
                 devs.size() > 1 ? (" (" + std::to_string((int) best) + " GB/s from pinned memory)").c_str() : "");
    ok = true;
    return true;
}

namespace {
/// Every pointer of layer l to its weights moved by `by` bytes
void move_weights(Layer& l, ptrdiff_t by) {
    const auto mv = [by](auto*& p) {
        using T = std::remove_reference_t<decltype(p)>;
        if (p != nullptr) p = reinterpret_cast<T>(reinterpret_cast<const uint8_t*>(p) + by);
    };
    for (Mat* w : {&l.q_a, &l.q_b,  &l.kv_a,   &l.k_b,  &l.v_b,    &l.wo,     &l.gate, &l.iq_b,   &l.ik,   &l.icv,
                   &l.icg, &l.e_kv, &l.f_gate, &l.f_up, &l.f_down, &l.r_down, &l.r_up, &l.s_gate, &l.s_up, &l.s_down})
        mv(w->d);
    for (const float** w :
         {&l.attn_norm, &l.sinks,     &l.q_a_norm, &l.kv_a_norm, &l.post_attn, &l.ffn_norm, &l.post_ffw, &l.hca_fn,
          &l.hca_base,  &l.hca_scale, &l.hcf_fn,   &l.hcf_base,  &l.hcf_scale, &l.ik_norm,  &l.ape,      &l.ipool_norm,
          &l.iproj,     &l.e_kv_b,    &l.e_gate,   &l.e_lnorm,   &l.e_gamma,   &l.e_hcs,    &l.router,   &l.bias})
        mv(*w);
}

}   // namespace

void Prompt::all_layers() {
    e0 = 0;
    e1 = (int) m->g.eng_layers.size();
    ls.clear();
    for (Layer& l : m->layers) ls.push_back(&l);
    if (reads) reads->modules(e0, e1);
}

bool Prompt::init_stage(const Prompt& first, int card, size_t l0, const std::vector<int>& tier_devs) {
    const Geometry& g = m->g;
    own = card;
    cap = first.cap;
    pass = first.pass;
    sum_f16 = first.sum_f16;
    halves_on = first.halves_on;
    streamer = first.streamer;
    main_dev = first.main_dev;
    ranges.resize(1 + tier_devs.size());
    st = stream_new();
    routed = event_new();
    routed2 = event_new();
    copies.assign(m->layers.begin() + (ptrdiff_t) l0, m->layers.end());
    LentRange& mine = ranges[(size_t) own];
    weights_from = copies.front().weights0;
    weights_bytes = (size_t) (copies.back().weights1 - weights_from);
    mine.add(weights, weights_bytes);
    e1 = (int) g.eng_layers.size();
    e0 = e1;
    const size_t idd = (size_t) g.idx_dim;
    for (Layer& l : copies) {
        ls.push_back(&l);
        if (l.eng >= 0) e0 = std::min(e0, l.eng);
        // (its experts are the model's layer's: home())
        l.held.clear();
        l.blob.clear();
        l.blob_pinned.clear();
        l.use.clear();
        l.total.clear();
        l.start.clear();
        l.moving.clear();
        l.kv_vm.reset();
        l.pooled_vm.reset();
        if (l.has_idx) mine.add(l.tail, (size_t) kTail * 2 * idd);
        if (l.swa) mine.add(l.kv, (size_t) l.kv_cells * l.kv_row());
    }
    if (m->dfly.on) {
        const size_t rows = m->dfly.layers.size() * (size_t) kMaxT;
        mine.add(pick_cells, rows * (size_t) g.idx_top_k);
        mine.add(pick_n, rows);
    }
    if (E.mrope_d != nullptr) mine.add(mrope, (size_t) E.ctx * 3);
    make_buffers();
    if (!snapshot_layout()) return false;
    std::vector<int> all{first.main_dev};
    all.insert(all.end(), tier_devs.begin(), tier_devs.end());
    make_devs(all);
    staging_buffers();
    fixed_plan = mine.plan.size();
    weights_at = weights_from;
    attention_smem();
    rows_now = pass;
    ok = true;
    return true;
}

void Prompt::plan_cells(int64_t n) {
    LentRange& r = ranges[(size_t) own];
    r.plan.resize(fixed_plan);
    for (Layer& l : copies)
        if (!l.swa) {
            r.add(l.kv, (size_t) n * l.kv_row());
            r.add(l.pooled, (size_t) (n / m->g.idx_pool + 1) * (size_t) m->g.idx_dim);
        }
}

void Prompt::place_weights() {
    for (Layer& l : copies) move_weights(l, weights - weights_at);
    weights_at = weights;
}

bool Prompt::products_fit() const {
    const auto& g = m->g;
    std::vector<const Layer*> checked;
    for (const Layer& l : m->layers) checked.push_back(&l);
    if (m->has_mtp) checked.push_back(&m->mtp);
    if (m->has_mtp && !MMQ::fits(8, m->eh_proj.n_out)) {
        std::fprintf(stderr, "lamina: no MMQ for the MTP block's eh_proj: prompts read %d rows a forward\n", kMaxT);
        return false;
    }
    for (const Layer* lp : checked) {
        const Layer& l = *lp;
        // every product's (type, rows) as the chunk runs it: the head-group slices, the per-head matrices
        std::vector<std::pair<int, int64_t>> need{{l.q_a.type, l.q_a.n_out},    {l.q_b.type, kG * g.k_head},
                                                  {l.kv_a.type, l.kv_a.n_out},  {l.wo.type, l.wo.n_out},
                                                  {l.gate.type, kG * g.v_head}, {l.k_b.type, hy4k::kLatent},
                                                  {l.v_b.type, g.v_head}};
        for (const Mat* w : {&l.iq_b, &l.ik, &l.icv, &l.icg, &l.e_kv, &l.f_gate, &l.f_up, &l.f_down, &l.r_down, &l.r_up,
                             &l.s_gate, &l.s_up, &l.s_down})
            if (w->d) need.emplace_back(w->type, w->n_out);
        for (const auto& [t, r] : need)
            if (!MMQ::fits(t, r)) {
                std::fprintf(stderr,
                             "lamina: no MMQ for a [%lld rows] product of type %d: prompts read %d rows a "
                             "forward\n",
                             (long long) r, t, kMaxT);
                return false;
            }
        if (!l.dense && (!MMQ::fits(l.fmt.gu_type, 2 * g.n_ff_exp) || !MMQ::fits(l.fmt.d_type, g.n_latent))) {
            std::fprintf(stderr,
                         "lamina: no MMQ for the routed experts' types (%d, %d): prompts read %d rows a "
                         "forward\n",
                         l.fmt.gu_type, l.fmt.d_type, kMaxT);
            return false;
        }
    }
    return true;
}

void Prompt::make_buffers() {
    const auto& g = m->g;
    const size_t T = (size_t) cap, N = (size_t) g.n_embd, hc = (size_t) g.hc, Ld = (size_t) g.n_latent,
                 F = (size_t) g.n_ff_exp, Ex = (size_t) g.n_expert, K = (size_t) g.top_k;
    const size_t PR = (size_t) pass;     // a pass's rows: the streams' buffers and the MoE pass's
    const size_t W = later() ? PR : T;   // (the main GPU's of a pass are lent: pass_begin)
    size_t hmax = 0;
    for (const Layer& l : m->layers) hmax = std::max<size_t>(hmax, (size_t) l.H);
    lalloc(X, W * hc * N);
    lalloc(xh, T * N);
    lalloc(xn, T * N);
    lalloc(y, W * N);
    lalloc(sy, W * N);
    if (!later()) lalloc(emb, T * N);
    lalloc(post, W * hc);
    lalloc(xq, MMQ::q8_bytes((int64_t) T, (int64_t) N));
    lalloc(qa, T * (size_t) g.q_lora);
    lalloc(qrq, MMQ::q8_bytes((int64_t) T, g.q_lora));
    lalloc(kva, T * (size_t) g.kv_row());
    lalloc(qg, T * kG * (size_t) g.k_head);
    lalloc(ql, T * kG * hy4k::kLatent);
    lalloc(gt, T * kG * (size_t) g.v_head);
    lalloc(hdq, MMQ::q8_bytes((int64_t) (kG * T), hy4k::kLatent));
    lalloc(oq, MMQ::q8_bytes((int64_t) T, (int64_t) (hmax * g.v_head)));
    hids_rows = MMQ::ids_table_rows((int64_t) (kG * T));
    hids = dalloc<int32_t>((size_t) hids_rows);
    CK(cudaMemset(hids, 0, (size_t) hids_rows * 4));
    hb = dalloc<int32_t>(kG + 1);
    lalloc(lin, ((size_t) g.n_swa + T) * hy4k::kKvRow);
    const size_t ih = (size_t) g.idx_heads, idd = (size_t) g.idx_dim, ld = (size_t) E.score_row();
    lalloc(iq, T * ih * idd);
    lalloc(ik, T * idd);
    lalloc(ikq, MMQ::q8_bytes((int64_t) T, (int64_t) idd));
    lalloc(iv, T * idd);
    lalloc(ig, T * idd);
    lalloc(iw, T * ih);
    R = (int) std::max<size_t>(8, std::min<size_t>(T, ((size_t) 128 << 20) / (ld * 4)));
    lalloc(scores, (size_t) R * ld);
    lalloc(cells, T * (size_t) g.idx_top_k);
    lalloc(ncells, T);
    lalloc(sel_steps, (size_t) R * lamina::kernels::kStepCount);
    const size_t n_mod = (size_t) (e1 - e0), eh = (size_t) g.eng_heads(), ed = (size_t) g.eng_dim;
    lalloc(eraw, n_mod * W * eh * ed);
    lalloc(erows, T * eh * ed);
    lalloc(evalid, W);
    const size_t sub = std::min<size_t>(T, kSub);
    size_t widest = std::max<size_t>(eh * ed, N);
    lalloc(subq, MMQ::q8_bytes((int64_t) sub, (int64_t) std::max<size_t>(widest, (size_t) g.n_ff)));
    lalloc(ekv, sub * (hc + 1) * N);
    lalloc(fg, sub * (size_t) g.n_ff);
    lalloc(fu, sub * (size_t) g.n_ff);
    lalloc(fh, sub * (size_t) g.n_ff);
    lalloc(logits_r, T * Ex);
    gsc_bytes = lamina::kernels::gemm_scratch_bytes((int64_t) T, (int64_t) Ex);
    lalloc(gsc, gsc_bytes);
    lalloc(ids, W * K);
    lalloc(wts, W * K);
    lalloc(rin, W * Ld);
    lalloc(sg, T * F);
    lalloc(su, T * F);
    lalloc(sh, T * F);
    lalloc(shq, MMQ::q8_bytes((int64_t) T, (int64_t) F));
    lalloc(mq, MMQ::q8_bytes((int64_t) W, (int64_t) Ld));
    lalloc(tmp, W * Ld);
    if (!later()) lalloc(tok_d, T);
    lalloc(pos_d, W);
    h_ids = halloc<int32_t>(PR * K);
    h_wts = halloc<float>(PR * K);
    if (!later()) h_tok = halloc<int32_t>(PR);
    h_pos = halloc<int32_t>(PR);
    h_valid = halloc<float>(PR);
    reads = std::make_unique<EngramReads>(g, E.reader, (int) PR,
                                          halloc<uint8_t>(std::max<size_t>(n_mod, 1) * PR * eh * ed));
    reads->modules(e0, e1);
    eng_in.resize(g.eng_layers.size());
    for (cudaEvent_t& e : eng_in) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    tq_h = halloc<uint8_t>(MMQ::q8_bytes((int64_t) PR, (int64_t) Ld));
    if (pass > cap) tq_h2 = halloc<uint8_t>(MMQ::q8_bytes((int64_t) PR, (int64_t) Ld));
    for (const Layer& l : m->layers) stage_bytes = std::max(stage_bytes, l.stride);
}

bool Prompt::snapshot_layout() {
    const auto& g = m->g;
    const size_t PR = (size_t) pass;
    ring_off.assign((size_t) g.n_layers + 1, 0);
    tail_off.assign((size_t) g.n_layers + 1, 0);
    size_t at = 0;
    for (const Layer& l : E.cl) {
        const size_t li = l.mtp ? (size_t) g.n_layers : (size_t) l.il;
        if (l.swa) {
            ring_off[li] = at;
            at += (size_t) l.kv_cells * l.kv_row();
        }
        if (l.has_idx) {
            tail_off[li] = at;
            at += (size_t) kTail * 2 * (size_t) g.idx_dim * 4;
        }
    }
    hring_off = at;
    if (E.hring) at += (size_t) Engine::kHRing * (size_t) g.n_embd * 4;
    snap_size = at;
    if (snap_size != E.snap_bytes()) {
        std::fprintf(stderr, "lamina: the snapshot's layout differs from the engine's\n");
        return false;
    }
    // the multiples of snap_every a chunk can hold inside it
    const size_t n = (size_t) (((int64_t) PR - 1) / E.snap_every + 1);
    if (!later()) {
        for (size_t k = 0; k < n; ++k) snap_devs.push_back(dalloc<uint8_t>(snap_size));
        return true;
    }
    // a second stage's layers are the trunk's last: one stretch of the layout, and two buffers for wanted ones
    snap0 = snap_size;
    for (const Layer* l : ls) {
        if (!l->swa && !l->has_idx) continue;
        snap0 = std::min(snap0, l->swa ? ring_off[(size_t) l->il] : tail_off[(size_t) l->il]);
    }
    snap1 = hring_off;
    snap_devs.resize(n + 2);
    for (uint8_t*& s : snap_devs) ranges[(size_t) own].add(s, snap1 - snap0);
    return true;
}

void Prompt::make_devs(const std::vector<int>& all) {
    const auto& g = m->g;
    const size_t T = (size_t) cap, Ld = (size_t) g.n_latent, F = (size_t) g.n_ff_exp, K = (size_t) g.top_k;
    const size_t PR = (size_t) pass;
    // another GPU's rows at once: a half's (chunk_layers' halves, one after the other on its stream), else the pass's
    const size_t TR =
        pass > cap && halves_on && !trace ? (size_t) (((pass + cap - 1) / cap + 1) / 2) * (size_t) cap : PR;
    const size_t mine = later() ? PR : T;   // (the main GPU's of a pass are lent: pass_begin)
    const size_t plan_n = PR * K * 6 + 16384;
    devs.resize(all.size());   // (the buffers' places are planned by address)
    n_held.assign(all.size(), 0);
    for (size_t i = 0; i < all.size(); ++i) {
        const bool here = (int) i == own;
        lamina::core::OnDevice ds(all[i]);
        MoeDev& d = devs[i];
        d.gi = (int) i;
        d.dev = all[i];
        d.st = here ? st : stream_new();
        d.cst = stream_new();
        for (cudaEvent_t* e : {&d.done, &d.done2, &d.copied[0], &d.copied[1], &d.used[0], &d.used[1]}) {
            *e = event_new();
        }
        CK(cudaEventRecord(d.used[0], d.st));
        CK(cudaEventRecord(d.used[1], d.st));
        d.mmq = std::make_unique<MMQ::Context>();
        dev_alloc(i, d.tq, MMQ::q8_bytes((int64_t) (here ? mine : TR), (int64_t) Ld));
        dev_alloc(i, d.eq, MMQ::q8_bytes(kPlanEntries, (int64_t) Ld));
        dev_alloc(i, d.gu, (size_t) kPlanEntries * 2 * F);
        dev_alloc(i, d.h, (size_t) kPlanEntries * F);
        dev_alloc(i, d.hq, MMQ::q8_bytes(kPlanEntries, (int64_t) F));
        dev_alloc(i, d.rows, (size_t) kPlanEntries * Ld);
        dev_alloc(i, d.acc, (here ? mine : TR) * Ld);
        d.ident_rows = MMQ::ids_table_rows(kPlanEntries);
        d.ident = dalloc<int32_t>((size_t) d.ident_rows);
        MMQ::iota(d.ident, d.ident_rows, d.st);
        dev_alloc(i, d.plan, plan_n);
        d.plan_h = halloc<int32_t>(plan_n);
        if (pass > cap) d.plan_h2 = halloc<int32_t>(plan_n);
        if (!here) d.acc_h = halloc<float>(PR * Ld);
        if (!here && sum_f16) dev_alloc(i, d.acc16, TR * Ld);
    }
}

double Prompt::place_streamer() {
    // the experts no GPU holds go to the GPU whose link copies fastest (core::probe_gpus: the links woken first)
    double best = 0;
    if (devs.size() > 1) {
        std::vector<int> ords;
        for (const MoeDev& d : devs) ords.push_back(d.dev);
        const std::vector<lamina::core::GpuProbe> pr = lamina::core::probe_gpus(ords, main_dev);
        for (size_t i = 0; i < pr.size(); ++i)
            if (pr[i].h2d_gbps > best) {
                best = pr[i].h2d_gbps;
                streamer = (int) i;
            }
    }
    for (const MoeDev& d : devs) {
        lamina::core::OnDevice ds(d.dev, d.gi > 0);
        CK(cudaDeviceSynchronize());
    }
    return best;
}

void Prompt::staging_buffers() {
    const lamina::core::OnDevice ds(devs[(size_t) streamer].dev);
    for (uint8_t*& s : devs[(size_t) streamer].stage)
        dev_alloc((size_t) streamer, s, (size_t) kStage * stage_bytes + 4096);
}

Prompt::Bufs Prompt::take() const {
    Bufs b;
    b.X = X;
    b.y = y;
    b.sy = sy;
    b.post = post;
    b.evalid = evalid;
    b.wts = wts;
    b.rin = rin;
    b.tmp = tmp;
    b.acc = devs[0].acc;
    b.eraw = eraw;
    b.mq = mq;
    b.tq = devs[0].tq;
    b.ids = ids;
    b.tok_d = tok_d;
    b.pos_d = pos_d;
    return b;
}

void Prompt::use(const Bufs& b, int rows) {
    X = b.X;
    y = b.y;
    sy = b.sy;
    post = b.post;
    evalid = b.evalid;
    wts = b.wts;
    rin = b.rin;
    tmp = b.tmp;
    devs[0].acc = b.acc;
    eraw = b.eraw;
    mq = b.mq;
    devs[0].tq = b.tq;
    ids = b.ids;
    tok_d = b.tok_d;
    pos_d = b.pos_d;
    rows_now = rows;
}

std::vector<size_t> Prompt::lent_sizes() const {
    const auto& g = m->g;
    const size_t Rp = (size_t) pass, N = (size_t) g.n_embd, hc = (size_t) g.hc, Ld = (size_t) g.n_latent,
                 K = (size_t) g.top_k, n_mod = g.eng_layers.size(), eh = (size_t) g.eng_heads(),
                 ed = (size_t) g.eng_dim;
    return {Rp * hc * N * 4,
            Rp * N * 4,
            Rp * N * 4,
            Rp * hc * 4,
            Rp * 4,
            Rp * K * 4,
            Rp * Ld * 4,
            Rp * Ld * 4,
            Rp * Ld * 4,
            n_mod * Rp * eh * ed,
            MMQ::q8_bytes((int64_t) Rp, (int64_t) Ld),
            MMQ::q8_bytes((int64_t) Rp, (int64_t) Ld),
            Rp * K * 4,
            Rp * 4,
            Rp * 4};
}

size_t Prompt::lent_total() const {
    size_t t = 0;
    for (const size_t z : lent_sizes()) t += (z + 511) / 512 * 512;
    return t;
}

bool Prompt::pass_begin() {
    if (pass <= cap || !lent_vm) return false;
    if (lent_live) return true;
    const auto t0 = Clock::now();
    const int64_t n = lent_vm->chunks();
    if (!E.lend_chunks(0, n)) return false;
    auto take = [&] { return E.spare.take(); };
    if (!lent_vm->map_range(0, n, take)) {
        E.spare.unmap_from(*lent_vm, 0, n);
        E.slots_back(0);
        return false;
    }
    const std::vector<size_t> z = lent_sizes();
    size_t at = 0;
    auto carve = [&](size_t i) {
        uint8_t* q = lent_vm->base() + at;
        at += (z[i] + 511) / 512 * 512;
        return q;
    };
    lent.X = (float*) carve(0);
    lent.y = (float*) carve(1);
    lent.sy = (float*) carve(2);
    lent.post = (float*) carve(3);
    lent.evalid = (float*) carve(4);
    lent.wts = (float*) carve(5);
    lent.rin = (float*) carve(6);
    lent.tmp = (float*) carve(7);
    lent.acc = (float*) carve(8);
    lent.eraw = carve(9);
    lent.mq = carve(10);
    lent.tq = carve(11);
    lent.ids = (int32_t*) carve(12);
    lent.tok_d = (int32_t*) carve(13);
    lent.pos_d = (int32_t*) carve(14);
    use(lent, pass);
    lent_live = true;
    lend_ms = ms_since(t0);
    return true;
}

void Prompt::pass_end() {
    if (!lent_live) return;
    CK(cudaStreamSynchronize(st));
    use(base, cap);
    const auto t0 = Clock::now();
    E.spare.unmap_from(*lent_vm, 0, lent_vm->chunks());
    lent_live = false;
    E.slots_back(0);
    const int q = E.queue_restore(0);
    std::fprintf(stderr,
                 "lamina: the prompt's pass buffers %.2f GiB lent by the main GPU's slots (%.0f ms, back %.0f "
                 "ms, %d residents queued back)\n",
                 (double) lent_total() / (double) (1ull << 30), lend_ms, ms_since(t0), q);
}

void Prompt::dense(const Mat& w, const uint8_t* x, int T, float* out, int64_t rows, size_t row0, int64_t ld) {
    const int64_t r = rows ? rows : w.n_out;
    const size_t row_bytes = (size_t) w.n_in / 32 * kQ8_0Bytes;
    me().mmq->run_dense(w.d + row0 * row_bytes, w.type, r, w.n_in, x, T, out, ld ? ld : r, st);
}

void Prompt::q8(const float* x, int64_t rows, int64_t cols, uint8_t* out, int type, const int32_t* map, int64_t ld) {
    MMQ::quantize(x, map, out, type, cols, ld ? ld : cols, rows, st);
}

std::vector<Mark> Prompt::marks_for(std::vector<int64_t> at, const Engine::Snaps* snaps) {
    more_snap_devs(at);
    std::vector<Mark> out;
    for (const int64_t p : at)
        if (void* const b = snaps->buffer ? snaps->buffer() : nullptr) out.push_back({p, static_cast<uint8_t*>(b)});
    return out;
}

void Prompt::more_snap_devs(std::vector<int64_t>& at) {
    const size_t room = next != nullptr ? next->p.snap_devs.size() : SIZE_MAX;   // (a second stage's are fixed)
    while (at.size() > std::min(snap_devs.size(), room)) {
        void* b = nullptr;
        if (snap_devs.size() < room && soft(dmalloc(&b, snap_size))) {
            snap_devs.push_back(static_cast<uint8_t*>(b));
            continue;
        }
        const auto w = std::find_if(at.rbegin(), at.rend(), [&](int64_t p) { return p % E.snap_every != 0; });
        if (w == at.rend()) {   // (init() made the multiples' buffers)
            at.pop_back();
            continue;
        }
        at.erase(std::next(w).base());
        if (!snap_dev_failed)
            std::fprintf(stderr, "lamina: no VRAM for a snapshot inside a chunk (%.1f MiB): not taken there\n",
                         (double) snap_size / (double) (1 << 20));
        snap_dev_failed = true;
    }
}

void Prompt::count() {
    for (size_t d = 0; d < n_held.size() && d < E.gpus.size(); ++d) {
        E.gpus[d].hits += n_held[d];
        E.hits += n_held[d];
        n_held[d] = 0;
    }
    E.lookups += std::exchange(n_entries, 0);
    E.table_ms += std::exchange(ms_table, 0.0);
}

void Prompt::engram_in(int e, int T) {
    const auto t0 = Clock::now();
    std::string err;
    const uint8_t* rows = reads->rows(e, err);
    if (rows == nullptr) engram_failed(err);
    ms_table += ms_since(t0);
    const size_t bytes = EngramReads::module_bytes(m->g, T);
    CK(cudaMemcpyAsync(eraw + (size_t) (e - e0) * bytes, rows, bytes, cudaMemcpyHostToDevice, st));
    const cudaEvent_t in = eng_in[(size_t) e];
    CK(cudaEventRecord(in, st));
    reads->done(e, [in] { (void) lamina::core::wait_event(in); });   // (an error: this thread's next call has it too)
}

void Prompt::plan_layer(Layer& mine, int T, int hf, const int32_t* ids_h, const float* wts_h) {
    Layer& l = home(mine);
    const auto& g = m->g;
    const int K = (int) g.top_k, nE = (int) g.n_expert;
    const size_t nd = devs.size();
    EntryPlan& plan = ps[hf].plan;
    auto& slot_ents = ps[hf].slot_ents;
    auto& free_ents = ps[hf].free_ents;
    plan.begin(nd, T * K);
    slot_ents.resize(nd);
    for (size_t d = 0; d < nd; ++d) {
        slot_ents[d].resize((size_t) l.held[d].n);
        for (auto& v : slot_ents[d]) v.clear();
    }
    free_ents.resize((size_t) nE);
    for (auto& v : free_ents) v.clear();
    E.dump_route(1, l.il, T, ids_h);
    for (int e = 0; e < T * K; ++e) {
        const int x = ids_h[e];
        l.use[(size_t) x] += 1.f;
        l.total[(size_t) x] += 1.f;
        int holder = -1;
        for (size_t d = 0; d < nd && holder < 0; ++d)
            if (l.held[d].n > 0 && l.held[d].slot_of[(size_t) x] >= 0) holder = (int) d;
        if (holder >= 0) {
            slot_ents[(size_t) holder][(size_t) l.held[(size_t) holder].slot_of[(size_t) x]].push_back(e);
            ++n_held[(size_t) holder];
        } else {
            free_ents[(size_t) x].push_back(e);
        }
    }
    n_entries += (int64_t) T * K;
    std::vector<std::pair<int, const std::vector<int32_t>*>> seq;
    for (size_t d = 0; d < nd; ++d) {
        DevPlan& dp = plan.plans[d];
        if ((int) d == streamer) {   // the experts no GPU holds, kStage a staging buffer
            std::vector<int32_t> used;
            for (int x = 0; x < nE; ++x)
                if (!free_ents[(size_t) x].empty()) used.push_back(x);
            for (size_t b0 = 0; b0 < used.size(); b0 += kStage) {
                PlanBatch bt;
                bt.experts.assign(used.begin() + (ptrdiff_t) b0,
                                  used.begin() + (ptrdiff_t) std::min(used.size(), b0 + kStage));
                seq.clear();
                for (size_t j = 0; j < bt.experts.size(); ++j)
                    seq.emplace_back((int) j, &free_ents[(size_t) bt.experts[j]]);
                bt.g0 = (int) dp.groups.size();
                plan.add_groups(d, devs[d].stage[dp.batches.size() % 2], l.stride, K, seq);
                bt.g1 = (int) dp.groups.size();
                dp.batches.push_back(std::move(bt));
            }
        }
        seq.clear();
        for (int s = 0; s < l.held[d].n; ++s)
            if (!slot_ents[d][(size_t) s].empty()) seq.emplace_back(s, &slot_ents[d][(size_t) s]);
        const size_t g_before = dp.groups.size();
        plan.add_groups(d, l.held[d].slots, l.stride, K, seq);
        dp.n_slot_groups = (int) (dp.groups.size() - g_before);
    }
    plan.order(K, wts_h);
}

void Prompt::route_out(Layer& l, int T, int r0, int hf) {
    const auto& g = m->g;
    const int K = (int) g.top_k, Ld = (int) g.n_latent;
    MoeDev& d0 = me();
    q8(rin + (size_t) r0 * Ld, T, Ld, d0.tq, l.fmt.gu_type);
    CK(cudaMemcpyAsync(h_ids + (size_t) r0 * K, ids + (size_t) r0 * K, (size_t) T * K * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(h_wts + (size_t) r0 * K, wts + (size_t) r0 * K, (size_t) T * K * 4, cudaMemcpyDeviceToHost, st));
    if (devs.size() > 1)
        CK(cudaMemcpyAsync(hf ? tq_h2 : tq_h, d0.tq, MMQ::q8_bytes(T, Ld), cudaMemcpyDeviceToHost, st));
    CK(cudaEventRecord(hf ? routed2 : routed, st));
}

void Prompt::start_moe(Layer& l, int T, int r0, int hf) {
    const int K = (int) m->g.top_k;
    CK(lamina::core::wait_event(hf ? routed2 : routed));
    mark(1);
    plan_layer(l, T, hf, h_ids + (size_t) r0 * K, h_wts + (size_t) r0 * K);
    mark(2);
    if (streamer != own) enqueue(me(), l, T, hf, r0);
    for (size_t d = 0; d < devs.size(); ++d)
        if ((int) d != streamer && (int) d != own) enqueue(devs[d], l, T, hf, r0);
    enqueue(devs[(size_t) streamer], l, T, hf, r0);
}

void Prompt::moe_b(Layer& l, int T, bool shared_done) {
    route_out(l, T, 0, 0);
    const auto t0 = Clock::now();
    start_moe(l, T, 0, 0);
    if (!shared_done) shared_expert(l, T, sy);
    finish_moe(l, T, 0, 0);
    ms_moe += ms_since(t0);
}

}   // namespace lamina::hy4
