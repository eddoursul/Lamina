// src/hy4/hy4_stage.cpp - see hy4_stage.hpp.
#include "hy4_stage.hpp"

#include "lamina/core/device_memory.hpp"
#include "lamina/core/poll_wait.hpp"

#include <algorithm>
#include <cstdio>
#include <utility>

namespace lamina::hy4 {

using lamina::core::OnDevice;

Stage::~Stage() {
    if (th_.joinable()) {
        {
            const std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        th_.join();
    }
}

bool Stage::init(int64_t layer, const std::vector<int>& tier_devs, int64_t n_from) {
    const Geometry& g = E.m->g;
    const auto no = [](const char* why) {
        std::fprintf(stderr, "lamina: --prompt-split: prompts in one stage (%s)\n", why);
        return false;
    };
    if (layer <= 0 || layer >= g.n_layers) return no("it takes a layer after the first");
    if (tier_devs.empty()) return no("no other GPU");
    if (!E.elastic) return no("the K/V does not grow, so the slots have no chunks to lend");
    if (E.drafts_on && E.m->has_mtp) return no("the MTP block's drafts read every row's last state");
    if (first.trace) return no("LAMINA_HY4_PP_TRACE times one stage");
    const std::vector<Layer>& ls = E.m->layers;
    if (ls[(size_t) layer].weights0 == nullptr) return no("the weights are not in one range");
    size_t most = 0;
    for (size_t d = 0; d < tier_devs.size(); ++d) {
        if ((int) d + 1 == first.streamer && tier_devs.size() > 1) continue;
        const OnDevice ds(tier_devs[d]);
        size_t fr = 0, tot = 0;
        CK(lamina::core::device_mem_info(&fr, &tot));
        if (tot > most) {
            most = tot;
            gi = (int) d + 1;
        }
    }
    dev_ = tier_devs[(size_t) gi - 1];
    from = n_from;
    row_ = (size_t) (g.hc * g.n_embd);
    {
        const OnDevice ds(dev_);
        if (!p.init_stage(first, gi, (size_t) layer, tier_devs)) return no("the snapshots' layout");
        in_ = stream_new();
        left_ = event_new();
        for (cudaEvent_t& e : state_in_) e = event_new();
    }
    const size_t subs = (size_t) (p.pass / p.cap + 1);
    out_ = stream_new();
    main_ = stream_new();
    back_in_ = event_new();
    for (cudaEvent_t& e : state_ev_) e = event_new();
    for (size_t k = 0; k < subs; ++k) {
        ready_.push_back(event_new());
        sent_ev_.push_back(event_new());
        const OnDevice ds(dev_);
        in_ev_.push_back(event_new());
    }
    x_h_ = halloc<float>((size_t) p.pass * row_);
    size_t cells = 0, state = row_ * sizeof(float);
    const size_t pooled = (size_t) g.idx_dim * 4, tail = (size_t) kTail * 2 * (size_t) g.idx_dim * 4;
    for (const Layer* l : p.ls) {
        if (l->swa) state += (size_t) l->kv_cells * l->kv_row();
        else cells += (size_t) p.pass * l->kv_row() + (size_t) (p.pass / g.idx_pool + 1) * pooled;
        if (l->has_idx) state += tail;
        if (E.m->dfly.on && E.dfly_slot(l->il) >= 0) state += (size_t) (g.idx_top_k + 1) * 4;
    }
    back_bytes_ = std::max(cells, state);
    back_h_ = halloc<uint8_t>(back_bytes_);
    E.lend_tiers = tier_devs;
    size_t lent = 0;
    for (const LentRange& r : p.ranges) lent += (size_t) r.chunks() * lamina::core::vmm_granularity();
    std::fprintf(
        stderr,
        "lamina: prompt parts of %lld tokens or more in two stages: layers %lld-%lld on GPU %d, %.1f GiB lent by "
        "the GPUs' slots meanwhile, %.1f GiB of pinned memory\n",
        (long long) from, (long long) layer, (long long) g.n_layers - 1, dev_, (double) lent / (double) (1ull << 30),
        (double) ((size_t) p.pass * row_ * 4 + back_bytes_) / (double) (1ull << 30));
    th_ = std::thread([this] { worker(); });
    return true;
}

// ---- the thread

void Stage::push(Job j) {
    {
        const std::lock_guard<std::mutex> lk(mu_);
        jobs_.push_back(std::move(j));
        ++left_jobs_;
    }
    cv_.notify_all();
}

/// Until `until` holds (under the lock) or the stage has failed, whose error then ends the caller
void Stage::wait(const std::function<bool()>& until) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return failed_ || until(); });
    if (failed_) std::rethrow_exception(failed_);
}

void Stage::worker() {
    (void) cudaSetDevice(dev_);
    for (;;) {
        Job j;
        bool skip = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return quit_ || !jobs_.empty(); });
            if (jobs_.empty()) return;
            j = std::move(jobs_.front());
            jobs_.pop_front();
            skip = failed_ != nullptr;
        }
        try {
            if (skip) {
            } else if (j.kind == Job::kIn) {
                state_in(j.p0);
            } else if (j.kind == Job::kChunk) {
                run(j);
            } else {
                state_back();
            }
        } catch (...) {
            const std::lock_guard<std::mutex> lk(mu_);
            if (!failed_) failed_ = std::current_exception();
        }
        {
            const std::lock_guard<std::mutex> lk(mu_);
            --left_jobs_;
        }
        cv_.notify_all();
    }
}

// ---- a part

bool Stage::begin(int64_t n) {
    if (n < from || live_) return false;
    const int64_t p0 = E.pos(), p1 = p0 + n;
    E.settle(true);
    E.ensure(p1);
    live_ = true;
    p.plan_cells(p1);
    // every GPU's chunks at once, the main GPU's pass buffers with them (pass_begin finds them spare): a second lend
    // would take the experts displaced by the first for the ones to bring back
    for (size_t d = 0; d < p.ranges.size(); ++d)
        if (!map((int) d, d == 0 ? first.pass_chunks(n) : 0)) {
            end();
            return false;
        }
    p.place_weights();
    failed_ = nullptr;
    opened_ = read_ = 0;
    sent_ = out_rows_ = 0;
    last_in_ = nullptr;
    p.mr = E.mr;
    if (p.mrope != nullptr) p.mr.tab = p.mrope;
    first.next = this;
    first.ls.resize(E.m->layers.size() - p.ls.size());
    first.reads->modules(0, p.e0);
    Job j;
    j.p0 = p0;
    push(std::move(j));
    return true;
}

/// GPU d's range on chunks its slots lend, `more` of them left spare
bool Stage::map(int d, int64_t more) {
    const OnDevice ds(p.devs[(size_t) d].dev);
    LentRange& r = p.ranges[(size_t) d];
    return E.lend_chunks(d, r.chunks() + more) && r.make() &&
           r.vm->map_range(0, r.chunks(), [&] { return E.spare_of(d).take(); });
}

/// The thread out of its jobs and the GPUs idle, after an error on either stage's side
void Stage::stop() {
    {
        std::unique_lock<std::mutex> lk(mu_);
        if (left_jobs_ == 0 && !failed_) return;
        if (!failed_) failed_ = std::make_exception_ptr(Fatal{1});   // (its waits end)
        cv_.notify_all();
        cv_.wait(lk, [&] { return left_jobs_ == 0; });
    }
    for (const MoeDev& d : p.devs) {
        const OnDevice ds(d.dev);
        (void) cudaDeviceSynchronize();
    }
}

void Stage::end() {
    if (!live_) return;
    live_ = false;
    stop();
    first.next = nullptr;
    first.all_layers();
    for (size_t d = 0; d < p.ranges.size(); ++d) {
        const OnDevice ds(p.devs[d].dev);
        if (LentRange& r = p.ranges[d]; r.vm) {
            E.spare_of((int) d).unmap_from(*r.vm, 0, r.vm->chunks());
            r.vm.reset();
        }
        if (d == 0 && first.lent_live) continue;   // (pass_end's)
        E.slots_back((int) d);
        E.queue_restore((int) d);
    }
}

// ---- the streams between the GPUs

void Stage::open(const int32_t* toks, int T, int T_next, int64_t p0, const std::vector<Mark>& marks) {
    Job& j = opening_;
    j = Job{};
    j.kind = Job::kChunk;
    j.before = (int) std::min<int64_t>(p0, E.m->g.ngram - 1);
    j.toks.assign(E.seq.begin() + (p0 - j.before), E.seq.begin() + p0);
    j.toks.insert(j.toks.end(), toks, toks + T + T_next);
    j.T = T;
    j.T_next = T_next;
    j.p0 = p0;
    j.marks = marks;
}

void Stage::send(int r0, int n, int sub) {
    if (r0 == 0) {   // the chunk's first rows: once the stage has read the last chunk's out of the buffer
        wait([&] { return read_ == opened_; });
        if (last_in_ != nullptr) CK(lamina::core::wait_event(last_in_));
        {
            const std::lock_guard<std::mutex> lk(mu_);
            ++opened_;
            sent_ = 0;
        }
        push(std::move(opening_));
    }
    out_sub_ = sub;
    out_rows_ = r0 + n;
    for (int r = r0; r < r0 + n; r += sub) {
        const size_t k = (size_t) (r / sub), rows = (size_t) std::min(sub, r0 + n - r);
        CK(cudaEventRecord(ready_[k], first.st));
        CK(cudaStreamWaitEvent(out_, ready_[k], 0));
        CK(cudaMemcpyAsync(x_h_ + (size_t) r * row_, first.X + (size_t) r * row_, rows * row_ * 4,
                           cudaMemcpyDeviceToHost, out_));
        CK(cudaEventRecord(sent_ev_[k], out_));
        {
            const std::lock_guard<std::mutex> lk(mu_);
            sent_ = (int) k + 1;
        }
        cv_.notify_all();
    }
    (void) cudaStreamQuery(out_);   // (under WDDM a stream's work starts at its next call)
}

void Stage::wait_sent(int rows) {
    for (int r = 0; r < std::min(rows, out_rows_); r += out_sub_)
        CK(cudaStreamWaitEvent(first.st, sent_ev_[(size_t) (r / out_sub_)], 0));
}

void Stage::take_in(int r0, int ts, int sub, int T) {
    const size_t k = (size_t) (r0 / sub);
    wait([&] { return sent_ > (int) k; });
    // (its copy is queued once the other card's has landed: a copy that waits for another card holds up this one's
    // others)
    CK(lamina::core::wait_event(sent_ev_[k]));
    CK(cudaMemcpyAsync(p.X + (size_t) r0 * row_, x_h_ + (size_t) r0 * row_, (size_t) ts * row_ * 4,
                       cudaMemcpyHostToDevice, in_));
    CK(cudaEventRecord(in_ev_[k], in_));
    CK(cudaStreamWaitEvent(p.st, in_ev_[k], 0));
    if (r0 + ts < T) return;
    {
        const std::lock_guard<std::mutex> lk(mu_);
        last_in_ = in_ev_[k];
        ++read_;
    }
    cv_.notify_all();
}

// ---- the stage's side

/// The layers' weights and their state so far (`cells` cells) onto the stage's GPU, through the streams' buffer in two
/// halves while the first chunk is on the main GPU
void Stage::state_in(int64_t cells) {
    const Geometry& g = E.m->g;
    std::vector<Copy> cp;
    const auto add = [&](void* dst, const void* src, size_t n) {
        if (n > 0) cp.push_back({(uint8_t*) dst, (const uint8_t*) src, n});
    };
    add(p.weights, p.weights_from, p.weights_bytes);
    for (const Layer* l : p.ls) {
        const Layer& h = E.m->layers[(size_t) l->il];
        if (l->swa) add(l->kv, h.kv, (size_t) l->kv_cells * l->kv_row());
        else {
            add(l->kv, h.kv, (size_t) cells * l->kv_row());
            add(l->pooled, h.pooled, (size_t) (cells / g.idx_pool) * (size_t) g.idx_dim * 4);
        }
        if (l->has_idx) add(l->tail, h.tail, (size_t) kTail * 2 * (size_t) g.idx_dim * 4);
    }
    if (p.mrope != nullptr) add(p.mrope, E.mrope_d, (size_t) E.ctx * 3 * 4);
    constexpr size_t kBatch = (size_t) 64 << 20;
    const size_t half = std::min(kBatch, (size_t) p.pass * row_ * 4 / 2);
    uint8_t* const host = reinterpret_cast<uint8_t*>(x_h_);
    size_t i = 0, off = 0;
    for (int b = 0; i < cp.size(); b ^= 1) {
        CK(lamina::core::wait_event(state_in_[b]));
        std::vector<Copy> in;
        {
            const OnDevice ds(first.main_dev);
            for (size_t at = 0; i < cp.size() && at < half;) {
                const size_t n = std::min(cp[i].n - off, half - at);
                CK(cudaMemcpyAsync(host + (size_t) b * half + at, cp[i].src + off, n, cudaMemcpyDeviceToHost, main_));
                in.push_back({cp[i].dst + off, host + (size_t) b * half + at, n});
                at += n;
                off += n;
                if (off == cp[i].n) {
                    ++i;
                    off = 0;
                }
            }
            CK(cudaEventRecord(state_ev_[b], main_));
        }
        CK(lamina::core::wait_event(state_ev_[b]));
        for (const Copy& c : in) CK(cudaMemcpyAsync(c.dst, c.src, c.n, cudaMemcpyHostToDevice, in_));
        CK(cudaEventRecord(state_in_[b], in_));
    }
    CK(lamina::core::wait_stream(in_));
}

void Stage::run(const Job& j) {
    p.run_stage(j.toks, j.before, j.T, j.T_next, j.p0, j.marks);
    cells_back(j.p0, j.T);
    last_T_ = j.T;
    const std::lock_guard<std::mutex> lk(mu_);
    done_.insert(done_.end(), j.marks.begin(), j.marks.end());
}

void Stage::to_main(const std::vector<Copy>& copies) {
    CK(lamina::core::wait_event(back_in_));
    size_t at = 0;
    for (const Copy& c : copies) {
        CK(cudaMemcpyAsync(back_h_ + at, c.src, c.n, cudaMemcpyDeviceToHost, p.st));
        at += c.n;
    }
    CK(cudaEventRecord(left_, p.st));
    CK(lamina::core::wait_event(left_));
    const OnDevice ds(first.main_dev);
    at = 0;
    for (const Copy& c : copies) {
        CK(cudaMemcpyAsync(c.dst, back_h_ + at, c.n, cudaMemcpyHostToDevice, main_));
        at += c.n;
    }
    CK(cudaEventRecord(back_in_, main_));
    (void) cudaStreamQuery(main_);
}

void Stage::cells_back(int64_t p0, int T) {
    const int64_t pool = E.m->g.idx_pool, g0 = p0 / pool, g1 = (p0 + T) / pool;
    const size_t pk = (size_t) E.m->g.idx_dim;
    std::vector<Copy> cp;
    for (const Layer* l : p.ls) {
        if (l->swa) continue;
        const Layer& h = E.m->layers[(size_t) l->il];
        const size_t kr = l->kv_row();
        cp.push_back({h.kv + (size_t) p0 * kr, l->kv + (size_t) p0 * kr, (size_t) T * kr});
        if (g1 > g0)
            cp.push_back({(uint8_t*) (h.pooled + (size_t) g0 * pk), (const uint8_t*) (l->pooled + (size_t) g0 * pk),
                          (size_t) (g1 - g0) * pk * 4});
    }
    to_main(cp);
}

void Stage::state_back() {
    const Geometry& g = E.m->g;
    std::vector<Copy> cp;
    for (const Layer* l : p.ls) {
        const Layer& h = E.m->layers[(size_t) l->il];
        if (l->swa) cp.push_back({h.kv, l->kv, (size_t) l->kv_cells * l->kv_row()});
        if (l->has_idx)
            cp.push_back({(uint8_t*) h.tail, (const uint8_t*) l->tail, (size_t) kTail * 2 * (size_t) g.idx_dim * 4});
        if (const int s = E.m->dfly.on ? E.dfly_slot(l->il) : -1; s >= 0) {
            const size_t c = (size_t) s * kMaxT * (size_t) g.idx_top_k, n = (size_t) s * kMaxT;
            cp.push_back(
                {(uint8_t*) (E.snap_cells + c), (const uint8_t*) (p.pick_cells + c), (size_t) g.idx_top_k * 4});
            cp.push_back({(uint8_t*) (E.snap_n + n), (const uint8_t*) (p.pick_n + n), 4});
        }
    }
    cp.push_back({(uint8_t*) first.X, (const uint8_t*) (p.X + (size_t) (last_T_ - 1) * row_), row_ * 4});
    to_main(cp);
}

std::vector<Mark> Stage::landed(bool all) {
    if (all) wait([&] { return left_jobs_ == 0; });
    const std::lock_guard<std::mutex> lk(mu_);
    if (failed_) std::rethrow_exception(failed_);
    return std::exchange(done_, {});
}

void Stage::finish() {
    Job j;
    j.kind = Job::kBack;
    push(std::move(j));
    wait([&] { return left_jobs_ == 0; });
    CK(lamina::core::wait_event(back_in_));
    p.count();
}

}   // namespace lamina::hy4
