// src/hy4/engram_reads.cpp - see engram_reads.hpp.
#include "engram_reads.hpp"

#include <algorithm>
#include <utility>

namespace lamina::hy4 {

namespace {
/// Token t's number in Engram's vocabulary, -1 where it has none
int64_t engram_token(const Geometry& g, int32_t t) {
    return t < 0 || t >= (int32_t) g.eng_map.size() ? -1 : g.eng_map[(size_t) t];
}
}   // namespace

bool engram_valid(const Geometry& g, int32_t t) { return engram_token(g, t) >= 0; }

void engram_ids(const Geometry& g, const std::vector<int32_t>& seq, int64_t pos, uint32_t* ids) {
    const int64_t n_gram = g.ngram, n_head = g.heads_per_ngram, n_cols = g.eng_heads();
    const int64_t pad = g.eng_map[(size_t) g.eng_pad];
    uint64_t toks[Geometry::kMaxNgram];
    for (int64_t s = 0; s < n_gram; ++s) {
        const int64_t c = pos - s < 0 ? -1 : engram_token(g, seq[(size_t) (pos - s)]);
        toks[s] = (uint64_t) (c < 0 ? pad : c);
    }
    for (size_t e = 0; e < g.eng_layers.size(); ++e) {
        const uint64_t* mult = g.eng_mult.data() + e * (size_t) n_gram;
        const uint64_t* prime = g.eng_prime.data() + e * (size_t) n_cols;
        const uint64_t* off = g.eng_off.data() + e * (size_t) n_cols;
        uint64_t rolling = toks[0] * mult[0];
        for (int64_t o = 1; o < n_gram; ++o) {
            rolling ^= toks[o] * mult[o];
            for (int64_t h = 0; h < n_head; ++h) {
                const int64_t col = (o - 1) * n_head + h;
                ids[e * (size_t) n_cols + (size_t) col] = (uint32_t) (rolling % prime[col] + off[col]);
            }
        }
    }
}

size_t EngramReads::module_bytes(const Geometry& g, int rows) {
    return (size_t) rows * (size_t) g.eng_heads() * (size_t) g.eng_dim;
}

EngramReads::EngramReads(const Geometry& g, lamina::ngram::PleReader& reader, int rows, uint8_t* raw)
    : g_(g), reader_(reader), rows_(rows), raw_(raw), hi_(g.eng_layers.size()),
      ids_(g.eng_layers.size() * (size_t) rows * (size_t) g.eng_heads()), free_(g.eng_layers.size(), 1),
      idle_(g.eng_layers.size()), th_([this] { issue_loop(); }) {}

EngramReads::~EngramReads() {
    drop(next_);
    drop(now_);
    {
        const std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    th_.join();
}

void EngramReads::modules(int lo, int hi) {
    drop(next_);
    drop(now_);
    lo_ = (size_t) lo;
    hi_ = (size_t) hi;
}

std::shared_ptr<EngramReads::Chunk> EngramReads::chunk_of(const std::vector<int32_t>& seq, int T, int64_t p0) const {
    auto c = std::make_shared<Chunk>();
    c->p0 = p0;
    c->before = (int) std::min<int64_t>((int64_t) seq.size() - T, g_.ngram - 1);
    c->toks.assign(seq.end() - T - c->before, seq.end());
    return c;
}

/// Chunk c's reads out of the way: no more of them issued, those issued waited for
void EngramReads::drop(std::shared_ptr<Chunk>& c) {
    if (!c) return;
    std::unique_lock<std::mutex> lk(mu_);
    c->dropped = true;
    cv_.notify_all();
    cv_.wait(lk, [&] { return c->ended; });
    for (; c->collected < c->tickets.size(); ++c->collected) {
        const auto t = c->tickets[c->collected];
        std::string err;   // (a failed reader fails the next rows() too)
        lk.unlock();
        reader_.collect(t, err);
        lk.lock();
        free_[lo_ + c->collected] = 1;
    }
    c.reset();
}

void EngramReads::start(const std::vector<int32_t>& seq, int T, int64_t p0) {
    std::shared_ptr<Chunk> c = chunk_of(seq, T, p0);
    if (next_ && next_->p0 == c->p0 && next_->before == c->before && next_->toks == c->toks) {
        now_ = std::move(next_);
        next_.reset();
        return;
    }
    drop(next_);
    drop(now_);
    now_ = std::move(c);
    {
        const std::lock_guard<std::mutex> lk(mu_);
        to_issue_.push_back(now_);
    }
    cv_.notify_all();
}

void EngramReads::follow(const int32_t* toks, int T) {
    std::vector<int32_t> seq = now_->toks;   // the hash reads no further back
    seq.insert(seq.end(), toks, toks + T);
    std::shared_ptr<Chunk> c = chunk_of(seq, T, now_->p0 + now_->rows());
    next_ = std::move(c);
    {
        const std::lock_guard<std::mutex> lk(mu_);
        to_issue_.push_back(next_);
    }
    cv_.notify_all();
}

const uint8_t* EngramReads::rows(int e, std::string& err) {
    lamina::ngram::PleReader::Ticket t;
    {
        std::unique_lock<std::mutex> lk(mu_);
        const size_t at = (size_t) e - lo_;
        cv_.wait(lk, [&] { return now_->tickets.size() > at; });
        t = now_->tickets[at];
        now_->collected = at + 1;
    }
    return reader_.collect(t, err) ? place((size_t) e) : nullptr;
}

void EngramReads::done(int e, std::function<void()> idle) {
    {
        const std::lock_guard<std::mutex> lk(mu_);
        idle_[(size_t) e] = std::move(idle);
        free_[(size_t) e] = 1;
    }
    cv_.notify_all();
}

void EngramReads::issue_loop() {
    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
        cv_.wait(lk, [&] { return quit_ || !to_issue_.empty(); });
        if (quit_) return;
        const std::shared_ptr<Chunk> c = to_issue_.front();
        to_issue_.erase(to_issue_.begin());
        issue(*c, lk);
        c->ended = true;
        cv_.notify_all();
    }
}

/// Chunk c's rows hashed and asked for, each module's once its place is free
void EngramReads::issue(Chunk& c, std::unique_lock<std::mutex>& lk) {
    if (c.dropped) return;
    const size_t lo = lo_, hi = hi_, heads = (size_t) g_.eng_heads(), T = (size_t) c.rows();
    lk.unlock();
    std::vector<uint32_t> r(g_.eng_layers.size() * heads);
    for (size_t t = 0; t < T; ++t) {
        engram_ids(g_, c.toks, (int64_t) t + c.before, r.data());
        for (size_t e = lo; e < hi; ++e)
            std::copy_n(r.data() + e * heads, heads, ids_.data() + ((e - lo) * T + t) * heads);
    }
    lk.lock();
    for (size_t e = lo; e < hi; ++e) {
        cv_.wait(lk, [&] { return c.dropped || free_[e]; });
        if (c.dropped) return;
        free_[e] = 0;
        const std::function<void()> idle = std::exchange(idle_[e], nullptr);
        lk.unlock();
        if (idle) idle();
        const auto ticket = reader_.issue(ids_.data() + (e - lo) * T * heads, T * heads, place(e));
        lk.lock();
        c.tickets.push_back(ticket);
        cv_.notify_all();
    }
}

}   // namespace lamina::hy4
