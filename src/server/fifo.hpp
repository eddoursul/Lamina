// src/server/fifo.hpp - a place in line, and the rule that only the line's front may take: the order the server's
// admission gates hand themselves out in (the engine's single turn, the control lines, a free batch slot).
//
// A waiter takes a numbered place when it starts waiting (a Ticket) and only the front of the line may take; waiting
// never moves it. A free gate is never raced for, so a request that arrives later cannot pass one that waits
// (tests/server/test_queue_fairness.py). The server's four ways to wait are four methods: acquire() with Hooks (a wait
// with its cancel checks and heartbeats), acquire() without them (plain blocking), try_take() (never waits), and
// front() (a countable resource, claimed under the caller's lock).
//
// Locking: waiting on the gate locks itself; asking the gate needs your lock. acquire(), try_take(), a Ticket's life
// and a Hold's release take the gate's mutex and are never called with it held; front(), depth(), front_wait_s() and
// oldest_wait_s() are called with it held, as half of a decision the caller completes with its own state (a free slot
// claimed in the same critical section). The gate borrows its caller's mutex for that reason: the batch path's
// admission is one predicate under the mutex that already guards the slots.
//
// Invariants:
//   1. no barging: only the front of the line (lowest tier, then lowest number) takes; try_take() refuses while
//      anybody waits.
//   2. no lost wake: the owner flag and the line change under the gate's mutex and notify inside it, and acquire()
//      parks on the choice itself, so a release that lands while it is not parked is seen when it parks.
//   3. no leak: a place is a Ticket and a taken gate a Hold, neither copied nor moved out of its scope; their
//      destructors give up what they hold on every way out (return, throw, cancel).
//   4. no deadlock: the Hooks run with the mutex released; a request never holds the control lines while it waits
//      for a slot.
//   5. progress: a non-empty line has a front, a free gate never refuses it, and every take or abandonment removes a
//      place.
#pragma once

#include "sync.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <utility>

namespace lamina {

/// why acquire() ended without the gate
enum class Abort {
    kNone,      ///< the gate is held
    kGone,      ///< a hook said so: the client left, or what was waited for is gone
    kExpired,   ///< the place's deadline passed (the server's queue_timeout)
};

class FifoGate;

/// a gate taken, until its scope ends (an exception too) or release(); takes the gate's mutex, so never released by
/// a thread that holds it
class Hold {
public:
    Hold() = default;
    Hold(Hold&& other) noexcept : gate_(std::exchange(other.gate_, nullptr)) {}
    Hold& operator=(Hold&& other) noexcept {
        if (this != &other) {
            release();
            gate_ = std::exchange(other.gate_, nullptr);
        }
        return *this;
    }
    Hold(const Hold&) = delete;
    Hold& operator=(const Hold&) = delete;
    ~Hold() { release(); }
    explicit operator bool() const { return gate_ != nullptr; }
    void release();   ///< the gate to the line's front now (again: nothing)

private:
    friend class FifoGate;
    explicit Hold(FifoGate& gate) : gate_(&gate) {}
    FifoGate* gate_ = nullptr;
};

/// a place in a gate's line from its declaration to the end of its scope (or leave()). The line keeps its address: a
/// local of the waiting code, never moved, never declared with the gate's mutex held.
class Ticket {
public:
    /// joins `gate`'s line at the back. `deadline`: the gate clock's instant acquire() gives up at (none: as long as
    /// it takes). `meta`: the caller's number for its Tier (the engine's: the prompt's length). `ranked`: false for a
    /// re-admission, which an ordering Tier keeps behind the first asks. `seq`, `since`: the place's number and its
    /// start where the caller drew them (a request's from when its route accepted it), else the gate's own counter and
    /// clock (0) - so a caller's numbers start at 1: a 0 drawn from elsewhere would sort first.
    Ticket(FifoGate& gate, std::optional<double> deadline = std::nullopt, int64_t meta = 0, bool ranked = true,
           uint64_t seq = 0, double since = 0);
    Ticket(const Ticket&) = delete;
    Ticket& operator=(const Ticket&) = delete;
    ~Ticket() { leave(); }

    void leave();   ///< out of the line now (again: nothing)
    double since() const { return since_; }
    int64_t meta() const { return meta_; }
    bool ranked() const { return ranked_; }

private:
    friend class FifoGate;
    FifoGate* gate_ = nullptr;
    uint64_t seq_ = 0;
    double since_ = 0.0;
    int64_t meta_ = 0;
    bool ranked_ = true;
    std::optional<double> deadline_;
};

/// a line of waiters for one gate (or for a countable resource), over a mutex and condition variable the caller owns
class FifoGate {
public:
    /// the line's order beside arrival: a smaller tier goes first, then the lower number. Asked under the gate's mutex
    /// at each decision, so a place may age into another tier while it waits. None: one tier, the arrival order alone.
    using Tier = std::function<int(const Ticket&)>;
    /// the stamps' and deadlines' clock (none: mono()); a test's own makes its waits exact
    using Clock = std::function<double()>;
    /// the tier a Tier gives a re-admission (ranked false) until it ages: behind every tier the Tier forms otherwise
    static constexpr int kUnrankedTier = 1 << 28;
    static constexpr double kSliceS = 10.0;

    /// what a wait does while it waits, with the gate's mutex released: `tick` every `tick_s` seconds ("still worth
    /// waiting?": false ends it as kGone; the caller's cancel check), `beat` every `beat_s` (a waiting stream's
    /// keep-alive: false ends it as kGone, the client left). Either may throw: the place is left, the exception the
    /// caller's. Hooks{}: a plain blocking wait.
    struct Hooks {
        double tick_s = kSliceS;
        double beat_s = kSliceS;
        std::function<bool()> tick;
        std::function<bool()> beat;
    };

    FifoGate(std::mutex& mu, std::condition_variable& cv, Tier tier = nullptr, Clock clock = nullptr)
        : mu_(&mu), cv_(&cv), tier_(std::move(tier)), now_(std::move(clock)) {}
    FifoGate(const FifoGate&) = delete;
    FifoGate& operator=(const FifoGate&) = delete;

    /// the gate once `place` is the line's front: {hold, kNone}, else {empty, kGone or kExpired}. The place is out of
    /// the line on every return and throw, the next one woken. Chosen, the tick and the deadline are asked once more
    /// with the mutex released, and the front once more with it back.
    std::pair<Hold, Abort> acquire(Ticket& place, const Hooks& hooks);
    std::pair<Hold, Abort> acquire(Ticket& place) { return acquire(place, Hooks{}); }

    /// the gate if it is free and nobody waits for it, else an empty Hold; it takes no place (a poll leaves nothing)
    Hold try_take();

    // ---- with the gate's mutex held
    /// `place` is the line's front: it may claim a countable resource (a batch slot) in the caller's critical section
    bool front(const Ticket& place) const { return front_place() == &place; }
    size_t depth() const { return line_.size(); }
    /// the front's wait at `now` (0: nobody waits)
    double front_wait_s(double now) const {
        const Ticket* f = front_place();
        return f == nullptr ? 0.0 : now - f->since_;
    }
    /// the longest wait in the line at `now`: with a Tier the front can be younger than a place behind it
    double oldest_wait_s(double now) const {
        double oldest = now;
        for (const Ticket* e : line_) oldest = std::min(oldest, e->since_);
        return now - oldest;
    }

private:
    friend class Hold;
    friend class Ticket;
    int tier_of(const Ticket& e) const { return tier_ == nullptr ? 0 : tier_(e); }
    /// the place of the lowest (tier, number), the first joined of equals; computed at each decision, never stored
    const Ticket* front_place() const {
        const Ticket* best = nullptr;
        int best_tier = 0;
        for (const Ticket* e : line_) {
            const int t = tier_of(*e);
            if (best == nullptr || std::make_pair(t, e->seq_) < std::make_pair(best_tier, best->seq_)) {
                best = e;
                best_tier = t;
            }
        }
        return best;
    }
    void leave_locked(Ticket& place) {
        line_.erase(std::remove(line_.begin(), line_.end(), &place), line_.end());
        place.gate_ = nullptr;   // (its destructor has nothing left to do)
        cv_->notify_all();       // the new front may take
    }
    double now_locked() const { return now_ ? now_() : mono(); }
    bool expired(const Ticket& place) const { return place.deadline_ && now_locked() >= *place.deadline_; }

    std::mutex* mu_;
    std::condition_variable* cv_;
    Tier tier_;
    Clock now_;
    std::deque<Ticket*> line_;   ///< in join order: a decision scans it (the server's concurrency: a few places)
    uint64_t next_seq_ = 1;
    bool owned_ = false;   ///< the gate is held (a countable resource's line leaves it false)
};

inline Ticket::Ticket(FifoGate& gate, std::optional<double> deadline, int64_t meta, bool ranked, uint64_t seq,
                      double since)
    : gate_(&gate), meta_(meta), ranked_(ranked), deadline_(deadline) {
    std::lock_guard<std::mutex> lk(*gate.mu_);
    seq_ = seq != 0 ? seq : gate.next_seq_++;
    since_ = since != 0.0 ? since : gate.now_locked();
    gate.line_.push_back(this);
}

inline void Ticket::leave() {
    if (gate_ == nullptr) return;
    std::lock_guard<std::mutex> lk(*gate_->mu_);
    gate_->leave_locked(*this);
}

inline void Hold::release() {
    if (gate_ == nullptr) return;
    FifoGate& g = *std::exchange(gate_, nullptr);
    std::lock_guard<std::mutex> lk(*g.mu_);
    g.owned_ = false;
    g.cv_->notify_all();   // inside the mutex: a wait about to park reads the same state
}

inline std::pair<Hold, Abort> FifoGate::acquire(Ticket& place, const Hooks& hooks) {
    try {
        std::unique_lock<std::mutex> lk(*mu_);
        double beat_at = now_locked();
        for (;;) {
            if (expired(place)) {
                leave_locked(place);
                return {Hold{}, Abort::kExpired};
            }
            if (!owned_ && front(place)) {
                lk.unlock();   // the chosen place asked again, the mutex released: no grant is in flight meanwhile
                const bool keep = hooks.tick == nullptr || hooks.tick();
                lk.lock();
                if (!keep || expired(place)) {
                    leave_locked(place);
                    return {Hold{}, keep ? Abort::kExpired : Abort::kGone};
                }
                if (!owned_ && front(place)) {   // (else a place that aged past this one takes first)
                    line_.erase(std::remove(line_.begin(), line_.end(), &place), line_.end());
                    place.gate_ = nullptr;
                    owned_ = true;   // (nobody else may take now: no one to wake)
                    return {Hold{*this}, Abort::kNone};
                }
            }
            double slice = hooks.tick_s > 0.0 ? hooks.tick_s : kSliceS;
            if (place.deadline_) slice = std::max(0.0, std::min(slice, *place.deadline_ - now_locked()));
            const double before = now_locked();
            lk.unlock();
            bool keep = hooks.tick == nullptr || hooks.tick();
            if (keep && hooks.beat != nullptr && before - beat_at >= hooks.beat_s) {
                beat_at = before;
                keep = hooks.beat();
            }
            lk.lock();
            if (!keep) {
                leave_locked(place);
                return {Hold{}, Abort::kGone};
            }
            // parked on the choice itself: a release that landed while the hooks ran is seen at once, not at the
            // slice's end (only the front may take: a missed one would stall the whole line)
            cv_->wait_for(lk, std::chrono::duration<double>(slice),
                          [&] { return expired(place) || (!owned_ && front(place)); });
        }
    } catch (...) {
        place.leave();   // a hook threw: the place is left, the next woken
        throw;
    }
}

inline Hold FifoGate::try_take() {
    std::lock_guard<std::mutex> lk(*mu_);
    if (!line_.empty() || owned_) return Hold{};
    owned_ = true;
    return Hold{*this};
}

}   // namespace lamina
