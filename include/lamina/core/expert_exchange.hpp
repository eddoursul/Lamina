// include/lamina/core/expert_exchange.hpp - how the card of a layer in an expert split (core/expert_split.hpp) has the
// others compute their share of its experts: its picks, their weights and the rows they read go out through pinned
// memory, each card's weighted sum of the experts it holds comes back.  A window's exchange runs inside the cards'
// graphs, launched together, behind flags the kernels wait on; a prompt chunk's by kernels behind events, two halves of
// it (kHalves) under way at once.  Kernels, not copies: under Windows a card runs its copies in the order they were
// queued, whatever their streams, so one that waits for a card would hold up those for another.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/kernels/expert_exchange.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace lamina::core {

// ---- what the exchange and the stages' hand-off (core/stage_hand.hpp) share
/// `n` values in pinned memory every card maps (a refusal said, the run ended)
void map_pinned(Mapped<float>& m, size_t n);
void map_pinned(Mapped<int32_t>& m, size_t n);
void map_pinned(Mapped<uint32_t>& m, size_t n);
/// A flag past every number a card waits for
void raise_open(Mapped<uint32_t>& flag) noexcept;
/// `ev` where `st` is now, sent to the card
void mark_sent(cudaEvent_t ev, cudaStream_t st);
/// The card is through with what `ev` was last recorded behind
bool is_through(cudaEvent_t ev);

/// The entries of T rows a card computes: the picks [T][top_k], their weights, the rows [T][n_in]
struct ExpertRows {
    int32_t* ids = nullptr;
    float* wts = nullptr;
    float* x = nullptr;
};

class ExpertExchange {
public:
    static constexpr int kHalves = 2;
    ExpertExchange() = default;
    ~ExpertExchange() { open(); }
    ExpertExchange(const ExpertExchange&) = delete;
    ExpertExchange& operator=(const ExpertExchange&) = delete;

    /// The cards `devs` and the streams they compute on, the layers' card first; windows of up to `window` rows, halves
    /// of up to `rows`.  The current device stays.
    void start(const std::vector<int>& devs, const std::vector<cudaStream_t>& st, int n_in, int top_k, int window,
               int rows);
    bool on() const { return !cards_.empty(); }
    /// No card waits for another any more (a run that ends in the middle of a window)
    void open() noexcept;

    // ---- a layer of a window of T rows, captured into every card's graph in the layers' order (the kernels wait for
    // each other: launched eagerly, one could hold up the load of a kernel it waits for)
    void post(const ExpertRows& r, int T);
    void take(int s, const ExpertRows& r, int T);
    void answer(int s, const float* sum, int T);
    void add(float* sum, bool own, int T);

    // ---- a layer of half h of a prompt chunk, or of any rows run eagerly: `r` and the sums stay as they are until the
    // first card's collect; a reply is on its way into the first card's memory at once
    void send(int h, const ExpertRows& r, int T);
    void receive(int s, int h, const ExpertRows& r, int T);
    void reply(int s, int h, const float* sum, int T);
    void collect(int h, float* sum, bool own, int T);
    /// Half h's rows are out, the other cards' sums of it in the first card's memory: what is queued behind either then
    /// waits for no other card
    bool rows_out(int h) const;
    bool sums_in(int h) const;
    /// Card s (1..) is through with every half it was given
    bool answered(int s) const;

private:
    /// A half's rows and sums in pinned memory
    struct Half {
        Mapped<float> x, wts, sum;
        Mapped<int32_t> ids;
        cudaEvent_t made = nullptr, moved = nullptr;   // on the card's stream, across its link: rows out, sums back
        cudaEvent_t got = nullptr;                     // (another card's) the rows are there
        float* here = nullptr;                         // (another card's) its sums in the first card's memory ...
        cudaEvent_t landed = nullptr;                  // ... there
    };
    struct Card {
        int dev = 0;
        cudaStream_t st = nullptr, out = nullptr, in = nullptr;   // its work, its kernels to RAM and from it
        Half half[kHalves];
        uint32_t* count = nullptr;   // the last layer of a window it has seen (its memory)
        Mapped<float> sum;           // a window's sums
        Mapped<uint32_t> done;
    };
    std::vector<Card> cards_;
    Mapped<float> rows_, wts_;   // a window's
    Mapped<int32_t> ids_;
    Mapped<uint32_t> rung_;
    kernels::ExpertPost post_;
    kernels::ExpertAnswers answers_;
    int n_in_ = 0, top_k_ = 0;
};

}   // namespace lamina::core
