// include/lamina/core/stage_hand.hpp - the rows a stage's card hands to the next one's in an expert split
// (core/expert_split.hpp), through pinned memory: a window's inside the two cards' graphs, launched together, behind a
// flag; a prompt chunk's halves by kernels on streams of their own behind events, so that each card is at its next work
// while they cross.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/expert_exchange.hpp"
#include "lamina/kernels/expert_exchange.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace lamina::core {

class StageHand {
public:
    StageHand() = default;
    ~StageHand() { open(); }
    StageHand(const StageHand&) = delete;
    StageHand& operator=(const StageHand&) = delete;

    /// From card `from` (its work on `from_st`) to card `to`: rows of `n` floats (a multiple of 4), windows of up to
    /// `window`, halves of up to `rows`.  The current device stays.
    void start(int from, cudaStream_t from_st, int to, cudaStream_t to_st, int n, int window, int rows);
    /// Neither card waits for the other any more (a run that ends in the middle of a window)
    void open() noexcept;

    // ---- a window's T rows, captured into the cards' graphs
    void post(const float* rows, int T);
    void take(float* rows, int T);

    // ---- half h of a prompt chunk, or any rows run eagerly
    /// The first card's `rows` out once its stream has made them; clear(h): its stream may write them again from here
    void send(int h, const float* rows, int T);
    void clear(int h);
    /// ... into the second card's `rows` once it is through with them (through(h) of the chunk before: `st`, its stream
    /// that read them last), its stream after them.  Queued before the first card's next send(h).
    void receive(int h, float* rows, int T);
    void through(int h, cudaStream_t st);
    /// Half h's rows are out: what receive queues then waits for no other card
    bool rows_out(int h) const { return is_through(half_[h].sent); }
    /// The first card's stream that send's copies run on
    cudaStream_t out() const { return from_.link; }

private:
    struct Half {
        Mapped<float> rows;
        cudaEvent_t made = nullptr, sent = nullptr;     // the first card's: its work on them done, they are out
        cudaEvent_t got = nullptr, through = nullptr;   // the second's: they are in, its work on them done
    };
    struct Side {
        int dev = 0;
        cudaStream_t st = nullptr, link = nullptr;   // its work, its kernels over the link
        uint32_t* count = nullptr;                   // the windows it has seen (its memory)
    };
    Side from_, to_;
    Half half_[ExpertExchange::kHalves];
    Mapped<float> rows_;   // a window's
    Mapped<uint32_t> rung_;
    kernels::ExpertPost post_;
    int n_ = 0;
};

}   // namespace lamina::core
