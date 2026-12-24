// src/hy4/hy4_stage.hpp - the second stage of a long prompt on Hy4-flash (--prompt-split L): the layers from L on run
// on a tier's GPU, a chunk behind the main GPU, which runs those before L.
//
// The stage holds no VRAM while no prompt uses it: its buffers, a copy of its layers' dense weights and their caches
// are a range a GPU, whose chunks the expert slots lend for the prompt (Engine::lend_chunks).  Its addresses are
// reserved for the prompt alone too: past ~110 GiB of them in a process, an RTX 3090 has less VRAM.  A part goes
//   begin    the slots lend, the weights and the state so far go across (on its thread, beside the first chunk);
//   a chunk  the main GPU's streams go out through pinned memory a sub-chunk at a time, the stage runs its layers over
//            them, then its new cells go back to the main GPU's caches;
//   finish   the window layers' rings, the indexers' tails, DFly2's picks and the last row's streams go back;
//   end      the chunks return to the slots, the experts they held queued back.
// So the main GPU's state after a part is what one stage leaves there, and the answer runs as before.
#pragma once

#include "hy4_engine.hpp"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace lamina::hy4 {

struct Stage {
    /// The chunks a part has at least: each stage idles for one of them, at the part's one end or the other
    static constexpr int64_t kPieces = 4;

    Engine& E;
    Prompt& first;   // the main GPU's prompt path
    Prompt p;        // its own, on its GPU
    int gi = 0;      // its GPU's place in Engine::gpus
    int64_t from = 0;

    Stage(Engine& e, Prompt& f) : E(e), first(f), p(e) {}
    ~Stage();
    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;

    /// Layers `layer` .. on the tier with the most memory that does not stream the experts no GPU holds (the only tier:
    /// that one), for parts of `n_from` tokens or more.  Before the slots are placed.  False, said, where it cannot.
    bool init(int64_t layer, const std::vector<int>& tier_devs, int64_t n_from);

    /// A part of n tokens at the engine's position in two stages from now on; false: too short, or no VRAM to lend
    bool begin(int64_t n);
    /// The chunk of T rows that the main GPU starts: its job, queued as its first rows leave (send)
    void open(const int32_t* toks, int T, int T_next, int64_t p0, const std::vector<Mark>& marks);
    /// Its rows [r0, r0 + n), in sub-chunks of `sub`, out of X once the stream has written them
    void send(int r0, int n, int sub);
    /// The main GPU's stream behind the last chunk's copies out of X's first `rows` rows
    void wait_sent(int rows);
    /// The snapshots whose chunks have run here too, in order (`all`: every one, waited for)
    std::vector<Mark> landed(bool all);
    /// Every chunk run and the state back on the main GPU, the last row's streams in the first row of its X
    void finish();
    void end();

    /// (its thread) A sub-chunk's streams into the stage's X
    void take_in(int r0, int ts, int sub, int T);

private:
    struct Job {
        enum Kind { kIn, kChunk, kBack } kind = kIn;
        std::vector<int32_t> toks;   // the tokens before the chunk that Engram's hash reads, the chunk, the next chunk
        int before = 0, T = 0, T_next = 0;
        int64_t p0 = 0;
        std::vector<Mark> marks;
    };
    struct Copy {
        uint8_t* dst;
        const uint8_t* src;
        size_t n;
    };
    bool map(int d, int64_t more);
    void stop();
    void push(Job j);
    void wait(const std::function<bool()>& until);
    void worker();
    void run(const Job& j);
    void state_in(int64_t cells);
    void cells_back(int64_t p0, int T);
    void state_back();
    /// `copies` from the stage's GPU to the main one through `back`
    void to_main(const std::vector<Copy>& copies);

    int dev_ = 0;
    size_t row_ = 0;   // a row's streams: floats
    int last_T_ = 0;   // the last chunk's rows
    bool live_ = false;
    // the streams between the GPUs: a chunk's in pinned memory, an event a sub-chunk on each side
    float* x_h_ = nullptr;
    cudaStream_t out_ = nullptr, in_ = nullptr;   // the main GPU's copies out, the stage's in
    cudaStream_t main_ = nullptr;                 // the main GPU's copies of the state, both ways
    std::vector<cudaEvent_t> ready_, sent_ev_, in_ev_;
    int out_rows_ = 0, out_sub_ = 1;   // the last chunk sent
    cudaEvent_t last_in_ = nullptr;
    // the state back: pinned, reused once the main GPU has read it
    uint8_t* back_h_ = nullptr;
    size_t back_bytes_ = 0;
    cudaEvent_t left_ = nullptr, back_in_ = nullptr;    // the stage's GPU has written it, the main one read it
    cudaEvent_t state_ev_[2] = {}, state_in_[2] = {};   // state_in's two halves of x_h_
    // its thread
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> jobs_;
    Job opening_;   // the chunk on the main GPU
    int left_jobs_ = 0;
    int64_t opened_ = 0, read_ = 0;   // chunks whose streams the main GPU began to write, and those read here
    int sent_ = 0;                    // sub-chunks of the last one opened whose copies are queued
    std::vector<Mark> done_;
    std::exception_ptr failed_;
    bool quit_ = false;
    std::thread th_;
};

}   // namespace lamina::hy4
