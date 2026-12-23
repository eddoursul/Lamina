// src/core/stage_hand.cpp - a stage's rows on to the next stage's card, the host's side (the header)
#include "lamina/core/stage_hand.hpp"

#include "lamina/core/cuda_host.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/platform/cpu_arch.hpp"

namespace lamina::core {

namespace K = lamina::kernels;

void StageHand::start(int from, cudaStream_t from_st, int to, cudaStream_t to_st, int n, int window, int rows) {
    n_ = n;
    map_pinned(rows_, (size_t) window * n);
    map_pinned(rung_, 1);
    post_ = {rows_.d, nullptr, nullptr, rung_.d};
    for (Half& h : half_) map_pinned(h.rows, (size_t) rows * n);
    from_ = {from, from_st};
    to_ = {to, to_st};
    for (Side* s : {&from_, &to_}) {
        const OnDevice on(s->dev);
        s->link = stream_new();
        s->count = dzero<uint32_t>(1);
        for (Half& h : half_) {
            (s == &from_ ? h.made : h.got) = event_new();
            (s == &from_ ? h.sent : h.through) = event_new();
        }
    }
}

void StageHand::open() noexcept {
    raise_open(rung_);
    lamina::platform::device_store_fence();
}

void StageHand::post(const float* rows, int T) {
    K::exchange_post(rows, nullptr, nullptr, T, 0, n_, post_, from_.count, from_.st);
}
void StageHand::take(float* rows, int T) {
    K::exchange_take(post_, T, 0, n_, rows, nullptr, nullptr, to_.count, to_.st);
}

void StageHand::send(int h, const float* rows, int T) {
    Half& f = half_[h];
    mark_sent(f.made, from_.st);
    LAMINA_CK(cudaStreamWaitEvent(from_.link, f.made, 0));
    LAMINA_CK(cudaStreamWaitEvent(from_.link, f.got, 0));   // (the chunk before is out of the pinned rows)
    K::exchange_copy(f.rows.d, rows, (size_t) T * n_ * sizeof(float), from_.link);
    mark_sent(f.sent, from_.link);
}
void StageHand::clear(int h) { LAMINA_CK(cudaStreamWaitEvent(from_.st, half_[h].sent, 0)); }

void StageHand::receive(int h, float* rows, int T) {
    Half& f = half_[h];
    LAMINA_CK(cudaStreamWaitEvent(to_.link, f.sent, 0));
    LAMINA_CK(cudaStreamWaitEvent(to_.link, f.through, 0));
    K::exchange_copy(rows, f.rows.d, (size_t) T * n_ * sizeof(float), to_.link);
    mark_sent(f.got, to_.link);
    LAMINA_CK(cudaStreamWaitEvent(to_.st, f.got, 0));
}
void StageHand::through(int h, cudaStream_t st) { mark_sent(half_[h].through, st); }

}   // namespace lamina::core
