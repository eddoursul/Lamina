// tests/core/expert_exchange_test.cpp - ExpertExchange (expert_exchange.hpp) between three cards, those the process
// sees in turn (one GPU: three streams of it), each other card's sum the rows it got: a window's layers inside graphs,
// run twice, a prompt chunk's two halves at once, and cards let go of in the middle of a window; StageHand
// (stage_hand.hpp) between two cards that each have layers, in windows and over several chunks.  No device: skipped
// (77).
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/expert_exchange.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/core/stage_hand.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {

using namespace lamina::core;

constexpr int kCards = 3, kIn = 768, kTopK = 10, kWindow = 8, kHalfRows = 300, kLayers = 5;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

struct Rig {
    std::vector<int> devs;
    std::vector<cudaStream_t> st;
    ExpertRows rows[kCards][ExpertExchange::kHalves];
    float* sum[kCards][ExpertExchange::kHalves] = {};
    ExpertExchange exchange;

    /// Card `first`'s layers
    explicit Rig(int first = 0) {
        int gpus = 0;
        LAMINA_CK(cudaGetDeviceCount(&gpus));
        for (int s = 0; s < kCards; ++s) {
            devs.push_back((first + s) % kCards % gpus);
            const OnDevice on(devs.back());
            st.push_back(stream_new());
            for (int h = 0; h < ExpertExchange::kHalves; ++h) {
                rows[s][h] = {dzero<int32_t>((size_t) kHalfRows * kTopK), dzero<float>((size_t) kHalfRows * kTopK),
                              dzero<float>((size_t) kHalfRows * kIn)};
                sum[s][h] = dzero<float>((size_t) kHalfRows * kIn);
            }
        }
        exchange.start(devs, st, kIn, kTopK, kWindow, kHalfRows);
    }
    void sync() {
        for (const cudaStream_t s : st) LAMINA_CK(cudaStreamSynchronize(s));
    }
    /// The first card's inputs: x = c + v by column and row, the picks and weights by entry; its sum 1000
    void fill(int h, int T, float v) {
        std::vector<float> x((size_t) T * kIn), w((size_t) T * kTopK), own(x.size(), 1000.f);
        std::vector<int32_t> ids(w.size());
        for (size_t i = 0; i < x.size(); ++i) x[i] = (float) (i % 4099) + v;
        for (size_t e = 0; e < ids.size(); ++e) {
            ids[e] = (int32_t) (e * 7 + (size_t) v);
            w[e] = (float) e * 0.5f + v;
        }
        put(rows[0][h].x, x);
        put(rows[0][h].ids, ids);
        put(rows[0][h].wts, w);
        put(sum[0][h], own);
    }
    template <class T> void put(T* d, const std::vector<T>& v) {
        LAMINA_CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    template <class T> std::vector<T> get(const T* d, size_t n) {
        std::vector<T> v(n);
        LAMINA_CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
    void copy(int s, float* to, const float* from, int T) {
        LAMINA_CK(
            cudaMemcpyAsync(to, from, (size_t) T * kIn * sizeof(float), cudaMemcpyDeviceToDevice, st[(size_t) s]));
    }
    /// Every other card has the first one's picks and weights of half h
    bool same_entries(int h, int T) {
        const size_t n = (size_t) T * kTopK;
        bool ok = true;
        for (int s = 1; s < kCards; ++s)
            ok = ok && get(rows[s][h].ids, n) == get(rows[0][h].ids, n) &&
                 get(rows[s][h].wts, n) == get(rows[0][h].wts, n);
        return ok;
    }
};

using Graphs = std::vector<cudaGraphExec_t>;

/// A window's layers in a graph a card: a layer's sum (the others' rows, with the first card's own or not) is the
/// next one's rows; the first card's after `before` and before `after`
Graphs capture(Rig& r, int T, bool own, const std::function<void()>& before = {},
               const std::function<void()>& after = {}) {
    Graphs gx(kCards);
    for (int s = 1; s < kCards; ++s) {
        const OnDevice on(r.devs[(size_t) s]);
        gx[(size_t) s] = graph_capture(r.st[(size_t) s], [&] {
            for (int l = 0; l < kLayers; ++l) {
                r.exchange.take(s, r.rows[s][0], T);
                r.copy(s, r.sum[s][0], r.rows[s][0].x, T);
                r.exchange.answer(s, r.sum[s][0], T);
            }
        });
    }
    const OnDevice on(r.devs[0]);
    gx[0] = graph_capture(r.st[0], [&] {
        if (before) before();
        for (int l = 0; l < kLayers; ++l) {
            r.exchange.post(r.rows[0][0], T);
            r.exchange.add(r.sum[0][0], own, T);
            r.copy(0, r.rows[0][0].x, r.sum[0][0], T);
        }
        if (after) after();
    });
    return gx;
}
void launch(const Rig& r, const Graphs& gx) {
    for (int s = kCards - 1; s >= 0; --s) {   // (the first card's last: it waits for the others')
        const OnDevice on(r.devs[(size_t) s]);
        LAMINA_CK(cudaGraphLaunch(gx[(size_t) s], r.st[(size_t) s]));
        (void) cudaStreamQuery(r.st[(size_t) s]);
    }
}
/// The rows after `layers` layers of fill(0, T, v)'s
std::vector<float> after_layers(int T, float v, bool own, int layers) {
    std::vector<float> want;
    for (size_t i = 0; i < (size_t) T * kIn; ++i) {
        float x = (float) (i % 4099) + v, sum = 1000.f;
        for (int l = 0; l < layers; ++l) x = sum = (own ? sum : 0.f) + (kCards - 1) * x;
        want.push_back(x);
    }
    return want;
}

// (every graph captured before any runs: on one GPU a kernel's load would wait for the ones that wait)
void windows(Rig& r, int T, bool own) {
    const Graphs gx = capture(r, T, own);
    bool ok = true;
    for (const float v : {1.f, 3.f}) {
        r.fill(0, T, v);
        launch(r, gx);
        r.sync();
        const std::vector<float> want = after_layers(T, v, own, kLayers);
        ok = ok && r.get(r.sum[0][0], want.size()) == want && r.same_entries(0, T);
    }
    check(ok, "a window of " + std::to_string(T) + (own ? " rows, the first card's sum with them" : " rows"));
}

/// Two cards with layers, each the other's peer: the first one's rows are the second one's
void staged_windows(Rig& a, Rig& b, StageHand& hand, int T) {
    const Graphs first = capture(a, T, false, {}, [&] { hand.post(a.rows[0][0].x, T); }),
                 second = capture(b, T, false, [&] { hand.take(b.rows[0][0].x, T); });
    bool ok = true;
    for (const float v : {1.f, 2.f}) {
        a.fill(0, T, v);
        launch(a, first);
        launch(b, second);
        a.sync();
        b.sync();
        const std::vector<float> want = after_layers(T, v, false, 2 * kLayers);
        ok = ok && b.get(b.sum[0][0], want.size()) == want;
    }
    check(ok, "a window of " + std::to_string(T) + " rows through two cards' layers");
}

/// Chunks queued one behind the other without a wait: each half's rows as the first card had them
void staged_chunks(Rig& a, Rig& b, StageHand& hand) {
    constexpr int kChunks = 4;
    const int T[] = {kHalfRows, kHalfRows - 41};
    const size_t n = (size_t) kHalfRows * kIn;
    std::vector<float> made(n * 2 * kChunks);
    for (size_t i = 0; i < made.size(); ++i) made[i] = (float) (i % 65521);
    float *from = nullptr, *to = nullptr;
    {
        const OnDevice on(a.devs[0]);
        from = dzero<float>(made.size());
        a.put(from, made);
    }
    {
        const OnDevice on(b.devs[0]);
        to = dzero<float>(made.size());
    }
    for (int c = 0; c < kChunks; ++c)
        for (int h = 0; h < 2; ++h) {
            const size_t at = (size_t) (2 * c + h) * n;
            float *const out = a.rows[0][h].x, *const in = b.rows[0][h].x;
            {
                const OnDevice on(a.devs[0]);
                hand.clear(h);
                a.copy(0, out, from + at, T[h]);
                hand.send(h, out, T[h]);
            }
            const OnDevice on(b.devs[0]);
            hand.receive(h, in, T[h]);
            b.copy(0, to + at, in, T[h]);
            hand.through(h, b.st[0]);
        }
    a.sync();
    b.sync();
    const std::vector<float> got = b.get(to, made.size());
    bool ok = hand.rows_out(0) && hand.rows_out(1);
    for (int i = 0; i < 2 * kChunks; ++i) {
        const auto at = (std::ptrdiff_t) ((size_t) i * n), end = at + (std::ptrdiff_t) T[i % 2] * kIn;
        ok = ok && std::equal(made.begin() + at, made.begin() + end, got.begin() + at);
    }
    check(ok, "chunks through two cards' layers, each half's rows its own");
}

/// Two halves of a chunk under way at once, their sums taken in turn
void halves(Rig& r) {
    const int T[] = {kHalfRows, kHalfRows - 41};
    for (int h = 0; h < 2; ++h) r.fill(h, T[h], (float) (h + 1));
    const OnDevice on(r.devs[0]);
    for (int h = 0; h < 2; ++h) {
        r.exchange.send(h, r.rows[0][h], T[h]);
        for (int s = 1; s < kCards; ++s) {
            const OnDevice there(r.devs[(size_t) s]);
            r.exchange.receive(s, h, r.rows[s][h], T[h]);
            r.copy(s, r.sum[s][h], r.rows[s][h].x, T[h]);
            r.exchange.reply(s, h, r.sum[s][h], T[h]);
        }
    }
    bool ok = true;
    for (int h = 0; h < 2; ++h) r.exchange.collect(h, r.sum[0][h], h == 0, T[h]);
    r.sync();
    for (int h = 0; h < 2; ++h) {
        const std::vector<float> got = r.get(r.sum[0][h], (size_t) T[h] * kIn);
        for (size_t i = 0; i < got.size(); ++i)
            ok = ok && got[i] == (h == 0 ? 1000.f : 0.f) + (kCards - 1) * ((float) (i % 4099) + (float) (h + 1));
        ok = ok && r.same_entries(h, T[h]);
    }
    check(ok, "a chunk's two halves at once");
}

/// Cards whose layers were never posted end once let go of
void let_go(Rig& r) {
    cudaGraphExec_t gx[kCards] = {};
    for (int s = 1; s < kCards; ++s) {
        const OnDevice on(r.devs[(size_t) s]);
        gx[s] = graph_capture(r.st[(size_t) s], [&] {
            for (int l = 0; l < kLayers; ++l) {
                r.exchange.take(s, r.rows[s][0], 1);
                r.exchange.answer(s, r.sum[s][0], 1);
            }
        });
    }
    for (int s = 1; s < kCards; ++s) {
        const OnDevice on(r.devs[(size_t) s]);
        LAMINA_CK(cudaGraphLaunch(gx[s], r.st[(size_t) s]));
    }
    const bool waiting = cudaStreamQuery(r.st[1]) == cudaErrorNotReady;
    r.exchange.open();
    r.sync();
    check(waiting, "cards waiting for a window that never comes, let go of");
}

int run() {
    Rig r;
    for (const int T : {1, 3, kWindow})
        for (const bool own : {false, true}) windows(r, T, own);
    halves(r);
    Rig second(1);
    StageHand hand;
    hand.start(r.devs[0], r.st[0], second.devs[0], second.st[0], kIn, kWindow, kHalfRows);
    for (const int T : {1, kWindow}) staged_windows(r, second, hand, T);
    staged_chunks(r, second, hand);
    let_go(r);
    return 0;
}

}   // namespace

int main() {
    int gpus = 0;
    if (cudaGetDeviceCount(&gpus) != cudaSuccess || gpus == 0) return 77;
    if (const int code = run_owned(run); code != 0) return code;
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
