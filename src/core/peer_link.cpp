// src/core/peer_link.cpp - peer access between two GPUs where their copies measure faster with it.
#include "lamina/core/peer_link.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "lamina/platform/notice.hpp"

namespace lamina::core {
namespace {

using Clock = std::chrono::steady_clock;

constexpr PeerAccess kSettings[4] = {PeerAccess::none, PeerAccess::first, PeerAccess::second, PeerAccess::both};

// whether setting `s` gives the first card's context (side 0) or the second's (side 1) the other card's memory
bool gives(PeerAccess s, int side) {
    return s == PeerAccess::both || s == (side == 0 ? PeerAccess::first : PeerAccess::second);
}

// x's context to y's memory on or off (one already so is fine)
cudaError_t access(int x, int y, bool on) {
    cudaError_t e = cudaSetDevice(x);
    if (e != cudaSuccess) return e;
    e = on ? cudaDeviceEnablePeerAccess(y, 0) : cudaDeviceDisablePeerAccess(y);
    if (e == cudaErrorPeerAccessAlreadyEnabled || e == cudaErrorPeerAccessNotEnabled) {
        (void) cudaGetLastError();
        return cudaSuccess;
    }
    return e;
}

cudaError_t apply(int a, int b, PeerAccess s) {
    cudaError_t e = access(a, b, gives(s, 0));
    if (e == cudaSuccess) e = access(b, a, gives(s, 1));
    return e;
}

struct Dir {
    int from = 0, to = 0;
    const void* src = nullptr;
    void* dst = nullptr;
    cudaStream_t st = nullptr;   // the sender's
};

// seconds from the call to the copy's end, the best of `reps` (after one not counted); for large copies rounds of
// `reps` while a round still beats the best by 5%, as a link can report its full rate before it copies at it
double best_time(const Dir& d, size_t bytes, int reps, bool rounds, cudaError_t& err) {
    double best = 1e30;
    for (int round = 0; round < (rounds ? 8 : 1) && err == cudaSuccess; ++round) {
        double r_best = 1e30;
        for (int r = round == 0 ? -1 : 0; r < reps && err == cudaSuccess; ++r) {
            const auto t0 = Clock::now();
            err = cudaSetDevice(d.from);
            if (err == cudaSuccess) err = cudaMemcpyPeerAsync(d.dst, d.to, d.src, d.from, bytes, d.st);
            if (err == cudaSuccess) err = cudaStreamSynchronize(d.st);
            if (r >= 0) r_best = std::min(r_best, std::chrono::duration<double>(Clock::now() - t0).count());
        }
        const bool faster = r_best < best / 1.05;
        best = std::min(best, r_best);
        if (!faster) break;
    }
    return best;
}

std::string size_text(size_t bytes) {
    char b[32];
    if (bytes >= (1u << 20)) std::snprintf(b, sizeof b, "%.0f MiB", (double) bytes / (1 << 20));
    else std::snprintf(b, sizeof b, "%.0f KiB", (double) bytes / (1 << 10));
    return b;
}

}   // namespace

PeerLink peer_link(int a, void* buf_a, int b, void* buf_b, size_t small, size_t large, bool a_to_b, bool b_to_a,
                   const std::string& what) {
    PeerLink out;
    if (a == b || (!a_to_b && !b_to_a)) return out;
    if (const char* v = std::getenv("LAMINA_P2P"); v != nullptr && std::strcmp(v, "0") == 0) {
        out.why = "through host memory (LAMINA_P2P=0)";
        return out;
    }
    const std::string na = "GPU " + std::to_string(a), nb = "GPU " + std::to_string(b);
    int ab = 0, ba = 0;   // a's context can be given b's memory; b's a's
    if (cudaDeviceCanAccessPeer(&ab, a, b) != cudaSuccess) ab = 0;
    if (cudaDeviceCanAccessPeer(&ba, b, a) != cudaSuccess) ba = 0;
    (void) cudaGetLastError();
    if (!ab && !ba) {
        out.why = "through host memory (the cards have no peer access)";
        platform::notice(na + " and " + nb + " have no peer access (CUDA's cudaDeviceCanAccessPeer): " + what +
                         " go through host memory, a copy out and a copy in (NVLink gives cards peer access, and a "
                         "driver that offers it over PCIe: under Linux a P2P-enabled open kernel module, the IOMMU in "
                         "passthrough, for GeForce cards)");
        return out;
    }
    const auto t_start = Clock::now();
    int cur = 0;
    (void) cudaGetDevice(&cur);
    cudaError_t err = cudaSuccess;
    Dir dirs[2];
    dirs[0] = {a, b, buf_a, buf_b, nullptr};
    dirs[1] = {b, a, buf_b, buf_a, nullptr};
    const bool made[2] = {a_to_b, b_to_a};
    for (int k = 0; k < 2 && err == cudaSuccess; ++k)
        if (made[k]) {
            err = cudaSetDevice(dirs[k].from);
            if (err == cudaSuccess) err = cudaStreamCreateWithFlags(&dirs[k].st, cudaStreamNonBlocking);
        }
    // the links woken first: an idle card's link runs at PCIe 1.0 or 2.0 rates until a fraction of a second of copies
    // raises its P-state (probe_gpus)
    if (err == cudaSuccess) err = apply(a, b, PeerAccess::none);
    const auto w0 = Clock::now();
    while (err == cudaSuccess && std::chrono::duration<double>(Clock::now() - w0).count() < 0.4)
        for (int k = 0; k < 2 && err == cudaSuccess; ++k)
            if (made[k]) (void) best_time(dirs[k], large, 0, false, err);
    // [setting][direction][small, large]
    double t[4][2][2] = {};
    const bool offered[4] = {true, ab != 0, ba != 0, ab != 0 && ba != 0};
    for (int s = 0; s < 4 && err == cudaSuccess; ++s) {
        if (!offered[s]) continue;
        err = apply(a, b, kSettings[s]);
        for (int k = 0; k < 2 && err == cudaSuccess; ++k)
            if (made[k]) {
                t[s][k][0] = best_time(dirs[k], small, 20, false, err);
                t[s][k][1] = best_time(dirs[k], large, 3, true, err);
            }
    }
    int best_tried = 0;
    const int pick = err == cudaSuccess ? peer_pick(t, offered, made, &best_tried) : 0;
    const cudaError_t set = apply(a, b, kSettings[pick]);
    for (Dir& d : dirs)
        if (d.st != nullptr) {
            (void) cudaSetDevice(d.from);
            (void) cudaStreamDestroy(d.st);
        }
    (void) cudaSetDevice(cur);
    if (err != cudaSuccess || set != cudaSuccess) {
        out.why = std::string("through host memory (peer access failed: ") +
                  cudaGetErrorString(err != cudaSuccess ? err : set) + ")";
        (void) apply(a, b, PeerAccess::none);
        (void) cudaSetDevice(cur);
        (void) cudaGetLastError();
        return out;
    }
    out.access = kSettings[pick];
    // each direction made: the setting's times against the driver's staging (none kept: the best tried)
    const int shown = pick != 0 ? pick : best_tried;
    std::string times;
    for (int k = 0; k < 2; ++k) {
        if (!made[k] || shown == 0) continue;
        char line[200];
        std::snprintf(line, sizeof line, "%s%s > %s %s %.1f us against %.1f, %s %.2f GB/s against %.2f",
                      times.empty() ? "" : "; ", k == 0 ? na.c_str() : nb.c_str(), k == 0 ? nb.c_str() : na.c_str(),
                      size_text(small).c_str(), t[shown][k][0] * 1e6, t[0][k][0] * 1e6, size_text(large).c_str(),
                      (double) large / t[shown][k][1] / 1e9, (double) large / t[0][k][1] / 1e9);
        times += line;
    }
    char took[48];
    std::snprintf(took, sizeof took, " (timed in %.2f s)",
                  std::chrono::duration<double>(Clock::now() - t_start).count());
    if (pick == 3) out.why = "peer copies, each made by its sender (both contexts given the other's memory): " + times;
    else if (pick != 0)
        out.why = "peer copies, all made by " + (pick == 1 ? na : nb) + " (its context given " + (pick == 1 ? nb : na) +
                  "'s memory): " + times;
    else out.why = "through host memory (peer copies no faster: " + times + ")";
    out.why += took;
    return out;
}

}   // namespace lamina::core
