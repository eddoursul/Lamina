// NemoChonk's gated DeltaProduct against FP64: the convolution with its norms over a window's rows and a chunk's, the
// recurrence a token at a time (k_gdp_scan) and over a prompt chunk (k_gdp_chunk) from a state in use, chunks that end
// inside a group of tokens among them, their outputs and the state after them.
#include "../../src/nemochonk/nemochonk_gdp.cuh"
#include "lamina/nemochonk/geometry.hpp"
#include "parity.hpp"

#include <algorithm>
#include <random>

namespace {

constexpr int kHeads = 3, kState = nck::kSsmState, kV = nck::kSsmV, kSteps = nck::kSteps;
constexpr int kQ = kHeads * kState, kK = kSteps * kQ, kVals = kSteps * kHeads * kV, kChannels = kQ + kK + kVals;
constexpr float kDecayMin = -8.f;

std::vector<float> normal(size_t n, float mean, float deviation, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(mean, deviation);
    std::vector<float> v(n);
    std::generate(v.begin(), v.end(), [&] { return nd(rng); });
    return v;
}

template <int R> bool convolution(int T) {
    constexpr double kTolerance = 1e-6;
    constexpr int kTail = nck::kConvTail, kTaps = nck::kConvTaps;
    const std::vector<float> q = normal((size_t) T * kQ, 0, 1, 1), k = normal((size_t) T * kK, 0, 1, 2),
                             v = normal((size_t) T * kVals, 0, 1, 3),
                             taps = normal((size_t) kChannels * kTaps, 0, 1, 4),
                             state = normal((size_t) kTail * kChannels, 0, 1, 5);
    DevBuf<float> d_q(q), d_k(k), d_v(v), d_taps(taps), d_state(state), y((size_t) T * kChannels);
    nck::k_gdp_conv<R><<<dim3(nck::blocks(kChannels, kState), nck::blocks(T, R)), kState>>>(
        {d_q.p, d_k.p, d_v.p, kQ, kK, kVals}, d_taps.p, d_state.p, y.p, lamina::nemochonk::kL2Eps, T);
    check(cudaGetLastError(), "k_gdp_conv");
    const auto at = [&](int t, int c) {
        if (t < 0) return (double) state[(size_t) (kTail + t) * kChannels + c];
        if (c < kQ) return (double) q[(size_t) t * kQ + c];
        return (double) (c < kQ + kK ? k[(size_t) t * kK + c - kQ] : v[(size_t) t * kVals + c - kQ - kK]);
    };
    std::vector<double> want((size_t) T * kChannels);
    for (int t = 0; t < T; ++t) {
        double* row = want.data() + (size_t) t * kChannels;
        for (int c = 0; c < kChannels; ++c) {
            double s = 0;
            for (int j = 0; j < kTaps; ++j) s += at(t - kTail + j, c) * taps[(size_t) c * kTaps + j];
            row[c] = s / (1 + std::exp(-s));
        }
        for (int c = 0; c < kQ + kK; c += kState) {
            double ss = 0;
            for (int d = 0; d < kState; ++d) ss += row[c + d] * row[c + d];
            const double scale = 1 / std::sqrt(ss + (double) lamina::nemochonk::kL2Eps);
            for (int d = 0; d < kState; ++d) row[c + d] *= scale;
        }
    }
    const double e = rel_l1(want, y.get());
    if (e <= kTolerance) return true;
    std::fprintf(stderr, "convolution, %d rows, %d a block: %.2e from FP64\n", T, R, e);
    return false;
}

/// A chunk's inputs: unit q and k near a few directions, as a text's are, heads of short and long memories
struct Inputs {
    std::vector<float> mixed, alpha, beta, dt_b, a, state;
    explicit Inputs(int T)
        : mixed(normal((size_t) T * kChannels, 0, 1, 11)), alpha(normal((size_t) T * kHeads, 0, 1, 12)),
          beta(normal((size_t) T * kSteps * kHeads, 0, 1.5f, 13)), dt_b{-3.f, 0.f, 25.f}, a{-0.05f, -0.4f, -0.5f},
          state(normal((size_t) kHeads * kState * kV, 0, 0.5f, 14)) {
        constexpr int kThemes = 8;
        const std::vector<float> themes = normal((size_t) kThemes * kState, 0, 1.5f, 15);
        std::mt19937 rng(16);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < kQ + kK; c += kState) {
                float* x = mixed.data() + (size_t) t * kChannels + c;
                const float* theme = themes.data() + (size_t) (rng() % kThemes) * kState;
                double ss = 0;
                for (int d = 0; d < kState; ++d) {
                    x[d] += theme[d];
                    ss += (double) x[d] * x[d];
                }
                for (int d = 0; d < kState; ++d) x[d] /= (float) std::sqrt(ss);
            }
    }
};

/// The recurrence over the T tokens in FP64: the outputs, and `state` after them
std::vector<double> recurrence(const Inputs& in, int T, std::vector<double>& state) {
    std::vector<double> out((size_t) T * kHeads * kV);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < kHeads; ++h) {
            const float* row = in.mixed.data() + (size_t) t * kChannels;
            double* S = state.data() + (size_t) h * kState * kV;
            const double x = (double) in.alpha[(size_t) t * kHeads + h] + in.dt_b[h];
            const double g = std::exp(std::clamp(std::log1p(std::exp(x)) * in.a[h], (double) kDecayMin, 0.));
            for (int c = 0; c < kState * kV; ++c) S[c] *= g;
            for (int st = 0; st < kSteps; ++st) {
                const float* k = row + kQ + (st * kHeads + h) * kState;
                const float* v = row + kQ + kK + (st * kHeads + h) * kV;
                const double b = 1 / (1 + std::exp(-(double) in.beta[((size_t) t * kSteps + st) * kHeads + h]));
                for (int c = 0; c < kV; ++c) {
                    double kv = 0;
                    for (int d = 0; d < kState; ++d) kv += S[d * kV + c] * k[d];
                    const double delta = (v[c] - kv) * b;
                    for (int d = 0; d < kState; ++d) S[d * kV + c] += k[d] * delta;
                }
            }
            for (int c = 0; c < kV; ++c) {
                double o = 0;
                for (int d = 0; d < kState; ++d) o += S[d * kV + c] * row[h * kState + d];
                out[((size_t) t * kHeads + h) * kV + c] = o / std::sqrt((double) kState);
            }
        }
    return out;
}

bool scans(int T) {
    constexpr double kTokenTolerance = 3e-6, kChunkTolerance = 1e-3;   // (the chunk's products take halves)
    const Inputs in(T);
    std::vector<double> state(in.state.begin(), in.state.end());
    const std::vector<double> want = recurrence(in, T, state);
    DevBuf<float> mixed(in.mixed), alpha(in.alpha), beta(in.beta), dt_b(in.dt_b), a(in.a), S(in.state), o(want.size());
    const nck::GdpGates gates{alpha.p, beta.p, dt_b.p, a.p, kDecayMin};
    const auto near_enough = [&](const char* what, double tolerance) {
        check(cudaGetLastError(), what);
        const double eo = rel_l1(want, o.get()), es = rel_l1(state, S.get());
        if (eo <= tolerance && es <= tolerance) return true;
        std::fprintf(stderr, "%s, %d tokens: outputs %.2e and state %.2e from FP64\n", what, T, eo, es);
        return false;
    };
    nck::k_gdp_scan<<<dim3(kHeads, kV / nck::kGdpCols), nck::kGdpScanThreads>>>(S.p, mixed.p, kChannels, gates, kHeads,
                                                                                o.p, T, true);
    if (!near_enough("k_gdp_scan", kTokenTolerance)) return false;
    S.put(in.state);
    nck::k_gdp_chunk<<<dim3(kHeads, kV / nck::kGcCols), nck::kGcThreads, sizeof(nck::GcSmem)>>>(S.p, mixed.p, kChannels,
                                                                                                gates, kHeads, o.p, T);
    return near_enough("k_gdp_chunk", kChunkTolerance);
}

}   // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    check(
        cudaFuncSetAttribute(nck::k_gdp_chunk, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(nck::GcSmem)),
        "k_gdp_chunk's shared memory");
    for (int T : {1, 2, 5, 8})
        if (!convolution<1>(T)) return 1;
    for (int T : {1, 9, 16, 100})
        if (!convolution<nck::kConvRows>(T)) return 1;
    for (int T : {1, 7, 8, 9, 16, 23, 24, 100, 1024})
        if (!scans(T)) return 1;
    return 0;
}
