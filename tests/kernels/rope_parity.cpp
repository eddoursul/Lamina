// tests/kernels/rope_parity.cpp - the parity test for NEOX partial RoPE: the cos/sin table and native_rope_apply.
//
// FIVE CHECKS, deliberately separated so each can be tight:
//
//   1. THE TABLE against the float64 reference - `theta ** (-2i/n_rot)`, `pos * inv`, `cos`/`sin`, all in
//      double.  Compared as float32 after the cast, so a mismatch here is a real arithmetic difference and not a
//      formatting one; the unscaled config's builder bit for bit the base's.
//   2. THE ROTATION FROM THE TABLE (LAMINA_ROPE_TABLE=1, the table registered for the scaling) against a host NEOX
//      rotation, using the SAME table the kernel reads.  Both sides then perform the same float32 operations, so
//      only a contraction into an FMA can tell them apart - and a table that matches the reference means the
//      composition matches too.
//   3. THE ROTATION WITHOUT IT (a base the table was not built for: the kernel's own angles, pos * powf(...)
//      through the fast cosf/sinf, the default) against the float64 rotation.
//   4. THE PAIRING, structurally: under NEOX a dim-0 input moves dim half and not dim 1.
//   5. THE TABLE'S END: unset (rope_table_unset, its owner's end before it is freed), no device serves it.
//
// A single end-to-end comparison would have had to carry one loose tolerance for all of them, and the interesting
// failure - the NEOX pairing being wrong - is a PERMUTATION that a loose tolerance over all 256 dims would
// happily accept.
#include "lamina/kernels/mrope.hpp"
#include "lamina/kernels/native_rope.hpp"
#include "lamina/kernels/rope.hpp"
#include "parity.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kNRot = 64;   // the artifact's rope.dimension_count, the one native_rope_apply rotates
constexpr int kHeadDim = 256;
constexpr int kRows = 24 * 8;   // 24 heads over 8 positions, so several positions exercise the table
constexpr int kMaxPos = 32;
constexpr int kHalf = kNRot / 2;
constexpr double kTableTol = 1e-6;   // an FMA's last bit against the row's magnitude
constexpr double kPlainTol = 1e-5;   // the fast cosf/sinf of angles up to 31 rad (measured: 2.9e-6)

// The row's input magnitude, not the element's own value: a*c - b*s cancels, so an element whose result is near zero
// reports a large relative error for a 1-ULP absolute one.  Every output is a combination of two inputs with
// |cos|,|sin| <= 1, so the largest input in the row is the computation's scale.
std::vector<double> row_scales(const std::vector<float>& x) {
    std::vector<double> s((size_t) kRows, 0.0);
    for (int r = 0; r < kRows; ++r) {
        double m = 0;
        for (int d = 0; d < kHeadDim; ++d) m = std::max(m, (double) std::fabs(x[(size_t) r * kHeadDim + d]));
        s[(size_t) r] = m > 1e-30 ? m : 1e-30;
    }
    return s;
}

// worst |ref - got| over the row's scale; `over`: the elements past `tol`
double worst_rel(const std::vector<double>& ref, const std::vector<float>& got, const std::vector<double>& scale,
                 double tol, long long& over) {
    double worst = 0.0;
    over = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double rel = std::fabs(ref[i] - (double) got[i]) / scale[i / (size_t) kHeadDim];
        if (!(rel <= worst)) worst = rel;
        if (!(rel <= tol)) ++over;
    }
    return worst;
}

void allow_table() {   // read once, at the first launch: set before any
#if defined(_WIN32)
    _putenv_s("LAMINA_ROPE_TABLE", "1");
#else
    setenv("LAMINA_ROPE_TABLE", "1", 1);
#endif
}

}   // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else {
            std::fprintf(stderr, "usage: rope_parity [--selftest]\n");
            return 2;
        }
    }
    allow_table();
    lamina::kernels::RopeScaling sc;   // unscaled, rope.freq_base 1e7: the table's
    sc.freq_base = 1.0e7;
    lamina::kernels::RopeScaling plain = sc;   // a base no table was built for: the kernel's own angles
    plain.freq_base = 5.0e6;
    int bad = 0;

    // ---- 1. the table against the float64 reference
    std::vector<float> hcos((size_t) kMaxPos * kHalf), hsin((size_t) kMaxPos * kHalf);
    lamina::kernels::build_rope_table(kNRot, sc, kMaxPos, hcos.data(), hsin.data());
    long long table_bad = 0;
    double table_worst = 0.0;
    for (int p = 0; p < kMaxPos; ++p) {
        for (int i = 0; i < kHalf; ++i) {
            const double inv = std::pow(sc.freq_base, -2.0 * (double) i / (double) kNRot);
            const double ang = (double) p * inv;
            const float rc = (float) std::cos(ang), rs = (float) std::sin(ang);
            if (std::memcmp(&rc, &hcos[(size_t) p * kHalf + i], 4) != 0) ++table_bad;
            if (std::memcmp(&rs, &hsin[(size_t) p * kHalf + i], 4) != 0) ++table_bad;
            table_worst = std::max(table_worst, std::fabs((double) rc - (double) hcos[(size_t) p * kHalf + i]));
        }
    }
    std::printf("  rope table vs float64 reference   %s (%lld of %d entries differ, worst %.1e)\n",
                table_bad ? "*** WRONG ***" : "bit-exact", table_bad, kMaxPos * kHalf * 2, table_worst);
    bad += (int) table_bad;
    {
        std::vector<float> bcos(hcos.size()), bsin(hsin.size());
        lamina::kernels::build_rope_table(kNRot, sc.freq_base, kMaxPos, bcos.data(), bsin.data());
        const bool same = std::memcmp(bcos.data(), hcos.data(), hcos.size() * 4) == 0 &&
                          std::memcmp(bsin.data(), hsin.data(), hsin.size() * 4) == 0;
        std::printf("  unscaled config's table           %s\n", same ? "the base's, bit for bit" : "*** DIFFERS ***");
        bad += same ? 0 : 1;
    }

    std::mt19937 rng(11);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> x((size_t) kRows * kHeadDim);
    for (auto& v : x) v = gauss(rng);
    std::vector<int> pos((size_t) kRows);
    for (int r = 0; r < kRows; ++r) pos[(size_t) r] = r % kMaxPos;
    const std::vector<double> scale = row_scales(x);

    float *d_x = nullptr, *d_out = nullptr, *d_cos = nullptr, *d_sin = nullptr;
    int* d_pos = nullptr;
    cudaStream_t st = nullptr;
    check(cudaStreamCreate(&st), "stream");
    check(cudaMalloc(&d_x, x.size() * sizeof(float)), "malloc x");
    check(cudaMalloc(&d_out, x.size() * sizeof(float)), "malloc out");
    check(cudaMalloc(&d_cos, hcos.size() * sizeof(float)), "malloc cos");
    check(cudaMalloc(&d_sin, hsin.size() * sizeof(float)), "malloc sin");
    check(cudaMalloc(&d_pos, pos.size() * sizeof(int)), "malloc pos");
    check(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy x");
    check(cudaMemcpy(d_cos, hcos.data(), hcos.size() * sizeof(float), cudaMemcpyHostToDevice), "copy cos");
    check(cudaMemcpy(d_sin, hsin.data(), hsin.size() * sizeof(float), cudaMemcpyHostToDevice), "copy sin");
    check(cudaMemcpy(d_pos, pos.data(), pos.size() * sizeof(int), cudaMemcpyHostToDevice), "copy pos");
    lamina::kernels::rope_table_set(d_cos, d_sin, kMaxPos, sc);
    auto rotate = [&](const lamina::kernels::RopeScaling& s, std::vector<float>& got) {
        lamina::kernels::native_rope_apply(d_x, d_out, kRows, kHeadDim, kNRot, s, d_pos, st);
        check(cudaStreamSynchronize(st), "rotation");
        got.resize(x.size());
        check(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "back");
    };

    // ---- 2. the rotation from the table, against the same spec in float32 with the SAME table
    {
        std::vector<double> ref(x.size());
        for (int r = 0; r < kRows; ++r) {
            const float* xr = &x[(size_t) r * kHeadDim];
            double* orow = &ref[(size_t) r * kHeadDim];
            for (int d = 0; d < kHeadDim; ++d) orow[d] = xr[d];   // the tail passes through
            for (int i = 0; i < kHalf; ++i) {
                const float c = hcos[(size_t) pos[(size_t) r] * kHalf + i];
                const float s = hsin[(size_t) pos[(size_t) r] * kHalf + i];
                const float a = xr[i], b = xr[kHalf + i];   // the NEOX pair (i, i + n_rot/2)
                const float oa = a * c - b * s, ob = a * s + b * c;
                orow[i] = oa;
                orow[kHalf + i] = ob;
            }
        }
        const bool table = lamina::kernels::rope_table_for(sc).cos != nullptr;   // the kernel reads the table
        std::vector<float> got;
        rotate(sc, got);
        long long over = 0;
        const double worst = worst_rel(ref, got, scale, kTableTol, over);
        std::printf("  rotation from the table           %s (%lld of %zu over %.0e, worst rel %.3e)\n",
                    !table ? "*** NO TABLE ***"
                    : over ? "*** WRONG ***"
                           : "agrees",
                    over, ref.size(), kTableTol, worst);
        bad += (int) over + (table ? 0 : 1);
    }

    // ---- 3. the rotation from the kernel's own angles, against the float64 rotation
    {
        std::vector<double> ref(x.size());
        for (int r = 0; r < kRows; ++r) {
            const float* xr = &x[(size_t) r * kHeadDim];
            double* orow = &ref[(size_t) r * kHeadDim];
            for (int d = 0; d < kHeadDim; ++d) orow[d] = xr[d];
            for (int i = 0; i < kHalf; ++i) {
                const double ang = (double) pos[(size_t) r] * std::pow(plain.freq_base, -2.0 * i / (double) kNRot);
                const double c = std::cos(ang), s = std::sin(ang), a = xr[i], b = xr[kHalf + i];
                orow[i] = a * c - b * s;
                orow[kHalf + i] = a * s + b * c;
            }
        }
        const bool own = lamina::kernels::rope_table_for(plain).cos == nullptr;   // no table: its own angles
        std::vector<float> got;
        rotate(plain, got);
        long long over = 0;
        const double worst = worst_rel(ref, got, scale, kPlainTol, over);
        std::printf("  rotation from its own angles      %s (%lld of %zu over %.0e, worst rel %.3e)\n",
                    !own   ? "*** NOT ITS OWN ***"
                    : over ? "*** WRONG ***"
                           : "agrees",
                    over, ref.size(), kPlainTol, worst);
        bad += (int) over + (own ? 0 : 1);
    }

    // ---- 4. THE PAIRING, asserted structurally rather than as a tolerance.  NEOX pairs (i, i+half); the
    // adjacent-pair convention would pair (2i, 2i+1).  Feed an input that is 1 at dim 0 and 0 elsewhere, and
    // check WHICH dims move: under NEOX only dims 0 and half may change, under the adjacent convention only
    // dims 0 and 1 may.  A tolerance over all 256 dims cannot tell the two apart.
    {
        std::vector<float> e((size_t) kHeadDim, 0.0f);
        e[0] = 1.0f;
        std::vector<float> o((size_t) kHeadDim, 0.0f);
        check(cudaMemcpy(d_x, e.data(), e.size() * sizeof(float), cudaMemcpyHostToDevice), "copy e");
        // position 7, NOT position 0: at pos 0 sin is exactly 0, so dim half legitimately does not move and
        // the check would report the correct kernel as wrong.
        int p7 = 7;
        check(cudaMemcpy(d_pos, &p7, sizeof(int), cudaMemcpyHostToDevice), "copy p7");
        lamina::kernels::native_rope_apply(d_x, d_out, 1, kHeadDim, kNRot, sc, d_pos, st);
        check(cudaStreamSynchronize(st), "pairing");
        check(cudaMemcpy(o.data(), d_out, o.size() * sizeof(float), cudaMemcpyDeviceToHost), "back e");
        const bool adjacent_moved = (o[1] != 0.0f);
        const bool neox_moved = (o[kHalf] != 0.0f);
        std::printf("  pairing: dim 0 set -> NEOX moves dim %d (o[half]=%.6f), adjacent would move dim 1 "
                    "(o[1]=%.6f)   %s\n",
                    kHalf, (double) o[kHalf], (double) o[1],
                    (neox_moved && !adjacent_moved) ? "NEOX confirmed" : "*** WRONG CONVENTION ***");
        if (!(neox_moved && !adjacent_moved)) ++bad;
    }

    // ---- 5. the table's end
    {
        lamina::kernels::rope_table_unset(d_cos);
        const bool gone = lamina::kernels::rope_table_for(sc).cos == nullptr;
        std::printf("  the table unset                   %s\n", gone ? "none served" : "*** STILL SERVED ***");
        bad += gone ? 0 : 1;
    }

    for (void* p : {(void*) d_x, (void*) d_out, (void*) d_cos, (void*) d_sin, (void*) d_pos}) cudaFree(p);
    cudaStreamDestroy(st);
    std::printf("\nrope: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("rope_parity OK\n");
    return 0;
}
