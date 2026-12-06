// src/kernels/cuda/rope.cu - NEOX partial RoPE.
//
// The semantics (rope_parity checks the table against a float64 host reference, and the rotations that read it):
//
//     inv[i] = theta ** (-2i / n_rot)          i in [0, n_rot/2)
//     ang    = pos * inv
//     cos, sin = cos(ang), sin(ang)
//     out[:half]     = a*cos - b*sin            a = x[:half], b = x[half:n_rot]
//     out[half:n_rot] = a*sin + b*cos
//
// THE PAIRING IS NEOX - (i, i + n_rot/2), NOT the adjacent pair (2i, 2i+1).  `ggml.h` writes NEOX
// n_dims=8 as [ccccssss]; the adjacent-pair ("NORMAL") ordering is the other common convention and choosing
// wrongly rotates the wrong dimensions together, which produces correctly-shaped output with scrambled
// content.  It is also PARTIAL: only the first n_rot of head_dim are touched, here 64 of 256.
//
// WHY THE TABLE IS BUILT ON THE HOST.  The reference computes the frequencies in FLOAT64 (`theta ** (...)`
// on a float64 arange, cos/sin in float64).  Reproducing that on device means double-precision pow and cos,
// which are slow on a consumer GPU and - more to the point - not guaranteed to agree with the host's libm.
// Building the table once on the host and passing it in makes the TABLE exactly the reference's values and
// leaves the kernel a pure rotation, so each half can be checked tightly instead of both halves sharing one
// loose tolerance.  The engine wants a cached table anyway: it is per (n_rot, theta, position), not per token.
//
// THE SCALED TABLE IS THE SAME IDEA WITH MORE MATH IN THE HOST LOOP.  Linear rescales the angle by
// `freq_scale`; YaRN blends extrapolation and interpolation along the pairs (ggml's `rope_yarn`) and folds
// the mscale magnitude correction into the same cos/sin values.  All of it float64, in the reference's order.
#include "lamina/kernels/rope.hpp"

#include <cmath>
#include <vector>

namespace lamina::kernels {

namespace {
// The process's rope config (rope_scaling.hpp).  One writer - the engine's startup thread, before
// session_init builds any table or captures any graph - and readers after it.
RopeScaling g_rope_scaling;
}   // namespace

void rope_scaling_set(const RopeScaling& scaling) { g_rope_scaling = scaling; }
const RopeScaling& rope_scaling() { return g_rope_scaling; }

void build_rope_table(int n_rot, double theta, int max_pos, float* cos_tab, float* sin_tab, int p0) {
    const int half = n_rot / 2;
    // float64 throughout, in the reference's order: inv, then ang, then cos/sin (inv once a pair: the elastic tables
    // build a chunk as it is mapped, on a request's way)
    std::vector<double> inv((size_t) half);
    for (int i = 0; i < half; ++i) inv[(size_t) i] = std::pow(theta, -2.0 * (double) i / (double) n_rot);
    for (int p = p0; p < max_pos; ++p) {
        for (int i = 0; i < half; ++i) {
            const double ang = (double) p * inv[(size_t) i];
            cos_tab[(size_t) (p - p0) * half + i] = (float) std::cos(ang);
            sin_tab[(size_t) (p - p0) * half + i] = (float) std::sin(ang);
        }
    }
}

void build_rope_table(int n_rot, const RopeScaling& sc, int max_pos, float* cos_tab, float* sin_tab, int p0) {
    if (sc.type == RopeScalingType::None) {
        build_rope_table(n_rot, sc.freq_base, max_pos, cos_tab, sin_tab, p0);   // the original table
        return;
    }
    const int half = n_rot / 2;
    const double fs = sc.freq_scale();
    const double ms = sc.mscale();
    double cd[2];
    sc.corr_dims(n_rot, cd);
    const bool correct = sc.ext_factor != 0;   // ggml: the correction rides on ext_factor, not the type
    std::vector<double> inv((size_t) half), ramp((size_t) half);
    for (int i = 0; i < half; ++i) {
        inv[(size_t) i] = std::pow(sc.freq_base, -2.0 * (double) i / (double) n_rot);
        ramp[(size_t) i] = (double) rope_yarn_ramp((float) cd[0], (float) cd[1], i) * sc.ext_factor;
    }
    for (int p = p0; p < max_pos; ++p) {
        for (int i = 0; i < half; ++i) {
            const double extrap = (double) p * inv[(size_t) i];   // the trained angle, ggml's theta_extrap
            const double interp = fs * extrap;                    // ggml's theta_interp
            double ang = interp;
            if (correct) ang = interp * (1.0 - ramp[(size_t) i]) + extrap * ramp[(size_t) i];
            cos_tab[(size_t) (p - p0) * half + i] = (float) (std::cos(ang) * ms);
            sin_tab[(size_t) (p - p0) * half + i] = (float) (std::sin(ang) * ms);
        }
    }
}

}   // namespace lamina::kernels
