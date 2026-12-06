// include/lamina/kernels/rope.hpp - NEOX partial RoPE, host-callable.
//
// Pairing is NEOX: (i, i + n_rot/2), NOT the adjacent pair (2i, 2i+1).  The rotation is PARTIAL - only the
// first n_rot of head_dim are touched, 64 of 256 in this artifact - and the tail passes through.
//
// The cos/sin table is built on the HOST in float64 (see src/kernels/cuda/rope.cu for why) and the kernels that
// read it are pure rotations over it.  The table depends on (n_rot, theta, position) and not on the token, so it is
// worth caching; `build_rope_table` fills positions [p0, max_pos) of `n_rot/2` pairs each, position p in row p - p0.
//
// ROPE SCALING RIDES IN THE TABLE, NOT IN THE KERNEL.  The kernels below read cos/sin values and
// cannot tell a scaled table from an unscaled one - with scaling on, the scaled angles (and YaRN's
// mscale magnitude correction, folded into the same values) simply ARE the table.  That is why
// the indexer's pooling kernel takes no scaling argument: the config enters once, here, at build time
// (`rope_scaling.hpp`).
#pragma once

#include <cstdint>

#include "lamina/kernels/rope_scaling.hpp"

#if defined(__CUDACC__)
#define LAMINA_ROPE_HD __host__ __device__
#else
#define LAMINA_ROPE_HD
#endif

namespace lamina::kernels {

/// ONE NEOX PAIR: `(a, b) -> (a*c - b*s, a*s + b*c)`.
///
/// This exists so the pairing and the sign convention live in ONE place.  `indexer_key_append`'s pooling kernel
/// rotates the single pooled row it has just written with it, and a test's host reference calls it too - a
/// mismatched rotation produces a well-formed key pointing the wrong way, which the indexer's scores downstream
/// do not reveal.
///
/// It is `__host__ __device__` (the `f16_bits.hpp` pattern) rather than device-only so a host-side reference in
/// a test can call THE SAME function instead of transcribing it.  A transcription is exactly how the pairing
/// convention gets written down wrong.
///
/// In-place is safe: the caller writes both outputs from the two inputs it read, and under NEOX no two pairs
/// share an element (`i` pairs with `i + n_rot/2`, so the halves are disjoint).
LAMINA_ROPE_HD inline void rope_neox_pair(float a, float b, float c, float s, float& oa, float& ob) {
    oa = a * c - b * s;
    ob = a * s + b * c;
}

void build_rope_table(int n_rot, double theta, int max_pos, float* cos_tab, float* sin_tab, int p0 = 0);

/// The same table under the process's rope scaling (rope_scaling.hpp).  For `RopeScalingType::None`
/// this IS the five-argument builder above - the parity test holds the two to be bit-identical - and
/// for linear/YaRN the scaled angles (YaRN's mscale included) replace them.  The math is ggml's,
/// transcribed; see the header of `rope_scaling.hpp` for what arrives from where.
void build_rope_table(int n_rot, const RopeScaling& scaling, int max_pos, float* cos_tab, float* sin_tab, int p0 = 0);

}   // namespace lamina::kernels
