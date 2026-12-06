// include/lamina/kernels/rope.hpp - NEOX partial RoPE's cos/sin tables, built on the host.
//
// Pairing is NEOX: (i, i + n_rot/2), NOT the adjacent pair (2i, 2i+1).  The rotation is PARTIAL - only the
// first n_rot of head_dim are touched, 64 of 256 in this artifact - and the tail passes through.
//
// The cos/sin table is built on the HOST in float64 (see src/kernels/cuda/rope.cu for why) and the kernels that
// read it are pure rotations over it.  The table depends on (n_rot, theta, position) and not on the token, so it is
// worth caching; `build_rope_table` fills positions [p0, max_pos) of `n_rot/2` pairs each, position p in row p - p0.
//
// ROPE SCALING RIDES IN THE TABLE: a kernel reading it (the table mode of mrope.hpp) cannot tell a scaled table from
// an unscaled one - with scaling on, the scaled angles (and YaRN's mscale magnitude correction, folded into the same
// values) simply ARE the table, so the config enters once, here, at build time (`rope_scaling.hpp`).
#pragma once

#include <cstdint>

#include "lamina/kernels/rope_scaling.hpp"

namespace lamina::kernels {

void build_rope_table(int n_rot, double theta, int max_pos, float* cos_tab, float* sin_tab, int p0 = 0);

/// The same table under the process's rope scaling (rope_scaling.hpp).  For `RopeScalingType::None`
/// this IS the five-argument builder above - the parity test holds the two to be bit-identical - and
/// for linear/YaRN the scaled angles (YaRN's mscale included) replace them.  The math is ggml's,
/// transcribed; see the header of `rope_scaling.hpp` for what arrives from where.
void build_rope_table(int n_rot, const RopeScaling& scaling, int max_pos, float* cos_tab, float* sin_tab, int p0 = 0);

}   // namespace lamina::kernels
