// src/hy4/hy4_types.hpp - the constants of Hy4-flash's kernels that the path's host code reads too (hy4_kernels.cuh
// includes it): the row kernels' threads, the latent attention's chunk, a cached latent row's widths.  No CUDA in it.
#pragma once

#include "lamina/hy4/kernel_sizes.hpp"

namespace hy4k {
namespace sizes = lamina::hy4::sizes;

constexpr int kThreads = 256;
constexpr int kRowWarps = kThreads / 32;   // the warp-a-row kernels' warps a block
constexpr int kAttnChunk = 32;             // cells a block of the latent attention takes (a warp's lanes)
constexpr int kLatent = sizes::kLatent;
constexpr int kRot = sizes::kRot;        // a head's rotated values (n_rot)
constexpr int kKvRow = kLatent + kRot;   // halves of a cached latent row: the kernels' fixed width
constexpr int kKvRowPad = kKvRow + 2;    // in shared memory: 289 words, so lane c's word d / 2 is bank-conflict free
constexpr int kHead = sizes::kHead;      // a query head's values before absorption (k_head: its nope, then kRot)
/// A cached latent row in q8_0 (--kv q8_0): its 576 values in int8, then its eighteen 32-value blocks' scales in FP16
/// (llama.cpp's q8_0 rounding: d = amax / 127, q = round(x / d)), padded to whole 16-byte pieces: 624 bytes against
/// FP16's 1,152.  The attention widens a row into the halves it reads (d * q rounded to FP16).
constexpr int kKvQ8Row = 624;
static_assert(kKvRow + kKvRow / 32 * 2 <= kKvQ8Row && kKvQ8Row % 16 == 0, "the q8_0 row's bytes");

}   // namespace hy4k
