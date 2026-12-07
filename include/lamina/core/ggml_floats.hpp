// include/lamina/core/ggml_floats.hpp - a tensor's values as floats: F32, F16 and BF16 exactly, a quantized type
// through ggml's dequantizer (llama.cpp's reading of it) where ggml's blocks are this engine's (block_geometry).  What
// reads a tensor that way asks here: the pack's float forms, the draft layer's tensors, Inkling 2's floats, and the
// file checks of them.
#pragma once

#include <cstddef>
#include <cstdint>

namespace lamina::core {

/// Whether read_floats reads `type`.
bool floats_readable(uint32_t type);

/// `n` values (whole blocks) of a `type` tensor at `src` as floats into `out`; false for a type floats_readable
/// refuses.
bool read_floats(uint32_t type, const uint8_t* src, size_t n, float* out);

}   // namespace lamina::core
