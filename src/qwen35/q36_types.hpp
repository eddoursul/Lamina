// src/qwen35/q36_types.hpp - the constants of the qwen35 path's kernels that its host code reads too (q36_lora.cuh
// and q36_engine.hpp include it): the row kernels' threads, the attention's split-K chunk, the prompt conv's tile, a
// K/V cell's row in q8_0, the argmax's blocks, the LoRA kernels' ranks and input chunk.  No CUDA in it.
#pragma once

#include "lamina/core/lora_limits.hpp"

namespace lamina::qwen35 {

constexpr int kThreads = 256;
constexpr int kChunkCells = 256;   // attention split-K chunk
constexpr int kConvTile = 16;      // tokens per block of the prompt conv (k_conv_seq tile mode)
/// K and V in q8_0 (--kv q8_0): a KV head's cell is a row of its 256 values in int8, then its eight 32-value blocks'
/// scales in FP16 (llama.cpp's q8_0 rounding: d = amax / 127, q = round(x / d)), 272 bytes against FP16's 512.
constexpr int kKvQ8Row = 256 + 8 * 2;
constexpr int kArgBlocks = 128;   // (the row stride of k_argmax's partials)

}   // namespace lamina::qwen35

namespace q36lora {
constexpr int kMaxR = lamina::core::kLoraMaxRank;   // their ranks summed, at most
constexpr int kGroup = lamina::core::kLoraGroup;    // rank rows a block of the A stage computes (a warp each)
constexpr int kChunk = 256;                         // input elements a warp covers at once (8 a lane)
}   // namespace q36lora
