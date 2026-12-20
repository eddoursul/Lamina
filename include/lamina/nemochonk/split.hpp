// include/lamina/nemochonk/split.hpp - NemoChonk's layer split over GPUs (lamina/core/layer_split.hpp) and the facts
// both plans size it by (the engine's, src/nemochonk/nemochonk_load.cpp, and lamina check's,
// src/server/model_config.cpp).  Header-only and GPU-free.
#pragma once

#include "lamina/core/layer_split.hpp"
#include "lamina/nemochonk/geometry.hpp"

#include <algorithm>
#include <cstdint>

namespace lamina::nemochonk {

inline constexpr int64_t kCellGrain = 256;   ///< the context's granularity
inline constexpr int kScoreRowsMax = 64;     ///< the indexer's score rows held at once in a prompt chunk

/// An attention layer's cell: its K and V (one head) and the indexer's key, in FP16
inline uint64_t cell_bytes(const Geometry& g) { return (uint64_t) (2 * g.head_dim + g.idx_dim) * sizeof(uint16_t); }

/// A DeltaProduct layer's state: its recurrence and its convolution's rows, in FP32
inline uint64_t layer_state_bytes(const Geometry& g) {
    return ((uint64_t) g.ssm_heads * g.ssm_state * g.ssm_v() + (uint64_t) (g.ssm_conv - 1) * g.ssm_channels()) *
           sizeof(float);
}

/// Layer l's bytes beside its weights at a context of `cells`: an attention layer's cells, a DeltaProduct layer's
/// state
inline uint64_t layer_context_bytes(const Geometry& g, int64_t l, int64_t cells) {
    return g.attn(l) ? cell_bytes(g) * (uint64_t) cells : layer_state_bytes(g);
}

/// The indexer's score rows held at once in forwards of `rows` rows
inline int held_score_rows(int rows) { return std::min(rows, kScoreRowsMax); }

/// A card's bytes a cell beside its layers' cells: its rows of the indexer's scores
inline uint64_t card_cell_bytes(int rows) { return (uint64_t) held_score_rows(rows) * sizeof(float); }

}   // namespace lamina::nemochonk
