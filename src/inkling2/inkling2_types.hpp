// src/inkling2/inkling2_types.hpp - the constants of Inkling 2's kernels that the path's host code reads too
// (inkling2_kernels.cuh includes it): a forward's rows, a head's values, the Markov head's rank, the block inputs, the
// row kernels' threads, the query heads a K/V head, a grouping tile's entries, an attention tile's cells.  No CUDA in
// it.
#pragma once

#include "lamina/inkling2/kernel_sizes.hpp"

namespace ik {

constexpr int kMaxT = lamina::inkling2::sizes::kMaxT;         // rows a forward takes at most (native_mmvq's columns)
constexpr int kHeadDim = lamina::inkling2::sizes::kHeadDim;   // a head's values
constexpr int kMarkovRank = lamina::inkling2::sizes::kMarkovRank;   // the Markov head's rank
constexpr int kBlk = lamina::inkling2::sizes::kBlk;                 // block inputs a mix reads at most (the
                                                                    // embedding and three blocks' outputs)
constexpr int kTB = lamina::inkling2::sizes::kTB;                   // threads of the row kernels
constexpr int kWide = lamina::inkling2::sizes::kWide;               // of those whose time is their threads' loop
                                                                    // over a row: the mix, the norm, the bias
constexpr int kQH = lamina::inkling2::sizes::kQH;                   // query heads a K/V head at most
constexpr int kGroupTile = 64;                                      // entries a tile (K::kNvfp4GemmEntries)
constexpr int kTcCells = lamina::inkling2::sizes::kTcCells;         // cells a tile

}   // namespace ik
