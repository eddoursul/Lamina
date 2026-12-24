// include/lamina/hy4/kernel_sizes.hpp - the sizes Hy4-flash's kernels are built for (src/hy4/hy4_kernels.cuh and
// hy4_prompt.cuh take their constants from here), host code's too: what a model's geometry may be is checked against
// them where no CUDA header can be read (kernel_limits.hpp).
#pragma once

namespace lamina::hy4::sizes {

inline constexpr int kLatent = 512;         // the latent (kv_lora): a cached row's first values, the attention's values
inline constexpr int kRot = 64;             // a head's rotated values (n_rot): a cached row's last
inline constexpr int kHead = 256;           // a query head's values before absorption (k_head: its nope, then kRot)
inline constexpr int kIdxHeads = 16;        // the indexer's heads: the prompt's scores take them as one m-tile
inline constexpr int kIdxDim = 128;         // the indexer's key values
inline constexpr int kIdxPool = 4;          // cells a pooled key covers: a group of the selection's
inline constexpr int kHeadGroup = 32;       // a block's heads (fa_tile32's rows): a layer's heads in whole groups
inline constexpr int kHcMax = 4;            // hyper-connection streams at most: a layer's 2 hc mixes, k_hc_pre1's sums
inline constexpr int kExpertMax = 1024;     // experts a layer at most: k_route's thread an expert
inline constexpr int kPicksMax = 64;        // experts a token at most: k_route's picks
inline constexpr int kEngramDimMax = 256;   // an Engram row's values at most: k_engram_rows' row

}   // namespace lamina::hy4::sizes
