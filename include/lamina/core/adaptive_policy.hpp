// Ordering primitives shared by the adaptive tier and its focused host-side regression test.
#pragma once

#include <algorithm>
#include <cstdint>

namespace lamina::core {

struct AdaptiveMoveOrder {
    float gain;
    int32_t layer;
    int32_t in;
    int32_t out;
    int32_t slot;
};

// Async mode deliberately retains the historical gain-only comparator. Deterministic mode adds a
// total order after comparing gains, so equal-gain moves cannot depend on sort/input timing.
inline bool adaptive_move_less(const AdaptiveMoveOrder& a, const AdaptiveMoveOrder& b, bool deterministic) noexcept {
    if (a.gain > b.gain) return true;
    if (b.gain > a.gain) return false;
    if (!deterministic) return false;
    if (a.layer != b.layer) return a.layer < b.layer;
    if (a.in != b.in) return a.in < b.in;
    if (a.out != b.out) return a.out < b.out;
    return a.slot < b.slot;
}

/// The part of an expert's use that counts for a card when a card behind it holds the expert already. The move only
/// shifts work between GPUs, and its copy takes the link from the experts the CPU computes, so it needs lasting use. A
/// card behind the first takes such experts sooner where the GPUs hold them all: the last card's rows end most layers.
inline constexpr float lower_share(bool first_card, bool gpus_hold_all) noexcept {
    return !first_card && gpus_hold_all ? 0.5f : 0.25f;
}

/// How long a tier's copies may take from a window's last pool on, in ms: `gap_ms`, until the next window's first pool,
/// and a little more, plus `pool_part` of the pool's time in a window, `pool_ms`.  A copy beside the pool slows its
/// reads of the RAM, but its expert leaves the pool in the windows after, so the copies take more time the longer the
/// pool works.  By the gap alone, work made faster between the windows left experts to the CPU.
inline constexpr double kGapPart = 1.3, kPoolPart = 0.3;
inline constexpr double copies_ms(double gap_ms, double pool_ms, double pool_part = kPoolPart) noexcept {
    return kGapPart * gap_ms + pool_part * pool_ms;
}

/// How long the main GPU's copies may run beside the CPU pool in a layer, in us: `run_us` is the pool's expected time
/// there (0: unknown), `gone_us` of it past.  They end before the CPU's rows take the same link, and work shorter than
/// `min_us` is left alone: a copy slows the pool's reads of the RAM.  So is every layer while the pool's mean time a
/// layer, `mean_us`, is under `kBesideMeanUs`: the GPUs then hold nearly all a text uses, and more copies gain nothing.
inline constexpr double kBesideMinUs = 300, kBesideMeanUs = 100, kBesideReserveUs = 100;
inline constexpr double beside_pool_us(double run_us, double gone_us, double mean_us,
                                       double min_us = kBesideMinUs) noexcept {
    return run_us < min_us || mean_us < kBesideMeanUs ? 0.0 : std::max(0.0, run_us - gone_us - kBesideReserveUs);
}

/// A layer's missed bytes from which the tiers take their shares: below them the CPU pool is through before a tier's
/// round trip (~100 us; it reads most formats at ~45 GB/s).  It decodes the trellis types at a third of that: a tier is
/// the quicker one for any miss of theirs.
inline constexpr uint64_t default_tier_min_bytes(bool trellis) noexcept { return trellis ? 0 : 4ull << 20; }

}   // namespace lamina::core
