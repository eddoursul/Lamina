// Ordering primitives shared by the adaptive tier and its focused host-side regression test.
#pragma once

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

}   // namespace lamina::core
