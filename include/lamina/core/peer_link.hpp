// include/lamina/core/peer_link.hpp - how copies between two GPUs go: staged through host memory by the driver, or
// peer copies made by the card whose context was given the other card's memory, whichever measures faster.
#pragma once

#include <cstddef>
#include <string>

namespace lamina::core {

/// Which cards' contexts have peer access to the other card's memory.  The driver makes a copy between the two
/// (cudaMemcpyPeerAsync, either way) with the card that has it - the sender where both do - and stages it through
/// host memory where neither does.  Which card makes them matters: behind a chipset, a card can take another card's
/// stores at a third of a copy through host memory, and its loads at a fifth, while its own run at its link's rate
/// (an RTX 3090 on a chipset's lanes beside an RTX 3090 and an RTX 5070 Ti on the CPU's).
enum class PeerAccess { none, first, second, both };

struct PeerLink {
    PeerAccess access = PeerAccess::none;
    std::string why;   // what decided it, with the times
};

/// peer_link's choice from its times `t[setting][direction][size]` (seconds; settings in PeerAccess's order, 0 the
/// driver's staging; directions a > b, b > a; sizes small, large) for the settings the cards `offered` and the
/// directions `made`: the fastest by the sum of its times as fractions of none's, among the settings no slower than
/// none at either size in any direction made (2% of slack for noise); 0 where none is.  `best_tried` (if given) gets
/// the fastest offered setting by that sum regardless, 0 if none was offered.
inline int peer_pick(const double t[4][2][2], const bool offered[4], const bool made[2], int* best_tried = nullptr) {
    int pick = 0, tried = 0;
    double best = 1e300, tried_best = 1e300;
    for (int s = 1; s < 4; ++s) {
        if (!offered[s]) continue;
        double score = 0;
        bool no_slower = true;
        for (int k = 0; k < 2; ++k)
            for (int z = 0; z < 2 && made[k]; ++z) {
                const double f = t[s][k][z] / (t[0][k][z] > 1e-12 ? t[0][k][z] : 1e-12);
                score += f;
                no_slower = no_slower && f <= 1.02;
            }
        if (score < tried_best) {
            tried_best = score;
            tried = s;
        }
        if (no_slower && score < best) {
            best = score;
            pick = s;
        }
    }
    if (best_tried != nullptr) *best_tried = tried;
    return pick;
}

/// Sets up the copies between GPUs `a` and `b` for the directions a caller makes (`a_to_b`, `b_to_a`).  Where the
/// cards offer peer access (cudaDeviceCanAccessPeer), each way to give it - a's context, b's, both - is timed against
/// none at `small` and `large` bytes, the best of several copies after the links are woken; the one kept is the
/// fastest by its times as fractions of none's that is no slower than none at either size, in each direction made.
/// Copies between `buf_a` (on a) and `buf_b` (on b), at least `large` bytes each, overwriting what a direction made
/// writes into; both cards idle meanwhile (about half a second, 0.4 s of it the links' wake).  Where the cards have
/// no peer access at all a notice says so at the start, naming `what` crosses.  LAMINA_P2P=0 leaves the copies to the
/// driver's staging.  The current device is kept.
PeerLink peer_link(int a, void* buf_a, int b, void* buf_b, size_t small, size_t large, bool a_to_b, bool b_to_a,
                   const std::string& what);

}   // namespace lamina::core
