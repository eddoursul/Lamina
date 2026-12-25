#include "lamina/core/adaptive_policy.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

using lamina::core::adaptive_move_less;
using lamina::core::AdaptiveMoveOrder;
using lamina::core::beside_pool_us;
using lamina::core::copies_ms;
using lamina::core::lower_share;

namespace {
int failures = 0;

void check(bool ok, const char* what) {
    std::printf("  %-70s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

bool same_key(const AdaptiveMoveOrder& a, const AdaptiveMoveOrder& b) {
    return a.gain == b.gain && a.layer == b.layer && a.in == b.in && a.out == b.out && a.slot == b.slot;
}
}   // namespace

int main() {
    std::printf("adaptive_policy_test\n");

    const AdaptiveMoveOrder same_a{4.0f, 3, 12, 8, 40};
    const AdaptiveMoveOrder same_b{4.0f, 2, 99, 7, 41};
    check(!adaptive_move_less(same_a, same_b, false) && !adaptive_move_less(same_b, same_a, false),
          "async mode keeps equal-gain moves equivalent");
    check(adaptive_move_less(same_b, same_a, true), "deterministic mode orders equal gains by layer");

    std::vector<AdaptiveMoveOrder> moves = {
        {4.0f, 3, 12, 8, 40}, {4.0f, 2, 99, 7, 41}, {4.0f, 2, 99, 7, 39},
        {4.0f, 2, 99, 6, 99}, {4.0f, 2, 98, 7, 41}, {5.0f, 9, 0, -1, 1},
    };
    std::sort(moves.begin(), moves.end(), [](const auto& a, const auto& b) { return adaptive_move_less(a, b, true); });
    const std::vector<AdaptiveMoveOrder> expected = {
        {5.0f, 9, 0, -1, 1},  {4.0f, 2, 98, 7, 41}, {4.0f, 2, 99, 6, 99},
        {4.0f, 2, 99, 7, 39}, {4.0f, 2, 99, 7, 41}, {4.0f, 3, 12, 8, 40},
    };
    bool sequence_ok = moves.size() == expected.size();
    for (size_t i = 0; sequence_ok && i < moves.size(); ++i) {
        sequence_ok = same_key(moves[i], expected[i]);
    }
    check(sequence_ok, "deterministic tuple orders layer, input, out, then slot");
    check(moves[2].out == 6 && moves[2].slot == 99, "out precedes slot when equal-gain layer/input keys match");

    check(lower_share(false, true) > lower_share(true, true), "a card behind the first unloads the last one sooner");
    check(lower_share(false, false) == lower_share(true, false) && lower_share(true, false) == lower_share(true, true),
          "experts in RAM come first on every card, on the first one always");

    check(copies_ms(2.0, 0.0) > 2.0, "a tier's copies may reach past the gap between windows");
    check(copies_ms(2.0, 30.0) > copies_ms(2.0, 3.0) && copies_ms(1.5, 30.0) > copies_ms(2.0, 3.0),
          "they take more time the longer the pool works, in a shorter gap too");
    check(copies_ms(2.0, 30.0, 0.0) == copies_ms(2.0, 3.0, 0.0), "without the pool's part the gap alone counts");

    check(beside_pool_us(0.0, 0.0, 500.0) == 0.0 && beside_pool_us(120.0, 0.0, 500.0) == 0.0,
          "no copies beside the pool where its work is short or unknown");
    check(beside_pool_us(800.0, 50.0, 60.0) == 0.0, "nor in a long layer of a window with little work");
    const double beside = beside_pool_us(800.0, 50.0, 500.0);
    check(beside > 0.0 && beside < 750.0, "beside long work they end before the CPU's rows go back");
    check(beside_pool_us(800.0, 790.0, 500.0) == 0.0, "none starts near the work's end");

    return failures == 0 ? 0 : 1;
}
