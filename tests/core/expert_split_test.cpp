// tests/core/expert_split_test.cpp - a MoE model over several GPUs by its experts (lamina/core/expert_split.hpp; CPU
// only): each card's share at a context, the longest context, the layers' cards, the plan where nothing sets them,
// which card holds which expert.
#include "lamina/core/expert_split.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace lamina::core;
using Held = std::vector<int>;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

/// 100 experts of 10 bytes; a first card with every layer: 200 bytes, 1 a cell and 50 of buffers beside its experts
ExpertSplit split(const std::vector<uint64_t>& room) {
    ExpertSplit e;
    e.expert = 10;
    e.n_expert = 100;
    for (const uint64_t r : room) e.cards.push_back({.room = r});
    if (!room.empty()) e.cards[0] = {.room = room[0], .dense = 200, .per_cell = 1, .layers = true};
    e.buffers = [](int64_t) { return (uint64_t) 50; };
    return e;
}

void shares() {
    check(split({2000, 2000, 2000}).held(100) == Held{34, 33, 33}, "even where every card has the room");
    check(split({450, 2000, 2000}).held(100) == Held{10, 45, 45},
          "the first card's rest holds 10, the others the rest");
    check(split({450, 2000, 300}).held(100) == Held{10, 60, 30}, "each card up to its room, the widest the rest");
    check(split({350, 500, 500}).held(100) == Held{0, 50, 50}, "none on a first card its layers fill");
    check(split({350, 500, 490}).held(100).empty(), "an expert without a place: none");
    check(split({340, 2000, 2000}).held(100).empty(), "a first card that does not hold its layers: none");
    check(split({}).held(100).empty(), "no card: none");
}

void contexts() {
    const ExpertSplit e = split({1000, 500, 480});   // (the first keeps 2 experts: 730 bytes for its cells)
    check(e.longest(10, 10000) == 730 && !e.held(730).empty() && e.held(740).empty(), "the longest context it holds");
    check(e.longest(10, 400) == 400, "... up to the model's");
    check(split({100, 500, 500}).longest(10, 400) == 10, "a step where none fits");
}

/// A dense layer, two of 4 experts; a head; a cell of a byte of buffers
RamSplit three_layers(std::vector<uint64_t> room) {
    RamSplit b;
    b.weights = {30, 100, 100};
    b.experts = {0, 80, 80};
    b.per_cell = {1, 0, 2};
    b.last = 7;
    b.last_cell = 3;
    b.n_expert = 4;
    b.room = std::move(room);
    b.buffers = [](int64_t cells) { return (uint64_t) cells; };
    return b;
}

void from_layers() {
    const ExpertSplit one = ExpertSplit::of(three_layers({500, 500, 5}), {{0}, {3}}, 38, 2, 9);
    check(one.expert == 40 && one.n_expert == 4 && one.beside(0, 10) == 77 + 2 * 2 + 6 * 10 + 10,
          "every layer on the first card: a layer split's bytes by part");
    check(one.beside(1, 10) == 49 && one.beside(2, 10) == 49 && one.held(10) == Held{2, 2, 0},
          "the further cards' buffers beside their experts, none on a card they fill");
    const ExpertSplit two = ExpertSplit::of(three_layers({500, 500, 500}), {{2, 0}, {1, 3}}, 38, 2, 9);
    check(two.beside(0, 10) == 40 + 7 + 2 * 2 + 5 * 10 + 10 + 40 && two.beside(2, 10) == 30 + 2 * 2 + 10 + 10 + 40,
          "two cards with layers: each its layers', the head on the first, the buffers for the other");
    check(two.beside(1, 10) == 9 + 38 + 2 * 2 && two.held(10) == Held{2, 1, 1},
          "a card without: its buffers once, what each of the two passes it besides");
}

void layer_cards() {
    std::string err;
    const auto stages = [&](const Held& counts, const Held& dev, const Held& end) {
        err.clear();
        const Stages st = dense_stages(counts, 3, 40, err);
        return err.empty() && st.dev == dev && st.end == end;
    };
    check(stages({}, {0}, {40}), "no counts: every layer on the first card");
    check(stages({28, 12, 0}, {1, 0}, {12, 40}), "28,12,0: the second card's first, the first card the last ones");
    check(stages({20, 8, 12}, {1, 2, 0}, {8, 20, 40}), "20,8,12: the further cards' in their order");
    check(stages({28, 0, 12}, {2, 0}, {12, 40}), "a card between with its experts alone");
    check(!stages({28, 12}, {}, {}) && !stages({0, 28, 12}, {}, {}) && !stages({41, -1, 0}, {}, {}) &&
              !stages({28, 11, 0}, {}, {}),
          "a count missing, none on the first card, a negative one, a wrong sum: refused");
}

void fastest() {
    const auto on = [](const std::vector<double>& speed, bool even, const Held& order, const Held& dev,
                       const Held& end) {
        const DenseCards d = fastest_cards(speed, 40, even);
        return d.order == order && d.dense.dev == dev && d.dense.end == end;
    };
    check(on({1, 1}, true, {0, 1}, {1, 0}, {20, 40}) && on({1, 1}, false, {0, 1}, {0}, {40}),
          "equal cards: half the layers each, or all on the first");
    check(on({1.26, 1, 1}, true, {0, 1, 2}, {0}, {40}), "a faster first card: every layer");
    check(on({1, 1.26}, true, {1, 0}, {0}, {40}), "a faster second card: every layer, first among the split's cards");
    check(on({1, 2, 1, 1.9}, true, {1, 3, 0, 2}, {1, 0}, {20, 40}), "two faster cards among four: half each");
    check(on({1, 1, 1}, true, {0, 1, 2}, {1, 2, 0}, {13, 26, 40}), "three equal cards: a third each");
    check(on({1, 0}, true, {0, 1}, {0}, {40}), "a speed unknown: every layer on the first card");
}

/// Two layers of 100 bytes of experts (10 of them) and 20 beside, a byte a cell each, `buffers` on a card with layers
ExpertAsk ask(std::vector<double> speed, const std::vector<uint64_t>& room, int64_t ctx, uint64_t buffers) {
    ExpertAsk a;
    a.speed = std::move(speed);
    a.n_layers = 2;
    a.ctx = ctx;
    a.most = 1000;
    a.bytes = [room, buffers](const DenseCards& on) {
        RamSplit b;
        b.weights = {120, 120};
        b.experts = {100, 100};
        b.per_cell = {1, 1};
        b.n_expert = 10;
        b.room = in_order(room, on.order);
        b.buffers = [buffers](int64_t) { return buffers; };
        return ExpertSplit::of(b, on.dense, 0, 0, 0);
    };
    return a;
}

void plans() {
    ExpertPlan p = ask({1, 1}, {200, 200}, 10, 20).fastest();
    check(p.on.dense.count() == 2 && p.held == Held{5, 5} && p.cells == 10,
          "a context set: equal cards share the layers");
    ExpertAsk roomier = ask({1, 1}, {200, 200}, 10, 0);
    const auto plain = roomier.bytes;
    roomier.bytes = [plain](const DenseCards& on) {
        ExpertSplit e = plain(on);
        e.spare = 100;
        return e;
    };
    check(roomier.fastest().held == Held{3, 7}, "the first card's spare bytes: fewer experts there");
    roomier.ctx = 60;
    check(roomier.fastest().held == Held{5, 5}, "... none where the context leaves no room for them");
    p = ask({1, 1}, {200, 200}, 0, 0).fastest();
    check(p.on.dense.count() == 2 && p.cells == 80, "the longest context: shared where that is no shorter");
    p = ask({1, 1}, {200, 200}, 0, 20).fastest();
    check(p.on.dense.count() == 1 && p.cells == 70, "... else on one card, whose buffers are the only ones");
    p = ask({1, 1}, {140, 200}, 30, 80).fastest();
    check(p.held.empty(), "a context they do not hold: none");
    p = ask({1, 2}, {200, 160}, 10, 20).fastest();
    check(p.on.order == Held{1, 0} && p.held == Held{4, 6} && p.split.cards[0].room == 160,
          "a faster second card: the rooms in the split's order");
    check(!ask({1, 1}, {200, 200}, 0, 0).in_place_of_layers(80).held.empty() &&
              ask({1, 1}, {200, 200}, 0, 0).in_place_of_layers(81).held.empty(),
          "in place of a split by layers: at its context or a longer one");
    check(ask({0, 1}, {200, 200}, 10, 20).in_place_of_layers(10).held.empty() &&
              ask({1}, {900}, 10, 20).in_place_of_layers(10).held.empty(),
          "... never with a speed unknown or on one card");
    check(split_by("") == SplitBy::Auto && split_by("auto") == SplitBy::Auto && split_by("0") == SplitBy::Layers &&
              split_by("1") == SplitBy::Experts,
          "--expert-split auto, 0 and 1");
}

void places() {
    for (const Held& held : {Held{34, 33, 33}, Held{10, 45, 45}, Held{0, 50, 50}, Held{47, 233, 232}}) {
        const std::vector<int32_t> cards = expert_cards(held);
        bool counts = true, whole = true, spread = true;
        for (int s = 0; s < (int) held.size(); ++s) {
            const std::vector<int32_t> mine = experts_of(cards, s), at = expert_places_on(cards, s, -1);
            counts = counts && (int) mine.size() == held[(size_t) s];
            for (size_t i = 0; i < mine.size(); ++i) whole = whole && at[(size_t) mine[i]] == (int32_t) i;
            whole = whole && std::count(at.begin(), at.end(), -1) == (std::ptrdiff_t) (cards.size() - mine.size());
            // its experts among the first half of them: half of its share
            const auto half = std::count(cards.begin(), cards.begin() + (std::ptrdiff_t) (cards.size() / 2), s);
            spread = spread && std::abs(2 * (int) half - held[(size_t) s]) <= 2;
        }
        const std::string what = std::to_string(held[0]) + " of " + std::to_string(cards.size()) + " on the first card";
        check(counts && whole, what + ": each card its share, each expert its place there");
        check(spread, what + ": the shares interleaved");
    }
}

void refusals() {
    check(!expert_split_refused(1).empty() && expert_split_refused(2).empty(), "one GPU: refused");
    check(expert_split_refused(kExpertSplitCards).empty() && !expert_split_refused(kExpertSplitCards + 1).empty(),
          "more GPUs than the exchange takes: refused");
    const size_t many = kExpertSplitCards + 1;
    check(
        ask(std::vector<double>(many, 1), std::vector<uint64_t>(many, 200), 10, 0).in_place_of_layers(10).held.empty(),
        "... and never chosen");
}

}   // namespace

int main() {
    shares();
    contexts();
    from_layers();
    layer_cards();
    fastest();
    plans();
    places();
    refusals();
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
