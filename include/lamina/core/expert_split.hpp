// include/lamina/core/expert_split.hpp - a MoE model over several GPUs by its routed experts (--expert-split, beside
// layer_split.hpp's split by layers): every card holds a share of each layer's experts, and one of them, the layer's
// card, runs its dense part and holds its cells.  The first card is every layer's, or the last ones' with the head
// (--layer-split), the cards after it those before: a prompt's chunks then go through the cards' layers one behind the
// other.  Header-only and GPU-free (the engine's plan and lamina check's share it).
#pragma once

#include "lamina/core/layer_split.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

namespace lamina::core {

/// The layers' cards of an expert split over `cards` GPUs: the stages in the layers' order, `dev` a card's place among
/// them.  `counts`: --layer-split's layers a card (0: its experts alone), empty: every layer on the first.  Empty with
/// `err` where they do not split the model.
inline Stages dense_stages(const std::vector<int>& counts, size_t cards, int n_layers, std::string& err) {
    if (counts.empty()) return {{0}, {n_layers}};
    if (counts.size() != cards) {
        err = "--layer-split takes a layer count for every GPU (" + std::to_string(cards) + ")";
        return {};
    }
    if (counts[0] < 1 || std::any_of(counts.begin(), counts.end(), [](int c) { return c < 0; })) {
        err =
            "--layer-split with --expert-split 1: a layer or more on the first GPU (the last ones, with the head), none "
            "or more on the others";
        return {};
    }
    Stages st;
    int end = 0;
    const auto take = [&](size_t s) {
        if (counts[s] == 0) return;
        st.dev.push_back((int) s);
        st.end.push_back(end += counts[s]);
    };
    for (size_t s = 1; s < cards; ++s) take(s);
    take(0);
    if (end != n_layers) {
        err = "--layer-split: the counts add up to " + std::to_string(end) + " layers, the model has " +
              std::to_string(n_layers);
        return {};
    }
    return st;
}

struct ExpertSplit {
    /// A card: its bytes past its reserve, its layers' beside their experts, and a cell of the context's there
    struct Card {
        uint64_t room = 0, dense = 0, per_cell = 0;
        bool layers = false;   ///< it runs some layers' dense parts
        int serves = 0;        ///< the other cards whose layers' experts it computes a share of
    };
    std::vector<Card> cards;
    uint64_t expert = 0;   ///< one expert of every MoE layer: their blobs' bytes
    int n_expert = 1;
    /// A card's buffers for other cards' layers, what it and each of those cards pass each other, its slack where it
    /// runs no layers
    uint64_t service = 0, request = 0, slack = 0;
    std::function<uint64_t(int64_t cells)> buffers;   ///< a card's with layers at a context (its slack among them)

    /// The layer split `b` (its layers' bytes, its cards' rooms) by experts instead, the dense parts on `st`'s cards
    static ExpertSplit of(const RamSplit& b, const Stages& st, uint64_t service, uint64_t request, uint64_t slack) {
        ExpertSplit e;
        e.n_expert = (int) b.n_expert;
        e.service = service;
        e.request = request;
        e.slack = slack;
        e.buffers = b.buffers;
        for (const uint64_t r : b.room) e.cards.push_back({.room = r, .serves = st.count()});
        for (int s = 0; s < st.count(); ++s) {
            Card& c = e.cards[(size_t) st.dev[(size_t) s]];
            c.layers = true;
            --c.serves;
            for (int l = st.begin(s); l < st.end[(size_t) s]; ++l) {
                c.dense += b.weights[(size_t) l] - b.experts[(size_t) l];
                c.per_cell += b.per_cell[(size_t) l];
                e.expert += b.blob((size_t) l);
            }
        }
        e.cards[0].dense += b.last;
        e.cards[0].per_cell += b.last_cell;
        return e;
    }
    /// What card `s` holds beside its experts
    uint64_t beside(size_t s, int64_t cells) const {
        const Card& c = cards[s];
        const uint64_t mine = c.layers ? c.dense + buffers(cells) + (cards.size() - 1) * request : slack;
        return mine + c.per_cell * (uint64_t) cells + (c.serves > 0 ? service + (uint64_t) c.serves * request : 0);
    }
    /// The longest context the cards hold, in steps of `grain` up to `most`; `grain` where they hold none
    int64_t longest(int64_t grain, int64_t most) const {
        return std::max(grain, most_cells(grain, most, [&](int64_t c) { return !held(c).empty(); }));
    }

    /// The experts of a layer each card holds at `cells`, as even as the rooms allow (the slowest card is waited for);
    /// empty: the cards do not hold them
    std::vector<int> held(int64_t cells) const {
        if (cards.empty() || expert == 0) return {};
        std::vector<int> most;
        for (size_t s = 0; s < cards.size(); ++s) {
            const uint64_t mine = beside(s, cells), room = cards[s].room;
            if (cards[s].layers && room < mine) return {};
            most.push_back((int) std::min<uint64_t>((uint64_t) n_expert, (room - std::min(room, mine)) / expert));
        }
        std::vector<size_t> order(cards.size());
        std::iota(order.begin(), order.end(), (size_t) 0);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return most[a] < most[b]; });
        std::vector<int> out(cards.size(), 0);
        int left = n_expert;
        for (size_t i = 0; i < order.size(); ++i) {   // (the smallest room first: what it lacks the others take)
            const int rest = (int) (order.size() - i);
            out[order[i]] = std::min(most[order[i]], (left + rest - 1) / rest);
            left -= out[order[i]];
        }
        return left == 0 ? out : std::vector<int>{};
    }
};

/// Why --expert-split 1 does not start over `gpus` GPUs; empty: it may
inline std::string expert_split_refused(size_t gpus) {
    return gpus < 2 ? "--expert-split 1 takes two GPUs or more" : "";
}

/// The card of each expert of a layer, the cards' shares (`held`) interleaved
inline std::vector<int32_t> expert_cards(const std::vector<int>& held) {
    const int n = std::accumulate(held.begin(), held.end(), 0);
    std::vector<int32_t> card((size_t) n);
    std::vector<int> due(held.size(), 0);
    for (int32_t& c : card) {
        for (size_t s = 0; s < held.size(); ++s) due[s] += held[s];
        c = (int32_t) (std::max_element(due.begin(), due.end()) - due.begin());
        due[(size_t) c] -= n;
    }
    return card;
}

/// The experts card `s` holds, in the order of their places there
inline std::vector<int32_t> experts_of(const std::vector<int32_t>& cards, int s) {
    std::vector<int32_t> out;
    for (size_t e = 0; e < cards.size(); ++e)
        if (cards[e] == s) out.push_back((int32_t) e);
    return out;
}

/// Each expert's place among card `s`'s, `other` for those it does not hold
inline std::vector<int32_t> expert_places_on(const std::vector<int32_t>& cards, int s, int32_t other) {
    std::vector<int32_t> place(cards.size(), other);
    int32_t n = 0;
    for (size_t e = 0; e < cards.size(); ++e)
        if (cards[e] == s) place[e] = n++;
    return place;
}

}   // namespace lamina::core
