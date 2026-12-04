// include/lamina/inkling2/prefill_budget.hpp - the VRAM a prompt chunk's rows may sit
// beside, on the cards that hold a split context.
//
// A split lays the context out jointly (Engine::init, the held_by/fits block): both cards
// cover the SAME tokens, each only the full-attention visits it runs, and the card with
// room past its share of those takes the older cells of every full visit as a cell card.
// The context the pair holds is that share plus what ONE card carries on top - not a
// total each card must cover alone, which no asymmetric pair can offer.
//
// Pure arithmetic over byte counts, so the rule is testable without a GPU.
#pragma once

#include <algorithm>
#include <cstdint>

namespace lamina::inkling2 {

struct PrefillBudget {
    uint64_t per_pos = 0;      // a token's full-visit cells, on the card running the layers
    uint64_t per_sat = 0;      // ... on the split's card
    uint64_t per_all = 0;      // ... over both, which is what a cell card takes
    uint64_t chunk_main = 0;   // a chunk's buffers on the first card (two sets when staged)
    uint64_t chunk_sat = 0;    // ... on the split's card
    uint64_t beside = 0;       // what must sit beside the cells on either card (rings, image, scratch)
    uint64_t reserve = 0;      // the VRAM the first card leaves free
    uint64_t sat_keep = 0;     // ... the split's card leaves free
    uint64_t extra_main = 0;   // VRAM the first card carries that is not its share of the model:
                               // a --layer-split-back twin copy, an in-RAM expert's scratch
    uint64_t free_main = 0;    // the card's free VRAM at the moment a chunk would be made
    uint64_t free_sat = 0;
    bool split = false;
    uint64_t trained_ctx = 0;   // a card that runs none of a kind of cell does not bound the pair

    /// The VRAM a card has for cells once a chunk's rows and everything else it carries are
    /// set aside. Clamped at zero: a card that cannot pay for the chunk simply has no room,
    /// and nothing below wraps.
    uint64_t room(bool there) const {
        const uint64_t own = (there ? chunk_sat : chunk_main) + beside + (there ? sat_keep : reserve);
        const uint64_t need = own + (there ? 0 : extra_main);
        const uint64_t free_now = there ? free_sat : free_main;
        return free_now > need ? free_now - need : 0;
    }

    /// What the pair holds: `fits` tokens on both cards, `more` further tokens of every full
    /// visit on the single card that has room for them.
    void joint(uint64_t& fits, uint64_t& more) const {
        const uint64_t room_here = room(false), room_there = room(true);
        const uint64_t hold_here = per_pos ? room_here / per_pos : trained_ctx;
        const uint64_t hold_there = per_sat ? room_there / per_sat : trained_ctx;
        fits = split ? std::min(hold_here, hold_there) : hold_here;
        more = 0;
        if (!split) return;
        const uint64_t spare_here = room_here > fits * per_pos ? room_here - fits * per_pos : 0;
        const uint64_t spare_there = room_there > fits * per_sat ? room_there - fits * per_sat : 0;
        more = std::max(spare_here, spare_there) / per_all;
    }

    /// Whether a chunk's rows leave the cards too little room to hold the context asked
    /// for.  This is the capacity block's own rule, not a stricter one: the pair holds
    /// `fits + more` tokens, both cards covering the same `fits` of them (each only the
    /// visits it runs) and the fuller one carrying `more` of every full visit on top.  A
    /// chunk is affordable while that joint capacity reaches what was asked; what the
    /// chunk costs is already taken off the room the rule divides.
    bool short_of(uint64_t want, uint64_t& fits, uint64_t& more, uint64_t& held) const {
        joint(fits, more);
        held = fits + more;
        return held < want;
    }
};

}   // namespace lamina::inkling2
