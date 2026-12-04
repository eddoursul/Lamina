// lamina/inkling2/prefill_budget_test.cpp - the prefill workspace rule over an
// asymmetric GPU pair (CPU only: the arithmetic is over byte counts).
//
// Cell costs are Inkling 2 Mini's real geometry: 24 layers, 48 applications a token, 8
// of them full attention (layers 5, 11, 17, 23 - 11 and 17 looped three times), 1088
// bytes a cell in q8_0, so 17.0 KiB of cells a token across the pair.  A --layer-split
// 6-17 leaves 2 of the 8 full visits on the first card and 6 on the second.
// The VRAM figures are round numbers, so each expectation can be followed by hand.
#include "lamina/inkling2/prefill_budget.hpp"

#include <cstdint>
#include <cstdio>

using lamina::inkling2::PrefillBudget;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    std::printf("  %s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++g_fail;
}

namespace {

constexpr uint64_t KiB = 1024ull, MiB = 1024ull * KiB, GiB = 1024ull * MiB;

constexpr uint64_t kCell = 1088;                             // a cell's K (or V), q8_0
constexpr int kFull = 8;                                     // full-attention applications
constexpr uint64_t kPerAll = (uint64_t) kFull * 2 * kCell;   // 17408 B a token = 17.0 KiB

// A chunk's buffers: 771 KiB a row, +52 KiB with the drafter; the first card holds two
// sets while a split runs its chunks in stages (up to 2048 rows).
uint64_t chunk_sat(int rows) { return (uint64_t) rows * 823 * KiB; }
uint64_t chunk_main(int rows) { return chunk_sat(rows) * (rows <= 2048 ? 2 : 1); }

constexpr uint64_t kBeside = 400 * MiB;    // window rings, their image, the products' scratch
constexpr uint64_t kReserve = 700 * MiB;   // --vram-reserve-mib
constexpr uint64_t kSatKeep = 4 * GiB;     // the split card's reserve=4G

/// Two cards: free_main running the layers left behind, free_sat running the split.
PrefillBudget pair(int rows, uint64_t full_sat, uint64_t twin, uint64_t free_main, uint64_t free_sat) {
    PrefillBudget b;
    b.per_sat = full_sat * 2 * kCell;
    b.per_pos = kPerAll - b.per_sat;
    b.per_all = kPerAll;
    b.chunk_main = chunk_main(rows);
    b.chunk_sat = chunk_sat(rows);
    b.beside = kBeside;
    b.reserve = kReserve;
    b.sat_keep = kSatKeep;
    b.extra_main = twin;
    b.free_main = free_main;
    b.free_sat = free_sat;
    b.split = true;
    b.trained_ctx = 1048576;
    return b;
}

/// One card, holding the context itself.
PrefillBudget single(int rows, uint64_t free_main) {
    PrefillBudget b;
    b.per_pos = kPerAll;
    b.per_sat = 0;
    b.per_all = kPerAll;
    b.chunk_main = chunk_sat(rows);   // no split: no staged second set
    b.chunk_sat = 0;
    b.beside = kBeside;
    b.reserve = kReserve;
    b.sat_keep = 0;
    b.free_main = free_main;
    b.free_sat = 0;
    b.split = false;
    b.trained_ctx = 1048576;
    return b;
}

/// What the cards hold between them, whatever was asked for.
uint64_t capacity(const PrefillBudget& b) {
    uint64_t f = 0, m = 0, h = 0;
    b.short_of(0, f, m, h);
    return h;
}

}   // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("prefill_budget_test\n");

    // 1. The asymmetric pair this fork runs: a 24 GiB card beside a 16 GiB one, the
    //    second holding layers 6-17 and leaving 4 GiB for the Windows desktop.
    //    Room for cells once a 1024-row chunk is set aside:
    //      main  16384 - 1646 - 400 - 700 = 13638 MiB at  4.25 KiB a token -> 3,285,955
    //      split  6144 -  823 - 400 - 4096 =   825 MiB at 12.75 KiB a token ->    66,258
    //    fits = 66,258, the share both cards cover; the first card's 12,850 MiB spare
    //    then carries 804,924 tokens of every full visit: 871,182 between them.  The old
    //    rule charged the split card for all 786,432 tokens - 9,792 MiB it never had -
    //    and refused batched prefill outright.
    {
        const auto b = pair(1024, 6, 0, 16 * GiB, 6 * GiB);
        uint64_t f = 0, m = 0, h = 0;
        const bool short_of = b.short_of(786432, f, m, h);
        std::printf("    room main %llu MiB  split %llu MiB\n", (unsigned long long) (b.room(false) / MiB),
                    (unsigned long long) (b.room(true) / MiB));
        std::printf("    fits=%llu more=%llu joint=%llu\n", (unsigned long long) f, (unsigned long long) m,
                    (unsigned long long) h);
        check(!short_of, "asymmetric pair: a 1024-row chunk leaves the pair able to hold 786432 tokens");
        check(f == 66258, "the split card, carrying the most cells, sets the share both cover");
        check(h == f + m && h > 786432, "the joint capacity is that share plus one card's older cells");
        check(b.room(true) < 786432 * b.per_sat,
              "the split card alone could never cover the context: that was the demand");
    }

    // 2. One card is unchanged: it is charged for the whole context, because it does hold
    //    it alone.  22 GiB free: 22528 - 823 - 400 - 700 = 20605 MiB / 17.0 KiB = 1,237,993.
    {
        const auto b = single(1024, 22 * GiB);
        uint64_t f = 0, m = 0, h = 0;
        check(!b.short_of(786432, f, m, h), "single card: a chunk beside its own full context is allowed");
        check(m == 0, "single card: no cell card joins, so nothing is shared");
        check(h > 786432 && h < 1300000, "single card: its own capacity bounds it");
        check(b.short_of(1400000, f, m, h), "single card: a context past its own VRAM still refuses");
    }

    // 3. --layer-split-back's twin weights are VRAM the cells do not get: they bite, so a
    //    split that moves visits without paying for them cannot look better than it is.
    {
        const uint64_t twin = 5710 * MiB;   // the log's "the weights of layers 8-17 a second time"
        const auto plain = pair(1024, 6, 0, 16 * GiB, 6 * GiB);
        const auto twice = pair(1024, 4, twin, 16 * GiB, 6 * GiB);
        check(plain.room(false) - twice.room(false) == twin,
              "twin weights cut the first card's room by exactly their size");
        std::printf("    joint capacity: without twins %llu, with twins %llu\n", (unsigned long long) capacity(plain),
                    (unsigned long long) capacity(twice));
        check(capacity(twice) < capacity(plain),
              "moving visits back while paying twin weights lowers the capacity: the trade is counted");
    }

    // 4. A card that cannot pay for the chunk at all: zero room, not a wrapped total.
    {
        const auto b = pair(4096, 6, 0, 2 * GiB, 4 * GiB);
        check(b.room(false) == 0, "a card that cannot pay for the chunk has zero room, not a wrapped total");
        check(b.room(true) == 0, "and so for the split card");
        uint64_t f = 0, m = 0, h = 0;
        check(b.short_of(786432, f, m, h), "and the chunk is refused");
        check(f == 0 && m == 0 && h == 0, "no capacity is claimed from cards with no room");
    }

    // 5. Context growth: a bigger chunk leaves the cards less room, so the capacity the
    //    pair affords falls as the rows grow - the ordering the row search relies on.
    {
        uint64_t prev = 0, first = 0, last = 0;
        for (const int rows : {256, 512, 1024, 2048, 4096}) {
            const auto b = pair(rows, 6, 0, 16 * GiB, 6 * GiB);
            const uint64_t c = capacity(b);
            std::printf("    rows=%4d: capacity %llu tokens\n", rows, (unsigned long long) c);
            if (rows == 256) first = c;
            if (rows == 4096) last = c;
            check(rows == 256 || c <= prev, "capacity never grows as a chunk's rows grow");
            prev = c;
        }
        check(first > last, "and it falls over the whole range the search walks");
    }

    // 6. The older cells go on one card: a pair's capacity is not each card's spare summed.
    {
        // The first card has a wide spare, the split card almost none: `more` is the
        // first card's spare divided by the whole context's cells, charged to it alone.
        const auto b = pair(1024, 2, 0, 20 * GiB, 6 * GiB);
        uint64_t f = 0, m = 0, h = 0;
        b.short_of(0, f, m, h);
        const uint64_t spare_main = b.room(false) - f * b.per_pos;
        check(m * kPerAll <= spare_main, "the older cells fit on the single card that carries them");
        check(m > 0 && f > 0, "both terms are live on a split pair");
        std::printf("    fits=%llu more=%llu (first card's spare %llu MiB)\n", (unsigned long long) f,
                    (unsigned long long) m, (unsigned long long) (spare_main / MiB));
    }

    if (g_fail) {
        std::printf("FAIL\n");
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
