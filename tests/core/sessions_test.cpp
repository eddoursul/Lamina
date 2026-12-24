// tests/core/sessions_test.cpp - an engine's sessions over its cards (core/sessions.hpp): each session keeps its part
// of the engine and of every card, whichever is selected. CPU only.
#include "lamina/core/sessions.hpp"

#include <cstdio>
#include <utility>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

struct CardSession {
    int graphs = 0;
};
struct Card : CardSession {
    int dev = 0;
};
struct Session {
    std::vector<int> seq;
};

/// An engine of `n` cards, the current one its own part (as core/split_cards.hpp's, without a GPU)
struct Engine : Card, Session, lamina::core::Sessions<Engine, Session, CardSession> {
    std::vector<Card> cards;
    int cur = 0;
    explicit Engine(int n) : cards((size_t) n) {
        for (int c = 1; c < n; ++c) cards[(size_t) c].dev = c;
    }
    int n_cards() const { return (int) cards.size(); }
    void use_card(int c) {
        if (c == cur) return;
        Card& here = *this;
        std::swap(here, cards[(size_t) cur]);
        std::swap(here, cards[(size_t) c]);
        cur = c;
    }
    template <class F> void each_card(F f) {
        for (int c = 0; c < n_cards(); ++c) {
            use_card(c);
            f(c);
        }
    }
};

/// Every card of the selected session holds that session's mark, on its device
bool marked(Engine& e, int s) {
    bool ok = e.session == s && e.seq == std::vector<int>{s};
    e.each_card([&](int c) { ok = ok && e.graphs == 100 * s + c && e.dev == c; });
    return ok;
}

}   // namespace

int main() {
    for (const int n_cards : {1, 3}) {
        std::printf("%d card(s)\n", n_cards);
        Engine e(n_cards);
        check(e.n_sessions() == 1, "one session without make_sessions");
        e.make_sessions(3);
        check(e.n_sessions() == 3 && e.session == 0, "three sessions, the first selected");
        e.each_session([&](int s) {
            e.seq = {s};
            e.each_card([&](int c) { e.graphs = 100 * s + c; });
        });
        check(e.session == 0, "the first selected after each_session");
        bool ok = true;
        for (const int s : {2, 0, 1, 1, 2, 1, 0}) {
            e.select(s);
            ok = ok && marked(e, s);
        }
        check(ok, "each session's part back, on every card, in any order");
        e.select(1);
        check(e.session_of(0).seq == std::vector<int>{0} && e.session_of(1).seq == std::vector<int>{1} &&
                  e.session_of(2).seq == std::vector<int>{2},
              "session_of: the selected one and the others");
    }
    check(lamina::core::sessions_note(1).empty() && lamina::core::sessions_note(2) == " in each of 2 sessions",
          "the start line's note");
    std::printf("sessions_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
