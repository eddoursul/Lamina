// tests/core/prompt_plan_test.cpp - Flash-Next's read of a prompt (prompt_plan.hpp) and the marks' rules it shares
// (prompt_marks.hpp), CPU only, over chat prompts built in Qwen's grammar:
//
//   1. the cache off: no checkpoints; the batched part ends at the prompt's end, short of a short last chunk, and a
//      prompt within --feed-max goes through verify windows alone;
//   2. a turn: the batched part ends at the generation prompt's <|im_start|>, which is the turn's checkpoint;
//   3. a read that runs past the turn (an answer continued) takes the turn inside its run, on the grid;
//   4. a transcript that grows inside one message: the fork and a mark a few cells before the message's end, on the
//      grid from the read's start;
//   5. a sibling: a fork within kNearStart cells of the last message's start is taken there; a later one keeps the
//      message's start as the optional mark;
//   6. a trailing effort turn stays out of the turn;
//   7. pictures: the batched part reads them with the text after them to the turn, a mark behind the last one, none
//      inside one, a changed picture parting the prompts at its first pad;
//   8. merge_point(): the last feed window as the first decode window where it has room;
//   9. fit_marks() (the qwen35 path's and Inkling 2's filter).
#include "lamina/program/prompt_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using lamina::core::ImgKey;
using lamina::program::merge_point;
using lamina::program::MergePoint;
using lamina::program::plan_prompt;
using lamina::program::PlanRules;
using lamina::program::PromptPlan;

namespace {

int g_fail = 0;
// Qwen's chat tokens, as GgufFile::chat_tokens reads them from its vocabulary (the prompts below are written in it)
const lamina::ChatTokens kChat{248045, 248046, 248056, 248057};
const int64_t kImStart = kChat.im_start, kImEnd = kChat.im_end;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

constexpr int64_t kNl = 198, kSystem = 8948, kUser = 872, kAssistant = 77091, kEffort = 99999;
constexpr int64_t kVisionStart = 900, kVisionEnd = 901;   // (any ids but the pads)

// a message: <|im_start|>role\n, `words` tokens of text (those of one seed alike: two messages share their start),
// a picture of `pads` cells after `pic_at` of them (-1: none), <|im_end|>\n but for an open last message
struct Msg {
    int64_t role, words, seed, pic_at = -1, pads = 0;
    bool open = false;
};

struct Prompt {
    std::vector<int64_t> ids;
    std::vector<ImgKey> imgs;
};

// the messages, then the generation prompt <|im_start|>assistant\n where `gen`; the pictures' keys `hash`
Prompt chat(const std::vector<Msg>& msgs, bool gen = true, uint64_t hash = 1) {
    Prompt p;
    auto picture = [&](int64_t pads) {
        p.ids.push_back(kVisionStart);
        p.imgs.push_back({(int64_t) p.ids.size(), hash});
        p.ids.insert(p.ids.end(), (size_t) pads, kChat.image_pad);
        p.ids.push_back(kVisionEnd);
    };
    for (const Msg& m : msgs) {
        p.ids.insert(p.ids.end(), {kImStart, m.role, kNl});
        for (int64_t i = 0; i < m.words; ++i) {
            if (i == m.pic_at) picture(m.pads);
            p.ids.push_back(1000 + (m.seed * 7919 + i) % 5000);
        }
        if (m.pic_at == m.words) picture(m.pads);
        if (!m.open) p.ids.insert(p.ids.end(), {kImEnd, kNl});
    }
    if (gen) p.ids.insert(p.ids.end(), {kImStart, kAssistant, kNl});
    return p;
}

PlanRules rules(bool track = true, int64_t tail_role = -1) { return {track, tail_role, 46, 256, 16}; }

PromptPlan plan(const Prompt& now, const Prompt& prev, int64_t reuse, const PlanRules& r) {
    return plan_prompt(now.ids, now.imgs, prev.ids, prev.imgs, reuse, r, kChat);
}

bool marks(const PromptPlan& p, int64_t fork, int64_t msg_end, int64_t last_msg, int64_t pic, int64_t turn) {
    return p.fork == fork && p.msg_end == msg_end && p.last_msg == last_msg && p.pic == pic && p.turn == turn;
}

}   // namespace

int main() {
    std::printf("prompt_plan_test\n");
    const Msg sys{kSystem, 100, 1};   // cells 0-104
    const Prompt none;
    {   // 1. the cache off
        Prompt words;
        for (int64_t i = 0; i < 530; ++i) words.ids.push_back(1000 + i);
        check(plan(words, none, 0, rules(false)).batched_end == 512,
              "530 tokens: the last chunk's 17 tokens through verify windows");
        words.ids.resize(500);
        PromptPlan p = plan(words, none, 0, rules(false));
        check(p.q == 0 && p.batched_end == 499 && p.wanted.empty(), "500 tokens: [0, 499) batched, no checkpoints");
        words.ids.resize(40);
        check(plan(words, none, 0, rules(false)).batched_end == 0, "40 tokens: verify windows alone");
        const Prompt a = chat({sys, {kUser, 600, 2}}), b = chat({sys, {kUser, 900, 2}});
        p = plan(b, a, 0, rules(false));
        check(p.q == 0 && marks(p, 0, 0, 0, 0, 0) && p.wanted.empty() && p.batched_end == 1012,
              "a grown transcript: no marks without the cache");
    }
    {   // 2. a turn: user 105-409, the generation prompt at 410, n 413
        const PromptPlan p = plan(chat({sys, {kUser, 300, 2}}), none, 0, rules());
        check(p.q == 410 && p.batched_end == 410 && marks(p, 0, 0, 0, 0, 0) && p.wanted.empty(),
              "the turn ends the batched part, its checkpoint");
    }
    {   // 3. an answer continued: its 200 words after the assistant's <|im_start|> at 410, n 613
        const Prompt c = chat({sys, {kUser, 300, 2}, {kAssistant, 200, 3, -1, 0, true}}, false);
        PromptPlan p = plan(c, none, 0, rules());
        check(p.q == 410 && p.batched_end == 612 && p.turn == 400 && p.wanted == std::vector<int64_t>{400},
              "the turn inside the run, on the grid");
        PlanRules r = rules();
        r.feed_max = 128;
        p = plan(c, none, 0, r);
        check(p.batched_end == 512 && p.turn == 400, "--feed-max 128: the last 100 tokens through verify windows");
    }
    {   // 4. a transcript growing inside one message: 600 of its words before, 900 now (108-1007, <|im_end|> at 1008)
        const Prompt a = chat({sys, {kUser, 600, 2}}), b = chat({sys, {kUser, 900, 2}});
        PromptPlan p = plan(b, a, 0, rules());
        check(p.q == 1010 && marks(p, 704, 992, 0, 0, 0) && p.wanted == std::vector<int64_t>{704, 992} &&
                  p.batched_end == 1010 && p.optional == 0,
              "the fork (708) and the message's end less four (1004) on the grid");
        p = plan(b, a, 100, rules());
        check(marks(p, 708, 996, 0, 0, 0), "the grid from the read's start (100)");
    }
    {   // 5. siblings after a 400-word system prompt (0-404): the last message at 405, its words from 408
        const Msg sys4{kSystem, 400, 1};
        const Prompt b = chat({sys4, {kUser, 50, 2}});
        PromptPlan p = plan(b, chat({sys4, {kUser, 60, 3}}), 0, rules());
        check(marks(p, 400, 0, 0, 0, 0) && p.wanted == std::vector<int64_t>{400} && p.optional == 0,
              "a fork 3 cells into the last message: at its start (405, on the grid 400)");
        p = plan(b, chat({sys4, {kUser, 30, 2}}), 0, rules());
        check(marks(p, 432, 0, 400, 0, 0) && p.wanted == std::vector<int64_t>{400, 432} && p.optional == 400,
              "a fork 33 cells in (438): both, the message's start optional");
    }
    {   // 6. an effort turn (410-434) before the generation prompt (435)
        const Prompt e = chat({sys, {kUser, 300, 2}, {kEffort, 20, 4}});
        check(plan(e, none, 0, rules()).q == 435, "no tail role: the generation prompt");
        const PromptPlan p = plan(e, none, 0, rules(true, kEffort));
        check(p.q == 410 && p.batched_end == 410, "the effort turn stays out of the checkpoint");
        const MergePoint m = merge_point((int64_t) e.ids.size(), p.q, p.batched_end, p.wanted, true, 4, true);
        check(m.split == 410 && m.merge_from == 434, "the effort turn through windows, the last from 434 decoding");
    }
    {   // 7. pictures
        // a picture's 64 pads at 159-222 inside the last message, <|vision_end|> at 223, the turn at 256
        const Prompt a = chat({sys, {kUser, 80, 2, 50, 64}});
        PromptPlan p = plan(a, none, 0, rules());
        check(p.media_end == 224 && p.pic == 224 && p.batched_end == 256 && p.wanted == std::vector<int64_t>{224},
              "the picture batched with the text after it to the turn, a mark behind it");
        PlanRules r = rules();
        r.chunk = 64;
        check(plan(a, none, 0, r).batched_end == 256, "a short last chunk with the picture in it stays batched");
        // a growing message that ends with a picture (pads 409-472): its end less four falls inside it
        p = plan(chat({sys, {kUser, 300, 2, 300, 64}}), chat({sys, {kUser, 300, 2}}), 0, rules());
        check(marks(p, 400, 0, 0, 474, 0) && p.wanted == std::vector<int64_t>{400, 474}, "no mark inside a picture");
        // the same tokens with another picture (pads 459-522): the prompts part at its first pad
        const Msg sys4{kSystem, 400, 1};
        p = plan(chat({sys4, {kUser, 80, 2, 50, 64}}, true, 2), chat({sys4, {kUser, 80, 2, 50, 64}}, true, 1), 0,
                 rules());
        check(marks(p, 448, 0, 400, 524, 0) && p.wanted == std::vector<int64_t>{400, 448, 524} && p.optional == 400 &&
                  p.batched_end == 556,
              "a changed picture: the fork before it, the message's start, the mark behind it");
    }
    {   // 8. merge_point (W 4)
        MergePoint m = merge_point(104, 0, 100, {}, true, 4, true);
        check(m.split == 100 && m.merge_from == 100, "[100, 104): one window with the last token, decoding");
        m = merge_point(105, 0, 100, {}, true, 4, true);
        check(m.merge_from == 104, "[100, 105): a full feed window, the last token alone");
        check(merge_point(105, 0, 100, {102}, true, 4, true).merge_from == 102, "from the last checkpoint on");
        check(merge_point(105, 0, 100, {102}, false, 4, true).merge_from == 104, "no checkpoints without the cache");
        check(merge_point(104, 0, 100, {}, true, 4, false).merge_from == 103, "a scored request: the last alone");
        m = merge_point(130, 120, 100, {}, true, 4, true);
        check(m.split == 120 && m.merge_from == 128, "the turn past the batched part splits the feed there");
    }
    {   // 9. fit_marks
        int64_t optional = -1;
        auto fits = [](int64_t p) { return p > 0; };
        std::vector<int64_t> got = lamina::core::fit_marks({300, 100, 0, 101, 500}, 302, fits, optional);
        check(got == std::vector<int64_t>{100, 300, 302, 500} && optional == 302,
              "ascending, one of two adjacent dropped, the optional among them");
        got = lamina::core::fit_marks({300, 100}, 301, fits, optional);
        check(got == std::vector<int64_t>{100, 300} && optional == 0, "an optional mark next to another left out");
    }
    std::printf(g_fail ? "FAILED: %d\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
