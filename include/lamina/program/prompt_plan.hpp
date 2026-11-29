// include/lamina/program/prompt_plan.hpp - how Flash-Next's serve loop reads a prompt past what the prompt cache
// restores: the part the batched prompt path reads, the checkpoints taken on the way (prompt_marks.hpp's rules in
// Qwen's chat grammar, with its pictures and videos), and where the first decode window starts.  CPU only
// (tests/core/prompt_plan_test.cpp).
#pragma once

#include "lamina/core/conversation_cache.hpp"
#include "lamina/core/prompt_marks.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace lamina::program {

constexpr int64_t kImStart = 248045, kImEnd = 248046;   // <|im_start|>, <|im_end|>: a turn's first and last token
constexpr int64_t kImagePad = 248056;   // qwen4exp.ple.image_token_id: the PLE hash reads it for image cells
constexpr int64_t kVideoPad = 248057;   // <|video_pad|>: a video's cells (the PLE hash reads it there)
inline bool media_pad(int64_t t) { return t == kImagePad || t == kVideoPad; }

/// What a read follows: the prompt cache's switch and --tail-role-token (-1: none), --feed-max, --prefill-chunk and
/// the scan's grid (Prefill::kMarkGrid)
struct PlanRules {
    bool track = false;
    int64_t tail_role = -1, feed_max = 0, chunk = 0, grid = 0;
};

/// A read's plan: [reuse, batched_end) through the batched prompt path, the checkpoints `wanted` inside its runs, the
/// rest through verify windows.  The marks are cells, 0 where there is none.
struct PromptPlan {
    int64_t q = 0;           // the turn: the start of the prompt's last message (prompt_marks.hpp's turn_mark)
    int64_t media_end = 0;   // one past the last picture's or video's <|vision_end|>, n - 1 at most
    int64_t fork = 0, msg_end = 0, last_msg = 0, pic = 0, turn = 0;   // the checkpoints, before the batched runs
    int64_t batched_end = 0;
    std::vector<int64_t> wanted;   // those of the five above that are marks, ascending
    int64_t optional = 0;          // the last message's start where no other mark is: a run leaves it out where it
                                   // gets no buffer for it
};

/// The plan of a read of `ids` (its pictures `imgs`) from `reuse` on; `prev` and `prev_imgs`: the request before's.
/// A turn usually shares everything before its prompt's last <|im_start|> with the next one (chat templates re-render
/// the answer, e.g. without its reasoning), so that position gets a checkpoint (the serve loop adds the prompt's end, a
/// regenerated answer, and the end of every --prompt-cache-every cells of a long prompt).  Short parts go through
/// verify windows.  A message starts at an <|im_start|> right after the one before ends (its <|im_end|> and a
/// newline), or at the prompt's first token: that token inside a message's text (code that quotes a chat template,
/// which the server's tokenizer reads as the token) starts none.  A trailing effort turn stays out of the checkpoint.
///
/// An agent sends one long prefix again and again with a different tail (a classifier's, a coder's, a critic's question
/// after the same context; a transcript that grows inside one user message): none of the checkpoints above falls where
/// those prompts part.  Two more for them: where this prompt leaves the previous one, its pictures compared too (the
/// next request sharing that prefix resumes there), and, when the last message grows (the previous prompt held 256
/// tokens or more of it: a transcript, not two messages that open alike), a few cells before its <|im_end|> (the next
/// request parts there; the margin covers a seam that tokenizes differently once text follows it).  An agent's turn
/// adds a message instead, and takes neither.  One before the prompt's last message (`last_msg`, its <|im_start|>, 256
/// cells or more past the reuse): a client that sends that message again after each new turn (a block of state or
/// reminders at the end) leaves this prompt there, a sibling with another first message after one system prompt too,
/// and an edit of that message; a run leaves it out where it gets no buffer for it (`optional`).  A place where this
/// prompt leaves the one before up to kNearStart cells into that message (a sibling's: its role, the words the two
/// share) is taken at the message's start instead, which serves both.  And one behind the last picture or video the
/// request reads (`media_end`, one past its <|vision_end|>): another question about it, in a new conversation too,
/// starts there.  None inside a picture.
inline PromptPlan plan_prompt(const std::vector<int64_t>& ids, const std::vector<core::ImgKey>& imgs,
                              const std::vector<int64_t>& prev, const std::vector<core::ImgKey>& prev_imgs,
                              int64_t reuse, const PlanRules& r) {
    const int64_t n = (int64_t) ids.size();
    const auto opens = [&](int64_t i) {
        return ids[(size_t) i] == kImStart && (i == 0 || (i >= 2 && ids[(size_t) i - 2] == kImEnd));
    };
    PromptPlan p;
    p.q = r.track ? core::turn_mark(ids, reuse, opens, r.tail_role) : 0;
    if (!imgs.empty()) {
        p.media_end = imgs.back().start;
        while (p.media_end < n && media_pad(ids[(size_t) p.media_end])) ++p.media_end;
        p.media_end = std::min(p.media_end + 1, n - 1);
    }
    if (r.track) {
        const int64_t d = core::shared_start(prev, prev_imgs, ids, imgs, n - 1);
        p.fork = core::fork_mark(d, reuse, n, p.q);
        const core::LastMessage lm = core::last_message(
            p.q > 0 ? p.q : n - 1, reuse, [&](int64_t i) { return ids[(size_t) i] == kImEnd; },
            [&](int64_t i) {
                int64_t start = i;   // the message's <|im_start|>; then its role and a newline
                while (start > 0 && !opens(start)) --start;
                return std::pair<int64_t, int64_t>(start, start + 3);
            });
        const core::MessageMarks mm = core::message_marks(lm, d, reuse, p.fork, p.q > 0);
        p.msg_end = mm.msg_end;
        p.last_msg = mm.last_msg;
        core::near_start(p.fork, p.last_msg);
        // on the scan's grid from the read's start: a checkpoint inside the run there leaves its arithmetic, and the
        // answer, as they are without it; the next prompt reads up to 15 cells more.  (The one behind a picture stays
        // where it is: another question about it starts there.)
        for (int64_t* c : {&p.fork, &p.msg_end, &p.last_msg})
            if (*c > 0) *c -= (*c - reuse) % r.grid;
        for (int64_t* c : {&p.fork, &p.msg_end, &p.last_msg})
            if (*c > 0 && media_pad(ids[(size_t) *c]) && media_pad(ids[(size_t) *c - 1])) *c = 0;
        if (p.media_end > reuse && p.media_end < n - 1) p.pic = p.media_end;
    }
    for (int64_t c : {p.fork, p.msg_end, p.last_msg, p.pic})
        if (c > 0) p.wanted.push_back(c);
    // [reuse, batched_end) through the batched prompt path, which the pictures' and videos' rows reach alone.  A read
    // of them takes the text after them in the same run, to the last <|im_start|> where a short opening follows it;
    // without them, short parts go through verify windows.  The `wanted` checkpoints inside it are taken inside its
    // runs: no run ends there, so no expert streams twice.
    p.batched_end = reuse;
    if (p.media_end > reuse) p.batched_end = (p.q >= p.media_end && n - 1 - p.q <= r.feed_max) ? p.q : n - 1;
    else if (n - 1 - reuse > r.feed_max) p.batched_end = (p.q > reuse && n - 1 - p.q <= r.feed_max) ? p.q : n - 1;
    // Every batched chunk streams each expert its tokens use, however few tokens it holds, so a short last chunk goes
    // through verify windows too (no picture's rows).  Chunks and checkpoint segments start at `reuse`.
    if (p.batched_end > reuse) {
        const int64_t last = reuse + (p.batched_end - 1 - reuse) / r.chunk * r.chunk;
        if (last > reuse && last >= p.media_end && p.batched_end - last <= r.feed_max) p.batched_end = last;
    }
    // The turn's checkpoint is the batched part's end, or one between the windows; a batched part that runs past it
    // (more than --feed-max tokens after it) takes it inside its run, on the grid, outside a picture
    if (r.track && p.q > reuse && p.q < p.batched_end) {
        p.turn = p.q - (p.q - reuse) % r.grid;
        if (p.turn <= reuse || (media_pad(ids[(size_t) p.turn]) && media_pad(ids[(size_t) p.turn - 1]))) p.turn = 0;
        if (p.turn > 0) p.wanted.push_back(p.turn);
    }
    std::sort(p.wanted.begin(), p.wanted.end());
    p.wanted.erase(std::unique(p.wanted.begin(), p.wanted.end()), p.wanted.end());
    p.optional =
        p.last_msg != p.fork && p.last_msg != p.msg_end && p.last_msg != p.pic && p.last_msg != p.turn ? p.last_msg : 0;
    return p;
}

/// Where the verify windows after the batched part go: `split`, the end of the part fed before the turn's checkpoint
/// (the turn where it lies past the batched part, else the batched part's end); `merge_from`, the first decode window's
/// first position ([merge_from, n) are prompt tokens), n - 1 but where the last feed window has room for the prompt's
/// last token too: it then runs as the first decode window, its prompt tokens committed as they are and the pick at
/// the last one emitted (a window fewer: the first token 16-20 ms sooner on IQ3_S's follow-up turns).  `merge`: the
/// request allows it (a scored request keeps the last token alone, its row the first window's first, as does one that
/// emits nothing).  batched_end and wanted as the batched runs left them, W the verifier's width.
struct MergePoint {
    int64_t split = 0, merge_from = 0;
};
inline MergePoint merge_point(int64_t n, int64_t q, int64_t batched_end, const std::vector<int64_t>& wanted, bool track,
                              int64_t W, bool merge) {
    MergePoint m;
    m.split = q > batched_end ? q : batched_end;
    m.merge_from = n - 1;
    if (n - 1 > m.split && merge) {
        int64_t s = m.split;   // the last piece the feed runs: from the last checkpoint before the end
        for (int64_t c : wanted)
            if (track && c > s && c < n - 1) s = c;
        const int64_t k = s + (n - 2 - s) / W * W;
        if (n - 1 - k < W) m.merge_from = k;
    }
    return m;
}

}   // namespace lamina::program
