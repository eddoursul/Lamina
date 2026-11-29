// include/lamina/core/prompt_marks.hpp - where a prompt's read keeps checkpoints besides its periodic ones and its
// end, the rules the four paths' reads share: the turn (the start of the prompt's last message, the paths of Qwen's
// template), the fork (where the prompt leaves the request before), a few cells before the end of a last message that
// grows between requests, that message's start; the 16-cell rule every path's read applies, and the filter the qwen35
// path and Inkling 2 put their marks through.  Each path passes its messages' grammar and keeps its own grid
// (Flash-Next's scan, Hy4-flash's indexer pool) and its pictures' rule.  CPU only.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

namespace lamina::core {

/// How far past the read's start a mark must lie (a shorter part is as soon read again), and how much of a last
/// message's text the request before must have held for that message to count as growing
constexpr int64_t kMarkReach = 256;
/// A fork this near the start of the prompt's last message is taken at that start (a sibling's: its role and the words
/// two such messages share)
constexpr int64_t kNearStart = 16;

/// The turn: the start of the prompt's last message (the one its generation prompt opens), in [reuse + 1, n - 2],
/// before a message of role `tail_role` where one ends the conversation (an effort turn: it stays out of the
/// checkpoint); 0 where no message starts there.  opens(i): a message starts at cell i.
template <class Ids, class Opens> int64_t turn_mark(const Ids& ids, int64_t reuse, Opens opens, int64_t tail_role) {
    const int64_t n = (int64_t) ids.size();
    int64_t q = 0;
    for (int64_t i = n - 2; i > reuse; --i)
        if (opens(i)) {
            q = i;
            break;
        }
    if (q > 0 && tail_role >= 0)
        for (int64_t i = q - 1; i > reuse; --i)
            if (opens(i)) {
                if ((int64_t) ids[(size_t) i + 1] == tail_role) q = i;
                break;
            }
    return q;
}

/// Where the prompt leaves the request before (`d`: the cells the two share), kMarkReach or more past the read's start,
/// short of the prompt's last cell and other than the turn (0: none); 0 where it is not such a place
inline int64_t fork_mark(int64_t d, int64_t reuse, int64_t n, int64_t turn) {
    return d > reuse + kMarkReach && d < n - 1 && d != turn ? d : 0;
}

/// The last message that ends before cell `from` and past the read's start: its end token's cell (-1: none), its first
/// cell and its text's first cell
struct LastMessage {
    int64_t end = -1, start = 0, body = 0;
};
/// is_end(i): cell i ends a message; locate(i): the message ending at i as {its first cell, its text's first cell}
template <class IsEnd, class Locate>
LastMessage last_message(int64_t from, int64_t reuse, IsEnd is_end, Locate locate) {
    LastMessage m;
    for (int64_t i = from - 1; i > reuse; --i)
        if (is_end(i)) {
            const std::pair<int64_t, int64_t> sb = locate(i);
            m.end = i;
            m.start = sb.first;
            m.body = sb.second;
            break;
        }
    return m;
}

/// The marks the last message gives (0: none).  msg_end, four cells before its end where the request before held
/// kMarkReach cells or more of its text (`d`: the cells the two share - a message that grows between requests, a
/// transcript: the next request parts there, the margin for a seam that tokenizes otherwise once text follows),
/// kMarkReach or more past the read's start, other than the fork; last_msg, its start kMarkReach or more past the
/// read's start, where `want_last` (a client that sends that message again after each new turn leaves the prompt
/// there, a sibling with another first message after one system prompt too).
struct MessageMarks {
    int64_t msg_end = 0, last_msg = 0;
};
inline MessageMarks message_marks(const LastMessage& m, int64_t d, int64_t reuse, int64_t fork, bool want_last) {
    MessageMarks r;
    if (m.end < 0) return r;
    if (d - m.body >= kMarkReach && m.end - 4 > reuse + kMarkReach && m.end - 4 != fork) r.msg_end = m.end - 4;
    if (want_last && m.start > reuse + kMarkReach) r.last_msg = m.start;
    return r;
}

/// The 16-cell rule: a fork up to kNearStart cells into the last message is taken at that message's start, which
/// serves the sibling and the message sent again alike
inline void near_start(int64_t& fork, int64_t& last_msg) {
    if (last_msg > 0 && fork > last_msg && fork - last_msg <= kNearStart) {
        fork = last_msg;
        last_msg = 0;
    }
}

/// The marks a read takes, ascending: those of `want` (0s among them: none) that `fits` and lie two cells or more past
/// the one before; then `optional`, the last message's start where it fits and lies two cells or more from each of them
/// (one the read drops where the cache has no buffer for it; 0: none), among them
template <class Fits>
std::vector<int64_t> fit_marks(std::vector<int64_t> want, int64_t last_msg, Fits fits, int64_t& optional) {
    std::sort(want.begin(), want.end());
    std::vector<int64_t> marks;
    for (const int64_t p : want)
        if (fits(p) && (marks.empty() || p >= marks.back() + 2)) marks.push_back(p);
    optional = 0;
    if (last_msg > 0 && fits(last_msg) &&
        std::none_of(marks.begin(), marks.end(), [&](int64_t p) { return std::abs(p - last_msg) < 2; })) {
        marks.insert(std::upper_bound(marks.begin(), marks.end(), last_msg), last_msg);
        optional = last_msg;
    }
    return marks;
}

}   // namespace lamina::core
