// include/lamina/program/read_share.hpp - how a prompt's read shares the engine with the answers decoding beside it in
// other batch slots, the rule of every path that has them.  An answer loses the read's time whatever the order (its
// text would go on once the prompt is read), so the read goes first and the answers keep the share that keeps their
// text moving.  CPU only.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdlib>

namespace lamina::program {

/// A prompt's read beside decoding slots: its pieces' rows, and after each piece the windows the slots are owed
class ReadShare {
public:
    /// The slots' part of the time while a prompt is read (LAMINA_READ_SHARE, for comparisons: 0 to 0.9)
    static constexpr double kShare = 0.25, kMostShare = 0.9;
    /// A piece's rows at most (LAMINA_READ_ROWS; 0: the read's own chunks).  The slots' text pauses for a piece, about
    /// half a second at these on an RTX 3090: a mixture of experts computes a row several times faster than a dense
    /// model, and loses more of its speed to short pieces.
    static constexpr int kDenseRows = 512, kMoeRows = 2048;

    /// `moe`: the model is a mixture of experts; `ram`: a chunk brings some of them from RAM, which takes as long for
    /// any rows (its chunks stay whole)
    explicit ReadShare(bool moe, bool ram = false) : rows_(ram ? 0 : moe ? kMoeRows : kDenseRows) {
        if (const char* v = std::getenv("LAMINA_READ_SHARE")) share_ = std::clamp(std::atof(v), 0.0, kMostShare);
        if (const char* v = std::getenv("LAMINA_READ_ROWS")) rows_ = std::max(0, std::atoi(v));
    }
    /// The next piece's rows, of `most`
    int rows(int most) const { return rows_ > 0 ? std::min(rows_, most) : most; }
    /// A prompt's read starts: nothing is owed
    void start() { owed_ms_ = 0; }
    /// A piece took `ms`
    void read(double ms) { owed_ms_ += ms * share_ / (1.0 - share_); }
    /// The slots are owed a window
    bool due() const { return owed_ms_ > 0; }
    /// A window took `ms`: past what is owed, the next pieces pay it back
    void decoded(double ms) { owed_ms_ -= ms; }
    /// After a piece of `ms`: window() (false: no slot decodes) until the slots have had what they are owed
    template <class Window> void beside(double ms, Window window) {
        using Clock = std::chrono::steady_clock;
        read(ms);
        while (due()) {
            const auto from = Clock::now();
            if (!window()) return;
            decoded(std::chrono::duration<double, std::milli>(Clock::now() - from).count());
        }
    }

private:
    double share_ = kShare;
    int rows_ = 0;
    double owed_ms_ = 0;
};

}   // namespace lamina::program
