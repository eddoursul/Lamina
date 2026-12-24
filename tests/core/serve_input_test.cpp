// tests/core/serve_input_test.cpp - the serve loop's input (program/serve_io.hpp, ServeInput): a STOP read while a
// request's line waits in the queue is that request's at its start; one read before the line, between requests, is
// stale; a line taken out of turn changes neither. The batch slots' lines: a request line's start, BSTOPs out of
// turn, the slots' windows between the lines and after the input's end. CPU only.
#include "lamina/program/serve_io.hpp"

#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

using lamina::program::ServeInput;
using lamina::program::ServeIo;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

/// In-process input, a line at a time: feed() returns once the reader asks for the line after it, so the line fed is
/// queued (or taken as a STOP) by then
struct Script {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool ended = false;
    int asked = 0, fed = 0;

    bool read(std::string& l) {
        std::unique_lock<std::mutex> lk(mu);
        ++asked;
        cv.notify_all();
        cv.wait(lk, [&] { return ended || !lines.empty(); });
        if (lines.empty()) return false;
        l = std::move(lines.front());
        lines.pop_front();
        return true;
    }
    void feed(const std::string& l) {
        std::unique_lock<std::mutex> lk(mu);
        lines.push_back(l);
        ++fed;
        cv.notify_all();
        cv.wait(lk, [&] { return asked > fed; });
    }
    void end() {
        std::lock_guard<std::mutex> lk(mu);
        ended = true;
        cv.notify_all();
    }
};

/// The serve loop's input from `s`, which a ServeInput ends as it goes
void read_from(Script& s) {
    ServeIo io;
    io.read_line = [&s](std::string& l) { return s.read(l); };
    io.write = [](std::string_view) {};
    io.in_process = true;
    io.end_input = [&s] { s.end(); };
    lamina::program::set_serve_io(io);
}

}   // namespace

int main() {
    Script s;
    read_from(s);
    {
        ServeInput in(false);
        std::string l;
        s.feed("GEN 1");
        s.feed("STOP");
        in.next(l);
        in.start_request();
        check(l == "GEN 1" && in.stop.load(), "a STOP read while its request's line waited: the request's");
        s.feed("GEN 2");
        in.next(l);
        in.start_request();
        check(l == "GEN 2" && !in.stop.load(), "the request after it: that STOP is stale");
        s.feed("STOP");
        s.feed("GEN 3");
        in.next(l);
        in.start_request();
        check(l == "GEN 3" && !in.stop.load(), "a STOP between requests: stale");
        s.feed("GEN 4");
        s.feed("BSTOP 0");
        s.feed("STOP");
        in.locked([](auto& q) { q.lines.pop_back(); });   // BSTOP 0, out of turn
        in.next(l);
        in.start_request();
        check(l == "GEN 4" && in.stop.load(), "a line taken out of turn: the STOP after GEN 4 is still its");
        s.feed("GEN 5");
        in.poll(l);
        in.start_request();
        check(l == "GEN 5" && !in.stop.load(), "poll()'s line as next()'s");
        s.feed("BSTOP 1");
        s.feed("GEN 6");
        s.feed("BSTOP 0");
        std::vector<int> stopped;
        in.take_slot_stops([&](int slot) { stopped.push_back(slot); });
        in.next(l);
        check(stopped == std::vector<int>({1, 0}) && l == "GEN 6", "BSTOPs taken past the line between them");
    }
    {
        using lamina::program::gen_head;
        const std::string solo = "GEN 4 1,2", slot = "BGENI 3 5 f 1,2", none = "BGEN x 1";   // (a GenHead reads its
                                                                                             // line)
        const auto gen = gen_head(solo), bgeni = gen_head(slot), bad = gen_head(none);
        check(gen && !gen->batch && !gen->geni && gen->slot == -1 && std::string_view(gen->rest) == "4 1,2",
              "GEN's start");
        check(bgeni && bgeni->batch && bgeni->geni && bgeni->slot == 3 && std::string_view(bgeni->rest) == " 5 f 1,2",
              "BGENI's start: its slot");
        check(bad && bad->batch && bad->slot == -1, "BGEN without a slot's number");
        check(!gen_head("LEND 0 1") && !gen_head("GEN"), "no request line");
    }
    {   // the serve loop with slots: a window before each line and while none comes; the input's end waits for them
        Script script;
        read_from(script);
        ServeInput in(false);
        for (const char* l : {"BGEN 0 3 1", "BGEN 1 9 1", "BSTOP 1"}) script.feed(l);
        script.end();
        std::vector<int> left(2, 0), ran(2, 0);
        lamina::program::ServeLines lines;
        lines.request = [&](const std::string& line, bool) {
            left[(size_t) lamina::program::gen_head(line)->slot] = 5;
        };
        lines.stop = [&](int slot) { left[(size_t) slot] = 0; };
        lines.turn = [&] {
            for (size_t b = 0; b < left.size(); ++b)
                if (left[b] > 0) --left[b], ++ran[b];
            return left[0] + left[1] > 0;
        };
        check(lamina::program::serve_lines(in, lines) == 0 && ran[0] == 5 && ran[1] == 1,
              "slot 0 decodes to its end past the input's, slot 1 until its BSTOP");
    }
    std::printf("serve_input_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
