// tests/core/read_share_test.cpp - a prompt's read beside decoding slots (program/read_share.hpp): the pieces' rows,
// the slots' part of the time over many pieces, a window longer than what is owed paid back. CPU only.
#include "lamina/program/read_share.hpp"

#include <cmath>
#include <cstdio>

using lamina::program::ReadShare;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

/// The slots' part of the time over `pieces` pieces of `read_ms`, their windows `window_ms` each
double part(ReadShare& share, int pieces, double read_ms, double window_ms) {
    double slots = 0;
    share.start();
    for (int i = 0; i < pieces; ++i)
        for (share.read(read_ms); share.due(); slots += window_ms) share.decoded(window_ms);
    return slots / (slots + pieces * read_ms);
}

}   // namespace

int main() {
    {
        const ReadShare dense(false), moe(true), ram(true, true);
        check(dense.rows(4096) == ReadShare::kDenseRows && moe.rows(4096) == ReadShare::kMoeRows,
              "a longer chunk's piece, by the kind of model");
        check(dense.rows(100) == 100, "a prompt's last rows are one piece");
        check(ram.rows(4096) == 4096, "a chunk that brings experts from RAM stays whole");
    }
    {
        ReadShare share(false);
        check(std::fabs(part(share, 1000, 90.0, 7.0) - ReadShare::kShare) < 0.01, "short windows: the slots' share");
        check(std::fabs(part(share, 1000, 90.0, 200.0) - ReadShare::kShare) < 0.01,
              "a window longer than a piece's due: paid back by the next pieces");
    }
    {
        ReadShare share(false);
        share.start();
        int windows = 0;
        share.beside(1000.0, [&] { return ++windows < 3; });
        check(windows == 3, "no slot decodes any more: the read goes on");
        share.start();
        check(!share.due(), "a read's start owes nothing");
    }
    std::printf("read_share_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
