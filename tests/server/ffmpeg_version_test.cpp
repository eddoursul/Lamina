// ffmpeg's and ffprobe's -version reports as the server reads them before their first run (src/server/video.hpp,
// ffmpeg_version): a release by its number (a tag's "n", a distribution's or a builder's suffix), a git build by its
// libavutil (57.28 being 5.1's), Windows' line ends, and a report that names neither.  No program is run.  (CPU only.)
#include "check.hpp"
#include "video.hpp"

#include <cstdio>
#include <string>

using lamina::ffmpeg_version;
using lamina::FfmpegVersion;

namespace {

/// a report's first line and its libavutil's ("" none), as ffmpeg prints them
std::string report(const std::string& first, const std::string& avutil = "", const char* eol = "\n") {
    std::string r = first + eol + "built with gcc 14" + eol + "configuration: --enable-gpl" + eol;
    if (!avutil.empty()) r += "libavutil      " + avutil + " / " + avutil + eol;
    return r + "libavcodec     58.134.100 / 58.134.100" + eol;
}

bool is(const std::string& r, FfmpegVersion::Verdict verdict, const std::string& word) {
    const FfmpegVersion v = ffmpeg_version(r);
    if (v.verdict == verdict && v.word == word) return true;
    std::fprintf(stderr, "  read %d \"%s\", expected %d \"%s\"\n", (int) v.verdict, v.word.c_str(), (int) verdict,
                 word.c_str());
    return false;
}

}   // namespace

int main() {
    const auto recent = FfmpegVersion::recent, older = FfmpegVersion::older, unknown = FfmpegVersion::unknown;
    // releases by their number
    CHECK(is(report("ffmpeg version 8.1.2 Copyright (c) 2000-2026 the FFmpeg developers", "60. 19.100"), recent,
             "8.1.2"));
    CHECK(is(report("ffmpeg version 5.1 Copyright (c) 2000-2022 the FFmpeg developers"), recent, "5.1"));
    CHECK(is(report("ffmpeg version 5.1.6-0+deb12u1 Copyright (c) 2000-2024 the FFmpeg developers"), recent,
             "5.1.6-0+deb12u1"));
    CHECK(is(report("ffmpeg version 5.0.3 Copyright (c) 2000-2022 the FFmpeg developers"), older, "5.0.3"));
    CHECK(
        is(report("ffmpeg version 4.4.2-0ubuntu0.22.04.1 Copyright (c) 2000-2021 the FFmpeg developers", "56. 70.100"),
           older, "4.4.2-0ubuntu0.22.04.1"));
    CHECK(is(report("ffmpeg version 4.4.1-static https://johnvansickle.com/ffmpeg/  Copyright (c) 2000-2021 the "
                    "FFmpeg developers",
                    "56. 70.100"),
             older, "4.4.1-static"));
    CHECK(is(report("ffmpeg version 10.0 Copyright (c) 2000-2030 the FFmpeg developers"), recent, "10.0"));
    // a tag's n, a Windows builder's suffix, ffprobe's report, Windows' line ends
    CHECK(is(report("ffmpeg version n7.1.1 Copyright (c) 2000-2025 the FFmpeg developers"), recent, "n7.1.1"));
    CHECK(is(report("ffmpeg version n4.3.1 Copyright (c) 2000-2020 the FFmpeg developers"), older, "n4.3.1"));
    CHECK(is(report("ffprobe version 7.1-essentials_build-www.gyan.dev Copyright (c) 2007-2024 the FFmpeg developers",
                    "", "\r\n"),
             recent, "7.1-essentials_build-www.gyan.dev"));
    // git builds by their libavutil: 5.1's 57.28 and later recent, earlier older
    CHECK(is(report("ffmpeg version N-118000-g1a2b3c4d5e-20241216 Copyright (c) 2000-2024 the FFmpeg developers",
                    "59. 46.100"),
             recent, "N-118000-g1a2b3c4d5e-20241216"));
    CHECK(is(report("ffmpeg version 2024-12-16-git-d2096679d5-full_build-www.gyan.dev Copyright (c) 2000-2024 the "
                    "FFmpeg developers",
                    "59. 49.100", "\r\n"),
             recent, "2024-12-16-git-d2096679d5-full_build-www.gyan.dev"));
    CHECK(
        is(report("ffmpeg version 2021-05-01-git-abc123-full_build-www.gyan.dev Copyright (c) 2000-2021", "56. 74.100"),
           older, "2021-05-01-git-abc123-full_build-www.gyan.dev"));
    CHECK(is(report("ffmpeg version git-2022-06-20-abc123", "57. 27.100"), older, "git-2022-06-20-abc123"));
    CHECK(is(report("ffmpeg version git-2022-07-22-abc123", "57. 28.100"), recent, "git-2022-07-22-abc123"));
    // a report that names neither: unknown (the program's own run tells)
    CHECK(is(report("ffmpeg version N-100000-gabcdef"), unknown, "N-100000-gabcdef"));
    CHECK(is(report("some wrapper script"), unknown, ""));
    CHECK(is("", unknown, ""));
    CHECK(is(report("ffmpeg version 6.1", "garbled"), recent, "6.1"));
    // older than 8.1 (libavutil 60.26), which assembles a HEIF's grid: a release by its number, a git build by its
    // libavutil, a report that names neither taken
    const auto before_8_1 = [](const std::string& r) { return ffmpeg_version(r).older_than(8, 1, 60, 26); };
    CHECK(before_8_1(report("ffmpeg version 7.1.1-1+b1 Copyright (c) 2000-2025", "59. 39.100")));
    CHECK(before_8_1(report("ffmpeg version n8.0 Copyright (c) 2000-2025", "60.  8.100")));
    CHECK(!before_8_1(report("ffmpeg version 8.1.2 Copyright (c) 2000-2026", "60. 26.102")));
    CHECK(!before_8_1(report("ffmpeg version 10.0 Copyright (c) 2000-2028")));
    CHECK(before_8_1(report("ffmpeg version N-118000-g1a2b3c4d5e", "60. 25.100")));
    CHECK(!before_8_1(report("ffmpeg version N-120000-g1a2b3c4d5e", "60. 26.100")));
    CHECK(!before_8_1(report("ffmpeg version N-100000-gabcdef")));
    CHECK(ffmpeg_version(report("ffmpeg version 7.1.1", "59. 39.100")).major == 7);
    if (fails) std::fprintf(stderr, "ffmpeg_version_test: %d failed\n", fails);
    else std::fprintf(stderr, "ffmpeg_version_test: ok\n");
    return fails ? 1 : 0;
}
