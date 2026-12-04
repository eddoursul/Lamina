// src/server/video.cpp - a request's video through ffmpeg's programs (video.hpp).
#include "video.hpp"

#include "base64.hpp"
#include "engine.hpp"
#include "http_client.hpp"
#include "json.hpp"
#include "log.hpp"
#include "process.hpp"
#include "sha256.hpp"
#include "vision.hpp"

#include "lamina/program/gpu_cards.hpp"
#include "lamina/vision/image.hpp"
#if LAMINA_VISION
#include "lamina/vision/webp.hpp"
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>

namespace lamina {
namespace fs = std::filesystem;
namespace {

void write_video(const fs::path& p, std::string_view data) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (f) f.write(data.data(), (std::streamsize) data.size());
    if (!f) throw std::runtime_error("the video could not be written to " + u8_str(p));
}

/// "24000/1001" (or "25") as a number; 0 for "0/0", "N/A" and the like
double rational(const json& v) {
    if (!v.is_string()) return 0;
    const std::string s = v.get<std::string>();
    double num = 0, den = 1;
    if (std::sscanf(s.c_str(), "%lf/%lf", &num, &den) < 1 || !(den > 0) || !(num > 0) || !std::isfinite(num / den))
        return 0;
    return num / den;
}

int64_t integer(const json& v) {
    if (v.is_number_integer()) return v.get<int64_t>();
    if (v.is_string()) {
        try {
            return std::stoll(v.get<std::string>());
        } catch (const std::exception&) {}
    }
    return 0;
}

double number(const json& v) {
    if (v.is_number()) return v.get<double>();
    if (v.is_string()) {
        try {
            return std::stod(v.get<std::string>());
        } catch (const std::exception&) {}
    }
    return 0;
}

/// a program's standard output whole (its lines joined by \n), or std::invalid_argument with its error output
std::string run_output(const std::vector<std::string>& args, const char* what, const char* file = "the video") {
    SpawnOptions o;
    o.args = args;
    o.in = SpawnOptions::null;
    o.out = SpawnOptions::pipe;
    o.err = SpawnOptions::pipe;
    o.no_window = true;
    std::unique_ptr<Process> p;
    try {
        p = std::make_unique<Process>(o);
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string(what) + " could not start (" + e.what() + ")");
    }
    std::string out, line;
    while (p->read_line(line, -1) == 1) out += line + "\n";
    const std::optional<int> code = p->wait();
    if (!code || *code != 0) {
        const std::string tail = p->stderr_tail();
        throw std::invalid_argument(std::string(what) + " could not read " + file +
                                    (tail.empty() ? std::string() : ": " + tail));
    }
    return out;
}

/// `exe`'s (`name`: ffmpeg or ffprobe) version by its -version report, and "" when it is 5.1 or newer (or the report
/// names no version: its own run tells), else why not.  Asked before the program's first run; a pass is kept by its
/// path for the process's life, a refusal asked again at its next run (an update needs no restart).
struct VersionCheck {
    std::string refusal;
    FfmpegVersion version;
};
VersionCheck check_version(const std::string& exe, const char* name) {
    static std::mutex mu;
    static std::map<std::string, FfmpegVersion> passed;
    const std::lock_guard<std::mutex> lk(mu);
    if (const auto it = passed.find(exe); it != passed.end()) return {"", it->second};
    const auto refused = [](std::string why) { return VersionCheck{std::move(why), {}}; };
    const bool probe = std::string(name) == "ffprobe";
    const std::string fix = std::string("install ffmpeg 5.1 or newer") + (probe ? " (ffprobe comes with it)" : "") +
                            ", or name one in the config's vision \"" + name + "\" (--vision-" + name + ")";
    SpawnOptions o;
    o.args = {exe, "-version"};
    o.in = SpawnOptions::null;
    o.out = SpawnOptions::pipe;
    o.err = SpawnOptions::pipe;
    o.no_window = true;
    std::unique_ptr<Process> p;
    try {
        p = std::make_unique<Process>(o);
    } catch (const std::exception& e) {
        return refused(std::string(name) + " (" + exe + ") could not start (" + e.what() + "): " + fix);
    }
    std::string report, line;
    int got = 0;
    while ((got = p->read_line(line, 30)) == 1) report += line + "\n";
    if (got == 0) {
        p->kill();
        return refused(std::string(name) + " (" + exe + ") did not answer -version in 30 s: " + fix);
    }
    const std::optional<int> code = p->wait(30);
    if (!code || *code != 0) {
        const std::string tail = p->stderr_tail();
        return refused(std::string(name) + " (" + exe + ") -version failed" + (tail.empty() ? "" : " (" + tail + ")") +
                       ": " + fix);
    }
    const FfmpegVersion v = ffmpeg_version(report);
    if (v.verdict == FfmpegVersion::older)
        return {std::string(name) + " " + v.word + " (" + exe + ") is older than 5.1, which videos need: " + fix, v};
    passed.emplace(exe, v);
    std::fprintf(stderr, LAMINA_VISION_LOG "videos: %s %s (%s)\n", name,
                 v.verdict == FfmpegVersion::recent ? v.word.c_str() : "of a version it does not name", exe.c_str());
    return {"", v};
}

std::string version_refusal(const std::string& exe, const char* name) { return check_version(exe, name).refusal; }

}   // namespace

bool FfmpegVersion::older_than(int rel_major, int rel_minor, int avutil_major, int avutil_minor) const {
    if (major >= 0) return major < rel_major || (major == rel_major && minor < rel_minor);
    if (lib_major >= 0) return lib_major < avutil_major || (lib_major == avutil_major && lib_minor < avutil_minor);
    return false;
}

bool pixel_format_alpha(const std::string& f) {
    // libavutil's formats with AV_PIX_FMT_FLAG_ALPHA, by their names' alpha component (pal8's palette has one too)
    const auto starts = [&](const char* p) { return f.rfind(p, 0) == 0; };
    const auto has = [&](const char* p) { return f.find(p) != std::string::npos; };
    return f == "pal8" || starts("yuva") || starts("gbrap") || starts("ya") || starts("ayuv") || starts("vuya") ||
           starts("uyva") || has("rgba") || has("bgra") || has("argb") || has("abgr");
}

FfmpegVersion ffmpeg_version(const std::string& report) {
    FfmpegVersion v;
    std::istringstream in(report);
    std::string line;
    int lib_major = -1, lib_minor = -1;
    for (bool first = true; std::getline(in, line); first = false) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (first) {   // "ffmpeg version <word> Copyright ..."
            if (const size_t at = line.find(" version "); at != std::string::npos) {
                const size_t from = at + 9;
                v.word = line.substr(from, line.find(' ', from) - from);
            }
        } else if (line.rfind("libavutil", 0) == 0 &&
                   std::sscanf(line.c_str() + 9, " %d. %d", &lib_major, &lib_minor) != 2) {
            lib_major = -1;
        }
    }
    const char* w = v.word.c_str();
    if (*w == 'n') ++w;   // (a tag's: "n7.1")
    int major = 0, minor = 0;
    if (std::isdigit((unsigned char) *w) && std::sscanf(w, "%d.%d", &major, &minor) == 2) {
        v.major = major;
        v.minor = minor;
    }
    if (lib_major >= 0) {
        v.lib_major = lib_major;
        v.lib_minor = lib_minor;
    }
    if (v.major >= 0 || v.lib_major >= 0)
        v.verdict = v.older_than(5, 1, 57, 28) ? FfmpegVersion::older : FfmpegVersion::recent;
    return v;
}

FfmpegTools find_ffmpeg(const std::string& ffmpeg, const std::string& ffprobe) {
    FfmpegTools t;
    std::error_code ec;
    for (const auto& [key, path] : {std::pair<const char*, const std::string&>{"ffmpeg", ffmpeg}, {"ffprobe", ffprobe}})
        if (!path.empty() && !fs::is_regular_file(u8_path(path), ec)) {
            t.why = std::string("the config's vision \"") + key + "\" (--vision-" + key + ") is not a file: " + path;
            return t;
        }
    t.ffmpeg = !ffmpeg.empty() ? ffmpeg : which("ffmpeg");
    if (!ffprobe.empty()) {
        t.ffprobe = ffprobe;
    } else if (!ffmpeg.empty()) {   // the one beside it, as ffmpeg's builds ship them
        const fs::path p = u8_path(ffmpeg);
        const fs::path probe = p.parent_path() / ("ffprobe" + u8_str(p.extension()));
        t.ffprobe = fs::is_regular_file(probe, ec) ? u8_str(probe) : which("ffprobe");
    } else {
        t.ffprobe = which("ffprobe");
    }
    if (t.ffmpeg.empty())
        t.why = "ffmpeg and ffprobe (5.1 or newer) read videos, and there is no ffmpeg on this computer's PATH: "
                "install ffmpeg, or name it in the config's vision \"ffmpeg\" (--vision-ffmpeg)";
    else if (t.ffprobe.empty())
        t.why = std::string("ffmpeg and ffprobe (5.1 or newer) read videos, and there is no ffprobe ") +
                (ffmpeg.empty() ? "on this computer's PATH" : "beside the config's vision \"ffmpeg\" or on the PATH") +
                ": install it, or name it in the config's vision \"ffprobe\" (--vision-ffprobe)";
    return t;
}

VideoDownload download_video(const std::string& url, const HttpHeaders& validators, uint64_t max_bytes,
                             const std::string& dir, const std::string& stream_dir, bool public_only) {
    HttpHeaders headers = {{"User-Agent", kUserAgent}};
    headers.insert(headers.end(), validators.begin(), validators.end());
    VideoDownload d;
    std::shared_ptr<VideoFile> f;
    std::ofstream out;
    Sha256 hash;
    uint64_t bytes = 0;
    bool unwritten = false;
    std::function<bool(std::string_view)> sink;   // none: the body in RAM
    if (!stream_dir.empty()) {
        f = std::make_shared<VideoFile>();
        f->path = u8_str(u8_path(stream_dir) / ("video-" + random_hex(12) + ".bin"));
        f->temporary = true;   // (removed with f, also when the download fails)
        out.open(u8_path(f->path), std::ios::binary | std::ios::trunc);
        if (!out)
            throw std::invalid_argument("the video URL could not be downloaded: " + stream_dir + " cannot be written");
        sink = [&](std::string_view b) {
            out.write(b.data(), (std::streamsize) b.size());
            if (!out) {
                unwritten = true;
                return false;
            }
            hash.update(b);
            bytes += b.size();
            return true;
        };
    }
    try {
        d.reply =
            http_request("GET", url, headers, "", kVideoFetchTimeoutS, (size_t) max_bytes, sink, true, public_only);
    } catch (const HttpNotPublic& e) {
        throw std::invalid_argument(std::string("the video URL is not fetched: ") + e.what() + kPrivateUrlsHint);
    } catch (const HttpError& e) {
        if (std::string(e.what()).find("larger than") != std::string::npos)
            throw std::invalid_argument("the video URL's file is over " + program::size_text(max_bytes) +
                                        " (the vision \"video_max\", --vision-video-max, raises the limit)");
        throw std::invalid_argument(std::string("the video URL could not be read: ") + e.what());
    }
    if (out.is_open()) out.close();
    if (unwritten || (f != nullptr && !out))
        throw std::invalid_argument("the video URL could not be downloaded: writing to " + stream_dir +
                                    " failed (is its drive full?)");
    if (d.reply.status == 304) return d;
    if (d.reply.status >= 400)
        throw std::invalid_argument("the video URL could not be read: HTTP Error " + std::to_string(d.reply.status) +
                                    ": " + d.reply.reason);
    if (f == nullptr) {   // in RAM: written for ffmpeg as a data: URL's bytes are
        d.file = open_video(d.reply.body, true, dir);
        std::string().swap(d.reply.body);
        return d;
    }
    if (bytes == 0) throw std::invalid_argument("the video is empty");
    f->key = hash.hex().substr(0, 32);   // (the key the same bytes get in RAM)
    d.file = std::move(f);
    return d;
}

VideoFile::~VideoFile() {
    if (!temporary || path.empty()) return;
    std::error_code ec;
    fs::remove(u8_path(path), ec);
}

std::shared_ptr<VideoFile> open_video(const std::string& source, bool is_bytes, const std::string& dir) {
    auto f = std::make_shared<VideoFile>();
    const auto keep_bytes = [&](const std::string& bytes) {
        if (bytes.empty()) throw std::invalid_argument("the video is empty");
        const fs::path p = u8_path(dir) / ("video-" + random_hex(12) + ".bin");
        f->path = u8_str(p);
        f->temporary = true;   // (removed with f, also when the write fails)
        write_video(p, bytes);
        f->key = sha256_hex(bytes).substr(0, 32);
        f->bytes = bytes.size();
    };
    if (is_bytes) {
        keep_bytes(source);
    } else if (starts_with(source, "data:")) {
        const size_t comma = source.find(',');
        std::string bytes;
        try {
            if (comma == std::string::npos) throw std::invalid_argument("list index out of range");
            bytes = b64decode(std::string_view(source).substr(comma + 1));
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(std::string("the video's data: URL could not be read (") + e.what() + ")");
        }
        keep_bytes(bytes);
    } else {
        const std::string path = media_file_path(source, "a video");
        std::error_code ec;
        const fs::path p = u8_path(path);
        if (path.empty()) throw std::invalid_argument("a video must be a data: URL, an http(s) URL or a file's path");
        if (!fs::is_regular_file(p, ec) || !std::ifstream(p, std::ios::binary))   // (a share's file it may not read)
            throw MediaUnreadable("the video file " + path + " is not there or cannot be read");
        const uintmax_t size = fs::file_size(p, ec);
        const long long time = (long long) fs::last_write_time(p, ec).time_since_epoch().count();
        f->path = path;
        f->bytes = size;
        f->key = sha256_hex(u8_str(fs::absolute(p, ec)) + "\n" + std::to_string(size) + "\n" + std::to_string(time))
                     .substr(0, 32);
    }
    return f;
}

#if LAMINA_VISION
namespace {
/// a WebP file's bytes whole (std::invalid_argument when it cannot be read); "" when it is no WebP file
std::string webp_bytes(const std::string& path) {
    std::ifstream f(u8_path(path), std::ios::binary);
    char head[12] = {};
    if (!f.read(head, sizeof head) || !vision::is_webp((const uint8_t*) head, sizeof head)) return "";
    f.seekg(0);
    std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (!f.good() && !f.eof()) throw std::invalid_argument("the video file " + path + " could not be read");
    return bytes;
}
}   // namespace
#endif

VideoInfo probe_video(const FfmpegTools& t, const std::string& path) {
#if LAMINA_VISION
    if (const std::string bytes = webp_bytes(path); !bytes.empty()) {
        vision::WebpFrames webp;
        std::string err;
        if (!webp.open((const uint8_t*) bytes.data(), bytes.size(), err))
            throw std::invalid_argument("the video could not be read: " + err);
        VideoInfo v;
        v.webp = true;
        v.stored_w = v.shown_w = webp.width();
        v.stored_h = v.shown_h = webp.height();
        v.frames = webp.frames();
        for (const int ms : webp.durations()) {
            v.starts.push_back(v.duration);
            v.duration += ms / 1000.0;
        }
        v.fps = v.duration > 0 ? (double) v.frames / v.duration : 1;
        if (v.frames < 2) v.starts.clear();   // (a still picture: one frame, as a video's)
        return v;
    }
#endif
    if (const std::string no = version_refusal(t.ffprobe, "ffprobe"); !no.empty())
        throw std::invalid_argument("the video could not be read: " + no);
    const auto probe = [&](const std::vector<std::string>& more) {
        std::vector<std::string> args = {t.ffprobe, "-v", "error", "-select_streams", "v:0"};
        args.insert(args.end(), more.begin(), more.end());
        args.insert(args.end(), {"-of", "json", path});
        json j;
        if (!py_loads(run_output(args, "ffprobe"), j) || !j.is_object())
            throw std::invalid_argument("ffprobe's report on the video could not be read");
        return j;
    };
    const json j = probe({"-show_entries",
                          "stream=width,height,sample_aspect_ratio,avg_frame_rate,r_frame_rate,nb_frames,duration,"
                          "start_time,pix_fmt:stream_side_data=rotation:format=duration,format_name,start_time"});
    const json& streams = jget(j, "streams");
    if (!streams.is_array() || streams.empty() || !streams[0].is_object())
        throw std::invalid_argument("the file has no video stream ffprobe reads");
    const json& s = streams[0];
    VideoInfo v;
    v.alpha = pixel_format_alpha(jstr(s, "pix_fmt"));
    v.stored_w = (int) integer(jget(s, "width"));
    v.stored_h = (int) integer(jget(s, "height"));
    double duration = number(jget(s, "duration"));
    if (!(duration > 0)) duration = number(jget(jget(j, "format"), "duration"));
    // its first frame from the file's start, which ffmpeg's -ss counts from (the earliest stream's start_time: a TS
    // file's is its clock's, 1.4 s or hours in); none where ffprobe gives the stream's as "N/A"
    const json& clock = jget(s, "start_time");
    const bool timed = clock.is_number() || (clock.is_string() && clock.get<std::string>() != "N/A");
    if (timed) v.start = number(clock) - number(jget(jget(j, "format"), "start_time"));
    // a TS or PS file: ffmpeg's seek in it lands on the first keyframe after its time (those demuxers know no
    // keyframes), so read_video_frames cuts its frames by their own timestamps
    const std::string format = jstr(jget(j, "format"), "format_name");
    if (timed && (format == "mpegts" || format == "mpeg")) v.clock = number(clock);
    v.fps = rational(jget(s, "avg_frame_rate"));
    if (!(v.fps > 0)) v.fps = rational(jget(s, "r_frame_rate"));
    v.frames = integer(jget(s, "nb_frames"));
    if (v.frames <= 0) {   // a container that does not count them (Matroska, WebM): its packets, a frame each
        const json c = probe({"-count_packets", "-show_entries", "stream=nb_read_packets"});
        const json& cs = jget(c, "streams");
        if (cs.is_array() && !cs.empty()) v.frames = integer(jget(cs[0], "nb_read_packets"));
    }
    if (v.frames <= 0 && duration > 0 && v.fps > 0) v.frames = (int64_t) std::llround(duration * v.fps);
    if (!(v.fps > 0) && v.frames > 0 && duration > 0) v.fps = (double) v.frames / duration;
    if (v.stored_w <= 0 || v.stored_h <= 0 || v.frames <= 0 || !(v.fps > 0))
        throw std::invalid_argument("ffprobe reports no frames, frame rate or size for the video");
    // the displayed size: the pixel aspect ratio (a plausible one) applied to the width; turned as ffmpeg turns the
    // frames by the stream's rotation
    v.shown_w = v.stored_w;
    v.shown_h = v.stored_h;
    if (const std::string sar = jstr(s, "sample_aspect_ratio"); !sar.empty()) {
        int num = 0, den = 0;
        if (std::sscanf(sar.c_str(), "%d:%d", &num, &den) == 2 && num > 0 && den > 0) {
            const double r = (double) num / den;
            if (r >= 0.1 && r <= 10.0) v.shown_w = std::max(1, (int) std::lround(v.stored_w * r));
        }
    }
    // an animation's frames' times: each packet's (a frame each), from the first one's
    if ((format == "gif" || format == "apng") && v.frames > 1) {
        const json packets = probe({"-show_entries", "packet=pts_time,duration_time"});
        const json& ps = jget(packets, "packets");
        double at = 0, t0 = 0;
        for (size_t i = 0; ps.is_array() && i < ps.size(); ++i) {
            const json& pts = jget(ps[i], "pts_time");
            const double d = std::max(0.0, number(jget(ps[i], "duration_time")));
            if (pts.is_string() && pts.get<std::string>() != "N/A") {   // (else the durations' sum)
                if (i == 0) t0 = number(pts);
                at = std::max(at, number(pts) - t0);
            }
            v.starts.push_back(at);
            at += d;
        }
        v.duration = at;
        if (v.starts.size() < 2 || !(v.duration > 0)) {
            v.starts.clear();
            v.duration = 0;
        } else {
            v.frames = (int64_t) v.starts.size();
        }
    }
    int rotation = 0;
    if (const json& sd = jget(s, "side_data_list"); sd.is_array())
        for (const auto& d : sd)
            if (d.is_object() && d.contains("rotation")) rotation = (int) integer(d["rotation"]);
    if (((rotation % 180) + 180) % 180 == 90) {
        std::swap(v.stored_w, v.stored_h);
        std::swap(v.shown_w, v.shown_h);
    }
    return v;
}

FfmpegPicture read_picture(const FfmpegTools& t, const std::string& path, uint64_t max_pixels) {
    // ffprobe: each stream's size and a grid's (a HEIF's or AVIF's tiles: ffprobe 7.0 reports stream groups; an
    // older one, asked again without them, reads no HEIF and no grid)
    const auto probe = [&](const char* entries) {
        json j;
        if (!py_loads(run_output({t.ffprobe, "-v", "error", "-show_entries", entries, "-of", "json", path}, "ffprobe",
                                 "the picture"),
                      j) ||
            !j.is_object())
            throw std::invalid_argument("ffprobe's report on the picture could not be read");
        return j;
    };
    json j;
    try {
        j = probe("stream=width,height:stream_group=type:stream_group_component=width,height");
    } catch (const std::invalid_argument&) {
        j = probe("stream=width,height");
    }
    uint64_t pixels = 0;
    const auto size = [&](const json& o) {
        pixels = std::max(pixels, (uint64_t) std::max<int64_t>(0, integer(jget(o, "width"))) *
                                      (uint64_t) std::max<int64_t>(0, integer(jget(o, "height"))));
    };
    if (const json& ss = jget(j, "streams"); ss.is_array())
        for (const json& st : ss) size(st);
    bool grid = false;
    if (const json& gs = jget(j, "stream_groups"); gs.is_array())
        for (const json& g : gs) {
            grid = grid || jstr(g, "type") == "Tile Grid";
            if (const json& cs = jget(g, "components"); cs.is_array())
                for (const json& c : cs) size(c);
        }
    if (pixels == 0) throw std::invalid_argument("ffprobe finds no picture in it");
    if (pixels > max_pixels)
        throw std::invalid_argument("it has " + std::to_string(pixels) + " pixels, over the limit of " +
                                    std::to_string(max_pixels));
    if (grid) {   // ffmpeg 7.0 to 8.0 read a grid's tiles as streams of their own and decode one of them
        const VersionCheck c = check_version(t.ffmpeg, "ffmpeg");
        if (c.version.older_than(8, 1, 60, 26) || c.version.verdict == FfmpegVersion::older)
            throw std::invalid_argument("it is a grid of tiles (as a phone's HEIF photos are), which ffmpeg assembles "
                                        "from 8.1 on: ffmpeg " +
                                        c.version.word + " (" + t.ffmpeg +
                                        ") would give one tile. Install ffmpeg 8.1 or newer, or name one in the "
                                        "config's vision \"ffmpeg\" (--vision-ffmpeg)");
    }
    // its first frame as PAM (a header that gives the size, then RGBA): a grid's assembled, a rotated one turned
    SpawnOptions o;
    o.args = {t.ffmpeg, "-nostdin",   "-v",   "error", "-i",       path,   "-frames:v", "1",
              "-f",     "image2pipe", "-c:v", "pam",   "-pix_fmt", "rgba", "pipe:1"};
    o.in = SpawnOptions::null;
    o.out = SpawnOptions::pipe;
    o.raw_out = true;
    o.err = SpawnOptions::pipe;
    o.no_window = true;
    std::unique_ptr<Process> p;
    try {
        p = std::make_unique<Process>(o);
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("ffmpeg could not start (") + e.what() + ")");
    }
    std::string header;
    char c = 0;
    while (header.size() < 512 && header.find("ENDHDR\n") == std::string::npos && p->read_raw(&c, 1) == 1) header += c;
    FfmpegPicture pic;
    int depth = 0, maxval = 0;
    std::istringstream in(header);
    for (std::string key; in >> key;) {
        if (key == "WIDTH") in >> pic.w;
        else if (key == "HEIGHT") in >> pic.h;
        else if (key == "DEPTH") in >> depth;
        else if (key == "MAXVAL") in >> maxval;
    }
    const bool shaped = header.rfind("P7\n", 0) == 0 && header.find("ENDHDR\n") != std::string::npos && pic.w > 0 &&
                        pic.h > 0 && depth == 4 && maxval == 255 && (uint64_t) pic.w * (uint64_t) pic.h <= max_pixels;
    if (shaped) {
        pic.rgba.resize((size_t) pic.w * (size_t) pic.h * 4);
        if (p->read_raw(pic.rgba.data(), pic.rgba.size()) != pic.rgba.size()) pic.rgba.clear();
    }
    if (!shaped || pic.rgba.empty()) p->kill();
    const std::optional<int> code = p->wait(30);
    if (!shaped || pic.rgba.empty() || !code || *code != 0) {
        const std::string tail = p->stderr_tail();
        throw std::invalid_argument("ffmpeg could not decode it" + (tail.empty() ? std::string() : ": " + tail));
    }
    return pic;
}

namespace {
/// how far before a part a TS or PS file is sought (VideoInfo::clock): its seek lands on the first keyframe after
/// that, which is before the part where keyframes come at most this far apart (x264's and NVENC's default interval,
/// 250 frames, is 10.4 s at 24 fps, 16.7 s at 15)
constexpr double kSeekBackS = 20;
}   // namespace

size_t read_video_frames(const FfmpegTools& t, const std::string& path, const VideoInfo& info, int64_t first,
                         const std::vector<int64_t>& frames,
                         const std::function<void(size_t, std::vector<uint8_t>&&)>& on_frame, Cancel* cancel) {
    if (frames.empty()) return 0;
#if LAMINA_VISION
    if (info.webp) {   // libwebp's, each frame drawn in turn up to the plan's last
        const std::string bytes = webp_bytes(path);
        vision::WebpFrames webp;
        std::string err;
        if (bytes.empty() || !webp.open((const uint8_t*) bytes.data(), bytes.size(), err))
            throw std::invalid_argument("the video could not be read: " + (err.empty() ? path : err));
        size_t k = 0;
        vision::Rgb rgb;
        for (int64_t i = 0; k < frames.size() && webp.next(rgb, err); ++i) {
            if (cancel != nullptr && cancel->is_set()) throw ClientGone();
            if (i == frames[k] - first) on_frame(k++, std::move(rgb.px));
        }
        if (k == 0) throw std::invalid_argument("the video could not be read: " + err);
        return k;
    }
#endif
    if (const std::string no = version_refusal(t.ffmpeg, "ffmpeg"); !no.empty())
        throw std::invalid_argument("the video could not be read: " + no);
    // the planned frames alone leave the filter graph (its select filter, n counting the decoded frames from `first`),
    // at the probed size, one each, as they come (no frame rate's duplicates); ffmpeg stops after the last
    // the sum in groups of 64 terms: ffmpeg 8's expression parser refuses a chain of 100 or more (a whole film's plan
    // has up to 2,048 frames: 32 groups)
    std::string select = "select=";
    for (size_t k = 0; k < frames.size(); ++k) {
        if (k % 64 == 0) select += k ? "+(" : "(";
        select += (k % 64 ? "+not(n-" : "not(n-") + std::to_string(frames[k] - first) + ")";
        if (k % 64 == 63 || k + 1 == frames.size()) select += ")";
    }
    const std::string scale = "scale=" + std::to_string(info.stored_w) + ":" + std::to_string(info.stored_h);
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency() / 2);   // half the CPU for the rest
    SpawnOptions o;
    o.args = {t.ffmpeg, "-nostdin", "-v", "error", "-threads", std::to_string(threads)};
    std::string cut;
    if (first > 0) {   // (the seek's time is from the file's start: the stream's first frame at info.start)
        const double at = info.start + ((double) first - 0.5) / info.fps;
        char buf[32];
        if (!info.clock) {
            std::snprintf(buf, sizeof buf, "%.6f", at);
            o.args.insert(o.args.end(), {"-ss", buf});
        } else {
            // a TS or PS file, whose seek lands on the first keyframe after its time: sought kSeekBackS earlier, its
            // timestamps kept as the file gives them (-copyts), the frames before `first` cut by them (trim)
            o.args.push_back("-copyts");
            if (at > kSeekBackS) {
                std::snprintf(buf, sizeof buf, "%.6f", at - kSeekBackS);
                o.args.insert(o.args.end(), {"-ss", buf});
            }
            std::snprintf(buf, sizeof buf, "%.6f", *info.clock + ((double) first - 0.5) / info.fps);
            cut = std::string("trim=start=") + buf + ",";
        }
    }
    o.args.insert(o.args.end(), {"-i", path, "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", cut + select + "," + scale,
                                 "-fps_mode", "passthrough", "-frames:v", std::to_string(frames.size()), "-f",
                                 "rawvideo", "-pix_fmt", info.alpha ? "rgba" : "rgb24", "pipe:1"});
    o.in = SpawnOptions::null;
    o.out = SpawnOptions::pipe;
    o.raw_out = true;
    o.err = SpawnOptions::pipe;
    o.no_window = true;
    std::unique_ptr<Process> p;
    try {
        p = std::make_unique<Process>(o);
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("ffmpeg could not start (") + e.what() + ")");
    }
    const size_t pixels = (size_t) info.stored_w * (size_t) info.stored_h, bytes = pixels * (info.alpha ? 4 : 3);
    size_t k = 0;
    for (; k < frames.size(); ++k) {
        if (cancel != nullptr && cancel->is_set()) throw ClientGone();
        std::vector<uint8_t> px(bytes);
        if (p->read_raw(px.data(), bytes) != bytes) break;
        if (info.alpha) {   // (in place: RGB on white)
            vision::on_white(px.data(), pixels, px.data());
            px.resize(pixels * 3);
        }
        on_frame(k, std::move(px));
    }
    const std::optional<int> code = p->wait(k == frames.size() ? 30 : -1);
    if (k == 0 || (code && *code != 0 && k < frames.size())) {
        const std::string tail = p->stderr_tail();
        throw std::invalid_argument("ffmpeg could not decode the video" + (tail.empty() ? std::string() : ": " + tail));
    }
    return k;
}

}   // namespace lamina
