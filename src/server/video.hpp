// src/server/video.hpp - a request's video through ffmpeg's programs: its file, its stream's facts, its frames.
//
// A video (a data: URL, an http(s) URL, a local file or a file:// URL) is a file ffmpeg reads: a local file in place,
// the others' bytes in a temporary file (of the vision section's "temp_dir" where it names one, else of the image
// encoder's directory), an http(s) URL's streamed into one of the temporary folder as they arrive where one is named
// (download_video).  ffprobe gives its first video stream's
// frames, frame rate and displayed size (the pixel aspect ratio and the rotation applied); ffmpeg decodes it once and
// hands over only the frames a plan names (its select filter: the others are decoded and dropped, never converted), as
// RGB bytes at the stored size, rotated as ffmpeg rotates by default, a stream with alpha (a GIF's, an APNG's, a
// video's with an alpha plane) read as RGBA and put on white as pictures are (vision::on_white).  The programs: the
// vision section's "ffmpeg" and "ffprobe" (their paths; ffprobe beside a named ffmpeg where it names none), else those
// on the PATH; ffmpeg 5.1 or newer (its -fps_mode, ffprobe's stream_side_data), each one's -version read before its
// first run.
#pragma once

#include "http_client.hpp"
#include "sync.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace lamina {

inline constexpr int kVideoFetchTimeoutS = 600;   ///< a video URL's download: its connection and each read
/// what a picture's or video's URL refused for its host's address adds (HttpNotPublic's text before it)
inline constexpr const char* kPrivateUrlsHint =
    "; this server fetches pictures and videos from such addresses only with --media-allow-private-urls (the "
    "config's \"media_allow_private_urls\")";

/// ffmpeg and ffprobe, or why there are none
struct FfmpegTools {
    std::string ffmpeg, ffprobe, why;
    bool ok() const { return why.empty(); }
};
/// `ffmpeg`, `ffprobe`: the vision section's ("": ffprobe beside a named ffmpeg, else the PATH's)
FfmpegTools find_ffmpeg(const std::string& ffmpeg, const std::string& ffprobe);

/// ffmpeg's or ffprobe's -version report read: its version's word ("7.1.1", "n7.1", "4.4.2-0ubuntu0.22.04.1",
/// "N-118000-g1a2b3c4d5e", "2024-12-16-git-d2096679d5-full_build-www.gyan.dev") and whether it is 5.1 or newer: a
/// release by its number, another build (git's) by its libavutil, 57.28 being 5.1's; unknown when it names neither
struct FfmpegVersion {
    enum Verdict { unknown, older, recent };
    std::string word;
    Verdict verdict = unknown;
    int major = -1, minor = -1;           ///< a release's number (-1: the word names none)
    int lib_major = -1, lib_minor = -1;   ///< its libavutil's (-1: none)
    /// whether it is known to be older than release major.minor, whose libavutil is lib_major.lib_minor (a release by
    /// its number, another build by its libavutil; neither known: false)
    bool older_than(int major, int minor, int lib_major, int lib_minor) const;
};
FfmpegVersion ffmpeg_version(const std::string& report);

/// A picture's first frame decoded by ffmpeg (the formats neither stb_image, libwebp nor Windows' codecs read: TIFF,
/// AVIF, HEIF, ...) as RGBA, w x h; a HEIF's or AVIF's grid of tiles assembled (ffprobe 7.0 reports the grid; ffmpeg
/// assembles it from 8.1 on, an older one is refused for such a picture: it would give one tile).  Its size is
/// ffprobe's first, refused over `max_pixels` before ffmpeg decodes it.  std::invalid_argument with the reason when
/// ffmpeg or ffprobe does not read it.
struct FfmpegPicture {
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;
};
FfmpegPicture read_picture(const FfmpegTools& t, const std::string& path, uint64_t max_pixels);

/// a picture's or video's file that this server does not read: none at that path (or none it can open), a path it may
/// not read (local files refused, outside --media-path, a network share's off Windows, a device's), an upload it no
/// longer has; what() says which
struct MediaUnreadable : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

/// the file ffmpeg reads: a local file, or a temporary copy of a URL's bytes (removed with this)
struct VideoFile {
    std::string path;
    std::string key;       ///< 32 hex digits: the bytes' SHA-256, or a local file's path, size and time
    uintmax_t bytes = 0;   ///< its size (0: not known, its rows the cache's alone)
    bool temporary = false;
    std::shared_ptr<void> pin;   ///< an upload's or the cache folder's file: held from pruning while this lasts
    VideoFile() = default;
    VideoFile(const VideoFile&) = delete;
    VideoFile& operator=(const VideoFile&) = delete;
    ~VideoFile();
};
/// `source` (a data: URL, a local file or a file:// URL; `is_bytes`: the video's bytes themselves) as such a file;
/// std::invalid_argument when it cannot be read (MediaUnreadable: no file there)
std::shared_ptr<VideoFile> open_video(const std::string& source, bool is_bytes, const std::string& dir);

/// a video URL's download: its server's reply (status and headers; a 304's has no file) and the file
struct VideoDownload {
    HttpReply reply;
    std::shared_ptr<VideoFile> file;
};
/// An http(s) URL's video, its GET carrying `validators` (a conditional request's If-None-Match and If-Modified-Since),
/// at most `max_bytes`: held in RAM until it is whole, then a temporary file of `dir` as a data: URL's bytes are
/// (`stream_dir` empty), or streamed into a temporary file of `stream_dir` and hashed as it arrives.  Its key: the
/// bytes' hash, either way.  `public_only`: its host (and each redirect's) a public address (http_request).
/// std::invalid_argument when it cannot be read, is larger, or its host is refused.
VideoDownload download_video(const std::string& url, const HttpHeaders& validators, uint64_t max_bytes,
                             const std::string& dir, const std::string& stream_dir, bool public_only = true);

/// what ffprobe reports of the first video stream
struct VideoInfo {
    int64_t frames = 0;               ///< the frames it decodes to (the container's count, else its packets')
    double fps = 0;                   ///< its average frame rate
    double start = 0;                 ///< its first frame's offset from the file's start (an edit list's, a stream's)
    int stored_w = 0, stored_h = 0;   ///< a decoded frame's size, rotated
    int shown_w = 0, shown_h = 0;     ///< its displayed size (the pixel aspect ratio applied)
    bool alpha = false;               ///< its pixel format has alpha (read as RGBA, put on white)
    /// a TS or PS file's: its first frame's timestamp as the file gives it (its start_time), by which its frames are
    /// cut after a seek (ffmpeg's seek there lands on the first keyframe after its time: those demuxers know none)
    std::optional<double> clock;
    /// An animation's (a GIF's, an APNG's, an animated WebP's, of more than one frame) frames' starts in seconds,
    /// ascending from 0, and its whole length: it is planned by time (vision::animation_stream), not by its frames'
    /// positions at their average rate as a video is.  Empty for a video.
    std::vector<double> starts;
    double duration = 0;
    bool webp = false;   ///< a WebP file: libwebp reads it (vision::WebpFrames), not ffmpeg
};
/// whether ffmpeg's pixel format `pix_fmt` ("rgba", "bgra", "pal8", "yuva420p", "gbrap", "ya8", ...) has alpha
bool pixel_format_alpha(const std::string& pix_fmt);
/// std::invalid_argument when ffprobe cannot read it as a video, or is older than 5.1.  A WebP file is libwebp's: its
/// canvas and its frames' times as browsers show them (WebpFrames); a GIF's or APNG's frames' times are ffprobe's
/// packets' (ffmpeg's GIF reader shows a delay under 0.02 s as 0.1 s, as browsers do).
VideoInfo probe_video(const FfmpegTools& t, const std::string& path);

/// The frames `frames` (ascending, distinct indices, none before `first`) decoded, each to `on_frame(k, rgb)` in
/// order (k: its place in `frames`; rgb: stored_w x stored_h x 3 bytes) -> how many there were: fewer where the stream
/// ends before the count its container gave (at least one). A `first` over 0 is sought to, by its time at the average
/// rate after the stream's start (half a frame early: the frame at or after it, as ffmpeg's accurate seek decodes from
/// the keyframe before; ffmpeg's -ss counts from the file's start_time, the earliest stream's, so the stream's own
/// offset from it is added: VideoInfo::start). A TS or PS file (VideoInfo::clock) is sought 20 s earlier and its
/// frames before `first` cut by their timestamps.
/// std::invalid_argument when ffmpeg fails or is older than 5.1; ClientGone when `cancel` is set.
size_t read_video_frames(const FfmpegTools& t, const std::string& path, const VideoInfo& info, int64_t first,
                         const std::vector<int64_t>& frames,
                         const std::function<void(size_t, std::vector<uint8_t>&&)>& on_frame, Cancel* cancel);

}   // namespace lamina
