// include/lamina/vision/webp.hpp - WebP pictures through libwebp's decoder (third_party/libwebp): a still one, and an
// animated one frame by frame, each drawn onto its canvas as browsers draw it (its blending and disposal, a canvas
// that starts transparent), its transparent parts on white (image.hpp's on_white).
#pragma once

#include "lamina/vision/image.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lamina::vision {

/// Whether `data` begins as a WebP file does: "RIFF", its size, "WEBP".
inline bool is_webp(const uint8_t* data, size_t n) {
    return n >= 12 && data[0] == 'R' && data[1] == 'I' && data[2] == 'F' && data[3] == 'F' && data[8] == 'W' &&
           data[9] == 'E' && data[10] == 'B' && data[11] == 'P';
}

/// A WebP file's canvas from its header alone (an animation's whole canvas); false when it is not a WebP file
/// libwebp reads.
bool webp_size(const uint8_t* data, size_t n, int& w, int& h);

/// A WebP file's frames in order: a still picture's one, an animation's each as it is shown.
class WebpFrames {
public:
    WebpFrames() = default;
    WebpFrames(const WebpFrames&) = delete;
    WebpFrames& operator=(const WebpFrames&) = delete;
    ~WebpFrames();
    /// `data` (held by the caller while this reads it) opened at its first frame; false with `err` when libwebp does
    /// not read it
    bool open(const uint8_t* data, size_t n, std::string& err);
    int width() const { return w_; }
    int height() const { return h_; }
    int frames() const { return (int) durations_.size(); }
    /// Each frame's time on screen in milliseconds, as browsers show it: one stored as 10 ms or less is shown for
    /// 100 ms (Chromium's and Firefox's rule, ffmpeg's for a GIF's), a still picture's one frame 0.
    const std::vector<int>& durations() const { return durations_; }
    /// The next frame, its canvas as RGB on white; false with `err` past the last or when a frame cannot be decoded.
    bool next(Rgb& out, std::string& err);

private:
    void* dec_ = nullptr;   // WebPAnimDecoder
    int w_ = 0, h_ = 0;
    std::vector<int> durations_;
};

}   // namespace lamina::vision
