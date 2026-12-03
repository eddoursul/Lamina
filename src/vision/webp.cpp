// src/vision/webp.cpp - see include/lamina/vision/webp.hpp.
#include "lamina/vision/webp.hpp"

#include "src/webp/decode.h"
#include "src/webp/demux.h"

namespace lamina::vision {

bool webp_size(const uint8_t* data, size_t n, int& w, int& h) {
    return is_webp(data, n) && WebPGetInfo(data, n, &w, &h) != 0 && w > 0 && h > 0;
}

WebpFrames::~WebpFrames() {
    if (dec_ != nullptr) WebPAnimDecoderDelete((WebPAnimDecoder*) dec_);
}

bool WebpFrames::open(const uint8_t* data, size_t n, std::string& err) {
    if (dec_ != nullptr) {
        WebPAnimDecoderDelete((WebPAnimDecoder*) dec_);
        dec_ = nullptr;
    }
    durations_.clear();
    if (!is_webp(data, n)) {
        err = "not a WebP file";
        return false;
    }
    WebPAnimDecoderOptions o;
    if (!WebPAnimDecoderOptionsInit(&o)) {
        err = "libwebp's decoder did not start";
        return false;
    }
    o.color_mode = MODE_RGBA;   // (not premultiplied: on_white takes the alpha as it is)
    o.use_threads = 0;
    const WebPData d{data, n};
    auto* dec = WebPAnimDecoderNew(&d, &o);   // (a still picture too: one frame)
    WebPAnimInfo info;
    if (dec == nullptr || !WebPAnimDecoderGetInfo(dec, &info) || info.canvas_width == 0 || info.canvas_height == 0 ||
        info.frame_count == 0) {
        if (dec != nullptr) WebPAnimDecoderDelete(dec);
        err = "a WebP file libwebp does not read (broken, or cut short)";
        return false;
    }
    dec_ = dec;
    w_ = (int) info.canvas_width;
    h_ = (int) info.canvas_height;
    const WebPDemuxer* demux = WebPAnimDecoderGetDemuxer(dec);
    const bool animated = (WebPDemuxGetI(demux, WEBP_FF_FORMAT_FLAGS) & ANIMATION_FLAG) != 0;
    for (uint32_t i = 1; i <= info.frame_count; ++i) {
        WebPIterator it;
        int ms = 0;
        if (WebPDemuxGetFrame(demux, (int) i, &it)) {
            ms = it.duration;
            WebPDemuxReleaseIterator(&it);
        }
        durations_.push_back(!animated ? 0 : ms <= 10 ? 100 : ms);
    }
    return true;
}

bool WebpFrames::next(Rgb& out, std::string& err) {
    auto* dec = (WebPAnimDecoder*) dec_;
    if (dec == nullptr || !WebPAnimDecoderHasMoreFrames(dec)) {
        err = "the WebP file has no more frames";
        return false;
    }
    uint8_t* canvas = nullptr;
    int timestamp = 0;
    if (!WebPAnimDecoderGetNext(dec, &canvas, &timestamp) || canvas == nullptr) {
        err = "a frame of the WebP file could not be decoded";
        return false;
    }
    out.w = w_;
    out.h = h_;
    out.px.resize((size_t) w_ * (size_t) h_ * 3);
    on_white(canvas, (size_t) w_ * (size_t) h_, out.px.data());
    return true;
}

}   // namespace lamina::vision
