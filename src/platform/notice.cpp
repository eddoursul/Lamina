// src/platform/notice.cpp - see include/lamina/platform/notice.hpp.
#include "lamina/platform/notice.hpp"

#include <cstdio>
#include <mutex>
#include <utility>

namespace lamina::platform {
namespace {

std::mutex& mu() {
    static std::mutex m;
    return m;
}

std::function<void(const std::string&)>& sink() {
    static std::function<void(const std::string&)> s;
    return s;
}

}   // namespace

void notice(const std::string& text) {
    const std::lock_guard<std::mutex> lk(mu());
    std::fprintf(stderr, "lamina: %s\n", text.c_str());
    std::fflush(stderr);
    if (sink()) sink()(text);
}

void set_notice_sink(std::function<void(const std::string&)> s) {
    const std::lock_guard<std::mutex> lk(mu());
    sink() = std::move(s);
}

}   // namespace lamina::platform
