// src/server/py_url.hpp - the parts of Python's urllib.parse that schema references use: urlsplit and urlunsplit
// (with CPython 3.12's netloc checks), urljoin, urldefrag and unquote.
#pragma once

#include <string>
#include <utility>

namespace lamina::py::url {

struct Split {
    std::string scheme, netloc, path, query, fragment;
};

Split urlsplit(std::string url, std::string scheme = "");

std::string urlunsplit(const Split& p);

std::string urljoin(const std::string& base, const std::string& url);

std::pair<std::string, std::string> urldefrag(const std::string& url);

/// urllib.parse.unquote: %XX as bytes, decoded as UTF-8 (an invalid byte as U+FFFD)
std::string unquote(const std::string& s);

}   // namespace lamina::py::url
