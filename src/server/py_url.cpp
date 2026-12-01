// src/server/py_url.cpp - urllib.parse's splitting, joining and unquoting, as CPython 3.12 does them
#include "py_url.hpp"

#include "py_value.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lamina::py::url {

namespace {
constexpr std::string_view kUsesRelative[] = {"",      "ftp",   "http",  "gopher",  "nntp",     "imap", "wais",
                                              "file",  "https", "shttp", "mms",     "prospero", "rtsp", "rtsps",
                                              "rtspu", "sftp",  "svn",   "svn+ssh", "ws",       "wss"};
constexpr std::string_view kUsesNetloc[] = {"",     "ftp",   "http",    "gopher", "nntp",  "telnet",       "imap",
                                            "wais", "file",  "mms",     "https",  "shttp", "snews",        "prospero",
                                            "rtsp", "rtsps", "rtspu",   "rsync",  "svn",   "svn+ssh",      "sftp",
                                            "nfs",  "git",   "git+ssh", "ws",     "wss",   "itms-services"};
constexpr std::string_view kUsesParams[] = {"",     "ftp",   "hdl",   "prospero", "http", "imap", "https", "shttp",
                                            "rtsp", "rtsps", "rtspu", "sip",      "sips", "mms",  "sftp",  "tel"};

template <size_t N> bool in(std::string_view s, const std::string_view (&list)[N]) {
    return std::find(std::begin(list), std::end(list), s) != std::end(list);
}

struct Parse {
    std::string scheme, netloc, path, params, query, fragment;
};

bool scheme_char(char c) {
    return is_ascii_letter((unsigned char) c) || is_digit((unsigned char) c) || c == '+' || c == '-' || c == '.';
}

/// ipaddress.IPv4Address(s) takes it: four decimal octets, 0..255, no leading zero
bool ipv4_ok(std::string_view s) {
    if (s.empty() || s.find('/') != npos) return false;
    size_t octets = 0;
    for (size_t at = 0;;) {
        const size_t dot = s.find('.', at);
        const std::string_view o = s.substr(at, dot == npos ? npos : dot - at);
        if (o.empty() || o.size() > 3 || (o.size() > 1 && o[0] == '0') ||
            !std::all_of(o.begin(), o.end(), [](char c) { return c >= '0' && c <= '9'; }) ||
            std::stoi(std::string(o)) > 255)
            return false;
        ++octets;
        if (dot == npos) break;
        at = dot + 1;
    }
    return octets == 4;
}

/// ipaddress.IPv6Address(s) takes it: its %scope, at most 45 characters, hextets with at most one '::', an IPv4 tail
bool ipv6_ok(std::string_view s) {
    if (s.find('/') != npos) return false;
    if (const size_t pct = s.find('%'); pct != npos) {
        const std::string_view scope = s.substr(pct + 1);
        if (scope.empty() || scope.find('%') != npos) return false;
        s = s.substr(0, pct);
    }
    if (s.empty() || s.size() > 45) return false;
    std::vector<std::string_view> parts;
    for (size_t at = 0;;) {
        const size_t c = s.find(':', at);
        parts.push_back(s.substr(at, c == npos ? npos : c - at));
        if (c == npos) break;
        at = c + 1;
    }
    if (parts.size() < 3) return false;
    if (parts.back().find('.') != npos) {   // two hextets' worth
        if (!ipv4_ok(parts.back())) return false;
        parts.back() = "0";
        parts.push_back("0");
    }
    if (parts.size() > 9) return false;
    size_t skip = npos;
    for (size_t i = 1; i + 1 < parts.size(); ++i)
        if (parts[i].empty()) {
            if (skip != npos) return false;
            skip = i;
        }
    size_t hi = parts.size(), lo = 0;
    if (skip != npos) {
        hi = skip;
        lo = parts.size() - skip - 1;
        if (parts.front().empty() && --hi != 0) return false;
        if (parts.back().empty() && --lo != 0) return false;
        if (hi + lo > 7) return false;
    } else if (parts.size() != 8 || parts.front().empty() || parts.back().empty()) {
        return false;
    }
    auto hextet = [](std::string_view h) {
        return !h.empty() && h.size() <= 4 && std::all_of(h.begin(), h.end(), [](char c) {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        });
    };
    for (size_t i = 0; i < hi; ++i)
        if (!hextet(parts[i])) return false;
    for (size_t i = parts.size() - lo; i < parts.size(); ++i)
        if (!hextet(parts[i])) return false;
    return true;
}

/// urllib.parse._check_bracketed_netloc and _check_bracketed_host: an IPv6 or IPvFuture host in the brackets
void check_bracketed_netloc(const std::string& netloc) {
    const size_t at = netloc.rfind('@');
    const std::string hp = at == npos ? netloc : netloc.substr(at + 1);
    std::string host;
    if (const size_t br = hp.find('['); br != npos) {
        if (br > 0) raise("ValueError", "Invalid IPv6 URL");
        const std::string bracketed = hp.substr(br + 1);
        const size_t close = bracketed.find(']');
        host = bracketed.substr(0, close);
        if (close != npos && close + 1 < bracketed.size() && bracketed[close + 1] != ':')
            raise("ValueError", "Invalid IPv6 URL");
    } else {
        host = hp.substr(0, hp.find(':'));
    }
    if (!host.empty() && host[0] == 'v') {   // re.match(r"\Av[a-fA-F0-9]+\..+\Z", host)
        size_t k = 1;
        while (k < host.size() && std::isxdigit((unsigned char) host[k])) ++k;
        if (k == 1 || k + 1 >= host.size() || host[k] != '.' || host.find('\n', k + 1) != npos)
            raise("ValueError", "IPvFuture address is invalid");
    } else if (ipv4_ok(host)) {
        raise("ValueError", "An IPv4 address cannot be in brackets");
    } else if (!ipv6_ok(host)) {
        raise("ValueError", repr(Val::str(host)) + " does not appear to be an IPv4 or IPv6 address");
    }
}

/// urllib.parse._checknetloc: a character whose NFKC form holds / ? # @ : is refused (the characters: Python 3.12's
/// unicodedata, Unicode 15.0; composition never makes those)
void check_netloc(const std::string& netloc) {
    static constexpr uint32_t kExpands[] = {0x2047, 0x2048, 0x2049, 0x2100, 0x2101, 0x2105, 0x2106,
                                            0x2A74, 0xFE13, 0xFE16, 0xFE55, 0xFE56, 0xFE5F, 0xFE6B,
                                            0xFF03, 0xFF0F, 0xFF1A, 0xFF1F, 0xFF20};
    if (std::all_of(netloc.begin(), netloc.end(), [](char c) { return (unsigned char) c < 0x80; })) return;
    for (const uint32_t c : code_points(netloc))
        if (std::binary_search(std::begin(kExpands), std::end(kExpands), c))
            raise("ValueError", "netloc '" + netloc + "' contains invalid characters under NFKC normalization");
}
}   // namespace

Split urlsplit(std::string url, std::string scheme) {
    size_t k = 0;
    while (k < url.size() && (unsigned char) url[k] <= 0x20) ++k;
    url.erase(0, k);
    for (const char bad : {'\t', '\r', '\n'}) url.erase(std::remove(url.begin(), url.end(), bad), url.end());
    Split out;
    const size_t i = url.find(':');
    if (i != npos && i > 0 && is_ascii_letter((unsigned char) url[0]) &&
        std::all_of(url.begin(), url.begin() + (std::ptrdiff_t) i, scheme_char)) {
        scheme = lower(url.substr(0, i));
        url.erase(0, i + 1);
    }
    out.scheme = scheme;
    if (url.compare(0, 2, "//") == 0) {
        size_t delim = url.size();
        for (const char c : {'/', '?', '#'}) {
            const size_t w = url.find(c, 2);
            if (w != npos) delim = std::min(delim, w);
        }
        out.netloc = url.substr(2, delim - 2);
        url.erase(0, delim);
        if ((out.netloc.find('[') != npos) != (out.netloc.find(']') != npos)) raise("ValueError", "Invalid IPv6 URL");
        if (out.netloc.find('[') != npos) check_bracketed_netloc(out.netloc);
    }
    if (const size_t h = url.find('#'); h != npos) {
        out.fragment = url.substr(h + 1);
        url.resize(h);
    }
    if (const size_t q = url.find('?'); q != npos) {
        out.query = url.substr(q + 1);
        url.resize(q);
    }
    out.path = url;
    check_netloc(out.netloc);
    return out;
}

std::string urlunsplit(const Split& p) {
    std::string url = p.path;
    if (!p.netloc.empty()) {
        if (!url.empty() && url[0] != '/') url = "/" + url;
        url = "//" + p.netloc + url;
    } else if (url.compare(0, 2, "//") == 0) {
        url = "//" + url;
    } else if (!p.scheme.empty() && in(p.scheme, kUsesNetloc) && (url.empty() || url[0] == '/')) {
        url = "//" + url;
    }
    if (!p.scheme.empty()) url = p.scheme + ":" + url;
    if (!p.query.empty()) url += "?" + p.query;
    if (!p.fragment.empty()) url += "#" + p.fragment;
    return url;
}

namespace {
Parse urlparse(const std::string& url, const std::string& scheme = "") {
    Split s = urlsplit(url, scheme);
    Parse out{s.scheme, s.netloc, s.path, "", s.query, s.fragment};
    if (in(s.scheme, kUsesParams) && s.path.find(';') != npos) {
        const size_t i = s.path.find('/') != npos ? s.path.find(';', s.path.rfind('/')) : s.path.find(';');
        if (i != npos) {
            out.params = s.path.substr(i + 1);
            out.path = s.path.substr(0, i);
        }
    }
    return out;
}

std::string urlunparse(const Parse& p) {
    return urlunsplit({p.scheme, p.netloc, p.params.empty() ? p.path : p.path + ";" + p.params, p.query, p.fragment});
}
}   // namespace

std::string urljoin(const std::string& base, const std::string& url) {
    if (base.empty()) return url;
    if (url.empty()) return base;
    const Parse b = urlparse(base);
    Parse u = urlparse(url, b.scheme);
    if (u.scheme != b.scheme || !in(u.scheme, kUsesRelative)) return url;
    if (in(u.scheme, kUsesNetloc)) {
        if (!u.netloc.empty()) return urlunparse(u);
        u.netloc = b.netloc;
    }
    if (u.path.empty() && u.params.empty()) {
        u.path = b.path;
        u.params = b.params;
        if (u.query.empty()) u.query = b.query;
        return urlunparse(u);
    }
    std::vector<std::string> base_parts = split(b.path, "/");
    if (!base_parts.back().empty()) base_parts.pop_back();
    std::vector<std::string> segments;
    if (u.path[0] == '/') {
        segments = split(u.path, "/");
    } else {
        segments = base_parts;
        for (std::string& x : split(u.path, "/")) segments.push_back(std::move(x));
        if (segments.size() > 2) {   // no empty segments but the first and the last
            std::vector<std::string> kept{segments.front()};
            for (size_t k = 1; k + 1 < segments.size(); ++k)
                if (!segments[k].empty()) kept.push_back(segments[k]);
            kept.push_back(segments.back());
            segments = std::move(kept);
        }
    }
    std::vector<std::string> resolved;
    for (const std::string& seg : segments) {
        if (seg == "..") {
            if (!resolved.empty()) resolved.pop_back();
        } else if (seg != ".") {
            resolved.push_back(seg);
        }
    }
    if (segments.back() == "." || segments.back() == "..") resolved.push_back("");
    u.path = joined(resolved, "/");
    if (u.path.empty()) u.path = "/";
    return urlunparse(u);
}

std::pair<std::string, std::string> urldefrag(const std::string& url) {
    if (url.find('#') == npos) return {url, ""};
    Parse p = urlparse(url);
    std::string frag = std::move(p.fragment);
    p.fragment.clear();
    return {urlunparse(p), frag};
}

std::string unquote(const std::string& s) {
    if (s.find('%') == npos) return s;
    return sanitized(unquote_to_bytes(s));
}

}   // namespace lamina::py::url
