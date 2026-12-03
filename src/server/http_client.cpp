// src/server/http_client.cpp - outgoing HTTP(S) requests (http_client.hpp).
#include "http_client.hpp"

#include "json.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winhttp.h>
#else
#include <httplib.h>
#endif

namespace lamina {

std::string HttpReply::header(std::string_view name) const {
    for (const auto& [k, v] : headers)
        if (k == name) return v;
    return "";
}

#ifdef _WIN32
namespace {

std::string win_error(const char* what) {
    const DWORD code = GetLastError();
    std::string text;
    if (code == ERROR_WINHTTP_TIMEOUT) text = "timed out";
    else if (code == ERROR_WINHTTP_NAME_NOT_RESOLVED) text = "the server's name could not be resolved";
    else if (code == ERROR_WINHTTP_CANNOT_CONNECT) text = "the connection was refused";
    else if (code == ERROR_WINHTTP_CONNECTION_ERROR) text = "the connection was reset";
    else if (code == ERROR_WINHTTP_SECURE_FAILURE) text = "the TLS connection could not be made";
    else if (code == ERROR_WINHTTP_UNRECOGNIZED_SCHEME || code == ERROR_WINHTTP_INVALID_URL) text = "not a valid URL";
    else text = "error " + std::to_string(code);
    return std::string(what) + ": " + text;
}

struct Handle {
    HINTERNET h = nullptr;
    explicit Handle(HINTERNET x) : h(x) {}
    ~Handle() {
        if (h != nullptr) WinHttpCloseHandle(h);
    }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
};

}   // namespace

HttpReply http_request(const std::string& method, const std::string& url, const HttpHeaders& headers,
                       const std::string& body, double timeout_s, size_t max_bytes,
                       const std::function<bool(std::string_view)>& on_data, bool follow) {
    const std::wstring wurl = widen(url);
    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof uc;
    uc.dwSchemeLength = uc.dwHostNameLength = uc.dwUrlPathLength = uc.dwExtraInfoLength = (DWORD) -1;
    if (!WinHttpCrackUrl(wurl.c_str(), 0, 0, &uc) ||
        (uc.nScheme != INTERNET_SCHEME_HTTP && uc.nScheme != INTERNET_SCHEME_HTTPS))
        throw HttpError("not an http(s) URL: " + url);
    const std::wstring host(uc.lpszHostName, uc.dwHostNameLength);
    const std::wstring path = std::wstring(uc.lpszUrlPath, uc.dwUrlPathLength) +
                              std::wstring(uc.lpszExtraInfo != nullptr ? uc.lpszExtraInfo : L"", uc.dwExtraInfoLength);
    Handle session(
        WinHttpOpen(L"lamina", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0));
    if (session.h == nullptr) throw HttpError(win_error("the request could not be made"));
    const int ms = (int) std::clamp(timeout_s * 1000.0, 1.0, 2.0e9);
    WinHttpSetTimeouts(session.h, ms, ms, ms, ms);
    Handle connection(WinHttpConnect(session.h, host.c_str(), uc.nPort, 0));
    if (connection.h == nullptr) throw HttpError(win_error("the connection failed"));
    Handle request(WinHttpOpenRequest(connection.h, widen(method).c_str(), path.empty() ? L"/" : path.c_str(), nullptr,
                                      WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
                                      uc.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0));
    if (request.h == nullptr) throw HttpError(win_error("the request could not be made"));
    if (!follow) {
        DWORD off = WINHTTP_DISABLE_REDIRECTS;
        WinHttpSetOption(request.h, WINHTTP_OPTION_DISABLE_FEATURE, &off, sizeof off);
    }
    std::wstring head;
    for (const auto& [k, v] : headers) head += widen(k + ": " + v + "\r\n");
    if (!WinHttpSendRequest(request.h, head.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : head.c_str(), (DWORD) -1L,
                            body.empty() ? WINHTTP_NO_REQUEST_DATA : (LPVOID) body.data(), (DWORD) body.size(),
                            (DWORD) body.size(), 0) ||
        !WinHttpReceiveResponse(request.h, nullptr))
        throw HttpError(win_error("the request failed"));
    HttpReply reply;
    DWORD status = 0, size = sizeof status;
    WinHttpQueryHeaders(request.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX,
                        &status, &size, WINHTTP_NO_HEADER_INDEX);
    reply.status = (int) status;
    size = 0;
    WinHttpQueryHeaders(request.h, WINHTTP_QUERY_RAW_HEADERS_CRLF, WINHTTP_HEADER_NAME_BY_INDEX, nullptr, &size,
                        WINHTTP_NO_HEADER_INDEX);
    if (size > 0) {
        std::wstring raw(size / sizeof(wchar_t), L'\0');
        if (WinHttpQueryHeaders(request.h, WINHTTP_QUERY_RAW_HEADERS_CRLF, WINHTTP_HEADER_NAME_BY_INDEX, raw.data(),
                                &size, WINHTTP_NO_HEADER_INDEX)) {
            const std::vector<std::string> lines = split(narrow(raw.c_str()), "\r\n");
            for (size_t i = 0; i < lines.size(); ++i) {
                if (i == 0) {   // the status line: "HTTP/1.1 404 Not Found"
                    const size_t a = lines[0].find(' '), b = a == std::string::npos ? a : lines[0].find(' ', a + 1);
                    if (b != std::string::npos) reply.reason = lines[0].substr(b + 1);
                    continue;
                }
                const size_t colon = lines[i].find(':');
                if (colon == std::string::npos) continue;
                reply.headers.emplace_back(lower(lines[i].substr(0, colon)),
                                           std::string(strip(lines[i].substr(colon + 1))));
            }
        }
    }
    size_t total = 0;
    std::string buf;
    for (;;) {
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(request.h, &avail)) throw HttpError(win_error("the reply could not be read"));
        if (avail == 0) break;
        buf.resize(avail);
        DWORD got = 0;
        if (!WinHttpReadData(request.h, buf.data(), avail, &got))
            throw HttpError(win_error("the reply could not be read"));
        if (got == 0) break;
        total += got;
        if (max_bytes > 0 && total > max_bytes)
            throw HttpError("the reply is larger than " + std::to_string(max_bytes) + " bytes");
        if (on_data) {
            if (!on_data(std::string_view(buf.data(), got))) break;
        } else {
            reply.body.append(buf.data(), got);
        }
    }
    return reply;
}

#else

HttpReply http_request(const std::string& method, const std::string& url, const HttpHeaders& headers,
                       const std::string& body, double timeout_s, size_t max_bytes,
                       const std::function<bool(std::string_view)>& on_data, bool follow) {
    const size_t scheme_end = url.find("://");
    if (scheme_end == std::string::npos) throw HttpError("not an http(s) URL: " + url);
    const size_t path_at = url.find('/', scheme_end + 3);
    const std::string base = url.substr(0, path_at), path = path_at == std::string::npos ? "/" : url.substr(path_at);
    httplib::Client cli(base);
    if (!cli.is_valid()) throw HttpError("not an http(s) URL (or no TLS support in this build): " + url);
    const time_t sec = (time_t) timeout_s;
    const time_t usec = (time_t) ((timeout_s - (double) sec) * 1e6);
    cli.set_connection_timeout(sec, usec);
    cli.set_read_timeout(sec, usec);
    cli.set_write_timeout(sec, usec);
    cli.set_follow_location(follow);
    httplib::Headers h;
    for (const auto& [k, v] : headers) h.emplace(k, v);
    HttpReply reply;
    size_t total = 0;
    bool too_big = false, stopped = false;
    httplib::Request req;
    req.method = method;
    req.path = path;
    req.headers = h;
    req.body = body;
    req.response_handler = [&](const httplib::Response& r) {   // the status and headers, before the body
        reply.status = r.status;
        reply.reason = r.reason;
        reply.headers.clear();   // (a redirect's reply, where one came before it, is not this one's)
        for (const auto& [k, v] : r.headers) reply.headers.emplace_back(lower(k), v);
        return true;
    };
    req.content_receiver = [&](const char* data, size_t n, uint64_t, uint64_t) {
        total += n;
        if (max_bytes > 0 && total > max_bytes) {
            too_big = true;
            return false;
        }
        if (on_data) {
            stopped = !on_data(std::string_view(data, n));
            return !stopped;
        }
        reply.body.append(data, n);
        return true;
    };
    httplib::Result res = cli.send(req);
    if (too_big) throw HttpError("the reply is larger than " + std::to_string(max_bytes) + " bytes");
    // (following redirects, httplib takes a 304 for one and fails it for its missing Location: its status and headers
    // are the reply, a conditional request's "not modified")
    if (!res && !stopped && reply.status != 304)
        throw HttpError("the request failed: " + httplib::to_string(res.error()));
    return reply;
}

#endif

namespace {

/// days from 1970-01-01 to a date of the proleptic Gregorian calendar (Howard Hinnant's days_from_civil)
int64_t days_from_civil(int64_t y, unsigned m, unsigned d) {
    y -= m <= 2;
    const int64_t era = (y >= 0 ? y : y - 399) / 400;
    const auto yoe = (unsigned) (y - era * 400);
    const unsigned doy = (153 * (m > 2 ? m - 3 : m + 9) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + (int64_t) doe - 719468;
}

}   // namespace

std::optional<int64_t> http_date(std::string_view text) {
    static const char* const months[] = {"jan", "feb", "mar", "apr", "may", "jun",
                                         "jul", "aug", "sep", "oct", "nov", "dec"};
    const std::string s(strip(text));
    int d = 0, y = 0, hh = 0, mm = 0, ss = 0;
    char mon[4] = {};
    bool ok = false;
    if (const size_t comma = s.find(','); comma != std::string::npos) {
        const std::string rest = s.substr(comma + 1);
        if (std::sscanf(rest.c_str(), " %d %3s %d %d:%d:%d", &d, mon, &y, &hh, &mm, &ss) == 6) {
            ok = true;   // IMF-fixdate
        } else if (std::sscanf(rest.c_str(), " %d-%3s-%d %d:%d:%d", &d, mon, &y, &hh, &mm, &ss) == 6) {
            ok = true;   // RFC 850's: a two-digit year
            if (y < 100) y += y < 70 ? 2000 : 1900;
        }
    } else if (std::sscanf(s.c_str(), "%*3s %3s %d %d:%d:%d %d", mon, &d, &hh, &mm, &ss, &y) == 6) {
        ok = true;   // asctime's
    }
    if (!ok) return std::nullopt;
    int m = 0;
    for (int k = 0; k < 12; ++k)
        if (lower(mon) == months[k]) m = k + 1;
    if (m == 0 || d < 1 || d > 31 || hh < 0 || hh > 23 || mm < 0 || mm > 59 || ss < 0 || ss > 60 || y < 1970)
        return std::nullopt;
    return days_from_civil(y, (unsigned) m, (unsigned) d) * 86400 + hh * 3600 + mm * 60 + ss;
}

double http_fresh_seconds(const HttpHeaders& headers, double now_unix) {
    std::string cache_control;
    std::optional<std::string> expires, date, age;
    for (const auto& [k, v] : headers) {
        if (k == "cache-control") cache_control += (cache_control.empty() ? "" : ",") + v;
        if (k == "expires" && !expires) expires = v;
        if (k == "date" && !date) date = v;
        if (k == "age" && !age) age = v;
    }
    const auto seconds = [](std::string_view v) -> std::optional<double> {   // a delta-seconds: digits alone
        v = strip(v);
        if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
        if (v.empty() || v.size() > 12 || !std::all_of(v.begin(), v.end(), [](char c) { return c >= '0' && c <= '9'; }))
            return std::nullopt;
        return std::stod(std::string(v));
    };
    std::optional<double> lifetime;
    bool max_age_given = false;
    for (const std::string& part : split(cache_control, ",")) {
        const size_t eq = part.find('=');
        const std::string name = lower(strip(part.substr(0, eq)));
        if (name == "no-cache" || name == "no-store") return 0;
        if (name == "max-age" && !max_age_given) {   // (a second one is ignored, as the first is the reply's)
            max_age_given = true;
            lifetime = eq == std::string::npos ? std::nullopt : seconds(part.substr(eq + 1));
            if (!lifetime) return 0;   // an invalid max-age: stale
        }
    }
    if (!lifetime && expires) {
        const std::optional<int64_t> e = http_date(*expires);
        if (!e) return 0;   // "Expires: 0" and the like: already expired
        const std::optional<int64_t> at = date ? http_date(*date) : std::nullopt;
        lifetime = (double) *e - (at ? (double) *at : now_unix);
    }
    if (!lifetime) return 0;
    const double aged = age ? seconds(*age).value_or(0) : 0;
    return std::max(0.0, *lifetime - aged);
}

}   // namespace lamina
