// src/server/http_client.hpp - outgoing HTTP(S) requests: image URLs and MCP servers reached by address.
// Windows: WinHTTP (the system's TLS, certificates and proxy settings); elsewhere cpp-httplib (TLS with OpenSSL).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lamina {

inline constexpr const char* kUserAgent = "lamina";   ///< the server's own requests' User-Agent

using HttpHeaders = std::vector<std::pair<std::string, std::string>>;

struct HttpReply {
    int status = 0;
    std::string reason;    ///< the status line's words ("Not Found")
    HttpHeaders headers;   ///< names in lower case, in the order received
    std::string body;      ///< empty when an on_data callback took it
    /// a header's value ("" when absent); `name` in lower case
    std::string header(std::string_view name) const;
};

/// the request could not be made or read (no connection, a timeout, a TLS failure, too large a body)
struct HttpError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// One request; redirects are followed (with the same headers, to any host), but with `follow` false: a redirect is
/// then the reply, its "location" header where it points. `timeout_s` bounds the connection and each read.
/// `max_bytes` > 0: an HttpError once the body is larger. `on_data` takes the body as it arrives (returning false
/// stops reading: the connection is closed, the rest not read) instead of collecting it. A reply of any status is
/// returned (an HTTP error status is not an exception here).
HttpReply http_request(const std::string& method, const std::string& url, const HttpHeaders& headers,
                       const std::string& body, double timeout_s, size_t max_bytes = 0,
                       const std::function<bool(std::string_view)>& on_data = nullptr, bool follow = true);

/// an HTTP date (IMF-fixdate "Sun, 06 Nov 1994 08:49:37 GMT", RFC 850's "Sunday, 06-Nov-94 08:49:37 GMT", asctime's
/// "Sun Nov  6 08:49:37 1994") as seconds since 1970, or none
std::optional<int64_t> http_date(std::string_view text);

/// How long a stored reply may still be used without asking its server again: RFC 9111's freshness as a cache that is
/// not shared reads it, from `headers` (names in lower case: the reply's, or a 304's over the stored ones).
/// Cache-Control's max-age, else Expires less Date (less `now_unix` where there is no Date), less the Age it has; 0
/// for no-cache, no-store, an invalid max-age or Expires (a past one too), or neither given: no heuristic freshness.
double http_fresh_seconds(const HttpHeaders& headers, double now_unix);

}   // namespace lamina
