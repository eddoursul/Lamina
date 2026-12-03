// HTTP dates and a stored reply's freshness (src/server/http_client.hpp: http_date, http_fresh_seconds): the three
// date forms, RFC 9111's max-age, Expires less Date, Age, no-cache and no-store, invalid and missing values; which
// addresses are public (ip_is_public), and a request for public addresses alone refused for a local host before it
// connects (CPU; no request leaves this computer); which hosts to listen on are this computer's alone (net.hpp,
// loopback_host).
#include "check.hpp"
#include "http_client.hpp"
#include "net.hpp"

#include <cstdio>

int main() {
    using lamina::http_date;
    using lamina::http_fresh_seconds;
    using lamina::HttpHeaders;

    // RFC 9110's example date in its three forms: 784111777
    CHECK(http_date("Sun, 06 Nov 1994 08:49:37 GMT") == 784111777);
    CHECK(http_date("Sunday, 06-Nov-94 08:49:37 GMT") == 784111777);
    CHECK(http_date("Sun Nov  6 08:49:37 1994") == 784111777);
    CHECK(http_date("Thu, 26 Feb 2015 14:33:21 GMT") == 1424961201);
    CHECK(http_date("Thu, 29 Feb 2024 00:00:00 GMT") == 1709164800);   // a leap day
    CHECK(http_date("Thu, 01 Jan 1970 00:00:00 GMT") == 0);
    CHECK(!http_date("0"));
    CHECK(!http_date("-1"));
    CHECK(!http_date("Sun, 06 Foo 1994 08:49:37 GMT"));
    CHECK(!http_date("Sun, 32 Nov 1994 08:49:37 GMT"));
    CHECK(!http_date(""));

    const double now = 1.0e9;
    const auto fresh = [&](const HttpHeaders& h) { return http_fresh_seconds(h, now); };
    CHECK(fresh({}) == 0);   // nothing given: ask every time
    CHECK(fresh({{"cache-control", "max-age=3600"}}) == 3600);
    CHECK(fresh({{"cache-control", "public, Max-Age=\"60\""}}) == 60);
    CHECK(fresh({{"cache-control", "max-age=3600"}, {"age", "100"}}) == 3500);
    CHECK(fresh({{"cache-control", "max-age=60"}, {"age", "100"}}) == 0);   // older than its life
    CHECK(fresh({{"cache-control", "no-cache, max-age=3600"}}) == 0);
    CHECK(fresh({{"cache-control", "max-age=3600"}, {"cache-control", "no-store"}}) == 0);
    CHECK(fresh({{"cache-control", "max-age=abc"}}) == 0);
    CHECK(fresh({{"cache-control", "s-maxage=3600"}}) == 0);   // a shared cache's
    CHECK(fresh({{"cache-control", "max-age=31536000, immutable"}}) == 31536000);
    // Expires: less Date, else less now; max-age over it; an invalid or past one is expired
    CHECK(fresh({{"date", "Sun, 06 Nov 1994 08:49:37 GMT"}, {"expires", "Sun, 06 Nov 1994 09:49:37 GMT"}}) == 3600);
    CHECK(http_date("Sun, 09 Sep 2001 01:46:40 GMT") == 1000000000);   // `now`
    CHECK(fresh({{"expires", "Sun, 09 Sep 2001 01:46:40 GMT"}}) == 0);
    CHECK(fresh({{"expires", "Sun, 09 Sep 2001 02:46:40 GMT"}}) == 3600);
    CHECK(fresh({{"expires", "0"}}) == 0);
    CHECK(fresh({{"date", "Sun, 06 Nov 1994 09:49:37 GMT"}, {"expires", "Sun, 06 Nov 1994 08:49:37 GMT"}}) == 0);
    CHECK(fresh({{"cache-control", "max-age=10"}, {"expires", "Sun, 09 Sep 2001 02:46:40 GMT"}}) == 10);
    CHECK(fresh({{"date", "Sun, 06 Nov 1994 08:49:37 GMT"},
                 {"expires", "Sun, 06 Nov 1994 09:49:37 GMT"},
                 {"age", "600"}}) == 3000);

    using lamina::ip_is_public;
    for (const char* pub : {"8.8.8.8", "1.1.1.1", "172.32.0.1", "100.128.0.1", "192.169.0.1", "2001:4860:4860::8888",
                            "::ffff:8.8.8.8", "64:ff9b::808:808"})
        CHECK(ip_is_public(pub));
    for (const char* own : {"127.0.0.1",
                            "127.1.2.3",
                            "0.0.0.0",
                            "10.1.2.3",
                            "172.16.0.1",
                            "172.31.255.255",
                            "192.168.1.20",
                            "169.254.169.254",
                            "100.64.0.1",
                            "192.0.0.8",
                            "198.18.0.1",
                            "224.0.0.1",
                            "255.255.255.255",
                            "::",
                            "::1",
                            "fe80::1",
                            "fec0::1",
                            "fc00::1",
                            "fd12:3456::1",
                            "ff02::1",
                            "::ffff:127.0.0.1",
                            "::ffff:192.168.0.1",
                            "64:ff9b::a00:1",
                            "::127.0.0.1",
                            "fe80::1%eth0",
                            "localhost",
                            "",
                            "not an address"})
        CHECK(!ip_is_public(own));
    // refused before a connection is made (nothing listens on port 9 here, and nothing is asked)
    for (const char* url : {"http://127.0.0.1:9/x.png", "http://[::1]:9/x.png", "http://localhost:9/x.png",
                            "https://user@10.0.0.1:9/x.png", "http://169.254.169.254/latest/meta-data/"}) {
        bool refused = false;
        try {
            lamina::http_request("GET", url, {}, "", 1, 0, nullptr, true, true);
        } catch (const lamina::HttpNotPublic&) {
            refused = true;
        } catch (const lamina::HttpError&) {}
        CHECK(refused);
    }
    bool bad = false;   // a URL that is no http(s) one stays HttpError
    try {
        lamina::http_request("GET", "ftp://example.com/x", {}, "", 1, 0, nullptr, true, true);
    } catch (const lamina::HttpNotPublic&) {
    } catch (const lamina::HttpError&) {
        bad = true;
    }
    CHECK(bad);

    for (const char* own : {"127.0.0.1", "127.0.0.2", "127.255.255.254", "localhost", "LocalHost", "::1", "[::1]",
                            "0:0:0:0:0:0:0:1", "::ffff:127.0.0.1"})
        CHECK(lamina::loopback_host(own));
    for (const char* beyond : {"0.0.0.0", "::", "[::]", "192.168.1.20", "10.0.0.1", "128.0.0.1", "::2", "fe80::1",
                               "::ffff:10.0.0.1", "my-pc", "my-pc.local", "localhost.example.com", ""})
        CHECK(!lamina::loopback_host(beyond));
    if (fails) return 1;
    std::printf("http_fresh_test: ok\n");
    return 0;
}
