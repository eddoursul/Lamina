// HTTP dates and a stored reply's freshness (src/server/http_client.hpp: http_date, http_fresh_seconds): the three
// date forms, RFC 9111's max-age, Expires less Date, Age, no-cache and no-store, invalid and missing values (CPU).
#include "check.hpp"
#include "http_client.hpp"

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
    if (fails) return 1;
    std::printf("http_fresh_test: ok\n");
    return 0;
}
