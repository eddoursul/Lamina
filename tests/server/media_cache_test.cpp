// The cache folder of pictures and videos by their hash (src/server/media_cache.hpp): bytes kept and found by their id,
// a reference that is no id refused, a file over the folder's size not kept, the least recently used pruned first (a
// file found counts as used; one this process still reads stays), a temporary file taken in, a URL's record kept
// without its URL's text, a half-written file of an ended server removed, the folder's other files left alone.
// (CPU only: a folder under the system's temporary one.)
#include "check.hpp"
#include "json.hpp"
#include "media_cache.hpp"
#include "process.hpp"
#include "sha256.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using lamina::MediaCache;

namespace {

std::string id_of(const std::string& bytes) { return lamina::sha256_hex(bytes).substr(0, 32); }

void write(const fs::path& p, const std::string& text) { std::ofstream(p, std::ios::binary) << text; }

std::string read(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), {});
}

/// the file's time set `seconds` before now
void age(const std::string& path, int seconds) {
    fs::last_write_time(lamina::u8_path(path), fs::file_time_type::clock::now() - std::chrono::seconds(seconds));
}

bool there(const std::string& path) { return !path.empty() && fs::is_regular_file(lamina::u8_path(path)); }

}   // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / ("media_cache_test-" + lamina::random_hex(8));
    const fs::path dir = root / "cache";
    std::string err;

    CHECK(MediaCache::is_id("0123456789abcdef0123456789abcdef"));
    CHECK(!MediaCache::is_id("0123456789ABCDEF0123456789abcdef"));
    CHECK(!MediaCache::is_id("0123456789abcdef"));
    CHECK(!MediaCache::is_id("../../../../../../../../etc/passwd"));
    bool threw = false;
    try {
        MediaCache none(lamina::u8_str(dir), 0);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);

    std::set<std::string> busy;
    {
        MediaCache mc(lamina::u8_str(dir) + "/", 100, [&](const std::string& f) { return busy.count(f) > 0; });
        CHECK(fs::is_directory(dir));                      // (made, a trailing separator its folder's)
        write(dir / "notes.txt", std::string(500, 'n'));   // the folder's own files: never counted, never removed
        write(dir / "0123456789ABCDEF0123456789ABCDEF", std::string(500, 'u'));

        const std::string a(40, 'a'), b(40, 'b'), c(40, 'c'), d(40, 'd');
        const std::string pa = mc.put(id_of(a), a, err);
        CHECK(there(pa) && read(lamina::u8_path(pa)) == a);
        CHECK(mc.find(id_of(a)) == pa);
        CHECK(mc.put(id_of(a), a, err) == pa);   // the same bytes: the one file
        CHECK(mc.find(id_of("x")).empty());
        CHECK(mc.find("../notes.txt").empty() && mc.find("notes.txt").empty());
        CHECK(mc.put("../x", a, err).empty());
        CHECK(mc.put(id_of(std::string(101, 'z')), std::string(101, 'z'), err).empty() && err.find("larger") == 0);

        const std::string pb = mc.put(id_of(b), b, err);
        age(pa, 30);
        age(pb, 20);
        CHECK(mc.find(id_of(a)) == pa);                    // used: the most recently
        const std::string pc = mc.put(id_of(c), c, err);   // 120 bytes: the least recently used (b) leaves
        CHECK(there(pa) && !there(pb) && there(pc));
        CHECK(mc.usage().files == 2 && mc.usage().bytes == 80);

        age(pa, 20);
        age(pc, 10);
        busy.insert(pa);   // a request reads it: the next oldest leaves in its place
        const std::string pd = mc.put(id_of(d), d, err);
        CHECK(there(pa) && !there(pc) && there(pd));
        busy.clear();

        // a temporary file taken in: moved, then found; one over the size stays where it was
        const fs::path tmp = root / "download.bin";
        write(tmp, b);
        age(pa, 20);
        const std::string taken = mc.adopt(id_of(b), lamina::u8_str(tmp), err);
        CHECK(there(taken) && mc.find(id_of(b)) == taken && !fs::exists(tmp));
        CHECK(!there(pa) && there(pd));   // (120 bytes: a, the oldest, left)
        write(tmp, std::string(101, 'y'));
        CHECK(mc.adopt(id_of(std::string(101, 'y')), lamina::u8_str(tmp), err).empty() && fs::exists(tmp));

        // a URL's record: its download's id and validators, found by the URL, which is not written
        const std::string url = "https://example.com/v.mp4?token=secret";
        MediaCache::UrlRecord r{id_of(d), "\"e1\"", "Wed, 02 Dec 2026 10:00:00 GMT", "max-age=60", "", 1.8e9};
        mc.put_url(url, r);
        const auto back = mc.url(url);
        CHECK(back && back->key == r.key && back->etag == r.etag && back->modified == r.modified &&
              back->cache_control == r.cache_control && back->fresh_until == r.fresh_until);
        CHECK(!mc.url("https://example.com/other.mp4"));
        const fs::path rec = dir / (id_of(url) + ".url");
        CHECK(fs::exists(rec) && read(rec).find("secret") == std::string::npos);
        // a later download's record in its place; while another reader holds it open (a server sharing the folder),
        // Windows refuses the rename over it: the record it holds stays, no half-written file is left, and a file
        // found while held is still found
        MediaCache::UrlRecord r2 = r;
        r2.etag = "\"e2\"";
        mc.put_url(url, r2);
        CHECK(mc.url(url) && mc.url(url)->etag == r2.etag);
        {
            std::ifstream held(rec, std::ios::binary);
            std::ifstream held_media(lamina::u8_path(pd), std::ios::binary);
            MediaCache::UrlRecord r3 = r;
            r3.etag = "\"e3\"";
            mc.put_url(url, r3);
            const auto now = mc.url(url);
#ifdef _WIN32
            CHECK(now && now->etag == r2.etag);
#else
            CHECK(now && now->etag == r3.etag);
#endif
            CHECK(mc.find(id_of(d)) == pd && mc.put(id_of(d), d, err) == pd);
        }
        int parts = 0;
        for (const auto& f : fs::directory_iterator(dir)) parts += f.path().extension() == ".part";
        CHECK(parts == 0);

        // a half-written file: an ended server's (an hour old) removed, one being written kept
        const std::string stale = lamina::u8_str(dir / (id_of(a) + ".0123456789ab.part"));
        const std::string fresh = lamina::u8_str(dir / (id_of(c) + ".0123456789ab.part"));
        write(lamina::u8_path(stale), "s");
        write(lamina::u8_path(fresh), "f");
        age(stale, 2 * 3600);
        mc.prune();
        CHECK(!there(stale) && there(fresh));
        fs::remove(lamina::u8_path(fresh));

        CHECK(read(dir / "notes.txt").size() == 500 && fs::exists(dir / "0123456789ABCDEF0123456789ABCDEF"));
    }
    {   // a later start's smaller size: pruned to it, the record counted as a file
        MediaCache mc(lamina::u8_str(dir), 50);
        mc.prune();
        CHECK(mc.usage().bytes <= 50);
        CHECK(fs::exists(dir / "notes.txt"));
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    if (fails) std::fprintf(stderr, "media_cache_test: %d failed\n", fails);
    else std::fprintf(stderr, "media_cache_test: ok\n");
    return fails ? 1 : 0;
}
