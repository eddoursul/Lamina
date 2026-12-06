// src/core/peer_link.cpp - peer access between the engine's GPUs (peer_link.hpp): --p2p's rules, the checks of the
// cards' copies (in a child process, kept per boot), the setting of each pair a path copies between.
#include "lamina/core/peer_link.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>

#include "lamina/core/gpu_select.hpp"
#include "lamina/core/vmm.hpp"
#include "lamina/platform/notice.hpp"
#include "lamina/platform/spawn.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace lamina::core {
namespace {

using Clock = std::chrono::steady_clock;

constexpr PeerAccess kSettings[4] = {PeerAccess::none, PeerAccess::first, PeerAccess::second, PeerAccess::both};
// the check's process: a context on each of its cards and their copies (~1-2 s), with room for a slow start
constexpr double kProbeSeconds = 60.0;
// its line of a pair it could not check: the failure kept for the boot, or one the next start checks again
constexpr const char* kFailLine = "fail";
constexpr const char* kRetryLine = "retry";

std::atomic<bool> g_answered{false};

// whether setting `s` gives the first card's context (side 0) or the second's (side 1) the other card's memory
bool gives(PeerAccess s, int side) {
    return s == PeerAccess::both || s == (side == 0 ? PeerAccess::first : PeerAccess::second);
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char) s[a])) ++a;
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

std::string lower(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

// "0000:02:00.0" from the spellings CUDA and nvidia-smi give a bus id ("00000000:02:00.0", "02:00.0")
std::string bus_key(const std::string& id) {
    const std::string s = lower(trim(id));
    const size_t c1 = s.find(':');
    if (c1 == std::string::npos) return s;
    const size_t c2 = s.find(':', c1 + 1);
    std::string domain = "0000", rest = s;
    if (c2 != std::string::npos) {
        domain = s.substr(0, c1);
        rest = s.substr(c1 + 1);
    }
    while (domain.size() > 4 && domain[0] == '0') domain.erase(0, 1);
    while (domain.size() < 4) domain.insert(domain.begin(), '0');
    return domain + ":" + rest;
}

std::string bus_of(int dev) {
    char b[64] = {};
    if (cudaDeviceGetPCIBusId(b, (int) sizeof b, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    return bus_key(b);
}

std::string gpu_name(int dev) { return "GPU " + std::to_string(dev); }

// x's context to y's memory on or off (one already so is fine)
cudaError_t access(int x, int y, bool on) {
    cudaError_t e = cudaSetDevice(x);
    if (e != cudaSuccess) return e;
    e = on ? cudaDeviceEnablePeerAccess(y, 0) : cudaDeviceDisablePeerAccess(y);
    if (e == cudaErrorPeerAccessAlreadyEnabled || e == cudaErrorPeerAccessNotEnabled) {
        (void) cudaGetLastError();
        e = cudaSuccess;
    }
    if (e == cudaSuccess) vmm_peer(y, x, on);   // (y's virtual memory ranges too: theirs is cuMemSetAccess's)
    return e;
}

cudaError_t apply(int first, int second, PeerAccess s) {
    cudaError_t e = access(first, second, gives(s, 0));
    if (e == cudaSuccess) e = access(second, first, gives(s, 1));
    return e;
}

// ---- the check: a card's buffers, a copy's time, a copy checked

struct Side {
    int dev = -1;
    void* src = nullptr;
    void* dst = nullptr;
    cudaStream_t st = nullptr;
};

// seconds from the call to the copy's end, the best of `reps` (one before them not counted); with `rounds`, rounds of
// `reps` while a round beats the best by 5%, as a link can report its full rate before it copies at it
double best_time(const Side& from, const Side& to, size_t bytes, int reps, bool rounds, cudaError_t& err) {
    double best = 1e30;
    for (int round = 0; round < (rounds ? 8 : 1) && err == cudaSuccess; ++round) {
        double r_best = 1e30;
        for (int r = round == 0 ? -1 : 0; r < reps && err == cudaSuccess; ++r) {
            const auto t0 = Clock::now();
            err = cudaSetDevice(from.dev);
            if (err == cudaSuccess) err = cudaMemcpyPeerAsync(to.dst, to.dev, from.src, from.dev, bytes, from.st);
            if (err == cudaSuccess) err = cudaStreamSynchronize(from.st);
            if (r >= 0) r_best = std::min(r_best, std::chrono::duration<double>(Clock::now() - t0).count());
        }
        const bool faster = r_best < best / 1.05;
        best = std::min(best, r_best);
        if (!faster) break;
    }
    return best;
}

// a copy of kPeerLarge bytes from -> to checked word for word against what was written (`salt`: each check's own)
bool copy_right(const Side& from, const Side& to, std::vector<uint32_t>& out, std::vector<uint32_t>& back,
                uint32_t salt, cudaError_t& err) {
    for (size_t i = 0; i < out.size(); ++i) {
        uint32_t x = (uint32_t) i * 2654435761u ^ salt;
        x ^= x >> 15;
        x *= 2246822519u;
        x ^= x >> 13;
        out[i] = x;
    }
    err = cudaSetDevice(from.dev);
    if (err == cudaSuccess) err = cudaMemcpy(from.src, out.data(), kPeerLarge, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) err = cudaSetDevice(to.dev);
    if (err == cudaSuccess) err = cudaMemset(to.dst, 0, kPeerLarge);
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaSetDevice(from.dev);
    if (err == cudaSuccess) err = cudaMemcpyPeerAsync(to.dst, to.dev, from.src, from.dev, kPeerLarge, from.st);
    if (err == cudaSuccess) err = cudaStreamSynchronize(from.st);
    if (err == cudaSuccess) err = cudaSetDevice(to.dev);
    if (err == cudaSuccess) err = cudaMemcpy(back.data(), to.dst, kPeerLarge, cudaMemcpyDeviceToHost);
    return err == cudaSuccess && std::memcmp(out.data(), back.data(), kPeerLarge) == 0;
}

// Every two of `devs` (in bus order; -1: a card the process cannot find) checked, in the order (0,1), (0,2), ..,
// (1,2), ..: each setting the cards offer applied in turn, its copies checked both ways and timed.
std::vector<PeerCheck> check_cards(const std::vector<int>& devs) {
    const size_t n = devs.size();
    std::vector<Side> side(n);
    std::vector<std::string> lost(n);
    for (size_t i = 0; i < n; ++i) {
        if (devs[i] < 0) {
            lost[i] = "not found by its bus id";
            continue;
        }
        Side& s = side[i];
        cudaError_t e = cudaSetDevice(devs[i]);
        if (e == cudaSuccess) e = cudaMalloc(&s.src, kPeerLarge);
        if (e == cudaSuccess) e = cudaMalloc(&s.dst, kPeerLarge);
        if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&s.st, cudaStreamNonBlocking);
        if (e == cudaSuccess) s.dev = devs[i];
        else lost[i] = std::string("CUDA: ") + cudaGetErrorString(e);
        (void) cudaGetLastError();
        if (e != cudaSuccess) {   // what was made of it
            if (s.st) (void) cudaStreamDestroy(s.st);
            if (s.src) (void) cudaFree(s.src);
            if (s.dst) (void) cudaFree(s.dst);
            s = Side{};
            (void) cudaGetLastError();
        }
    }
    auto ok = [&](size_t i) { return side[i].dev >= 0; };
    // the links woken: an idle card's link runs at PCIe 1.0 or 2.0 rates until a fraction of a second of copies
    // raises its P-state (probe_gpus)
    cudaError_t wake = cudaSuccess;
    const auto w0 = Clock::now();
    while (wake == cudaSuccess && std::chrono::duration<double>(Clock::now() - w0).count() < 0.4) {
        bool any = false;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = i + 1; j < n && wake == cudaSuccess; ++j)
                if (ok(i) && ok(j)) {
                    any = true;
                    (void) best_time(side[i], side[j], kPeerLarge, 0, false, wake);
                }
        if (!any) break;
    }
    (void) cudaGetLastError();
    std::vector<uint32_t> out(kPeerLarge / 4), back(kPeerLarge / 4);
    std::vector<PeerCheck> checks;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j) {
            PeerCheck c;
            if (!ok(i) || !ok(j)) {   // (nothing of the pair tried)
                c.why = !ok(i) ? lost[i] : lost[j];
                c.retry = true;
                checks.push_back(c);
                continue;
            }
            int ab = 0, ba = 0;
            if (cudaDeviceCanAccessPeer(&ab, devs[i], devs[j]) != cudaSuccess) ab = 0;
            if (cudaDeviceCanAccessPeer(&ba, devs[j], devs[i]) != cudaSuccess) ba = 0;
            (void) cudaGetLastError();
            c.offered[1] = ab != 0;
            c.offered[2] = ba != 0;
            c.offered[3] = ab != 0 && ba != 0;
            cudaError_t err = cudaSuccess;
            for (int s = 0; s < 4 && err == cudaSuccess; ++s) {
                if (!c.offered[s]) continue;
                err = apply(devs[i], devs[j], kSettings[s]);
                const uint32_t salt = 0x9E3779B9u * (uint32_t) (s + 1);
                const bool there = err == cudaSuccess && copy_right(side[i], side[j], out, back, salt, err);
                const bool back_too = err == cudaSuccess && copy_right(side[j], side[i], out, back, ~salt, err);
                c.right[s] = there && back_too;
                for (int k = 0; k < 2 && err == cudaSuccess; ++k) {
                    const Side& from = k == 0 ? side[i] : side[j];
                    const Side& to = k == 0 ? side[j] : side[i];
                    c.t[s][k][0] = best_time(from, to, kPeerSmall, 20, false, err);
                    c.t[s][k][1] = best_time(from, to, kPeerLarge, 3, true, err);
                }
            }
            const cudaError_t off = apply(devs[i], devs[j], PeerAccess::none);
            const cudaError_t e = err != cudaSuccess ? err : off;
            c.done = e == cudaSuccess;
            c.retry = e == cudaErrorMemoryAllocation;
            if (!c.done) c.why = std::string("CUDA: ") + cudaGetErrorString(e);
            (void) cudaGetLastError();
            checks.push_back(c);
        }
    for (Side& s : side) {
        if (s.dev < 0) continue;
        (void) cudaSetDevice(s.dev);
        if (s.st) (void) cudaStreamDestroy(s.st);
        if (s.src) (void) cudaFree(s.src);
        if (s.dst) (void) cudaFree(s.dst);
    }
    (void) cudaGetLastError();
    return checks;
}

// ---- this boot's checks: a key that changes with the boot and the driver, a file in the user's cache folder

std::string boot_key() {
#if defined(_WIN32)
    // the boot's time from the time since it, to 100 s
    const long long boot = (long long) std::time(nullptr) - (long long) (GetTickCount64() / 1000);
    std::string key = "boot" + std::to_string(boot / 100);
#else
    std::ifstream f("/proc/sys/kernel/random/boot_id");
    std::string key;
    std::getline(f, key);
    key = trim(key);
    if (key.empty()) key = "boot";
#endif
    int drv = 0;
    if (cudaDriverGetVersion(&drv) != cudaSuccess) (void) cudaGetLastError();
    return key + "/" + std::to_string(drv);
}

std::filesystem::path cache_file() {
    if (const char* v = std::getenv("LAMINA_PEER_CACHE"); v != nullptr && *v)
        return std::strcmp(v, "0") == 0 ? std::filesystem::path() : std::filesystem::path(v);
#if defined(_WIN32)
    const char* base = std::getenv("LOCALAPPDATA");
    if (base == nullptr || !*base) return {};
    return std::filesystem::path(base) / "lamina" / "peer-links.txt";
#else
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x != nullptr && *x)
        return std::filesystem::path(x) / "lamina" / "peer-links.txt";
    const char* home = std::getenv("HOME");
    if (home == nullptr || !*home) return {};
    return std::filesystem::path(home) / ".cache" / "lamina" / "peer-links.txt";
#endif
}

using BusPair = std::pair<std::string, std::string>;   // (first, second): the lower bus id first

// the cache's checks of this boot
std::map<BusPair, PeerCheck> read_cache(const std::string& key) {
    std::map<BusPair, PeerCheck> out;
    const std::filesystem::path p = cache_file();
    if (p.empty()) return out;
    std::ifstream f(p);
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream in(line);
        std::string k, a, b;
        if (!(in >> k >> a >> b) || k != key) continue;
        std::string rest;
        std::getline(in, rest);
        rest = trim(rest);
        PeerCheck& c = out[{a, b}];
        if (rest.rfind("fail", 0) == 0) {
            c.done = false;
            c.why = trim(rest.substr(4));
            continue;
        }
        int i = 0, j = 0;
        if (!parse_check_line(rest, i, j, c)) out.erase({a, b});
    }
    return out;
}

// `checks` into the cache: this boot's other lines kept (a pair's too where its check is to run again: retry), older
// boots' dropped; written to a file of this process's own (another process may write the cache meanwhile), then
// renamed over it
void write_cache(const std::string& key, const std::map<BusPair, PeerCheck>& checks) {
    const std::filesystem::path p = cache_file();
    if (p.empty() || std::all_of(checks.begin(), checks.end(), [](const auto& pc) { return pc.second.retry; })) return;
    std::vector<std::string> keep;
    {
        std::ifstream f(p);
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream in(line);
            std::string k, a, b;
            if (!(in >> k >> a >> b) || k != key) continue;
            if (const auto it = checks.find({a, b}); it != checks.end() && !it->second.retry) continue;
            keep.push_back(line);
        }
    }
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    const std::filesystem::path tmp = p.string() + "." + std::to_string(platform::self_process_id()) + ".tmp";
    {
        std::ofstream f(tmp, std::ios::trunc);
        if (!f) return;
        for (const std::string& l : keep) f << l << "\n";
        for (const auto& [pair, c] : checks) {
            if (c.retry) continue;
            if (!c.done) {
                f << key << " " << pair.first << " " << pair.second << " fail " << c.why << "\n";
                continue;
            }
            for (int s = 0; s < 4; ++s)
                f << key << " " << pair.first << " " << pair.second << " " << check_line(0, 1, c, s) << "\n";
        }
    }
    std::filesystem::rename(tmp, p, ec);
    if (ec) std::filesystem::remove(tmp, ec);
}

// The checks of the cards at `buses` (sorted, distinct): a child process (this program's --peer-probe) where the
// program answers it, else this process; every two of them, by bus ids
std::map<BusPair, PeerCheck> run_checks(const std::vector<std::string>& buses) {
    std::map<BusPair, PeerCheck> out;
    const size_t n = buses.size();
    auto each_pair = [&](auto&& f) {
        size_t at = 0;
        for (size_t i = 0; i < n; ++i)
            for (size_t j = i + 1; j < n; ++j) f(i, j, at++);
    };
    const std::string self = g_answered.load() ? platform::self_program() : std::string();
    if (self.empty()) {   // in this process, the current device kept
        int cur = 0;
        (void) cudaGetDevice(&cur);
        std::vector<int> devs;
        for (const std::string& b : buses) {
            int d = -1;
            if (cudaDeviceGetByPCIBusId(&d, b.c_str()) != cudaSuccess) d = -1;
            devs.push_back(d);
        }
        (void) cudaGetLastError();
        const std::vector<PeerCheck> c = check_cards(devs);
        each_pair([&](size_t i, size_t j, size_t at) { out[{buses[i], buses[j]}] = c[at]; });
        (void) cudaSetDevice(cur);
        return out;
    }
    std::vector<std::string> args{"--peer-probe"};
    args.insert(args.end(), buses.begin(), buses.end());
    std::string text, why;
    const int rc = platform::run_capture(self, args, kProbeSeconds, text, why);
    std::istringstream in(text);
    std::string line;
    bool done = false;
    std::map<BusPair, PeerCheck> got;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line == "done") done = true;
        if (line.rfind("peer ", 0) == 0) {
            int i = -1, j = -1;
            std::istringstream f(line.substr(5));
            if (!(f >> i >> j) || i < 0 || j < 0 || (size_t) i >= n || (size_t) j >= n) continue;
            PeerCheck& to = got[{buses[(size_t) i], buses[(size_t) j]}];
            (void) parse_check_line(line.substr(5), i, j, to);   // the line's setting into the pair's check
        } else {   // a pair it could not check: "fail I J WHY", "retry I J WHY"
            std::istringstream f(line);
            std::string word, rest;
            int i = -1, j = -1;
            if (!(f >> word >> i >> j) || (word != kFailLine && word != kRetryLine)) continue;
            std::getline(f, rest);
            if (i >= 0 && j >= 0 && (size_t) i < n && (size_t) j < n) {
                PeerCheck& to = got[{buses[(size_t) i], buses[(size_t) j]}];
                to.done = false;
                to.why = trim(rest);
                to.retry = word == kRetryLine;
            }
        }
    }
    const std::string failed =
        rc != 0 || !done ? (!why.empty() ? why : "its process ended (" + std::to_string(rc) + ") before its end")
                         : std::string();
    each_pair([&](size_t i, size_t j, size_t) {
        PeerCheck c = got.count({buses[i], buses[j]}) ? got[{buses[i], buses[j]}] : PeerCheck{};
        if (!failed.empty() && c.why.empty()) {
            c.done = false;
            c.why = "the check's process: " + failed;
        }
        out[{buses[i], buses[j]}] = c;
    });
    return out;
}

// " (first > second 64 KiB 14.0 us against 19.3, 32 MiB 7.10 GB/s against 5.51; ...)": setting `s` against the
// staging in each direction made
std::string times_text(const PeerCheck& c, int s, const bool made[2], const std::string& first,
                       const std::string& second) {
    std::string out;
    for (int k = 0; k < 2; ++k) {
        if (!made[k]) continue;
        char line[240];
        std::snprintf(line, sizeof line, "%s%s > %s %u KiB %.1f us against %.1f, %u MiB %.2f GB/s against %.2f",
                      out.empty() ? "" : "; ", (k == 0 ? first : second).c_str(), (k == 0 ? second : first).c_str(),
                      (unsigned) (kPeerSmall >> 10), c.t[s][k][0] * 1e6, c.t[0][k][0] * 1e6,
                      (unsigned) (kPeerLarge >> 20), (double) kPeerLarge / c.t[s][k][1] / 1e9,
                      (double) kPeerLarge / c.t[0][k][1] / 1e9);
        out += line;
    }
    return out;
}

std::string setting_text(int s, const std::string& first, const std::string& second) {
    switch (s) {
        case 1: return "peer copies made by " + first + " (its context given " + second + "'s memory)";
        case 2: return "peer copies made by " + second + " (its context given " + first + "'s memory)";
        case 3: return "peer copies made by each sender (both contexts given the other's memory)";
        default: return "through host memory";
    }
}

// a rule's card: "*" any, else the ordinal find_gpu reads it as (-1: none it names)
int rule_card(const std::string& spec, const std::vector<GpuInfo>& gpus) {
    if (spec == "*") return -2;
    std::string why;
    return find_gpu(gpus, spec, why);
}

}   // namespace

// ---- the registry

struct PeerLinks::State {
    std::mutex mu;
    std::vector<PeerRule> rules;
    std::map<BusPair, PeerCheck> checks;
    struct Pair {
        int first = -1, second = -1;   // ordinals: first the lower bus id
        PeerAccess access = PeerAccess::none;
    };
    std::map<std::pair<int, int>, Pair> pairs;   // by (lower ordinal, higher)
};

PeerLinks& PeerLinks::get() {
    static PeerLinks links;
    return links;
}

PeerLinks::State& PeerLinks::state() const {
    static State s;
    return s;
}

bool PeerLinks::configure(const std::string& text, std::string& err) {
    std::vector<PeerRule> rules;
    if (!parse_peer_rules(text, rules, err)) return false;
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    s.rules = std::move(rules);
    return true;
}

namespace {

// the mode of the first rule that names the pair (a, b), "auto" where none does; a rule whose card names no GPU, or
// whose mode is a card outside the pair, is said and passed over
std::string mode_of(const std::vector<PeerRule>& rules, int a, int b, const std::vector<GpuInfo>& gpus, int& maker) {
    maker = -1;
    for (const PeerRule& r : rules) {
        const int x = rule_card(r.a, gpus), y = rule_card(r.b, gpus);
        auto is = [](int card, int d) { return card == -2 || card == d; };
        if (!((is(x, a) && is(y, b)) || (is(x, b) && is(y, a)))) continue;
        if (r.mode == "auto" || r.mode == "off" || r.mode == "both") return r.mode;
        const int m = rule_card(r.mode, gpus);
        if (m == a || m == b) {
            maker = m;
            return "one";
        }
        std::fprintf(stderr, "lamina: --p2p %s+%s=%s: %s is not one of the pair (GPU %d, GPU %d): left out\n",
                     r.a.c_str(), r.b.c_str(), r.mode.c_str(), r.mode.c_str(), a, b);
    }
    return "auto";
}

}   // namespace

void PeerLinks::check(const std::vector<int>& devices, bool again) {
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    const std::vector<GpuInfo> gpus = list_gpus();
    std::set<std::string> want;
    std::vector<BusPair> missing;
    for (size_t i = 0; i < devices.size(); ++i)
        for (size_t j = i + 1; j < devices.size(); ++j) {
            const int a = devices[i], b = devices[j];
            if (a == b || a < 0 || b < 0) continue;
            int maker = -1;
            if (mode_of(s.rules, a, b, gpus, maker) == "off") continue;
            int ab = 0, ba = 0;
            if (cudaDeviceCanAccessPeer(&ab, a, b) != cudaSuccess) ab = 0;
            if (cudaDeviceCanAccessPeer(&ba, b, a) != cudaSuccess) ba = 0;
            (void) cudaGetLastError();
            if (!ab && !ba) continue;   // nothing to check: setup says so
            std::string x = bus_of(a), y = bus_of(b);
            if (x.empty() || y.empty()) continue;
            if (y < x) std::swap(x, y);
            if (const auto it = s.checks.find({x, y}); it != s.checks.end() && !(again && it->second.retry)) continue;
            missing.push_back({x, y});
        }
    if (missing.empty()) return;
    const std::string key = boot_key();
    const std::map<BusPair, PeerCheck> cached = read_cache(key);
    for (const BusPair& p : missing) {
        if (const auto it = cached.find(p); it != cached.end()) {
            s.checks[p] = it->second;
        } else {
            want.insert(p.first);
            want.insert(p.second);
        }
    }
    if (want.empty()) return;
    const std::vector<std::string> buses(want.begin(), want.end());
    const auto t0 = Clock::now();
    const std::map<BusPair, PeerCheck> fresh = run_checks(buses);
    std::fprintf(stderr, "lamina: peer access between %zu GPUs checked in %.2f s%s\n", buses.size(),
                 std::chrono::duration<double>(Clock::now() - t0).count(),
                 g_answered.load() ? " (a process of its own)" : "");
    for (const auto& [p, c] : fresh) s.checks[p] = c;
    write_cache(key, fresh);
}

void PeerLinks::setup(const std::vector<std::pair<int, int>>& crossings, const std::string& what) {
    std::vector<int> devs;
    for (const auto& [from, to] : crossings) devs.push_back(from), devs.push_back(to);
    std::sort(devs.begin(), devs.end());
    devs.erase(std::unique(devs.begin(), devs.end()), devs.end());
    check(devs, false);   // what the early check left (it locks on its own)
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    const std::vector<GpuInfo> gpus = list_gpus();
    int cur = 0;
    (void) cudaGetDevice(&cur);
    // each pair once, with the directions made (first > second, second > first)
    std::map<std::pair<int, int>, std::pair<State::Pair, std::array<bool, 2>>> wanted;
    for (const auto& [from, to] : crossings) {
        if (from == to || from < 0 || to < 0) continue;
        const std::string bf = bus_of(from), bt = bus_of(to);
        const bool from_first = bf <= bt;
        auto& w = wanted[{std::min(from, to), std::max(from, to)}];
        w.first.first = from_first ? from : to;
        w.first.second = from_first ? to : from;
        w.second[from_first ? 0 : 1] = true;
    }
    for (auto& [key, w] : wanted) {
        State::Pair p = w.first;
        const bool made[2] = {w.second[0], w.second[1]};
        const std::string nf = gpu_name(p.first), ns = gpu_name(p.second);
        int maker = -1;
        const std::string mode = mode_of(s.rules, p.first, p.second, gpus, maker);
        std::string line;
        int pick = 0;
        if (mode == "off") {
            line = "through host memory (--p2p off)";
        } else {
            int ab = 0, ba = 0;
            if (cudaDeviceCanAccessPeer(&ab, p.first, p.second) != cudaSuccess) ab = 0;
            if (cudaDeviceCanAccessPeer(&ba, p.second, p.first) != cudaSuccess) ba = 0;
            (void) cudaGetLastError();
            std::string x = bus_of(p.first), y = bus_of(p.second);
            const auto it = s.checks.find({x, y});
            if (!ab && !ba) {
                line = "through host memory (the cards have no peer access)";
                platform::notice(nf + " and " + ns + " have no peer access (CUDA's cudaDeviceCanAccessPeer): " + what +
                                 " go through host memory, a copy out and a copy in (NVLink gives cards peer access, "
                                 "and drivers that offer it over PCIe: under Linux, for GeForce cards, a P2P-enabled "
                                 "open kernel module with the IOMMU in passthrough)");
            } else if (it == s.checks.end() || !it->second.done) {
                const std::string why = it == s.checks.end() ? std::string("not run") : it->second.why;
                line = "through host memory (the check of their copies failed: " + why + ")";
                platform::notice("the check of " + nf + "'s and " + ns + "'s peer copies failed (" + why +
                                 "): " + what + " go through host memory; \"p2p\": \"off\" skips the check");
            } else {
                const PeerCheck& c = it->second;
                bool usable[4];
                bool wrong = false;
                for (int k = 0; k < 4; ++k) {
                    usable[k] = c.offered[k] && c.right[k];
                    wrong = wrong || (k > 0 && c.offered[k] && !c.right[k]);
                }
                if (mode == "auto") {
                    int tried = 0;
                    pick = peer_pick(c.t, usable, made, &tried);
                    const int shown = pick != 0 ? pick : tried;
                    line = setting_text(pick, nf, ns) + "; auto: " +
                           (pick != 0    ? times_text(c, pick, made, nf, ns)
                            : shown != 0 ? "peer copies no faster (" + times_text(c, shown, made, nf, ns) + ")"
                                         : std::string("no setting of peer access came back right"));
                } else {
                    pick = mode == "both" ? 3 : maker == p.first ? 1 : 2;
                    if (!usable[pick]) {
                        line = "through host memory (--p2p asks for " + setting_text(pick, nf, ns) + ": " +
                               (!c.offered[pick] ? "the cards do not offer it" : "its copies came back wrong") + ")";
                        platform::notice("--p2p asks " + nf + " and " + ns + " for " + setting_text(pick, nf, ns) +
                                         ", but " +
                                         (!c.offered[pick] ? std::string("the cards do not offer it")
                                                           : std::string("its copies came back wrong")) +
                                         ": " + what + " go through host memory");
                        pick = 0;
                    } else {
                        line = setting_text(pick, nf, ns) + "; --p2p: " + times_text(c, pick, made, nf, ns);
                    }
                }
                if (wrong)
                    platform::notice("peer copies between " + nf + " and " + ns + " came back wrong in a setting of " +
                                     "their access (" + std::string(pick ? "another kept" : "none kept") +
                                     "): an IOMMU translating the cards' copies is the usual cause (Linux: iommu=pt)");
            }
        }
        const cudaError_t e = apply(p.first, p.second, kSettings[pick]);
        if (e != cudaSuccess) {
            line = std::string("through host memory (its peer access failed: ") + cudaGetErrorString(e) + ")";
            (void) apply(p.first, p.second, PeerAccess::none);
            (void) cudaGetLastError();
            pick = 0;
        }
        p.access = kSettings[pick];
        s.pairs[key] = p;
        std::fprintf(stderr, "lamina: %s and %s: %s\n", nf.c_str(), ns.c_str(), line.c_str());
    }
    (void) cudaSetDevice(cur);
}

PeerAccess PeerLinks::access(int a, int b) const {
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    const auto it = s.pairs.find({std::min(a, b), std::max(a, b)});
    return it == s.pairs.end() ? PeerAccess::none : it->second.access;
}

int PeerLinks::maker(int from, int to) const {
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    const auto it = s.pairs.find({std::min(from, to), std::max(from, to)});
    if (it == s.pairs.end()) return -1;
    switch (it->second.access) {
        case PeerAccess::both: return from;
        case PeerAccess::first: return it->second.first;
        case PeerAccess::second: return it->second.second;
        default: return -1;
    }
}

bool PeerLinks::reaches(int x, int y) const {
    State& s = state();
    const std::lock_guard<std::mutex> lk(s.mu);
    const auto it = s.pairs.find({std::min(x, y), std::max(x, y)});
    if (it == s.pairs.end()) return false;
    return gives(it->second.access, x == it->second.first ? 0 : 1);
}

std::vector<std::string> PeerLinks::describe(const std::vector<std::string>& bus_ids,
                                             const std::vector<std::string>& names) {
    std::vector<std::pair<std::string, std::string>> cards;   // (bus, name), in bus order
    for (size_t i = 0; i < bus_ids.size(); ++i)
        cards.push_back({bus_key(bus_ids[i]), i < names.size() ? names[i] : bus_ids[i]});
    std::sort(cards.begin(), cards.end());
    std::vector<std::string> buses;
    for (const auto& c : cards) buses.push_back(c.first);
    std::vector<std::string> out;
    if (buses.size() < 2) return out;
    const std::map<BusPair, PeerCheck> fresh = run_checks(buses);
    write_cache(boot_key(), fresh);
    const bool made[2] = {true, true};
    for (size_t i = 0; i < cards.size(); ++i)
        for (size_t j = i + 1; j < cards.size(); ++j) {
            const PeerCheck& c = fresh.at({buses[i], buses[j]});
            const std::string& nf = cards[i].second;
            const std::string& ns = cards[j].second;
            std::string line = nf + " and " + ns + ": ";
            if (!c.done) {
                out.push_back(line + "not checked (" + c.why + ")");
                continue;
            }
            if (!c.offered[1] && !c.offered[2]) {
                out.push_back(line + "no peer access (CUDA's cudaDeviceCanAccessPeer)");
                continue;
            }
            bool usable[4];
            std::string wrong;
            for (int k = 0; k < 4; ++k) {
                usable[k] = c.offered[k] && c.right[k];
                if (k > 0 && c.offered[k] && !c.right[k]) wrong += (wrong.empty() ? "" : ", ") + std::to_string(k);
            }
            int tried = 0;
            const int pick = peer_pick(c.t, usable, made, &tried);
            const int shown = pick != 0 ? pick : tried;
            line += "auto keeps " + setting_text(pick, nf, ns);
            if (shown != 0) line += " - " + times_text(c, shown, made, nf, ns);
            if (!wrong.empty()) line += " (copies came back wrong in a setting: the IOMMU?)";
            out.push_back(line);
        }
    return out;
}

void peer_probe_answered(bool yes) { g_answered.store(yes); }

int peer_probe_main(int argc, char** argv) {
    // every kernel of this program loaded only if a launch asks for it: the check launches none
#if defined(_WIN32)
    _putenv_s("CUDA_MODULE_LOADING", "LAZY");
#else
    setenv("CUDA_MODULE_LOADING", "LAZY", 1);
#endif
    std::vector<int> devs;
    for (int i = 2; i < argc; ++i) {
        int d = -1;
        if (cudaDeviceGetByPCIBusId(&d, bus_key(argv[i]).c_str()) != cudaSuccess) d = -1;
        (void) cudaGetLastError();
        devs.push_back(d);
    }
    if (devs.size() < 2) {
        std::fprintf(stderr, "lamina: --peer-probe BUS BUS [...]: two cards or more\n");
        return 1;
    }
    const std::vector<PeerCheck> checks = check_cards(devs);
    size_t at = 0;
    for (size_t i = 0; i < devs.size(); ++i)
        for (size_t j = i + 1; j < devs.size(); ++j) {
            const PeerCheck& c = checks[at++];
            if (!c.done) {
                std::printf("%s %zu %zu %s\n", c.retry ? kRetryLine : kFailLine, i, j, c.why.c_str());
                continue;
            }
            for (int s = 0; s < 4; ++s) std::printf("peer %s\n", check_line((int) i, (int) j, c, s).c_str());
        }
    std::printf("done\n");
    std::fflush(stdout);
    return 0;
}

}   // namespace lamina::core
