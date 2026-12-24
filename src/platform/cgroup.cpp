// src/platform/cgroup.cpp - see include/lamina/platform/cgroup.hpp.
#include "lamina/platform/cgroup.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>

namespace lamina::platform {

namespace {

constexpr const char* kMemory = "memory";
constexpr const char* kCpu = "cpu";

std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

/// The number `text` starts with; false for none ("max", v1's "-1": no limit)
bool leading_number(const std::string& text, uint64_t& v) {
    if (text.empty() || !std::isdigit((unsigned char) text[0])) return false;
    v = std::strtoull(text.c_str(), nullptr, 10);
    return true;
}

bool read_number(const std::string& path, uint64_t& v) { return leading_number(read_text(path), v); }

/// memory.stat's value of `key`, 0 without it
uint64_t stat_value(const std::string& stat, const std::string& key) {
    std::istringstream lines(stat);
    std::string name;
    uint64_t v = 0;
    while (lines >> name >> v)
        if (name == key) return v;
    return 0;
}

/// Whether the comma-separated `list` names `item`
bool lists(const std::string& list, const std::string& item) {
    std::istringstream items(list);
    for (std::string s; std::getline(items, s, ',');)
        if (s == item) return true;
    return false;
}

struct Mount {
    std::string root, at;   // the hierarchy's directory mounted there, and where
    bool v1 = false;
};

/// The mount of `controller`: a cgroup v1 hierarchy that holds it, else the cgroup2 one (a hybrid system's cgroup2
/// mount holds no controller the v1 ones hold)
bool find_mount(const std::string& mounts, const std::string& controller, Mount& found) {
    std::istringstream lines(mounts);
    bool v2 = false;
    for (std::string line; std::getline(lines, line);) {
        // "36 35 0:32 / /sys/fs/cgroup rw,nosuid shared:9 - cgroup2 cgroup2 rw,nsdelegate": the optional fields end
        // at " - "
        const size_t dash = line.find(" - ");
        if (dash == std::string::npos) continue;
        std::istringstream before(line.substr(0, dash)), after(line.substr(dash + 3));
        std::string id, parent, device, root, at, type, source, options;
        if (!(before >> id >> parent >> device >> root >> at) || !(after >> type >> source >> options)) continue;
        if (type == "cgroup" && lists(options, controller)) {
            found = {root, at, true};
            return true;
        }
        if (type == "cgroup2" && !v2) {
            found = {root, at, false};
            v2 = true;
        }
    }
    return v2;
}

/// /proc/self/cgroup's path of the hierarchy: v1's line that lists `controller`, else v2's ("0::/path")
bool find_path(const std::string& self, const std::string& controller, bool v1, std::string& path) {
    std::istringstream lines(self);
    for (std::string line; std::getline(lines, line);) {
        const size_t a = line.find(':'), b = a == std::string::npos ? a : line.find(':', a + 1);
        if (b == std::string::npos) continue;
        const std::string list = line.substr(a + 1, b - a - 1);
        if (v1 ? lists(list, controller) : list.empty() && line.compare(0, a, "0") == 0) {
            path = line.substr(b + 1);
            return true;
        }
    }
    return false;
}

/// The group's directory and its ancestors' up to the mount's, deepest first
std::vector<std::string> levels(const std::string& self, const std::string& mounts, const std::string& controller,
                                const std::string& root, bool& v1) {
    Mount m;
    std::string path;
    if (!find_mount(mounts, controller, m) || !find_path(self, controller, m.v1, path)) return {};
    v1 = m.v1;
    // the path below the mount's root: a container's v1 mounts show its group at their top.  A path outside it (a
    // cgroup namespace's "/../..") leaves nothing of this process's to read.
    if (m.root != "/") {
        const size_t n = m.root.size();
        if (path.compare(0, n, m.root) != 0 || (path.size() > n && path[n] != '/')) return {};
        path.erase(0, n);
    }
    if ((!path.empty() && path[0] != '/') || path.find("/..") != std::string::npos) return {};
    while (!path.empty() && path.back() == '/') path.pop_back();
    const std::string top = root + m.at;
    std::vector<std::string> out;
    for (; !path.empty(); path.erase(path.rfind('/'))) out.push_back(top + path);
    out.push_back(top);
    return out;
}

/// A hierarchy's names for one group's memory figures
struct MemoryFiles {
    const char *limit, *high, *usage, *active_cache, *inactive_cache;
};
constexpr MemoryFiles kMemoryV2{"memory.max", "memory.high", "memory.current", "active_file", "inactive_file"};
constexpr MemoryFiles kMemoryV1{"memory.limit_in_bytes", nullptr, "memory.usage_in_bytes", "total_active_file",
                                "total_inactive_file"};

void add_memory(const std::string& dir, const MemoryFiles& f, CgroupLimits& out) {
    uint64_t limit = UINT64_MAX, v = 0;
    if (read_number(dir + "/" + f.limit, v)) limit = v;
    if (f.high != nullptr && read_number(dir + "/" + f.high, v)) limit = std::min(limit, v);
    if (limit == UINT64_MAX) return;
    out.ram = std::min(out.ram, limit);
    uint64_t usage = 0;
    (void) read_number(dir + "/" + f.usage, usage);
    const std::string stat = read_text(dir + "/memory.stat");
    const uint64_t cache = stat_value(stat, f.active_cache) + stat_value(stat, f.inactive_cache);
    const uint64_t used = usage > cache ? usage - cache : 0;
    out.ram_free = std::min(out.ram_free, limit > used ? limit - used : 0);
}

void add_cpu(const std::string& dir, bool v1, CgroupLimits& out) {
    uint64_t quota = 0, period = 0;
    if (v1) {
        if (!read_number(dir + "/cpu.cfs_quota_us", quota) || !read_number(dir + "/cpu.cfs_period_us", period)) return;
    } else {
        std::istringstream s(read_text(dir + "/cpu.max"));   // "150000 100000", or "max 100000"
        std::string q;
        if (!(s >> q >> period) || !leading_number(q, quota)) return;
    }
    if (period == 0) return;
    const double cpus = (double) quota / (double) period;
    out.cpus = out.cpus > 0 ? std::min(out.cpus, cpus) : cpus;
}

}   // namespace

CgroupDirs cgroup_dirs(const std::string& self, const std::string& mounts, const std::string& root) {
    CgroupDirs d;
    d.memory = levels(self, mounts, kMemory, root, d.memory_v1);
    d.cpu = levels(self, mounts, kCpu, root, d.cpu_v1);
    return d;
}

CgroupLimits cgroup_limits(const CgroupDirs& dirs) {
    CgroupLimits out;
    for (const std::string& dir : dirs.memory) add_memory(dir, dirs.memory_v1 ? kMemoryV1 : kMemoryV2, out);
    for (const std::string& dir : dirs.cpu) add_cpu(dir, dirs.cpu_v1, out);
    return out;
}

CgroupLimits cgroup_limits() {
#if defined(__linux__)
    static const CgroupDirs dirs = cgroup_dirs(read_text("/proc/self/cgroup"), read_text("/proc/self/mountinfo"));
    return cgroup_limits(dirs);
#else
    return {};
#endif
}

}   // namespace lamina::platform
