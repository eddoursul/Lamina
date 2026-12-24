// tests/platform/cgroup_test.cpp - a control group's limits (lamina/platform/cgroup.hpp) read from made-up trees, CPU
// only:
//
//   1. cgroup v2 in a container's cgroup namespace (Docker's default): the group at the mount's top;
//   2. v2 seen whole (a systemd unit, docker --cgroupns=host): the least limit of the group and its ancestors, the
//      root's none, memory.high as a limit;
//   3. v1 in a container: the group at the top of mounts whose root is its path, each controller its own hierarchy;
//   4. no limit set ("max", v1's -1); a hybrid system's memory on v1 beside an empty cgroup2 mount; a path outside the
//      mount (a namespace's "/.."); use past the limit;
//   5. this process's, as the system has them.
#include "lamina/platform/cgroup.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

namespace fs = std::filesystem;
using lamina::platform::cgroup_dirs;
using lamina::platform::cgroup_limits;
using lamina::platform::CgroupLimits;

namespace {

constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

void put(const fs::path& file, const std::string& text) {
    fs::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary) << text;
}

std::string stat_text(uint64_t active, uint64_t inactive, const char* prefix = "") {
    return std::string(prefix) + "anon 1\n" + prefix + "active_file " + std::to_string(active) + "\n" + prefix +
           "inactive_file " + std::to_string(inactive) + "\n";
}

bool close_to(double a, double b) { return a > b - 1e-9 && a < b + 1e-9; }

void expect(const char* what, const CgroupLimits& l, uint64_t ram, uint64_t ram_free, double cpus) {
    std::printf("%s: ram %llu MiB, free %llu MiB, cpus %.2f\n", what,
                (unsigned long long) (l.ram == UINT64_MAX ? 0 : l.ram / kMiB),
                (unsigned long long) (l.ram_free == UINT64_MAX ? 0 : l.ram_free / kMiB), l.cpus);
    check(l.ram == ram, "the limit");
    check(l.ram_free == ram_free, "its free part");
    check(close_to(l.cpus, cpus), "the CPU quota");
}

const char* const kV2Mount = "40 31 0:32 / /sys/fs/cgroup rw,nosuid,nodev - cgroup2 cgroup2 rw,nsdelegate\n";

}   // namespace

int main() {
    std::error_code ec;
    const fs::path root =
        fs::temp_directory_path() /
        ("lamina_cgroup_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::remove_all(root, ec);
    const std::string r = root.generic_string();
    const fs::path v2 = root / "sys/fs/cgroup";
    {   // 1. docker run --memory 6g --cpus 3: 2 GiB used, 1 GiB of it page cache
        const fs::path top = root / "ns/sys/fs/cgroup";
        put(top / "memory.max", "6442450944\n");
        put(top / "memory.high", "max\n");
        put(top / "memory.current", std::to_string(2 * kGiB) + "\n");
        put(top / "memory.stat", stat_text(512 * kMiB, 512 * kMiB));
        put(top / "cpu.max", "300000 100000\n");
        expect("v2 in a namespace", cgroup_limits(cgroup_dirs("0::/\n", kV2Mount, r + "/ns")), 6 * kGiB, 5 * kGiB, 3);
    }
    {   // 2. a unit with MemoryHigh=8G and no quota, in a slice with MemoryMax=4G (3 GiB used) and CPUQuota=150%
        const fs::path slice = v2 / "system.slice", unit = slice / "lamina.service";
        put(v2 / "memory.stat", stat_text(0, 0));   // the root: no limit files
        put(slice / "memory.max", std::to_string(4 * kGiB));
        put(slice / "memory.current", std::to_string(3 * kGiB));
        put(slice / "memory.stat", stat_text(0, 0));
        put(slice / "cpu.max", "150000 100000\n");
        put(unit / "memory.max", "max\n");
        put(unit / "memory.high", std::to_string(8 * kGiB));
        put(unit / "memory.current", std::to_string(2 * kGiB));
        put(unit / "memory.stat", stat_text(kGiB, 0));
        put(unit / "cpu.max", "max 100000\n");
        const auto dirs = cgroup_dirs("0::/system.slice/lamina.service\n", kV2Mount, r);
        check(dirs.memory.size() == 3 && !dirs.memory_v1 && dirs.memory.front() == (unit.generic_string()),
              "v2 whole: the unit, its slice and the root, deepest first");
        expect("v2 whole", cgroup_limits(dirs), 4 * kGiB, kGiB, 1.5);
    }
    {   // 3. docker on cgroup v1: --memory 2g with 1.5 GiB used (256 MiB page cache), --cpus 2
        const fs::path mem = root / "v1/sys/fs/cgroup/memory", cpu = root / "v1/sys/fs/cgroup/cpu,cpuacct";
        put(mem / "memory.limit_in_bytes", std::to_string(2 * kGiB));
        put(mem / "memory.usage_in_bytes", std::to_string(3 * kGiB / 2));
        put(mem / "memory.stat", stat_text(10 * kGiB, 10 * kGiB) + stat_text(0, 256 * kMiB, "total_"));
        put(cpu / "cpu.cfs_quota_us", "200000\n");
        put(cpu / "cpu.cfs_period_us", "100000\n");
        const std::string self =
            "12:memory:/docker/abc\n11:cpu,cpuacct:/docker/abc\n1:name=systemd:/docker/abc\n0::/\n";
        const std::string mounts =
            "50 40 0:40 /docker/abc /sys/fs/cgroup/memory ro,nosuid - cgroup cgroup rw,memory\n"
            "51 40 0:41 /docker/abc /sys/fs/cgroup/cpu,cpuacct ro,nosuid master:20 - cgroup cgroup rw,cpu,cpuacct\n";
        const auto dirs = cgroup_dirs(self, mounts, r + "/v1");
        check(dirs.memory_v1 && dirs.cpu_v1 && dirs.memory.size() == 1 && dirs.cpu.size() == 1,
              "v1: the container's group at each mount's top");
        expect("v1 in a container", cgroup_limits(dirs), 2 * kGiB, 3 * kGiB / 4, 2);
    }
    {   // 4. nothing set; the hybrid's memory on v1; a path outside the mount; use past the limit
        const fs::path top = root / "none/sys/fs/cgroup";
        put(top / "memory.max", "max\n");
        put(top / "cpu.max", "max 100000\n");
        expect("v2 without limits", cgroup_limits(cgroup_dirs("0::/\n", kV2Mount, r + "/none")), UINT64_MAX, UINT64_MAX,
               0);
        const std::string hybrid = "30 25 0:26 / /sys/fs/cgroup/unified rw - cgroup2 cgroup2 rw\n"
                                   "31 25 0:27 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n";
        const auto dirs = cgroup_dirs("0::/user.slice\n7:memory:/user.slice\n", hybrid, r + "/hybrid");
        check(dirs.memory_v1 && dirs.memory.size() == 2 &&
                  dirs.memory.front() == r + "/hybrid/sys/fs/cgroup/memory/user.slice" && !dirs.cpu_v1 &&
                  dirs.cpu.front() == r + "/hybrid/sys/fs/cgroup/unified/user.slice",
              "hybrid: memory on its v1 hierarchy, the CPU on cgroup2");
        check(cgroup_dirs("0::/../other\n", kV2Mount, r).memory.empty(), "a path outside the mount: nothing read");
        check(cgroup_dirs("7:memory:/elsewhere\n", "31 25 0:27 /docker/abc /m rw - cgroup cgroup rw,memory\n", r)
                  .memory.empty(),
              "a v1 path outside the mount's root: nothing read");
        const fs::path full = root / "full/sys/fs/cgroup";
        put(full / "memory.max", std::to_string(kGiB));
        put(full / "memory.current", std::to_string(2 * kGiB));
        put(full / "memory.stat", stat_text(0, 0));
        expect("use past the limit", cgroup_limits(cgroup_dirs("0::/\n", kV2Mount, r + "/full")), kGiB, 0, 0);
    }
    {   // 5. this process's
        const CgroupLimits l = cgroup_limits();
        std::printf("this process: ram %llu MiB, free %llu MiB, cpus %.2f (UINT64_MAX and 0: none)\n",
                    (unsigned long long) (l.ram / kMiB), (unsigned long long) (l.ram_free / kMiB), l.cpus);
        check(l.ram_free <= l.ram && l.cpus >= 0, "read without error");
    }
    fs::remove_all(root, ec);
    std::printf("platform_cgroup_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
