// include/lamina/platform/cgroup.hpp - the limits a Linux control group sets on this process: Docker's --memory and
// --cpus, Kubernetes' limits, a systemd unit's MemoryMax=, MemoryHigh= and CPUQuota=.  /proc/meminfo shows the
// system's RAM and the affinity mask every core: a load passed the RAM checks and the OOM killer ended it, and a
// spinning thread per core used up the CPU quota, stalling the process until the next period.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace lamina::platform {

struct CgroupLimits {
    /// The least memory limit (v2's memory.max or memory.high) of the group and its ancestors, in bytes; UINT64_MAX,
    /// or past any RAM on cgroup v1, where none is set.
    uint64_t ram = UINT64_MAX;
    /// The least of their limits less their use, the page cache they can drop not counted (as MemAvailable counts it)
    uint64_t ram_free = UINT64_MAX;
    /// The least CPU quota of them in processors (the quota over its period), 0 where none is set
    double cpus = 0;
};

/// Where the limits are read: the directories of the group and of each ancestor up to its hierarchy's mount, deepest
/// first, for the memory and the CPU controllers; `v1` where a controller is on a cgroup v1 hierarchy.
struct CgroupDirs {
    std::vector<std::string> memory, cpu;
    bool memory_v1 = false, cpu_v1 = false;
};

/// The directories from `self` (/proc/self/cgroup's text) and `mounts` (/proc/self/mountinfo's), each mount point
/// under `root` ("" for the system's own; tests give a made-up tree).
CgroupDirs cgroup_dirs(const std::string& self, const std::string& mounts, const std::string& root = "");
/// The limits as `dirs` hold them now
CgroupLimits cgroup_limits(const CgroupDirs& dirs);
/// This process's, its directories found at the first call (none outside Linux)
CgroupLimits cgroup_limits();

}   // namespace lamina::platform
