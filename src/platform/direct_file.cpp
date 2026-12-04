// src/platform/direct_file.cpp - see include/lamina/platform/direct_file.hpp.
#include "lamina/platform/direct_file.hpp"
#include "lamina/platform/notice.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
// io_uring through its system calls: the kernel's own header (5.11's at least: waits with a timeout), no liburing
#if defined(__linux__)
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/vfs.h>
#endif
#if defined(__linux__) && __has_include(<linux/io_uring.h>) && __has_include(<linux/time_types.h>)
#include <linux/io_uring.h>
#include <linux/time_types.h>   // __kernel_timespec: newer kernels' io_uring.h includes it, 5.15's (Ubuntu 22.04) not
#include <sys/mman.h>
#include <sys/syscall.h>
#if defined(IORING_FEAT_EXT_ARG) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
#define LAMINA_IO_URING 1
#endif
#endif
#endif

namespace lamina::platform {

double now_us() {
    using namespace std::chrono;
    return (double) duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() / 1000.0;
}

void* DirectFile::alloc_aligned(size_t bytes) {
#if defined(_WIN32)
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = nullptr;
    return posix_memalign(&p, alignment(), bytes) == 0 ? p : nullptr;
#endif
}

void DirectFile::free_aligned(void* p) {
    if (p == nullptr) return;
#if defined(_WIN32)
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

uint64_t ntfs3_pieces(const std::string& path, uint64_t offset, uint64_t length) {
#if defined(__linux__)
    constexpr unsigned long kNtfs3Magic = 0x7366746e;   // "ntfs", fs/ntfs3/super.c's s_magic
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    uint64_t pieces = 0;
    struct statfs sf;
    if (fstatfs(fd, &sf) == 0 && (unsigned long) sf.f_type == kNtfs3Magic) {
        struct fiemap fm;
        std::memset(&fm, 0, sizeof fm);
        fm.fm_start = offset;
        fm.fm_length = length;
        fm.fm_extent_count = 0;   // the count alone (fm_mapped_extents)
        if (ioctl(fd, FS_IOC_FIEMAP, &fm) == 0) pieces = fm.fm_mapped_extents;
    }
    ::close(fd);
    return pieces;
#else
    (void) path;
    (void) offset;
    (void) length;
    return 0;
#endif
}

namespace {
/// A queued read: `submit` only queues it; the pool's threads issue it (perf-review C-4 / F-2).  One thread
/// issuing every read was the limit of the n-gram table's prompt reads: ~12 us of kernel time per read, ~80K
/// reads/s, while an NVMe drive serves several times that at depth.
struct Pending {
    uint64_t offset;
    void* buffer;
    uint32_t length;
    uint64_t tag;
};

/// The number of issuing threads: LAMINA_IO_THREADS, else `dflt` (Windows: 4 overlapped submits; Linux without
/// io_uring: each thread does one blocking pread, so the thread count is the queue depth).
int io_threads(int dflt) {
    const char* v = std::getenv("LAMINA_IO_THREADS");
    const int n = v ? std::atoi(v) : dflt;
    return std::clamp(n, 1, 64);
}
}   // namespace

#if defined(_WIN32)
// ------------------------------------------------------------------------------------------------ Windows
namespace {
/// One in-flight request. The OVERLAPPED must be the first member so a completion packet's OVERLAPPED*
/// converts back to the request.
struct Req {
    OVERLAPPED ov;
    uint64_t tag;
};
}   // namespace

struct DirectFile::Impl {
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE port = nullptr;
    uint64_t size = 0;
    std::mutex mu;   // everything below
    std::deque<Req*> free_reqs;
    std::vector<Req*> all_reqs;
    std::deque<Completion> immediate;   // requests that completed without a port packet (EOF) or failed
    std::deque<Pending> queue;          // submitted, not yet issued
    std::condition_variable cv;
    bool stop = false;
    std::vector<std::thread> pool;

    Req* take() {
        if (free_reqs.empty()) {
            Req* r = new Req();
            all_reqs.push_back(r);
            return r;
        }
        Req* r = free_reqs.front();
        free_reqs.pop_front();
        return r;
    }

    void issue(const Pending& p) {
        Req* r;
        {
            std::lock_guard<std::mutex> lk(mu);
            r = take();
        }
        std::memset(&r->ov, 0, sizeof r->ov);
        r->ov.Offset = (DWORD) (p.offset & 0xFFFFFFFFull);
        r->ov.OffsetHigh = (DWORD) (p.offset >> 32);
        r->tag = p.tag;
        if (!ReadFile(file, p.buffer, p.length, nullptr, &r->ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                std::lock_guard<std::mutex> lk(mu);
                free_reqs.push_back(r);
                // at or past end of file: a zero-byte completion; anything else: a failed one
                immediate.push_back(Completion{p.tag, 0, e == ERROR_HANDLE_EOF});
                PostQueuedCompletionStatus(port, 0, 0, nullptr);   // wake a waiter to collect it
            }
        }
    }

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            issue(p);
            lk.lock();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() {
    close();
    for (Req* r : impl_->all_reqs) delete r;
    delete impl_;
}

bool DirectFile::open(const std::string& path, std::string& err, uint32_t) {
    close();
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::wstring wpath((size_t) (wlen > 0 ? wlen : 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
    // NO_BUFFERING: the cache manager never holds these pages, so the table cannot grow into RAM.
    // RANDOM_ACCESS: no read-ahead. OVERLAPPED: many reads in flight, completed through the port below.
    impl_->file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (impl_->file == INVALID_HANDLE_VALUE) {
        err = "DirectFile: cannot open " + path + " (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(impl_->file, &sz)) {
        err = "DirectFile: cannot size " + path;
        close();
        return false;
    }
    impl_->size = (uint64_t) sz.QuadPart;
    impl_->port = CreateIoCompletionPort(impl_->file, nullptr, 0, 1);
    if (impl_->port == nullptr) {
        err = "DirectFile: CreateIoCompletionPort failed (error " + std::to_string(GetLastError()) + ")";
        close();
        return false;
    }
    // Completions of reads that finish synchronously are still queued to the port, so every issued read
    // produces exactly one packet; `wait` is the only completion path.
    const int n = io_threads(4);
    for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { impl_->worker(); });
    return true;
}

void DirectFile::close() {
    impl_->stop_pool();
    if (impl_->port != nullptr) CloseHandle(impl_->port);
    if (impl_->file != INVALID_HANDLE_VALUE) CloseHandle(impl_->file);
    impl_->port = nullptr;
    impl_->file = INVALID_HANDLE_VALUE;
    impl_->size = 0;
    impl_->immediate.clear();
    impl_->queue.clear();
}

bool DirectFile::is_open() const { return impl_->file != INVALID_HANDLE_VALUE; }
uint64_t DirectFile::size() const { return impl_->size; }
const char* DirectFile::way() const { return is_open() ? "overlapped" : ""; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    if (!is_open()) {
        err = "DirectFile: not open";
        return false;
    }
    if (offset % alignment() || length % alignment() || ((uintptr_t) buffer) % alignment() || length == 0) {
        err = "DirectFile: unaligned request";
        return false;
    }
    if (tag == WAKE_TAG) {
        err = "DirectFile: a read's tag is wake()'s";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->queue.push_back(Pending{offset, buffer, length, tag});
    }
    impl_->cv.notify_one();
    return true;
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    int n = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        while (n < max && !impl_->immediate.empty()) {
            out[n++] = impl_->immediate.front();
            impl_->immediate.pop_front();
        }
    }
    if (n == max || !is_open()) return n;
    OVERLAPPED_ENTRY entries[64];
    const ULONG want = (ULONG) (max - n < 64 ? max - n : 64);
    ULONG got = 0;
    const DWORD t = timeout_ms < 0 ? INFINITE : (DWORD) timeout_ms;
    if (!GetQueuedCompletionStatusEx(impl_->port, entries, want, &got, n > 0 ? 0 : t, FALSE)) return n;
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (ULONG i = 0; i < got; ++i) {
        if (entries[i].lpOverlapped == nullptr) {   // a wake() packet (or an immediate completion's nudge)
            // the batch's later entries are off the port and go out now: room for them first (an immediate
            // completion pushed after the drain above, its nudge among 63 reads, made 65 of 64); the rest wait
            const int room = max - (int) (got - i - 1);
            while (n < room && !impl_->immediate.empty()) {
                out[n++] = impl_->immediate.front();
                impl_->immediate.pop_front();
            }
            if (n < room) out[n++] = Completion{WAKE_TAG, 0, true};
            continue;
        }
        Req* r = (Req*) entries[i].lpOverlapped;
        const uint32_t status = (uint32_t) r->ov.Internal;   // an NTSTATUS
        Completion c;
        c.tag = r->tag;
        c.bytes = entries[i].dwNumberOfBytesTransferred;
        // STATUS_END_OF_FILE (0xC0000011) is a legal short read at the table's last page.
        c.ok = status == 0 || status == 0xC0000011u;
        out[n++] = c;
        impl_->free_reqs.push_back(r);
    }
    return n;
}

void DirectFile::wake() {
    if (impl_->port != nullptr) PostQueuedCompletionStatus(impl_->port, 0, 0, nullptr);
}

#else
// ------------------------------------------------------------------------------------------------ POSIX
// Two ways, chosen at `open`.  io_uring (Linux 5.11 and later): `submit` hands a read to the kernel at once and the
// kernel keeps every read the caller has out in flight, from the caller's thread.  Where io_uring is missing,
// refused or turned off (LAMINA_IO_URING=0): a pool of threads, each doing blocking preads, so the thread count is
// the queue depth (perf-review F-2: it replaced one synchronous pread inside `submit`).  An NVMe drive serves three
// to four times as many 4 KiB reads at 256 in flight as at 16 (the threads' old count).
namespace {
#if defined(LAMINA_IO_URING)
/// Why io_uring_setup failed with `e` (-1: the kernel's io_uring predates 5.11), and how to have it ("": no known way):
/// the notice's two halves.
std::pair<std::string, std::string> uring_refusal(int e) {
    if (e == -1) return {"this kernel's predates Linux 5.11", "Linux 5.11 or later"};
    if (e == EPERM || e == EACCES) {
        int disabled = 0;
        if (FILE* f = std::fopen("/proc/sys/kernel/io_uring_disabled", "r")) {
            if (std::fscanf(f, "%d", &disabled) != 1) disabled = 0;
            std::fclose(f);
        }
        if (disabled == 2) return {"kernel.io_uring_disabled is 2", "as root, sysctl kernel.io_uring_disabled=0"};
        if (disabled == 1)
            return {"kernel.io_uring_disabled is 1 and this user is not in kernel.io_uring_group's group",
                    "as root, sysctl kernel.io_uring_disabled=0, or the user in that group"};
        return {"a seccomp profile or a security module refuses it, as containers' default profiles do",
                "a container's seccomp profile that allows io_uring_setup and io_uring_enter (Docker: --security-opt "
                "seccomp=<file>)"};
    }
    if (e == ENOSYS)
        return {"this kernel has none, or a seccomp profile refuses it", "Linux 5.11 or later with io_uring"};
    if (e == ENOMEM)
        return {"its rings pass the locked-memory limit of kernels before 5.12", "a larger ulimit -l, or Linux 5.12"};
    return {std::string("io_uring_setup: ") + std::strerror(e), ""};
}
#endif

/// The threads' way: LAMINA_IO_THREADS, else as many as the caller keeps in flight, at most 64.
int io_threads_for(uint32_t depth) {
    const char* v = std::getenv("LAMINA_IO_THREADS");
    return v != nullptr ? io_threads(64) : (int) std::clamp<uint32_t>(depth, 1, 64);
}
}   // namespace

struct DirectFile::Impl {
    int fd = -1;
    uint64_t size = 0;

#if defined(LAMINA_IO_URING)
    // ---- io_uring (`ring` >= 0).  The submission ring holds `depth` reads and a wake's no-op; the completion ring,
    // twice its size, every completion that can be out at once (the kernel's own size).
    int ring = -1;
    uint32_t depth = 0;
    unsigned *sq_tail = nullptr, *sq_array = nullptr, sq_mask = 0;
    unsigned *cq_head = nullptr, *cq_tail = nullptr, cq_mask = 0;
    io_uring_sqe* sqes = nullptr;
    io_uring_cqe* cqes = nullptr;
    void *sq_map = nullptr, *cq_map = nullptr, *sqe_map = nullptr;
    size_t sq_map_bytes = 0, cq_map_bytes = 0, sqe_map_bytes = 0;
    std::mutex sq_mu;                 // the submission ring and the fields below
    uint32_t reads = 0;               // reads in the ring or the kernel: each a completion to come
    uint32_t unsent = 0;              // entries in the submission ring the kernel has not taken
    std::deque<Pending> backlog;      // reads past `depth`, sent as completions make room
    std::deque<Completion> settled;   // completions made here: the reads a broken ring never took, a wake
    bool wake_out = false;            // a wake's no-op is out, its completion not reaped
    bool broken = false;              // the kernel refused a submission (not for want of memory): no more go out
    std::mutex cq_mu;                 // the completion ring's one reader at a time (taken before sq_mu)

    /// The ring for `want` reads in flight: 0, else the errno of the refusal (-1: a kernel before 5.11)
    int ring_open(uint32_t want) {
        io_uring_params p{};
        const int r = (int) syscall(__NR_io_uring_setup, want + 1, &p);
        if (r < 0) return errno;
        ring = r;
        if ((p.features & IORING_FEAT_EXT_ARG) == 0 || (p.features & IORING_FEAT_NODROP) == 0) {
            ring_unmap();
            return -1;
        }
        const bool single = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        sq_map_bytes = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        cq_map_bytes = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        if (single) sq_map_bytes = cq_map_bytes = std::max(sq_map_bytes, cq_map_bytes);
        auto map = [&](size_t bytes, off_t what) {
            void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring, what);
            return m == MAP_FAILED ? nullptr : m;
        };
        sq_map = map(sq_map_bytes, (off_t) IORING_OFF_SQ_RING);
        cq_map = single ? sq_map : map(cq_map_bytes, (off_t) IORING_OFF_CQ_RING);
        sqe_map_bytes = p.sq_entries * sizeof(io_uring_sqe);
        sqe_map = map(sqe_map_bytes, (off_t) IORING_OFF_SQES);
        if (sq_map == nullptr || cq_map == nullptr || sqe_map == nullptr) {
            const int e = errno;
            ring_unmap();
            return e;
        }
        auto at = [](void* base, uint32_t off) { return (unsigned*) ((char*) base + off); };
        sq_tail = at(sq_map, p.sq_off.tail);
        sq_mask = *at(sq_map, p.sq_off.ring_mask);
        sq_array = at(sq_map, p.sq_off.array);
        cq_head = at(cq_map, p.cq_off.head);
        cq_tail = at(cq_map, p.cq_off.tail);
        cq_mask = *at(cq_map, p.cq_off.ring_mask);
        cqes = (io_uring_cqe*) ((char*) cq_map + p.cq_off.cqes);
        sqes = (io_uring_sqe*) sqe_map;
        depth = want;
        return 0;
    }

    void ring_unmap() {
        if (sqe_map != nullptr) munmap(sqe_map, sqe_map_bytes);
        if (cq_map != nullptr && cq_map != sq_map) munmap(cq_map, cq_map_bytes);
        if (sq_map != nullptr) munmap(sq_map, sq_map_bytes);
        if (ring >= 0) ::close(ring);
        ring = -1;
        sq_map = cq_map = sqe_map = nullptr;
        sqes = nullptr;
        cqes = nullptr;
        reads = unsent = 0;
        backlog.clear();
        settled.clear();
        wake_out = broken = false;
    }

    /// An entry into the submission ring (sq_mu held): it has room, `reads` <= depth and one no-op at most.
    void push(uint8_t op, const Pending* p) {
        const unsigned tail = *sq_tail, i = tail & sq_mask;
        io_uring_sqe& e = sqes[i];
        std::memset(&e, 0, sizeof e);
        e.opcode = op;
        e.fd = p != nullptr ? fd : -1;
        if (p != nullptr) {
            e.off = p->offset;
            e.addr = (uint64_t) (uintptr_t) p->buffer;
            e.len = p->length;
        }
        e.user_data = p != nullptr ? p->tag : DirectFile::WAKE_TAG;
        sq_array[i] = i;
        __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
        ++unsent;
    }

    /// The entries the kernel has not taken go to it (sq_mu held).  Short of memory (EAGAIN) or of room for
    /// completions (EBUSY), they stay for the next call; any other refusal breaks the ring: what it still holds and the
    /// backlog complete here as failed reads.
    void send() {
        while (unsent > 0 && !broken) {
            const int r = (int) syscall(__NR_io_uring_enter, ring, unsent, 0u, 0u, nullptr, (size_t) 0);
            if (r > 0) {
                unsent -= std::min(unsent, (unsigned) r);
                continue;
            }
            if (r == 0 || errno == EAGAIN || errno == EBUSY) return;
            if (errno == EINTR) continue;
            broken = true;   // the kernel takes entries inside io_uring_enter alone, and none runs here (sq_mu)
            unsigned tail = *sq_tail;
            for (; unsent > 0; --unsent) {
                const io_uring_sqe& e = sqes[--tail & sq_mask];
                if (e.opcode == IORING_OP_NOP) {
                    wake_out = false;
                    settled.push_back(Completion{DirectFile::WAKE_TAG, 0, true});
                } else {
                    --reads;
                    settled.push_back(Completion{e.user_data, 0, false});
                }
            }
            __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
            for (const Pending& b : backlog) settled.push_back(Completion{b.tag, 0, false});
            backlog.clear();
        }
    }

    /// Completions off the completion ring (cq_mu held), then the room they made filled from the backlog.
    int reap(Completion* out, int max) {
        unsigned head = *cq_head;
        const unsigned tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        int n = 0;
        uint32_t done = 0;
        bool woke = false;
        for (; head != tail && n < max; ++head) {
            const io_uring_cqe& c = cqes[head & cq_mask];
            if (c.user_data == DirectFile::WAKE_TAG) {
                woke = true;
                out[n++] = Completion{DirectFile::WAKE_TAG, 0, true};
                continue;
            }
            // a negative result is the read's errno; a short one ends at the end of the file
            out[n++] = Completion{c.user_data, c.res > 0 ? (uint32_t) c.res : 0u, c.res >= 0};
            ++done;
        }
        __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
        if (done > 0 || woke) {
            std::lock_guard<std::mutex> lk(sq_mu);
            reads -= std::min(reads, done);
            if (woke) wake_out = false;
            while (!backlog.empty() && reads < depth && !broken) {
                push(IORING_OP_READ, &backlog.front());
                backlog.pop_front();
                ++reads;
            }
            send();
        }
        return n;
    }

    int ring_wait(Completion* out, int max, int timeout_ms) {
        if (max <= 0) return 0;
        std::lock_guard<std::mutex> lk(cq_mu);
        const double until = timeout_ms > 0 ? now_us() + timeout_ms * 1000.0 : 0.0;
        for (;;) {
            int n = 0;
            {
                std::lock_guard<std::mutex> sk(sq_mu);
                send();   // what a shortage of memory left in the ring goes out before the wait
                while (n < max && !settled.empty()) {
                    out[n++] = settled.front();
                    settled.pop_front();
                }
            }
            n += reap(out + n, max - n);
            if (n > 0 || timeout_ms == 0) return n;
            // Block for the first completion, a second at a time: a ring broken meanwhile completes its reads here,
            // where no completion would end the wait.
            double left_us = 1e6;
            if (timeout_ms > 0) {
                left_us = std::min(left_us, until - now_us());
                if (left_us <= 0) return 0;
            }
            __kernel_timespec ts{};
            ts.tv_sec = (int64_t) (left_us / 1e6);
            ts.tv_nsec = (int64_t) ((left_us - (double) ts.tv_sec * 1e6) * 1000.0);
            io_uring_getevents_arg arg{};
            arg.ts = (uint64_t) (uintptr_t) &ts;
            syscall(__NR_io_uring_enter, ring, 0u, 1u, IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG, &arg,
                    sizeof arg);   // ETIME, EINTR: look again
        }
    }

    /// Every read the kernel holds finished first (their buffers are the caller's), then the ring closed.
    void ring_close() {
        if (ring < 0) return;
        {
            std::lock_guard<std::mutex> lk(sq_mu);
            backlog.clear();   // never sent: no buffer of theirs is written
        }
        for (;;) {
            {
                std::lock_guard<std::mutex> lk(sq_mu);
                if (reads == 0) break;
            }
            Completion c[64];
            ring_wait(c, 64, 1000);
        }
        ring_unmap();
    }
#endif

    // ---- the threads
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::deque<Pending> queue;
    std::deque<Completion> done;
    bool stop = false;
    std::vector<std::thread> pool;

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv_work.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            const ssize_t got = pread(fd, p.buffer, p.length, (off_t) p.offset);
            lk.lock();
            done.push_back(Completion{p.tag, got < 0 ? 0u : (uint32_t) got, got >= 0});
            cv_done.notify_all();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() {
    close();
    delete impl_;
}

bool DirectFile::open(const std::string& path, std::string& err, uint32_t depth) {
    close();
    depth = std::clamp<uint32_t>(depth, 1, 4096);
    // O_CLOEXEC: a child process (the peer check's) holds no table open
    impl_->fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (impl_->fd < 0 && errno == EINVAL) {
        // a file system without unbuffered reads (tmpfs before Linux 6.6, eCryptfs, some FUSE mounts): the same
        // reads through the page cache, which keeps a copy of what they read
        impl_->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (impl_->fd >= 0)
            platform::notice(path + ": its file system refuses unbuffered reads (O_DIRECT): read through the page "
                                    "cache instead, which keeps a copy of what is read in RAM");
    }
    if (impl_->fd < 0) {
        err = "DirectFile: cannot open " + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st;
    if (fstat(impl_->fd, &st) != 0) {
        err = "DirectFile: cannot size " + path;
        close();
        return false;
    }
    impl_->size = (uint64_t) st.st_size;
    const int n = io_threads_for(depth);
#if defined(LAMINA_IO_URING)
    const char* off = std::getenv("LAMINA_IO_URING");
    if (off == nullptr || std::strcmp(off, "0") != 0) {
        const int e = impl_->ring_open(depth);
        if (e == 0) return true;
        static std::atomic<bool> told{false};   // once a process: each table it opens would say the same
        if (!told.exchange(true)) {
            const auto [reason, fix] = uring_refusal(e);
            platform::notice("io_uring refused (" + reason + "): the tables' reads from the drive go through " +
                             std::to_string(n) + " threads, " + std::to_string(n) + " in flight" +
                             ((uint32_t) n < depth ? " where the reader asks " + std::to_string(depth) : "") +
                             (fix.empty() ? "" : "; to have it: " + fix));
        }
    }
#endif
    for (int i = 0; i < n; ++i) {
        try {
            impl_->pool.emplace_back([this] { impl_->worker(); });
        } catch (const std::system_error&) {
            break;   // a limit of the process's threads (a container's pids.max): those made so far read
        }
    }
    if (impl_->pool.empty()) {
        err = "DirectFile: no thread could be started for " + path + "'s reads";
        close();
        return false;
    }
    return true;
}

void DirectFile::close() {
#if defined(LAMINA_IO_URING)
    impl_->ring_close();
#endif
    impl_->stop_pool();
    if (impl_->fd >= 0) ::close(impl_->fd);
    impl_->fd = -1;
    impl_->size = 0;
    impl_->done.clear();
    impl_->queue.clear();
}

bool DirectFile::is_open() const { return impl_->fd >= 0; }
uint64_t DirectFile::size() const { return impl_->size; }
const char* DirectFile::way() const {
    if (!is_open()) return "";
#if defined(LAMINA_IO_URING)
    if (impl_->ring >= 0) return "io_uring";
#endif
    return "threads";
}

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    if (!is_open()) {
        err = "DirectFile: not open";
        return false;
    }
    if (offset % alignment() || length % alignment() || ((uintptr_t) buffer) % alignment() || length == 0) {
        err = "DirectFile: unaligned request";
        return false;
    }
    if (tag == WAKE_TAG) {
        err = "DirectFile: a read's tag is wake()'s";
        return false;
    }
#if defined(LAMINA_IO_URING)
    if (impl_->ring >= 0) {
        std::lock_guard<std::mutex> lk(impl_->sq_mu);
        const Pending p{offset, buffer, length, tag};
        if (impl_->broken) {
            err = "DirectFile: io_uring refused the reads";
            return false;
        }
        if (impl_->reads >= impl_->depth || !impl_->backlog.empty()) {
            impl_->backlog.push_back(p);
            return true;
        }
        impl_->push(IORING_OP_READ, &p);
        ++impl_->reads;
        impl_->send();   // broken now: the read completes as failed through `wait`
        return true;
    }
#endif
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->queue.push_back(Pending{offset, buffer, length, tag});
    }
    impl_->cv_work.notify_one();
    return true;
}

void DirectFile::wake() {
#if defined(LAMINA_IO_URING)
    if (impl_->ring >= 0) {
        std::lock_guard<std::mutex> lk(impl_->sq_mu);
        if (impl_->wake_out) return;   // the no-op out ends the next wait as well
        if (impl_->broken) {
            impl_->settled.push_back(Completion{WAKE_TAG, 0, true});
            return;
        }
        impl_->push(IORING_OP_NOP, nullptr);
        impl_->wake_out = true;
        impl_->send();
        return;
    }
#endif
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->done.push_back(Completion{WAKE_TAG, 0, true});
    impl_->cv_done.notify_all();
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
#if defined(LAMINA_IO_URING)
    if (impl_->ring >= 0) return impl_->ring_wait(out, max, timeout_ms);
#endif
    if (!is_open()) return 0;   // nothing will complete (as under Windows): no wait
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (impl_->done.empty() && timeout_ms != 0) {
        auto ready = [&] { return !impl_->done.empty(); };
        if (timeout_ms < 0) impl_->cv_done.wait(lk, ready);
        else impl_->cv_done.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    }
    int n = 0;
    while (n < max && !impl_->done.empty()) {
        out[n++] = impl_->done.front();
        impl_->done.pop_front();
    }
    return n;
}
#endif

}   // namespace lamina::platform
