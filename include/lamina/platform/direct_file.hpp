// include/lamina/platform/direct_file.hpp - unbuffered asynchronous file reads.
//
// The n-gram table (26.8 GiB) stays on the SSD and must never occupy RAM, including the OS file cache. A memory
// map cannot promise that; an unbuffered read can. On Windows this is FILE_FLAG_NO_BUFFERING | OVERLAPPED with
// an I/O completion port, the reads issued from a small thread pool (submit only queues; LAMINA_IO_THREADS sets its
// size, default 4).  On Linux, O_DIRECT reads through io_uring (Linux 5.11 and later), the kernel holding each as it
// is submitted; where io_uring is missing, refused (a notice says why) or turned off (LAMINA_IO_URING=0), threads of
// blocking preads, one a read in flight (LAMINA_IO_THREADS, else as many as `open`'s depth, at most 64).
//
// Contract of every read: offset, length and buffer address are multiples of `alignment()` (4096 here).
// Reads past end of file return the bytes that exist; `Completion::bytes` says how many.
#pragma once

#include <cstdint>
#include <string>

namespace lamina::platform {

/// Whether these reads drop the file's pages from the OS file cache, those of other parts of it too (Windows): a file
/// read this way while the engine runs is never found cached at its next start.
#ifdef _WIN32
inline constexpr bool kDirectReadsDropCache = true;
#else
inline constexpr bool kDirectReadsDropCache = false;
#endif

struct Completion {
    uint64_t tag = 0;     ///< the caller's tag from `submit`
    uint32_t bytes = 0;   ///< bytes transferred (short only at end of file)
    bool ok = false;
};

class DirectFile {
public:
    DirectFile();
    ~DirectFile();
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    /// `depth`: the reads the caller keeps in flight at most; under Linux the reads past it wait in the order
    /// submitted until completions make room.
    bool open(const std::string& path, std::string& err, uint32_t depth = 64);
    void close();
    bool is_open() const;
    uint64_t size() const;
    /// How the reads go: "io_uring" or "threads" (Linux), "overlapped" (Windows); "" while closed.
    const char* way() const;
    static constexpr uint32_t alignment() { return 4096; }

    /// Queue one read; `tag` is any value but WAKE_TAG. Returns false (and sets `err`) if the request could not be
    /// queued; a queued request always produces exactly one completion.
    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err);

    /// Wait for up to `max` completions; returns how many were written to `out`. `timeout_ms` < 0 waits
    /// forever; 0 polls. A `wake()` shows up as one completion with tag `WAKE_TAG` where the call has room for
    /// it besides the reads' completions.
    int wait(Completion* out, int max, int timeout_ms);

    /// Make a thread blocked in `wait` return (thread-safe). Used to hand it newly queued work.
    static constexpr uint64_t WAKE_TAG = ~0ull;
    void wake();

    /// Allocation helpers for aligned read buffers (page-aligned, never touched by the cache manager).
    static void* alloc_aligned(size_t bytes);
    static void free_aligned(void* p);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Monotonic time in microseconds, for latency accounting.
double now_us();

/// Under Linux, for a file on NTFS through the kernel's ntfs3: the pieces (extents, by FIEMAP) that [offset, offset +
/// length) of it lies in. 0 on another file system or system, or where the file or the count is refused.
uint64_t ntfs3_pieces(const std::string& path, uint64_t offset, uint64_t length);

}   // namespace lamina::platform
