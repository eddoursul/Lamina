// src/ngram/ple_reader.cpp - see include/lamina/ngram/ple_reader.hpp.
#include "lamina/ngram/ple_reader.hpp"
#include "lamina/core/hash.hpp"
#include "lamina/platform/notice.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <set>
#include <span>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lamina::ngram {

using platform::Completion;
using platform::DirectFile;
using platform::now_us;

std::string scattered_notice(const std::string& path, uint64_t pieces) {
    if (pieces <= NTFS3_MAP_PIECES) return {};
    return path + ": the table in it lies in " + std::to_string(pieces) +
           " pieces on NTFS (the kernel's ntfs3), which keeps the map of at most " + std::to_string(NTFS3_MAP_PIECES) +
           " of a file's pieces: a read at a random place of the table reloads part of that map under the file's lock "
           "(tens of microseconds of CPU), and its rows come up to ten times slower than the drive gives them; to "
           "read them at the drive's speed, defragment the file (Windows' defragmenter, or a copy onto a drive whose "
           "free space takes it in one piece) or keep it on another file system (ext4, XFS, Btrfs)";
}

void note_scattered(const std::string& path, uint64_t offset, uint64_t length) {
    static std::mutex mu;
    static std::set<std::string> told;   // the table opened again (another mode, a test) says nothing new
    {
        const std::lock_guard<std::mutex> lk(mu);
        if (told.count(path) != 0) return;
    }
    const std::string text = scattered_notice(path, platform::ntfs3_pieces(path, offset, length));
    if (text.empty()) return;
    {
        const std::lock_guard<std::mutex> lk(mu);
        if (!told.insert(path).second) return;
    }
    platform::notice(text);
}

double ReaderStats::percentile(double q) const {
    if (read_us.empty()) return 0.0;
    std::vector<float> v(read_us);
    const size_t k = std::min(v.size() - 1, (size_t) (q * (double) (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
    return v[k];
}

namespace {

constexpr size_t LATENCY_RING = 65536;
constexpr uint32_t WAYS = 8;
constexpr uint32_t EMPTY = 0xFFFFFFFFu;

/// Set-associative row cache: 8 ways per set, round-robin replacement inside a set. Bounded by construction.
struct RowCache {
    uint64_t sets = 0;
    uint32_t rb = ROW_BYTES;      // bytes per row
    std::vector<uint32_t> keys;   // sets * WAYS
    std::vector<uint8_t> data;    // sets * WAYS * rb
    std::vector<uint8_t> next;    // per-set replacement pointer
    uint64_t used = 0;

    void init(uint64_t rows, uint32_t row_bytes = ROW_BYTES) {
        sets = rows / WAYS;
        rb = row_bytes;
        keys.assign(sets * WAYS, EMPTY);
        data.assign(sets * WAYS * rb, 0);
        next.assign(sets, 0);
        used = 0;
    }
    static uint64_t mix(uint32_t r) {
        uint64_t x = r * core::kGolden64;
        return x ^ (x >> 29);
    }
    const uint8_t* find(uint32_t row) const {
        if (sets == 0) return nullptr;
        const uint64_t s = mix(row) % sets;
        for (uint32_t w = 0; w < WAYS; ++w)
            if (keys[s * WAYS + w] == row) return &data[(s * WAYS + w) * rb];
        return nullptr;
    }
    void insert(uint32_t row, const uint8_t* bytes) {
        if (sets == 0 || find(row) != nullptr) return;
        const uint64_t s = mix(row) % sets;
        uint32_t w = next[s];
        next[s] = (uint8_t) ((w + 1) % WAYS);
        if (keys[s * WAYS + w] == EMPTY) ++used;
        keys[s * WAYS + w] = row;
        std::memcpy(&data[(s * WAYS + w) * rb], bytes, rb);
    }
};

struct Use {
    uint32_t row;
    uint32_t in_page;   // byte offset of the row inside the read buffer
    uint8_t* dst;
};

struct Job {
    uint64_t offset = 0;   // aligned file offset
    uint32_t length = 0;   // PAGE or 2 * PAGE (a row that straddles a page boundary)
    uint32_t ticket = 0;
    uint32_t use0 = 0, use1 = 0;   // its rows, of the ticket's
    double issued_us = 0;
    bool keepalive = false;   // no rows and no ticket: it only keeps the SSD awake (`set_keepalive`)
};

struct TicketState {
    uint32_t pending = 0;    // jobs not yet completed
    std::vector<Use> uses;   // the rows read, by job
};

/// Sorts keys whose low 32 bits are ascending by their high ones, which are below 2^bits: a stable radix sort, 11 bits
/// a pass (a prompt chunk's quarter of a million)
void sort_by_page(std::vector<uint64_t>& keys, int bits) {
    constexpr int kDigit = 11;
    constexpr size_t kFew = 4096;   // fewer: the passes' counts cost more than the comparisons
    if (keys.size() < kFew) {
        std::sort(keys.begin(), keys.end());
        return;
    }
    std::vector<uint64_t> to(keys.size());
    for (int shift = 32; shift < 32 + bits; shift += kDigit) {
        const auto digit = [shift](uint64_t k) { return (size_t) (k >> shift) & ((1u << kDigit) - 1); };
        std::vector<uint32_t> at((size_t) 1 << kDigit);
        for (const uint64_t k : keys) ++at[digit(k)];
        uint32_t sum = 0;
        for (uint32_t& n : at) sum += std::exchange(n, sum);
        for (const uint64_t k : keys) to[at[digit(k)]++] = k;
        keys.swap(to);
    }
}

}   // namespace

// THREADING. With `io_thread` (the default) one worker thread owns every DirectFile call: it submits queued jobs
// and reaps completions, so `issue` on the caller's thread only builds jobs and wakes it (~11 us per ReadFile
// no longer lands on the host loop). `mu` guards everything below except `file`, which only the worker touches
// (plus `wake`, which is thread-safe). Without `io_thread` the caller does all of it, as before.
struct PleReader::Impl {
    DirectFile file;
    uint64_t table_offset = 0;
    uint64_t n_rows = 0;
    uint32_t row_bytes = ROW_BYTES;
    uint32_t max_inflight = 0;
    uint8_t* slab = nullptr;   // max_inflight slots of 2 pages
    std::vector<uint32_t> free_slots;
    std::vector<Job> inflight;         // indexed by slot
    std::vector<Completion> delayed;   // completed but held back by fault injection
    std::deque<Job> queue;             // not yet submitted
    std::unordered_map<uint32_t, TicketState> tickets;
    uint32_t next_ticket = 1;
    RowCache cache;
    ReaderStats stats;
    size_t ring_pos = 0;
    double delay_us = 0;
    uint32_t fail_next = 0;   // set_injected_failures
    std::string error;
    // the keep-alive (`set_keepalive`), steady-clock microseconds; `keep_us` 0 = off
    double keep_us = 0;
    double keep_window_us = 0;
    double last_issue_us = 0;   // the last `issue`
    double last_read_us = 0;    // the last read that went out, rows or keep-alive
    uint64_t rng = core::kGolden64;

    bool threaded = false;
    bool stop = false;
    std::mutex mu;
    std::condition_variable cv_work;   // worker: there is something to submit
    std::condition_variable cv_done;   // collectors: a ticket may have completed
    std::thread worker;

    uint8_t* slot_buf(uint32_t s) { return slab + (size_t) s * 2 * PAGE; }
    bool busy() const { return free_slots.size() < max_inflight || !delayed.empty(); }

    void cancel_queued() {
        for (const Job& job : queue) {
            auto it = tickets.find(job.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        }
        queue.clear();
    }

    void record_latency(double us) {
        stats.read_us_sum += us;
        if (stats.read_us.size() < LATENCY_RING) stats.read_us.push_back((float) us);
        else stats.read_us[ring_pos++ % LATENCY_RING] = (float) us;
    }

    bool pump() {
        while (!queue.empty() && !free_slots.empty()) {
            const uint32_t s = free_slots.back();
            free_slots.pop_back();
            inflight[s] = std::move(queue.front());
            queue.pop_front();
            Job& j = inflight[s];
            j.issued_us = now_us();
            std::string kerr;   // a keep-alive read that cannot go out must not fail the reader
            if (!file.submit(j.offset, slot_buf(s), j.length, s, j.keepalive ? kerr : error)) {
                if (j.keepalive) {   // no more of them: the SSD may sleep as before
                    keep_us = 0;
                    j.keepalive = false;
                    free_slots.push_back(s);
                    continue;
                }
                auto it = tickets.find(j.ticket);
                if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
                free_slots.push_back(s);
                cancel_queued();
                return false;
            }
            last_read_us = j.issued_us;
            if (!j.keepalive) {   // a keep-alive read counts when it completes (`finish`)
                stats.submit_us += now_us() - j.issued_us;
                ++stats.reads;
            }
        }
        return true;
    }

    /// When the next keep-alive read is due, or < 0 when none is: it is off, the reader failed, or no rows
    /// were asked for within the window (then the SSD may sleep; the next `issue` re-arms it).
    double keepalive_due(double now) const {
        if (keep_us <= 0 || !error.empty() || last_issue_us <= 0 || now - last_issue_us > keep_window_us) return -1;
        return last_read_us + keep_us;
    }

    /// One page of the table, a different one each time, so the SSD really reads (not its controller's buffer).
    void queue_keepalive() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        const uint64_t first = table_offset / PAGE, end = (table_offset + n_rows * (uint64_t) row_bytes) / PAGE;
        Job j;
        j.offset = (first + (end > first ? rng % (end - first) : 0)) * PAGE;
        j.length = PAGE;
        j.keepalive = true;
        queue.push_back(std::move(j));
    }

    bool finish(const Completion& c) {
        const uint32_t s = (uint32_t) c.tag;
        if (s >= inflight.size()) {
            error = "PleReader: invalid table-read completion";
            cancel_queued();
            return false;
        }
        Job& j = inflight[s];
        if (j.keepalive) {   // no rows: it counts once it is done, with how long it took;
            if (c.ok) {      // a failed one turns the keep-alive off, not the reader
                ++stats.keepalive_reads;
                stats.keepalive_us_max = std::max(stats.keepalive_us_max, now_us() - j.issued_us);
            } else {
                keep_us = 0;
            }
            j.keepalive = false;
            free_slots.push_back(s);
            return error.empty() ? pump() : true;
        }
        if (!c.ok) {
            error = "PleReader: a table read failed";
            cancel_queued();
            auto it = tickets.find(j.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
            free_slots.push_back(s);
            return false;
        }
        record_latency(now_us() - j.issued_us);
        stats.bytes += c.bytes;
        const uint8_t* buf = slot_buf(s);
        const auto it = tickets.find(j.ticket);
        const std::span<const Use> uses = it == tickets.end()
                                              ? std::span<const Use>{}
                                              : std::span<const Use>(it->second.uses).subspan(j.use0, j.use1 - j.use0);
        for (const Use& u : uses) {
            if (u.in_page + row_bytes > c.bytes) {
                error = "PleReader: short read inside the table";
                cancel_queued();
                if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
                free_slots.push_back(s);
                return false;
            }
        }
        for (const Use& u : uses) {
            std::memcpy(u.dst, buf + u.in_page, row_bytes);
            cache.insert(u.row, buf + u.in_page);
        }
        if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        free_slots.push_back(s);
        return error.empty() ? pump() : true;
    }

    /// Completions (or wake packets) just returned by `file.wait`, applying fault injection.
    bool process(const Completion* got, int n) {
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            if (got[i].tag == DirectFile::WAKE_TAG) continue;
            if (got[i].tag >= inflight.size()) {
                error = "PleReader: invalid table-read completion";
                cancel_queued();
                ok = false;
                continue;
            }
            if (fail_next > 0 && !inflight[(uint32_t) got[i].tag].keepalive) {
                --fail_next;
                Completion c = got[i];
                c.ok = false;
                if (!finish(c)) ok = false;
                continue;
            }
            if (delay_us > 0 && now_us() - inflight[(uint32_t) got[i].tag].issued_us < delay_us) {
                delayed.push_back(got[i]);
                ++stats.late_injected;
                continue;
            }
            if (!finish(got[i])) ok = false;   // drain the rest of this batch so no completed slot is stranded
        }
        return ok;
    }

    bool release_delayed() {
        const double now = now_us();
        for (size_t i = 0; i < delayed.size();) {
            if (now - inflight[(uint32_t) delayed[i].tag].issued_us >= delay_us) {
                const Completion c = delayed[i];
                delayed.erase(delayed.begin() + (ptrdiff_t) i);
                if (!finish(c)) return false;
            } else {
                ++i;
            }
        }
        return true;
    }

    /// Caller-thread mode: process whatever has completed; blocks up to `timeout_ms` for the first completion.
    bool drain(int timeout_ms) {
        Completion got[64];
        if (!delayed.empty()) {
            if (!release_delayed()) return false;
            timeout_ms = 0;   // keep polling the held completions
        }
        const int n = file.wait(got, 64, timeout_ms);
        return process(got, n);
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            // Idle: wait for work. While rows are being asked for, the wait ends in time for a keep-alive read.
            while (!(stop || !queue.empty() || busy())) {
                const double now = now_us();
                const double due = keepalive_due(now);
                if (due < 0) cv_work.wait(lk);
                else if (now >= due) queue_keepalive();
                else cv_work.wait_for(lk, std::chrono::microseconds(std::max<int64_t>(1000, (int64_t) (due - now))));
            }
            if (stop && !busy()) break;
            if (error.empty() && !pump() && error.empty()) error = "PleReader: submit failed";
            if (!delayed.empty() && !release_delayed() && error.empty()) error = "PleReader: read failed";
            if (!error.empty()) {
                cv_done.notify_all();
                if (!busy()) {
                    cv_work.wait(lk, [&] { return stop; });
                    break;
                }
            }
            if (!busy()) {
                cv_done.notify_all();
                continue;
            }
            // Block in the port WITHOUT the lock, so `issue` can queue work; `issue` wakes us with a packet.
            const int timeout = delayed.empty() ? -1 : 0;
            lk.unlock();
            Completion got[64];
            const int n = file.wait(got, 64, timeout);
            lk.lock();
            if (!process(got, n) && error.empty()) error = "PleReader: read failed";
            cv_done.notify_all();
        }
    }
};

PleReader::PleReader() : impl_(new Impl) {}
PleReader::~PleReader() {
    close();
    delete impl_;
}

bool PleReader::open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
                     uint64_t cache_rows, std::string& err, bool io_thread, uint32_t row_bytes) {
    close();
    if (max_inflight == 0 || max_inflight > 1024) {
        err = "PleReader: max_inflight must be 1..1024";
        return false;
    }
    if (row_bytes == 0 || row_bytes > PAGE) {
        err = "PleReader: row_bytes must be 1..4096";
        return false;
    }
    if (!impl_->file.open(path, err, max_inflight)) return false;
    impl_->row_bytes = row_bytes;
    if (table_offset + n_rows * (uint64_t) row_bytes > impl_->file.size()) {
        err = "PleReader: the table extends past the end of " + path;
        close();
        return false;
    }
    note_scattered(path, table_offset, n_rows * (uint64_t) row_bytes);
    impl_->table_offset = table_offset;
    impl_->n_rows = n_rows;
    impl_->slab = (uint8_t*) DirectFile::alloc_aligned((size_t) max_inflight * 2 * PAGE);
    if (impl_->slab == nullptr) {
        err = "PleReader: cannot allocate read buffers";
        close();
        return false;
    }
    impl_->max_inflight = max_inflight;   // with its free slots: until then close() has no reads to wait for
    impl_->inflight.assign(max_inflight, Job{});
    impl_->free_slots.clear();
    for (uint32_t s = max_inflight; s-- > 0;) impl_->free_slots.push_back(s);
    impl_->cache.init(cache_rows, row_bytes);
    impl_->error.clear();
    impl_->keep_us = 0;
    impl_->last_issue_us = impl_->last_read_us = 0;
    impl_->rng = core::kGolden64 ^ (uint64_t) now_us();
    if (impl_->rng == 0) impl_->rng = 1;
    reset_stats();
    impl_->stop = false;
    impl_->threaded = io_thread;
    if (io_thread) {
        try {
            impl_->worker = std::thread([this] { impl_->worker_loop(); });
        } catch (const std::exception& e) {
            err = std::string("PleReader: cannot create I/O worker: ") + e.what();
            close();
            return false;
        } catch (...) {
            err = "PleReader: cannot create I/O worker";
            close();
            return false;
        }
    }
    return true;
}

void PleReader::close() {
    Impl& m = *impl_;
    if (m.worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.stop = true;
            m.queue.clear();   // unsubmitted work is dropped; in-flight reads still drain
        }
        m.cv_work.notify_all();
        m.file.wake();
        m.worker.join();
    }
    // Outstanding reads must finish before their buffers are released (caller-thread mode, or a worker that
    // stopped on an error).
    if (m.file.is_open()) {
        while (m.free_slots.size() < m.max_inflight) {
            Completion c[64];
            const int n = m.file.wait(c, 64, -1);
            if (n == 0) break;
            for (int i = 0; i < n; ++i)
                if (c[i].tag != DirectFile::WAKE_TAG) m.free_slots.push_back((uint32_t) c[i].tag);
        }
    }
    m.file.close();
    DirectFile::free_aligned(m.slab);
    m.slab = nullptr;
    m.queue.clear();
    m.tickets.clear();
    m.delayed.clear();
    m.inflight.clear();
    m.free_slots.clear();
    m.max_inflight = 0;
    m.cache.init(0);
    m.threaded = false;
    m.stop = false;
    m.keep_us = 0;
    m.last_issue_us = m.last_read_us = 0;
}

bool PleReader::is_open() const { return impl_->file.is_open(); }

PleReader::Ticket PleReader::issue(const uint32_t* rows, size_t n, uint8_t* out_raw) {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    const uint32_t id = m.next_ticket++;
    if (m.next_ticket == 0) m.next_ticket = 1;
    const double now = now_us();
    const bool rearm = m.keep_us > 0 && (m.last_issue_us <= 0 || now - m.last_issue_us > m.keep_window_us);
    m.last_issue_us = now;
    TicketState& ts = m.tickets[id];
    // a closed reader (never opened, or its open failed) sends nothing: its tickets fail at collect
    if (!m.file.is_open() && m.error.empty()) m.error = "PleReader: not open";
    // a failed reader queues nothing more (its worker no longer submits): collect reports the error at once
    if (!m.error.empty()) return Ticket{id};
    // the rows to read by their pages (from the table's first, below 2^32: a row is at most a page), then their places
    // in the request
    const uint32_t rb = m.row_bytes;
    const uint64_t page0 = m.table_offset / PAGE;
    const auto page_of = [&](uint32_t row) { return (m.table_offset + (uint64_t) row * rb) / PAGE - page0; };
    std::vector<uint64_t> keys;
    keys.reserve(n);
    m.stats.requests += n;
    for (size_t i = 0; i < n; ++i) {
        uint8_t* dst = out_raw + i * rb;
        if (rows[i] >= m.n_rows) {
            std::memset(dst, 0, rb);
        } else if (const uint8_t* hit = m.cache.find(rows[i])) {
            std::memcpy(dst, hit, rb);
            ++m.stats.cache_hits;
        } else {
            keys.push_back(page_of(rows[i]) << 32 | i);
        }
    }
    // A read a page and by offset: prefill chunks then read the SSD in near-sequential order.
    if (!keys.empty()) sort_by_page(keys, std::bit_width(page_of((uint32_t) (m.n_rows - 1))));
    ts.uses.reserve(keys.size());
    for (size_t k = 0; k < keys.size();) {
        Job j;
        j.offset = (page0 + (keys[k] >> 32)) * PAGE;
        j.ticket = id;
        j.use0 = (uint32_t) k;
        for (const uint64_t page = keys[k] >> 32; k < keys.size() && keys[k] >> 32 == page; ++k) {
            const uint32_t i = (uint32_t) keys[k],
                           in_page = (uint32_t) (m.table_offset + (uint64_t) rows[i] * rb - j.offset);
            j.length = std::max(j.length, (in_page + rb - 1) / PAGE * PAGE + PAGE);
            ts.uses.push_back(Use{rows[i], in_page, out_raw + (size_t) i * rb});
        }
        j.use1 = (uint32_t) k;
        m.stats.dedup_rows += j.use1 - j.use0 - 1;
        m.queue.push_back(j);
        ++ts.pending;
    }
    const bool has_jobs = ts.pending > 0;
    if (m.threaded) {
        lk.unlock();
        if (has_jobs) {
            m.cv_work.notify_one();
            m.file.wake();   // in case the worker is blocked in the port
        } else if (rearm) {
            m.cv_work.notify_one();   // the keep-alive had lapsed: start it again
        }
    } else if (!m.pump() && m.error.empty()) {
        m.error = "PleReader: submit failed";
    }
    return Ticket{id};
}

bool PleReader::collect(Ticket t, std::string& err) {
    Impl& m = *impl_;
    const double start = now_us();
    if (m.threaded) {
        std::unique_lock<std::mutex> lk(m.mu);
        auto it = m.tickets.find(t.id);
        if (it == m.tickets.end()) {
            err = "PleReader: unknown ticket";
            return false;
        }
        m.cv_done.wait(lk, [&] {
            const auto current = m.tickets.find(t.id);
            return current == m.tickets.end() || current->second.pending == 0;
        });
        it = m.tickets.find(t.id);
        if (it == m.tickets.end()) {
            err = "PleReader: unknown ticket";
            return false;
        }
        if (!m.error.empty()) {
            err = m.error;
            return false;
        }
        m.stats.wait_us += now_us() - start;
        m.tickets.erase(it);
        return true;
    }
    auto it = m.tickets.find(t.id);
    if (it == m.tickets.end()) {
        err = "PleReader: unknown ticket";
        return false;
    }
    while (it->second.pending > 0) {
        const bool drained = m.drain(-1);
        if (!drained && m.error.empty()) m.error = "PleReader: read failed";
        it = m.tickets.find(t.id);
        if (it == m.tickets.end()) {
            err = "PleReader: unknown ticket";
            return false;
        }
    }
    if (!m.error.empty()) {
        err = m.error;
        return false;
    }
    m.stats.wait_us += now_us() - start;
    m.tickets.erase(it);
    return true;
}

void PleReader::set_keepalive(double period_ms, double window_s) {
    Impl& m = *impl_;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.keep_us = m.threaded && period_ms > 0 ? period_ms * 1000.0 : 0.0;
        m.keep_window_us = window_s > 0 ? window_s * 1e6 : 0.0;
    }
    m.cv_work.notify_all();
}

void PleReader::set_injected_delay_us(double delay_us) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->delay_us = delay_us < 0 ? 0 : delay_us;
}
void PleReader::set_injected_failures(uint32_t n) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->fail_next = n;
}
const ReaderStats& PleReader::stats() const { return impl_->stats; }
ReaderStats PleReader::snapshot() const {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    return m.stats;
}
void PleReader::reset_stats() {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();   // the worker may be counting a keep-alive read
    m.stats = ReaderStats{};
    m.ring_pos = 0;
}
uint64_t PleReader::cache_capacity() const { return impl_->cache.sets * WAYS; }
uint64_t PleReader::cache_size() const { return impl_->cache.used; }

}   // namespace lamina::ngram
