// src/core/kv_spans.cpp - see include/lamina/core/kv_spans.hpp.
#include "lamina/core/kv_spans.hpp"

#include "lamina/core/cuda_host.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/platform/workers.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <map>
#include <system_error>

namespace lamina::core {

namespace {

bool queue_copy(const KvSpan& s, bool to_host, cudaStream_t stream) {
    if (s.width == 0 || s.rows == 0) return true;
    void* const to = to_host ? s.host : s.at;
    const void* const from = to_host ? s.at : s.host;
    if (s.rows == 1) return soft(cudaMemcpyAsync(to, from, s.width, cudaMemcpyDefault, stream));
    return soft(cudaMemcpy2DAsync(to, to_host ? s.host_pitch : s.pitch, from, to_host ? s.pitch : s.host_pitch, s.width,
                                  s.rows, cudaMemcpyDefault, stream));
}

bool wait_streams(const std::vector<KvSpan>& spans) {
    std::map<void*, int> streams;
    for (const KvSpan& s : spans) streams.emplace(s.stream, s.dev);
    bool ok = true;
    for (const auto& [stream, dev] : streams) {
        const OnDevice on(dev);
        ok = soft(cudaStreamSynchronize((cudaStream_t) stream)) && ok;
    }
    return ok;
}

/// Most bytes of a swap's piece: a region comes in one piece behind the one that leaves, both directions busy
constexpr size_t kSwapPiece = 8ull << 20;

/// Part `i` of `s` cut every `step` bytes (one row) or every `step` rows, empty past its end
KvSpan part_of(const KvSpan& s, size_t i, size_t step) {
    KvSpan p = s;
    size_t& size = s.rows == 1 ? p.width : p.rows;
    const size_t at = std::min(i * step, size);
    size = std::min(step, size - at);
    p.at += s.rows == 1 ? at : at * s.pitch;
    p.host += s.rows == 1 ? at : at * s.host_pitch;
    return p;
}

/// `out` and `in` cut into pieces at the same places of each region
void cut_alike(std::vector<KvSpan>& out, std::vector<KvSpan>& in) {
    std::vector<KvSpan> o, n;
    for (size_t r = 0; r < out.size(); ++r) {
        const size_t width = std::max({out[r].width, in[r].width, (size_t) 1});
        const bool flat = out[r].rows == 1;
        const size_t step = flat ? kSwapPiece : std::max<size_t>(1, kSwapPiece / width);
        const size_t size = flat ? width : out[r].rows;
        for (size_t i = 0; i * step < size; ++i) {
            o.push_back(part_of(out[r], i, step));
            n.push_back(part_of(in[r], i, step));
        }
    }
    out = std::move(o);
    in = std::move(n);
}

/// A stream on each of the spans' devices for the copies out, beside the engine's own
class OutStreams {
public:
    explicit OutStreams(const std::vector<KvSpan>& spans) {
        for (const KvSpan& s : spans) {
            if (at_.count(s.dev) != 0) continue;
            const OnDevice on(s.dev);
            cudaStream_t stream = nullptr;
            ok_ = soft(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)) && ok_;
            at_[s.dev] = stream;
        }
    }
    ~OutStreams() {
        for (const auto& [dev, stream] : at_) {
            const OnDevice on(dev);
            if (stream != nullptr) (void) soft(cudaStreamDestroy(stream));
        }
    }
    OutStreams(const OutStreams&) = delete;
    OutStreams& operator=(const OutStreams&) = delete;
    bool ok() const { return ok_; }
    cudaStream_t of(int dev) const { return at_.at(dev); }

private:
    std::map<int, cudaStream_t> at_;
    bool ok_ = true;
};

}   // namespace

KvSpan kv_rows_span(void* at, size_t heads, size_t cap, size_t cell, int64_t lo, int64_t hi, int64_t held,
                    uint8_t*& host, void* stream) {
    KvSpan s;
    (void) soft(cudaGetDevice(&s.dev));
    s.stream = stream;
    s.at = static_cast<uint8_t*>(at) + (size_t) lo * cell;
    s.pitch = cap * cell;
    s.host = host;
    s.host_pitch = (size_t) (held - lo) * cell;
    s.width = (size_t) (hi - lo) * cell;
    s.rows = heads;
    host += heads * s.host_pitch;
    return s;
}

bool kv_spans_copy(const std::vector<KvSpan>& from, const std::vector<KvSpan>& to) {
    bool ok = from.size() == to.size();
    for (size_t i = 0; ok && i < to.size(); ++i) {
        const OnDevice on(to[i].dev);
        ok = soft(cudaMemcpy2DAsync(to[i].at, to[i].pitch, from[i].at, from[i].pitch, to[i].width, to[i].rows,
                                    cudaMemcpyDeviceToDevice, (cudaStream_t) to[i].stream));
    }
    return ok;
}

bool kv_spans_queue(const std::vector<KvSpan>& spans, bool to_host) {
    return std::all_of(spans.begin(), spans.end(), [&](const KvSpan& s) {
        const OnDevice on(s.dev);
        return queue_copy(s, to_host, (cudaStream_t) s.stream);
    });
}

bool kv_spans_swap_ready(const std::vector<KvSpan>& spans) {
    static const bool wanted = [] {
        const char* v = std::getenv("LAMINA_KV_SWAP");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return wanted && !spans.empty() && std::all_of(spans.begin(), spans.end(), [](const KvSpan& s) {
               int engines = 0;
               return !gpu_wddm(s.dev) && soft(cudaDeviceGetAttribute(&engines, cudaDevAttrAsyncEngineCount, s.dev)) &&
                      engines > 1;
           });
}

KvSwapped kv_spans_swap(std::vector<KvSpan> out, std::vector<KvSpan> in) {
    const OutStreams streams(out);
    KvSwapped done;
    if (out.size() != in.size() || !streams.ok() || !wait_streams(out) || !wait_streams(in)) return done;
    cut_alike(out, in);
    std::atomic<size_t> left{0};   // the pieces whose cells have left (or never will: a failed copy)
    done.out = true;
    auto send = [&] {
        for (size_t i = 0; i < out.size(); ++i) {
            const OnDevice on(out[i].dev);
            const cudaStream_t stream = streams.of(out[i].dev);
            done.out = queue_copy(out[i], true, stream) && soft(cudaStreamSynchronize(stream)) && done.out;
            left.store(i + 1, std::memory_order_release);
            left.notify_one();
        }
    };
    platform::JoiningThread sender;
    try {
        // (off the host loop's core: a pageable copy keeps a core busy, and the two would share one)
        sender.start([&send, free = kernels::cpu::HostPin::before()] {
            kernels::cpu::restore_thread_affinity(free);
            send();
        });
    } catch (const std::system_error&) {   // no thread to be had: one after the other
        send();
    }
    done.in = true;
    for (size_t i = 0; i < in.size(); ++i) {
        for (size_t n = left.load(std::memory_order_acquire); n <= i; n = left.load(std::memory_order_acquire))
            left.wait(n, std::memory_order_acquire);
        const OnDevice on(in[i].dev);
        done.in = queue_copy(in[i], false, (cudaStream_t) in[i].stream) && done.in;
    }
    sender.join();
    done.in = wait_streams(in) && done.in;
    return done;
}

}   // namespace lamina::core
