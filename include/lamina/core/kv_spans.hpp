// include/lamina/core/kv_spans.hpp - a conversation's K/V cells as the device regions a parked copy is made of, and the
// two copies of a conversation switch at once: one conversation's regions leave while the other's come in, each piece
// once the cells there have left.  A card with a copy engine for each direction then uses its link both ways.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace lamina::core {

/// `rows` rows of `width` bytes on a device, `pitch` apart, and their place in the copy, `host_pitch` apart
struct KvSpan {
    int dev = 0;
    void* stream = nullptr;   ///< the engine's stream on `dev` (cudaStream_t)
    uint8_t* at = nullptr;
    size_t pitch = 0;
    uint8_t* host = nullptr;
    size_t host_pitch = 0;
    size_t width = 0, rows = 0;
};

/// Cells [lo, hi) of each of `heads` rows of `cap` cells of `cell` bytes at `at` (a layer's K or V) on the current
/// device, and `host`, where they lie in rows of held - lo cells; `host` moves past them.
KvSpan kv_rows_span(void* at, size_t heads, size_t cap, size_t cell, int64_t lo, int64_t hi, int64_t held,
                    uint8_t*& host, void* stream);

/// Every span's copy queued on its stream; false where one failed (its error cleared).
bool kv_spans_queue(const std::vector<KvSpan>& spans, bool to_host);

/// `from`'s regions into `to`'s, the same rows of another session on the same devices, queued on `to`'s streams (their
/// places in a copy unread); false where one failed.
bool kv_spans_copy(const std::vector<KvSpan>& from, const std::vector<KvSpan>& to);

/// Whether `spans`' devices copy both ways at once: two copy engines, and no WDDM (it uses one).  LAMINA_KV_SWAP=0:
/// never.
bool kv_spans_swap_ready(const std::vector<KvSpan>& spans);

/// Whether each direction's copies ended well
struct KvSwapped {
    bool out = false, in = false;
};
/// `out` to the host and `in` to the device at once, ended on return.  Both list the same regions in the same order
/// (the cells of each may differ in number); a piece of a region comes in once what lay there has left.  The spans'
/// streams are waited for first.
KvSwapped kv_spans_swap(std::vector<KvSpan> out, std::vector<KvSpan> in);

}   // namespace lamina::core
