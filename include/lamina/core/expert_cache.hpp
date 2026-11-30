// include/lamina/core/expert_cache.hpp - the VRAM-resident expert tier.
//
// **WHY THIS EXISTS, IN ONE PARAGRAPH.** The CPU expert pool is the engine's largest single cost: measured,
// **663.6 MB of expert bytes per token at ~40 GB/s = 16.2 ms**, on a token of ~53 ms, and the pipeline was
// measured hiding **1.055 ms of 19.035** - the CPU work is 96% exposed because the residual chain is
// strictly serial. The only way past it is to stop reading those bytes: put some of the 48 x 512 experts in
// VRAM and let the GPU compute them, so the CPU reads only the misses.
//
// **THE DESIGN IS SIZED AGAINST MEASUREMENTS, NOT AGAINST ASSUMPTIONS.**
//
//   * `h_expert` at 4,105 slots, **ten-fold leave-one-out: 0.6447 [0.6110, 0.6750]**.
//     The 0.6573 the README published is in-sample and 0.4720 measured a single-prompt CORPUS, not the metric.
//   * VRAM, measured on a live run rather than at startup: **6414 MiB free** with the engine at steady state,
//     against **5413 MiB** for 4,105 slots. It fits, with ~1 GB spare. A figure taken at startup, before the
//     dense arena exists, would not count.
//   * `h_layer` held-out is **0.0456** - only 4.6% of (layer, token) pairs have all ten experts resident - so
//     this cannot be a per-layer grouped kernel and the three-way split is not an optimisation.
//
// **WHAT THIS FILE IS.** The SLOT STORAGE and the RESIDENCY TABLE: it allocates the VRAM, fills it from the host
// arena, and answers `(layer, expert) -> slot or -1`. It computes nothing itself: the GPU computes the experts it
// holds in the verify window's grouped kernels and the prompt path (the hit/miss split), and the CPU pool the rest.
// (Written when nothing consumed the slots yet and `--expert-cache` defaulted to 0; the presets use `auto`.)
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "lamina/core/vmm.hpp"
#include "lamina/platform/units.hpp"

namespace lamina::core {

/// Where one expert's VRAM lives, or -1.  `int32_t` and not a bool because the slot index is what the kernel
/// needs, and a table that has to be re-derived from a bitmask is a table that will be re-derived differently
/// in the two places that use it.
inline constexpr int32_t kNotResident = -1;

/// --expert-profile builtin: the profile of the model's shape among those built into the programs
/// (data/expert-profiles: Qwen3.8-Flash-Next's 48 x 512, Inkling 2 Mini's 24 x 128), the one --serve starts from
/// when no profile is named.
inline constexpr const char* kBuiltinExpertProfile = "builtin";
/// Its bytes (a profile file's); empty when no built-in profile ranks a model of that shape.
std::string_view builtin_expert_profile(int64_t n_layers, int64_t n_expert);
/// An earlier install's config names Flash-Next's profile as a file of the clone, data/expert-profile.bin, which
/// has moved (data/expert-profiles/qwen3.8-flash-next.bin): true for such a path that is not there.  The built-in
/// profile takes its place (read_expert_profile says so once).
bool legacy_expert_profile_path(const std::string& path);

/// **THE STATIC RESIDENCY PLAN, READ BACK FROM THE FILE `tools/make_profile.py` WROTE.**
///
/// `profile.bin` is `STRP`, then `version, n_layers, n_expert, slots, n_ranked`, then `n_ranked` `(layer,
/// expert)` pairs ranked by descending routing frequency, then a `n_layers x n_expert` frequency table.
///
/// **WHY A PROFILE AND NOT THE COMPULSORY-MISS POLICY THIS ENGINE ALREADY HAD.**  Compulsory-miss fills with
/// the first `S` DISTINCT experts the run happens to route, which on this workload is whatever the prompt
/// touched first - it measured `h = 0.4864`.  A profile ranked by frequency over a whole trace is what the
/// ten-fold `0.6447` above refers to, and the CPU's half of the drain is linear in `h`, so the gap is worth about
/// 4 ms of drain.  The point of reading it from a file is that a profile built on ONE prompt can be scored on
/// ANOTHER, which is the only way to know whether it transfers.
///
/// The frequency table is not returned: it is the profile's own working, and the engine measures `h` by
/// running rather than by re-deriving what the file claims.  `path` kBuiltinExpertProfile reads the built-in one
/// of this shape.
bool read_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err);

/// #477 (--expert-profile-save): what the adaptive tier learned, as a profile ranking EVERY (layer, expert) pair -
/// the experts resident in VRAM now first (where the swaps left the cache), then the rest; within each, by `heat`
/// (the routing the adaptive tier counted since the start, descending), then by `prior` (the profile the engine
/// started from: an expert this run never routed keeps its old place), then by index.  A start from it begins
/// where this one ended; one with more slots adds the hottest of the rest, one with fewer keeps the hottest.
/// `resident` and `heat`: n_layers x n_expert entries (`heat` may be empty: no counts, the prior decides).
std::vector<std::pair<int32_t, int32_t>> rank_learned_profile(int64_t n_layers, int64_t n_expert,
                                                              const std::vector<uint8_t>& resident,
                                                              const std::vector<double>& heat,
                                                              const std::vector<std::pair<int32_t, int32_t>>& prior);

/// Lamina's learned profile: every (layer, expert) pair ranked by its share of its layer's routing counted in this run
/// (`heat`, n_layers x n_expert) plus `w` times a share estimated from `prior` (the profile the engine started from: a
/// pair's 1 / (rank + 1), normalized over its layer), then by its prior rank, then by index. Against upstream's order
/// (the experts resident in VRAM first, then the counts) it keeps the generally routed experts a start places on the
/// GPUs: on content other than the run's it lost less (UD-Q4_K_XL after a 16K prompt +2.0% a round against +8.0%).
/// `per_layer` false: both shares taken over all pairs instead (a model whose looped layers count each visit), the
/// prior's sum added up place by place.
std::vector<std::pair<int32_t, int32_t>> blend_learned_profile(int64_t n_layers, int64_t n_expert,
                                                               const std::vector<double>& heat,
                                                               const std::vector<std::pair<int32_t, int32_t>>& prior,
                                                               double w = 1.0, bool per_layer = true);

/// #477: writes `ranked` in tools/make_profile.py's format, byte for byte: `STRP`, `1, n_layers, n_expert,
/// n_ranked, n_ranked` (uint32), the pairs (uint16 layer, uint16 expert), then the n_layers x n_expert int32 table
/// of each pair's rank (-1: not ranked).  Atomically: a `<path>.tmp` beside it, renamed over `path` once complete,
/// so a reader (the next start) never sees half a file.  False with `err` when it could not be written.
bool write_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err);

/// Free device memory for the expert cache.  On a unified memory system - one memory for the CPU and the GPU, such as
/// the DGX Spark (GB10); CUDA reports it as cudaDevAttrIntegrated - cudaMemGetInfo counts only MemFree, not the page
/// cache - which, with the experts read from the GGUF in place, is mostly those files' clean pages and gives way to a
/// device allocation.  There the figure is MemAvailable less 6 GiB for the OS and the
/// engine's host side (LAMINA_UMA_HEADROOM_GIB).  Elsewhere it is cudaMemGetInfo's.
size_t device_free_bytes();

class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    /// Allocates `n_slots * blob_bytes` of DEVICE memory and a `n_layers * n_expert` residency table, and
    /// **CHECKS THE ALLOCATION AGAINST WHAT THE CARD ACTUALLY HAS** rather than assuming the planner was right.
    /// A cache that silently allocates less than it was asked for would report a hit rate for slots it does
    /// not have, which is the shape of error this project keeps paying for.
    /// `vmm`, for the elastic K/V (--kv-grow): the arena in a VMM range (vmm.hpp) instead of one cudaMalloc, so the K/V
    /// can take single chunks of it and give them back; one cudaMalloc where VMM is not available.
    bool open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes, std::string& err,
              bool vmm = false);
    /// Slots of the given sizes, back to back (a native pack's blobs differ per layer, and a
    /// profile-filled tier never moves an expert to another layer's slot, so each slot keeps its first size), each
    /// taking slot_stride of its blob.
    bool open_sized(const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert, std::string& err,
                    bool vmm = false);
    /// A sized slot's bytes: its blob, then room for the bytes the prompt path's MMQ reads past the blob's last
    /// matrix where it reads the expert in its slot (prefill/experts.cpp; Q8_0's down 136), 256-byte aligned.  Every
    /// place that sizes slots counts them with it.
    static constexpr int64_t kSlotGuard = 256;
    static int64_t slot_stride(int64_t blob) { return (blob + kSlotGuard + 255) / 256 * 256; }
    /// Byte offset of each slot in the arena (null for uniform slots).
    const uint64_t* slot_offsets() const { return off_.empty() ? nullptr : off_.data(); }
    void close();

    bool valid() const { return base_ != nullptr; }
    /// The slots `open` allocated.
    int64_t slots() const { return slots_; }
    /// Slots actually claimed.  Not the same as `slots()` - the cache does not evict, so a run that routes
    /// fewer distinct experts than there are slots leaves the rest empty.
    int64_t resident() const { return next_free_; }
    /// The bytes of every slot.
    int64_t bytes() const { return slot_end(slots_); }
    double gib() const { return (double) bytes() / kGiB; }

    /// `(layer, expert)` -> slot index, or `kNotResident`.  Bounds-checked: a bad layer or expert returns
    /// `kNotResident` rather than reading whatever is adjacent in the table.
    int32_t slot_of(int64_t layer, int64_t expert) const;
    /// Claims the next free slot for `(layer, expert)`.  Returns the slot, or `kNotResident` when the cache is
    /// full - **it never evicts**: a resident gives way only through `replace`, which the adaptive tier
    /// (`adaptive_tier.hpp`) calls on its decayed routing counts.
    int32_t admit(int64_t layer, int64_t expert);

    /// Publish a same-layer replacement after its slot copy has completed.
    void replace(int64_t layer, int32_t old_expert, int32_t new_expert) {
        auto& old = residency_[(size_t) layer * n_expert_ + old_expert];
        residency_[(size_t) layer * n_expert_ + new_expert] = old;
        old = kNotResident;
    }

    /// The device address of one slot.
    uint8_t* device_slot(int32_t slot);
    const uint8_t* device_slot(int32_t slot) const;

    /// Copies `(layer, expert)`'s blob from `host_blob` into `slot` on `stream`.  Asynchronous: the caller
    /// orders it.  Returns false if the indices are out of range rather than reading past the arena.
    /// `bytes`: the blob's own size when it is smaller than the slot (a native pack); 0 = the slot.
    bool fill_slot(int32_t slot, const uint8_t* host_blob, void* stream, std::string& err, int64_t bytes = 0);

    /// **THE SAME COPY, BUT BLOCKING, AND THE PROFILE FILL NEEDS IT.**  `fill_slot` is asynchronous because on
    /// the token path the fill and the kernel that reads it are ordered by one stream and waiting would be a
    /// synchronisation per layer.  At STARTUP there is no such ordering to lean on: the source is pageable host
    /// memory, `verify_slot` reads the slot back on the LEGACY stream, and a legacy-stream copy is not ordered
    /// against a `cudaStreamNonBlocking` one.  The first version used the async form and `verify_slot` refused
    /// the whole run with "slot 0 differs from the arena at byte 0" - which is the check doing its job.
    bool fill_slot_blocking(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);
    /// perf-review D-4: `fill_slot_blocking`'s copy on the same (legacy) stream, but queued: many slots are refilled
    /// with one `sync_queued` at the end instead of a wait per slot. Same ordering against earlier work, same bytes.
    bool fill_slot_queued(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);
    bool sync_queued(std::string& err);

    /// Reads `slot` back to the host and compares it to `host_blob`, byte for byte.  **THE ONLY THING THAT SAYS
    /// THE CACHE HOLDS THE EXPERT IT CLAIMS TO.**  A slot table that is right about indices and wrong about
    /// bytes produces a plausible token, which is exactly the failure this project has paid for most often.
    bool verify_slot(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes = 0);

    /// Slots filled so far, for the startup report.
    int64_t fills() const { return fills_; }

    /// The arena's range (null: one cudaMalloc).
    VmmRange* vmm_range() { return vmm_.get(); }
    /// Byte offset of slot `s` in the arena (s == slots(): the end).
    uint64_t slot_offset(int64_t s) const { return off_.empty() ? (uint64_t) s * (uint64_t) blob_ : off_[(size_t) s]; }

private:
    int64_t slot_end(int64_t n) const { return off_.empty() ? n * blob_ : (int64_t) off_[(size_t) n]; }
    uint8_t* base_ = nullptr;
    std::unique_ptr<VmmRange> vmm_;    ///< the arena's range when it is in VMM (open's `vmm`)
    std::vector<int32_t> residency_;   ///< [n_layers * n_expert] -> slot or kNotResident
    int64_t slots_ = 0;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    int64_t blob_ = 0;
    int64_t next_free_ = 0;
    int64_t fills_ = 0;
    std::vector<uint64_t> off_;   ///< slot offsets (slots + 1 entries) when sized
};

/// Copies `n` pinned host blobs into VRAM on `stream` as one submission (cudaMemcpyBatchAsync: the copies in any
/// order, the batch in the stream's).  Under WDDM a copy submitted alone raises an interrupt when it completes, on the
/// CPU its GPU's interrupts go to (~10 us there, in the ISR and a DPC); a batch raises one.
bool copy_blobs(void* const* dst, const void* const* src, const size_t* bytes, size_t n, void* stream);
/// The same `n` copies as one submission where every source is `pinned` (copy_blobs), else - and where the runtime
/// refuses the batch - one cudaMemcpyAsync each (a pageable source is staged by the driver).  False when a copy fails
/// (its error the thread's last).
bool copy_runs(void* const* dst, const void* const* src, const size_t* bytes, size_t n, bool pinned, void* stream);

}   // namespace lamina::core
