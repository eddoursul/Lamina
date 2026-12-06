// include/lamina/core/weights.hpp - the dense weights, loaded into VRAM.
//
// The loader reads a flat index (the index.txt text of `PackContents`: the pack computed from the GGUF at load),
// copies each tensor the pack's dense.bin holds into one arena at a recorded offset, in the form the pack converted
// it to (BF16, F16 or F32), and hands back a name -> WeightRef map; a tensor the GGUF form alone holds (NativeDense's
// projections, the native head) keeps its row's shape and no bytes.  It does not know what any tensor MEANS:
// geometry, forms and semantics belong to the caller.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>

namespace lamina::core {

/// The pack, held in memory: index.txt's text and dense.bin's bytes, made when they are read.  core::PackImage
/// (pack_image.hpp) computes them from the model's GGUF at load; the loader takes them through this interface, so it
/// needs no GGUF reader.  dense.bin is the pack's only file.
class PackContents {
public:
    virtual ~PackContents() = default;
    /// index.txt
    virtual const std::string& index_text() const = 0;
    /// dense.bin's bytes [offset, offset + n) into `dst`; false with `err` (a read that failed, a value refused)
    virtual bool read(uint64_t offset, size_t n, void* dst, std::string& err) const = 0;
    /// The pack, for messages.
    virtual std::string where() const = 0;
};

/// The form a tensor's bytes are in: the index row's kind, which the pack decides.
enum class WeightKind : int {
    Native = 0,   ///< none in dense.bin: the GGUF form alone holds the tensor
    Bf16 = 1,
    F32 = 2,
    F16 = 3,
};

struct WeightRef {
    const void* data = nullptr;   ///< device pointer inside the arena
    uint64_t bytes = 0;
    int64_t ne0 = 0;   ///< the index's shape, ne0 the CONTIGUOUS axis
    int64_t ne1 = 0;
    int64_t elements = 0;
    WeightKind kind = WeightKind::Native;

    // Optional native GGUF projection, owned by NativeDense. All references in
    // one table share its scratch and must execute on one ordered session stream.
    const void* native_data = nullptr;
    void* native_q8_1 = nullptr;
    int native_type = -1;
    /// A hyper-connection projection in 8 bits (HcQ8): int8 codes [ne1][ne0] and an f16 scale a 32 values, for the
    /// verify window's read; every other path keeps the pack's BF16 `data`.
    const int8_t* hc_codes = nullptr;
    const uint16_t* hc_scales = nullptr;
    /// False when the loader SKIPPED this tensor's bytes because another form serves it (native GGUF projections,
    /// the native head).  The metadata above stays valid; `data` is null.
    bool resident = true;
};

class WeightTable {
public:
    /// The arena size the index asks for, readable WITHOUT loading anything - so a caller can size its
    /// `DeviceArena` before committing to the load, and a plan that cannot fit is refused at startup rather
    /// than halfway through a 5 GB upload.
    /// With `skip`, the size of the compacted arena that holds every tensor EXCEPT the named ones.
    static bool pool_bytes(const PackContents& pack, uint64_t& out, std::string& err,
                           const std::set<std::string>* skip = nullptr);

    /// Load every tensor in the pack's index.txt into `arena_base`.
    ///
    /// `arena_bytes` MUST be at least `pool_bytes`; the loader checks rather than trusting the caller,
    /// because the failure mode otherwise is a device write past the end of the arena.
    /// With `skip`, the named tensors are not read: their rows keep their metadata with `data == nullptr` and
    /// `resident == false`, and the other tensors are packed into the compacted arena `pool_bytes` sized.  A
    /// WeightKind::Native row must be skipped.
    bool load(const PackContents& pack, void* arena_base, uint64_t arena_bytes, std::string& err,
              const std::set<std::string>* skip = nullptr);

    const WeightRef* find(const std::string& name) const;
    const std::map<std::string, WeightRef>& all() const { return table_; }
    /// `name`'s row as `ref` (a table of another GPU's copies of some tensors, prefill/split.hpp).
    void put(const std::string& name, const WeightRef& ref) { table_[name] = ref; }

private:
    friend class NativeDense;
    friend class HcQ8;
    std::map<std::string, WeightRef> table_;
};

}   // namespace lamina::core
