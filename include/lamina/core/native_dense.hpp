#pragma once

#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace lamina {
class GgufFile;
}

namespace lamina::core {
class WeightTable;

/// Whether `name` is a tensor of a layer past the model's trunk of `n_layers` layers (blk.N, N >= n_layers): an in-file
/// MTP block's, which the trunk's path does not read (the draft layer does: core/mtp.hpp)
bool past_trunk(const std::string& name, int64_t n_layers);
/// The trunk's layers of the model whose metadata shard is `meta`: block_count less nextn_predict_layers (as
/// lamina::read_geometry counts them); every layer where it names no block count
int64_t trunk_layers(const lamina::GgufFile& meta);
/// The dense matrices NativeDense serves in their GGUF form: a trunk layer's projections and its shared expert
/// (blk.N.attn_qkv / attn_gate / ssm_out / attn_q / attn_k / attn_v / attn_output / ffn_{gate,up,down}_shexp), and
/// with `include_ple_key` its PLE block's key (blk.N.ple_key.weight)
bool native_dense_name(const std::string& name, bool include_ple_key, int64_t n_layers);
/// Whether NativeDense serves the tensor `name` of `type` (a native_dense_name): a type the native MMVQ reads, or BF16
/// for a projection (llama.cpp's MMVF in a window, the BF16 product in a prompt; a BF16 PLE key is the pack's form)
bool native_dense_served(const std::string& name, uint32_t type, bool include_ple_key, int64_t n_layers);
/// The bytes of a served matrix of `type`, n_out rows of n_in values
uint64_t native_dense_bytes(uint32_t type, int64_t n_in, int64_t n_out);
/// The hyper-connection matrices HcQ8 keeps in 8 bits: hc_attn_down / hc_attn_up / hc_ffn_down / hc_ffn_up of each
/// trunk layer, output_hc_down and output_hc_up, of a type it takes (hc_q8_type)
bool hc_q8_name(const std::string& name, int64_t n_layers);
/// The types HcQ8 takes: Q8_0 (as stored), BF16, F16 and F32 (rounded); a matrix of another type keeps its BF16 copy
bool hc_q8_type(uint32_t type);
/// NativeDense::load's checks of the shards' directories, a shard at a time in their order: the split metadata of a
/// later shard against the first's (its architecture checked by the caller), each tensor's block geometry, extent and
/// span inside the payload, no two spans overlapping.  "" or what fails ("native dense: ...").
struct ShardDirectory {
    std::string check(const lamina::GgufFile& gguf);

private:
    std::set<uint64_t> numbers_;
    uint64_t split_count_ = 0, split_tensors_ = 0;
    bool have_architecture_ = false;
    std::string first_arch_;
};

// Experimental GDN/QSA/shared-expert projection overrides. Upload unchanged native GGUF
// blocks (or BF16 rows) once, then attach them to the matching canonical WeightRef. Unsupported
// types retain their canonical paths. Owns one Q8_1 scratch vector shared by all
// these projections, so use one ordered session stream and keep this object
// alive until all graphs that reference it have been destroyed and synchronized.
class NativeDense {
public:
    NativeDense() = default;
    ~NativeDense();
    NativeDense(const NativeDense&) = delete;
    NativeDense& operator=(const NativeDense&) = delete;
    bool load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
              bool include_ple_key = false);
    /// The canonical tensor names `load` would serve natively from these shards (eligible name,
    /// supported type, 2-D), read from the GGUF headers only - so the canonical arena can skip them.
    static bool served_names(const std::vector<std::string>& shards, bool include_ple_key, std::set<std::string>& out,
                             std::string& err);
    uint64_t weight_bytes() const { return bytes_; }
    size_t tensor_count() const { return weights_.size(); }

private:
    std::vector<void*> weights_;
    void* scratch_ = nullptr;
    uint64_t bytes_ = 0;
};
/// --hc-q8: the hyper-connection projections' down and up matrices (hc_attn_*, hc_ffn_*, output_hc_*) only in 8 bits:
/// int8 codes and an f16 scale a 32 values, the GGUF's own Q8_0 values where it stores them so (UD-Q4_K_XL), else its
/// values rounded as ggml's quantize_row_q8_0_ref rounds them (IQ3_S's BF16).  Attached to the canonical WeightRef
/// (hc_codes, hc_scales), whose BF16 copy the arena skips (`names`): the verify window reads them in 8 bits (fused_gr's
/// q_down / q_up), the prompt path dequantizes them to BF16 once a layer (Q8_0 ones bitwise the pack's copy).
class HcQ8 {
public:
    HcQ8() = default;
    ~HcQ8();
    HcQ8(const HcQ8&) = delete;
    HcQ8& operator=(const HcQ8&) = delete;
    bool load(const std::vector<std::string>& shards, WeightTable& table, std::string& err);
    /// The canonical names of these matrices in the shards (from the headers only), for the arena to skip.
    static bool names(const std::vector<std::string>& shards, std::set<std::string>& out, std::string& err);
    uint64_t bytes() const { return bytes_; }
    size_t matrices() const { return allocs_.size() / 2; }
    size_t stored_q8_0() const { return q8_0_; }   ///< of them taken as the GGUF stores them
private:
    std::vector<void*> allocs_;
    uint64_t bytes_ = 0;
    size_t q8_0_ = 0;
};
}   // namespace lamina::core
