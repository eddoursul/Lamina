// include/lamina/core/layout.hpp - the pack's tensors resolved by name per layer, and the QSA kernels' shapes from the
// model's geometry.
#pragma once

#include "lamina/core/geometry.hpp"
#include "lamina/core/weights.hpp"
#include "lamina/kernels/qsa.hpp"

#include <cstdint>
#include <string>

namespace lamina::core {

/// The shapes the QSA kernels want, every one from the model's geometry; only the KV page size is the
/// kernels' own choice (`qsa_real_shapes`).
inline lamina::kernels::QsaShapes qsa_shapes(const ModelGeometry& g) {
    lamina::kernels::QsaShapes s = lamina::kernels::qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.n_rot = g.n_rot;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_block = g.idx_block;
    s.idx_top_k = g.idx_top_k;
    return s;
}

/// One layer's tensors, resolved by NAME.  `get("attn_qkv.weight")` looks up `blk.<layer>.attn_qkv.weight`
/// and returns null if the pack does not have it - a null is information, because a GDN layer has no
/// `attn_q` and a QSA layer has no `attn_qkv`.
///
/// Holds a reference to the table; the table must outlive it.
class LayerView {
public:
    LayerView(const WeightTable& table, int64_t layer) : table_(&table), layer_(layer) {}

    int64_t layer() const { return layer_; }
    std::string name(const char* suffix) const;
    const WeightRef* get(const char* suffix) const { return table_->find(name(suffix)); }

private:
    const WeightTable* table_;
    int64_t layer_;
};

}   // namespace lamina::core
