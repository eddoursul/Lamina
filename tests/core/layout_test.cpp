// tests/core/layout_test.cpp - layout.hpp: a layer's tensors found by their blk.<layer>. names (a missing one null),
// and the QSA kernels' shapes from a model's geometry, core's and the kernels' alike for every compiled shape (each
// takes some fields from the geometry and the rest from the real artifact's; they agree while the compiled shapes pin
// those).  CPU only, a few milliseconds.
#include "lamina/core/layout.hpp"

#include <cstdio>
#include <string>

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

bool same(const lamina::kernels::QsaShapes& a, const lamina::kernels::QsaShapes& b) {
    return a.n_head == b.n_head && a.n_head_kv == b.n_head_kv && a.head_dim == b.head_dim && a.n_rot == b.n_rot &&
           a.idx_n_head == b.idx_n_head && a.idx_dim == b.idx_dim && a.idx_block == b.idx_block &&
           a.idx_top_k == b.idx_top_k && a.page_size == b.page_size;
}

}   // namespace

int main() {
    using namespace lamina::core;
    std::printf("layout_test\n");

    WeightTable table;
    WeightRef qkv;
    qkv.ne0 = 7;
    table.put("blk.3.attn_qkv.weight", qkv);
    const LayerView three(table, 3), four(table, 4);
    check(three.layer() == 3 && three.name("attn_qkv.weight") == "blk.3.attn_qkv.weight", "a layer's name");
    const WeightRef* got = three.get("attn_qkv.weight");
    check(got != nullptr && got->ne0 == 7, "its tensor found by name");
    check(three.get("attn_q.weight") == nullptr, "a tensor its layer lacks: null");
    check(four.get("attn_qkv.weight") == nullptr, "another layer's: null");

    for (int s = 0; s < kShapeCount; ++s) {
        const ModelGeometry& g = kCompiledShapes[s];
        const lamina::kernels::QsaShapes core = qsa_shapes(g), kern = lamina::kernels::qsa_shapes(g);
        check(same(core, kern), std::string(kShapeTitles[s]) + ": core's and the kernels' QSA shapes agree");
        check(core.n_head == g.n_head && core.n_head_kv == g.n_head_kv && core.head_dim == g.head_dim &&
                  core.n_rot == g.n_rot && core.idx_n_head == g.idx_q_heads && core.idx_dim == g.idx_key_dim &&
                  core.idx_block == g.idx_block && core.idx_top_k == g.idx_top_k,
              std::string(kShapeTitles[s]) + ": every field from its geometry");
    }
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
