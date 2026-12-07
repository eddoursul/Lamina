// tests/core/layout_test.cpp - layout.hpp: a layer's tensors found by their blk.<layer>. names (a missing one null);
// a Flash-Next layer's bound by name (a GDN layer's and a QSA layer's, each member its own tensor, the first missing
// one named, a member's name for messages, the control vector optional); and the QSA kernels' shapes from a model's
// geometry, core's and the kernels' alike for every compiled shape (each takes some fields from the geometry and the
// rest from the real artifact's; they agree while the compiled shapes pin those).  CPU only, a few milliseconds.
#include "lamina/core/layout.hpp"

#include <cstdio>
#include <set>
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

    // a Flash-Next layer bound: every member its own tensor (each table row's ne0 tells it apart), the names a layer
    // kind lists the ones bound
    const ModelGeometry& g0 = kCompiledShapes[0];
    for (const int64_t l : {int64_t{0}, g0.qsa_interval - 1}) {
        const bool qsa = is_qsa_layer(g0, l);
        WeightTable flash;
        std::set<std::string> names;
        int64_t row = 0;
        const FlashLayer listed;
        for_each_flash_tensor(listed, qsa, [&](const char* suffix, const WeightRef* const&) {
            WeightRef r;
            r.ne0 = ++row;
            flash.put(LayerView(flash, l).name(suffix), r);
            names.insert(suffix);
        });
        const std::string kind = qsa ? "a QSA layer" : "a GDN layer";
        // (the hyper-connection reads' 8, the FFN's 5, the mixer's 10 or 9)
        check((int64_t) names.size() == row && row == (qsa ? 23 : 22),
              kind + ": " + std::to_string(row) + " tensors, each named once");
        FlashLayer L;
        std::string err;
        check(bind_flash_layer(flash, g0, l, L, err) && err.empty() && L.layer == l && L.qsa == qsa, kind + ": bound");
        std::set<int64_t> seen;
        bool distinct = true;
        for_each_flash_tensor(L, qsa, [&](const char* suffix, const WeightRef* const& slot) {
            distinct = distinct && slot != nullptr && seen.insert(slot->ne0).second &&
                       slot == flash.find(LayerView(flash, l).name(suffix));
        });
        check(distinct, kind + ": each member its own tensor");
        check(L.cvec == nullptr && (qsa ? L.qkv == nullptr : L.q == nullptr), kind + ": the other kind's members null");
        check(L.name(L.hc[1].inject) == "blk." + std::to_string(l) + ".hc_ffn_inject.weight" &&
                  L.name(L.router) == "blk." + std::to_string(l) + ".ffn_gate_inp.weight",
              kind + ": a member's name");
        WeightRef cv;
        flash.put(LayerView(flash, l).name("cvec"), cv);
        check(bind_flash_layer(flash, g0, l, L, err) && L.cvec == flash.find(LayerView(flash, l).name("cvec")),
              kind + ": its control vector bound");
    }
    {
        WeightTable none;
        FlashLayer L;
        std::string err;
        const bool bound = bind_flash_layer(none, g0, 5, L, err);
        check(!bound && err == "blk.5.hc_attn_norm.weight is missing",
              "a layer the table lacks: its first tensor named (" + err + ")");
    }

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
