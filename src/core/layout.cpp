// src/core/layout.cpp - see include/lamina/core/layout.hpp.
#include "lamina/core/layout.hpp"

namespace lamina::core {
namespace {

std::string block_name(int64_t layer, const char* suffix) { return "blk." + std::to_string(layer) + "." + suffix; }

}   // namespace

std::string LayerView::name(const char* suffix) const { return block_name(layer_, suffix); }

std::string FlashLayer::name(const WeightRef* const& slot) const {
    const char* found = "?";
    for_each_flash_tensor(*this, qsa, [&](const char* suffix, const WeightRef* const& member) {
        if (&member == &slot) found = suffix;
    });
    return block_name(layer, found);
}

bool bind_flash_layer(const WeightTable& wt, const ModelGeometry& g, int64_t l, FlashLayer& L, std::string& err) {
    L = FlashLayer{};
    L.layer = l;
    L.qsa = is_qsa_layer(g, l);
    const LayerView v(wt, l);
    bool ok = true;
    for_each_flash_tensor(L, L.qsa, [&](const char* suffix, const WeightRef*& slot) {
        slot = v.get(suffix);
        if (slot == nullptr && ok) {
            err = v.name(suffix) + " is missing";
            ok = false;
        }
    });
    L.cvec = v.get("cvec");
    return ok;
}

}   // namespace lamina::core
