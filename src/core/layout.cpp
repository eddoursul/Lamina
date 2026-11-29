// src/core/layout.cpp - see include/lamina/core/layout.hpp.
#include "lamina/core/layout.hpp"

namespace lamina::core {

std::string LayerView::name(const char* suffix) const { return "blk." + std::to_string(layer_) + "." + suffix; }

}   // namespace lamina::core
