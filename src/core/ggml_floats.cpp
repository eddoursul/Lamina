// src/core/ggml_floats.cpp - see include/lamina/core/ggml_floats.hpp.
#include "lamina/core/ggml_floats.hpp"

#include "lamina/artifact/dequant.hpp"
#include "lamina/artifact/ggml_type.hpp"

#include "ggml.h"

namespace lamina::core {
namespace {

/// ggml dequantizes `type`, its blocks this engine's (a ggml of another block layout reads its own bytes otherwise)
bool ggml_dequantizes(uint32_t type) {
    int elems = 0, bytes = 0;
    if (type >= (uint32_t) GGML_TYPE_COUNT || !lamina::block_geometry(type, elems, bytes)) return false;
    const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) type);
    return tr->to_float != nullptr && tr->blck_size == elems && tr->type_size == (size_t) bytes;
}

}   // namespace

bool floats_readable(uint32_t type) {
    return type == GgmlType::F32 || type == GgmlType::F16 || type == GgmlType::BF16 || ggml_dequantizes(type);
}

bool read_floats(uint32_t type, const uint8_t* src, size_t n, float* out) {
    if (lamina::widen_floats(type, src, n, out)) return true;
    if (!ggml_dequantizes(type)) return false;
    ggml_get_type_traits((ggml_type) type)->to_float(src, out, (int64_t) n);
    return true;
}

}   // namespace lamina::core
