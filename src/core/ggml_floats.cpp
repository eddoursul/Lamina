// src/core/ggml_floats.cpp - see include/lamina/core/ggml_floats.hpp.
#include "lamina/core/ggml_floats.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/f16_bits.hpp"

#include "ggml.h"

#include <cstring>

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
    switch (type) {
        case GgmlType::F32: std::memcpy(out, src, n * sizeof(float)); return true;
        case GgmlType::F16:
        case GgmlType::BF16:
            for (size_t i = 0; i < n; ++i) {
                uint16_t h;
                std::memcpy(&h, src + i * 2, 2);
                out[i] = type == GgmlType::F16 ? lamina::kernels::f32_from_f16(h) : lamina::kernels::f32_from_bf16(h);
            }
            return true;
        default:
            if (!ggml_dequantizes(type)) return false;
            ggml_get_type_traits((ggml_type) type)->to_float(src, out, (int64_t) n);
            return true;
    }
}

}   // namespace lamina::core
