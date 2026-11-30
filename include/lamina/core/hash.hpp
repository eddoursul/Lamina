// include/lamina/core/hash.hpp - the 64-bit hashing the engine writes in more than one place.
#pragma once

#include <cstddef>
#include <cstdint>

namespace lamina::core {

/// 2^64 / phi, odd: the multiplier (and seed) that spreads consecutive numbers over 64 bits
inline constexpr uint64_t kGolden64 = 0x9E3779B97F4A7C15ull;

/// FNV-1a's start and prime (64-bit)
inline constexpr uint64_t kFnvBasis = 1469598103934665603ull, kFnvPrime = 1099511628211ull;

/// FNV-1a of `n` bytes, on from `h`
inline uint64_t fnv1a(const void* data, size_t n, uint64_t h = kFnvBasis) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * kFnvPrime;
    return h;
}

}   // namespace lamina::core
