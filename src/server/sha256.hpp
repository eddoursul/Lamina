// src/server/sha256.hpp - SHA-256 (FIPS 180-4): the image cache's keys (vision.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace lamina {

/// the SHA-256 digest of `data` as 64 lowercase hex digits
std::string sha256_hex(std::string_view data);

/// SHA-256 over pieces as they come (a download hashed as it is written): hex() the digest of all of them, once
class Sha256 {
public:
    void update(std::string_view data);
    std::string hex();

private:
    uint32_t st_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    unsigned char block_[64] = {};
    size_t used_ = 0;      ///< bytes of block_ held
    uint64_t total_ = 0;   ///< bytes taken
};

}   // namespace lamina
