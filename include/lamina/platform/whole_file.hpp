// include/lamina/platform/whole_file.hpp - a file's bytes read whole, at the size it has: a read that fails is a
// failure, not the file's end.  Header-only.
#pragma once

#include <fstream>
#include <ios>
#include <string>

namespace lamina::platform {

/// The bytes of the file at `path` (UTF-8: the programs' code page under Windows too) into `out`, a std::string or a
/// std::vector of bytes; false where it cannot be opened, sized or read to its end.
template <class Bytes> bool read_whole_file(const std::string& path, Bytes& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff n = f.tellg();
    if (n < 0 || !f.seekg(0)) return false;
    out.resize((size_t) n);
    return n == 0 || static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) n));
}

}   // namespace lamina::platform
