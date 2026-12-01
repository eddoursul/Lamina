// src/server/py_json.hpp - Python's json module as the Python-compatible layer needs it: json.dumps(ensure_ascii=False,
// allow_nan=False, separators=(",", ":")) and json.loads (CPython's C scanner: its messages, positions and recursion
// limit).
#pragma once

#include "py_value.hpp"

#include <cstddef>
#include <cstring>
#include <string>
#include <string_view>

namespace lamina::py {

// ============================================================================================ json.dumps
/// json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
std::string dumps(const Val& root);

// ============================================================================================ json.loads
/// json.loads(text, object_pairs_hook=<duplicate keys are errors>, parse_constant=<NaN and Infinity are errors>):
/// CPython's C scanner, its messages and positions (in characters). `lenient`: json.loads' own duplicate keys (a
/// request's: the last value at the first key's place)
class Decoder {
public:
    explicit Decoder(std::string_view text, bool lenient = false)
        : s_(code_points(text)), n_(s_.size()), lenient_(lenient) {}
    Val decode();

private:
    struct Stop {   ///< StopIteration(idx): "Expecting value"
        size_t idx;
    };
    /// Python's C recursion limit, less the frames below json.loads
    static constexpr size_t kMaxDepth = 2995;

    [[noreturn]] void fail(const char* msg, size_t pos) const;
    size_t skip(size_t i) const {
        while (i < n_ && (s_[i] == ' ' || s_[i] == '\t' || s_[i] == '\n' || s_[i] == '\r')) ++i;
        return i;
    }
    bool at(size_t i, const char* word) const {
        const size_t len = std::strlen(word);
        if (i + len > n_) return false;
        for (size_t k = 0; k < len; ++k)
            if (s_[i + k] != (char32_t) word[k]) return false;
        return true;
    }
    std::string scanstring(size_t end, size_t* next) const;
    Val number(size_t start, size_t* next) const;
    Val scan(size_t idx, size_t* next) const;

    std::u32string s_;
    size_t n_;
    bool lenient_;
};

}   // namespace lamina::py
