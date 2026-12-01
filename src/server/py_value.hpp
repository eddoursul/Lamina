// src/server/py_value.hpp - Python's values as the server's Python-compatible layer holds them (what json.loads
// gives: ints of any size, str with lone surrogates, dicts in key order), its exceptions, and the builtins the layer
// reproduces on them: str's characters, repr() and str(), the numbers' order and arithmetic, == and sorted(). The
// layer is py_value, py_json, py_re, py_url and jsonschema; structured.cpp checks answers with it.
#pragma once

#include "json.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lamina::py {

constexpr size_t npos = std::string::npos;

// ============================================================================================ Python's exceptions
/// a Python exception: its class name and str()
struct PyError : std::exception {
    std::string type, msg;
    PyError(std::string t, std::string m) : type(std::move(t)), msg(std::move(m)) {}
    const char* what() const noexcept override { return msg.c_str(); }
};
[[noreturn]] void raise(const char* type, std::string msg);

// ============================================================================================ Python values
struct Member;

/// a JSON value as Python's json module holds it: ints of any size, str with lone surrogates, dicts in key order
struct Val {
    enum class K : uint8_t { None, Bool, Int, Big, Float, Str, List, Dict };
    K k = K::None;
    bool b = false;
    int64_t i = 0;
    double f = 0;
    std::string s;   ///< Str: UTF-8 (a lone surrogate as its 3 bytes); Big: the digits, '-' first if negative
    std::vector<Val> list;
    std::vector<Member> dict;
    std::vector<uint32_t> order;   ///< a big Dict's member positions sorted by key, for get()

    Val() = default;
    Val(const Val&) = default;
    Val(Val&&) noexcept = default;
    Val& operator=(const Val&) = default;
    Val& operator=(Val&&) noexcept = default;
    ~Val();   ///< without recursion: answers nest as deep as json.loads takes them

    static Val boolean(bool v);
    static Val integer(int64_t v);
    static Val real(double v);
    static Val str(std::string v);
    bool number() const { return k == K::Int || k == K::Big || k == K::Float; }   ///< is_type "number": not bool
    const Val* get(std::string_view key) const;
    bool has(std::string_view key) const { return get(key) != nullptr; }
    void index();   ///< after the members are added
};
struct Member {
    std::string key;
    Val val;
};
using K = Val::K;

/// the request's JSON as Python decoded it (without recursion)
Val from_json(const json& root);

/// type(x).__name__
const char* type_name(const Val& v);

bool truthy(const Val& v);

[[noreturn]] void no_attribute(const Val& v, const char* attr);

// ============================================================================================ code points
/// the code point at s[i] and its length (an invalid byte reads as U+FFFD)
uint32_t cp_at(std::string_view s, size_t i, size_t* n);

std::u32string code_points(std::string_view s);

std::string utf8_of(std::u32string_view cps);

/// text with each invalid UTF-8 byte as U+FFFD (what a str decoded with errors="replace" holds, per byte)
std::string sanitized(std::string_view s);

bool is_digit(uint32_t c);
bool is_ascii_letter(uint32_t c);

/// the digit's value (0-9), or -1 when not a decimal
int py_decimal(uint32_t cp);

int hex_value(char32_t c);

// ============================================================================================ repr() and str()
std::string repr(const Val& v);

/// str(): a str as is, anything else as its repr()
std::string py_str(const Val& v);

std::string joined(const std::vector<std::string>& parts, std::string_view sep = ", ");

// ============================================================================================ numbers
bool numeric(const Val& v);

/// Python's comparison of two numbers (bools as 0 and 1): exact across int and float
int num_cmp(const Val& a, const Val& b);

/// `a <op> b` as Python orders numbers: -1, 0 or 1; TypeError for what it cannot order
int order(const Val& a, const Val& b, const char* op);

/// float(x) of a number
double to_float(const Val& v);

/// not bool(instance % dB) for an int (or bool) dB: Python's remainder is zero
bool remainder_zero(const Val& inst, const Val& dB);

/// (Fraction(instance) / Fraction(dB)).denominator == 1, for a float dB
bool fraction_multiple(const Val& inst, double dB);

// ============================================================================================ equality and order
/// Python's == (without recursion)
bool py_eq(const Val& a0, const Val& b0);

struct Unordered {};   ///< list.sort's TypeError

/// sorted(): CPython's list.sort for fewer than 64 items (a run, then binary insertion), else a stable sort; a pair
/// it compares that does not order raises Unordered, as list.sort's TypeError
std::vector<const Val*> py_sorted(const std::vector<Val>& items);

}   // namespace lamina::py
