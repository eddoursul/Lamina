// src/server/py_json.cpp - json.dumps and json.loads as Python's json module writes and reads JSON
#include "py_json.hpp"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace lamina::py {

// ============================================================================================ json.dumps
namespace {
/// a str as json.dumps(ensure_ascii=False) writes it; a lone surrogate, which Python writes as is (no UTF-8), as its
/// \u escape
void dump_str(std::string& out, std::string_view s) {
    out += '"';
    char buf[16];
    for (size_t i = 0; i < s.size();) {
        size_t n = 1;
        const uint32_t cp = cp_at(s, i, &n);
        switch (cp) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (cp < 0x20 || (cp >= 0xD800 && cp <= 0xDFFF)) {
                    std::snprintf(buf, sizeof buf, "\\u%04x", cp);
                    out += buf;
                } else {
                    utf8_append(out, cp);
                }
        }
        i += n;
    }
    out += '"';
}
}   // namespace

std::string dumps(const Val& root) {
    std::string out;
    struct Open {
        const Val* v;
        size_t next;
    };
    std::vector<Open> st;
    auto visit = [&](const Val& v) {
        switch (v.k) {
            case K::None: out += "null"; break;
            case K::Bool: out += v.b ? "true" : "false"; break;
            case K::Int: out += std::to_string(v.i); break;
            case K::Big: out += v.s; break;
            case K::Float:
                if (!std::isfinite(v.f))
                    raise("ValueError", "Out of range float values are not JSON compliant: " + py_repr(v.f));
                out += py_repr(v.f);
                break;
            case K::Str: dump_str(out, v.s); break;
            case K::List:
                out += '[';
                st.push_back({&v, 0});
                break;
            case K::Dict:
                out += '{';
                st.push_back({&v, 0});
                break;
        }
    };
    visit(root);
    while (!st.empty()) {
        const Val& v = *st.back().v;
        const bool list = v.k == K::List;
        const size_t j = st.back().next++;
        if (j == (list ? v.list.size() : v.dict.size())) {
            out += list ? ']' : '}';
            st.pop_back();
            continue;
        }
        if (j > 0) out += ',';
        if (list) {
            visit(v.list[j]);
        } else {
            dump_str(out, v.dict[j].key);
            out += ':';
            visit(v.dict[j].val);
        }
    }
    return out;
}

// ============================================================================================ json.loads
void Decoder::fail(const char* msg, size_t pos) const {
    size_t line = 1, nl = npos;
    for (size_t j = 0; j < pos && j < n_; ++j) {
        if (s_[j] == '\n') {
            ++line;
            nl = j;
        }
    }
    const size_t col = nl == npos ? pos + 1 : pos - nl;
    char buf[96];
    std::snprintf(buf, sizeof buf, ": line %zu column %zu (char %zu)", line, col, pos);
    raise("ValueError", std::string(msg) + buf);
}

std::string Decoder::scanstring(size_t end, size_t* next) const {
    const size_t begin = end - 1;
    std::string out;
    for (;;) {
        size_t j = end;
        char32_t c = 0;
        for (; j < n_; ++j) {
            c = s_[j];
            if (c == '"' || c == '\\') break;
            if (c <= 0x1F) fail("Invalid control character at", j);
        }
        if (j >= n_) fail("Unterminated string starting at", begin);
        for (size_t k = end; k < j; ++k) utf8_append(out, (uint32_t) s_[k]);
        ++j;
        if (c == '"') {
            end = j;
            break;
        }
        if (j == n_) fail("Unterminated string starting at", begin);
        c = s_[j];
        uint32_t ch = 0;
        if (c != 'u') {
            end = j + 1;
            switch (c) {
                case '"': ch = '"'; break;
                case '\\': ch = '\\'; break;
                case '/': ch = '/'; break;
                case 'b': ch = '\b'; break;
                case 'f': ch = '\f'; break;
                case 'n': ch = '\n'; break;
                case 'r': ch = '\r'; break;
                case 't': ch = '\t'; break;
                default: fail("Invalid \\escape", end - 2);
            }
        } else {
            ++j;
            end = j + 4;
            if (end >= n_) fail("Invalid \\uXXXX escape", j - 1);
            for (; j < end; ++j) {
                const int d = hex_value(s_[j]);
                if (d < 0) fail("Invalid \\uXXXX escape", end - 5);
                ch = (ch << 4) | (uint32_t) d;
            }
            if (ch >= 0xD800 && ch <= 0xDBFF && end + 6 < n_ && s_[j] == '\\' && s_[j + 1] == 'u') {   // a pair
                j += 2;
                uint32_t c2 = 0;
                end += 6;
                for (; j < end; ++j) {
                    const int d = hex_value(s_[j]);
                    if (d < 0) fail("Invalid \\uXXXX escape", end - 5);
                    c2 = (c2 << 4) | (uint32_t) d;
                }
                if (c2 >= 0xDC00 && c2 <= 0xDFFF) ch = 0x10000 + ((ch - 0xD800) << 10) + (c2 - 0xDC00);
                else end -= 6;
            }
        }
        utf8_append(out, ch);
    }
    *next = end;
    return out;
}

Val Decoder::number(size_t start, size_t* next) const {
    const size_t last = n_ - 1;
    auto digit = [this](size_t k) { return s_[k] >= '0' && s_[k] <= '9'; };
    size_t idx = start;
    if (s_[idx] == '-') {
        ++idx;
        if (idx > last) throw Stop{start};
    }
    if (s_[idx] >= '1' && s_[idx] <= '9') {
        ++idx;
        while (idx <= last && digit(idx)) ++idx;
    } else if (s_[idx] == '0') {
        ++idx;
    } else {
        throw Stop{start};
    }
    bool is_float = false;
    if (idx < last && s_[idx] == '.' && digit(idx + 1)) {
        is_float = true;
        idx += 2;
        while (idx <= last && digit(idx)) ++idx;
    }
    if (idx < last && (s_[idx] == 'e' || s_[idx] == 'E')) {
        const size_t e_start = idx++;
        if (idx < last && (s_[idx] == '-' || s_[idx] == '+')) ++idx;
        while (idx <= last && digit(idx)) ++idx;
        if (digit(idx - 1)) is_float = true;
        else idx = e_start;
    }
    std::string num;
    for (size_t k = start; k < idx; ++k) num += (char) s_[k];
    *next = idx;
    if (is_float) {
        double d = 0;
        if (std::from_chars(num.data(), num.data() + num.size(), d).ec == std::errc::result_out_of_range)
            d = std::strtod(num.c_str(), nullptr);   // inf, or 0.0 / a subnormal
        return Val::real(d);
    }
    const size_t digits = num.size() - (num[0] == '-' ? 1 : 0);
    if (digits > 4300)
        raise("ValueError", "Exceeds the limit (4300 digits) for integer string conversion: value has " +
                                std::to_string(digits) +
                                " digits; use sys.set_int_max_str_digits() to increase the limit");
    int64_t v = 0;
    if (std::from_chars(num.data(), num.data() + num.size(), v).ec == std::errc()) return Val::integer(v);
    Val big;
    big.k = K::Big;
    big.s = num;
    return big;
}

namespace {
/// the object_pairs_hook: the first repeated key is an error
void finish_object(Val& v, bool lenient) {
    if (v.dict.size() > 1) {
        std::unordered_set<std::string_view> seen;
        bool repeated = false;
        for (const Member& m : v.dict)
            if (!seen.insert(m.key).second) {
                if (!lenient) raise("ValueError", "duplicate JSON key: " + m.key);
                repeated = true;
            }
        if (repeated) {   // json.loads' dict: the last value, at the key's first place
            std::unordered_map<std::string, size_t> at;
            std::vector<Member> kept;
            for (Member& m : v.dict) {
                const auto [it, fresh] = at.emplace(m.key, kept.size());
                if (fresh) kept.push_back(std::move(m));
                else kept[it->second].val = std::move(m.val);
            }
            v.dict = std::move(kept);
        }
    }
    v.index();
}
}   // namespace

/// scan_once, with containers on a stack of their own
Val Decoder::scan(size_t idx, size_t* next) const {
    struct Open {
        bool obj;
        Val v;
        std::string key;
    };
    std::vector<Open> st;
    enum class S { Value, Key, Done } state = S::Value;
    Val cur;
    for (;;) {
        if (state == S::Key) {
            if (idx >= n_ || s_[idx] != '"') fail("Expecting property name enclosed in double quotes", idx);
            std::string key = scanstring(idx + 1, &idx);
            idx = skip(idx);
            if (idx >= n_ || s_[idx] != ':') fail("Expecting ':' delimiter", idx);
            idx = skip(idx + 1);
            st.back().key = std::move(key);
            state = S::Value;
            continue;
        }
        if (state == S::Value) {
            if (idx >= n_) throw Stop{idx};
            const char32_t c = s_[idx];
            if (c == '"') {
                cur = Val::str(scanstring(idx + 1, &idx));
            } else if (c == '{' || c == '[') {
                if (st.size() >= kMaxDepth)
                    raise("RecursionError", c == '{' ? "maximum recursion depth exceeded while decoding a JSON object "
                                                       "from a unicode string"
                                                     : "maximum recursion depth exceeded while decoding a JSON array "
                                                       "from a unicode string");
                Open o;
                o.obj = c == '{';
                o.v.k = o.obj ? K::Dict : K::List;
                idx = skip(idx + 1);
                if (idx < n_ && s_[idx] == (o.obj ? U'}' : U']')) {
                    ++idx;
                    cur = std::move(o.v);
                } else {
                    const bool obj = o.obj;
                    st.push_back(std::move(o));
                    state = obj ? S::Key : S::Value;
                    continue;
                }
            } else if (c == 'n' && at(idx, "null")) {
                cur = Val();
                idx += 4;
            } else if (c == 't' && at(idx, "true")) {
                cur = Val::boolean(true);
                idx += 4;
            } else if (c == 'f' && at(idx, "false")) {
                cur = Val::boolean(false);
                idx += 5;
            } else if (c == 'N' && at(idx, "NaN")) {
                raise("ValueError", "invalid JSON constant: NaN");
            } else if (c == 'I' && at(idx, "Infinity")) {
                raise("ValueError", "invalid JSON constant: Infinity");
            } else if (c == '-' && at(idx, "-Infinity")) {
                raise("ValueError", "invalid JSON constant: -Infinity");
            } else {
                cur = number(idx, &idx);
            }
            state = S::Done;
        }
        if (st.empty()) {
            *next = idx;
            return cur;
        }
        Open& o = st.back();
        if (o.obj) o.v.dict.push_back({std::move(o.key), std::move(cur)});
        else o.v.list.push_back(std::move(cur));
        idx = skip(idx);
        if (idx < n_ && s_[idx] == (o.obj ? U'}' : U']')) {
            ++idx;
            if (o.obj) finish_object(o.v, lenient_);
            cur = std::move(o.v);
            st.pop_back();
            continue;
        }
        if (idx >= n_ || s_[idx] != ',') fail("Expecting ',' delimiter", idx);
        idx = skip(idx + 1);
        state = o.obj ? S::Key : S::Value;
    }
}

Val Decoder::decode() {
    if (n_ > 0 && s_[0] == 0xFEFF) fail("Unexpected UTF-8 BOM (decode using utf-8-sig)", 0);
    size_t end = 0;
    Val v;
    try {
        v = scan(skip(0), &end);
    } catch (const Stop& stop) {
        fail("Expecting value", stop.idx);
    }
    end = skip(end);
    if (end != n_) fail("Extra data", end);
    return v;
}

}   // namespace lamina::py
