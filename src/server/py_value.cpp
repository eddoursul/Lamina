// src/server/py_value.cpp - Python's values and the builtins the Python-compatible layer reproduces
#include "py_value.hpp"

#include "unicode.hpp"   // code point classes and case mappings (Unicode 15.1)

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lamina::py {

namespace {
#include "py_value_tables.inc"   // kDecimal
}   // namespace

// ============================================================================================ Python's exceptions
[[noreturn]] void raise(const char* type, std::string msg) { throw PyError(type, std::move(msg)); }

// ============================================================================================ Python values
Val::~Val() {
    if (list.empty() && dict.empty()) return;
    std::vector<Val> pending;   // the descendants, taken out before each is destroyed
    auto take = [&pending](Val& v) {
        for (Val& e : v.list) pending.push_back(std::move(e));
        for (Member& m : v.dict) pending.push_back(std::move(m.val));
        v.list.clear();
        v.dict.clear();
    };
    take(*this);
    while (!pending.empty()) {
        Val v = std::move(pending.back());
        pending.pop_back();
        take(v);
    }
}

Val Val::boolean(bool v) {
    Val x;
    x.k = K::Bool;
    x.b = v;
    return x;
}
Val Val::integer(int64_t v) {
    Val x;
    x.k = K::Int;
    x.i = v;
    return x;
}
Val Val::real(double v) {
    Val x;
    x.k = K::Float;
    x.f = v;
    return x;
}
Val Val::str(std::string v) {
    Val x;
    x.k = K::Str;
    x.s = std::move(v);
    return x;
}

const Val* Val::get(std::string_view key) const {
    if (k != K::Dict) return nullptr;
    if (order.empty()) {
        for (const Member& m : dict)
            if (m.key == key) return &m.val;
        return nullptr;
    }
    const auto it = std::lower_bound(order.begin(), order.end(), key,
                                     [this](uint32_t p, std::string_view x) { return dict[p].key < x; });
    return it != order.end() && dict[*it].key == key ? &dict[*it].val : nullptr;
}

void Val::index() {
    order.clear();
    if (dict.size() <= 8) return;
    order.resize(dict.size());
    for (uint32_t j = 0; j < (uint32_t) order.size(); ++j) order[j] = j;
    std::sort(order.begin(), order.end(), [this](uint32_t a, uint32_t c) { return dict[a].key < dict[c].key; });
}

namespace {
/// a JSON scalar as Python decoded it (nlohmann's ints are at most 64-bit); an empty list or dict for a container
Val from_scalar(const json& j) {
    switch (j.type()) {
        case json::value_t::boolean: return Val::boolean(j.get<bool>());
        case json::value_t::number_integer: return Val::integer(j.get<int64_t>());
        case json::value_t::number_unsigned: {
            const uint64_t u = j.get<uint64_t>();
            if (u <= (uint64_t) INT64_MAX) return Val::integer((int64_t) u);
            Val x;
            x.k = K::Big;
            x.s = std::to_string(u);
            return x;
        }
        case json::value_t::number_float: return Val::real(j.get<double>());
        case json::value_t::string: return Val::str(j.get<std::string>());
        case json::value_t::array: {
            Val x;
            x.k = K::List;
            return x;
        }
        case json::value_t::object: {
            Val x;
            x.k = K::Dict;
            return x;
        }
        default: return {};
    }
}
}   // namespace

Val from_json(const json& root) {
    if (!root.is_structured()) return from_scalar(root);
    struct Open {
        const json* j;
        json::const_iterator it;
        Val v;
    };
    std::vector<Open> st;
    st.push_back({&root, root.begin(), from_scalar(root)});
    for (;;) {
        Open& o = st.back();
        if (o.it == o.j->end()) {   // complete: into its parent
            if (o.v.k == K::Dict) o.v.index();
            Val done = std::move(o.v);
            st.pop_back();
            if (st.empty()) return done;
            Open& p = st.back();
            if (p.v.k == K::Dict) p.v.dict.push_back({p.it.key(), std::move(done)});
            else p.v.list.push_back(std::move(done));
            ++p.it;
            continue;
        }
        const json& child = o.it.value();
        if (child.is_structured()) {
            st.push_back({&child, child.begin(), from_scalar(child)});
            continue;
        }
        if (o.v.k == K::Dict) o.v.dict.push_back({o.it.key(), from_scalar(child)});
        else o.v.list.push_back(from_scalar(child));
        ++o.it;
    }
}

const char* type_name(const Val& v) {
    switch (v.k) {
        case K::None: return "NoneType";
        case K::Bool: return "bool";
        case K::Int:
        case K::Big: return "int";
        case K::Float: return "float";
        case K::Str: return "str";
        case K::List: return "list";
        case K::Dict: return "dict";
    }
    return "object";
}

bool truthy(const Val& v) {
    switch (v.k) {
        case K::None: return false;
        case K::Bool: return v.b;
        case K::Int: return v.i != 0;
        case K::Big: return true;
        case K::Float: return v.f != 0;
        case K::Str: return !v.s.empty();
        case K::List: return !v.list.empty();
        case K::Dict: return !v.dict.empty();
    }
    return false;
}

[[noreturn]] void no_attribute(const Val& v, const char* attr) {
    raise("AttributeError", std::string("'") + type_name(v) + "' object has no attribute '" + attr + "'");
}

// ============================================================================================ code points
uint32_t cp_at(std::string_view s, size_t i, size_t* n) {
    const uint32_t cp = utf8_at(s, i, n);
    return *n == 1 && (unsigned char) s[i] >= 0x80 ? kReplacementChar : cp;
}

std::u32string code_points(std::string_view s) {
    std::u32string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        size_t n = 1;
        out += (char32_t) cp_at(s, i, &n);
        i += n;
    }
    return out;
}

std::string utf8_of(std::u32string_view cps) {
    std::string out;
    for (const char32_t c : cps) utf8_append(out, (uint32_t) c);
    return out;
}

std::string sanitized(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        size_t n = 1;
        const uint32_t cp = cp_at(s, i, &n);
        if (cp == kReplacementChar && n == 1) utf8_append(out, kReplacementChar);
        else out.append(s.data() + i, n);
        i += n;
    }
    return out;
}

bool is_digit(uint32_t c) { return c >= '0' && c <= '9'; }
bool is_ascii_letter(uint32_t c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

int py_decimal(uint32_t cp) {
    if (is_digit(cp)) return (int) (cp - '0');
    if (cp < 0x660) return -1;
    const auto it = std::upper_bound(std::begin(kDecimal), std::end(kDecimal), cp,
                                     [](uint32_t c, const std::pair<uint32_t, uint32_t>& r) { return c < r.first; });
    if (it == std::begin(kDecimal)) return -1;
    const auto& r = *(it - 1);
    return cp <= r.second ? (int) ((cp - r.first) % 10) : -1;
}

int hex_value(char32_t c) {
    if (c >= '0' && c <= '9') return (int) (c - '0');
    if (c >= 'a' && c <= 'f') return (int) (c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (int) (c - 'A' + 10);
    return -1;
}

// ============================================================================================ repr() and str()
namespace {
void repr_scalar(std::string& out, const Val& v) {
    switch (v.k) {
        case K::None: out += "None"; break;
        case K::Bool: out += v.b ? "True" : "False"; break;
        case K::Int: out += std::to_string(v.i); break;
        case K::Big: out += v.s; break;
        case K::Float: out += py_repr(v.f); break;
        case K::Str: py_repr_str(out, v.s); break;
        default: break;
    }
}

/// repr(), without recursion (answers nest as deep as json.loads takes them)
void repr_into(std::string& out, const Val& root) {
    struct Open {
        const Val* v;
        size_t next;
    };
    std::vector<Open> st;
    auto visit = [&](const Val& v) {
        if (v.k == K::List) {
            out += '[';
            st.push_back({&v, 0});
        } else if (v.k == K::Dict) {
            out += '{';
            st.push_back({&v, 0});
        } else {
            repr_scalar(out, v);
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
        if (j > 0) out += ", ";
        if (list) {
            visit(v.list[j]);
        } else {
            py_repr_str(out, v.dict[j].key);
            out += ": ";
            visit(v.dict[j].val);
        }
    }
}
}   // namespace

std::string repr(const Val& v) {
    std::string out;
    repr_into(out, v);
    return out;
}

std::string py_str(const Val& v) { return v.k == K::Str ? v.s : repr(v); }

std::string joined(const std::vector<std::string>& parts, std::string_view sep) {
    std::string out;
    for (size_t j = 0; j < parts.size(); ++j) {
        if (j) out += sep;
        out += parts[j];
    }
    return out;
}

// ============================================================================================ numbers
namespace {
/// the decimal digits of an integral double's magnitude, exactly
std::string exact_digits(double d) {
    int e = 0;
    const double m = std::frexp(std::fabs(d), &e);
    uint64_t mant = (uint64_t) std::ldexp(m, 53);
    e -= 53;
    while (e < 0 && mant != 0 && mant % 2 == 0) {
        mant /= 2;
        ++e;
    }
    if (e < 0) mant >>= -e;
    std::vector<uint32_t> limbs;   // base 1e9, least significant first
    for (; mant; mant /= 1000000000u) limbs.push_back((uint32_t) (mant % 1000000000u));
    for (int k = 0; k < e; ++k) {
        uint32_t carry = 0;
        for (uint32_t& l : limbs) {
            const uint64_t x = (uint64_t) l * 2 + carry;
            l = (uint32_t) (x % 1000000000u);
            carry = (uint32_t) (x / 1000000000u);
        }
        if (carry) limbs.push_back(carry);
    }
    if (limbs.empty()) return "0";
    std::string out = std::to_string(limbs.back());
    char buf[16];
    for (size_t k = limbs.size() - 1; k-- > 0;) {
        std::snprintf(buf, sizeof buf, "%09u", limbs[k]);
        out += buf;
    }
    return out;
}

int sign_of(int c) { return c < 0 ? -1 : c > 0 ? 1 : 0; }

/// two signed decimal integers (no leading zeros)
int cmp_signed(std::string_view a, std::string_view b) {
    const bool na = !a.empty() && a[0] == '-', nb = !b.empty() && b[0] == '-';
    if (na != nb) return na ? -1 : 1;
    const std::string_view x = a.substr(na ? 1 : 0), y = b.substr(nb ? 1 : 0);
    const int m = x.size() != y.size() ? (x.size() < y.size() ? -1 : 1) : sign_of(x.compare(y));
    return na ? -m : m;
}

int cmp_int_float(int64_t a, double b) {
    if (b >= kTwoPow63) return -1;
    if (b < -kTwoPow63) return 1;
    const double t = std::trunc(b);
    const int64_t ti = (int64_t) t;
    if (a != ti) return a < ti ? -1 : 1;
    const double frac = b - t;
    return frac > 0 ? -1 : frac < 0 ? 1 : 0;
}

int cmp_big_float(const std::string& big, double b) {
    if (std::isinf(b)) return b > 0 ? -1 : 1;
    if (std::fabs(b) < kTwoPow63) return big[0] == '-' ? -1 : 1;   // a Big is beyond int64
    return cmp_signed(big, (b < 0 ? "-" : "") + exact_digits(b));
}
}   // namespace

bool numeric(const Val& v) { return v.number() || v.k == K::Bool; }

int num_cmp(const Val& a, const Val& b) {
    const bool ai = a.k == K::Int || a.k == K::Bool, bi = b.k == K::Int || b.k == K::Bool;
    const int64_t x = a.k == K::Bool ? (int64_t) a.b : a.i, y = b.k == K::Bool ? (int64_t) b.b : b.i;
    if (ai && bi) return x < y ? -1 : x > y ? 1 : 0;
    if (ai && b.k == K::Float) return cmp_int_float(x, b.f);
    if (a.k == K::Float && bi) return -cmp_int_float(y, a.f);
    if (a.k == K::Float && b.k == K::Float) return a.f < b.f ? -1 : a.f > b.f ? 1 : 0;
    if (a.k == K::Big && b.k == K::Big) return cmp_signed(a.s, b.s);
    if (a.k == K::Big && bi) return a.s[0] == '-' ? -1 : 1;
    if (ai && b.k == K::Big) return b.s[0] == '-' ? 1 : -1;
    if (a.k == K::Big) return cmp_big_float(a.s, b.f);
    return -cmp_big_float(b.s, a.f);
}

int order(const Val& a, const Val& b, const char* op) {
    if (numeric(a) && numeric(b)) return num_cmp(a, b);
    raise("TypeError", std::string("'") + op + "' not supported between instances of '" + type_name(a) + "' and '" +
                           type_name(b) + "'");
}

double to_float(const Val& v) {
    if (v.k == K::Float) return v.f;
    if (v.k == K::Bool) return v.b ? 1.0 : 0.0;
    if (v.k == K::Int) return (double) v.i;
    double d = 0;
    const auto r = std::from_chars(v.s.data(), v.s.data() + v.s.size(), d);
    if (r.ec == std::errc::result_out_of_range || std::isinf(d))
        raise("OverflowError", "int too large to convert to float");
    return d;
}

namespace {
/// the magnitude of an int (or bool) in decimal digits
std::string int_digits(const Val& v) {
    if (v.k == K::Big) return v.s[0] == '-' ? v.s.substr(1) : v.s;
    const int64_t x = v.k == K::Bool ? (int64_t) v.b : v.i;
    return x < 0 ? std::to_string((uint64_t) 0 - (uint64_t) x) : std::to_string(x);
}

uint64_t add_mod(uint64_t a, uint64_t b, uint64_t m) { return a >= m - b ? a - (m - b) : a + b; }   // a, b < m

/// a decimal magnitude modulo m (m > 0)
uint64_t mod_digits(std::string_view digits, uint64_t m) {
    uint64_t r = 0;
    for (const char c : digits) {
        uint64_t x = 0;
        for (int k = 0; k < 10; ++k) x = add_mod(x, r, m);   // r * 10
        r = add_mod(x, (uint64_t) (c - '0') % m, m);
    }
    return r;
}

/// a decimal magnitude halved (it is even)
std::string halved(const std::string& digits) {
    std::string out;
    int carry = 0;
    for (const char c : digits) {
        const int x = carry * 10 + (c - '0');
        if (!out.empty() || x / 2) out += (char) ('0' + x / 2);
        carry = x % 2;
    }
    return out.empty() ? "0" : out;
}
}   // namespace

bool remainder_zero(const Val& inst, const Val& dB) {
    const std::string d = int_digits(dB);
    if (d == "0") raise("ZeroDivisionError", inst.k == K::Float ? "float modulo" : "integer modulo by zero");
    if (inst.k == K::Float) return std::fmod(inst.f, to_float(dB)) == 0;
    uint64_t m = 0;
    if (std::from_chars(d.data(), d.data() + d.size(), m).ec != std::errc())
        return false;   // beyond the request's ints
    return mod_digits(int_digits(inst), m) == 0;
}

bool fraction_multiple(const Val& inst, double dB) {
    auto split = [](double d, uint64_t& m, int& e) {   // |d| = m * 2^e, m odd
        int x = 0;
        const double fr = std::frexp(std::fabs(d), &x);
        m = (uint64_t) std::ldexp(fr, 53);
        e = x - 53;
        while (m != 0 && m % 2 == 0) {
            m /= 2;
            ++e;
        }
    };
    uint64_t mb = 0;
    int eb = 0;
    split(dB, mb, eb);
    if (inst.k == K::Float) {
        if (inst.f == 0) return true;
        uint64_t mi = 0;
        int ei = 0;
        split(inst.f, mi, ei);
        return mi % mb == 0 && ei >= eb;
    }
    std::string digits = int_digits(inst);
    if (digits == "0") return true;
    if (mod_digits(digits, mb) != 0) return false;   // the odd part of dB divides it
    for (int k = 0; k < eb; ++k) {                   // and 2^eb
        if ((digits.back() - '0') % 2) return false;
        digits = halved(digits);
    }
    return true;
}

// ============================================================================================ equality and order
bool py_eq(const Val& a0, const Val& b0) {
    std::vector<std::pair<const Val*, const Val*>> todo{{&a0, &b0}};
    while (!todo.empty()) {
        const auto [a, b] = todo.back();
        todo.pop_back();
        if (numeric(*a) && numeric(*b)) {
            if (num_cmp(*a, *b) != 0) return false;
            continue;
        }
        if (a->k != b->k) return false;
        switch (a->k) {
            case K::Str:
                if (a->s != b->s) return false;
                break;
            case K::List:
                if (a->list.size() != b->list.size()) return false;
                for (size_t j = 0; j < a->list.size(); ++j) todo.push_back({&a->list[j], &b->list[j]});
                break;
            case K::Dict:
                if (a->dict.size() != b->dict.size()) return false;
                for (const Member& m : a->dict) {
                    const Val* o = b->get(m.key);
                    if (o == nullptr) return false;
                    todo.push_back({&m.val, o});
                }
                break;
            default: break;   // None
        }
    }
    return true;
}

namespace {
/// Python's <, Unordered for the values it cannot order
bool py_lt(const Val* a, const Val* b) {
    for (;;) {
        if (numeric(*a) && numeric(*b)) return num_cmp(*a, *b) < 0;
        if (a->k == K::Str && b->k == K::Str) return a->s < b->s;   // UTF-8 byte order is code point order
        if (a->k != K::List || b->k != K::List) throw Unordered{};
        size_t j = 0;   // the first items that differ decide
        while (j < a->list.size() && j < b->list.size() && py_eq(a->list[j], b->list[j])) ++j;
        if (j >= a->list.size() || j >= b->list.size()) return a->list.size() < b->list.size();
        a = &a->list[j];
        b = &b->list[j];
    }
}
}   // namespace

std::vector<const Val*> py_sorted(const std::vector<Val>& items) {
    std::vector<const Val*> a;
    a.reserve(items.size());
    for (const Val& v : items) a.push_back(&v);
    const size_t n = a.size();
    if (n < 2) return a;
    auto lt = [](const Val* x, const Val* y) { return py_lt(x, y); };
    if (n < 64) {
        size_t run = 2;
        if (lt(a[1], a[0])) {
            while (run < n && lt(a[run], a[run - 1])) ++run;
            std::reverse(a.begin(), a.begin() + (std::ptrdiff_t) run);
        } else {
            while (run < n && !lt(a[run], a[run - 1])) ++run;
        }
        for (size_t start = run; start < n; ++start) {
            const Val* pivot = a[start];
            size_t l = 0, r = start;
            do {
                const size_t p = l + ((r - l) >> 1);
                if (lt(pivot, a[p])) r = p;
                else l = p + 1;
            } while (l < r);
            for (size_t p = start; p > l; --p) a[p] = a[p - 1];
            a[l] = pivot;
        }
        return a;
    }
    std::stable_sort(a.begin(), a.end(), lt);
    return a;
}

}   // namespace lamina::py
