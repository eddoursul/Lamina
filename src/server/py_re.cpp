// src/server/py_re.cpp - Python's `re`: a pattern's parser and compiler, sre's matching
#include "py_re.hpp"

#include "py_value.hpp"
#include "unicode.hpp"   // code point classes and case mappings (Unicode 15.1)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lamina::py::re {

namespace {
#include "py_re_tables.inc"   // kUpperExtended, kExtraCases, kXidStart, kXidContinue
}   // namespace

namespace {
/// str.isalpha() of one character
bool py_alpha(uint32_t cp) {
    if (cp < 0x80) return is_ascii_letter(cp);
    return !after_unicode_15(cp) && (cp_class(cp) & kCpLetter) != 0;
}

/// str.isalnum() or "_": re's \w
bool py_word(uint32_t cp) {
    if (cp < 0x80) return is_digit(cp) || is_ascii_letter(cp) || cp == '_';
    return !after_unicode_15(cp) && (cp_class(cp) & (kCpLetter | kCpNumber)) != 0;
}

/// sre's lower case (the simple mapping)
uint32_t sre_lower(uint32_t cp) { return cp_lower(cp); }

/// sre's upper case: the simple mapping, or the first character of a multi-character one
uint32_t sre_upper(uint32_t cp) {
    auto by_first = [](const std::pair<uint32_t, uint32_t>& p, uint32_t c) { return p.first < c; };
    const auto e = std::lower_bound(std::begin(kUpperExtended), std::end(kUpperExtended), cp, by_first);
    return e != std::end(kUpperExtended) && e->first == cp ? e->second : cp_upper(cp);
}

bool sre_iscased(uint32_t cp) { return sre_lower(cp) != cp || sre_upper(cp) != cp; }

/// re._casefix._EXTRA_CASES: a lower cased character -> the other lower cased characters with its upper case
const std::vector<uint32_t>* sre_extra_cases(uint32_t lo) {
    const auto it = kExtraCases.find(lo);
    return it == kExtraCases.end() ? nullptr : &it->second;
}

enum Flag : int {
    kTemplate = 1,
    kIgnoreCase = 2,
    kLocale = 4,
    kMultiline = 8,
    kDotAll = 16,
    kUnicode = 32,
    kVerbose = 64,
    kDebug = 128,
    kAscii = 256
};
constexpr int kTypeFlags = kAscii | kLocale | kUnicode;
constexpr int kGlobalFlags = kDebug | kTemplate;
constexpr uint32_t kMaxRepeat = 0xFFFFFFFFu;   // _sre.MAXREPEAT
constexpr uint64_t kMaxCode = 0xFFFFFFFFu;
constexpr int64_t kMaxGroups = 1073741823;      // _sre.MAXGROUPS
constexpr int kMaxNesting = 100;                // _parse levels (Python's recursion limit allows about 490): a
                                                // pattern's stack, here, grows by about 2 KB a level
constexpr uint64_t kMaxSteps = 100000000;       // the searches' budget in one validation (Python's has none)
constexpr size_t kMaxMatchBytes = 256u << 20;   // a search's backtracking state (choices and undo entries)

enum class Op : uint8_t {
    Literal,
    NotLiteral,
    Any,
    In,
    At,
    Branch,
    Subpattern,
    Atomic,
    MaxRepeat,
    MinRepeat,
    PossRepeat,
    GroupRef,
    GroupRefExists,
    Assert,
    AssertNot,
    Category,
    Range,
    Negate
};
enum AtCode : uint32_t {
    AtBeginning,
    AtBeginningLine,
    AtBeginningString,
    AtBoundary,
    AtNonBoundary,
    AtEnd,
    AtEndLine,
    AtEndString,
    AtUniBoundary,
    AtUniNonBoundary
};
enum CatCode : uint32_t { CatDigit, CatNotDigit, CatSpace, CatNotSpace, CatWord, CatNotWord };

struct Seq;
using SeqP = std::shared_ptr<Seq>;
/// one (op, av) item of a parsed pattern
struct Node {
    Op op = Op::Literal;
    uint32_t a = 0, b = 0;    ///< a character, code, range, repeat's bounds, group; Assert: 1 for a lookbehind
    int add = 0, del = 0;     ///< a Subpattern's flags
    std::vector<Node> set;    ///< In
    SeqP sub, no;             ///< the body; GroupRefExists' yes and no
    std::vector<SeqP> alts;   ///< Branch
};
/// a SubPattern
struct Seq {
    std::vector<Node> items;
    mutable bool sized = false;
    mutable uint64_t lo = 0, hi = 0;
};

Node node(Op op, uint32_t a = 0, uint32_t b = 0) {
    Node n;
    n.op = op;
    n.a = a;
    n.b = b;
    return n;
}

struct State {
    int flags = 0;
    std::map<std::u32string, int> groupdict;
    std::vector<std::optional<std::pair<uint64_t, uint64_t>>> widths{std::nullopt};   ///< per group, once closed
    std::optional<int> lookbehind;                                                    ///< lookbehindgroups
    std::vector<std::pair<int64_t, size_t>> grouprefpos;
    int groups() const { return (int) widths.size(); }
    bool checkgroup(int64_t gid) const { return gid < groups() && widths[(size_t) gid].has_value(); }
};

uint64_t sat_add(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }
uint64_t sat_mul(uint64_t a, uint64_t b) { return a != 0 && b > UINT64_MAX / a ? UINT64_MAX : a * b; }

/// SubPattern.getwidth (MAXWIDTH as UINT64_MAX)
std::pair<uint64_t, uint64_t> width(const Seq& p, const State& st) {
    if (p.sized) return {p.lo, p.hi};
    uint64_t lo = 0, hi = 0;
    for (const Node& n : p.items) {
        switch (n.op) {
            case Op::Branch: {
                uint64_t i = UINT64_MAX, j = 0;
                for (const SeqP& alt : n.alts) {
                    const auto w = width(*alt, st);
                    i = std::min(i, w.first);
                    j = std::max(j, w.second);
                }
                lo = sat_add(lo, i);
                hi = sat_add(hi, j);
                break;
            }
            case Op::Atomic:
            case Op::Subpattern: {
                const auto w = width(*n.sub, st);
                lo = sat_add(lo, w.first);
                hi = sat_add(hi, w.second);
                break;
            }
            case Op::MaxRepeat:
            case Op::MinRepeat:
            case Op::PossRepeat: {
                const auto w = width(*n.sub, st);
                lo = sat_add(lo, sat_mul(w.first, n.a));
                hi = n.b == kMaxRepeat && w.second ? UINT64_MAX : sat_add(hi, sat_mul(w.second, n.b));
                break;
            }
            case Op::Any:
            case Op::In:
            case Op::Literal:
            case Op::NotLiteral:
            case Op::Category:
            case Op::Range:
                lo = sat_add(lo, 1);
                hi = sat_add(hi, 1);
                break;
            case Op::GroupRef:
                if (const auto& w = st.widths[n.a]) {
                    lo = sat_add(lo, w->first);
                    hi = sat_add(hi, w->second);
                }
                break;
            case Op::GroupRefExists: {
                auto w = width(*n.sub, st);
                if (n.no) {
                    const auto o = width(*n.no, st);
                    w.first = std::min(w.first, o.first);
                    w.second = std::max(w.second, o.second);
                } else {
                    w.first = 0;
                }
                lo = sat_add(lo, w.first);
                hi = sat_add(hi, w.second);
                break;
            }
            default: break;
        }
    }
    p.sized = true;
    p.lo = lo;
    p.hi = hi;
    return {lo, hi};
}

/// re.error(msg, pattern, pos)
[[noreturn]] void error(const std::u32string& pattern, std::string msg, std::optional<size_t> pos) {
    if (pos) {
        msg += " at position " + std::to_string(*pos);
        if (pattern.find(U'\n') != std::u32string::npos) {
            size_t line = 1, nl = npos;
            for (size_t k = 0; k < *pos && k < pattern.size(); ++k) {
                if (pattern[k] == '\n') {
                    ++line;
                    nl = k;
                }
            }
            msg += " (line " + std::to_string(line) + ", column " + std::to_string(nl == npos ? *pos + 1 : *pos - nl) +
                   ")";
        }
    }
    raise("re.error", std::move(msg));
}

bool is_oct(char32_t c) { return c >= '0' && c <= '7'; }
bool is_hex(char32_t c) { return hex_value(c) >= 0; }
bool is_digit32(char32_t c) { return c >= '0' && c <= '9'; }

int flag_of(const std::u32string& t) {
    if (t.size() != 1) return 0;
    switch (t[0]) {
        case 'i': return kIgnoreCase;
        case 'L': return kLocale;
        case 'm': return kMultiline;
        case 's': return kDotAll;
        case 'x': return kVerbose;
        case 'a': return kAscii;
        case 't': return kTemplate;
        case 'u': return kUnicode;
        default: return 0;
    }
}

template <size_t N> bool in_ranges(const uint32_t (&t)[N][2], uint32_t c) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (t[mid][1] < c) lo = mid + 1;
        else hi = mid;
    }
    return lo < N && t[lo][0] <= c;
}

bool py_isidentifier(const std::u32string& s) {
    if (s.empty() || !in_ranges(kXidStart, (uint32_t) s[0])) return false;
    for (size_t k = 1; k < s.size(); ++k)
        if (!in_ranges(kXidContinue, (uint32_t) s[k])) return false;
    return true;
}

/// the ESCAPES table: \a \b \f \n \r \t \v \\ as their characters
int simple_escape(char32_t c) {
    switch (c) {
        case 'a': return 7;
        case 'b': return 8;
        case 'f': return 12;
        case 'n': return 10;
        case 'r': return 13;
        case 't': return 9;
        case 'v': return 11;
        case '\\': return '\\';
        default: return -1;
    }
}

/// \d \D \s \S \w \W: (IN, [(CATEGORY, ...)])
std::optional<Node> category_escape(char32_t c) {
    uint32_t cat = 0;
    switch (c) {
        case 'd': cat = CatDigit; break;
        case 'D': cat = CatNotDigit; break;
        case 's': cat = CatSpace; break;
        case 'S': cat = CatNotSpace; break;
        case 'w': cat = CatWord; break;
        case 'W': cat = CatNotWord; break;
        default: return std::nullopt;
    }
    Node in = node(Op::In);
    in.set.push_back(node(Op::Category, cat));
    return in;
}

uint32_t parse_base(const std::u32string& digits, int base) {
    uint32_t v = 0;
    for (const char32_t c : digits) v = v * (uint32_t) base + (uint32_t) hex_value(c);
    return v;
}

/// re/_parser.py: the tokenizer and the parser
class Parser {
public:
    explicit Parser(std::u32string pattern) : pat_(std::move(pattern)) {}
    SeqP parse();
    State state;
    const std::u32string& pattern() const { return pat_; }

private:
    void advance();
    bool match(char32_t c) {
        if (next_is(c)) {
            advance();
            return true;
        }
        return false;
    }
    std::optional<std::u32string> get() {
        std::optional<std::u32string> t = next_;
        advance();
        return t;
    }
    bool next_is(char32_t c) const { return next_ && next_->size() == 1 && (*next_)[0] == c; }
    bool next_in(bool (*in)(char32_t)) const { return next_ && next_->size() == 1 && in((*next_)[0]); }
    std::u32string getwhile(int n, bool (*in)(char32_t)) {
        std::u32string out;
        for (int k = 0; k < n && next_in(in); ++k) {
            out += *next_;
            advance();
        }
        return out;
    }
    std::u32string getuntil(char32_t terminator, const char* name);
    size_t tell() const { return index_ - (next_ ? next_->size() : 0); }
    void seek(size_t i) {
        index_ = i;
        advance();
    }
    [[noreturn]] void fail(std::string msg, size_t offset = 0) const { error(pat_, std::move(msg), tell() - offset); }
    void checkgroupname(const std::u32string& name, size_t offset) const {
        if (!py_isidentifier(name))
            fail("bad character in group name " + py_repr_str(utf8_of(name)), name.size() + offset);
    }
    void checklookbehind(int64_t gid) const {
        if (!state.lookbehind) return;
        if (!state.checkgroup(gid)) fail("cannot refer to an open group");
        if (gid >= *state.lookbehind) fail("cannot refer to group defined in the same lookbehind subpattern");
    }
    Node unicode_escape(std::u32string esc);
    Node escape(std::u32string esc);
    Node class_escape(std::u32string esc);
    SeqP parse_sub(bool verbose, int nested);
    SeqP parse_seq(bool verbose, int nested, bool first);
    std::optional<std::pair<int, int>> parse_flags(std::u32string ch);

    struct Depth {   ///< a level of _parse
        explicit Depth(Parser& p) : parser(p) {
            if (++parser.depth_ > kMaxNesting) raise("RecursionError", "maximum recursion depth exceeded");
        }
        ~Depth() { --parser.depth_; }
        Depth(const Depth&) = delete;
        Depth& operator=(const Depth&) = delete;
        Parser& parser;
    };

    std::u32string pat_;
    size_t index_ = 0;
    std::optional<std::u32string> next_;
    int depth_ = 0;
};

void Parser::advance() {
    size_t i = index_;
    if (i >= pat_.size()) {
        next_.reset();
        return;
    }
    std::u32string ch(1, pat_[i]);
    if (pat_[i] == '\\') {
        ++i;
        if (i >= pat_.size()) error(pat_, "bad escape (end of pattern)", pat_.size() - 1);
        ch += pat_[i];
    }
    index_ = i + 1;
    next_ = std::move(ch);
}

std::u32string Parser::getuntil(char32_t terminator, const char* name) {
    std::u32string out;
    for (;;) {
        const std::optional<std::u32string> c = next_;
        advance();
        if (!c) {
            if (out.empty()) fail(std::string("missing ") + name);
            fail("missing " + utf8_of(std::u32string(1, terminator)) + ", unterminated name", out.size());
        }
        if (c->size() == 1 && (*c)[0] == terminator) {
            if (out.empty()) fail(std::string("missing ") + name, 1);
            break;
        }
        out += *c;
    }
    return out;
}

/// \x \u \U \N, the escapes classes and patterns share
Node Parser::unicode_escape(std::u32string esc) {
    const char32_t c = esc[1];
    if (c == 'x') {
        esc += getwhile(2, is_hex);
        if (esc.size() != 4) fail("incomplete escape " + utf8_of(esc), esc.size());
        return node(Op::Literal, parse_base(esc.substr(2), 16));
    }
    if (c == 'u') {
        esc += getwhile(4, is_hex);
        if (esc.size() != 6) fail("incomplete escape " + utf8_of(esc), esc.size());
        return node(Op::Literal, parse_base(esc.substr(2), 16));
    }
    if (c == 'U') {
        esc += getwhile(8, is_hex);
        if (esc.size() != 10) fail("incomplete escape " + utf8_of(esc), esc.size());
        const uint64_t v = std::strtoull(utf8_of(esc.substr(2)).c_str(), nullptr, 16);
        if (v > 0x10FFFF) fail("bad escape " + utf8_of(esc), esc.size());   // chr() raises ValueError
        return node(Op::Literal, (uint32_t) v);
    }
    // \N{name}: Python looks the name up in the Unicode database, which is not here
    if (!match('{')) fail("missing {");
    const std::u32string name = getuntil('}', "character name");
    fail("undefined character name " + py_repr_str(utf8_of(name)), name.size() + 4);
}

Node Parser::escape(std::u32string esc) {
    const char32_t c = esc[1];
    switch (c) {   // CATEGORIES first: \b is a boundary here
        case 'A': return node(Op::At, AtBeginningString);
        case 'b': return node(Op::At, AtBoundary);
        case 'B': return node(Op::At, AtNonBoundary);
        case 'Z': return node(Op::At, AtEndString);
        default: break;
    }
    if (std::optional<Node> cat = category_escape(c)) return *cat;
    if (const int e = simple_escape(c); e >= 0) return node(Op::Literal, (uint32_t) e);
    if (c == 'x' || c == 'u' || c == 'U' || c == 'N') return unicode_escape(std::move(esc));
    if (c == '0') {
        esc += getwhile(2, is_oct);
        return node(Op::Literal, parse_base(esc.substr(1), 8));
    }
    if (is_digit32(c)) {   // an octal escape or a group reference
        if (next_in(is_digit32)) {
            esc += *get();
            if (is_oct(esc[1]) && is_oct(esc[2]) && next_in(is_oct)) {
                esc += *get();
                const uint32_t v = parse_base(esc.substr(1), 8);
                if (v > 0377) fail("octal escape value " + utf8_of(esc) + " outside of range 0-0o377", esc.size());
                return node(Op::Literal, v);
            }
        }
        const int64_t group = (int64_t) parse_base(esc.substr(1), 10);
        if (group < state.groups()) {
            if (!state.checkgroup(group)) fail("cannot refer to an open group", esc.size());
            checklookbehind(group);
            return node(Op::GroupRef, (uint32_t) group);
        }
        fail("invalid group reference " + std::to_string(group), esc.size() - 1);
    }
    if (is_ascii_letter(c)) fail("bad escape " + utf8_of(esc), esc.size());
    return node(Op::Literal, (uint32_t) c);
}

Node Parser::class_escape(std::u32string esc) {
    const char32_t c = esc[1];
    if (const int e = simple_escape(c); e >= 0) return node(Op::Literal, (uint32_t) e);   // \b is a backspace here
    if (std::optional<Node> cat = category_escape(c)) return *cat;
    if (c == 'x' || c == 'u' || c == 'U' || c == 'N') return unicode_escape(std::move(esc));
    if (is_oct(c)) {
        esc += getwhile(2, is_oct);
        const uint32_t v = parse_base(esc.substr(1), 8);
        if (v > 0377) fail("octal escape value " + utf8_of(esc) + " outside of range 0-0o377", esc.size());
        return node(Op::Literal, v);
    }
    if (is_digit32(c) || is_ascii_letter(c)) fail("bad escape " + utf8_of(esc), esc.size());
    return node(Op::Literal, (uint32_t) c);
}

std::optional<std::pair<int, int>> Parser::parse_flags(std::u32string ch) {
    int add = 0, del = 0;
    auto alpha = [](const std::u32string& t) { return t.size() == 1 && py_alpha((uint32_t) t[0]); };
    if (ch != U"-") {
        for (;;) {
            const int flag = flag_of(ch);
            if (ch == U"L") fail("bad inline flags: cannot use 'L' flag with a str pattern");
            add |= flag;
            if ((flag & kTypeFlags) && (add & kTypeFlags) != flag)
                fail("bad inline flags: flags 'a', 'u' and 'L' are incompatible");
            const std::optional<std::u32string> t = get();
            if (!t) fail("missing -, : or )");
            ch = *t;
            if (ch == U")" || ch == U"-" || ch == U":") break;
            if (!flag_of(ch)) fail(alpha(ch) ? "unknown flag" : "missing -, : or )", ch.size());
        }
    }
    if (ch == U")") {
        state.flags |= add;
        return std::nullopt;
    }
    if (add & kGlobalFlags) fail("bad inline flags: cannot turn on global flag", 1);
    if (ch == U"-") {
        const std::optional<std::u32string> t = get();
        if (!t) fail("missing flag");
        ch = *t;
        if (!flag_of(ch)) fail(alpha(ch) ? "unknown flag" : "missing flag", ch.size());
        for (;;) {
            const int flag = flag_of(ch);
            if (flag & kTypeFlags) fail("bad inline flags: cannot turn off flags 'a', 'u' and 'L'");
            del |= flag;
            const std::optional<std::u32string> u = get();
            if (!u) fail("missing :");
            ch = *u;
            if (ch == U":") break;
            if (!flag_of(ch)) fail(alpha(ch) ? "unknown flag" : "missing :", ch.size());
        }
    }
    if (del & kGlobalFlags) fail("bad inline flags: cannot turn off global flag", 1);
    if (add & del) fail("bad inline flags: flag turned on and off", 1);
    return std::make_pair(add, del);
}

SeqP Parser::parse_sub(bool verbose, int nested) {
    std::vector<SeqP> items;
    for (;;) {
        items.push_back(parse_seq(verbose, nested + 1, nested == 0 && items.empty()));
        if (!match('|')) break;
        if (nested == 0) verbose = (state.flags & kVerbose) != 0;
    }
    if (items.size() == 1) return items[0];
    auto p = std::make_shared<Seq>();
    Node br = node(Op::Branch);
    br.alts = std::move(items);
    p->items.push_back(std::move(br));
    return p;
}

/// repeat bounds as int(digits), which must stay below MAXREPEAT
uint32_t repeat_bound(const std::u32string& digits) {
    uint64_t v = 0;
    for (const char32_t c : digits) {
        v = v * 10 + (uint64_t) (c - '0');
        if (v >= kMaxRepeat) raise("OverflowError", "the repetition number is too large");
    }
    return (uint32_t) v;
}

bool verbose_space(char32_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

SeqP Parser::parse_seq(bool verbose, int nested, bool first) {
    const Depth frame(*this);
    auto seq = std::make_shared<Seq>();
    std::vector<Node>& items = seq->items;
    while (next_ && !next_is('|') && !next_is(')')) {
        const std::u32string th = *next_;
        advance();
        if (verbose) {
            if (th.size() == 1 && verbose_space(th[0])) continue;
            if (th == U"#") {
                for (;;) {
                    const std::optional<std::u32string> t = get();
                    if (!t || *t == U"\n") break;
                }
                continue;
            }
        }
        if (th[0] == '\\') {
            items.push_back(escape(th));
            continue;
        }
        const char32_t c = th[0];
        if (std::u32string_view(U".\\[{()*+?^$|").find(c) == std::u32string_view::npos) {
            items.push_back(node(Op::Literal, (uint32_t) c));
        } else if (c == '[') {
            const size_t here = tell() - 1;
            std::vector<Node> set;
            const bool negate = match('^');
            for (;;) {
                const std::optional<std::u32string> t = get();
                if (!t) fail("unterminated character set", tell() - here);
                const std::u32string th1 = *t;
                if (th1 == U"]" && !set.empty()) break;
                Node code1 = th1[0] == '\\' ? class_escape(th1) : node(Op::Literal, (uint32_t) th1[0]);
                if (match('-')) {
                    const std::optional<std::u32string> t2 = get();
                    if (!t2) fail("unterminated character set", tell() - here);
                    const std::u32string that = *t2;
                    if (that == U"]") {
                        if (code1.op == Op::In) code1 = code1.set[0];
                        set.push_back(code1);
                        set.push_back(node(Op::Literal, '-'));
                        break;
                    }
                    const Node code2 = that[0] == '\\' ? class_escape(that) : node(Op::Literal, (uint32_t) that[0]);
                    const std::string msg = "bad character range " + utf8_of(th1) + "-" + utf8_of(that);
                    if (code1.op != Op::Literal || code2.op != Op::Literal || code2.a < code1.a)
                        fail(msg, th1.size() + 1 + that.size());
                    set.push_back(node(Op::Range, code1.a, code2.a));
                } else {
                    if (code1.op == Op::In) code1 = code1.set[0];
                    set.push_back(code1);
                }
            }
            bool one = !set.empty() && set[0].op == Op::Literal;   // after _uniq: one literal
            for (const Node& n : set) one = one && n.op == Op::Literal && n.a == set[0].a;
            if (one) {
                items.push_back(node(negate ? Op::NotLiteral : Op::Literal, set[0].a));
            } else {
                Node in = node(Op::In);
                if (negate) in.set.push_back(node(Op::Negate));
                in.set.insert(in.set.end(), set.begin(), set.end());
                items.push_back(std::move(in));
            }
        } else if (c == '*' || c == '+' || c == '?' || c == '{') {
            const size_t here = tell();
            uint32_t mn = 0, mx = kMaxRepeat;
            if (c == '?') {
                mx = 1;
            } else if (c == '+') {
                mn = 1;
            } else if (c == '{') {
                if (next_is('}')) {
                    items.push_back(node(Op::Literal, '{'));
                    continue;
                }
                std::u32string lo, hi;
                while (next_in(is_digit32)) lo += *get();
                if (match(',')) {
                    while (next_in(is_digit32)) hi += *get();
                } else {
                    hi = lo;
                }
                if (!match('}')) {
                    items.push_back(node(Op::Literal, '{'));
                    seek(here);
                    continue;
                }
                if (!lo.empty()) mn = repeat_bound(lo);
                if (!hi.empty()) {
                    mx = repeat_bound(hi);
                    if (mx < mn) fail("min repeat greater than max repeat", tell() - here);
                }
            }
            if (items.empty() || items.back().op == Op::At) fail("nothing to repeat", tell() - here + th.size());
            const Op last = items.back().op;
            if (last == Op::MaxRepeat || last == Op::MinRepeat || last == Op::PossRepeat)
                fail("multiple repeat", tell() - here + th.size());
            Node item = std::move(items.back());
            SeqP body;
            if (item.op == Op::Subpattern && item.a == 0 && !item.add && !item.del) {
                body = item.sub;
            } else {
                body = std::make_shared<Seq>();
                body->items.push_back(std::move(item));
            }
            Node rep = node(Op::MaxRepeat, mn, mx);
            rep.sub = body;
            if (match('?')) rep.op = Op::MinRepeat;
            else if (match('+')) rep.op = Op::PossRepeat;
            items.back() = std::move(rep);
        } else if (c == '.') {
            items.push_back(node(Op::Any));
        } else if (c == '(') {
            const size_t start = tell() - 1;
            bool capture = true, atomic = false;
            std::optional<std::u32string> name;
            int add = 0, del = 0;
            if (match('?')) {
                const std::optional<std::u32string> t = get();
                if (!t) fail("unexpected end of pattern");
                std::u32string ch = *t;
                if (ch == U"P") {
                    if (match('<')) {
                        name = getuntil('>', "group name");
                        checkgroupname(*name, 1);
                    } else if (match('=')) {
                        const std::u32string ref = getuntil(')', "group name");
                        checkgroupname(ref, 1);
                        const auto it = state.groupdict.find(ref);
                        if (it == state.groupdict.end())
                            fail("unknown group name " + py_repr_str(utf8_of(ref)), ref.size() + 1);
                        if (!state.checkgroup(it->second)) fail("cannot refer to an open group", ref.size() + 1);
                        checklookbehind(it->second);
                        items.push_back(node(Op::GroupRef, (uint32_t) it->second));
                        continue;
                    } else {
                        const std::optional<std::u32string> t2 = get();
                        if (!t2) fail("unexpected end of pattern");
                        fail("unknown extension ?P" + utf8_of(*t2), t2->size() + 2);
                    }
                } else if (ch == U":") {
                    capture = false;
                } else if (ch == U"#") {
                    for (;;) {
                        if (!next_) fail("missing ), unterminated comment", tell() - start);
                        if (*get() == U")") break;
                    }
                    continue;
                } else if (ch == U"=" || ch == U"!" || ch == U"<") {
                    bool behind = false;
                    std::optional<int> saved;
                    if (ch == U"<") {
                        const std::optional<std::u32string> t2 = get();
                        if (!t2) fail("unexpected end of pattern");
                        ch = *t2;
                        if (ch != U"=" && ch != U"!") fail("unknown extension ?<" + utf8_of(ch), ch.size() + 2);
                        behind = true;
                        saved = state.lookbehind;
                        if (!saved) state.lookbehind = state.groups();
                    }
                    SeqP p = parse_sub(verbose, nested + 1);
                    if (behind && !saved) state.lookbehind.reset();
                    if (!match(')')) fail("missing ), unterminated subpattern", tell() - start);
                    Node as = node(ch == U"=" ? Op::Assert : Op::AssertNot, behind ? 1 : 0);
                    as.sub = p;
                    items.push_back(std::move(as));
                    continue;
                } else if (ch == U"(") {
                    const std::u32string condname = getuntil(')', "group name");
                    int64_t condgroup = 0;
                    if (!std::all_of(condname.begin(), condname.end(), is_digit32)) {
                        checkgroupname(condname, 1);
                        const auto it = state.groupdict.find(condname);
                        if (it == state.groupdict.end())
                            fail("unknown group name " + py_repr_str(utf8_of(condname)), condname.size() + 1);
                        condgroup = it->second;
                    } else {
                        std::string digits = utf8_of(condname);
                        digits.erase(0, std::min(digits.find_first_not_of('0'), digits.size() - 1));
                        condgroup = digits.size() > 18 ? INT64_MAX : std::stoll(digits);
                        if (!condgroup) fail("bad group number", condname.size() + 1);
                        if (condgroup >= kMaxGroups) fail("invalid group reference " + digits, condname.size() + 1);
                        const bool seen = std::any_of(state.grouprefpos.begin(), state.grouprefpos.end(),
                                                      [&](const auto& g) { return g.first == condgroup; });
                        if (!seen) state.grouprefpos.push_back({condgroup, tell() - condname.size() - 1});
                    }
                    checklookbehind(condgroup);
                    SeqP yes = parse_seq(verbose, nested + 1, false);
                    SeqP no;
                    if (match('|')) {
                        no = parse_seq(verbose, nested + 1, false);
                        if (next_is('|')) fail("conditional backref with more than two branches");
                    }
                    if (!match(')')) fail("missing ), unterminated subpattern", tell() - start);
                    Node ge = node(Op::GroupRefExists, (uint32_t) condgroup);
                    ge.sub = yes;
                    ge.no = no;
                    items.push_back(std::move(ge));
                    continue;
                } else if (ch == U">") {
                    capture = false;
                    atomic = true;
                } else if (flag_of(ch) || ch == U"-") {
                    const std::optional<std::pair<int, int>> flags = parse_flags(ch);
                    if (!flags) {   // global flags
                        if (!first || !items.empty())
                            fail("global flags not at the start of the expression", tell() - start);
                        verbose = (state.flags & kVerbose) != 0;
                        continue;
                    }
                    add = flags->first;
                    del = flags->second;
                    capture = false;
                } else {
                    fail("unknown extension ?" + utf8_of(ch), ch.size() + 1);
                }
            }
            int group = 0;
            if (capture) {
                group = state.groups();
                state.widths.push_back(std::nullopt);
                if (name) {
                    const auto it = state.groupdict.find(*name);
                    if (it != state.groupdict.end())
                        fail("redefinition of group name " + py_repr_str(utf8_of(*name)) + " as group " +
                                 std::to_string(group) + "; was group " + std::to_string(it->second),
                             name->size() + 1);
                    state.groupdict[*name] = group;
                }
            }
            const bool sub_verbose = (verbose || (add & kVerbose)) && !(del & kVerbose);
            SeqP p = parse_sub(sub_verbose, nested + 1);
            if (!match(')')) fail("missing ), unterminated subpattern", tell() - start);
            if (group) state.widths[(size_t) group] = width(*p, state);
            Node sp = node(atomic ? Op::Atomic : Op::Subpattern, (uint32_t) group);
            sp.add = add;
            sp.del = del;
            sp.sub = p;
            items.push_back(std::move(sp));
        } else if (c == '^') {
            items.push_back(node(Op::At, AtBeginning));
        } else if (c == '$') {
            items.push_back(node(Op::At, AtEnd));
        }
    }
    return seq;
}

SeqP Parser::parse() {
    advance();
    SeqP p = parse_sub(false, 0);
    if (state.flags & kLocale) raise("ValueError", "cannot use LOCALE flag with a str pattern");
    if (!(state.flags & kAscii)) state.flags |= kUnicode;
    else if (state.flags & kUnicode) raise("ValueError", "ASCII and UNICODE flags are incompatible");
    if (next_) fail("unbalanced parenthesis");
    for (const auto& [g, pos] : state.grouprefpos)
        if (g >= state.groups()) error(pat_, "invalid group reference " + std::to_string(g), pos);
    return p;
}
}   // namespace

// ---- the program
namespace {
/// a character set: ranges of characters (case folded where the pattern ignores case) and categories
struct CharSet {
    bool negate = false;
    uint8_t fold = 0;   ///< what is tested: 0 the character, 1 its lower case, 2 its ASCII lower case
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    std::vector<std::pair<uint32_t, uint32_t>> uni_ranges;   ///< RANGE_UNI_IGNORE: the character or its upper case
    std::vector<std::pair<uint32_t, bool>> cats;             ///< a category, Unicode or ASCII
    bool match(uint32_t ch) const;
};

uint32_t fold(uint32_t ch, uint8_t mode) {
    if (mode == 1) return sre_lower(ch);
    if (mode == 2) return ch >= 'A' && ch <= 'Z' ? ch + 32 : ch;
    return ch;
}

bool category(uint32_t cat, bool uni, uint32_t ch) {
    switch (cat) {
        case CatDigit: return uni ? py_decimal(ch) >= 0 : is_digit(ch);
        case CatNotDigit: return !category(CatDigit, uni, ch);
        case CatSpace: return uni ? py_isspace(ch) : ch == ' ' || (ch >= 9 && ch <= 13);
        case CatNotSpace: return !category(CatSpace, uni, ch);
        case CatWord: return uni ? py_word(ch) : ch < 0x80 && (is_ascii_letter(ch) || is_digit(ch) || ch == '_');
        default: return !category(CatWord, uni, ch);
    }
}

bool CharSet::match(uint32_t ch) const {
    const uint32_t c = re::fold(ch, fold);
    bool hit = false;
    const auto it = std::upper_bound(ranges.begin(), ranges.end(), c,
                                     [](uint32_t x, const std::pair<uint32_t, uint32_t>& r) { return x < r.first; });
    if (it != ranges.begin() && c <= (it - 1)->second) hit = true;
    for (size_t k = 0; !hit && k < uni_ranges.size(); ++k) {
        const uint32_t up = sre_upper(c);
        hit = (c >= uni_ranges[k].first && c <= uni_ranges[k].second) ||
              (up >= uni_ranges[k].first && up <= uni_ranges[k].second);
    }
    for (size_t k = 0; !hit && k < cats.size(); ++k) hit = category(cats[k].first, cats[k].second, c);
    return hit != negate;
}

void merge(std::vector<std::pair<uint32_t, uint32_t>>& r) {
    std::sort(r.begin(), r.end());
    std::vector<std::pair<uint32_t, uint32_t>> m;
    for (const auto& x : r) {
        if (!m.empty() && x.first <= m.back().second + 1) m.back().second = std::max(m.back().second, x.second);
        else m.push_back(x);
    }
    r = std::move(m);
}

enum class I : uint8_t {
    Char,
    NotChar,
    Set,
    Any,
    AnyAll,
    At,
    Split,
    Jmp,
    Mark,
    Rep1,
    RepInit,
    Until,
    Poss,
    Atomic,
    Assert,
    GroupRef,
    GroupExists,
    Match
};
struct Inst {
    I op = I::Match;
    uint8_t mode = 0;        ///< Char/NotChar/GroupRef: case folding; Rep1: greedy, lazy, possessive; Until: 1 greedy;
                             ///< Assert: 1 negative
    uint32_t x = 0, y = 0;   ///< a character, set, code, slot, repeat or group; jump targets
    uint32_t min = 0, max = 0;
    uint64_t back = 0;   ///< a lookbehind's width
};
}   // namespace

struct Prog {
    std::vector<Inst> code;
    std::vector<CharSet> sets;
    int groups = 0;    ///< capturing groups
    int repeats = 0;   ///< repeats of more than one character
};

namespace {
int combine(int flags, int add, int del) {
    if (add & kTypeFlags) flags &= ~kTypeFlags;
    return (flags | add) & ~del;
}

/// _compiler._simple: one character at a time
bool simple(const Seq& p) {
    if (p.items.size() != 1) return false;
    const Node& n = p.items[0];
    if (n.op == Op::Subpattern) return n.a == 0 && simple(*n.sub);
    return n.op == Op::Literal || n.op == Op::NotLiteral || n.op == Op::Any || n.op == Op::In;
}

bool ascii_iscased(uint32_t ch) { return ch < 0x80 && is_ascii_letter(ch); }

/// re/_compiler.py: the program of a parsed pattern
class Compiler {
public:
    explicit Compiler(const State& st) : st_(st) {}
    Prog prog;
    void seq(const Seq& p, int flags) {
        for (const Node& n : p.items) item(n, flags);
    }
    uint32_t emit(I op) {
        Inst in;
        in.op = op;
        return emit(in);
    }
    uint32_t emit(const Inst& in) {
        prog.code.push_back(in);
        return (uint32_t) prog.code.size() - 1;
    }
    uint32_t pc() const { return (uint32_t) prog.code.size(); }

private:
    void item(const Node& n, int flags);
    void literal(uint32_t ch, bool negate, int flags);
    uint32_t charset(const std::vector<Node>& set, int flags);
    void unit(const Seq& p, int flags) {
        const Node& n = p.items[0];
        if (n.op == Op::Subpattern) unit(*n.sub, combine(flags, n.add, n.del));
        else item(n, flags);
    }
    const State& st_;
};

void Compiler::literal(uint32_t ch, bool negate, int flags) {
    Inst in;
    in.op = negate ? I::NotChar : I::Char;
    in.x = ch;
    const bool uni = (flags & kUnicode) != 0;
    if ((flags & kIgnoreCase) && (uni ? sre_iscased(ch) : ascii_iscased(ch))) {
        const uint32_t lo = uni ? sre_lower(ch) : fold(ch, 2);
        if (const std::vector<uint32_t>* extra = uni ? sre_extra_cases(lo) : nullptr) {
            CharSet cs;
            cs.negate = negate;
            cs.fold = 1;
            cs.ranges.push_back({lo, lo});
            for (const uint32_t e : *extra) cs.ranges.push_back({e, e});
            merge(cs.ranges);
            in.op = I::Set;
            in.x = (uint32_t) prog.sets.size();
            prog.sets.push_back(std::move(cs));
        } else {
            in.x = lo;
            in.mode = uni ? 1 : 2;
        }
    }
    emit(in);
}

/// _optimize_charset's meaning: with IGNORECASE the set holds the lower cases (and their extra cases), and a set with
/// a cased character tests the lower case of the subject's
uint32_t Compiler::charset(const std::vector<Node>& set, int flags) {
    CharSet cs;
    const bool ic = (flags & kIgnoreCase) != 0, uni = (flags & kUnicode) != 0;
    bool hascased = false;
    auto add_folded = [&](uint32_t c) {
        const uint32_t lo = uni ? sre_lower(c) : fold(c, 2);
        cs.ranges.push_back({lo, lo});
        if (const std::vector<uint32_t>* extra = uni ? sre_extra_cases(lo) : nullptr)
            for (const uint32_t e : *extra) cs.ranges.push_back({e, e});
        return lo;
    };
    for (const Node& n : set) {
        switch (n.op) {
            case Op::Negate: cs.negate = true; break;
            case Op::Literal:
                if (!ic) {
                    cs.ranges.push_back({n.a, n.a});
                } else {
                    const uint32_t lo = add_folded(n.a);
                    if (uni ? sre_iscased(lo) : ascii_iscased(lo)) hascased = true;
                }
                break;
            case Op::Range:
                if (!ic) {
                    cs.ranges.push_back({n.a, n.b});
                    break;
                }
                for (uint32_t c = n.a; c <= std::min(n.b, 0xFFFFu); ++c) add_folded(c);
                if (n.b > 0xFFFF) {   // the non-BMP part (IndexError in Python): a range tested on the lower case
                    (uni ? cs.uni_ranges : cs.ranges).push_back({n.a, n.b});
                    hascased = true;
                } else {
                    for (uint32_t c = n.a; c <= n.b && !hascased; ++c)
                        hascased = uni ? sre_iscased(c) : ascii_iscased(c);
                }
                break;
            case Op::Category: cs.cats.push_back({n.a, uni}); break;
            default: break;
        }
    }
    cs.fold = ic && hascased ? (uni ? 1 : 2) : 0;
    merge(cs.ranges);
    prog.sets.push_back(std::move(cs));
    return (uint32_t) prog.sets.size() - 1;
}

void Compiler::item(const Node& n, int flags) {
    switch (n.op) {
        case Op::Literal:
        case Op::NotLiteral: literal(n.a, n.op == Op::NotLiteral, flags); break;
        case Op::In: {
            Inst in;
            in.op = I::Set;
            in.x = charset(n.set, flags);
            emit(in);
            break;
        }
        case Op::Any: emit(flags & kDotAll ? I::AnyAll : I::Any); break;
        case Op::At: {
            uint32_t code = n.a;
            if (flags & kMultiline) {
                if (code == AtBeginning) code = AtBeginningLine;
                else if (code == AtEnd) code = AtEndLine;
            }
            if (flags & kUnicode) {
                if (code == AtBoundary) code = AtUniBoundary;
                else if (code == AtNonBoundary) code = AtUniNonBoundary;
            }
            Inst in;
            in.op = I::At;
            in.x = code;
            emit(in);
            break;
        }
        case Op::Branch: {
            std::vector<uint32_t> ends;
            for (size_t k = 0; k < n.alts.size(); ++k) {
                if (k + 1 == n.alts.size()) {
                    seq(*n.alts[k], flags);
                    break;
                }
                const uint32_t split = emit(I::Split);
                prog.code[split].x = pc();
                seq(*n.alts[k], flags);
                ends.push_back(emit(I::Jmp));
                prog.code[split].y = pc();
            }
            for (const uint32_t e : ends) prog.code[e].x = pc();
            break;
        }
        case Op::Subpattern: {
            Inst mark;
            mark.op = I::Mark;
            if (n.a) {
                mark.x = (n.a - 1) * 2;
                emit(mark);
            }
            seq(*n.sub, combine(flags, n.add, n.del));
            if (n.a) {
                mark.x = (n.a - 1) * 2 + 1;
                emit(mark);
            }
            break;
        }
        case Op::Atomic: {
            const uint32_t at = emit(I::Atomic);
            prog.code[at].x = pc();
            seq(*n.sub, flags);
            emit(I::Match);
            prog.code[at].y = pc();
            break;
        }
        case Op::MaxRepeat:
        case Op::MinRepeat:
        case Op::PossRepeat: {
            if (flags & kTemplate)
                raise("re.error", std::string("internal: unsupported template operator ") +
                                      (n.op == Op::MaxRepeat   ? "MAX_REPEAT"
                                       : n.op == Op::MinRepeat ? "MIN_REPEAT"
                                                               : "POSSESSIVE_REPEAT"));
            Inst rep;
            rep.min = n.a;
            rep.max = n.b;
            if (simple(*n.sub)) {
                rep.op = I::Rep1;
                rep.mode = n.op == Op::MaxRepeat ? 0 : n.op == Op::MinRepeat ? 1 : 2;
                const uint32_t at = emit(rep);
                prog.code[at].x = pc();
                unit(*n.sub, flags);
                prog.code[at].y = pc();
            } else if (n.op == Op::PossRepeat) {
                rep.op = I::Poss;
                const uint32_t at = emit(rep);
                prog.code[at].x = pc();
                seq(*n.sub, flags);
                emit(I::Match);
                prog.code[at].y = pc();
            } else {
                Inst init;
                init.op = I::RepInit;
                init.x = (uint32_t) prog.repeats++;
                const uint32_t at = emit(init);
                const uint32_t body = pc();
                seq(*n.sub, flags);
                rep.op = I::Until;
                rep.x = init.x;
                rep.y = body;
                rep.mode = n.op == Op::MaxRepeat ? 1 : 0;
                prog.code[at].y = emit(rep);
            }
            break;
        }
        case Op::GroupRef: {
            Inst g;
            g.op = I::GroupRef;
            g.x = n.a - 1;
            g.mode = !(flags & kIgnoreCase) ? 0 : (flags & kUnicode) ? 1 : 2;
            emit(g);
            break;
        }
        case Op::GroupRefExists: {
            Inst g;
            g.op = I::GroupExists;
            g.x = n.a - 1;
            const uint32_t at = emit(g);
            seq(*n.sub, flags);
            if (n.no) {
                const uint32_t j = emit(I::Jmp);
                prog.code[at].y = pc();
                seq(*n.no, flags);
                prog.code[j].x = pc();
            } else {
                prog.code[at].y = pc();
            }
            break;
        }
        case Op::Assert:
        case Op::AssertNot: {
            Inst as;
            as.op = I::Assert;
            as.mode = n.op == Op::AssertNot ? 1 : 0;
            if (n.a) {
                const auto w = width(*n.sub, st_);
                if (w.first > kMaxCode) raise("re.error", "looks too much behind");
                if (w.first != w.second) raise("re.error", "look-behind requires fixed-width pattern");
                as.back = w.first;
            }
            const uint32_t at = emit(as);
            prog.code[at].x = pc();
            seq(*n.sub, flags);
            emit(I::Match);
            prog.code[at].y = pc();
            break;
        }
        default: break;
    }
}

/// a backtracking machine: choice points and an undo log of the registers (group marks, repeat counts)
class Machine {
public:
    Machine(const Prog& p, const std::u32string& s, uint64_t& steps)
        : p_(p), s_(s), n_((int64_t) s.size()), steps_(steps) {}
    bool search();

private:
    enum : uint8_t { kAlt, kGreedy, kLazy, kUntilLazy };
    struct Choice {
        uint32_t pc;
        uint8_t kind;
        int64_t sp;
        size_t undo;
        int64_t a;       ///< Rep1: the count to try (greedy) or tried (lazy); Until: the count
        uint32_t inst;   ///< the Rep1 or Until
    };
    struct Undo {
        int64_t* slot;
        int64_t old;
    };
    bool run(uint32_t pc, int64_t sp, int64_t& end);
    bool sub(uint32_t pc, int64_t sp, int64_t& end) {   // an atomic part: its first match, or nothing changed
        const size_t base = stack_.size(), u = undo_.size();
        const bool ok = run(pc, sp, end);
        stack_.resize(base);
        if (!ok) undo_to(u);
        return ok;
    }
    bool backtrack(size_t base, uint32_t& pc, int64_t& sp);
    bool unit(const Inst& u, uint32_t ch) const {
        switch (u.op) {
            case I::Char: return fold(ch, u.mode) == u.x;
            case I::NotChar: return fold(ch, u.mode) != u.x;
            case I::Set: return p_.sets[u.x].match(ch);
            case I::Any: return ch != '\n';
            default: return true;
        }
    }
    bool at(uint32_t code, int64_t sp) const;
    void set(int64_t& slot, int64_t v) {
        undo_.push_back({&slot, slot});
        slot = v;
    }
    void undo_to(size_t n) {
        while (undo_.size() > n) {
            *undo_.back().slot = undo_.back().old;
            undo_.pop_back();
        }
    }
    void step() {
        if (++steps_ > kMaxSteps) raise("RuntimeError", "regular expression matching took too long");
        if (stack_.size() * sizeof(Choice) + undo_.size() * sizeof(Undo) > kMaxMatchBytes)   // a repeat of empty steps
            raise("RuntimeError", "regular expression matching took too much memory");
    }
    uint32_t ch(int64_t k) const { return (uint32_t) s_[(size_t) k]; }

    const Prog& p_;
    const std::u32string& s_;
    int64_t n_;
    std::vector<int64_t> marks_, count_, last_;
    std::vector<Undo> undo_;
    std::vector<Choice> stack_;
    uint64_t& steps_;   ///< shared by a validation's searches
};

bool Machine::at(uint32_t code, int64_t sp) const {
    switch (code) {
        case AtBeginning:
        case AtBeginningString: return sp == 0;
        case AtBeginningLine: return sp == 0 || ch(sp - 1) == '\n';
        case AtEnd: return (n_ - sp == 1 && ch(sp) == '\n') || sp == n_;
        case AtEndLine: return sp == n_ || ch(sp) == '\n';
        case AtEndString: return sp == n_;
        default: {
            if (n_ == 0) return false;
            const bool uni = code == AtUniBoundary || code == AtUniNonBoundary;
            const bool that = sp > 0 && category(CatWord, uni, ch(sp - 1));
            const bool here = sp < n_ && category(CatWord, uni, ch(sp));
            return code == AtBoundary || code == AtUniBoundary ? here != that : here == that;
        }
    }
}

bool Machine::backtrack(size_t base, uint32_t& pc, int64_t& sp) {
    while (stack_.size() > base) {
        step();
        const Choice c = stack_.back();
        stack_.pop_back();
        undo_to(c.undo);
        switch (c.kind) {
            case kAlt:
                pc = c.pc;
                sp = c.sp;
                return true;
            case kGreedy: {   // one character fewer
                if (c.a > (int64_t) p_.code[c.inst].min)
                    stack_.push_back({c.pc, kGreedy, c.sp, c.undo, c.a - 1, c.inst});
                pc = c.pc;
                sp = c.sp + c.a;
                return true;
            }
            case kLazy: {   // one character more
                const Inst& r = p_.code[c.inst];
                if (r.max != kMaxRepeat && c.a >= (int64_t) r.max) continue;
                const int64_t k = c.sp + c.a;
                if (k >= n_ || !unit(p_.code[r.x], ch(k))) continue;
                stack_.push_back({c.pc, kLazy, c.sp, c.undo, c.a + 1, c.inst});
                pc = c.pc;
                sp = k + 1;
                return true;
            }
            default: {   // a lazy repeat's next iteration
                const Inst& u = p_.code[c.inst];
                set(count_[u.x], c.a);
                set(last_[u.x], c.sp);
                pc = u.y;
                sp = c.sp;
                return true;
            }
        }
    }
    return false;
}

bool Machine::run(uint32_t pc, int64_t sp, int64_t& end) {
    const size_t base = stack_.size();
    for (;;) {
        step();
        const Inst& in = p_.code[pc];
        switch (in.op) {
            case I::Char:
            case I::NotChar:
            case I::Set:
            case I::Any:
            case I::AnyAll:
                if (sp < n_ && unit(in, ch(sp))) {
                    ++sp;
                    ++pc;
                    continue;
                }
                break;
            case I::At:
                if (at(in.x, sp)) {
                    ++pc;
                    continue;
                }
                break;
            case I::Split:
                stack_.push_back({in.y, kAlt, sp, undo_.size(), 0, 0});
                pc = in.x;
                continue;
            case I::Jmp: pc = in.x; continue;
            case I::Mark:
                set(marks_[in.x], sp);
                ++pc;
                continue;
            case I::Rep1: {
                const Inst& u = p_.code[in.x];
                const int64_t mn = in.min, mx = in.max == kMaxRepeat ? INT64_MAX : (int64_t) in.max;
                if (mn > n_ - sp) break;
                int64_t c = 0;
                if (in.mode == 1) {
                    while (c < mn && unit(u, ch(sp + c))) ++c;
                    if (c < mn) break;
                    stack_.push_back({in.y, kLazy, sp, undo_.size(), c, pc});
                } else {
                    while (c < mx && sp + c < n_ && unit(u, ch(sp + c))) ++c;
                    if (c < mn) break;
                    if (in.mode == 0 && c > mn) stack_.push_back({in.y, kGreedy, sp, undo_.size(), c - 1, pc});
                }
                sp += c;
                pc = in.y;
                continue;
            }
            case I::RepInit:
                set(count_[in.x], -1);
                set(last_[in.x], -1);
                pc = in.y;
                continue;
            case I::Until: {
                const int64_t count = count_[in.x] + 1;
                if (count < (int64_t) in.min) {
                    set(count_[in.x], count);
                    pc = in.y;
                    continue;
                }
                const bool more = (in.max == kMaxRepeat || count < (int64_t) in.max) && sp != last_[in.x];
                if (in.mode == 1) {   // greedy: another iteration first, then the tail
                    if (more) {
                        stack_.push_back({pc + 1, kAlt, sp, undo_.size(), 0, 0});
                        set(count_[in.x], count);
                        set(last_[in.x], sp);
                        pc = in.y;
                        continue;
                    }
                } else if (more) {
                    stack_.push_back({0, kUntilLazy, sp, undo_.size(), count, pc});
                }
                ++pc;
                continue;
            }
            case I::Poss: {   // each iteration atomic, as many as match
                int64_t count = 0, e = 0;
                bool failed = false;
                while (count < (int64_t) in.min) {
                    if (!sub(in.x, sp, e)) {
                        failed = true;
                        break;
                    }
                    sp = e;
                    ++count;
                }
                if (failed) break;
                int64_t last = -1;
                while ((in.max == kMaxRepeat || count < (int64_t) in.max) && sp != last) {
                    last = sp;
                    if (!sub(in.x, sp, e)) break;
                    sp = e;
                    ++count;
                }
                pc = in.y;
                continue;
            }
            case I::Atomic: {
                int64_t e = 0;
                if (!sub(in.x, sp, e)) break;
                sp = e;
                pc = in.y;
                continue;
            }
            case I::Assert: {
                int64_t e = 0;
                const bool room = sp >= (int64_t) in.back;
                if (in.mode == 0) {
                    if (!room || !sub(in.x, sp - (int64_t) in.back, e)) break;
                } else if (room) {
                    const size_t u = undo_.size();
                    if (sub(in.x, sp - (int64_t) in.back, e)) {
                        undo_to(u);
                        break;
                    }
                }
                pc = in.y;
                continue;
            }
            case I::GroupRef: {
                const int64_t a = marks_[2 * (size_t) in.x], b = marks_[2 * (size_t) in.x + 1];
                if (a < 0 || b < 0 || b < a || sp + (b - a) > n_) break;
                bool same = true;
                for (int64_t k = 0; same && k < b - a; ++k)
                    same = fold(ch(sp + k), in.mode) == fold(ch(a + k), in.mode);
                if (!same) break;
                sp += b - a;
                ++pc;
                continue;
            }
            case I::GroupExists: {
                const int64_t a = marks_[2 * (size_t) in.x], b = marks_[2 * (size_t) in.x + 1];
                pc = a < 0 || b < 0 || b < a ? in.y : pc + 1;
                continue;
            }
            case I::Match: end = sp; return true;
        }
        if (!backtrack(base, pc, sp)) return false;
    }
}

bool Machine::search() {
    const bool anchored = !p_.code.empty() && p_.code[0].op == I::At &&
                          (p_.code[0].x == AtBeginning || p_.code[0].x == AtBeginningString);
    for (int64_t start = 0; start <= n_; ++start) {
        marks_.assign((size_t) p_.groups * 2, -1);
        count_.assign((size_t) p_.repeats, -1);
        last_.assign((size_t) p_.repeats, -1);
        undo_.clear();
        stack_.clear();
        int64_t end = 0;
        if (run(0, start, end)) return true;
        if (anchored) break;
    }
    return false;
}
}   // namespace

std::shared_ptr<const Prog> compile(const std::string& pattern) {
    Parser ps(code_points(pattern));
    const SeqP p = ps.parse();
    Compiler cc(ps.state);
    cc.seq(*p, ps.state.flags);
    cc.emit(I::Match);
    cc.prog.groups = ps.state.groups() - 1;
    return std::make_shared<const Prog>(std::move(cc.prog));
}

bool search(const Prog& prog, std::string_view subject, uint64_t& steps) {
    const std::u32string s = code_points(subject);
    Machine m(prog, s, steps);
    return m.search();
}

}   // namespace lamina::py::re
