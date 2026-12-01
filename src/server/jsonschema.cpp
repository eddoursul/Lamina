// src/server/jsonschema.cpp - jsonschema's validator classes, keywords and references, as Python runs them
#include "jsonschema.hpp"

#include "py_json.hpp"
#include "py_url.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace lamina::py {

namespace {
#include "jsonschema_tables.inc"   // kMetaDocs
}   // namespace

// ============================================================================================ jsonschema._utils
namespace {
/// jsonschema._utils.extras_msg: "'a', 'b' were" (as "%s %s")
std::string extras_msg(const std::vector<std::string>& reprs) {
    return joined(reprs) + (reprs.size() == 1 ? " was" : " were");
}

/// jsonschema._utils.equal: bools are not numbers, sequences and mappings compare item by item. `frames`: what is
/// left of Python's recursion limit (equal, _sequence_equal and its generator per level)
bool js_equal(const Val& a, const Val& b, int frames) {
    if (frames <= 0) raise("RecursionError", "maximum recursion depth exceeded");
    if (a.k == K::Str || b.k == K::Str) return a.k == b.k && a.s == b.s;
    if (a.k == K::List && b.k == K::List) {
        if (a.list.size() != b.list.size()) return false;
        for (size_t j = 0; j < a.list.size(); ++j)
            if (!js_equal(a.list[j], b.list[j], frames - 3)) return false;
        return true;
    }
    if (a.k == K::Dict && b.k == K::Dict) {
        if (a.dict.size() != b.dict.size()) return false;
        for (const Member& m : a.dict) {
            const Val* o = b.get(m.key);
            if (o == nullptr || !js_equal(m.val, *o, frames - 3)) return false;
        }
        return true;
    }
    if (a.k == K::Bool || b.k == K::Bool) return a.k == b.k && a.b == b.b;
    if (a.number() && b.number()) return num_cmp(a, b) == 0;
    return a.k == K::None && b.k == K::None;
}

/// jsonschema._utils.uniq: neighbours after sorting, or every pair when the items cannot be sorted
bool uniq(const std::vector<Val>& items, int frames) {
    const size_t n = items.size();
    int kind = -1;
    bool sortable = true;
    if (n >= 2) {
        for (const Val& v : items) {   // unbool's markers, None and dicts never order; neither do mixed kinds
            const int kv = v.number() ? 0 : v.k == K::Str ? 1 : v.k == K::List ? 2 : 3;
            if (kv == 3 || (kind >= 0 && kv != kind)) {
                sortable = false;
                break;
            }
            kind = kv;
        }
    }
    if (sortable) {
        try {
            const std::vector<const Val*> sorted = py_sorted(items);
            for (size_t j = 1; j < sorted.size(); ++j)
                if (js_equal(*sorted[j - 1], *sorted[j], frames)) return false;
            return true;
        } catch (const Unordered&) {}
    }
    for (size_t j = 1; j < n; ++j)
        for (size_t m = 0; m < j; ++m)
            if (js_equal(items[m], items[j], frames)) return false;
    return true;
}
}   // namespace

// ============================================================================================ referencing
namespace {
/// referencing's Unresolvable and its subclasses
bool unresolvable(const std::string& type) {
    return type == "Unresolvable" || type == "PointerToNowhere" || type == "NoSuchAnchor" || type == "InvalidAnchor";
}

/// the dialect ids referencing knows (Specification lookup by $schema, without a trailing "#")
constexpr std::string_view kSpecIds[] = {
    "http://json-schema.org/draft-03/schema",       "http://json-schema.org/draft-04/schema",
    "http://json-schema.org/draft-06/schema",       "http://json-schema.org/draft-07/schema",
    "https://json-schema.org/draft/2019-09/schema", "https://json-schema.org/draft/2020-12/schema"};

std::string rstrip_hash(std::string s) {
    while (!s.empty() && s.back() == '#') s.pop_back();
    return s;
}

/// Specification.detect with a default: the specification a subschema's $schema names
Draft spec_of(const Val& contents, Draft dflt) {
    if (contents.k != K::Dict) return dflt;
    const Val* v = contents.get("$schema");
    if (v == nullptr || v->k == K::None) return dflt;
    if (v->k != K::Str) no_attribute(*v, "rstrip");
    const std::string id = rstrip_hash(v->s);
    for (int d = 0; d < 6; ++d)
        if (id == kSpecIds[d]) return (Draft) d;
    return dflt;
}

/// `key in contents`
bool contains_key(const Val& contents, const char* key) {
    switch (contents.k) {
        case K::Dict: return contents.has(key);
        case K::Str: return contents.s.find(key) != npos;
        case K::List:
            return std::any_of(contents.list.begin(), contents.list.end(),
                               [&](const Val& e) { return e.k == K::Str && e.s == key; });
        default: raise("TypeError", std::string("argument of type '") + type_name(contents) + "' is not iterable");
    }
}

/// the specification's id_of (nullptr: None)
const Val* id_of(const Val& c, Draft d) {
    if (d >= Draft::D2019) {
        if (c.k == K::Bool) return nullptr;
        if (c.k != K::Dict) no_attribute(c, "get");
        const Val* id = c.get("$id");
        return id != nullptr && id->k != K::None ? id : nullptr;
    }
    const bool dollar = d >= Draft::D6;
    if (dollar && c.k == K::Bool) return nullptr;
    if (contains_key(c, "$ref")) return nullptr;
    if (c.k != K::Dict) no_attribute(c, "get");
    const Val* id = c.get(dollar ? "$id" : "id");
    if (id == nullptr || id->k == K::None) return nullptr;
    if (id->k != K::Str) no_attribute(*id, "startswith");
    return starts_with(id->s, "#") ? nullptr : id;
}
}   // namespace

std::optional<std::string> resource_id(const Val& c, Draft d) {
    const Val* id = id_of(c, d);
    if (id == nullptr) return std::nullopt;
    if (id->k != K::Str) no_attribute(*id, "rstrip");
    return rstrip_hash(id->s);
}

namespace {
/// the specification's anchors_in: (name, dynamic)
std::vector<std::pair<std::string, bool>> anchors_in(const Val& c, Draft d) {
    std::vector<std::pair<std::string, bool>> out;
    if (d >= Draft::D2019) {
        if (c.k == K::Bool) return out;
        if (c.k != K::Dict) no_attribute(c, "get");
        if (const Val* a = c.get("$anchor"); a != nullptr && a->k == K::Str) out.push_back({a->s, false});
        if (d == Draft::D2020)
            if (const Val* a = c.get("$dynamicAnchor"); a != nullptr && a->k == K::Str) out.push_back({a->s, true});
        return out;
    }
    if (d >= Draft::D6 && c.k == K::Bool) return out;
    if (c.k != K::Dict) no_attribute(c, "get");
    const Val* id = c.get(d >= Draft::D6 ? "$id" : "id");
    if (id == nullptr) return out;
    if (id->k != K::Str) no_attribute(*id, "startswith");
    if (starts_with(id->s, "#")) out.push_back({id->s.substr(1), false});
    return out;
}

struct SpecSets {
    std::vector<std::string_view> value, subarray, subvalues;   ///< subresources_of's keywords
    std::vector<std::string_view> in_value, in_child;           ///< maybe_in_subresource's
};

const SpecSets& spec_sets(Draft d) {
    static const SpecSets kSets[6] = {
        {{},
         {"extends"},
         {"definitions", "patternProperties", "properties"},
         {"additionalItems", "additionalProperties"},
         {"extends", "definitions", "patternProperties", "properties"}},
        {{"not"},
         {"allOf", "anyOf", "oneOf"},
         {"definitions", "patternProperties", "properties"},
         {"additionalItems", "additionalProperties", "not"},
         {"allOf", "anyOf", "oneOf", "definitions", "patternProperties", "properties"}},
        {{"additionalItems", "additionalProperties", "contains", "not", "propertyNames"},
         {"allOf", "anyOf", "oneOf"},
         {"definitions", "patternProperties", "properties"},
         {"additionalItems", "additionalProperties", "contains", "not", "propertyNames"},
         {"allOf", "anyOf", "oneOf", "definitions", "patternProperties", "properties"}},
        {{"additionalItems", "additionalProperties", "contains", "else", "if", "not", "propertyNames", "then"},
         {"allOf", "anyOf", "oneOf"},
         {"definitions", "patternProperties", "properties"},
         {"additionalItems", "additionalProperties", "contains", "else", "if", "not", "propertyNames", "then"},
         {"allOf", "anyOf", "oneOf", "definitions", "patternProperties", "properties"}},
        {{"additionalItems", "additionalProperties", "contains", "contentSchema", "else", "if", "not", "propertyNames",
          "then", "unevaluatedItems", "unevaluatedProperties"},
         {"allOf", "anyOf", "oneOf"},
         {"$defs", "definitions", "dependentSchemas", "patternProperties", "properties"},
         {"additionalItems", "additionalProperties", "contains", "contentSchema", "else", "if", "not", "propertyNames",
          "then", "unevaluatedItems", "unevaluatedProperties"},
         {"allOf", "anyOf", "oneOf", "$defs", "definitions", "dependentSchemas", "patternProperties", "properties"}},
        {{"additionalProperties", "contains", "contentSchema", "else", "if", "items", "not", "propertyNames", "then",
          "unevaluatedItems", "unevaluatedProperties"},
         {"allOf", "anyOf", "oneOf", "prefixItems"},
         {"$defs", "definitions", "dependentSchemas", "patternProperties", "properties"},
         {"additionalProperties", "contains", "contentSchema", "else", "if", "items", "not", "propertyNames", "then",
          "unevaluatedItems", "unevaluatedProperties"},
         {"allOf", "anyOf", "oneOf", "prefixItems", "$defs", "definitions", "dependentSchemas", "patternProperties",
          "properties"}}};
    return kSets[(int) d];
}

bool listed(const std::vector<std::string_view>& keys, std::string_view key) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
}

/// the specification's subresources_of
std::vector<const Val*> subresources_of(const Val& c, Draft d) {
    std::vector<const Val*> out;
    if (c.k == K::Bool && d >= Draft::D6) return out;
    if (c.k != K::Dict) {
        if (d <= Draft::D4) contains_key(c, "items");   // `each in contents` raises for what is not iterable
        return out;
    }
    const SpecSets& s = spec_sets(d);
    for (const std::string_view key : s.value)
        if (const Val* v = c.get(key)) out.push_back(v);
    for (const std::string_view key : s.subarray)
        if (const Val* v = c.get(key)) {   // `yield from contents[each]`
            if (v->k == K::List) {
                for (const Val& e : v->list) out.push_back(&e);
            } else if (v->k == K::Dict || v->k == K::Str) {   // its keys or characters: strs, which the crawl asks for
                if (v->k == K::Dict ? !v->dict.empty() : !v->s.empty()) no_attribute(Val::str(""), "get");   // .get
            } else {
                raise("TypeError", std::string("'") + type_name(*v) + "' object is not iterable");
            }
        }
    for (const std::string_view key : s.subvalues) {
        if (const Val* v = c.get(key)) {
            if (v->k != K::Dict) no_attribute(*v, "values");
            for (const Member& m : v->dict) out.push_back(&m.val);
        }
    }
    if (d <= Draft::D2019) {   // the crazy items
        if (const Val* items = c.get("items"); items != nullptr && items->k != K::None) {
            if (items->k == K::List)
                for (const Val& e : items->list) out.push_back(&e);
            else out.push_back(items);
        }
    }
    if (d <= Draft::D7) {   // dependencies, when the first is a schema
        if (const Val* deps = c.get("dependencies"); deps != nullptr && deps->k != K::None) {
            if (deps->k != K::Dict) no_attribute(*deps, "values");
            if (!deps->dict.empty() && deps->dict[0].val.k == K::Dict)
                for (const Member& m : deps->dict) out.push_back(&m.val);
        }
    }
    if (d <= Draft::D4)
        for (const char* key : {"additionalItems", "additionalProperties"})
            if (const Val* v = c.get(key); v != nullptr && v->k == K::Dict) out.push_back(v);
    return out;
}

struct Resource {
    const Val* contents = nullptr;
    Draft spec = Draft::D2020;
};
struct Anchor {
    Resource res;
    bool dynamic = false;
};
using Resources = std::map<std::string, Resource>;
using Anchors = std::map<std::pair<std::string, std::string>, Anchor>;

/// Registry.crawl: each resource under its id, the anchors under their resource's
void crawl(std::vector<std::pair<std::string, Resource>>& todo, Resources& resources, Anchors& anchors) {
    while (!todo.empty()) {
        auto [uri, res] = todo.back();
        todo.pop_back();
        if (const std::optional<std::string> id = resource_id(*res.contents, res.spec)) {
            uri = url::urljoin(uri, *id);
            resources[uri] = res;
        }
        for (const auto& [name, dynamic] : anchors_in(*res.contents, res.spec))
            anchors[{uri, name}] = Anchor{res, dynamic};
        for (const Val* sub : subresources_of(*res.contents, res.spec))
            todo.push_back({uri, Resource{sub, spec_of(*sub, res.spec)}});
    }
}
}   // namespace

// ============================================================================================ jsonschema
namespace {
/// what jsonschema-specifications holds: the metaschemas and vocabularies, crawled, and the six validator classes
struct Meta {
    std::deque<Val> docs;
    Resources resources;
    Anchors anchors;
    Dialect dialects[6];
};
const Meta& meta();

/// a validator's registry: the metaschemas', and its schema's resources and anchors (crawled when first needed)
class Registry {
public:
    explicit Registry(const Meta& m) : m_(m) {}
    void add_root(const std::string& uri, Resource r) {
        own_[uri] = r;
        todo_.push_back({uri, r});
    }
    /// get_or_retrieve: nullptr for NoSuchResource
    const Resource* resource(const std::string& uri) {
        if (const Resource* r = find(uri)) return r;
        crawl_once();
        return find(uri);
    }
    /// anchor(): NoSuchAnchor or InvalidAnchor when there is none
    const Anchor& anchor(const std::string& uri, const std::string& name) {
        if (const Anchor* a = find_anchor(uri, name)) return *a;
        crawl_once();
        if (const Anchor* a = find_anchor(uri, name)) return *a;
        const Resource* r = find(uri);
        if (r == nullptr) raise("KeyError", py_repr_str(uri));
        if (const std::optional<std::string> canonical = resource_id(*r->contents, r->spec))
            if (const Anchor* a = find_anchor(*canonical, name)) return *a;
        if (name.find('/') != npos)
            raise("InvalidAnchor", "'#" + name +
                                       "' is not a valid anchor, neither as a plain name anchor nor as a "
                                       "JSON Pointer. You may have intended to use '#/" +
                                       name + "', as the slash is required *before each segment* of a JSON pointer.");
        raise("NoSuchAnchor", py_repr_str(name) + " does not exist within " + repr(*r->contents));
    }
    /// anchor() for DynamicAnchor.resolve, where NoSuchAnchor is no anchor
    const Anchor* try_anchor(const std::string& uri, const std::string& name) {
        try {
            return &anchor(uri, name);
        } catch (const PyError& e) {
            if (e.type == "NoSuchAnchor") return nullptr;
            throw;
        }
    }

private:
    const Resource* find(const std::string& uri) const {
        if (const auto it = own_.find(uri); it != own_.end()) return &it->second;
        const auto it = m_.resources.find(uri);
        return it == m_.resources.end() ? nullptr : &it->second;
    }
    const Anchor* find_anchor(const std::string& uri, const std::string& name) const {
        const std::pair<std::string, std::string> key{uri, name};
        if (const auto it = own_anchors_.find(key); it != own_anchors_.end()) return &it->second;
        const auto it = m_.anchors.find(key);
        return it == m_.anchors.end() ? nullptr : &it->second;
    }
    void crawl_once() { crawl(todo_, own_, own_anchors_); }

    const Meta& m_;
    Resources own_;
    Anchors own_anchors_;
    std::vector<std::pair<std::string, Resource>> todo_;
};

struct Scope {   ///< one base URI of the dynamic scope (Resolver._previous)
    const std::string* uri;
    const Scope* next;
};
struct Resolver {
    const std::string* base = nullptr;
    const Scope* prev = nullptr;
};
struct Resolved {
    const Val* contents = nullptr;
    Resolver resolver;
};

/// Python's recursion limit (1000 frames), less the server's frames below validated_json
constexpr int kMaxFrames = 981;
/// frames in all for one run (check_schema, an answer's iter_errors): Python's has no limit, and allOf / oneOf chains
/// whose two branches name the same next one double per level; a large schema's check takes a few million
constexpr uint64_t kMaxRunFrames = 5000000;
}   // namespace

/// one iter_errors: the registry, the instance path, the Python frames in use
struct Run {
    Run(Registry& r, Patterns& p) : reg(r), patterns(p) {}
    Registry& reg;
    Patterns& patterns;
    bool formats = false;   ///< check_schema's format checker
    int frames = 0;
    uint64_t frames_all = 0;         ///< the run's frames so far (kMaxRunFrames)
    uint64_t re_steps = 0;           ///< its searches' steps so far (kMaxSteps)
    std::vector<std::string> path;   ///< where in the instance
    std::deque<std::string> uris;
    std::deque<Scope> scopes;
    std::deque<Val> temps;   ///< characters of a str a pointer went into
    const std::string* intern(std::string s) {
        uris.push_back(std::move(s));
        return &uris.back();
    }
    int frames_left() const { return kMaxFrames - frames; }
};

namespace {
/// a Python frame (a generator of iter_errors, descend, a keyword, ...): RecursionError past the limit
struct PyFrame {
    explicit PyFrame(Run& run) : r(run) {
        if (++r.frames > kMaxFrames) {
            --r.frames;
            raise("RecursionError", "maximum recursion depth exceeded");
        }
        if (++r.frames_all > kMaxRunFrames) {   // a ValueError: the schema's 400, an answer's 502
            --r.frames;
            raise("ValueError", "the schema takes more than " + std::to_string(kMaxRunFrames) + " steps to check");
        }
    }
    ~PyFrame() { --r.frames; }
    PyFrame(const PyFrame&) = delete;
    PyFrame& operator=(const PyFrame&) = delete;
    Run& r;
};

/// Resolver._evolve: a new base, the old one entering the dynamic scope
Resolver evolve_base(Run& r, const Resolver& res, const std::string& base) {
    const Scope* prev = res.prev;
    if (!res.base->empty() && (prev == nullptr || base != *res.base)) {
        r.scopes.push_back({res.base, prev});
        prev = &r.scopes.back();
    }
    return Resolver{base == *res.base ? res.base : r.intern(base), prev};
}

/// Resolver.in_subresource: the subresource's id, if it has one, joined to the base
Resolver in_subresource(Run& r, const Resolver& res, const Val& contents, Draft spec, bool* changed = nullptr) {
    const std::optional<std::string> id = resource_id(contents, spec);
    if (changed != nullptr) *changed = id.has_value();
    if (!id) return res;
    return Resolver{r.intern(url::urljoin(*res.base, *id)), res.prev};
}

struct Segment {
    bool index = false;
    std::string key;
};

/// the specification's maybe_in_subresource: a pointer that went into a subschema enters its resource
Resolver maybe_in_subresource(Run& r, const std::vector<Segment>& segs, const Resolver& res, const Val& sub, Draft spec,
                              bool* changed) {
    *changed = false;
    const SpecSets& s = spec_sets(spec);
    size_t k = 0;
    while (k < segs.size()) {
        const Segment& g = segs[k++];
        if (spec != Draft::D2020 && !g.index && sub.k == K::Dict &&
            (g.key == "items" || (spec != Draft::D2019 && g.key == "dependencies")))
            return in_subresource(r, res, sub, spec, changed);
        if (!g.index && listed(s.in_value, g.key)) continue;
        if (g.index || !listed(s.in_child, g.key) || k >= segs.size()) return res;
        ++k;
    }
    return in_subresource(r, res, sub, spec, changed);
}

/// int(s) as Python parses a str: whitespace, a sign, Unicode digits, single underscores (nullopt: ValueError)
std::optional<int64_t> py_int(const std::string& s) {
    const std::u32string c = code_points(strip(s));
    size_t k = 0;
    bool neg = false;
    if (k < c.size() && (c[k] == '+' || c[k] == '-')) neg = c[k++] == '-';
    int64_t v = 0;
    bool digit_before = false;
    for (; k < c.size(); ++k) {
        if (c[k] == '_') {
            if (!digit_before) return std::nullopt;
            digit_before = false;
            continue;
        }
        const int d = py_decimal((uint32_t) c[k]);
        if (d < 0) return std::nullopt;
        v = v > (INT64_MAX - 9) / 10 ? INT64_MAX : v * 10 + d;
        digit_before = true;
    }
    if (!digit_before) return std::nullopt;
    return neg ? -v : v;
}

[[noreturn]] void nowhere(const std::string& ptr, const Resource& rs) {
    std::string msg = py_repr_str(ptr) + " does not exist within " + repr(*rs.contents);
    if (ptr == "/")
        msg += ". The pointer '/' is a valid JSON Pointer but it points to an empty string property ''. If you "
               "intended to point to the entire resource, you should use '#'.";
    raise("PointerToNowhere", std::move(msg));
}

/// Resource.pointer
Resolved pointer(Run& r, const Resource& rs, const std::string& ptr, Resolver res) {
    const Val* contents = rs.contents;
    std::vector<Segment> segs;
    for (const std::string& raw : split(url::unquote(ptr.substr(1)), "/")) {
        Segment seg;
        if (contents->k == K::List || contents->k == K::Str) {
            const std::optional<int64_t> idx = py_int(raw);
            if (!idx) raise("ValueError", "invalid literal for int() with base 10: " + py_repr_str(raw));
            const bool list = contents->k == K::List;
            const int64_t n = list ? (int64_t) contents->list.size() : (int64_t) utf8_len(contents->s);
            const int64_t k = *idx < 0 ? *idx + n : *idx;
            if (k < 0 || k >= n) nowhere(ptr, rs);
            if (list) {
                contents = &contents->list[(size_t) k];
            } else {
                r.temps.push_back(Val::str(utf8_of(std::u32string(1, code_points(contents->s)[(size_t) k]))));
                contents = &r.temps.back();
            }
            seg.index = true;
        } else {
            seg.key = replace_all(replace_all(raw, "~1", "/"), "~0", "~");
            if (contents->k != K::Dict)
                raise("TypeError", std::string("'") + type_name(*contents) + "' object is not subscriptable");
            const Val* v = contents->get(seg.key);
            if (v == nullptr) nowhere(ptr, rs);
            contents = v;
        }
        segs.push_back(std::move(seg));
        bool changed = false;
        res = maybe_in_subresource(r, segs, res, *contents, rs.spec, &changed);
        if (changed) segs.clear();
    }
    return Resolved{contents, res};
}

/// Resolver.lookup
Resolved lookup(Run& r, const Resolver& res, const std::string& ref) {
    std::string uri, fragment;
    if (starts_with(ref, "#")) {
        uri = *res.base;
        fragment = ref.substr(1);
    } else {
        std::tie(uri, fragment) = url::urldefrag(url::urljoin(*res.base, ref));
    }
    const Resource* rs = r.reg.resource(uri);
    if (rs == nullptr) raise("Unresolvable", ref);
    if (starts_with(fragment, "/")) return pointer(r, *rs, fragment, evolve_base(r, res, uri));
    if (!fragment.empty()) {
        const Anchor& a = r.reg.anchor(uri, fragment);
        const Resolver ev = evolve_base(r, res, uri);
        if (!a.dynamic) return Resolved{a.res.contents, ev};
        Resource last = a.res;   // DynamicAnchor.resolve: the outermost of its name in the dynamic scope
        for (const Scope* sc = ev.prev; sc != nullptr; sc = sc->next)
            if (const Anchor* b = r.reg.try_anchor(*sc->uri, fragment); b != nullptr && b->dynamic) last = b->res;
        return Resolved{last.contents, in_subresource(r, ev, *last.contents, last.spec)};
    }
    return Resolved{rs->contents, evolve_base(r, res, uri)};
}

/// a $ref's value
Resolved lookup(Run& r, const Resolver& res, const Val& ref) {
    if (ref.k != K::Str) no_attribute(ref, "startswith");
    return lookup(r, res, ref.s);
}

/// lookup_recursive_ref: "#", or the outermost of the scope's resources with $recursiveAnchor
Resolved recursive_ref(Run& r, const Resolver& res) {
    auto anchored = [](const Resolved& x) {
        const Val* a = x.contents->k == K::Dict ? x.contents->get("$recursiveAnchor") : nullptr;
        return a != nullptr && truthy(*a);
    };
    Resolved found = lookup(r, res, std::string("#"));
    if (anchored(found)) {
        for (const Scope* sc = res.prev; sc != nullptr; sc = sc->next) {
            Resolved next = lookup(r, res, *sc->uri);
            if (!anchored(next)) break;
            found = next;
        }
    }
    return found;
}
}   // namespace

// ---- iteration
/// a validator: its class and resolver
struct Ctx {
    const Dialect* d;
    Resolver res;
};

/// how errors are consumed: next(...) (the first) or list(...) (all of them)
struct Sink {
    bool all = false;
    bool messages = false;   ///< the first error's message and path are wanted
    size_t count = 0;
    std::string message;
    std::vector<std::string> path;
};

namespace {
/// an error yielded; false when the consumer stops
template <class F> bool emit(Run& r, Sink& s, F&& message) {
    if (s.count++ == 0 && s.messages) {
        s.message = message();
        s.path = r.path;
    }
    return s.all;
}

struct PathPush {
    PathPush(Run& run, const std::string* item) : r(run), on(item != nullptr) {
        if (on) r.path.push_back(*item);
    }
    ~PathPush() {
        if (on) r.path.pop_back();
    }
    PathPush(const PathPush&) = delete;
    PathPush& operator=(const PathPush&) = delete;
    Run& r;
    bool on;
};

/// _META_SCHEMAS.get($schema, default): the URI normalized as urlsplit(...).geturl() normalizes it
const Dialect* dialect_named(const Val& v, const Dialect* dflt) {
    if (v.k == K::List || v.k == K::Dict) raise("TypeError", std::string("unhashable type: '") + type_name(v) + "'");
    if (v.k != K::Str) {
        if (!truthy(v)) return dflt;
        no_attribute(v, "decode");
    }
    const std::string id = url::urlunsplit(url::urlsplit(v.s));
    for (const Dialect& d : meta().dialects)
        if (d.id == id) return &d;
    return dflt;
}

/// validator_for(schema, default)
const Dialect* dialect_for(const Val& schema, const Dialect* dflt) {
    switch (schema.k) {
        case K::Bool: return dflt;
        case K::Dict: {
            const Val* v = schema.get("$schema");
            return v != nullptr ? dialect_named(*v, dflt) : dflt;
        }
        case K::Str:
            if (schema.s.find("$schema") != npos) raise("TypeError", "string indices must be integers, not 'str'");
            return dflt;
        case K::List:
            for (const Val& e : schema.list)
                if (e.k == K::Str && e.s == "$schema")
                    raise("TypeError", "list indices must be integers or slices, not str");
            return dflt;
        default: raise("TypeError", std::string("argument of type '") + type_name(schema) + "' is not iterable");
    }
}

/// validator.evolve(schema=...): the class its $schema names, the keywords listed as __attrs_post_init__ lists them
Ctx evolve(const Ctx& c, const Val& schema, const Resolver* res = nullptr) {
    const Dialect* d = dialect_for(schema, c.d);
    if (schema.k != K::Dict && schema.k != K::Bool) no_attribute(schema, d->draft <= Draft::D7 ? "get" : "items");
    return Ctx{d, res != nullptr ? *res : c.res};
}

/// the keywords of a schema in order (applicable_validators of `applicable`'s class, VALIDATORS of c's)
bool keywords(Run& r, const Ctx& c, const Dialect& applicable, const Val& inst, const Val& schema, Sink& s) {
    if (applicable.draft <= Draft::D7) {   // ignore_ref_siblings
        if (const Val* ref = schema.get("$ref"); ref != nullptr && ref->k != K::None) {
            const auto it = c.d->keywords.find("$ref");
            if (it == c.d->keywords.end()) return true;
            const PyFrame f(r);
            return it->second(r, c, *ref, inst, schema, s);
        }
    }
    for (const Member& m : schema.dict) {
        const auto it = c.d->keywords.find(m.key);
        if (it == c.d->keywords.end()) continue;
        const PyFrame f(r);
        if (!it->second(r, c, m.val, inst, schema, s)) return false;
    }
    return true;
}

/// iter_errors
bool iter_errors(Run& r, const Ctx& c, const Val& inst, const Val& schema, Sink& s) {
    const PyFrame f(r);
    if (schema.k == K::Bool) return schema.b || emit(r, s, [&] { return "False schema does not allow " + repr(inst); });
    return keywords(r, c, *c.d, inst, schema, s);
}

/// descend: a subschema (its errors under `path`, but a False schema's), in its resource unless `res` is given
bool descend(Run& r, const Ctx& c, const Val& inst, const Val& schema, Sink& s, const std::string* path = nullptr,
             const Resolver* res = nullptr) {
    const PyFrame f(r);
    if (schema.k == K::Bool) return schema.b || emit(r, s, [&] { return "False schema does not allow " + repr(inst); });
    const Resolver sub = res != nullptr ? *res : in_subresource(r, c.res, schema, c.d->draft);
    const Ctx ev = evolve(c, schema, &sub);
    const PathPush p(r, path);
    return keywords(r, ev, *c.d, inst, schema, s);
}

/// iter_errors of an evolved validator: no error
bool valid_with(Run& r, const Ctx& ev, const Val& inst, const Val& schema) {
    const PyFrame f(r);
    Sink s;
    iter_errors(r, ev, inst, schema, s);
    return s.count == 0;
}

/// validator.evolve(schema=schema).is_valid(instance)
bool is_valid(Run& r, const Ctx& c, const Val& inst, const Val& schema) {
    return valid_with(r, evolve(c, schema), inst, schema);
}

/// next(validator.descend(instance, schema), None) is None
bool descend_valid(Run& r, const Ctx& c, const Val& inst, const Val& schema) {
    Sink s;
    descend(r, c, inst, schema, s);
    return s.count == 0;
}
}   // namespace

// ---- helpers of the keywords
namespace {
/// `for x in v`: a list's items, a dict's keys, a str's characters; fn returns false to stop
template <class F> bool each_item(const Val& v, F&& fn) {
    switch (v.k) {
        case K::List:
            for (const Val& e : v.list)
                if (!fn(e)) return false;
            return true;
        case K::Dict:
            for (const Member& m : v.dict) {
                const Val key = Val::str(m.key);
                if (!fn(key)) return false;
            }
            return true;
        case K::Str:
            for (const char32_t ch : code_points(v.s)) {
                const Val one = Val::str(utf8_of(std::u32string(1, ch)));
                if (!fn(one)) return false;
            }
            return true;
        default: raise("TypeError", std::string("'") + type_name(v) + "' object is not iterable");
    }
}

/// `needle in container`
bool py_in(const Val& needle, const Val& container) {
    switch (container.k) {
        case K::Dict:
            if (needle.k == K::List || needle.k == K::Dict)
                raise("TypeError", std::string("unhashable type: '") + type_name(needle) + "'");
            return needle.k == K::Str && container.has(needle.s);
        case K::List:
            return std::any_of(container.list.begin(), container.list.end(),
                               [&](const Val& e) { return py_eq(e, needle); });
        case K::Str:
            if (needle.k != K::Str)
                raise("TypeError",
                      std::string("'in <string>' requires string as left operand, not ") + type_name(needle));
            return container.s.find(needle.s) != npos;
        default: raise("TypeError", std::string("argument of type '") + type_name(container) + "' is not iterable");
    }
}

/// len(x)
int64_t py_len(const Val& v) {
    switch (v.k) {
        case K::Str: return (int64_t) utf8_len(v.s);
        case K::List: return (int64_t) v.list.size();
        case K::Dict: return (int64_t) v.dict.size();
        default: raise("TypeError", std::string("object of type '") + type_name(v) + "' has no len()");
    }
}

/// the type checker's is_type for the names jsonschema uses itself
bool is_kind(const Val& v, std::string_view type, Draft d) {
    if (type == "array") return v.k == K::List;
    if (type == "object") return v.k == K::Dict;
    if (type == "string") return v.k == K::Str;
    if (type == "boolean") return v.k == K::Bool;
    if (type == "null") return v.k == K::None;
    if (type == "number") return v.number();
    if (type == "integer")
        return v.k == K::Int || v.k == K::Big ||
               (d >= Draft::D6 && v.k == K::Float && std::isfinite(v.f) && v.f == std::trunc(v.f));
    return false;
}

/// pprint.pformat(x, width=72, sort_dicts=False), for what fits on its line; longer values as their repr
std::string pformat(const Val& v) { return repr(v); }

/// validator.is_type(instance, type) for a schema's type name: UnknownType when the checker has no such type
bool type_is(const Ctx& c, const Val& inst, const Val& type, const Val& schema) {
    if (type.k == K::List || type.k == K::Dict)
        raise("TypeError", std::string("unhashable type: '") + type_name(type) + "'");
    static constexpr std::string_view kTypes[] = {"array", "boolean", "integer", "null", "number", "object", "string"};
    if (type.k == K::Str) {
        if (type.s == "any" && c.d->draft == Draft::D3) return true;
        if (std::find(std::begin(kTypes), std::end(kTypes), type.s) != std::end(kTypes))
            return is_kind(inst, type.s, c.d->draft);
    }
    raise("UnknownType", "Unknown type " + repr(type) + " for validator with schema:\n    " + pformat(schema) +
                             "\n\nWhile checking instance:\n    " + pformat(inst));
}

/// re.search(pattern, string)
bool re_search(Run& r, const std::string& pattern, std::string_view subject) {
    return re::search(r.patterns.get(pattern), subject, r.re_steps);
}

bool re_search(Run& r, const Val& pattern, std::string_view subject) {
    if (pattern.k != K::Str) raise("TypeError", "first argument must be string or compiled pattern");
    return re_search(r, pattern.s, subject);
}

std::string index_str(size_t k) { return std::to_string(k); }

std::string items_repr(const std::vector<Val>& items, size_t from) {
    std::string out = "[";
    for (size_t k = from; k < items.size(); ++k) {
        if (k > from) out += ", ";
        out += repr(items[k]);
    }
    return out + "]";
}
}   // namespace

// ---- the keywords (jsonschema/_keywords.py and _legacy_keywords.py)
namespace {
#define KEYWORD(name)                                                                                                  \
    bool name([[maybe_unused]] Run& r, [[maybe_unused]] const Ctx& c, [[maybe_unused]] const Val& v,                   \
              [[maybe_unused]] const Val& inst, [[maybe_unused]] const Val& schema, [[maybe_unused]] Sink& s)

/// _validate_reference: unresolvable references wrapped as jsonschema wraps them
bool validate_reference(Run& r, const Ctx& c, const Val& ref, const Val& inst, Sink& s) {
    Resolved res;
    try {
        res = lookup(r, c.res, ref);
    } catch (const PyError& e) {
        if (unresolvable(e.type)) raise("WrappedReferencingError", e.type + ": " + e.msg);
        throw;
    }
    return descend(r, c, inst, *res.contents, s, nullptr, &res.resolver);
}

KEYWORD(kw_ref) { return validate_reference(r, c, v, inst, s); }

KEYWORD(kw_recursive_ref) {
    const Resolved res = recursive_ref(r, c.res);
    return descend(r, c, inst, *res.contents, s, nullptr, &res.resolver);
}

KEYWORD(kw_additional_items) {
    if (inst.k != K::List) return true;
    const Val* items = schema.get("items");
    if (items == nullptr || items->k == K::Dict) return true;
    const int64_t len = py_len(*items);
    if (v.k == K::Dict) {
        for (int64_t k = len; k < (int64_t) inst.list.size(); ++k) {
            const std::string p = index_str((size_t) k);
            if (!descend(r, c, inst.list[(size_t) k], v, s, &p)) return false;
        }
        return true;
    }
    if (truthy(v) || (int64_t) inst.list.size() <= len) return true;
    return emit(r, s, [&] {
        std::vector<std::string> reprs;
        for (size_t k = (size_t) len; k < inst.list.size(); ++k) reprs.push_back(repr(inst.list[k]));
        return "Additional items are not allowed (" + extras_msg(reprs) + " unexpected)";
    });
}

KEYWORD(kw_additional_properties) {
    if (inst.k != K::Dict) return true;
    const Val* props = schema.get("properties");
    const Val* pp = schema.get("patternProperties");
    std::vector<std::string> pats;
    if (pp != nullptr)
        each_item(*pp, [&](const Val& p) {
            if (p.k != K::Str)
                raise("TypeError", "sequence item " + std::to_string(pats.size()) + ": expected str instance, " +
                                       type_name(p) + " found");
            pats.push_back(p.s);
            return true;
        });
    const std::string patterns = joined(pats, "|");
    std::vector<const Member*> extras;
    for (const Member& m : inst.dict) {
        if (props != nullptr && py_in(Val::str(m.key), *props)) continue;
        if (!patterns.empty() && re_search(r, patterns, m.key)) continue;
        extras.push_back(&m);
    }
    if (v.k == K::Dict) {   // Python takes them in set order (by hash); here in the instance's
        for (const Member* m : extras)
            if (!descend(r, c, m->val, v, s, &m->key)) return false;
        return true;
    }
    if (truthy(v) || extras.empty()) return true;
    return emit(r, s, [&] {
        std::vector<std::string> keys;
        for (const Member* m : extras) keys.push_back(m->key);
        std::sort(keys.begin(), keys.end());
        std::vector<std::string> reprs;
        for (const std::string& k : keys) reprs.push_back(py_repr_str(k));
        if (pp != nullptr) {
            std::sort(pats.begin(), pats.end());
            std::vector<std::string> preprs;
            for (const std::string& p : pats) preprs.push_back(py_repr_str(p));
            return joined(reprs) + (extras.size() == 1 ? " does" : " do") +
                   " not match any of the regexes: " + joined(preprs);
        }
        return "Additional properties are not allowed (" + extras_msg(reprs) + " unexpected)";
    });
}

KEYWORD(kw_items) {
    if (inst.k != K::List) return true;
    const Val* pi = schema.get("prefixItems");
    const int64_t prefix = pi != nullptr ? py_len(*pi) : 0, total = (int64_t) inst.list.size(), extra = total - prefix;
    if (extra <= 0) return true;
    if (v.k == K::Bool && !v.b) {
        return emit(r, s, [&] {
            const std::string rest =
                extra != 1 ? items_repr(inst.list, (size_t) prefix) : repr(inst.list[(size_t) prefix]);
            return "Expected at most " + std::to_string(prefix) + (prefix != 1 ? " items" : " item") + " but found " +
                   std::to_string(extra) + " extra: " + rest;
        });
    }
    for (int64_t k = prefix; k < total; ++k) {
        const std::string p = index_str((size_t) k);
        if (!descend(r, c, inst.list[(size_t) k], v, s, &p)) return false;
    }
    return true;
}

KEYWORD(kw_const) {
    if (js_equal(inst, v, r.frames_left())) return true;
    return emit(r, s, [&] { return repr(v) + " was expected"; });
}

KEYWORD(kw_contains) {
    if (inst.k != K::List) return true;
    const Val* minc = schema.get("minContains");
    const Val* maxc = schema.get("maxContains");
    const Val min_contains = minc != nullptr ? *minc : Val::integer(1);
    const Val max_contains = maxc != nullptr ? *maxc : Val::integer((int64_t) inst.list.size());
    const Ctx cv = evolve(c, v);
    int64_t matches = 0;
    for (const Val& each : inst.list) {
        if (!valid_with(r, cv, each, v)) continue;
        if (order(Val::integer(++matches), max_contains, ">") > 0)
            return emit(r, s, [&] {
                return "Too many items match the given schema (expected at most " + py_str(max_contains) + ")";
            });
    }
    if (order(Val::integer(matches), min_contains, "<") >= 0) return true;
    if (matches == 0)
        return emit(r, s, [&] { return repr(inst) + " does not contain items matching the given schema"; });
    return emit(r, s, [&] {
        return "Too few items match the given schema (expected at least " + py_str(min_contains) + " but only " +
               std::to_string(matches) + " matched)";
    });
}

KEYWORD(kw_exclusive_minimum) {
    if (!inst.number() || order(inst, v, "<=") > 0) return true;
    return emit(r, s, [&] { return repr(inst) + " is less than or equal to the minimum of " + repr(v); });
}

KEYWORD(kw_exclusive_maximum) {
    if (!inst.number() || order(inst, v, ">=") < 0) return true;
    return emit(r, s, [&] { return repr(inst) + " is greater than or equal to the maximum of " + repr(v); });
}

KEYWORD(kw_minimum) {
    if (!inst.number() || order(inst, v, "<") >= 0) return true;
    return emit(r, s, [&] { return repr(inst) + " is less than the minimum of " + repr(v); });
}

KEYWORD(kw_maximum) {
    if (!inst.number() || order(inst, v, ">") <= 0) return true;
    return emit(r, s, [&] { return repr(inst) + " is greater than the maximum of " + repr(v); });
}

KEYWORD(kw_multiple_of) {
    if (!inst.number()) return true;
    bool failed = false;
    if (v.k == K::Float) {
        if (v.f == 0) raise("ZeroDivisionError", "float division by zero");
        const double q = to_float(inst) / v.f;
        failed = std::isfinite(q) ? q != std::trunc(q) : !fraction_multiple(inst, v.f);
    } else if (numeric(v)) {
        failed = !remainder_zero(inst, v);
    } else {
        raise("TypeError",
              std::string("unsupported operand type(s) for %: '") + type_name(inst) + "' and '" + type_name(v) + "'");
    }
    if (!failed) return true;
    return emit(r, s, [&] { return repr(inst) + " is not a multiple of " + py_str(v); });
}

KEYWORD(kw_min_items) {
    if (inst.k != K::List || order(Val::integer((int64_t) inst.list.size()), v, "<") >= 0) return true;
    return emit(r, s,
                [&] { return repr(inst) + (py_eq(v, Val::integer(1)) ? " should be non-empty" : " is too short"); });
}

KEYWORD(kw_max_items) {
    if (inst.k != K::List || order(Val::integer((int64_t) inst.list.size()), v, ">") <= 0) return true;
    return emit(r, s,
                [&] { return repr(inst) + (py_eq(v, Val::integer(0)) ? " is expected to be empty" : " is too long"); });
}

KEYWORD(kw_unique_items) {
    if (!truthy(v) || inst.k != K::List || uniq(inst.list, r.frames_left())) return true;
    return emit(r, s, [&] { return repr(inst) + " has non-unique elements"; });
}

KEYWORD(kw_pattern) {
    if (inst.k != K::Str || re_search(r, v, inst.s)) return true;
    return emit(r, s, [&] { return repr(inst) + " does not match " + repr(v); });
}

/// check_schema's format checker: of the formats the metaschemas use, "regex" is the one with a checker (uri and
/// uri-reference need packages jsonschema does not install)
KEYWORD(kw_format) {
    if (!r.formats) return true;
    if (v.k == K::List || v.k == K::Dict) raise("TypeError", std::string("unhashable type: '") + type_name(v) + "'");
    if (v.k != K::Str || v.s != "regex" || inst.k != K::Str) return true;
    try {
        r.patterns.get(inst.s);
        return true;
    } catch (const PyError& e) {
        if (e.type != "re.error") throw;
    }
    return emit(r, s, [&] { return repr(inst) + " is not a " + repr(v); });
}

KEYWORD(kw_min_length) {
    if (inst.k != K::Str || order(Val::integer((int64_t) utf8_len(inst.s)), v, "<") >= 0) return true;
    return emit(r, s,
                [&] { return repr(inst) + (py_eq(v, Val::integer(1)) ? " should be non-empty" : " is too short"); });
}

KEYWORD(kw_max_length) {
    if (inst.k != K::Str || order(Val::integer((int64_t) utf8_len(inst.s)), v, ">") <= 0) return true;
    return emit(r, s,
                [&] { return repr(inst) + (py_eq(v, Val::integer(0)) ? " is expected to be empty" : " is too long"); });
}

/// the dependency of a present property: each name in it must be present too
bool required_names(Run& r, const Val& names, const std::string& property, const Val& inst, Sink& s) {
    return each_item(names, [&](const Val& each) {
        if (py_in(each, inst)) return true;
        return emit(r, s, [&] { return repr(each) + " is a dependency of " + py_repr_str(property); });
    });
}

KEYWORD(kw_dependent_required) {
    if (inst.k != K::Dict) return true;
    if (v.k != K::Dict) no_attribute(v, "items");
    for (const Member& m : v.dict)
        if (inst.has(m.key) && !required_names(r, m.val, m.key, inst, s)) return false;
    return true;
}

KEYWORD(kw_dependent_schemas) {
    if (inst.k != K::Dict) return true;
    if (v.k != K::Dict) no_attribute(v, "items");
    for (const Member& m : v.dict)
        if (inst.has(m.key) && !descend(r, c, inst, m.val, s)) return false;
    return true;
}

KEYWORD(kw_enum) {
    bool found = false;
    each_item(v, [&](const Val& e) {
        found = js_equal(e, inst, r.frames_left());
        return !found;
    });
    if (found) return true;
    return emit(r, s, [&] { return repr(inst) + " is not one of " + repr(v); });
}

KEYWORD(kw_type) {
    std::vector<std::string> names;
    bool ok = false;
    auto check = [&](const Val& t) {
        ok = type_is(c, inst, t, schema);
        return !ok;
    };
    if (v.k == K::Str) check(v);
    else each_item(v, check);
    if (ok) return true;
    return emit(r, s, [&] {
        std::vector<std::string> reprs;
        if (v.k == K::Str) reprs.push_back(repr(v));
        else
            each_item(v, [&](const Val& t) {
                reprs.push_back(repr(t));
                return true;
            });
        return repr(inst) + " is not of type " + joined(reprs);
    });
}

KEYWORD(kw_properties) {
    if (inst.k != K::Dict) return true;
    if (v.k != K::Dict) no_attribute(v, "items");
    for (const Member& m : v.dict)
        if (const Val* x = inst.get(m.key); x != nullptr && !descend(r, c, *x, m.val, s, &m.key)) return false;
    return true;
}

KEYWORD(kw_required) {
    if (inst.k != K::Dict) return true;
    return each_item(v, [&](const Val& p) {
        if (py_in(p, inst)) return true;
        return emit(r, s, [&] { return repr(p) + " is a required property"; });
    });
}

KEYWORD(kw_min_properties) {
    if (inst.k != K::Dict || order(Val::integer((int64_t) inst.dict.size()), v, "<") >= 0) return true;
    return emit(r, s, [&] {
        return repr(inst) + (py_eq(v, Val::integer(1)) ? " should be non-empty" : " does not have enough properties");
    });
}

KEYWORD(kw_max_properties) {
    if (inst.k != K::Dict || order(Val::integer((int64_t) inst.dict.size()), v, ">") <= 0) return true;
    return emit(r, s, [&] {
        return repr(inst) + (py_eq(v, Val::integer(0)) ? " is expected to be empty" : " has too many properties");
    });
}

KEYWORD(kw_all_of) {
    return each_item(v, [&](const Val& sub) { return descend(r, c, inst, sub, s); });
}

KEYWORD(kw_any_of) {
    bool valid = false;
    each_item(v, [&](const Val& sub) {
        Sink all;
        all.all = true;
        descend(r, c, inst, sub, all);
        valid = all.count == 0;
        return !valid;
    });
    if (valid) return true;
    return emit(r, s, [&] { return repr(inst) + " is not valid under any of the given schemas"; });
}

KEYWORD(kw_one_of) {
    std::deque<Val> copies;
    std::vector<const Val*> subs;
    if (v.k == K::List) {
        for (const Val& e : v.list) subs.push_back(&e);
    } else {
        each_item(v, [&](const Val& e) {
            copies.push_back(e);
            subs.push_back(&copies.back());
            return true;
        });
    }
    size_t first = npos;
    for (size_t k = 0; k < subs.size() && first == npos; ++k) {
        Sink all;
        all.all = true;
        descend(r, c, inst, *subs[k], all);
        if (all.count == 0) first = k;
    }
    if (first == npos) return emit(r, s, [&] { return repr(inst) + " is not valid under any of the given schemas"; });
    std::vector<size_t> more;
    for (size_t k = first + 1; k < subs.size(); ++k)
        if (is_valid(r, c, inst, *subs[k])) more.push_back(k);
    if (more.empty()) return true;
    more.push_back(first);
    return emit(r, s, [&] {
        std::vector<std::string> reprs;
        for (const size_t k : more) reprs.push_back(repr(*subs[k]));
        return repr(inst) + " is valid under each of " + joined(reprs);
    });
}

KEYWORD(kw_not) {
    if (!is_valid(r, c, inst, v)) return true;
    return emit(r, s, [&] { return repr(inst) + " should not be valid under " + repr(v); });
}

KEYWORD(kw_if) {
    if (is_valid(r, c, inst, v)) {
        const Val* then = schema.get("then");
        return then == nullptr || descend(r, c, inst, *then, s);
    }
    const Val* other = schema.get("else");
    return other == nullptr || descend(r, c, inst, *other, s);
}

/// zip(enumerate(instance), subschemas): iter() of both at once (a TypeError for an int, a bool or None, items or
/// not), then each item against its subschema until the shorter ends; a dict gives its keys, a str its characters
bool zip_items(Run& r, const Ctx& c, const Val& inst, const Val& subs, Sink& s) {
    size_t k = 0;
    bool ended = false;   // the items ran out: zip's end, not an error
    const bool ok = each_item(subs, [&](const Val& sub) {
        if (k >= inst.list.size()) {
            ended = true;
            return false;
        }
        const std::string p = index_str(k);
        return descend(r, c, inst.list[k++], sub, s, &p);
    });
    return ok || ended;
}

KEYWORD(kw_prefix_items) {
    if (inst.k != K::List) return true;
    return zip_items(r, c, inst, v, s);
}

KEYWORD(kw_pattern_properties) {
    if (inst.k != K::Dict) return true;
    if (v.k != K::Dict) no_attribute(v, "items");
    for (const Member& pm : v.dict)
        for (const Member& m : inst.dict)
            if (re_search(r, pm.key, m.key) && !descend(r, c, m.val, pm.val, s, &m.key)) return false;
    return true;
}

KEYWORD(kw_property_names) {
    if (inst.k != K::Dict) return true;
    for (const Member& m : inst.dict) {
        const Val key = Val::str(m.key);
        if (!descend(r, c, key, v, s)) return false;
    }
    return true;
}

KEYWORD(kw_dependencies_d3) {
    if (inst.k != K::Dict) return true;
    if (v.k != K::Dict) no_attribute(v, "items");
    for (const Member& m : v.dict) {
        if (!inst.has(m.key)) continue;
        const Val& dep = m.val;
        if (dep.k == K::Dict) {
            if (!descend(r, c, inst, dep, s)) return false;
        } else if (dep.k == K::Str) {
            if (!inst.has(dep.s) &&
                !emit(r, s, [&] { return repr(dep) + " is a dependency of " + py_repr_str(m.key); }))
                return false;
        } else if (!required_names(r, dep, m.key, inst, s)) {
            return false;
        }
    }
    return true;
}

KEYWORD(kw_dependencies_d4) {
    if (inst.k != K::Dict) return true;
    if (v.k != K::Dict) no_attribute(v, "items");
    for (const Member& m : v.dict) {
        if (!inst.has(m.key)) continue;
        if (m.val.k == K::List ? !required_names(r, m.val, m.key, inst, s) : !descend(r, c, inst, m.val, s))
            return false;
    }
    return true;
}

KEYWORD(kw_disallow_d3) {
    auto check = [&](const Val& d) {
        Val types;
        types.k = K::List;
        types.list.push_back(d);
        Val sch;
        sch.k = K::Dict;
        sch.dict.push_back({"type", std::move(types)});
        if (!is_valid(r, c, inst, sch)) return true;
        return emit(r, s, [&] { return repr(d) + " is disallowed for " + repr(inst); });
    };
    if (v.k == K::Str) return check(v);
    return each_item(v, check);
}

KEYWORD(kw_extends_d3) {
    if (v.k == K::Dict) return descend(r, c, inst, v, s);
    return each_item(v, [&](const Val& sub) { return descend(r, c, inst, sub, s); });
}

KEYWORD(kw_items_d3) {
    if (inst.k != K::List) return true;
    if (v.k != K::Dict) return zip_items(r, c, inst, v, s);
    for (size_t k = 0; k < inst.list.size(); ++k) {
        const std::string p = index_str(k);
        if (!descend(r, c, inst.list[k], v, s, &p)) return false;
    }
    return true;
}

KEYWORD(kw_items_d6) {
    if (inst.k != K::List) return true;
    for (size_t k = 0; k < inst.list.size(); ++k) {
        const Val* sub = v.k != K::List ? &v : k < v.list.size() ? &v.list[k] : nullptr;
        if (sub == nullptr) break;
        const std::string p = index_str(k);
        if (!descend(r, c, inst.list[k], *sub, s, &p)) return false;
    }
    return true;
}

/// minimum / maximum of drafts 3 and 4, with their boolean exclusiveMinimum / exclusiveMaximum
bool bound_d34(Run& r, const Val& v, const Val& inst, const Val& schema, Sink& s, bool lower) {
    if (!inst.number()) return true;
    const Val* ex = schema.get(lower ? "exclusiveMinimum" : "exclusiveMaximum");
    const bool exclusive = ex != nullptr && truthy(*ex);
    const int cmp = order(inst, v, lower ? (exclusive ? "<=" : "<") : (exclusive ? ">=" : ">"));
    const bool failed = lower ? (exclusive ? cmp <= 0 : cmp < 0) : (exclusive ? cmp >= 0 : cmp > 0);
    if (!failed) return true;
    return emit(r, s, [&] {
        return repr(inst) + " is " + (lower ? "less than" : "greater than") + (exclusive ? " or equal to" : "") +
               " the " + (lower ? "minimum" : "maximum") + " of " + repr(v);
    });
}

KEYWORD(kw_minimum_d34) { return bound_d34(r, v, inst, schema, s, true); }
KEYWORD(kw_maximum_d34) { return bound_d34(r, v, inst, schema, s, false); }

KEYWORD(kw_properties_d3) {
    if (inst.k != K::Dict) return true;
    if (v.k != K::Dict) no_attribute(v, "items");
    for (const Member& m : v.dict) {
        if (const Val* x = inst.get(m.key)) {
            if (!descend(r, c, *x, m.val, s, &m.key)) return false;
            continue;
        }
        if (m.val.k != K::Dict) no_attribute(m.val, "get");
        const Val* req = m.val.get("required");
        if (req != nullptr && truthy(*req)) {
            const PathPush p(r, &m.key);
            if (!emit(r, s, [&] { return py_repr_str(m.key) + " is a required property"; })) return false;
        }
    }
    return true;
}

KEYWORD(kw_type_d3) {
    std::deque<Val> keys;   // a dict's keys or a str's characters, as Python iterates them
    std::vector<const Val*> types;
    if (v.k == K::Str) {
        types.push_back(&v);
    } else if (v.k == K::List) {
        for (const Val& t : v.list) types.push_back(&t);
    } else {
        each_item(v, [&](const Val& t) {
            keys.push_back(t);
            types.push_back(&keys.back());
            return true;
        });
    }
    for (const Val* t : types) {
        if (t->k == K::Dict) {
            Sink all;
            all.all = true;
            descend(r, c, inst, *t, all);
            if (all.count == 0) return true;
        } else if (type_is(c, inst, *t, schema)) {
            return true;
        }
    }
    return emit(r, s, [&] {
        std::vector<std::string> reprs;
        for (const Val* t : types) {
            const Val* name = t->k == K::Dict ? t->get("name") : nullptr;
            reprs.push_back(repr(name != nullptr ? *name : *t));
        }
        return repr(inst) + " is not of type " + joined(reprs);
    });
}

KEYWORD(kw_contains_d6) {
    if (inst.k != K::List) return true;
    for (const Val& e : inst.list)
        if (is_valid(r, c, e, v)) return true;
    return emit(r, s, [&] { return "None of " + repr(inst) + " are valid under the given schema"; });
}
}   // namespace

// ---- unevaluatedItems / unevaluatedProperties
namespace {
/// the reference's resolution with its schema's class (find_evaluated_*'s, which do not wrap Unresolvable)
std::pair<Ctx, const Val*> resolved_ctx(const Ctx& c, const Resolved& res) {
    return {evolve(c, *res.contents, &res.resolver), res.contents};
}

/// find_evaluated_item_indexes_by_schema (2020-12, or 2019-09's in _legacy_keywords)
void evaluated_items(Run& r, const Ctx& c, const Val& inst, const Val& schema, std::vector<char>& out, bool d2019) {
    const PyFrame f(r);
    if (schema.k == K::Bool) return;
    auto all = [&] { std::fill(out.begin(), out.end(), (char) 1); };
    auto mark = [&](int64_t n) {
        for (int64_t k = 0; k < n && k < (int64_t) out.size(); ++k) out[(size_t) k] = 1;
    };
    if (!d2019 && schema.has("items")) return all();
    if (const Val* ref = schema.get("$ref"); ref != nullptr && ref->k != K::None) {
        const auto [ev, contents] = resolved_ctx(c, lookup(r, c.res, *ref));
        evaluated_items(r, ev, inst, *contents, out, d2019);
    }
    if (d2019) {
        if (schema.has("$recursiveRef")) {
            const auto [ev, contents] = resolved_ctx(c, recursive_ref(r, c.res));
            evaluated_items(r, ev, inst, *contents, out, d2019);
        }
        if (const Val* items = schema.get("items")) {
            if (schema.has("additionalItems") || items->k == K::Dict) return all();
            mark(py_len(*items));
        }
    } else {
        if (const Val* dyn = schema.get("$dynamicRef"); dyn != nullptr && dyn->k != K::None) {
            const auto [ev, contents] = resolved_ctx(c, lookup(r, c.res, *dyn));
            evaluated_items(r, ev, inst, *contents, out, d2019);
        }
        if (const Val* pi = schema.get("prefixItems")) mark(py_len(*pi));
    }
    if (const Val* iff = schema.get("if")) {
        if (is_valid(r, c, inst, *iff)) {
            evaluated_items(r, c, inst, *iff, out, d2019);
            if (const Val* then = schema.get("then")) evaluated_items(r, c, inst, *then, out, d2019);
        } else if (const Val* other = schema.get("else")) {
            evaluated_items(r, c, inst, *other, out, d2019);
        }
    }
    for (const char* kw : {"contains", "unevaluatedItems"})
        if (const Val* sub = schema.get(kw))
            for (size_t k = 0; k < inst.list.size(); ++k)
                if (is_valid(r, c, inst.list[k], *sub)) out[k] = 1;
    for (const char* kw : {"allOf", "oneOf", "anyOf"})
        if (const Val* subs = schema.get(kw))
            each_item(*subs, [&](const Val& sub) {
                if (descend_valid(r, c, inst, sub)) evaluated_items(r, c, inst, sub, out, d2019);
                return true;
            });
}

/// find_evaluated_property_keys_by_schema (2020-12, or 2019-09's), as marks on the instance's members
void evaluated_keys(Run& r, const Ctx& c, const Val& inst, const Val& schema, std::vector<char>& out, bool d2019) {
    const PyFrame f(r);
    if (schema.k == K::Bool) return;
    auto mark_key = [&](std::string_view key) {
        for (size_t k = 0; k < inst.dict.size(); ++k)
            if (inst.dict[k].key == key) out[k] = 1;
    };
    if (const Val* ref = schema.get("$ref"); ref != nullptr && ref->k != K::None) {
        const auto [ev, contents] = resolved_ctx(c, lookup(r, c.res, *ref));
        evaluated_keys(r, ev, inst, *contents, out, d2019);
    }
    if (d2019) {
        if (schema.has("$recursiveRef")) {
            const auto [ev, contents] = resolved_ctx(c, recursive_ref(r, c.res));
            evaluated_keys(r, ev, inst, *contents, out, d2019);
        }
        for (const char* kw : {"properties", "additionalProperties", "unevaluatedProperties"}) {
            const Val* value = schema.get(kw);
            if (value == nullptr) continue;
            if (value->k == K::Bool && value->b) std::fill(out.begin(), out.end(), (char) 1);
            else if (value->k == K::Dict)   // the subschema's keywords, as Python's loop takes them
                for (const Member& m : value->dict) mark_key(m.key);
        }
    } else {
        if (const Val* dyn = schema.get("$dynamicRef"); dyn != nullptr && dyn->k != K::None) {
            const auto [ev, contents] = resolved_ctx(c, lookup(r, c.res, *dyn));
            evaluated_keys(r, ev, inst, *contents, out, d2019);
        }
        if (const Val* props = schema.get("properties"); props != nullptr && props->k == K::Dict)
            for (const Member& m : props->dict) mark_key(m.key);
        for (const char* kw : {"additionalProperties", "unevaluatedProperties"}) {
            const Val* sub = schema.get(kw);
            if (sub == nullptr || sub->k == K::None) continue;
            for (size_t k = 0; k < inst.dict.size(); ++k)
                if (descend_valid(r, c, inst.dict[k].val, *sub)) out[k] = 1;
        }
    }
    if (const Val* pp = schema.get("patternProperties"))
        for (size_t k = 0; k < inst.dict.size(); ++k)
            each_item(*pp, [&](const Val& pattern) {
                if (re_search(r, pattern, inst.dict[k].key)) out[k] = 1;
                return true;
            });
    if (const Val* deps = schema.get("dependentSchemas")) {
        if (deps->k != K::Dict) no_attribute(*deps, "items");
        for (const Member& m : deps->dict)
            if (inst.has(m.key)) evaluated_keys(r, c, inst, m.val, out, d2019);
    }
    for (const char* kw : {"allOf", "oneOf", "anyOf"})
        if (const Val* subs = schema.get(kw))
            each_item(*subs, [&](const Val& sub) {
                if (descend_valid(r, c, inst, sub)) evaluated_keys(r, c, inst, sub, out, d2019);
                return true;
            });
    if (const Val* iff = schema.get("if")) {
        if (is_valid(r, c, inst, *iff)) {
            evaluated_keys(r, c, inst, *iff, out, d2019);
            if (const Val* then = schema.get("then")) evaluated_keys(r, c, inst, *then, out, d2019);
        } else if (const Val* other = schema.get("else")) {
            evaluated_keys(r, c, inst, *other, out, d2019);
        }
    }
}

bool unevaluated_items(Run& r, const Ctx& c, const Val& inst, const Val& schema, Sink& s, bool d2019) {
    if (inst.k != K::List) return true;
    std::vector<char> ev(inst.list.size(), 0);
    evaluated_items(r, c, inst, schema, ev, d2019);
    if (std::all_of(ev.begin(), ev.end(), [](char e) { return e != 0; })) return true;
    return emit(r, s, [&] {
        std::vector<std::string> reprs;
        for (size_t k = 0; k < inst.list.size(); ++k)
            if (!ev[k]) reprs.push_back(repr(inst.list[k]));
        return "Unevaluated items are not allowed (" + extras_msg(reprs) + " unexpected)";
    });
}

bool unevaluated_properties(Run& r, const Ctx& c, const Val& v, const Val& inst, const Val& schema, Sink& s,
                            bool d2019) {
    if (inst.k != K::Dict) return true;
    std::vector<char> ev(inst.dict.size(), 0);
    evaluated_keys(r, c, inst, schema, ev, d2019);
    std::vector<std::string> keys;   // a key for each of its errors
    for (size_t k = 0; k < inst.dict.size(); ++k) {
        if (ev[k]) continue;
        Sink all;
        all.all = true;
        descend(r, c, inst.dict[k].val, v, all, &inst.dict[k].key);
        keys.insert(keys.end(), all.count, inst.dict[k].key);
    }
    if (keys.empty()) return true;
    return emit(r, s, [&] {
        const bool none_allowed = v.k == K::Bool && !v.b;
        if (none_allowed) std::sort(keys.begin(), keys.end());
        std::vector<std::string> reprs;
        for (const std::string& k : keys) reprs.push_back(py_repr_str(k));
        return none_allowed ? "Unevaluated properties are not allowed (" + extras_msg(reprs) + " unexpected)"
                            : "Unevaluated properties are not valid under the given schema (" + extras_msg(reprs) +
                                  " unevaluated and invalid)";
    });
}

KEYWORD(kw_unevaluated_items) { return unevaluated_items(r, c, inst, schema, s, false); }
KEYWORD(kw_unevaluated_items_2019) { return unevaluated_items(r, c, inst, schema, s, true); }
KEYWORD(kw_unevaluated_properties) { return unevaluated_properties(r, c, v, inst, schema, s, false); }
KEYWORD(kw_unevaluated_properties_2019) { return unevaluated_properties(r, c, v, inst, schema, s, true); }

#undef KEYWORD
}   // namespace

// ---- the validator classes and the metaschemas
namespace {
Meta make_meta() {
    Meta m;
    using Map = std::map<std::string, Keyword, std::less<>>;
    const Map common = {{"$ref", kw_ref},
                        {"additionalProperties", kw_additional_properties},
                        {"enum", kw_enum},
                        {"format", kw_format},
                        {"maxItems", kw_max_items},
                        {"maxLength", kw_max_length},
                        {"minItems", kw_min_items},
                        {"minLength", kw_min_length},
                        {"pattern", kw_pattern},
                        {"patternProperties", kw_pattern_properties},
                        {"uniqueItems", kw_unique_items}};
    auto with = [&](Map extra) {
        Map out = common;
        for (auto& [k, fn] : extra) out[k] = fn;
        return out;
    };
    const Map d4 = with({{"additionalItems", kw_additional_items},
                         {"allOf", kw_all_of},
                         {"anyOf", kw_any_of},
                         {"dependencies", kw_dependencies_d4},
                         {"items", kw_items_d3},
                         {"maxProperties", kw_max_properties},
                         {"maximum", kw_maximum_d34},
                         {"minProperties", kw_min_properties},
                         {"minimum", kw_minimum_d34},
                         {"multipleOf", kw_multiple_of},
                         {"not", kw_not},
                         {"oneOf", kw_one_of},
                         {"properties", kw_properties},
                         {"required", kw_required},
                         {"type", kw_type}});
    Map d6 = d4;
    for (const auto& [k, fn] : Map{{"const", kw_const},
                                   {"contains", kw_contains_d6},
                                   {"exclusiveMaximum", kw_exclusive_maximum},
                                   {"exclusiveMinimum", kw_exclusive_minimum},
                                   {"items", kw_items_d6},
                                   {"maximum", kw_maximum},
                                   {"minimum", kw_minimum},
                                   {"propertyNames", kw_property_names}})
        d6[k] = fn;
    Map d7 = d6;
    d7["if"] = kw_if;
    Map d2019 = d7;
    d2019.erase("dependencies");
    for (const auto& [k, fn] : Map{{"$recursiveRef", kw_recursive_ref},
                                   {"contains", kw_contains},
                                   {"dependentRequired", kw_dependent_required},
                                   {"dependentSchemas", kw_dependent_schemas},
                                   {"unevaluatedItems", kw_unevaluated_items_2019},
                                   {"unevaluatedProperties", kw_unevaluated_properties_2019}})
        d2019[k] = fn;
    Map d2020 = d2019;
    for (const char* k : {"$recursiveRef", "additionalItems"}) d2020.erase(k);
    for (const auto& [k, fn] : Map{{"$dynamicRef", kw_ref},
                                   {"items", kw_items},
                                   {"prefixItems", kw_prefix_items},
                                   {"unevaluatedItems", kw_unevaluated_items},
                                   {"unevaluatedProperties", kw_unevaluated_properties}})
        d2020[k] = fn;
    const Map d3 = with({{"additionalItems", kw_additional_items},
                         {"dependencies", kw_dependencies_d3},
                         {"disallow", kw_disallow_d3},
                         {"divisibleBy", kw_multiple_of},
                         {"extends", kw_extends_d3},
                         {"items", kw_items_d3},
                         {"maximum", kw_maximum_d34},
                         {"minimum", kw_minimum_d34},
                         {"properties", kw_properties_d3},
                         {"type", kw_type_d3}});
    const Map* tables[6] = {&d3, &d4, &d6, &d7, &d2019, &d2020};
    for (int d = 0; d < 6; ++d) {
        m.dialects[d].draft = (Draft) d;
        m.dialects[d].id = std::string(kSpecIds[d]);
        m.dialects[d].keywords = *tables[d];
    }
    std::vector<std::pair<std::string, Resource>> todo;
    for (const char* doc : kMetaDocs) {
        const Val& v = m.docs.emplace_back(Decoder(doc).decode());
        const Draft spec = spec_of(v, Draft::D2020);
        const std::string id = resource_id(v, spec).value_or("");
        m.resources[id] = Resource{&v, spec};
        todo.push_back({id, Resource{&v, spec}});
    }
    crawl(todo, m.resources, m.anchors);
    for (Dialect& d : m.dialects) d.meta = m.resources.at(d.id).contents;
    return m;
}

const Meta& meta() {
    static const Meta m = make_meta();
    return m;
}
}   // namespace

const Dialect* validator_for(const Val& schema, Draft dflt) {
    return dialect_for(schema, &meta().dialects[(int) dflt]);
}

std::optional<std::string> check_schema(const Val& schema, const Dialect& d, Patterns& patterns) {
    Registry reg(meta());
    Run run(reg, patterns);
    run.formats = true;
    const Dialect* md = dialect_for(*d.meta, &d);
    const Ctx c{md, Resolver{run.intern(resource_id(*d.meta, md->draft).value_or("")), nullptr}};
    Sink s;
    s.messages = true;
    iter_errors(run, c, schema, *d.meta, s);
    if (s.count == 0) return std::nullopt;
    return s.message;
}

std::optional<std::pair<std::string, std::string>>
first_error(const Val& schema, const Dialect& d, const std::string& root, const Patterns& compiled, const Val& value) {
    Registry reg(meta());
    reg.add_root(root, Resource{&schema, d.draft});
    Patterns patterns = compiled;
    Run run(reg, patterns);
    const Ctx c{&d, Resolver{run.intern(root), nullptr}};
    Sink s;
    s.messages = true;
    iter_errors(run, c, value, schema, s);
    if (s.count == 0) return std::nullopt;
    return std::make_pair("/" + joined(s.path, "/"), s.message);
}

}   // namespace lamina::py
