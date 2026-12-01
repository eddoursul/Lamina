// src/server/structured.cpp - JSON response formats at the HTTP boundary: prompt once, validate before delivery
// (a port of upstream's serve/structured.py).
//
// The engine has no grammar decoder: failed generations are errors, never silently retried or returned as successful
// structured output. json_object answers must be one JSON object. json_schema answers are checked as the Python server
// checks them with the jsonschema package (4.23+) and its referencing library: the validator class the schema's
// $schema names (Draft 2020-12 without one), the schema first checked against that draft's metaschema (its `regex`
// formats asserted), local references only, `format` not asserted in answers, and the first error iter_errors yields
// reported with jsonschema's message and path. What that takes from Python is ported too, a layer of its own
// (lamina::py): py_value (the decoded values, repr(), the numbers' comparisons, list.sort's for uniqueItems), py_json
// (json.loads with its errors, ints of any size and lone surrogates; json.dumps), py_re (the `re` module: pattern,
// patternProperties), py_url (the parts of urllib.parse that references use) and jsonschema (with referencing and the
// recursion limit).
//
// The stack: request threads have 1 MB. What Python's recursion limit stops stops here too, counted the same way
// (Python's frames), and that takes 420 KB at most; passes over JSON nest without recursion; a pattern may nest 100
// groups (Python about 490), and patterns are compiled before validation starts. Too deep a schema or pattern is a
// 400, too deep an answer a 502, with Python's "maximum recursion depth exceeded".
//
// Where Python would run on for hours, budgets stop the work: the schema's object walk (1,000,000 calls), a
// validation's frames (5,000,000), its pattern searches (100,000,000 steps, 256 MiB of backtracking state): a 400 for
// the schema, a 502 for an answer. One CPython quirk is not reproduced: a search whose pattern starts with a character
// set under flags of its own, as (?a)(?u:\d), is prefiltered with the pattern's global flags
// (sre_compile._compile_info's charset prefix), so there "١" finds no match, here it matches as the pattern says.
//
// The tables Python's data gives (str.isdecimal(), sre's upper case, re/_casefix.py, str.isidentifier(), the
// metaschemas) are files the modules include (py_value_tables.inc, py_re_tables.inc, jsonschema_tables.inc), written
// by tools/structured_tables.py from Python 3.12 and jsonschema-specifications 2025.9.1.
#include "structured.hpp"

#include "frontend.hpp"   // RequestError
#include "jsonschema.hpp"
#include "py_json.hpp"
#include "py_value.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lamina {

using namespace py;

namespace {
/// the JSON object taken out of a code fence or the prose around it (#762)
std::string extract_json(std::string_view text) {
    std::string_view s = strip(text);
    if (s.empty()) return "";
    if (starts_with(s, "```")) {
        const size_t first = s.find('\n');
        if (first != npos) {
            const size_t end = s.find("```", first + 1);
            if (end != npos) s = strip(s.substr(first + 1, end - first - 1));
        }
    }
    const size_t start = s.find('{');
    if (start == npos) return std::string(s);
    int depth = 0;
    bool in_str = false, esc = false;
    for (size_t i = start; i < s.size(); ++i) {
        const char ch = s[i];
        if (in_str) {
            if (esc) esc = false;
            else if (ch == '\\') esc = true;
            else if (ch == '"') in_str = false;
        } else if (ch == '"') {
            in_str = true;
        } else if (ch == '{') {
            ++depth;
        } else if (ch == '}') {
            --depth;
            if (depth == 0) return std::string(s.substr(start, i + 1 - start));
        }
    }
    return std::string(s.substr(start));
}

/// Python's recursion limit, less the server's frames below prepare_format
constexpr int kMaxSchemaFrames = 980;

/// a schema nested too deep for Python's recursion limit: refused (Python fails with RecursionError)
[[noreturn]] void too_deep() { throw RequestError("maximum recursion depth exceeded"); }

/// the local reference's target as _only_objects follows it (no percent-decoding), or nullptr
const json* ref_target(const json& root, std::string_view ref) {
    const json* target = &root;
    const std::vector<std::string> parts = split(ref.substr(1), "/");
    for (size_t k = 1; k < parts.size(); ++k) {
        if (!target->is_object()) return nullptr;
        const auto it = target->find(replace_all(replace_all(parts[k], "~1", "/"), "~0", "~"));
        if (it == target->end()) return nullptr;
        target = &*it;
    }
    return target;
}

/// _only_objects' calls in all: Python's walks a union's branches again wherever a $ref chain reaches it, 2^n for n
/// levels of unions that name the same next one (days at 40), so past this a schema is refused instead
constexpr int64_t kMaxObjectVisits = 1000000;

/// _only_objects: every value the schema accepts is a JSON object. `frames`: Python's in use (a call each, and for a
/// union the generator of all() / any() too); `visits`: the calls so far
bool only_objects(const json& node, const json& root, std::vector<std::string>& refs, int frames, int64_t& visits) {
    if (frames > kMaxSchemaFrames) too_deep();
    if (++visits > kMaxObjectVisits)
        throw RequestError("response_format schema is too complex to check: its unions are walked more than " +
                           std::to_string(kMaxObjectVisits) + " times");
    if (!node.is_object()) return false;
    if (jget(node, "type") == "object") return true;
    if (const json& ref = jget(node, "$ref"); ref.is_string()) {
        const std::string& r = ref.get_ref<const std::string&>();
        if (starts_with(r, "#") && std::find(refs.begin(), refs.end(), r) == refs.end()) {
            const json* target = ref_target(root, r);
            if (target == nullptr) return false;
            refs.push_back(r);
            const bool ok = only_objects(*target, root, refs, frames + 1, visits);
            refs.pop_back();
            return ok;
        }
    }
    for (const char* key : {"anyOf", "oneOf"}) {
        const json& branches = jget(node, key);
        if (!branches.is_array() || branches.empty()) continue;
        bool all = true;
        for (const json& b : branches) {
            if (!only_objects(b, root, refs, frames + 2, visits)) {
                all = false;
                break;
            }
        }
        if (all) return true;
    }
    const json& all = jget(node, "allOf");
    if (!all.is_array()) return false;
    for (const json& b : all)
        if (only_objects(b, root, refs, frames + 2, visits)) return true;
    return false;
}

/// check_refs: local references only, in Python's order (a frame for each value it visits)
void check_refs(const json& root) {
    struct Open {
        const json* node;
        json::const_iterator it;
    };
    std::vector<Open> st;
    auto call = [&st](const json& n) {
        if ((int) st.size() + 1 > kMaxSchemaFrames) too_deep();
        if (n.is_structured()) st.push_back({&n, n.begin()});
    };
    call(root);
    while (!st.empty()) {
        Open& o = st.back();
        if (o.it == o.node->end()) {
            st.pop_back();
            continue;
        }
        const auto it = o.it++;
        if (o.node->is_object() && (it.key() == "$ref" || it.key() == "$dynamicRef") && it.value().is_string() &&
            !starts_with(it.value().get_ref<const std::string&>(), "#"))
            throw RequestError("response_format supports only local schema references (#...)");
        call(it.value());
    }
}

/// json.dumps(allow_nan=False)'s error for the schema's first non-finite float
void finite_floats(const json& root) {
    std::vector<std::pair<const json*, json::const_iterator>> st;
    auto visit = [&st](const json& v) {
        if (v.is_number_float() && !std::isfinite(v.get<double>()))
            throw RequestError("Out of range float values are not JSON compliant: " + py_repr(v.get<double>()));
        if (v.is_structured()) st.push_back({&v, v.begin()});
    };
    visit(root);
    while (!st.empty()) {
        auto& top = st.back();
        if (top.second == top.first->end()) {
            st.pop_back();
            continue;
        }
        const json& v = top.second.value();
        ++top.second;
        visit(v);
    }
}

const char* json_type_name(const json& v) {
    switch (v.type()) {
        case json::value_t::null: return "NoneType";
        case json::value_t::boolean: return "bool";
        case json::value_t::number_integer:
        case json::value_t::number_unsigned: return "int";
        case json::value_t::number_float: return "float";
        case json::value_t::string: return "str";
        case json::value_t::array: return "list";
        default: return "dict";
    }
}
}   // namespace

/// how answers are checked
class Validator {
public:
    bool object_only = true;            ///< json_object: one JSON object
    Val schema;                         ///< json_schema: the schema as Python decoded the request
    const Dialect* dialect = nullptr;   ///< validator_for(schema)
    std::string root;                   ///< the schema's id ("" without one)
    Patterns patterns;                  ///< the schema's patterns, compiled
};

namespace {
/// next(validator.iter_errors(value), None): (its path, its message)
std::optional<std::pair<std::string, std::string>> answer_error(const Validator& v, const Val& value) {
    if (v.object_only) {
        if (value.k == K::Dict) return std::nullopt;
        return std::make_pair(std::string("/"), std::string("the answer is not a JSON object"));
    }
    return first_error(v.schema, *v.dialect, v.root, v.patterns, value);
}

/// the schema at `at` in the request's text as json.loads read it there (its ints past 64 bits whole, which nlohmann
/// makes doubles); nullopt when the text holds no object there
std::optional<Val> schema_in_text(std::string_view text, const std::vector<std::string>& at) {
    if (text.empty() || at.empty()) return std::nullopt;
    Val root;
    try {
        root = Decoder(text, true).decode();
    } catch (const PyError&) {
        return std::nullopt;
    }
    const Val* v = &root;
    for (const std::string& key : at) {
        v = v->k == K::Dict ? v->get(key) : nullptr;
        if (v == nullptr) return std::nullopt;
    }
    if (v->k != K::Dict) return std::nullopt;
    return *v;
}

/// a float in nlohmann's `root` that may have been an int past 64 bits (integral, 2^63 or more)
bool maybe_big(const json& root) {
    std::vector<const json*> todo{&root};
    while (!todo.empty()) {
        const json* v = todo.back();
        todo.pop_back();
        if (v->is_number_float() && std::fabs(v->get<double>()) >= kTwoPow63 &&
            std::trunc(v->get<double>()) == v->get<double>())
            return true;
        if (v->is_structured())
            for (const json& e : *v) todo.push_back(&e);
    }
    return false;
}

/// a Python int past 64 bits anywhere in `root`
bool has_big(const Val& root) {
    std::vector<const Val*> todo{&root};
    while (!todo.empty()) {
        const Val* v = todo.back();
        todo.pop_back();
        if (v->k == K::Big) return true;
        for (const Val& e : v->list) todo.push_back(&e);
        for (const Member& m : v->dict) todo.push_back(&m.val);
    }
    return false;
}
}   // namespace

std::pair<json, std::shared_ptr<const Validator>> prepare_format(const json& response_format, const json& messages,
                                                                 bool with_tools, std::string_view request,
                                                                 const std::vector<std::string>& schema_at) {
    if (response_format.is_null()) return {messages, nullptr};
    if (!response_format.is_object()) throw RequestError("response_format must be an object");
    const json& kind = jget(response_format, "type");
    if (kind == "text") return {messages, nullptr};
    auto validator = std::make_shared<Validator>();
    static const json object_schema = json{{"type", "object"}};
    const json* chosen = &object_schema;   // the request's own (a copy of deep JSON would recurse)
    if (kind == "json_object") {
    } else if (kind == "json_schema") {
        const json& spec = jget(response_format, "json_schema");
        if (!spec.is_object() || !jget(spec, "schema").is_object())
            throw RequestError("response_format.json_schema needs a schema object");
        const json& name = jget(spec, "name");
        if (!name.is_string() || name.get_ref<const std::string&>().empty())
            throw RequestError("response_format.json_schema needs a name");
        if (spec.contains("strict") && !jget(spec, "strict").is_boolean())
            throw RequestError("response_format.json_schema.strict must be boolean");
        chosen = &jget(spec, "schema");
        std::vector<std::string> refs;
        int64_t visits = 0;
        if (!only_objects(*chosen, *chosen, refs, 1, visits))
            throw RequestError("response_format schema must accept only JSON objects at its root "
                               "(type object, or anyOf/oneOf of object schemas)");
        validator->object_only = false;
    } else {
        throw RequestError("response_format.type must be text, json_object or json_schema");
    }
    const json& schema = *chosen;
    check_refs(schema);
    std::optional<Val> exact;   // the request's own numbers
    if (!validator->object_only) {
        try {
            if (maybe_big(schema)) exact = schema_in_text(request, schema_at);
            validator->schema = exact ? *exact : from_json(schema);
            validator->dialect = validator_for(validator->schema, Draft::D2020);
            validator->patterns.add_from(validator->schema);
            if (const std::optional<std::string> error =
                    check_schema(validator->schema, *validator->dialect, validator->patterns))
                throw RequestError("invalid response_format schema: " + *error);
            validator->root = resource_id(validator->schema, validator->dialect->draft).value_or("");
        } catch (const PyError& e) {   // a ValueError is a 400, and so is a schema too deep; the others are 500s
            if (e.type == "ValueError" || e.type == "RecursionError") throw RequestError(e.msg);
            throw std::runtime_error(e.msg);
        }
    }
    finite_floats(schema);
    std::string directive = "OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. "
                            "No Markdown, headings, code fences, commentary, or text outside the JSON. "
                            "Use every required field, correct types, and only allowed fields. "
                            "Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n" +
                            (exact && has_big(*exact) ? dumps(*exact) : py_dumps(schema, false, true));
    if (with_tools)   // /v1/responses (#782): the schema is for the final answer; a turn that calls a tool is not one
        directive += "\nThis applies only to your final answer. To use a tool, call it as usual; the JSON object is "
                     "what you write once you are done with the tools.";
    json out = json::array();
    if (messages.is_array())
        for (const auto& m : messages) out.push_back(m);
    if (!out.empty() && jget(out[0], "role") == "system") {
        json& first = out[0];
        const json content = jget(first, "content");
        if (content.is_array() && !content.empty()) {
            json parts = content;
            parts.push_back(json{{"type", "text"}, {"text", directive}});
            first["content"] = std::move(parts);
        } else {
            std::string text;
            if (truthy(content)) {
                if (!content.is_string())
                    throw std::runtime_error(std::string("unsupported operand type(s) for +: '") +
                                             json_type_name(content) + "' and 'str'");
                text = content.get<std::string>();
            }
            first["content"] = text + "\n\n" + directive;
        }
    } else {
        out.insert(out.begin(), json{{"role", "system"}, {"content", directive}});
    }
    return {out, validator};
}

std::string validated_json(const std::string& text, const Validator* validator, const std::string& finish) {
    if (finish != "stop")
        throw StructuredOutputError("structured output was incomplete (finish_reason=" + finish +
                                    "); increase the output budget");
    Val value;
    std::string canonical;
    try {
        value = Decoder(extract_json(sanitized(text))).decode();
        canonical = dumps(value);
    } catch (const PyError& e) {
        throw StructuredOutputError("model did not return valid JSON: " + e.msg);
    }
    std::optional<std::pair<std::string, std::string>> error;
    try {
        if (validator == nullptr) raise("AttributeError", "'NoneType' object has no attribute 'iter_errors'");
        error = answer_error(*validator, value);
    } catch (const PyError& e) {
        throw StructuredOutputError("could not validate structured output: " + e.msg);
    }
    if (error)
        throw StructuredOutputError("model output failed the JSON Schema at " + error->first + ": " + error->second);
    return canonical;
}

}   // namespace lamina
