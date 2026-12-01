// src/server/jsonschema.hpp - Python's jsonschema (4.23+) and its referencing library: the validator classes of
// drafts 3 to 2020-12 with their metaschemas (jsonschema-specifications 2025.9.1), check_schema, and an instance's
// first error with jsonschema's message and path; local references only, `format` asserted by check_schema alone.
#pragma once

#include "py_re.hpp"
#include "py_value.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lamina::py {

// ============================================================================================ referencing
enum class Draft : uint8_t { D3, D4, D6, D7, D2019, D2020 };

/// Resource.id()
std::optional<std::string> resource_id(const Val& c, Draft d);

// ============================================================================================ jsonschema
struct Run;
struct Ctx;
struct Sink;
using Keyword = bool (*)(Run&, const Ctx&, const Val& value, const Val& inst, const Val& schema, Sink&);

/// a jsonschema validator class: its draft, metaschema and keywords
struct Dialect {
    Draft draft = Draft::D2020;
    std::string id;                                         ///< the metaschema's URI, as validator_for normalizes it
    std::map<std::string, Keyword, std::less<>> keywords;   ///< VALIDATORS
    const Val* meta = nullptr;                              ///< META_SCHEMA
};

/// compiled patterns, and the errors of those that do not compile (raised where Python would compile them)
struct Patterns {
    std::unordered_map<std::string, std::shared_ptr<const re::Prog>> progs;
    std::unordered_map<std::string, PyError> errors;

    const re::Prog& get(const std::string& pattern) {
        if (const auto it = progs.find(pattern); it != progs.end()) return *it->second;
        if (const auto it = errors.find(pattern); it != errors.end()) throw it->second;
        try {
            return *progs.emplace(pattern, re::compile(pattern)).first->second;
        } catch (const PyError& e) {
            errors.emplace(pattern, e);
            throw;
        }
    }
    /// every pattern a schema holds (pattern, patternProperties' keys and their "|" join), compiled now, near the
    /// bottom of the stack: deep in validation the stack is the validator's
    void add_from(const Val& root) {
        std::vector<const Val*> todo{&root};
        auto add = [this](const std::string& p) {
            try {
                get(p);
            } catch (const PyError&) {}
        };
        while (!todo.empty()) {
            const Val* v = todo.back();
            todo.pop_back();
            if (v->k == K::List)
                for (const Val& e : v->list) todo.push_back(&e);
            if (v->k != K::Dict) continue;
            if (const Val* p = v->get("pattern"); p != nullptr && p->k == K::Str) add(p->s);
            if (const Val* pp = v->get("patternProperties"); pp != nullptr && pp->k == K::Dict && !pp->dict.empty()) {
                std::vector<std::string> keys;
                for (const Member& m : pp->dict) {
                    add(m.key);
                    keys.push_back(m.key);
                }
                add(joined(keys, "|"));
            }
            for (const Member& m : v->dict) todo.push_back(&m.val);
        }
    }
};

// ---- the validator classes and the metaschemas
/// validator_for(schema, default): the class the schema's $schema names, else the default draft's
const Dialect* validator_for(const Val& schema, Draft dflt);

/// Validator.check_schema: the first error of the schema under its draft's metaschema
std::optional<std::string> check_schema(const Val& schema, const Dialect& d, Patterns& patterns);

/// next(cls(schema, registry=...).iter_errors(value), None) for the class `d`, the schema's id `root` ("" without one)
/// and its compiled patterns: (its path, its message)
std::optional<std::pair<std::string, std::string>>
first_error(const Val& schema, const Dialect& d, const std::string& root, const Patterns& compiled, const Val& value);

}   // namespace lamina::py
