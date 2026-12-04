// src/server/check.cpp - lamina-check: the server's text layer on JSON-lines cases, for comparisons with the Python
// implementation it ports.
//
//   lamina-check tokenize GGUF CASES   {"text", "parse_special", "plain": [[a, b], ...] (bytes)} -> {"ids"}
//   lamina-check decode GGUF CASES     {"ids"} -> {"text"}
//   lamina-check convert CASES         {"api": "openai"|"anthropic", "req", "think_unasked", "env_to_user",
//                                      "late_system"} -> {"messages", "tools", "kwargs", "req"} or {"error"}
//   lamina-check render GGUF CASES     {"messages", "tools", "kwargs", "add_generation_prompt"} -> {"prompt"} or
//                                      {"error"}
//   lamina-check mark GGUF CASES       {"messages", "tools", "kwargs"} -> the server's prompt path: {"prompt"
//                                      (unmarked), "spans", "ids"}
//   lamina-check parse CASES           {"thinking", "tools", "stream_tools", "recover", "blocks", "compact", "deltas",
//                                      "reason"} -> {"events" (a call's events with its "call": calls numbered as
//                                      they appear), "rescued", "refused"}; "blocks": the deltas in the block form's
//                                      control characters; "compact": Qwen's compact flavor (Qwen4's)
//   lamina-check caps GGUF             the template's capabilities
//
// The Python-compatible layer the response formats are checked with (errors as {"error": the Python exception's
// class, "message": its str()}):
//   lamina-check format CASES          {"rf", "messages", "with_tools", "request", "schema_at"} -> prepare_format's
//                                      {"messages", "validator": "none"|"object"|"schema"}; with "text" (and
//                                      "finish", "stop" without it) validated_json's {"ok": the answer}
//   lamina-check jsonschema CASES      {"schema", "instances": [...] (JSON texts, read as json.loads reads them),
//                                      "dialect": 3|4|6|7|2019|2020 (validator_for's default; 2020 without it)} ->
//                                      check_schema's {"check": its error} or each instance's first error,
//                                      {"results": [{"valid": true} | {"error": its path, "message"} | {"raised",
//                                      "message"}]}
//   lamina-check re CASES              {"pattern", "subject"} -> {"match"} (without "subject": {"compiled"})
//   lamina-check loads CASES           {"text"} -> json.loads': {"repr", "dumps"}
//   lamina-check expect FILE           each line's "case" through its "mode" against its "want" ("dialects": the
//                                      jsonschema case once for each); the cases that differ, exit 1 when any does
#include "frontend.hpp"
#include "jsonschema.hpp"
#include "py_json.hpp"
#include "py_re.hpp"
#include "py_value.hpp"
#include "structured.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lamina;

namespace {

int usage() {
    std::fprintf(stderr,
                 "usage: lamina-check tokenize|decode|render|mark GGUF CASES | convert|parse|format|jsonschema|re|"
                 "loads CASES | expect FILE | caps GGUF\n");
    return 2;
}

template <class F> int each_case(const char* path, F&& f) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        json c, out;
        if (!py_loads(line, c)) {
            out = {{"error", "bad case"}};
        } else {
            try {
                out = f(c);
            } catch (const std::exception& e) {
                out = {{"error", e.what()}};
            }
        }
        std::cout << py_dumps(out, false, true) << "\n";
    }
    return 0;
}

json events_json(const std::vector<Event>& evs) {
    json out = json::array();
    std::vector<std::string> ids;   // the calls by their ids, as they appear (a streamed call's events share one)
    for (const Event& e : evs) {
        json j = {{"kind", event_kind_name(e.kind)}, {"text", e.text}};
        if (e.call != nullptr) {
            j["name"] = e.call->name;
            if (e.kind == EventKind::kToolCall) j["arguments"] = e.call->arguments;
            const auto at = std::find(ids.begin(), ids.end(), e.call->id);
            j["call"] = at - ids.begin();
            if (at == ids.end()) ids.push_back(e.call->id);
        }
        out.push_back(j);
    }
    return out;
}

json py_error(const py::PyError& e) { return {{"error", e.type}, {"message", e.msg}}; }

std::vector<std::string> strings_of(const json& j) {
    std::vector<std::string> out;
    if (j.is_array())
        for (const json& e : j) out.push_back(e.get<std::string>());
    return out;
}

/// prepare_format, then validated_json when the case has an answer
json format_case(const json& c) {
    std::shared_ptr<const Validator> validator;
    json out;
    try {
        auto [messages, v] = prepare_format(jget(c, "rf"), jget(c, "messages"), truthy(jget(c, "with_tools")),
                                            jstr(c, "request"), strings_of(jget(c, "schema_at")));
        validator = v;   // json_object's checks one object, json_schema's its schema (prepare_format's rule)
        const char* kind = !v ? "none" : jget(jget(c, "rf"), "type") == "json_object" ? "object" : "schema";
        out = {{"messages", messages}, {"validator", kind}};
    } catch (const RequestError& e) {
        return {{"error", "RequestError"}, {"message", e.what()}};
    } catch (const std::runtime_error& e) {
        return {{"error", "RuntimeError"}, {"message", e.what()}};
    }
    if (!c.contains("text")) return out;
    try {
        return {{"ok", validated_json(jstr(c, "text"), validator.get(), jstr(c, "finish", "stop"))}};
    } catch (const StructuredOutputError& e) {
        return {{"error", "StructuredOutputError"}, {"message", e.what()}};
    }
}

/// validator_for(schema, the dialect's class), check_schema, then each instance's first error
json jsonschema_case(const json& c) {
    static const std::pair<int, py::Draft> kDialects[] = {{3, py::Draft::D3},       {4, py::Draft::D4},
                                                          {6, py::Draft::D6},       {7, py::Draft::D7},
                                                          {2019, py::Draft::D2019}, {2020, py::Draft::D2020}};
    py::Draft dflt = py::Draft::D2020;
    if (const json& d = jget(c, "dialect"); !d.is_null()) {
        const auto it = std::find_if(std::begin(kDialects), std::end(kDialects),
                                     [&](const auto& k) { return d.is_number_integer() && d.get<int>() == k.first; });
        if (it == std::end(kDialects)) throw std::invalid_argument("dialect: 3, 4, 6, 7, 2019 or 2020");
        dflt = it->second;
    }
    py::Val schema;
    const py::Dialect* dialect = nullptr;
    py::Patterns patterns;
    std::string root;
    try {
        schema = py::Decoder(jstr(c, "schema")).decode();
        dialect = py::validator_for(schema, dflt);
        patterns.add_from(schema);
        if (const std::optional<std::string> error = py::check_schema(schema, *dialect, patterns))
            return {{"check", *error}};
        root = py::resource_id(schema, dialect->draft).value_or("");
    } catch (const py::PyError& e) {
        return {{"raised_check", e.type}, {"message", e.msg}};
    }
    json results = json::array();
    for (const json& text : jget(c, "instances")) {
        try {
            const py::Val inst = py::Decoder(text.get<std::string>()).decode();
            const auto error = py::first_error(schema, *dialect, root, patterns, inst);
            if (!error) results.push_back({{"valid", true}});
            else results.push_back({{"error", error->first}, {"message", error->second}});
        } catch (const py::PyError& e) {
            results.push_back({{"raised", e.type}, {"message", e.msg}});
        }
    }
    return {{"results", results}};
}

json re_case(const json& c) {
    try {
        const auto prog = py::re::compile(jstr(c, "pattern"));
        if (!jget(c, "subject").is_string()) return {{"compiled", true}};
        uint64_t steps = 0;
        return {{"match", py::re::search(*prog, jstr(c, "subject"), steps)}};
    } catch (const py::PyError& e) {
        return py_error(e);
    }
}

json loads_case(const json& c) {
    try {
        const py::Val v = py::Decoder(jstr(c, "text")).decode();
        return {{"repr", py::repr(v)}, {"dumps", py::dumps(v)}};
    } catch (const py::PyError& e) {
        return py_error(e);
    }
}

bool py_mode(const std::string& mode) {
    return mode == "format" || mode == "jsonschema" || mode == "re" || mode == "loads";
}

/// a case of the Python-compatible layer's modes
json py_case(const std::string& mode, const json& c) {
    if (mode == "format") return format_case(c);
    if (mode == "jsonschema") return jsonschema_case(c);
    if (mode == "re") return re_case(c);
    if (mode == "loads") return loads_case(c);
    throw std::invalid_argument("no such mode: " + mode);
}

/// a and b equal, an object's keys in any order
bool same(const json& a, const json& b) {
    if (a.is_object() && b.is_object()) {
        if (a.size() != b.size()) return false;
        for (const auto& [key, v] : a.items()) {
            const auto it = b.find(key);
            if (it == b.end() || !same(v, *it)) return false;
        }
        return true;
    }
    if (a.is_array() && b.is_array()) {
        if (a.size() != b.size()) return false;
        for (size_t k = 0; k < a.size(); ++k)
            if (!same(a[k], b[k])) return false;
        return true;
    }
    return a == b;
}

/// each line's case through its mode against its want (a line without a case, as a file's notes, is skipped): the
/// cases that differ, the first 20 in full; 1 when any does
int expect(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    std::string line;
    size_t n = 0, cases = 0, differ = 0;
    while (std::getline(in, line)) {
        ++n;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        json l;
        if (line.empty()) continue;
        if (!py_loads(line, l)) {
            std::fprintf(stderr, "%s:%zu: not JSON\n", path, n);
            return 1;
        }
        if (!l.contains("case")) continue;
        json c = l["case"];
        const json& dialects = jget(l, "dialects");
        for (size_t k = 0; k < (dialects.is_array() ? dialects.size() : 1); ++k) {
            if (dialects.is_array()) c["dialect"] = dialects[k];
            json got;
            try {
                got = py_case(jstr(l, "mode"), c);
            } catch (const std::exception& e) {
                got = {{"error", e.what()}};
            }
            ++cases;
            if (same(got, l["want"]) || ++differ > 20) continue;
            std::printf("line %zu%s differs\n  want %s\n  got  %s\n", n,
                        dialects.is_array() ? (", dialect " + dialects[k].dump()).c_str() : "",
                        py_dumps(l["want"], false, true).substr(0, 800).c_str(),
                        py_dumps(got, false, true).substr(0, 800).c_str());
        }
    }
    std::printf("%s: %zu cases, %s\n", path, cases,
                differ ? (std::to_string(differ) + " differ").c_str() : "all as expected");
    return differ ? 1 : 0;
}

}   // namespace

int main(int argc, char** argv) {
    if (argc < 3) return usage();
    const std::string mode = argv[1];
    if (mode == "expect") return expect(argv[2]);
    if (py_mode(mode)) return each_case(argv[2], [&](json& c) -> json { return py_case(mode, c); });
    if (mode == "convert" || mode == "parse") {
        return each_case(argv[2], [&](json& c) -> json {
            if (mode == "convert") {
                json req = c["req"];
                const ConvertOptions o{!jget(c, "think_unasked").is_boolean() || c["think_unasked"].get<bool>(),
                                       truthy(jget(c, "env_to_user")), truthy(jget(c, "late_system"))};
                const Converted r =
                    jstr(c, "api") == "anthropic" ? anthropic_to_messages(req, o) : openai_to_messages(req, o);
                return {{"messages", r.messages}, {"tools", r.tools}, {"kwargs", r.kwargs}, {"req", req}};
            }
            const std::unique_ptr<OutputParser> p = make_output_parser(
                truthy(jget(c, "blocks")), !jget(c, "thinking").is_boolean() || c["thinking"].get<bool>(),
                jget(c, "tools"), truthy(jget(c, "stream_tools")), truthy(jget(c, "recover")),
                truthy(jget(c, "compact")));
            std::vector<Event> evs;
            for (const auto& d : c["deltas"])
                for (auto& e : p->feed(d.get<std::string>())) evs.push_back(std::move(e));
            for (auto& e : p->finish(jstr(c, "reason"))) evs.push_back(std::move(e));
            return {{"events", events_json(evs)}, {"rescued", p->rescued}, {"refused", p->refused}};
        });
    }
    if (argc < 3) return usage();
    std::unique_ptr<Tokenizer> tok;
    try {
        tok = Tokenizer::from_gguf(argv[2]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    if (mode == "caps") {
        const ChatTemplate tpl(tok->chat_template, tok->form);
        std::cout << py_dumps(tpl.caps(), false) << "\n";
        return 0;
    }
    if (argc < 4) return usage();
    if (mode == "tokenize")
        return each_case(argv[3], [&](json& c) -> json {
            std::vector<Span> plain;
            for (const auto& s : jget(c, "plain")) plain.push_back({s[0].get<size_t>(), s[1].get<size_t>()});
            return {{"ids", tok->encode(c["text"].get<std::string>(), truthy(jget(c, "parse_special")), plain)}};
        });
    if (mode == "decode")
        return each_case(
            argv[3], [&](json& c) -> json { return {{"text", tok->decode(c["ids"].get<std::vector<int32_t>>())}}; });
    const ChatTemplate tpl(tok->chat_template, tok->form);
    if (mode == "render")
        return each_case(argv[3], [&](json& c) -> json {
            return {{"prompt", tpl.render(c["messages"], jget(c, "tools"),
                                          !jget(c, "add_generation_prompt").is_boolean() ||
                                              c["add_generation_prompt"].get<bool>(),
                                          jget(c, "kwargs").is_object() ? c["kwargs"] : json::object())}};
        });
    if (mode == "mark") {
        const LiteralTags tags = literal_tags(tok->control_tokens());
        return each_case(argv[3], [&](json& c) -> json {
            const Marked m = mark_think_literals(c["messages"], jget(c, "tools"), tags);
            const std::string rendered =
                tpl.render(m.messages, m.tools, true, jget(c, "kwargs").is_object() ? c["kwargs"] : json::object());
            auto [prompt, spans] = m.changed ? unmark_think_literals(rendered, tags)
                                             : std::make_pair(rendered, std::vector<std::pair<size_t, size_t>>{});
            std::vector<Span> plain;
            json js = json::array();
            for (const auto& [a, b] : spans) {
                plain.push_back({a, b});
                js.push_back({a, b});
            }
            return {{"prompt", prompt}, {"spans", js}, {"ids", tok->encode(prompt, true, plain)}};
        });
    }
    return usage();
}
