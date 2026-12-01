// src/server/py_re.hpp - Python's `re` for str patterns: re/_parser.py's syntax and errors, re/_compiler.py's flags
// and case folding, and sre's matching, here a backtracking machine over code points that makes sre's attempts in
// sre's order. search() is all jsonschema needs: whether the pattern matches anywhere.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace lamina::py::re {

/// a compiled pattern (re.Pattern)
struct Prog;

/// re.compile(pattern): re.error, or ValueError / OverflowError / RecursionError where Python raises those
std::shared_ptr<const Prog> compile(const std::string& pattern);

bool search(const Prog& prog, std::string_view subject, uint64_t& steps);

}   // namespace lamina::py::re
