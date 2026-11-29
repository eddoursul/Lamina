# llama.cpp's Jinja and JSON, vendored

`jinja/` (llama.cpp's `common/jinja/`) and `common/` (its `common/json.cpp`, `json.h`, `unicode.cpp` and `unicode.h`)
are llama.cpp's at 3cf03257f219afbe7334045ff7c6a06ac68c627d (b11062: the commit the build's `third_party/llama.cpp` is
pinned to, `cmake/lamina_llama.cmake`), under its MIT license ([LICENSE-llama.cpp](LICENSE-llama.cpp)). The files are
that commit's byte for byte but these, which carry the server's changes (`diff` against `third_party/llama.cpp`'s
shows them; the Python-specific ones are marked `Lamina:`):

- `jinja/value.h`: `py_float_repr`, a float as Python's repr writes it, which jinja2's printing of a float and
  `tojson` take; `value_to_json` takes `sort_keys`.
- `jinja/value.cpp`: `tojson(sort_keys=true)`, which llama.cpp's refuses: the keys in code point order, as Python's
  `json.dumps(sort_keys=True)`; floats through `py_float_repr`.
- `jinja/string.cpp`: `trim` without characters strips what Python's `str.isspace` takes (Unicode's whitespace), as
  jinja2's does.
- `common/json.cpp`: `JSON_ASSERT` without ggml: the same check, a message and an abort.
