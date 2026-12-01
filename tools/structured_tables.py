"""The tables of the server's Python-compatible layer, from Python 3.12 and jsonschema-specifications 2025.9.1, a file
for each module that reads them (src/server/<module>_tables.inc, the module's .cpp includes it):

- py_value_tables.inc: kDecimal (str.isdecimal(), re's \\d).
- py_re_tables.inc: kUpperExtended (sre's upper case where it is the first character of a multi-character mapping:
  the characters the simple mapping - unicode_tables.inc's kUpperCase, which sre_upper falls back to - leaves as they
  are), kExtraCases (re._casefix._EXTRA_CASES), kXidStart and kXidContinue (str.isidentifier()'s first and further
  characters).
- jsonschema_tables.inc: kMetaDocs, the metaschemas and vocabularies jsonschema checks schemas against:
  jsonschema-specifications 2025.9.1's files, compacted.

Python's tables come from Python 3.12, whose Unicode is 15.0.0.

    python tools/structured_tables.py [--specs DIR] [--dir src/server]

DIR holds the package's schemas (its draft3 ... draft202012 folders); without it the package's wheel is downloaded
from PyPI and checked by its SHA-256. Another Python than 3.12 stops the script: its tables are the reference.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import pathlib
import re
import re._casefix
import sys
import unicodedata
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
WHEEL = ("https://files.pythonhosted.org/packages/41/45/1a4ed80516f02155c51f51e8cedb3c1902296743db0bbc66608a0db2814f/"
         "jsonschema_specifications-2025.9.1-py3-none-any.whl")
WHEEL_SHA256 = "98802fee3a11ee76ecaca44429fda8a41bff98b00a0f2838151b113f210cc6fe"
DRAFTS = ["draft3", "draft4", "draft6", "draft7", "draft201909", "draft202012"]
MAX_CP = 0x110000


def runs(pred) -> list[tuple[int, int]]:
    """The code points where pred holds, as runs {first, last}."""
    out: list[tuple[int, int]] = []
    start = None
    for cp in range(MAX_CP):
        if pred(cp):
            if start is None:
                start = cp
        elif start is not None:
            out.append((start, cp - 1))
            start = None
    if start is not None:
        out.append((start, MAX_CP - 1))
    return out


def simple_upper() -> dict[int, int]:
    """unicode_tables.inc's simple upper case mapping, the one sre_upper falls back to."""
    text = (ROOT / "src/server/unicode_tables.inc").read_text(encoding="utf-8")
    table = text.split("kUpperCase[] = {")[1].split("};")[0]
    return {int(a, 16): int(b, 16) for a, b in re.findall(r"\{0x([0-9A-F]+), 0x([0-9A-F]+)\}", table)}


def meta_docs(specs: str | None) -> list[str]:
    """Each metaschema, then its draft's vocabularies by name, compacted (separators without spaces)."""
    if specs:
        root = pathlib.Path(specs)

        def read(rel: str) -> str:
            return (root / rel).read_text(encoding="utf-8")

        def names(rel: str) -> list[str]:
            d = root / rel
            return sorted(p.name for p in d.iterdir()) if d.is_dir() else []
    else:
        data = urllib.request.urlopen(WHEEL).read()
        if hashlib.sha256(data).hexdigest() != WHEEL_SHA256:
            sys.exit("the jsonschema-specifications wheel's SHA-256 is not the pinned one")
        z = zipfile.ZipFile(io.BytesIO(data))
        prefix = "jsonschema_specifications/schemas/"

        def read(rel: str) -> str:
            return z.read(prefix + rel).decode("utf-8")

        def names(rel: str) -> list[str]:
            p = prefix + rel + "/"
            return sorted(n[len(p):] for n in z.namelist() if n.startswith(p) and "/" not in n[len(p):] and n != p)
    docs = []
    for d in DRAFTS:
        for rel in [f"{d}/metaschema.json"] + [f"{d}/vocabularies/{n}" for n in names(f"{d}/vocabularies")]:
            doc = json.dumps(json.loads(read(rel)), separators=(",", ":"), ensure_ascii=False)
            if ")j\"" in doc:
                sys.exit(f"{rel}: its text holds the raw string's end")
            docs.append(doc)
    return docs


def rows(items: list[str], per_line: int) -> str:
    return "\n".join("    " + " ".join(items[i:i + per_line]) for i in range(0, len(items), per_line))


def pairs(table: list[tuple[int, int]], per_line: int = 5) -> str:
    return rows([f"{{0x{a:X}, 0x{b:X}}}," for a, b in table], per_line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--specs", help="jsonschema-specifications 2025.9.1's schemas folder (default: its wheel)")
    ap.add_argument("--dir", default=str(ROOT / "src/server"), help="where the files go (default: src/server)")
    a = ap.parse_args()
    if sys.version_info[:2] != (3, 12) or unicodedata.unidata_version != "15.0.0":
        sys.exit(f"Python 3.12 (Unicode 15.0.0) is the reference, this is {sys.version.split()[0]} "
                 f"(Unicode {unicodedata.unidata_version})")
    upper = simple_upper()
    decimal = runs(lambda cp: chr(cp).isdecimal())
    extended = [(cp, ord(chr(cp).upper()[0])) for cp in range(MAX_CP)
                if len(chr(cp).upper()) > 1 and upper.get(cp, cp) == cp]
    xid_start = runs(lambda cp: chr(cp).isidentifier())
    xid_continue = runs(lambda cp: ("a" + chr(cp)).isidentifier())
    cases = sorted(re._casefix._EXTRA_CASES.items())
    docs = meta_docs(a.specs)
    case_rows = rows([f"{{0x{lo:X}, {{{', '.join(f'0x{c:X}' for c in others)}}}}}," for lo, others in cases], 4)
    doc_rows = "\n".join(f'    R"j({d})j",' for d in docs)
    value = f"""// src/server/py_value_tables.inc - str.isdecimal()'s characters, written by tools/structured_tables.py from
// Python 3.12 (Unicode 15.0.0); src/server/py_value.cpp includes it.

/// the Nd category (str.isdecimal(), re's \\d), as runs {{first, last}}
constexpr std::pair<uint32_t, uint32_t> kDecimal[] = {{
{pairs(decimal)}
}};
"""
    re_tables = f"""// src/server/py_re_tables.inc - the case folding and identifiers of Python's re, written by
// tools/structured_tables.py from Python 3.12 (Unicode 15.0.0); src/server/py_re.cpp includes it.

/// sre's upper case where it is the first character of a multi-character mapping the simple one does not give:
/// {{code point, that character}}
constexpr std::pair<uint32_t, uint32_t> kUpperExtended[] = {{
{pairs(extended)}
}};

/// re._casefix._EXTRA_CASES: a lower cased character -> the other lower cased characters with its upper case
const std::map<uint32_t, std::vector<uint32_t>> kExtraCases = {{
{case_rows}
}};

/// str.isidentifier()'s characters: its first one's runs, and the runs of the others
constexpr uint32_t kXidStart[][2] = {{
{pairs(xid_start)}
}};
constexpr uint32_t kXidContinue[][2] = {{
{pairs(xid_continue)}
}};
"""
    schemas = f"""// src/server/jsonschema_tables.inc - jsonschema's metaschemas, written by tools/structured_tables.py from
// jsonschema-specifications 2025.9.1; src/server/jsonschema.cpp includes it.

/// the metaschemas and vocabularies jsonschema checks schemas against, compact: each draft's metaschema, then its
/// vocabularies by name
const char* const kMetaDocs[] = {{
{doc_rows}
}};
"""
    out = pathlib.Path(a.dir)
    for name, text in (("py_value_tables.inc", value), ("py_re_tables.inc", re_tables),
                       ("jsonschema_tables.inc", schemas)):
        (out / name).write_bytes(text.encode("utf-8"))
    print(f"{out}: {len(decimal)} decimal runs, {len(extended)} extended upper cases, {len(cases)} extra cases, "
          f"{len(xid_start)} + {len(xid_continue)} identifier runs, {len(docs)} metaschemas and vocabularies")


if __name__ == "__main__":
    main()
