"""Python's jsonschema over the JSON-Schema-Test-Suite, the reference of the server's Python-compatible layer:
tests/server/jsonschema_suite.jsonl, which `lamina-check expect` checks the port against (ctest's jsonschema_suite).

Each test case of the suite (its validation/tests folder, optional/ and proposals/ too) under each dialect its
compatibility names among the six the port has (3, 4, 6, 7, 2019-09, 2020-12), as the server checks a schema:
validator_for(schema, default=that draft's class), check_schema, then each test's instance through the validator's
iter_errors - the first error's path and message, or the exception it raises. A line holds a test case and its
results; the dialects that give the same results share it. jsonschema descends into additionalProperties' failing
extras in set (hash) order, which changes between processes: here, as in the port, in the instance's order.

Python 3.12 with jsonschema 4.26.0, referencing 0.37.0 and jsonschema-specifications 2025.9.1 (the versions the port
follows); the suite at commit e2a68a15 (its test files checked by their digest), downloaded from GitHub unless --suite
names its validation/tests folder.

    python tools/jsonschema_suite.py [--suite DIR] [--out tests/server/jsonschema_suite.jsonl]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import pathlib
import re
import sys
import tarfile
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
COMMIT = "e2a68a15cd490750fd6b95e604e4054d7d978d1f"
ARCHIVE = f"https://codeload.github.com/json-schema-org/JSON-Schema-Test-Suite/tar.gz/{COMMIT}"
TESTS_DIGEST = "b657730bdde2c2151e3825c0e306452851f44bb573f0fb3e5aa2c383ecc0499c"   # the test files' paths and bytes
VERSIONS = {"jsonschema": "4.26.0", "referencing": "0.37.0", "jsonschema-specifications": "2025.9.1"}
DIALECTS = [3, 4, 6, 7, 2019, 2020]
LICENSE = ("The test cases are the JSON-Schema-Test-Suite's: Copyright (c) 2012 Julian Berman. Permission is hereby "
           "granted, free of charge, to any person obtaining a copy of this software and associated documentation files "
           "(the \"Software\"), to deal in the Software without restriction, including without limitation the rights to "
           "use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit "
           "persons to whom the Software is furnished to do so, subject to the following conditions: The above "
           "copyright notice and this permission notice shall be included in all copies or substantial portions of the "
           "Software. THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING "
           "BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. "
           "IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, "
           "WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE "
           "SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.")


def digest(files: dict[str, bytes]) -> str:
    h = hashlib.sha256()
    for path in sorted(files):
        h.update(path.encode() + b"\0" + files[path] + b"\0")
    return h.hexdigest()


def suite_files(folder: str | None) -> dict[str, bytes]:
    """validation/tests' JSON files by their path there"""
    if folder:
        root = pathlib.Path(folder)
        return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*.json")}
    data = urllib.request.urlopen(ARCHIVE, timeout=120).read()
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for m in tar.getmembers():
            parts = m.name.split("/", 1)
            if m.isfile() and len(parts) == 2 and parts[1].startswith("validation/tests/") and m.name.endswith(".json"):
                files[parts[1][len("validation/tests/"):]] = tar.extractfile(m).read()
    return files


def compatible(spec, version: int) -> bool:
    """the suite's compatibility rule (validation/README.md's pseudocode)"""
    if not spec:
        return True
    ok = True
    for c in str(spec).split(","):
        c = c.strip()
        op = "<=" if c.startswith("<=") else "=" if c.startswith("=") else ""
        v = int(c[len(op):])
        ok = version >= v if op == "" else version <= v if op == "<=" else version == v
        if version <= v:
            break
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--suite", help="the suite's validation/tests folder (default: its archive at the pinned commit)")
    ap.add_argument("--out", default=str(ROOT / "tests/server/jsonschema_suite.jsonl"))
    a = ap.parse_args()
    if sys.version_info[:2] != (3, 12):
        sys.exit(f"Python 3.12 is the reference, this is {sys.version.split()[0]}")
    for pkg, want in VERSIONS.items():
        have = importlib.metadata.version(pkg)
        if have != want:
            sys.exit(f"{pkg} {want} is the reference, this is {have}")
    files = suite_files(a.suite)
    if TESTS_DIGEST and digest(files) != TESTS_DIGEST:
        sys.exit(f"the suite's test files are not commit {COMMIT[:8]}'s (digest {digest(files)})")

    from jsonschema import _utils, validators as V
    from jsonschema.exceptions import SchemaError, ValidationError
    from referencing import Registry
    from referencing.exceptions import NoSuchResource

    classes = dict(zip(DIALECTS, (V.Draft3Validator, V.Draft4Validator, V.Draft6Validator, V.Draft7Validator,
                                  V.Draft201909Validator, V.Draft202012Validator)))

    def additional_properties(validator, aP, instance, schema):   # jsonschema's, extras in the instance's order
        if not validator.is_type(instance, "object"):
            return
        extras = list(dict.fromkeys(_utils.find_additional_properties(instance, schema)))
        if validator.is_type(aP, "object"):
            for extra in extras:
                yield from validator.descend(instance[extra], aP, path=extra)
        elif not aP and extras:
            if "patternProperties" in schema:
                verb = "does" if len(extras) == 1 else "do"
                joined = ", ".join(repr(each) for each in sorted(extras))
                patterns = ", ".join(repr(each) for each in sorted(schema["patternProperties"]))
                yield ValidationError(f"{joined} {verb} not match any of the regexes: {patterns}")
            else:
                error = "Additional properties are not allowed (%s %s unexpected)"
                yield ValidationError(error % _utils.extras_msg(sorted(extras, key=str)))

    for cls in classes.values():
        cls.VALIDATORS["additionalProperties"] = additional_properties

    def name_of(e: BaseException) -> str:   # the port's names: re's error as re.error, referencing's without the _
        return "re.error" if isinstance(e, re.error) else type(e).__name__.lstrip("_")

    def no_remote(uri):
        raise NoSuchResource(ref=uri)

    def results(schema, dialect: int, datas: list) -> dict:
        try:
            cls = V.validator_for(schema, default=classes[dialect])
            cls.check_schema(schema)
        except SchemaError as e:
            return {"check": e.message}
        except Exception as e:  # noqa: BLE001 - what check_schema raises is the result
            return {"raised_check": name_of(e), "message": str(e)}
        v = cls(schema, registry=Registry(retrieve=no_remote))
        out = []
        for data in datas:
            try:
                err = next(v.iter_errors(data), None)
            except Exception as e:  # noqa: BLE001 - as above
                out.append({"raised": name_of(e), "message": str(e)})
                continue
            if err is None:
                out.append({"valid": True})
            else:
                out.append({"error": "/" + "/".join(str(p) for p in err.absolute_path), "message": err.message})
        return {"results": out}

    about = {"about": f"Python's jsonschema over the JSON-Schema-Test-Suite (commit {COMMIT[:8]}), written by "
                      f"tools/jsonschema_suite.py: Python {sys.version.split()[0]}, "
                      + ", ".join(f"{p} {v}" for p, v in VERSIONS.items()), "license": LICENSE}
    lines = [json.dumps(about, ensure_ascii=False)]
    n_cases = n_tests = 0
    for path in sorted(files):
        doc = json.loads(files[path])
        for k, case in enumerate(doc.get("tests", [])):
            datas = [t["data"] for t in case["tests"]]
            groups: dict[str, tuple[list[int], dict]] = {}   # the results' text -> (their dialects, the results)
            for d in DIALECTS:
                if compatible(case.get("compatibility"), d):
                    r = results(case["schema"], d, datas)
                    groups.setdefault(json.dumps(r), ([], r))[0].append(d)
            for dialects, want in groups.values():
                lines.append(json.dumps({"mode": "jsonschema", "file": path, "test": k, "dialects": dialects,
                                         "case": {"schema": json.dumps(case["schema"]),
                                                  "instances": [json.dumps(x) for x in datas]},
                                         "want": want}, ensure_ascii=False, separators=(",", ":")))
                n_cases += len(dialects)
                n_tests += len(dialects) * len(datas)
    pathlib.Path(a.out).write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print(f"{a.out}: {len(lines) - 1} lines, {n_cases} test cases by dialect, {n_tests} tests; the suite's digest "
          f"{digest(files)}")


if __name__ == "__main__":
    main()
