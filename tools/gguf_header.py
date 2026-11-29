#!/usr/bin/env python3
"""A GGUF's metadata alone: a GGUF v3 file of the source's key-value section, byte for byte, and no tensors - the
tokenizer and chat template the server's mock engine reads (tests/server). The source is a local file or a URL: the
metadata sits at the file's start, so a URL is read by HTTP range requests, its first megabytes alone.

    python tools/gguf_header.py <gguf file or URL> <out.gguf> [--sha256 HEX]   (the written file's hash, checked)
"""
from __future__ import annotations

import argparse
import hashlib
import struct
import sys
import urllib.request
from pathlib import Path

CHUNK = 4 << 20   # a range request's bytes
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}   # the value types' sizes; 8 string, 9 array


class Source:
    """The source's bytes from its start, read as far as asked."""

    def __init__(self, where: str):
        self.where, self.buf = where, b""
        self.url = where.startswith(("http://", "https://"))

    def need(self, end: int) -> None:
        while len(self.buf) < end:
            if self.url:
                req = urllib.request.Request(self.where, headers={"User-Agent": "lamina-gguf-header",
                                                                  "Range": f"bytes={len(self.buf)}-{len(self.buf) + CHUNK - 1}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206:
                        sys.exit(f"gguf_header: {self.where}: the server ignored the range request ({r.status})")
                    got = r.read()
            else:
                with open(self.where, "rb") as f:
                    f.seek(len(self.buf))
                    got = f.read(CHUNK)
            if not got:
                sys.exit(f"gguf_header: {self.where}: ends inside its metadata")
            self.buf += got

    def take(self, at: int, n: int) -> bytes:
        self.need(at + n)
        return self.buf[at:at + n]


def value_end(src: Source, at: int, kind: int) -> int:
    """The end of a value of type `kind` at `at`."""
    if kind in SCALAR:
        return at + SCALAR[kind]
    if kind == 8:
        return at + 8 + struct.unpack("<Q", src.take(at, 8))[0]
    if kind != 9:
        sys.exit(f"gguf_header: an unknown value type {kind} at byte {at}")
    elem, count = struct.unpack("<IQ", src.take(at, 12))
    at += 12
    if elem in SCALAR:
        return at + SCALAR[elem] * count
    for _ in range(count):
        at = value_end(src, at, elem)
    return at


def header(where: str) -> bytes:
    """The GGUF of `where`'s metadata alone: its header with no tensors, its key-value section, padded to its
    alignment."""
    src = Source(where)
    magic, version, _, n_kv = struct.unpack("<IIQQ", src.take(0, 24))
    if magic != 0x46554747 or version != 3:
        sys.exit(f"gguf_header: {where}: not a GGUF v3 file")
    at, align = 24, 32
    for _ in range(n_kv):
        klen = struct.unpack("<Q", src.take(at, 8))[0]
        key = src.take(at + 8, klen).decode("utf-8")
        kind = struct.unpack("<I", src.take(at + 8 + klen, 4))[0]
        start = at + 12 + klen
        at = value_end(src, start, kind)
        if key == "general.alignment" and kind == 4:
            align = struct.unpack("<I", src.take(start, 4))[0]
    out = struct.pack("<IIQQ", magic, version, 0, n_kv) + src.take(24, at - 24)
    return out + b"\0" * (-len(out) % align)


def main(argv: list) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source")
    ap.add_argument("out", type=Path)
    ap.add_argument("--sha256", help="the written file's SHA-256 (a mismatch is an error)")
    a = ap.parse_args(argv)
    data = header(a.source)
    digest = hashlib.sha256(data).hexdigest()
    if a.sha256 and digest != a.sha256.lower():
        sys.exit(f"gguf_header: the metadata's SHA-256 is {digest}, not {a.sha256}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(data)
    print(f"{a.out}: {len(data)} bytes, SHA-256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
