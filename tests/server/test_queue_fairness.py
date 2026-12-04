"""The engine's turn in the order the requests came: none is served ahead of one that waited before it.

During one long turn six requests come and wait, and a stream of short ones keeps coming behind them until after the
turn ends; every request must produce a token, and each one's first token must come after those of all the requests
that came before it (by more than 50 ms). A turn raced for by every waiter served later arrivals first and left the
six waiting.

    set LAMINA_TEST_GGUF=<a Qwen3.8-Flash-Next GGUF (its first shard), or its metadata alone (tools/gguf_header.py)>
    python -m unittest discover -s tests/server            (from the clone's folder; skipped without the variable)
"""
import json
import os
import threading
import time
import unittest
import urllib.error
import urllib.request

from test_http import config_file, mock_server, wait_ready


class Stream:
    """One streamed request: when it was sent, and when its first token came."""

    def __init__(self, port, name, max_tokens):
        self.port, self.name, self.max_tokens = port, name, max_tokens
        self.sent = None
        self.first_token = None
        self.error = None

    def run(self):
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": self.max_tokens,
                           "stream": True}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        self.sent = time.monotonic()
        try:
            with urllib.request.urlopen(req) as r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    if line[5:].strip() == "[DONE]":
                        break
                    if self.first_token is not None:
                        continue
                    try:
                        delta = json.loads(line[5:].strip())["choices"][0].get("delta", {})
                    except (ValueError, KeyError, IndexError):
                        continue
                    # (the role's chunk opens the stream as the request is accepted, waiting or not)
                    if any(isinstance(v, str) and v for k, v in delta.items() if k != "role"):
                        self.first_token = time.monotonic()
        except Exception as e:  # noqa: BLE001
            self.error = repr(e)


@unittest.skipUnless(os.environ.get("LAMINA_TEST_GGUF"), "LAMINA_TEST_GGUF names no model file")
class QueueOrder(unittest.TestCase):

    def test_later_requests_never_go_first(self):
        script = " ".join(f"w{k}" for k in range(1600))
        port, proc, log = mock_server(self, "--config", config_file(script_delay=0.01), "--script", script)
        wait_ready(port, proc, "lamina", log)
        streams = []

        def send(name, max_tokens, at):
            s = Stream(port, name, max_tokens)
            streams.append(s)

            def fire():
                t0 = time.monotonic()
                while time.monotonic() - t0 < at:
                    time.sleep(0.001)
                s.run()

            t = threading.Thread(target=fire)
            t.start()
            self.addCleanup(t.join, 120)

        send("long", 1300, 0.0)   # one turn of ~13 s
        for k in range(6):   # six come while it runs
            send(f"w{k}", 3, 1.0 + 0.1 * k)
        at, i = 2.0, 0   # and a stream behind them, until after the turn
        while at < 13.4:
            send(f"s{i}", 3, at)
            at += 0.35
            i += 1
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and any(s.sent is None or (s.first_token is None and s.error is None)
                                                  for s in streams):
            time.sleep(0.05)
        self.assertEqual([s.error for s in streams if s.error], [])
        # every request must produce a token: an order among the ones that ran would pass with the six left waiting
        missing = sorted(s.name for s in streams if s.first_token is None)
        self.assertEqual(missing, [], "requests that never produced a token: " + ", ".join(missing))
        t0 = min(s.sent for s in streams)
        order = sorted(streams, key=lambda s: s.sent)
        passed = [f"{a.name} (sent {a.sent - t0:.2f} s, first token {a.first_token - t0:.2f} s) by {b.name} (sent "
                  f"{b.sent - t0:.2f} s, first token {b.first_token - t0:.2f} s)"
                  for i, a in enumerate(order) for b in order[i + 1:]
                  if b.sent - a.sent > 0.05 and b.first_token < a.first_token]
        if passed:
            self.fail(f"{len(passed)} later requests served first: " + "; ".join(passed))

    def test_unload_waits_its_turn(self):
        # an unload asked to wait (POST /unload?wait=8) while one turn runs and short requests keep coming behind it
        # unloads once the requests that came before it are done, not at a moment no request waits, which never came
        script = " ".join(f"w{k}" for k in range(600))
        port, proc, log = mock_server(self, "--config", config_file(script_delay=0.01), "--script", script)
        wait_ready(port, proc, "lamina", log)
        streams, threads = [], []

        def send(name, max_tokens, at):
            s = Stream(port, name, max_tokens)
            streams.append(s)

            def fire():
                time.sleep(at)
                s.run()

            t = threading.Thread(target=fire)
            t.start()
            threads.append(t)

        send("long", 400, 0.0)   # a turn of ~4 s
        at, i = 1.5, 0   # after the unload's, a request of ~0.1 s every 0.05 s past its wait: one always waiting
        while at < 12.0:
            send(f"s{i}", 10, at)
            at += 0.05
            i += 1
        time.sleep(1.0)
        req = urllib.request.Request(f"http://127.0.0.1:{port}/unload?wait=8", data=b"{}",
                                     headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                code, body = r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            code, body = e.code, json.loads(e.read() or b"{}")
        took = time.monotonic() - t0
        for t in threads:
            t.join(120)
        self.assertEqual((code, body.get("status")), (200, "unloaded"),
                         f"the unload answered {code} {body} after {took:.1f} s")
        self.assertLess(took, 8.0)
        self.assertEqual([s.error for s in streams if s.error], [])
        missing = sorted(s.name for s in streams if s.first_token is None)
        self.assertEqual(missing, [], "requests that never produced a token: " + ", ".join(missing))


if __name__ == "__main__":
    unittest.main()
