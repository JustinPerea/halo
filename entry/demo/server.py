"""The demo, run locally: pick a character, set a feeling's strength, compare the base model's line with the
fine-tuned one's.

  python demo/server.py --bank BANK.json [--port 8765] [--device mps] [--dtype float16]
  python demo/server.py --placeholder-bank [--port 8765]       # the mock bank, labelled as placeholder

Serves demo/static/ and the API described in demo/SPEC.md on 127.0.0.1 only. The base model is the one the
training config pins (entry/train/sft_feeling_lines_lora.yaml), loaded from the local Hugging Face cache on the
first line asked for. There is no fine-tuned model yet, so the tuned side always answers "not_trained". Nothing
is sent anywhere: no hosted model, no paid call.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = os.path.dirname(HERE)
sys.path.insert(0, ENTRY)

from demo import core  # noqa: E402
from feeling_notes.feelings import FEELINGS  # noqa: E402
from feeling_notes.words import BAND_ORDER  # noqa: E402

STATIC = os.path.join(HERE, "static")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8"}
NOT_TRAINED = {"status": "not_trained"}


class App:
    """The API's logic, apart from HTTP. `base_factory` makes the base-model writer on first use."""

    def __init__(self, demo: core.Demo, base_factory, model: str, revision: str):
        self.demo, self.base_factory = demo, base_factory
        self.model, self.revision = model, revision
        self.settings = core.generation_settings()
        self._base, self._lock = None, threading.Lock()

    def base(self):
        with self._lock:
            if self._base is None:
                self._base = self.base_factory()
            return self._base

    def meta(self) -> dict:
        return {"bank": {"placeholder": self.demo.placeholder, "sources": self.demo.sources},
                "feelings": list(FEELINGS), "strengths": list(BAND_ORDER),
                "base": {"model": self.model, "revision": self.revision}, "tuned": NOT_TRAINED,
                "generation": self.settings}

    def line(self, body: dict) -> dict:
        character, seed = body["character"], int(body["seed"])
        feeling, band, draw = body["feeling"], body["strength"], int(body.get("draw", 0))
        req = self.demo.request(character, seed, feeling, band)
        t0 = time.time()
        out = self.base().line(req["messages"], core.request_seed(character, seed, feeling, band, draw),
                               self.settings)
        return {"request": {k: req[k] for k in ("from_scene", "set", "speaker", "listener", "place")},
                "note": req["messages"][1]["content"],
                "base": {"status": "ok", **out, "seconds": round(time.time() - t0, 2)}, "tuned": NOT_TRAINED}


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def log_message(self, fmt, *args):  # quiet: one line per API call only
            if self.path.startswith("/api/"):
                sys.stderr.write(f"{self.command} {self.path.split('?')[0]} {args[1] if len(args) > 1 else ''}\n")

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/api/meta":
                    return self._json(200, app.meta())
                if url.path == "/api/characters":
                    return self._json(200, app.demo.characters())
                if url.path == "/api/scenes":
                    return self._json(200, app.demo.scenes_for(q["character"]))
                if url.path == "/api/note":
                    req = app.demo.request(q["character"], int(q["seed"]), q["feeling"], q["strength"])
                    return self._json(200, {"note": req["messages"][1]["content"], "from_scene": req["from_scene"]})
            except (KeyError, ValueError) as e:
                return self._json(400, {"error": str(e)})
            name = "index.html" if url.path in ("/", "") else url.path.lstrip("/")
            path = os.path.realpath(os.path.join(STATIC, name))
            if not path.startswith(os.path.realpath(STATIC) + os.sep) or not os.path.isfile(path):
                return self._json(404, {"error": "not found"})
            with open(path, "rb") as f:
                self._send(200, f.read(), TYPES.get(os.path.splitext(path)[1], "application/octet-stream"))

        def do_POST(self):
            if urlparse(self.path).path != "/api/line":
                return self._json(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(min(n, 10_000)) or b"{}")
                return self._json(200, app.line(body))
            except (KeyError, ValueError, TypeError) as e:
                return self._json(400, {"error": str(e)})
            except Exception as e:  # the model failed: the page shows the base side's error state
                return self._json(500, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def placeholder_bank() -> dict:
    """The mock provider's held-out bank, drafted by datagen's bank step on the local mock server (no model, no
    cost). Its strings are generated placeholder words."""
    from datagen import run as datagen_run
    out = tempfile.mkdtemp(prefix="demo-bank-")
    rc = datagen_run.main(["--out", out, "--mock", "--steps", "bank"])
    if rc:
        raise SystemExit(f"the mock bank step exited {rc}")
    return core.read_json(os.path.join(out, "banks", "heldout.json"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--bank", help="a bank file (banks/heldout.json of a data run)")
    src.add_argument("--placeholder-bank", action="store_true", help="draft the mock bank and use it")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dtype", default="float16")
    args = ap.parse_args(argv)

    bank = placeholder_bank() if args.placeholder_bank else core.read_json(args.bank)
    demo = core.Demo(bank)
    model, revision = core.base_model_pin()
    app = App(demo, lambda: core.LocalBase(model, revision, args.device, args.dtype), model, revision)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(app))
    print(f"demo on http://127.0.0.1:{args.port}/ ({'placeholder' if demo.placeholder else 'model'} bank, "
          f"{len(demo.characters())} characters; base {model} at {revision[:8]})", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
