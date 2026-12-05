"""A local stand-in for an OpenAI-compatible chat server, so the whole client path runs without a paid call.

    with MockServer(responder) as server:
        client = Client("mock", "mock/teacher", ..., base_url=server.url)

responder(messages, body) returns the reply text. faults is a list of failures handed out one per request, in
order, before normal replies: "429", "429:<seconds>" (with a Retry-After header), "500", "no_usage", "empty",
"no_choices", "garbage", "length" (a reasoning model that spent all of max_tokens reasoning: content null,
reasoning_content, finish_reason "length"), "reasoning" (a normal answer with reasoning_content and reasoning
tokens in usage). headers, a dict or a function of the request's index, adds response headers (for example
x-ratelimit-*) to every reply. Each request's body is kept in server.requests. The server listens on 127.0.0.1
only.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _tokens(text: str) -> int:
    return max(1, len(text.split()))


class MockServer:
    def __init__(self, responder, faults=None, headers=None):
        self.responder = responder
        self.headers = headers
        self.faults = list(faults or [])
        self.requests = []
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output quiet
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
                with outer._lock:
                    outer.requests.append(body)
                    index = len(outer.requests) - 1
                    fault = outer.faults.pop(0) if outer.faults else None
                h = outer.headers(index) if callable(outer.headers) else (outer.headers or {})
                self._extra = dict(h)
                if fault and (fault in ("429", "500") or fault.startswith("429:")):
                    code, _, after = fault.partition(":")
                    self.send_response(int(code))
                    for k, v in self._extra.items():
                        self.send_header(k, str(v))
                    if after:
                        self.send_header("Retry-After", after)
                    self.end_headers()
                    self.wfile.write(b'{"error": "mock fault"}')
                    return
                if fault == "garbage":
                    self._send(b"not json")
                    return
                text = "" if fault in ("empty", "length") else outer.responder(body["messages"], body)
                prompt = " ".join(str(m.get("content", "")) for m in body["messages"])
                msg = {"role": "assistant", "content": None if fault == "length" else text}
                finish, reasoning = "stop", 0
                if fault == "length":
                    reasoning = int(body.get("max_tokens", 16))
                    msg["reasoning_content"] = "mock reasoning " * 4
                    finish = "length"
                elif fault == "reasoning":
                    reasoning = 12
                    msg["reasoning_content"] = "mock reasoning"
                reply = {"id": "mock", "object": "chat.completion", "model": body.get("model"),
                         "choices": [] if fault == "no_choices" else
                         [{"index": 0, "message": msg, "finish_reason": finish}]}
                if fault != "no_usage":
                    out = reasoning + (0 if fault == "length" else _tokens(text))
                    reply["usage"] = {"prompt_tokens": _tokens(prompt), "completion_tokens": out,
                                      "total_tokens": _tokens(prompt) + out}
                    if fault in ("length", "reasoning"):
                        reply["usage"]["completion_tokens_details"] = {"reasoning_tokens": reasoning}
                self._send(json.dumps(reply).encode("utf-8"))

            def _send(self, data: bytes):
                self.send_response(200)
                for k, v in getattr(self, "_extra", {}).items():
                    self.send_header(k, str(v))
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
