"""Talking to a vLLM server: start one (printing its command), send chat requests, read first-token log-probs.

Requests go to the server's OpenAI-compatible /v1/chat/completions with urllib only. A server started here is
`vllm serve` in a child process; its command is printed before it starts and it is stopped when the block
ends. A server passed by URL is used as it is and never stopped.

The key, when the server wants one, comes only from the environment variable HALO_VLLM_API_KEY.
"""
from __future__ import annotations

import json
import os
import shlex
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

KEY_ENV = "HALO_VLLM_API_KEY"
RETRY_STATUS = {429, 500, 502, 503, 504}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve_command(model: str, port: int, revision: str | None = None, lora: str | None = None,
                  lora_name: str = "tuned", max_lora_rank: int = 64, seed: int = 0, max_model_len: int = 4096,
                  gpu_memory_utilization: float = 0.85, max_logprobs: int = 20, extra=()) -> list:
    """The `vllm serve` command as a list."""
    cmd = ["vllm", "serve", model, "--host", "127.0.0.1", "--port", str(port), "--seed", str(seed),
           "--max-model-len", str(max_model_len), "--gpu-memory-utilization", str(gpu_memory_utilization),
           "--max-logprobs", str(max_logprobs)]
    if revision:
        cmd += ["--revision", revision]
    if lora:
        cmd += ["--enable-lora", "--lora-modules", f"{lora_name}={lora}", "--max-lora-rank", str(max_lora_rank)]
    return cmd + list(extra)


class Server:
    """A vLLM server for the length of a with-block: either one at `url` or one started from `command`."""

    def __init__(self, url: str | None = None, command: list | None = None, port: int | None = None,
                 log_path: str | None = None, start_timeout: float = 1200, log=print):
        if bool(url) == bool(command):
            raise ValueError("give either url or command")
        self.command, self.port, self.log_path = command, port, log_path
        self.url = (url or f"http://127.0.0.1:{port}").rstrip("/")
        if not self.url.endswith("/v1"):
            self.url += "/v1"
        self.start_timeout, self.log = start_timeout, log
        self.proc = None
        self.started_seconds = None
        self.launch = " ".join(shlex.quote(c) for c in command) if command else None  # as printed

    def __enter__(self):
        if self.command:
            self.log("starting: " + self.launch)
            t0 = time.time()
            out = open(self.log_path, "ab") if self.log_path else subprocess.DEVNULL
            self.proc = subprocess.Popen(self.command, stdout=out, stderr=subprocess.STDOUT)
            self._wait_ready()
            self.started_seconds = round(time.time() - t0, 1)
            self.log(f"server ready after {self.started_seconds} s")
        return self

    def _wait_ready(self):
        health = self.url[:-3] + "/health"
        deadline = time.time() + self.start_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vllm serve exited with code {self.proc.returncode} before it was ready"
                                   + (f"; its output is in {self.log_path}" if self.log_path else ""))
            try:
                with urllib.request.urlopen(health, timeout=5) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(2)
        raise TimeoutError(f"vllm serve was not ready after {self.start_timeout} s")

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def models(self) -> list:
        return [m["id"] for m in _request(self.url + "/models", None)["data"]]


def _request(url: str, payload: dict | None, retries: int = 5, backoff: float = 1.0, timeout: float = 300) -> dict:
    headers = {"Content-Type": "application/json"}
    key = os.environ.get(KEY_ENV)
    if key:
        headers["Authorization"] = "Bearer " + key
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="GET" if data is None else "POST")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in RETRY_STATUS and attempt < retries - 1:
                time.sleep(backoff * 2 ** attempt)
                continue
            body = e.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(f"HTTP {e.code} from {url}: {body}") from None
        except (urllib.error.URLError, OSError):
            if attempt < retries - 1:
                time.sleep(backoff * 2 ** attempt)
                continue
            raise
    raise RuntimeError("unreachable")


def chat(url: str, payload: dict) -> dict:
    """One chat completion; returns the first choice (raises when there is none)."""
    body = _request(url + "/chat/completions", payload)
    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError("the server's reply held no choices")
    return choices[0]


def run_many(fn, jobs: list, workers: int) -> list:
    """fn over jobs on a thread pool, results in job order."""
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return list(pool.map(fn, jobs))


def token_id(entry: dict) -> int:
    """The id of a log-prob entry asked for with return_tokens_as_token_ids ("token_id:1234")."""
    tok = entry["token"]
    if not tok.startswith("token_id:"):
        raise ValueError(f"expected a token id, got {tok!r}: the server must honour return_tokens_as_token_ids")
    return int(tok.split(":", 1)[1])


def first_token_top(choice: dict) -> dict:
    """{token id: logprob} of the first generated token's top log-probs."""
    content = (choice.get("logprobs") or {}).get("content") or []
    if not content:
        raise RuntimeError("the server's reply held no log-probs")
    return {token_id(e): e["logprob"] for e in content[0]["top_logprobs"]}


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)
