"""The platform ledger: what ran where, how much, and why.

Every request is written as one JSON line to <ledger>.calls.jsonl when it ends, and each run adds one row to
the Markdown table in the ledger file when it closes: provider, model, calls, tokens, estimated cost and
purpose. The writeup's "Platforms used" section and the manifest are built from these rows. The ledger's path
is always passed in; nothing here knows where the project keeps it.
"""
from __future__ import annotations

import fcntl
import json
import os
import threading
import time

HEADER = ("| Date (UTC) | Provider | Model | Calls | Input tokens | Output tokens | Estimated cost (USD) | Purpose |\n"
          "|---|---|---|---|---|---|---|---|\n")
INTRO = ("# Platform ledger\n\nOne row per run, written by `entry/providers` when a run closes. Costs are estimates "
         "from each provider's listed prices (`entry/providers/providers.json`) and the token counts in its replies. "
         "Per-request detail is in the `.calls.jsonl` file beside this one.\n\n")


def _append(path: str, text: str, header: str = "") -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            if f.tell() == 0 and header:
                f.write(header)
            f.write(text)
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


class Ledger:
    def __init__(self, path: str, purpose: str):
        if not purpose or "|" in purpose or "\n" in purpose:
            raise ValueError("purpose must be one line of text without a | character")
        self.path = path
        self.calls_path = path + ".calls.jsonl"
        self.purpose = purpose
        self.totals = {}
        self._lock = threading.Lock()

    def call(self, provider: str, model: str, prompt_tokens: int, completion_tokens: int, usd: float,
             status: str) -> None:
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "provider": provider, "model": model,
               "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "usd": round(usd, 9),
               "status": status, "purpose": self.purpose}
        _append(self.calls_path, json.dumps(row, sort_keys=True) + "\n")
        with self._lock:
            t = self.totals.setdefault((provider, model), [0, 0, 0, 0.0])
            t[0] += 1
            t[1] += prompt_tokens
            t[2] += completion_tokens
            t[3] += usd

    def close(self) -> None:
        """Add one table row per (provider, model) this run called, then forget the totals."""
        date = time.strftime("%Y-%m-%d %H:%M", time.gmtime())
        rows = "".join(f"| {date} | {p} | `{m}` | {c} | {i} | {o} | {usd:.4f} | {self.purpose} |\n"
                       for (p, m), (c, i, o, usd) in sorted(self.totals.items()))
        if rows:
            _append(self.path, rows, INTRO + HEADER)
        self.totals = {}
