"""The platform ledger: what ran where, how much, and why.

Every request is written as one JSON line to <ledger>.calls.jsonl when it ends, and each run adds one row to
the Markdown table in the ledger file when it closes: provider, model, calls, tokens, estimated cost and
purpose. The writeup's "Platforms used" section and the manifest are built from these rows. The ledger's path
is always passed in; nothing here knows where the project keeps it.

Compute runs (GPU time on Modal) go into the same .calls.jsonl as records with a `kind`: `run` for one remote
function call, written when it ends (entry/providers/modal_runs.py), and `billing` for one app's billed cost on
one day (entry/providers/modal_billing.py). Token calls carry no `kind`. Below the token table, the ledger file
holds a block that `render` rewrites from the .calls.jsonl: one row per compute app, then the totals per
provider. Its rows are shaped so the token table's readers (cards/fill_cards.py) never match them.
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


BLOCK_START = "<!-- compute and totals: rewritten from the .calls.jsonl by entry/providers/ledger.py; do not edit -->"
BLOCK_END = "<!-- end of compute and totals -->"
# The code that calls each provider, for the totals: the writeup links it beside each platform's figures.
CODE_PATHS = {
    "baseten": ["entry/datagen/", "entry/providers/client.py"],
    "nebius": ["entry/datagen/", "entry/providers/client.py"],
    "openrouter": ["entry/providers/client.py"],
    "whitecircle": ["entry/wc_audit/"],
}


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


def _rewrite(path: str, change) -> None:
    """Rewrite the ledger file in place under the same lock _append takes: change(old_text) -> new_text."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "a+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            new = change(f.read())
            f.seek(0)
            f.truncate()
            f.write(new)
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _insert_token_rows(text: str, rows: str) -> str:
    """The token table's new rows go at its end: before the generated block when there is one."""
    if not text:
        return INTRO + HEADER + rows
    if BLOCK_START not in text:
        return text + rows
    head, tail = text.split(BLOCK_START, 1)
    return head.rstrip("\n") + "\n" + rows + "\n" + BLOCK_START + tail


def read_calls(path: str) -> list:
    """Every record of the ledger's .calls.jsonl (token calls, runs, billing), skipping lines that do not parse."""
    out = []
    try:
        with open(path + ".calls.jsonl", encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    except FileNotFoundError:
        pass
    return out


def check_purpose(purpose: str) -> str:
    if not purpose or "|" in purpose or "\n" in purpose:
        raise ValueError("purpose must be one line of text without a | character")
    return purpose


def add_record(path: str, record: dict) -> None:
    """Append one compute record (`kind` run or billing) to the .calls.jsonl, then rewrite the generated block."""
    if record.get("kind") not in ("run", "billing"):
        raise ValueError("a compute record has kind run or billing")
    check_purpose(record.get("purpose", ""))
    _append(path + ".calls.jsonl", json.dumps(record, sort_keys=True) + "\n")
    render(path)


def apps(records: list) -> list:
    """One entry per compute app: its run records (in order) and its billing records (the last per day)."""
    by_app = {}
    for r in records:
        if r.get("kind") not in ("run", "billing"):
            continue
        a = by_app.setdefault((r["provider"], r["app_id"]), {"provider": r["provider"], "app_id": r["app_id"],
                                                             "runs": [], "billing": {}})
        if r["kind"] == "run":
            a["runs"].append(r)
        else:
            a["billing"][r["day"]] = r
    out = []
    for a in by_app.values():
        runs, bills = a["runs"], list(a["billing"].values())
        a["app_name"] = (runs or bills)[0].get("app_name", "?")
        a["started"] = min([r["started"] for r in runs] + [b["first_seen"] for b in bills])
        a["functions"] = list(dict.fromkeys(r["function"] for r in runs))
        a["gpus"] = sorted({f"{r['gpu_count']}x {r['gpu']}" for r in runs if r.get("gpu")}
                           | ({g for b in bills for g in b.get("gpu_types", [])} if not runs else set()))
        # The GPU the container reported. Modal may run an "H100" request on an H200 at H100's price; a "!"
        # forbids it. The recorder reads it from the run; a reconcile takes it from the notes, else "unknown".
        landed = [r.get("gpu_landed") or "unknown" for r in runs if r.get("gpu")] or \
                 [b.get("gpu_landed") or "unknown" for b in bills if b.get("gpu_types")]
        a["landed"] = list(dict.fromkeys(landed))
        a["seconds"] = sum(r["seconds"] for r in runs)
        a["gpu_seconds"] = sum(r["seconds"] * r["gpu_count"] for r in runs if r.get("gpu"))
        a["estimated_usd"] = sum(r["usd"] for r in runs) if runs else None
        a["billed_usd"] = sum(b["billed_usd"] for b in bills) if bills else None
        a["billed_gpu_seconds"] = sum(b.get("gpu_seconds", 0) for b in bills) if bills else None
        a["status"] = ("failed" if any(r["status"] != "ok" for r in runs) else "ok") if runs else "billing only"
        # A run's own purpose wins over the purpose a reconcile gave the app.
        a["purpose"] = runs[-1]["purpose"] if runs else bills[-1]["purpose"]
        a["code"] = (runs or bills)[-1].get("code", "?")
        out.append(a)
    return sorted(out, key=lambda a: a["started"])


def gpu_cell(a: dict) -> str:
    if not a["gpus"]:
        return "CPU only"
    return f"{', '.join(a['gpus'])} requested; landed: {', '.join(a['landed']) or 'unknown'}"


def _hours(seconds) -> str:
    return "-" if seconds is None else f"{seconds / 3600:.3f} h"


def _usd(x) -> str:
    return "-" if x is None else f"${x:.4f}"


def totals(records: list) -> dict:
    """Per provider: calls, tokens, GPU-hours, estimated and billed dollars, and the code that calls it."""
    out = {}

    def row(p):
        return out.setdefault(p, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
                                  "unsplit_tokens": 0, "capped": 0, "runs": 0, "apps": 0,
                                  "gpu_hours_wall": 0.0, "gpu_hours_billed": 0.0, "estimated_usd": 0.0,
                                  "billed_usd": 0.0, "code": set()})
    for r in records:
        if "kind" in r:
            continue
        t = row(r["provider"])
        t["calls"] += 1
        t["prompt_tokens"] += r.get("prompt_tokens", 0)
        t["completion_tokens"] += r.get("completion_tokens", 0)
        t["reasoning_tokens"] += r.get("reasoning_tokens") or 0
        t["unsplit_tokens"] += r.get("total_tokens_unsplit") or 0
        t["capped"] += str(r.get("status", "")).startswith("length")
        t["estimated_usd"] += r.get("usd", 0.0)
        t["billed_usd"] += r.get("usd", 0.0)  # token partners bill what their replies count
        t["code"].update(CODE_PATHS.get(r["provider"], []))
    for a in apps(records):
        t = row(a["provider"])
        t["apps"] += 1
        t["runs"] += len(a["runs"])
        t["gpu_hours_wall"] += a["gpu_seconds"] / 3600
        t["gpu_hours_billed"] += (a["billed_gpu_seconds"] or 0) / 3600
        t["estimated_usd"] += a["estimated_usd"] or 0.0
        # The billed cost where Modal has reported it, else the estimate.
        t["billed_usd"] += a["billed_usd"] if a["billed_usd"] is not None else (a["estimated_usd"] or 0.0)
        t["code"].add(a["code"])
    for t in out.values():
        t["code"] = sorted(t["code"])
    return out


def block(records: list) -> str:
    rows = []
    for a in apps(records):
        fns = ", ".join(a["functions"]) or "-"
        when = a["started"][:16].replace("T", " ") + ("" if a["runs"] else " (first billed hour)")
        rows.append(f"| {when} | {a['provider']} | `{a['app_id']}` {a['app_name']} | "
                    f"{fns} | {gpu_cell(a)} | {_hours(a['gpu_seconds'] if a['runs'] else None)} | "
                    f"{_hours(a['billed_gpu_seconds'])} | {_usd(a['estimated_usd'])} | {_usd(a['billed_usd'])} | "
                    f"{a['status']} | {a['purpose']} | `{a['code']}` |")
    tot = []
    for p, t in sorted(totals(records).items()):
        extra = (f" ({t['reasoning_tokens']:,} of them reasoning)" if t["reasoning_tokens"] else "") + \
                (f", {t['unsplit_tokens']:,} not split into in and out" if t["unsplit_tokens"] else "")
        capped = f", {t['capped']} capped at max_tokens" if t["capped"] else ""
        tot.append(f"| {p} | {t['calls']} calls{capped}, {t['runs']} runs in {t['apps']} apps | "
                   f"{t['prompt_tokens']:,} in, {t['completion_tokens']:,} out{extra} | {t['gpu_hours_wall']:.3f} h wall, {t['gpu_hours_billed']:.3f} h "
                   f"billed | {_usd(t['estimated_usd'])} | {_usd(t['billed_usd'])} | "
                   + ", ".join(f"`{c}`" for c in t["code"]) + " |")
    return (BLOCK_START + "\n\n## Compute runs\n\n"
            "One row per app on a compute platform. Wall GPU-hours are the recorder's: the seconds each remote call "
            "took, timed on this machine (queueing and start-up included), times the GPU count. Billed GPU-hours are "
            "derived from the billed GPU cost divided by the listed price per second. The estimate counts GPU time "
            "only; the billed cost is the platform's own figure for every resource (GPU, CPU, memory), written by "
            "`entry/providers/modal_billing.py`.\n\n"
            "| Started (UTC) | Provider | App | Functions | GPU | GPU-hours (wall) | GPU-hours (billed) | "
            "Estimated (USD) | Billed (USD) | Status | Purpose | Code |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n"
            + "".join(r + "\n" for r in rows)
            + "\n## Totals per platform\n\nFrom every record in the .calls.jsonl. For token partners the spend is "
            "the estimate from listed prices; for compute it is the billed cost where the platform has reported it, "
            "else the estimate. Rewrite with `python entry/providers/modal_billing.py summary`.\n\n"
            "| Provider | Use | Tokens | GPU-hours | Estimated (USD) | Spend (USD) | Code |\n"
            "|---|---|---|---|---|---|---|\n" + "".join(r + "\n" for r in tot) + "\n" + BLOCK_END + "\n")


def render(path: str) -> None:
    """Rewrite the generated block (compute apps and totals) from the .calls.jsonl, keeping the token table. The
    records are read under the ledger file's lock, so two runs that end together cannot write a stale block."""
    def change(text: str) -> str:
        text_block = block(read_calls(path))
        if not text:
            text = INTRO + HEADER
        if BLOCK_START in text:
            head = text.split(BLOCK_START, 1)[0]
            tail = text.split(BLOCK_END, 1)[1] if BLOCK_END in text else ""
            tail = tail[1:] if tail.startswith("\n") else tail
        else:
            head, tail = text, ""
        return head.rstrip("\n") + "\n\n" + text_block + tail
    _rewrite(path, change)


class Ledger:
    def __init__(self, path: str, purpose: str):
        check_purpose(purpose)
        self.path = path
        self.calls_path = path + ".calls.jsonl"
        self.purpose = purpose
        self.totals = {}
        self._lock = threading.Lock()

    def call(self, provider: str, model: str, prompt_tokens: int, completion_tokens: int, usd: float,
             status: str, reasoning_tokens: int | None = None, **extra) -> None:
        """One request. reasoning_tokens (part of completion_tokens) is written when the reply reported it;
        extra keys (plain JSON values) go into the row as they are."""
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "provider": provider, "model": model,
               "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "usd": round(usd, 9),
               "status": status, "purpose": self.purpose, **extra}
        if reasoning_tokens is not None:
            row["reasoning_tokens"] = int(reasoning_tokens)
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
            _rewrite(self.path, lambda text: _insert_token_rows(text, rows))
        self.totals = {}
