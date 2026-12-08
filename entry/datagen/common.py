"""Small helpers for the data pipeline: files, settings, reading JSON out of a model's reply, cleaning a line."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = os.path.dirname(HERE)
if ENTRY not in sys.path:
    sys.path.insert(0, ENTRY)

PROMPTS_PATH = os.path.join(HERE, "prompts.json")
SETTINGS_PATH = os.path.join(HERE, "settings.json")
FILTER_PATH = os.path.join(HERE, "filter_settings.json")


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, data) -> None:
    """Written beside the target and moved into place, so a stopped run never leaves half a file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), prefix=".", suffix=".part")
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl(path: str) -> list:
    """Rows of a JSON-lines file. A last line cut off by a killed run is left out; a bad line elsewhere stops."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    rows = []
    for n, x in enumerate(lines, 1):
        if not x.strip():
            continue
        try:
            rows.append(json.loads(x))
        except ValueError:
            if n >= len(lines) - 1:  # the last line, possibly cut off
                break
            raise SystemExit(f"line {n} of {path} is not whole JSON")
    return rows


def append_jsonl(path: str, rows: list) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def write_jsonl(path: str, rows: list) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), prefix=".", suffix=".part")
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows))
    os.replace(tmp, path)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fill(template: str, **marks) -> str:
    """Replace <<name>> marks. A mark with no value is an error, so a prompt is never sent half filled."""
    def sub(m):
        key = m.group(1)
        if key not in marks:
            raise KeyError(f"no value for <<{key}>>")
        return str(marks[key])
    return re.sub(r"<<([a-z_]+)>>", sub, template)


_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def json_from_reply(text: str):
    """The JSON value in a reply: a reasoning block and a code fence are taken off; then the whole text is read as
    JSON, or else the first [ or { from which a JSON array or object decodes. Prose before the value may hold a
    bank mark such as {other} or {listener}, which is skipped (seen with Kimi K3.1 Pro in the teacher trial).
    Raises ValueError when there is none."""
    t = _THINK.sub("", text or "").strip()
    t = _FENCE.sub("", t).strip()
    try:
        value = json.loads(t)
        if isinstance(value, (list, dict)):
            return value
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    error = None
    for i, ch in enumerate(t):
        if ch not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(t, i)
        except ValueError as e:
            error = error or e
            continue
        if isinstance(value, (list, dict)):
            return value
    if error is None:
        raise ValueError("the reply holds no JSON array or object")
    raise ValueError(f"no JSON array or object decodes from the reply (first error: {error})")


QUOTE_PAIRS = (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"))
DOUBLE_MARKS = '"“”'


def clean_line(text: str) -> str:
    """Surrounding space and one pair of quote marks around the whole line taken off (double marks stay when
    more double marks sit inside)."""
    t = (text or "").strip()
    for left, right in QUOTE_PAIRS:
        if len(t) >= 2 and t[0] == left and t[-1] == right:
            inner = t[1:-1]
            if left in DOUBLE_MARKS and any(m in inner for m in DOUBLE_MARKS):
                return t
            return inner.strip()
    return t


SERVICES = {"baseten": "Baseten", "nebius": "Nebius Token Factory", "openrouter": "OpenRouter", "mock": "mock"}


def source_name(provider: str, model: str) -> str:
    """How a generating model is named in the manifest: "<service>: <model>"."""
    return f"{SERVICES.get(provider, provider)}: {model}"


def resolve_teacher(settings: dict, use: str | None = None, lines_use: str | None = None) -> dict:
    """settings with teacher.provider and teacher.model set from teacher.hosts[use] (default teacher.use): the model
    that drafts the banks; and teacher.lines_provider and teacher.lines_model from teacher.hosts[lines_use] (default
    teacher.lines_use, else the bank's host): the model that writes the candidate lines, the writer.
    Refuses an unknown host and a model that is the filter's, so neither model is the filter."""
    t = settings["teacher"]
    use = use or t["use"]
    lines_use = lines_use or t.get("lines_use") or use
    for name in (use, lines_use):
        if name not in t["hosts"]:
            raise ValueError(f"unknown teacher host {name!r}; settings.json teacher.hosts has {sorted(t['hosts'])}")
        if t["hosts"][name]["model"] == settings["filter"]["model"]:
            raise ValueError(f"the teacher {t['hosts'][name]['model']} is the filter's model; keep the two apart")
    host, writer = t["hosts"][use], t["hosts"][lines_use]
    out = dict(settings)
    out["teacher"] = {**t, "use": use, "provider": host["provider"], "model": host["model"],
                      "lines_use": lines_use, "lines_provider": writer["provider"], "lines_model": writer["model"]}
    return out
