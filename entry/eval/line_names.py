"""How often lines open with the listener's full name (report only; no line is dropped for it).

Both writers of the first label set 2 opened most lines with the listener's full name ("Clara Dunn, the tap's
..."), the way the item's ask named them (Dec 6). The count is reported for every set of lines: the eval's,
the training data's and the label sets'.
"""
from __future__ import annotations

import re

_LEAD = re.compile(r"^[\s\"'“”‘’(\[*_-]+")


def opens_with_full_name(line: str, name: str) -> bool:
    """Whether the line begins with the full name, ignoring case and any opening quote marks or spaces."""
    if not name or not line:
        return False
    text = _LEAD.sub("", line)
    if not text.lower().startswith(name.lower()):
        return False
    rest = text[len(name):]
    return not rest or not (rest[0].isalnum() or rest[0] in "'’")


def full_name_openers(items: list, lines: list) -> dict:
    """{"lines", "opens_with_full_name", "share"} over the lines whose item names a listener.

    lines are rows with item_id and line; items carry "listener" (tools/make_items.py)."""
    listener = {it["item_id"]: it.get("listener") for it in items}
    n = hits = 0
    for r in lines:
        name = listener.get(r["item_id"])
        if not name:
            continue
        n += 1
        hits += opens_with_full_name(r.get("line") or "", name)
    return {"lines": n, "opens_with_full_name": hits, "share": round(hits / n, 4) if n else 0.0}
