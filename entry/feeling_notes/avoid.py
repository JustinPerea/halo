"""Words a bank, a line or a dataset row may not use, read at run time from a file made outside the entry.

The file is JSON: {"about": "...", "patterns": ["<regular expression>", ...]}. Its patterns name people and
places the entry must not reuse; they are kept out of this package, so the entry holds none of them. A run puts
the patterns in its values dict under "avoid_patterns"; bank.validate, the filter's plain checks and the build
then refuse any string that matches one.
"""
from __future__ import annotations

import functools
import json
import re


def load(path: str) -> list:
    """The pattern sources in an avoid file. Raises ValueError when the file is not one."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    pats = data.get("patterns") if isinstance(data, dict) else None
    if not isinstance(pats, list) or not pats or not all(isinstance(p, str) and p for p in pats):
        raise ValueError(f"{path}: an avoid file needs a non-empty list of pattern strings under 'patterns'")
    for p in pats:
        re.compile(p)
    return pats


@functools.lru_cache(maxsize=8)
def _compiled(pats: tuple) -> list:
    return [re.compile(p) for p in pats]


def hit(text: str, pats) -> str | None:
    """The first text matched by any pattern, or None."""
    if not pats:
        return None
    for p in _compiled(tuple(pats)):
        m = p.search(text)
        if m:
            return m.group(0)
    return None
