"""Reads the feeling and strength word out of a training row's briefing note (the Feel block)."""
from __future__ import annotations

import json
import os
import re

_BANK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval", "heldout_bank.json")
_ROW = re.compile(r"^(\w+) (.+?) aimed at ")
_LISTENER = re.compile(r"Say exactly one line out loud to (.+?), and keep")


def load_tables(path: str = _BANK) -> dict:
    """Inverted phrase tables from the held-out bank: {"phrase": {text: feeling}, "band": {word: band}, "none": str}."""
    with open(path, encoding="utf-8") as f:
        bank = json.load(f)
    return {"phrase": {v: k for k, v in bank["feel_phrases"].items()},
            "band": {v: k for k, v in bank["band_words"].items()},
            "none": bank["feel_none"], "heading": bank["headings"]["feel"]}


def _feel_block(user_text: str, heading: str) -> list:
    lines = user_text.split("\n")
    if heading not in lines:
        raise ValueError("no Feel block")
    out = []
    for line in lines[lines.index(heading) + 1:]:
        if not line.strip():
            break
        out.append(line)
    return out


def parse_feel(user_text: str, tables: dict) -> tuple:
    """(feeling, strength word, listener) of the first (strongest) Feel row; ("none", "none", listener) for the
    no-feeling sentence. Raises ValueError when the block does not match the bank's template."""
    block = _feel_block(user_text, tables["heading"])
    listener = _LISTENER.search(user_text)
    listener = listener.group(1) if listener else None
    if block == [tables["none"]]:
        return "none", "none", listener
    m = _ROW.match(block[0]) if block else None
    if not m or m.group(1) not in tables["band"] or m.group(2) not in tables["phrase"]:
        raise ValueError(f"Feel row does not match the template: {block[:1]!r}")
    return tables["phrase"][m.group(2)], tables["band"][m.group(1)], listener
