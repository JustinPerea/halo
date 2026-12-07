"""Turns events into feeling levels and feeling levels into strength words."""
from __future__ import annotations

import json
import os

VALUES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "values.json")


def v1_values(values: dict) -> dict:
    """A copy of values without the note v2 block: notes as data-1 and data-2 wrote them (every feeling at slight
    or above, up to max_in_note, and the newest memories). The pilot's label sets were drawn on these."""
    return {k: v for k, v in values.items() if k != "note"}


def load_values(path: str | None = None) -> dict:
    """Read the values file (the packaged one by default) into a dict."""
    with open(path or VALUES_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)
