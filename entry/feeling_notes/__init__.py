"""Turns events into feeling levels and feeling levels into strength words."""
from __future__ import annotations

import json
import os

VALUES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "values.json")


def load_values(path: str | None = None) -> dict:
    """Read the values file (the packaged one by default) into a dict."""
    with open(path or VALUES_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)
