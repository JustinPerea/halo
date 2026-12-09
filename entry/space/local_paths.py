"""The one rule for a machine-local path that must not ship: numbers.json and every staged file are checked with it.

The fixed prefixes are joined from parts so this source holds no literal home-directory string, which the
private-name scan reads as a finding. The expanded home directory is added at run time; a pattern that is
only separators is never used.
"""
from __future__ import annotations

import os

_SEPARATORS = "/\\"
FIXED_MARKERS = (
    "/" + "Users" + "/",
    "/" + "home" + "/",
    "/" + "root" + "/",
    "C:" + "\\" + "Users",
    "C:" + "/" + "Users",
    "~/",
    ".cache/" + "halo-vis",
)


def local_path_markers(home: str | None = None) -> tuple[str, ...]:
    """FIXED_MARKERS plus the expanded home directory, with any marker that is only separators dropped."""
    home = os.path.expanduser("~") if home is None else home
    found = list(FIXED_MARKERS)
    if home and home.strip(_SEPARATORS):
        found.append(home)
    return tuple(m for m in dict.fromkeys(found) if m.strip(_SEPARATORS))


def find_local_path(text: str | bytes, home: str | None = None) -> str | None:
    """The first marker present in text, or None."""
    blob = text if isinstance(text, bytes) else text.encode()
    for marker in local_path_markers(home):
        if marker.encode() in blob:
            return marker
    return None
