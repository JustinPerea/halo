"""Strength words for feeling levels. No sentences are built here; wording belongs to the note builder."""
from __future__ import annotations

from .feelings import FEELINGS  # noqa: F401  (re-exported for callers that list feelings)

BAND_ORDER = ("none", "slight", "mild", "moderate", "strong")

# A strength within this distance below a band's lower edge still reads as that band, so float noise from
# the fade arithmetic (for example 0.35 - 1e-12) does not drop a value into the band beneath.
EDGE_TOLERANCE = 1e-9


def strength(level: float, home: float) -> float:
    """How far a level sits above its home, never below 0.

    The rules only kick feelings upward and fade them toward home, so a level below home does not arise;
    the max with 0 is a guard, not a feature.
    """
    return max(0.0, level - home)


def band_index(word: str) -> int:
    return BAND_ORDER.index(word)


def word(strength_value: float, values: dict) -> str:
    """The band word for a strength. Each band includes its lower edge, within EDGE_TOLERANCE."""
    bands = values["bands"]
    for name in reversed(BAND_ORDER):
        if strength_value >= bands[name] - EDGE_TOLERANCE:
            return name
    return BAND_ORDER[0]


def in_note(states: dict, person, values: dict) -> list:
    """The (feeling, word, target) tuples a note may mention, strongest first.

    Only feelings at "slight" or above are listed, ties are broken by feeling name, and at most
    max_in_note are returned. Numbers never appear in the result.
    """
    rows = []
    for f, st in states.items():
        s = strength(st.level, person.home[f])
        w = word(s, values)
        if w != "none":
            rows.append((-round(s, 9), f, w, st.target))
    rows.sort(key=lambda r: (r[0], r[1]))
    return [(f, w, t) for _, f, w, t in rows[: values["max_in_note"]]]
