"""Feeling levels: how events kick them upward and how time fades them toward home.

All levels run from 0 to 1. Every function is deterministic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Optional

from .rng import Draws

FEELINGS = ("happiness", "sadness", "stress", "irritation", "guilt", "shame", "pride")

# Two kick amounts that differ by less than this count as tied when choosing a feeling's target.
# It only guards float noise, so a tie built from exact arithmetic is not broken by rounding error.
TIE_TOLERANCE = 1e-12


def _check_unit(name: str, x: float, lo: float = 0.0, hi: float = 1.0) -> None:
    if not (lo <= x <= hi):  # written as a positive check so NaN is rejected
        raise ValueError(f"{name} must be in {lo}..{hi}, got {x!r}")


def clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def fade(level: float, home: float, half_life_hours: float, hours: float) -> float:
    """Move a level toward its home: home + (level - home) * 0.5 ** (hours / half_life_hours)."""
    if not (hours >= 0):
        raise ValueError(f"hours must be >= 0, got {hours!r}")
    if not (half_life_hours > 0):
        raise ValueError(f"half_life_hours must be > 0, got {half_life_hours!r}")
    return home + (level - home) * 0.5 ** (hours / half_life_hours)


def kick(level: float, share: float) -> float:
    """Jump upward by a share of the room above the level. The result stays in 0..1."""
    _check_unit("level", level)
    if not (share >= 0):
        raise ValueError(f"share must be >= 0, got {share!r}")
    return level + (1.0 - level) * min(1.0, share)


@dataclass(frozen=True)
class Rating:
    """The fixed rating form of one event as it bears on one character."""
    importance: float
    goal_bearing: float
    blame_self: float
    blame_other: float
    harm_to_other: float
    uncertainty: float

    def __post_init__(self):
        _check_unit("importance", self.importance)
        _check_unit("goal_bearing", self.goal_bearing, -1.0, 1.0)
        _check_unit("blame_self", self.blame_self)
        _check_unit("blame_other", self.blame_other)
        _check_unit("harm_to_other", self.harm_to_other)
        _check_unit("uncertainty", self.uncertainty)


@dataclass(frozen=True)
class Person:
    """One character's per-feeling constants, shame proneness and likes by event kind."""
    name: str
    home: Mapping[str, float]
    half_life_hours: Mapping[str, float]
    reactivity: Mapping[str, float]
    shame_proneness: float
    likes: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        for table in (self.home, self.half_life_hours, self.reactivity):
            missing = [f for f in FEELINGS if f not in table]
            if missing:
                raise ValueError(f"person {self.name!r} lacks feelings {missing}")
        for f in FEELINGS:
            _check_unit(f"home[{f}]", self.home[f])
            if not (self.half_life_hours[f] > 0):
                raise ValueError(f"half_life_hours[{f}] must be > 0")
            if not (self.reactivity[f] >= 0):
                raise ValueError(f"reactivity[{f}] must be >= 0")
        _check_unit("shame_proneness", self.shame_proneness)
        for kind, like in self.likes.items():
            _check_unit(f"like[{kind}]", like, -0.5, 0.5)

    def like(self, kind: str) -> float:
        return self.likes.get(kind, 0.0)


@dataclass(frozen=True)
class Event:
    """Something that happened hours_before_scene hours before the scene, about target (an opaque id)."""
    hours_before_scene: float
    kind: str
    rating: Rating
    target: Optional[str] = None

    def __post_init__(self):
        if not (self.hours_before_scene >= 0) or math.isinf(self.hours_before_scene):
            raise ValueError(f"hours_before_scene must be finite and >= 0, got {self.hours_before_scene!r}")


@dataclass(frozen=True)
class FeelingState:
    """A feeling's level at the scene, its target, and its cause: the index (in the events as given) of the event
    whose kick still counts most at scene time, the same event that names the target; None with no kick."""
    level: float
    target: Optional[str]
    cause: Optional[int] = field(default=None, compare=False)  # an index into the events as given, so not compared


def person_from_seed(draws: Draws, name: str, values: dict, kinds=()) -> Person:
    """Draw a Person from the person_spread in the values file, each draw on its own path that includes the name,
    so two people drawn from one Draws differ.

    Likes are drawn for the event kinds given in `kinds`; a kind not listed reads as a like of 0.
    """
    spread = values["person_spread"]
    home, half_life, reactivity = {}, {}, {}
    for f in FEELINGS:
        r = spread["reactivity"]
        reactivity[f] = draws.uniform(r["lo"], r["hi"], "person", name, "reactivity", f)
        h = spread["half_life_hours"]
        half_life[f] = draws.uniform(h["lo"], h["hi"], "person", name, "half_life_hours", f)
        hm = spread["home"]
        jitter = draws.uniform(hm["jitter_lo"], hm["jitter_hi"], "person", name, "home", f)
        home[f] = clip(values["feelings"][f]["home"] + jitter, hm["clip_lo"], hm["clip_hi"])
    sp = spread["shame_proneness"]
    shame = draws.uniform(sp["lo"], sp["hi"], "person", name, "shame_proneness")
    lk = spread["like"]
    likes = {k: draws.uniform(lk["lo"], lk["hi"], "person", name, "like", k) for k in kinds}
    return Person(name=name, home=home, half_life_hours=half_life, reactivity=reactivity,
                  shame_proneness=shame, likes=likes)


def event_kicks(rating: Rating, person: Person, kind: str, values: dict) -> dict:
    """Kick size K per feeling before reactivity. Feelings whose K is 0 are left out.

    The felt value v is the goal bearing scaled by the person's like of the kind, clipped to -1..1.
    Each feeling has one row of v, blame, harm and uncertainty; K is importance times the row, capped at k_max.
    """
    k_max = values["k_max"]
    v = clip(rating.goal_bearing * (1.0 + person.like(kind)), -1.0, 1.0)
    v_plus = max(0.0, v)
    v_minus = max(0.0, -v)
    s = person.shame_proneness
    rows = {
        "happiness": v_plus,
        "pride": v_plus * rating.blame_self,
        "sadness": v_minus * (1.0 - rating.blame_other),
        "irritation": v_minus * rating.blame_other,
        "stress": v_minus * (0.5 + 0.5 * rating.uncertainty),
        "guilt": rating.harm_to_other * rating.blame_self * (1.0 - s),
        "shame": rating.harm_to_other * rating.blame_self * s,
    }
    out = {}
    for f in FEELINGS:
        k = min(k_max, rating.importance * rows[f])
        if k > 0:
            out[f] = k
    return out


def levels_at_scene(person: Person, events, values: dict) -> dict:
    """Feeling levels and targets at the scene.

    Every feeling starts at home at the time of the earliest event. Events are applied oldest first: fade for
    the hours since the previous step, then kick by min(1, reactivity * K). After the last event the levels fade
    to the scene. A feeling's target is the target of the event whose kick still contributes most at scene time
    (the jump it made times 0.5 ** (hours_before_scene / half_life_hours)); on a tie the more recent event wins,
    and with no kick the target is None. That event is also the feeling's cause (its index in `events`). Events with equal times are applied in the order given.
    """
    ordered = sorted(enumerate(events), key=lambda ie: -ie[1].hours_before_scene)
    clock = ordered[0][1].hours_before_scene if ordered else 0.0
    level = {f: person.home[f] for f in FEELINGS}
    best_amount = {f: None for f in FEELINGS}  # largest remaining amount seen so far
    target = {f: None for f in FEELINGS}
    cause = {f: None for f in FEELINGS}
    for index, ev in ordered:
        dt = clock - ev.hours_before_scene
        for f in FEELINGS:
            level[f] = fade(level[f], person.home[f], person.half_life_hours[f], dt)
        clock = ev.hours_before_scene
        for f, k in event_kicks(ev.rating, person, ev.kind, values).items():
            before = level[f]
            level[f] = kick(before, min(1.0, person.reactivity[f] * k))
            jump = level[f] - before
            amount = jump * 0.5 ** (ev.hours_before_scene / person.half_life_hours[f])
            if best_amount[f] is None or amount >= best_amount[f] - TIE_TOLERANCE:
                target[f] = ev.target
                cause[f] = index
            best_amount[f] = amount if best_amount[f] is None else max(best_amount[f], amount)
    out = {}
    for f in FEELINGS:
        final = fade(level[f], person.home[f], person.half_life_hours[f], clock)
        out[f] = FeelingState(final, target[f], cause[f])
    return out
