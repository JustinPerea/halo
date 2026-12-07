"""Scenes: a speaker, a listener, a place, a topic, and a cluster of rated events behind the speaker's mood.

Everything comes from a seed through named draw paths that start with the seed alone, so a seed gives the same
scene whatever else was generated before it. All text comes from the bank; this file only picks and arranges.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

from .bank import rating_of
from .feelings import FEELINGS, Event, Person, levels_at_scene, person_from_seed
from .rng import Draws
from .words import in_note, strength, word


@dataclass(frozen=True)
class Scene:
    """One scene. `events` and `memories` line up and run oldest first. `names` maps person id to name."""
    seed: int
    namespace: str
    speaker: dict
    listener: dict
    place: dict
    topic: dict
    person: Person
    events: tuple
    memories: tuple
    names: dict


def namespace_range(namespace: str, values: dict) -> tuple:
    """(start, end) of a namespace, end excluded. Raises ValueError for an unknown namespace."""
    splits = values["splits"]
    if namespace == "about" or namespace not in splits:
        raise ValueError(f"unknown namespace {namespace!r}; known: {sorted(k for k in splits if k != 'about')}")
    sp = splits[namespace]
    return sp["start"], sp["end"]


def check_namespace(seed: int, namespace: str, bank: dict, values: dict) -> None:
    """Raise ValueError unless the seed is inside the namespace's range and the bank's partition fits it."""
    start, end = namespace_range(namespace, values)
    if not (start <= seed < end):
        raise ValueError(f"seed {seed} is outside namespace {namespace!r} [{start}, {end})")
    need = values["splits"][namespace]["partition"]
    if need != "any" and bank["partition"] != need:
        raise ValueError(f"namespace {namespace!r} needs a {need!r} bank, got {bank['partition']!r}")


def _episode_end_hours(rng, mixture) -> float:
    """Hours before the scene at which an episode ends, drawn from a weighted mixture of ranges."""
    part = rng.choices(mixture, weights=[m["weight"] for m in mixture])[0]
    return rng.uniform(part["lo"], part["hi"])


def _draw_events(draws: Draws, bank: dict, speaker: dict, listener: dict, spread: dict) -> list:
    """Draw episodes and their events. Returns (hours_before, episode, index, kind, target_id) rows, unsorted."""
    kinds = bank["kinds"]
    people_ids = [p["id"] for p in bank["people"]]
    others = [i for i in people_ids if i not in (speaker["id"], listener["id"])]
    tw = spread["target_weights"]
    gap = spread["gap_minutes"]
    per = spread["events_per_episode"]
    n_eps = draws.rng("scene", "episode_count").choices(
        range(len(spread["episode_count_weights"])), weights=spread["episode_count_weights"])[0]
    rows = []
    for e in range(n_eps):
        shape = draws.rng("scene", "episode", e, "shape")
        count = shape.randint(per["lo"], per["hi"])
        end = _episode_end_hours(shape, spread["episode_end_hours"])
        # Walk back from the episode's last event: each earlier event is a random gap further in the past.
        back = 0.0
        for j in range(count - 1, -1, -1):
            if j < count - 1:
                back += shape.uniform(gap["lo"], gap["hi"]) / 60.0
            kind = draws.choice(kinds, "scene", "episode", e, "event", j, "kind")
            target = None
            if kind["about"] == "other":
                trng = draws.rng("scene", "episode", e, "event", j, "target")
                pick = trng.choices(["listener", "other", "none"],
                                    weights=[tw["listener"], tw["other"], tw["none"]])[0]
                if pick == "none":  # a kind about another person always has someone; redraw among people
                    pick = trng.choices(["listener", "other"], weights=[tw["listener"], tw["other"]])[0]
                target = listener["id"] if pick == "listener" else trng.choice(others)
            rows.append((end + back, e, j, kind, target))
    return rows


def scene_from_seed(seed: int, namespace: str, bank: dict, values: dict) -> Scene:
    """Build the scene for a seed. Raises ValueError for a seed outside the namespace or a wrong-partition bank."""
    check_namespace(seed, namespace, bank, values)
    spread = values["scene_spread"]
    draws = Draws(seed)
    speaker, listener = draws.sample(bank["people"], 2, "scene", "people")
    place = draws.choice(bank["places"], "scene", "place")
    topic = draws.choice(bank["topics"], "scene", "topic")
    names = {p["id"]: p["name"] for p in bank["people"]}
    person = person_from_seed(draws, speaker["id"], values, kinds=[k["id"] for k in bank["kinds"]])
    rows = _draw_events(draws, bank, speaker, listener, spread)
    rows.sort(key=lambda r: (-r[0], r[1], r[2]))  # oldest first; equal times keep draw order
    events, memories = [], []
    for hours, e, j, kind, target in rows:
        events.append(Event(hours_before_scene=hours, kind=kind["id"], rating=rating_of(kind), target=target))
        # The same kind of event can happen twice in a scene. Its second memory takes a sentence the scene
        # has not used yet when the kind has one, so the note does not repeat itself word for word.
        told = [m.format(other=names[target]) if target is not None else m for m in kind["memory"]]
        fresh = [m for m in told if m not in memories] or told
        memories.append(draws.choice(fresh, "scene", "episode", e, "event", j, "memory"))
    return Scene(seed=seed, namespace=namespace, speaker=speaker, listener=listener, place=place, topic=topic,
                 person=person, events=tuple(events), memories=tuple(memories), names=names)


def levels(scene: Scene, values: dict) -> dict:
    """Feeling states (level and target) of the speaker at the scene."""
    return levels_at_scene(scene.person, scene.events, values)


def words(scene: Scene, values: dict) -> dict:
    """The band word of every feeling, "none" included."""
    states = levels(scene, values)
    return {f: word(strength(states[f].level, scene.person.home[f]), values) for f in FEELINGS}


def noted(scene: Scene, values: dict) -> list:
    """The (feeling, band, target id) tuples a note would mention, strongest first."""
    return in_note(levels(scene, values), scene.person, values)


def causes(scene: Scene, values: dict) -> dict:
    """Each feeling's cause: the index into scene.events (and scene.memories) of the event that counts most for
    it at the scene, or None when no event moved it."""
    return {f: st.cause for f, st in levels(scene, values).items()}


def target_name(scene: Scene, target_id: Optional[str]) -> Optional[str]:
    return None if target_id is None else scene.names[target_id]


def pair_from_seed(seed: int, namespace: str, bank: dict, values: dict):
    """Two scenes that differ only in the speaker's reactivity: the low end of the spread in one, the high end
    in the other. Returns (low, high), or None when both give the same noted list (no counterfactual to show).
    Under note v2 (values "note") it is also None when the two copies show different feelings or the same
    feeling with a different cause, since their notes would then differ in what the speaker remembers too."""
    base = scene_from_seed(seed, namespace, bank, values)
    r = values["person_spread"]["reactivity"]
    low = replace(base, person=replace(base.person, reactivity={f: r["lo"] for f in FEELINGS}))
    high = replace(base, person=replace(base.person, reactivity={f: r["hi"] for f in FEELINGS}))
    a, b = noted(low, values), noted(high, values)
    if a == b:
        return None
    if values.get("note"):
        shown_a, shown_b = [f for f, _w, _t in a], [f for f, _w, _t in b]
        if sorted(shown_a) != sorted(shown_b):
            return None
        ca, cb = causes(low, values), causes(high, values)
        if any(ca[f] != cb[f] for f in shown_a):
            return None
    return low, high
