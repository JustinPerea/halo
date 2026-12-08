"""The briefing note: headings and lines picked from the bank, with the feeling section from the rules.

Only the feeling section states a feeling. The note holds no number, level or rule name; the headings, the
band words and the sentences all come from the bank.
"""
from __future__ import annotations

from .rng import Draws
from .scenes import Scene, causes, noted, target_name


def _fill(text: str, scene: Scene) -> str:
    return text.format(listener=scene.listener["name"], place=scene.place["text"])


def _several(draws, strings, spread, *path) -> list:
    """Between lines_per_speaker.lo and .hi distinct strings, picked by seed (fewer if the list is short)."""
    lines = spread["lines_per_speaker"]
    n = draws.randint(lines["lo"], lines["hi"], *path, "count")
    return draws.sample(strings, min(n, len(strings)), *path, "pick")


def feel_lines(scene: Scene, bank: dict, values: dict, rows: list | None = None) -> list:
    """One line per noted feeling, strongest first, or the bank's none sentence. rows, when given, replaces the
    rules' (feeling, band, target) list (the demo sets one feeling's band this way); None means the rules."""
    rows = noted(scene, values) if rows is None else rows
    if not rows:
        return [bank["feel_none"]]
    out = []
    for feeling, band, target in rows:
        name = target_name(scene, target)
        aim = bank["aim"]["at"].format(name=name) if name is not None else bank["aim"]["nobody"]
        out.append(f"{bank['band_words'][band]} {bank['feel_phrases'][feeling]} {aim}")
    return out


def mind_lines(scene: Scene, spread: dict) -> list:
    """The newest memories first, each sentence once, at most mind_events of them.

    When a kind of event repeats more often than it has sentences, two memories read the same. The feelings
    count every event; the note says the sentence once.
    """
    out = []
    for sentence in reversed(scene.memories):
        if sentence not in out:
            out.append(sentence)
        if len(out) == spread["mind_events"]:
            break
    return out


def cause_lines(scene: Scene, values: dict, rows: list) -> list:
    """Note v2's mind section: the memory of each shown feeling's cause, newest first (as v1 orders memories, so
    the order does not tell which feeling is the main one), each sentence once. A note that shows no feeling gets
    the newest memory, so the speaker still has something on their mind."""
    why = causes(scene, values)
    idx = sorted({why[f] for f, _b, _t in rows if why[f] is not None}, reverse=True)
    out = []
    for i in idx:
        if scene.memories[i] not in out:
            out.append(scene.memories[i])
    if not rows and scene.memories:
        out.append(scene.memories[-1])
    return out


def note_text(scene: Scene, bank: dict, values: dict, rows: list | None = None) -> str:
    """The note: the bank's headings in the bank's order, each followed by its lines.

    v1 (no "note" block in values): all seven headings, every feeling at slight or above, the newest memories.
    v2 (values "note"): only the headings in note.sections; the main feeling and at most one weaker one, each
    with the memory of its cause; the request only in a seeded share (note.want_share) of notes."""
    draws = Draws(scene.seed)
    spread = values["scene_spread"]
    v2 = values.get("note")
    if v2:
        rows = noted(scene, values) if rows is None else rows
        spread = dict(spread, lines_per_speaker=v2["lines_per_speaker"])
    topic, speaker = scene.topic, scene.speaker
    lines = {
        "believe": [_fill(draws.choice(topic["belief"], "note", "believe"), scene)],
        "want": [_fill(draws.choice(topic["want"], "note", "want"), scene)],
        "care": _several(draws, speaker["cares"], spread, "note", "care"),
        "stand": [_fill(draws.choice(topic["stance"], "note", "stand"), scene)],
        "feel": feel_lines(scene, bank, values, rows),
        "talk": _several(draws, speaker["talk"], spread, "note", "talk"),
        "mind": (cause_lines(scene, values, rows) if v2 else mind_lines(scene, spread)) or [bank["mind_none"]],
    }
    show = list(bank["headings"])
    if v2:
        show = [k for k in show if k in v2["sections"]]
        if "want" in show and draws.rng("note", "want", "shown").random() >= v2["want_share"]:
            show.remove("want")
    blocks = []
    for key in show:  # the bank's own order
        blocks.append("\n".join([bank["headings"][key], *lines[key]]))
    return "\n\n".join(blocks)


def prompt_messages(scene: Scene, bank: dict, values: dict, rows: list | None = None) -> list:
    """The chat messages for a scene: the fixed system text, then the note and the ask."""
    ask = bank["fixed_prompt"]["ask"].format(listener=scene.listener["name"])
    return [
        {"role": "system", "content": bank["fixed_prompt"]["system"]},
        {"role": "user", "content": note_text(scene, bank, values, rows) + "\n\n" + ask},
    ]
