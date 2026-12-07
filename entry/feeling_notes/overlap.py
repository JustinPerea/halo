"""Overlap between two sets of scenes, measured on the parts that vary and not on the shared template.

Every note shares the template: the headings, the feeling nouns, the band words, the aim phrases and the fixed
prompt. Those are the same in every bank on purpose, so counting them would make every pair of notes look alike.
What varies from scene to scene is the people, the place, the topic, the events behind the mood, and the
strengths the rules give. This module measures overlap on those parts, three ways:

1. Bank strings. The content strings of two banks (names, roles, places, topic lines, memory sentences), exact
   and near (character 5-gram Jaccard at or above a threshold, after lowercasing and keeping letters only).
2. Scene parts. For each part (speaker, listener, place, topic, event kinds, strength pattern), how many
   scenes of one set share that part's value with some scene of the other set, and how many share all of them.
3. Note content. The note with its feeling section and headings taken out, as word 4-grams: the largest
   Jaccard of each scene of one set with any scene of the other, and how many reach a threshold.

The strength pattern (which feelings a note states, at which words) is the label space. It is expected to
repeat between any two large sets, and is reported so the reader can see that, not as a leak.
"""
from __future__ import annotations

import re
from collections import defaultdict

from .bank import _content_texts
from .note import note_text
from .scenes import noted

NEAR = 0.5          # Jaccard at or above this counts as a near duplicate
CHAR_N = 5          # bank strings: character n-grams
WORD_N = 4          # notes: word n-grams
PARTS = ("speaker", "listener", "place", "topic", "event_kinds", "strengths")


def normal(text: str) -> str:
    """Lowercase, letters and single spaces only."""
    return " ".join(re.findall(r"[a-z]+", text.lower()))


def char_grams(text: str, n: int = CHAR_N) -> frozenset:
    t = normal(text)
    if len(t) <= n:
        return frozenset([t]) if t else frozenset()
    return frozenset(t[i:i + n] for i in range(len(t) - n + 1))


def word_grams(text: str, n: int = WORD_N) -> frozenset:
    w = normal(text).split()
    if len(w) <= n:
        return frozenset([" ".join(w)]) if w else frozenset()
    return frozenset(" ".join(w[i:i + n]) for i in range(len(w) - n + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _best_matches(left: list, right: list) -> list:
    """For each set of grams on the left, the largest Jaccard with any set on the right.

    Candidates are found through an index of grams, so only pairs that share at least one gram are compared.
    """
    index = defaultdict(set)
    for j, grams in enumerate(right):
        for g in grams:
            index[g].add(j)
    best = []
    for grams in left:
        cands = set()
        for g in grams:
            cands |= index.get(g, set())
        best.append(max((jaccard(grams, right[j]) for j in cands), default=0.0))
    return best


def bank_overlap(bank_a: dict, bank_b: dict, near: float = NEAR) -> dict:
    """Shared content strings of two banks: exact, and near by character 5-grams.

    Returns counts and up to ten examples of each, so a report can show what matched.
    """
    a = sorted(set(_content_texts(bank_a)))
    b = sorted(set(_content_texts(bank_b)))
    exact = sorted(set(a) & set(b))
    same_normal = sorted({s for s in a if normal(s) in {normal(t) for t in b}} - set(exact))
    grams_b = [char_grams(t) for t in b]
    best = _best_matches([char_grams(s) for s in a], grams_b)
    near_hits = [(s, round(x, 3)) for s, x in zip(a, best) if x >= near and s not in exact]
    return {"strings_a": len(a), "strings_b": len(b), "exact": len(exact), "exact_examples": exact[:10],
            "same_after_normalising": len(same_normal), "near": len(near_hits),
            "near_examples": sorted(near_hits, key=lambda r: -r[1])[:10], "near_threshold": near}


def scene_parts(scene, values: dict) -> dict:
    """The parts of a scene that vary, as comparable values (text, not ids, so two banks compare by content)."""
    return {
        "speaker": normal(scene.speaker["name"]),
        "listener": normal(scene.listener["name"]),
        "place": normal(scene.place["text"]),
        "topic": tuple(sorted(normal(s) for key in ("belief", "want", "stance") for s in scene.topic[key])),
        "event_kinds": tuple(sorted({normal(m) for m in scene.memories})),
        "strengths": tuple((f, b) for f, b, _ in noted(scene, values)),
    }


def note_content(scene, bank: dict, values: dict) -> str:
    """The note without its headings and without its feeling section: only the text drawn from the bank's
    content (topic lines, cares, talk, memories)."""
    blocks = note_text(scene, bank, values).split("\n\n")
    key_of = {v: k for k, v in bank["headings"].items()}
    keep = []
    for block in blocks:  # a v2 note leaves some headings out, so each block is known by its heading line
        lines = block.split("\n")
        if key_of.get(lines[0]) == "feel":
            continue
        if lines and lines[0] in key_of:
            lines = lines[1:]
        keep += [ln for ln in lines if ln not in (bank["mind_none"], bank["feel_none"])]
    return "\n".join(keep)


def scene_overlap(scenes_a: list, bank_a: dict, scenes_b: list, bank_b: dict, values: dict,
                  near: float = NEAR) -> dict:
    """How many scenes of set A share each varying part with some scene of set B, all parts at once, and the
    note-content near-duplicate count (word 4-grams, Jaccard at or above `near`)."""
    pa = [scene_parts(s, values) for s in scenes_a]
    pb = [scene_parts(s, values) for s in scenes_b]
    per_part = {}
    for part in PARTS:
        values_b = {p[part] for p in pb}
        # A scene with no events has no event kinds and may state no feeling; an empty part is not shared
        # content, so it never counts as a match.
        per_part[part] = sum(1 for p in pa if p[part] != () and p[part] in values_b)
    full_b = {tuple(p[k] for k in PARTS) for p in pb}
    all_parts = sum(1 for p in pa if tuple(p[k] for k in PARTS) in full_b)
    without_strengths_b = {tuple(p[k] for k in PARTS if k != "strengths") for p in pb}
    all_but_strengths = sum(1 for p in pa if tuple(p[k] for k in PARTS if k != "strengths") in without_strengths_b)
    best = _best_matches([word_grams(note_content(s, bank_a, values)) for s in scenes_a],
                         [word_grams(note_content(s, bank_b, values)) for s in scenes_b])
    return {
        "scenes_a": len(scenes_a), "scenes_b": len(scenes_b),
        "sharing_part": per_part,
        "sharing_all_but_strengths": all_but_strengths,
        "sharing_all_parts": all_parts,
        "note_content_near": sum(1 for x in best if x >= near),
        "note_content_max_jaccard": round(max(best, default=0.0), 4),
        "note_content_mean_best_jaccard": round(sum(best) / len(best), 4) if best else 0.0,
        "near_threshold": near,
    }
