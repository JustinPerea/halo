"""The text bank: one JSON file that holds every string a note or a prompt can contain.

The code never writes a sentence. It picks strings from a bank and joins them, so the words of a note can be
reviewed, swapped or kept apart between training and test banks without touching code.

A bank is checked once, on load, so that a bad file fails early with a message that names the first problem.
"""
from __future__ import annotations

import json
import re
import string

from . import load_values
from .feelings import FEELINGS, Rating
from .words import BAND_ORDER

PARTITIONS = ("train", "heldout", "pilot")
HEADINGS = ("believe", "want", "care", "stand", "feel", "talk", "mind")
MIN_COUNTS = {"people": 8, "places": 6, "topics": 8, "kinds": 16}
RATING_KEYS = ("I", "g", "blame_self", "blame_other", "h", "u")
ABOUT = ("other", "self", "nobody")

# Parts of a bank that form the shared template. They are the same in every bank, so they are left out
# when two banks are compared for overlap.
TEMPLATE_PARTS = ("headings", "feel_phrases", "band_words", "aim", "feel_none", "mind_none",
                  "fixed_prompt")


def feel_phrase_problem(phrase: str, rule: dict, band_words=frozenset()) -> str | None:
    """Why a feeling phrase breaks values.json's feel_phrase_rule, or None. Words are matched whole, any case."""
    words = re.findall(r"[a-z]+", phrase.lower())
    if words and words[0] in rule.get("articles", []):
        return f"opens with {words[0]!r}"
    hits = [w for w in words if w in rule.get("intensity_words", []) or w in band_words]
    if hits:
        return f"holds a word that states strength ({hits[0]!r})"
    return None


def rating_of(kind: dict) -> Rating:
    """The fixed Rating of an event kind, built from the short keys used in the bank file."""
    r = kind["rating"]
    return Rating(importance=r["I"], goal_bearing=r["g"], blame_self=r["blame_self"],
                  blame_other=r["blame_other"], harm_to_other=r["h"], uncertainty=r["u"])


def _fail(where: str, message: str):
    raise ValueError(f"bank: {where}: {message}")


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _string(value, where: str, allowed=()) -> str:
    """A non-empty string with no digit and no placeholder outside `allowed`."""
    if not isinstance(value, str) or not value.strip():
        _fail(where, "must be a non-empty string")
    if re.search(r"\d", value):
        _fail(where, f"contains a digit: {value!r}")
    if "{{" in value or "}}" in value:
        _fail(where, f"escaped braces are not allowed: {value!r}")
    try:
        parsed = list(string.Formatter().parse(value))
    except ValueError as exc:
        _fail(where, f"bad braces ({exc}): {value!r}")
    for _, field, spec, conv in parsed:
        if field is None:
            continue
        if field not in allowed or spec or conv:
            _fail(where, f"unknown placeholder {{{field}}} (allowed: {sorted(allowed)}): {value!r}")
    return value


def _strings(value, where: str, allowed=(), minimum: int = 1) -> list:
    if not isinstance(value, list) or len(value) < minimum:
        _fail(where, f"must be a list of at least {minimum} string(s)")
    return [_string(v, f"{where}[{i}]", allowed) for i, v in enumerate(value)]


def _records(bank: dict, key: str) -> list:
    rows = bank.get(key)
    if not isinstance(rows, list):
        _fail(key, "must be a list")
    if len(rows) < MIN_COUNTS[key]:
        _fail(key, f"needs at least {MIN_COUNTS[key]} entries, has {len(rows)}")
    seen = set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            _fail(f"{key}[{i}]", "must be an object")
        rid = row.get("id")
        if not isinstance(rid, str) or not rid:
            _fail(f"{key}[{i}].id", "must be a non-empty string")
        if rid in seen:
            _fail(f"{key}[{i}].id", f"duplicate id {rid!r}")
        seen.add(rid)
    return rows


def _keys(obj, where: str, expected) -> None:
    if not isinstance(obj, dict):
        _fail(where, "must be an object")
    if sorted(obj) != sorted(expected):
        _fail(where, f"keys must be exactly {list(expected)}, got {sorted(obj)}")


def validate(bank: dict, values: dict | None = None) -> dict:
    """Check a bank dict and return it. Raises ValueError naming the first problem found."""
    values = values or load_values()
    if not isinstance(bank, dict):
        _fail("top level", "must be an object")
    if not isinstance(bank.get("about"), str) or not bank["about"].strip():
        _fail("about", "must be a non-empty string")
    if bank.get("partition") not in PARTITIONS:
        _fail("partition", f"must be one of {PARTITIONS}")

    for i, p in enumerate(_records(bank, "people")):
        w = f"people[{i}]"
        _string(p.get("name"), w + ".name")
        _string(p.get("role"), w + ".role")
        _strings(p.get("cares"), w + ".cares")
        _strings(p.get("talk"), w + ".talk")
    names = [p["name"] for p in bank["people"]]
    if len(set(names)) != len(names):
        _fail("people", "two people share a name")

    for i, p in enumerate(_records(bank, "places")):
        _string(p.get("text"), f"places[{i}].text")

    for i, t in enumerate(_records(bank, "topics")):
        for key in ("belief", "want", "stance"):
            _strings(t.get(key), f"topics[{i}].{key}", ("listener", "place"))

    for i, k in enumerate(_records(bank, "kinds")):
        w = f"kinds[{i}]"
        if k.get("about") not in ABOUT:
            _fail(w + ".about", f"must be one of {ABOUT}")
        _keys(k.get("rating"), w + ".rating", RATING_KEYS)
        for key, x in k["rating"].items():
            if not _is_number(x):
                _fail(f"{w}.rating.{key}", "must be a number")
        try:
            rating_of(k)
        except ValueError as exc:
            _fail(w + ".rating", str(exc))
        memories = _strings(k.get("memory"), w + ".memory", ("other",))
        for j, m in enumerate(memories):
            uses_other = "{other}" in m
            if k["about"] == "other" and not uses_other:
                _fail(f"{w}.memory[{j}]", "a kind about another person must name them with {other}")
            if k["about"] != "other" and uses_other:
                _fail(f"{w}.memory[{j}]", "only a kind about another person may use {other}")

    _keys(bank.get("headings"), "headings", HEADINGS)
    for key, v in bank["headings"].items():
        _string(v, f"headings.{key}")
    _keys(bank.get("feel_phrases"), "feel_phrases", FEELINGS)
    for key, v in bank["feel_phrases"].items():
        _string(v, f"feel_phrases.{key}")
    _keys(bank.get("band_words"), "band_words", BAND_ORDER)
    for key, v in bank["band_words"].items():
        _string(v, f"band_words.{key}")
    rule = (values or {}).get("scene_spread", {}).get("feel_phrase_rule")
    if rule:
        band = {w for b in bank["band_words"].values() for w in re.findall(r"[a-z]+", b.lower())}
        for key, v in bank["feel_phrases"].items():
            why = feel_phrase_problem(v, rule, band)
            if why:
                _fail(f"feel_phrases.{key}", f"{why}: {v!r}; the band word alone says how strong a feeling is")
    _keys(bank.get("aim"), "aim", ("at", "nobody"))
    _string(bank["aim"]["at"], "aim.at", ("name",))
    if "{name}" not in bank["aim"]["at"]:
        _fail("aim.at", "must contain {name}")
    _string(bank["aim"]["nobody"], "aim.nobody")
    _string(bank.get("feel_none"), "feel_none")
    _string(bank.get("mind_none"), "mind_none")
    _keys(bank.get("fixed_prompt"), "fixed_prompt", ("system", "ask"))
    _string(bank["fixed_prompt"]["system"], "fixed_prompt.system")
    _string(bank["fixed_prompt"]["ask"], "fixed_prompt.ask", ("listener",))

    note = values.get("note")
    if note and note.get("want_max_words"):
        for i, t in enumerate(_records(bank, "topics")):
            for w in t.get("want", []):
                if isinstance(w, str) and len(w.split()) > note["want_max_words"]:
                    _fail(f"topics[{i}].want", f"must be at most {note['want_max_words']} words: {w!r}")
    spread = values.get("scene_spread", {})
    banned = spread.get("banned_words", [])
    for s in texts(bank):
        hit = banned_word_in(s, banned)
        if hit:
            _fail("text", f"uses the word {hit!r} that a note must never contain: {s!r}")
    # Words the run's avoid file names (feeling_notes/avoid.py): people and places the entry may not reuse. Every
    # string of the bank is checked, ids and keys included: they never reach a note but the bank file ships.
    avoided = values.get("avoid_patterns")
    if avoided:
        from .avoid import hit as avoid_hit
        for s in all_strings(bank):
            hit = avoid_hit(s, avoided)
            if hit:
                _fail("text", f"uses {hit!r}, a word this bank may not use (as a name or anywhere else); "
                              f"choose a different word: {s!r}")
    # Only the feeling section may state a feeling, so no content string (a person's lines, a topic, a
    # memory) may carry a feeling word. The template (feel phrases, band words) is exempt.
    stems = spread.get("feeling_stems", [])
    for s in _content_texts(bank):
        hit = feeling_stem_in(s, stems)
        if hit:
            _fail("text", f"uses a feeling word (stem {hit!r}); only the feel section may state a feeling: {s!r}")
    return bank


def all_strings(obj) -> list:
    """Every string in a JSON value, keys included, in document order."""
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for k, v in obj.items() for s in [k, *all_strings(v)]]
    if isinstance(obj, list):
        return [s for v in obj for s in all_strings(v)]
    return []


def banned_word_in(text: str, banned) -> str | None:
    """The first banned word (whole word, optional plural s, any case) found in text, or None."""
    for w in banned:
        if re.search(r"(?<![A-Za-z])" + re.escape(w) + r"s?(?![A-Za-z])", text, re.IGNORECASE):
            return w
    return None


def feeling_stem_in(text: str, stems) -> str | None:
    """The first feeling-word stem found at the start of a word in text (any case), or None."""
    for st in stems:
        if re.search(r"(?<![A-Za-z])" + re.escape(st), text, re.IGNORECASE):
            return st
    return None


def load_bank(path: str, values: dict | None = None) -> dict:
    """Read a bank file and check all of it. Raises ValueError naming the first problem."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            bank = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"bank: {path}: not valid JSON ({exc})") from exc
    return validate(bank, values)


def _content_texts(bank: dict) -> list:
    out = []
    for p in bank["people"]:
        out += [p["name"], p["role"], *p["cares"], *p["talk"]]
    out += [p["text"] for p in bank["places"]]
    for t in bank["topics"]:
        out += [*t["belief"], *t["want"], *t["stance"]]
    for k in bank["kinds"]:
        out += k["memory"]
    return out


def _template_texts(bank: dict) -> list:
    out = list(bank["headings"].values()) + list(bank["feel_phrases"].values())
    out += list(bank["band_words"].values()) + list(bank["aim"].values())
    out += [bank["feel_none"], bank["mind_none"], bank["fixed_prompt"]["system"], bank["fixed_prompt"]["ask"]]
    return out


def texts(bank: dict) -> list:
    """Every string that can reach a note or a prompt, in bank order (repeats kept)."""
    return _content_texts(bank) + _template_texts(bank)


def disjoint(bank_a: dict, bank_b: dict) -> list:
    """The strings two banks share, leaving out the shared template. An empty list means no overlap.

    The template (headings, feeling nouns, band words, aim phrases, the none sentence and the fixed prompt)
    is meant to be the same in every bank, so it is not counted. The result is sorted so it is stable.
    """
    return sorted(set(_content_texts(bank_a)) & set(_content_texts(bank_b)))
