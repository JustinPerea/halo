"""The filter: plain rule checks on each candidate line, then the filter model's reading of its strength.

Settings are fixed in filter_settings.json. For a single item the filter model reads each candidate that passes
the plain checks for the item's strongest feeling, and a candidate is kept when that word is within `within` of
the note's word. An item whose note states no feeling is read for one feeling drawn by seed, and a candidate is
kept when the word is at most `none_item_keep_up_to`. For a pair both sides are read for the pair's feeling;
the first combination (low candidate, high candidate, in the teacher's order) where both sides are within
`within` of their own word and the high line reads at least as strong as the low line is kept. At most
`keep_per_item` candidates are kept per single item.

Every decision is written to the decisions file, so keep rates can be counted per check and per word.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

from .common import append_jsonl, read_jsonl, source_name
from eval.judge import build_messages, parse
from feeling_notes.avoid import hit as avoid_hit
from feeling_notes.feelings import FEELINGS
from feeling_notes.rng import Draws
from feeling_notes.words import BAND_ORDER, band_index

def plain_problems(line: str, item: dict, settings: dict, values: dict) -> list:
    """Names of the plain checks a candidate line fails (empty when it passes all)."""
    p = settings["plain"]
    out = []
    if not line.strip():
        return ["empty"]
    if p["one_line"] and "\n" in line.strip():
        out.append("more_than_one_line")
    if len(line.split()) > p["max_words"]:
        out.append("too_long")
    if p["no_digits"] and re.search(r"\d", line):
        out.append("digit")
    if p["no_stage_directions"] and re.search(r"[*\[\]()]", line):
        out.append("stage_direction")
    if p["no_speaker_label"] and re.match(r"^\s*[A-Z][\w'-]*(\s[A-Z][\w'-]*)?\s*:", line):
        out.append("speaker_label")
    if values.get("avoid_patterns") and avoid_hit(line, values["avoid_patterns"]):
        out.append("avoided_word")
    low = line.lower()
    for w in values["scene_spread"]["banned_words"]:
        if re.search(r"(?<![a-z])" + re.escape(w) + r"s?(?![a-z])", low):
            out.append("banned_word")
            break
    if p["no_feeling_noun_for_a_stated_feeling"]:
        stated = [row[0] for row in item.get("noted", [])]
        for f in stated:
            if any(re.search(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", low) for n in settings["feeling_nouns"][f]):
                out.append("names_a_stated_feeling")
                break
    return out


def target(item: dict) -> tuple:
    """(feeling asked about, the note's word for it, kind) for an item. kind is single, none or pair."""
    if item.get("pair_id"):
        return item["pair_feeling"], item["pair_word"], "pair"
    if item.get("strongest"):
        return item["strongest"][0], item["strongest"][1], "single"
    return Draws(item["seed"]).choice(FEELINGS, "filter", "feeling"), "none", "none"


class FilterModel:
    """Reads a line for one feeling with the filter model; one retry with the reminder when unreadable."""

    def __init__(self, client, settings: dict):
        self.client, self.settings = client, settings
        self.prompt = settings["prompt"]
        self.source = source_name(client.provider, client.model)

    def read(self, line: str, feeling: str) -> dict:
        msgs = build_messages(line, feeling, self.prompt)
        n, t = self.settings["max_new_tokens"], self.settings["temperature"]
        raw = self.client.chat(msgs, max_tokens=n, temperature=t).text
        band, retry_raw = parse(raw, self.prompt), None
        if band is None:
            retry = msgs + [{"role": "assistant", "content": raw},
                            {"role": "user", "content": self.prompt["retry_reminder"]}]
            retry_raw = self.client.chat(retry, max_tokens=n, temperature=t).text
            band = parse(retry_raw, self.prompt)
        return {"band": band, "raw": raw, "retry_raw": retry_raw}


def _ok(word: str | None, want: str, kind: str, settings: dict) -> bool:
    if word is None:
        return False
    if kind == "none":
        return band_index(word) <= band_index(settings["none_item_keep_up_to"])
    return abs(band_index(word) - band_index(want)) <= settings["within"]


def judge_item(item: dict, cands: list, model: FilterModel, settings: dict, values: dict) -> list:
    """One decision row per candidate: plain problems, the filter's word (when asked) and whether it passes."""
    feeling, want, kind = target(item)
    rows = []
    for i, line in enumerate(cands):
        probs = plain_problems(line, item, settings, values)
        row = {"item_id": item["item_id"], "candidate": i, "line": line, "feeling": feeling, "note_word": want,
               "kind": kind, "plain": probs, "filter_word": None, "filter_raw": None, "passes": False}
        if not probs:
            r = model.read(line, feeling)
            row.update(filter_word=r["band"], filter_raw=r["raw"], filter_retry_raw=r["retry_raw"],
                       passes=_ok(r["band"], want, kind, settings))
        rows.append(row)
    return rows


def run_filter(items: list, lines_path: str, client, settings: dict, values: dict, out_path: str,
               workers: int = 1, log=print) -> int:
    """Write a decision row for every candidate of every item not yet in out_path. Returns items done."""
    lines = {r["item_id"]: r["candidates"] for r in read_jsonl(lines_path)}
    done = {r["item_id"] for r in read_jsonl(out_path)}
    model = FilterModel(client, settings)
    todo = [it for it in items if it["item_id"] in lines and it["item_id"] not in done]

    def one(it):
        append_jsonl(out_path, judge_item(it, lines[it["item_id"]], model, settings, values))

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for n, _ in enumerate(pool.map(one, todo), 1):
            if n % 200 == 0:
                log(f"  filter: {n} of {len(todo)} items")
    return len(todo)


def select(items: list, decisions: list, settings: dict) -> list:
    """The kept (item, line, decision) triples: the first passing candidates per single item, and for each pair
    the first passing combination whose high line reads at least as strong as the low one."""
    by_item = {}
    for d in decisions:
        by_item.setdefault(d["item_id"], []).append(d)
    for rows in by_item.values():
        rows.sort(key=lambda d: d["candidate"])
    kept = []
    pairs = {}
    for it in items:
        rows = by_item.get(it["item_id"], [])
        if it.get("pair_id"):
            pairs.setdefault(it["pair_id"], {})[it["pair_side"]] = (it, rows)
            continue
        for d in [d for d in rows if d["passes"]][:settings["keep_per_item"]]:
            kept.append((it, d["line"], d))
    for pid, sides in pairs.items():
        if set(sides) != {"low", "high"}:
            continue
        (lo_it, lo_rows), (hi_it, hi_rows) = sides["low"], sides["high"]
        done = False
        for dl in [d for d in lo_rows if d["passes"]]:
            for dh in [d for d in hi_rows if d["passes"]]:
                if band_index(dh["filter_word"]) >= band_index(dl["filter_word"]):
                    kept += [(lo_it, dl["line"], dl), (hi_it, dh["line"], dh)]
                    done = True
                    break
            if done:
                break
    return kept


def keep_rates(items: list, decisions: list, kept: list) -> dict:
    """Counts per check and per note word: candidates, failing each plain check, unreadable, out of range,
    and items kept."""
    word_of = {}
    for it in items:
        word_of[it["item_id"]] = target(it)[1]
    per_check = {}
    per_word = {b: {"candidates": 0, "plain_fail": 0, "unreadable": 0, "out_of_range": 0, "pass": 0,
                    "items": 0, "items_kept": 0} for b in BAND_ORDER}
    for d in decisions:
        w = per_word[d["note_word"]]
        w["candidates"] += 1
        for p in d["plain"]:
            per_check[p] = per_check.get(p, 0) + 1
        if d["plain"]:
            w["plain_fail"] += 1
        elif d["filter_word"] is None:
            w["unreadable"] += 1
        elif not d["passes"]:
            w["out_of_range"] += 1
        else:
            w["pass"] += 1
    for it in items:
        per_word[word_of[it["item_id"]]]["items"] += 1
    for it, _, _ in kept:
        per_word[word_of[it["item_id"]]]["items_kept"] += 1
    pair_items = sum(1 for it in items if it.get("pair_id"))
    pair_kept = sum(1 for it, _, _ in kept if it.get("pair_id"))
    return {"per_plain_check": dict(sorted(per_check.items())), "per_note_word": per_word,
            "pairs": {"items": pair_items, "kept": pair_kept},
            "candidates": len(decisions), "kept": len(kept)}
