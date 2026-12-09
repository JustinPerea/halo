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
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from .common import append_jsonl, read_jsonl, source_name
from eval.judge import build_messages, parse
from feeling_notes.avoid import hit as avoid_hit
from feeling_notes.feelings import FEELINGS
from feeling_notes.rng import Draws
from feeling_notes.words import BAND_ORDER, band_index
from .speech import (addresses_other, feeling_group_problems, note_people, note_without_ask, proverb_problems,
                     punctuation_problems,
                     stated_feeling_words)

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
    if p.get("no_dash_or_semicolon"):
        out += punctuation_problems(line)
    if p.get("no_proverb_or_saying"):
        out += proverb_problems(line)
    if p.get("filter_feeling_groups"):
        out += feeling_group_problems(line, p["filter_feeling_groups"])
    if p.get("no_other_addressee") and addresses_other(line, item):
        out.append("addresses_someone_else")
    if values.get("avoid_patterns") and avoid_hit(line, values["avoid_patterns"]):
        out.append("avoided_word")
    low = line.lower()
    for w in values["scene_spread"]["banned_words"]:
        if re.search(r"(?<![a-z])" + re.escape(w) + r"s?(?![a-z])", low):
            out.append("banned_word")
            break
    if p["no_feeling_noun_for_a_stated_feeling"] and stated_feeling_words(line, item, settings["feeling_nouns"]):
        out.append("names_a_stated_feeling")
    return out


def recheck(decisions: list, items: list, settings: dict, values: dict) -> tuple:
    """The decisions with the plain checks applied again as they stand now, so a check added after the filter ran
    holds without reading a line again. A candidate that passed the plain checks then and fails one now no longer
    passes (its reads are kept, and plain names the new failures); select then takes the item's next passing
    candidate. A candidate that failed then and passes now was never read, so it stays out. Returns the new
    decisions and counts per newly failed check."""
    by_id = {it["item_id"]: it for it in items}
    out, counts = [], {}
    for d in decisions:
        if d["plain"]:
            out.append(d)
            continue
        probs = plain_problems(d["line"], by_id[d["item_id"]], settings, values)
        if probs:
            d = dict(d, plain=probs, passes=False, rechecked=True)
            for p_ in probs:
                counts[p_] = counts.get(p_, 0) + 1
        out.append(d)
    return out, counts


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

    def read_addressee(self, line: str, item: dict) -> dict:
        """Who the line is spoken to (settings addressee): one of the note's people, "unclear", or None when the
        answer cannot be read after one retry."""
        pr = self.settings["addressee"]["prompt"]
        names = note_people(item)
        shown = ", ".join(names)
        msgs = [{"role": "system", "content": pr["system"]},
                {"role": "user", "content": pr["user"].format(note=note_without_ask(item), line=line, names=shown)}]
        n, t = self.settings["max_new_tokens"], self.settings["temperature"]
        raw = self.client.chat(msgs, max_tokens=n, temperature=t).text
        who, retry_raw = parse_addressee(raw, names), None
        if who is None:
            retry = msgs + [{"role": "assistant", "content": raw},
                            {"role": "user", "content": pr["retry_reminder"].format(names=shown)}]
            retry_raw = self.client.chat(retry, max_tokens=n, temperature=t).text
            who = parse_addressee(retry_raw, names)
        return {"addressee": who, "raw": raw, "retry_raw": retry_raw}


def parse_addressee(raw: str | None, names: list):
    """The name (as given) or "unclear" the reply answers with, or None. The last line of the reply counts, so a
    model that reasons first is read by its answer; a full name or a first name that only one person has."""
    if not raw or not raw.strip():
        return None
    last = raw.strip().splitlines()[-1].strip().strip(".!*\"' ").lower()
    if last == "unclear":
        return "unclear"
    for n in names:
        if last == n.lower():
            return n
    firsts = [n for n in names if n.split()[0].lower() == last]
    return firsts[0] if len(firsts) == 1 else None


def spoken_to_someone_else(who, item: dict) -> bool:
    return who not in (None, "unclear") and who != (item.get("listener") or "").strip()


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
            if settings.get("addressee", {}).get("on"):
                a = model.read_addressee(line, item)
                other = spoken_to_someone_else(a["addressee"], item)
                row.update(addressee=a["addressee"], addressee_raw=a["raw"], addressee_retry_raw=a["retry_raw"],
                           spoken_to_someone_else=other, passes=row["passes"] and not other)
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


PHRASE_WORD = re.compile(r"[a-z0-9']+")


def phrase_words(text: str) -> list:
    return PHRASE_WORD.findall(text.lower().replace("\u2019", "'"))


def new_phrases(line: str, item: dict, n: int) -> set:
    """The n-word phrases of LINE that the item's note (its user messages) does not contain."""
    note = phrase_words(" ".join(m.get("content", "") for m in item.get("messages", []) if m.get("role") == "user"))
    words = phrase_words(line)
    return set(zip(*[words[i:] for i in range(n)])) - set(zip(*[note[i:] for i in range(n)]))


def select(items: list, decisions: list, settings: dict) -> list:
    """The kept (item, line, decision) triples: the first passing candidates per single item, and for each pair
    the first passing combination whose high line reads at least as strong as the low one.

    With `phrase_cap` set ({"words": n, "max_lines": k}), a phrase of n words that the item's note does not contain
    may appear in at most k kept lines: each item takes its first passing candidate (each pair its first passing
    combination) that keeps every such phrase within the cap, and an item with none is left out. Items are taken
    in the same order as without the cap (single items, then pairs)."""
    by_item = {}
    for d in decisions:
        by_item.setdefault(d["item_id"], []).append(d)
    for rows in by_item.values():
        rows.sort(key=lambda d: d["candidate"])
    cap = settings.get("phrase_cap")
    used = Counter()

    def fits(*chosen):
        if not cap:
            return True
        add = Counter(p for it, d in chosen for p in new_phrases(d["line"], it, cap["words"]))
        return all(used[p] + c <= cap["max_lines"] for p, c in add.items())

    def take(*chosen):
        if cap:
            used.update(p for it, d in chosen for p in new_phrases(d["line"], it, cap["words"]))

    kept = []
    pairs = {}
    for it in items:
        rows = by_item.get(it["item_id"], [])
        if it.get("pair_id"):
            pairs.setdefault(it["pair_id"], {})[it["pair_side"]] = (it, rows)
            continue
        n = 0
        for d in [d for d in rows if d["passes"]]:
            if n == settings["keep_per_item"]:
                break
            if fits((it, d)):
                take((it, d))
                kept.append((it, d["line"], d))
                n += 1
    for pid, sides in pairs.items():
        if set(sides) != {"low", "high"}:
            continue
        (lo_it, lo_rows), (hi_it, hi_rows) = sides["low"], sides["high"]
        done = False
        for dl in [d for d in lo_rows if d["passes"]]:
            for dh in [d for d in hi_rows if d["passes"]]:
                if band_index(dh["filter_word"]) >= band_index(dl["filter_word"]) and fits((lo_it, dl), (hi_it, dh)):
                    take((lo_it, dl), (hi_it, dh))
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
    per_word = {b: {"candidates": 0, "plain_fail": 0, "unreadable": 0, "out_of_range": 0, "spoken_to_someone_else": 0, "pass": 0,
                    "items": 0, "items_kept": 0} for b in BAND_ORDER}
    addressee = {"read": 0, "someone_else": 0, "unclear": 0, "unreadable": 0}
    for d in decisions:
        if "addressee" in d:
            addressee["read"] += 1
            addressee["someone_else"] += bool(d.get("spoken_to_someone_else"))
            addressee["unclear"] += d["addressee"] == "unclear"
            addressee["unreadable"] += d["addressee"] is None
        w = per_word[d["note_word"]]
        w["candidates"] += 1
        for p in d["plain"]:
            per_check[p] = per_check.get(p, 0) + 1
        if d["plain"]:
            w["plain_fail"] += 1
        elif d["filter_word"] is None:
            w["unreadable"] += 1
        elif d.get("spoken_to_someone_else"):
            w["spoken_to_someone_else"] += 1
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
            "pairs": {"items": pair_items, "kept": pair_kept}, "addressee": addressee,
            "candidates": len(decisions), "kept": len(kept)}
