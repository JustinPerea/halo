"""Training items and the teacher's candidate lines for them.

Items come from training seeds only: single scenes picked to fill (feeling, word) cells (feeling_notes.pick), and
reactivity pairs (eval.pairs) from seeds the singles did not take. The student's prompt for an item is exactly
what the eval sends: the bank's fixed system text, then the note and the ask.

The teacher gets its own instructions (prompts.json, "write_system", with the five words' definitions from the
eval judge's wording) and the item's note and ask, and answers with k candidate lines. The instructions never
reach a training row. Lines are appended per item as they come back, so a stopped run starts again where it was.

With settings.json lines.items_per_request n above 1, one request carries n items' notes (prompts.json
write_batch: structure only) and the answer is a JSON object keyed by item_id, so every line still traces to its
own item. Batches never hold both sides of a pair (batches_of). An item the reply leaves out, or answers with
other than k lines, is not written; it is asked again alone once the batches are done.
"""
from __future__ import annotations

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from .common import ENTRY, append_jsonl, clean_line, fill, json_from_reply, read_jsonl, source_name
from eval.judge import load_prompt
from eval.pairs import draw_pairs
from feeling_notes.pick import reachable_cells
from feeling_notes.scenes import scene_from_seed

if os.path.join(ENTRY, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(ENTRY, "tools"))
from make_items import item_line  # noqa: E402

PAIR_CELL = [None, "pair"]


def definitions(judge_prompt: dict | None = None) -> str:
    """The five words' definitions as the eval judge reads them ("none: ...", one per line)."""
    text = (judge_prompt or load_prompt())["system"]
    rows = [ln for ln in text.split("\n") if re.match(r"^(none|slight|mild|moderate|strong):", ln)]
    if len(rows) != 5:
        raise ValueError("the judge wording no longer holds the five definitions")
    return "\n".join(rows)


def pick_available(namespace: str, quotas: dict, bank: dict, values: dict, max_scan: int) -> tuple:
    """Like feeling_notes.pick.pick, but a cell the bank rarely or never produces does not stop the run: the scan
    ends after max_scan seeds and returns what it found. Returns (chosen [(seed, cell)], shortfall {cell: n})."""
    from feeling_notes.pick import cell_of
    from feeling_notes.scenes import namespace_range
    lo, hi = namespace_range(namespace, values)
    need = {c: n for c, n in quotas.items() if n > 0}
    found = {c: 0 for c in need}
    chosen, remaining = [], sum(need.values())
    for seed in range(lo, min(hi, lo + max_scan)):
        if remaining == 0:
            break
        cell = cell_of(scene_from_seed(seed, namespace, bank, values), values)
        if cell in need and found[cell] < need[cell]:
            found[cell] += 1
            remaining -= 1
            chosen.append((seed, cell))
    return chosen, {c: need[c] - found[c] for c in need if found[c] < need[c]}


def training_items(bank: dict, values: dict, per_cell: int, n_pairs: int, max_scan: int = 300_000,
                   quotas: dict | None = None) -> tuple:
    """(items, shortfall): single items (one per picked seed) then pair items (two per pair), all from the
    train namespace. shortfall names the cells the bank did not fill within max_scan seeds."""
    quotas = quotas if quotas is not None else {c: per_cell for c in reachable_cells(values)}
    chosen, shortfall = pick_available("train", quotas, bank, values, max_scan)
    items = [item_line(scene_from_seed(s, "train", bank, values), bank, values, cell) for s, cell in chosen]
    if n_pairs:
        for p in draw_pairs("train", n_pairs, bank, values, skip=frozenset(s for s, _ in chosen)):
            pid = f"train-{p['seed']}"
            for side in ("low", "high"):
                it = item_line(p[side], bank, values, PAIR_CELL, pid, side, "-" + side)
                it["pair_feeling"] = p["feeling"]
                it["pair_word"] = p[f"{side}_word"]
                items.append(it)
    return items, shortfall


def pair_key(item: dict):
    return item.get("pair_id")


def batches_of(items: list, n: int) -> list:
    """Items in groups of at most n, in order, with no two items of one pair in a group. Each item goes into the
    first open group that holds no item of its pair."""
    if n <= 1:
        return [[it] for it in items]
    groups, open_ = [], []  # open_: indices of groups with room
    for it in items:
        pk = pair_key(it)
        for gi in open_:
            if pk is None or all(pair_key(x) != pk for x in groups[gi]):
                break
        else:
            groups.append([])
            gi = len(groups) - 1
            open_.append(gi)
        groups[gi].append(it)
        if len(groups[gi]) >= n:
            open_.remove(gi)
    return groups


def note_guide(item: dict, prompts: dict) -> str:
    """The writer's strength guide for one note (prompts.json strength_guide, when it has "per_note": true): one
    sentence for each strength word the note shows, in the note's order, so a note sees only its own words. Empty
    when the guide is absent or not per note, and for a note that states no feeling. Writer instructions only: the
    training row's prompt is the note alone."""
    g = prompts.get("strength_guide") or {}
    if not g.get("per_note"):
        return ""
    words = []
    for _feeling, word, *_ in item.get("noted") or []:
        if word in g["words"] and word not in words:
            words.append(word)
    if not words:
        return ""
    return g["intro"] + "\n" + "\n".join(f"{w}: {g['words'][w]}" for w in words)


def writer_note(item: dict, prompts: dict) -> str:
    """What the writer is shown for one item: the note, then its strength guide if any."""
    note, guide = item["messages"][1]["content"], note_guide(item, prompts)
    return note + ("\n\n" + guide if guide else "")


def batch_messages(batch: list, prompts: dict, settings: dict) -> list:
    k = settings["lines"]["k"]
    wb = prompts["write_batch"]
    system = (fill(prompts["write_system"], k=k, max_words=settings["lines"]["max_words"], definitions=definitions())
              + "\n\n" + fill(wb["format"], n=len(batch), k=k))
    user = wb["separator"].join(fill(wb["item"], item_id=it["item_id"], note=writer_note(it, prompts))
                                for it in batch)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_batch(text: str, ids: list, k: int) -> tuple:
    """({item_id: k cleaned lines} for the items answered in full, {item_id: reason} for the rest)."""
    try:
        value = json_from_reply(text)
    except ValueError as e:
        return {}, {i: f"the batch reply is unreadable: {e}" for i in ids}
    if not isinstance(value, dict):
        return {}, {i: "the batch reply is not a JSON object keyed by item_id" for i in ids}
    good, bad = {}, {}
    for i in ids:
        v = value.get(i)
        if v is None:
            bad[i] = "the batch reply has no entry for this item"
        elif not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            bad[i] = "the entry is not a JSON array of strings"
        elif len(v) != k:
            bad[i] = f"the entry holds {len(v)} lines, not {k}"
        else:
            good[i] = [clean_line(x) for x in v]
    return good, bad


def teacher_messages(item: dict, prompts: dict, settings: dict) -> list:
    system = fill(prompts["write_system"], k=settings["lines"]["k"], max_words=settings["lines"]["max_words"],
                  definitions=definitions())
    return [{"role": "system", "content": system}, {"role": "user", "content": writer_note(item, prompts)}]


def parse_candidates(text: str, k: int) -> list:
    """The candidate lines in a reply: a JSON array of strings, cleaned. Raises ValueError when unreadable."""
    value = json_from_reply(text)
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError("the reply is not a JSON array of strings")
    return [clean_line(x) for x in value[:k]]


def writer_prompt_sha(prompts: dict) -> str:
    """sha256 of what the writer is told beyond each note: write_system, write_batch and strength_guide."""
    import hashlib
    keys = {k: prompts.get(k) for k in ("write_system", "write_batch", "strength_guide")}
    return hashlib.sha256(json.dumps(keys, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def write_lines(items: list, client, prompts: dict, settings: dict, out_path: str, workers: int = 1,
                log=print) -> dict:
    """Ask the writer (client) for each item not yet in out_path. Returns counts. Refuses to add to a file that
    another model began, so one run's lines come from one writer."""
    existing = read_jsonl(out_path)
    source = source_name(client.provider, client.model)
    others = sorted({r.get("teacher") for r in existing} - {source})
    if others:
        raise ValueError(f"{out_path} holds lines from {others}, not {source}; start the lines in a new file")
    prompt_sha = writer_prompt_sha(prompts)
    old_prompts = sorted({r.get("prompt_sha256") for r in existing} - {prompt_sha})
    if old_prompts:
        raise ValueError(f"{out_path} holds lines written under another prompt ({old_prompts}); start the lines in "
                         "a new file")
    done = {r["item_id"] for r in existing}
    todo = [it for it in items if it["item_id"] not in done]
    k = settings["lines"]["k"]
    n = max(1, int(settings["lines"].get("items_per_request", 1)))
    per_item = settings["lines"]["max_tokens"]
    temp = settings["teacher"]["lines_temperature"]
    counts = {"asked": 0, "unreadable": 0, "already": len(done), "requests": 0, "asked_again_alone": 0}

    def one(it):
        reply = client.chat(teacher_messages(it, prompts, settings), max_tokens=per_item, temperature=temp)
        try:
            cands, error = parse_candidates(reply.text, k), None
        except ValueError as e:
            cands, error = [], str(e)
        if error and reply.capped:
            error = f"{reply.status}: {error}"
        row = {"item_id": it["item_id"], "candidates": cands, "raw": reply.text, "error": error,
               "teacher": source, "prompt_sha256": prompt_sha, "finish_reason": reply.finish_reason}
        append_jsonl(out_path, [row])
        return [error is None]

    def batch(group):
        ids = [it["item_id"] for it in group]
        reply = client.chat(batch_messages(group, prompts, settings), max_tokens=per_item * len(group),
                            temperature=temp)
        good, bad = parse_batch(reply.text, ids, k)
        rows = [{"item_id": i, "candidates": good[i], "raw": json.dumps(good[i], ensure_ascii=False), "error": None,
                 "teacher": source, "prompt_sha256": prompt_sha, "finish_reason": reply.finish_reason,
                 "batch": ids} for i in ids if i in good]
        append_jsonl(out_path, rows)
        return [True] * len(rows), [it for it in group if it["item_id"] in bad]

    def tally(oks):
        for ok in oks:
            counts["asked"] += 1
            counts["unreadable"] += 0 if ok else 1
            if counts["asked"] % 100 == 0:
                log(f"  lines: {counts['asked']} of {len(todo)}")

    again = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        if n == 1:
            for oks in pool.map(one, todo):
                counts["requests"] += 1
                tally(oks)
        else:
            for oks, left in pool.map(batch, batches_of(todo, n)):
                counts["requests"] += 1
                tally(oks)
                again += left
            counts["asked_again_alone"] = len(again)
            for oks in pool.map(one, again):  # asked alone, so a pair's two sides stay apart here too
                counts["requests"] += 1
                tally(oks)
    return counts
