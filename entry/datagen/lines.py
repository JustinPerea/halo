"""Training items and the teacher's candidate lines for them.

Items come from training seeds only: single scenes picked to fill (feeling, word) cells (feeling_notes.pick), and
reactivity pairs (eval.pairs) from seeds the singles did not take. The student's prompt for an item is exactly
what the eval sends: the bank's fixed system text, then the note and the ask.

The teacher gets its own instructions (prompts.json, "write_system", with the five words' definitions from the
eval judge's wording) and the item's note and ask, and answers with k candidate lines. The instructions never
reach a training row. Lines are appended per item as they come back, so a stopped run starts again where it was.
"""
from __future__ import annotations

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


def teacher_messages(item: dict, prompts: dict, settings: dict) -> list:
    system = fill(prompts["write_system"], k=settings["lines"]["k"], max_words=settings["lines"]["max_words"],
                  definitions=definitions())
    return [{"role": "system", "content": system}, {"role": "user", "content": item["messages"][1]["content"]}]


def parse_candidates(text: str, k: int) -> list:
    """The candidate lines in a reply: a JSON array of strings, cleaned. Raises ValueError when unreadable."""
    value = json_from_reply(text)
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError("the reply is not a JSON array of strings")
    return [clean_line(x) for x in value[:k]]


def write_lines(items: list, client, prompts: dict, settings: dict, out_path: str, workers: int = 1,
                log=print) -> dict:
    """Ask the teacher for each item not yet in out_path. Returns counts."""
    done = {r["item_id"] for r in read_jsonl(out_path)}
    todo = [it for it in items if it["item_id"] not in done]
    source = source_name(client.provider, client.model)
    k = settings["lines"]["k"]
    counts = {"asked": 0, "unreadable": 0, "already": len(done)}

    def one(it):
        reply = client.chat(teacher_messages(it, prompts, settings), max_tokens=settings["lines"]["max_tokens"],
                            temperature=settings["teacher"]["lines_temperature"])
        try:
            cands, error = parse_candidates(reply.text, k), None
        except ValueError as e:
            cands, error = [], str(e)
        row = {"item_id": it["item_id"], "candidates": cands, "raw": reply.text, "error": error,
               "teacher": source, "finish_reason": reply.finish_reason}
        append_jsonl(out_path, [row])
        return error is None

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for ok in pool.map(one, todo):
            counts["asked"] += 1
            counts["unreadable"] += 0 if ok else 1
            if counts["asked"] % 100 == 0:
                log(f"  lines: {counts['asked']} of {len(todo)}")
    return counts
