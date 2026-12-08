"""Write test items as JSON lines: seeded scenes with their briefing note and the strength words behind it.

Usage:
  python3 tools/make_items.py --namespace fresh --bank BANK.json --per-cell 20 --pairs 30 --out items.jsonl
  python3 tools/make_items.py --namespace eval --bank BANK.json --quota-file quotas.json --out items.jsonl

A quota file is a JSON list of [feeling or null, band, count] rows (null feeling with band "none" is the cell for
scenes where nothing is noted). --per-cell N asks for N in every feeling and every band from slight to strong
that the rules can produce, plus N for none; the cells left out are printed. --pairs N adds N counterfactual pairs: two lines with the same memories whose speakers differ
only in reactivity, so their feeling words differ.

--start SEED begins the scan for cells at that seed instead of the start of the namespace, so a second set can
be drawn from seeds an earlier set did not look at. --max-in-note N changes how many feelings a note states (the
strongest N; the shipped value is in values.json: note.max_feelings, or max_in_note for a v1 note). Both are for extra sets; the main sets use neither.

No level or number other than the seed is written. The same arguments give the same bytes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ENTRY not in sys.path:
    sys.path.insert(0, ENTRY)

from feeling_notes import load_values  # noqa: E402
from feeling_notes.bank import banned_word_in, load_bank  # noqa: E402
from feeling_notes.note import note_text, prompt_messages  # noqa: E402
from feeling_notes.pick import DEFAULT_MAX_SCAN, all_cells, pick, reachable_cells  # noqa: E402
from feeling_notes.scenes import (namespace_range, noted, pair_from_seed, target_name,  # noqa: E402
                                  words)

PAIR_CELL = [None, "pair"]


def quotas_from_args(per_cell, quota_file, values) -> dict:
    if (per_cell is None) == (quota_file is None):
        raise ValueError("give exactly one of --per-cell and --quota-file")
    if per_cell is not None:
        if per_cell < 0:
            raise ValueError("--per-cell must be at least 0")
        return {cell: per_cell for cell in reachable_cells(values)}
    with open(quota_file, "r", encoding="utf-8") as fh:
        rows = json.load(fh)
    quotas = {}
    for row in rows:
        if not (isinstance(row, list) and len(row) == 3):
            raise ValueError(f"quota row must be [feeling or null, band, count], got {row!r}")
        feeling, band, count = row
        if feeling is not None and not isinstance(feeling, str):
            raise ValueError(f"quota row feeling must be a string or null, got {row!r}")
        if not isinstance(band, str):
            raise ValueError(f"quota row band must be a string, got {row!r}")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"quota row count must be a whole number of at least 0, got {row!r}")
        cell = (feeling, band)
        if cell in quotas:
            raise ValueError(f"quota cell {cell!r} listed twice")
        quotas[cell] = count
    return quotas


def item_line(scene, bank, values, chosen_for, pair_id=None, pair_side=None, suffix="") -> dict:
    """One item as a dict, in the field order of the output file."""
    rows = noted(scene, values)
    messages = prompt_messages(scene, bank, values)
    hit = banned_word_in(messages[1]["content"], values["scene_spread"]["banned_words"])
    if hit:
        raise ValueError(f"seed {scene.seed}: note contains the banned word {hit!r}")
    return {
        "item_id": f"{scene.namespace}-{scene.seed}{suffix}",
        "seed": scene.seed,
        "namespace": scene.namespace,
        "speaker": scene.speaker["name"],
        "listener": scene.listener["name"],
        "feelings": words(scene, values),
        "noted": [[f, b, target_name(scene, t)] for f, b, t in rows],
        "strongest": [rows[0][0], rows[0][1]] if rows else None,
        "chosen_for": list(chosen_for),
        "pair_id": pair_id,
        "pair_side": pair_side,
        "messages": messages,
    }


def pick_pairs(namespace, n, bank, values, taken, max_scan):
    """The first n seeds (skipping `taken`) whose counterfactual pair exists. Returns (list of (seed, pair), scanned)."""
    lo, hi = namespace_range(namespace, values)
    out, scanned, seed = [], 0, lo
    while len(out) < n and seed < min(hi, lo + max_scan):
        scanned += 1
        if seed not in taken:
            pair = pair_from_seed(seed, namespace, bank, values)
            if pair is not None:
                out.append((seed, pair))
        seed += 1
    if len(out) < n:
        raise ValueError(f"found {len(out)} of {n} pairs in {scanned} seeds")
    return out, scanned


def build(namespace, bank, values, quotas, n_pairs, max_scan=DEFAULT_MAX_SCAN, start=None):
    """All item dicts (singles in seed order, then pairs in seed order) and the scan counts.

    start is the first seed looked at for cells (default: the start of the namespace).
    """
    from feeling_notes.scenes import scene_from_seed
    chosen, scanned = pick(namespace, quotas, bank, values, start=start, max_scan=max_scan)
    items = [item_line(scene_from_seed(s, namespace, bank, values), bank, values, cell)
             for s, cell in chosen]
    pair_scanned = 0
    if n_pairs:
        pairs, pair_scanned = pick_pairs(namespace, n_pairs, bank, values, {s for s, _ in chosen}, max_scan)
        for seed, (low, high) in pairs:
            pid = f"{namespace}-{seed}"
            items.append(item_line(low, bank, values, PAIR_CELL, pid, "low", "-low"))
            items.append(item_line(high, bank, values, PAIR_CELL, pid, "high", "-high"))
    return items, scanned, pair_scanned, len(chosen)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--namespace", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--quota-file")
    ap.add_argument("--per-cell", type=int)
    ap.add_argument("--pairs", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-scan", type=int, default=DEFAULT_MAX_SCAN)
    ap.add_argument("--start", type=int, help="first seed looked at for cells (default: start of the namespace)")
    ap.add_argument("--max-in-note", type=int, help="how many feelings a note states (default: values.json)")
    args = ap.parse_args(argv)
    try:
        values = load_values()
        if args.max_in_note is not None:
            if args.max_in_note < 1:
                raise ValueError("--max-in-note must be at least 1")
            values["max_in_note"] = args.max_in_note
            if values.get("note"):  # note v2 caps the feelings it shows with its own setting
                values["note"] = dict(values["note"], max_feelings=args.max_in_note)
        bank = load_bank(args.bank, values)
        quotas = quotas_from_args(args.per_cell, args.quota_file, values)
        if args.per_cell is not None:
            left_out = [c for c in all_cells() if c not in quotas]
            if left_out:
                print("left out, the rules cannot produce them: "
                      + ", ".join(f"{f} {b}" for f, b in left_out), file=sys.stderr)
        items, scanned, pair_scanned, n_single = build(args.namespace, bank, values, quotas, args.pairs,
                                                       args.max_scan, args.start)
        # Build every line before opening the file, so a failed run leaves no partial output.
        text = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"make_items: error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {len(items)} items ({n_single} single, {len(items) - n_single} in pairs) to {args.out}; "
          f"scanned {scanned} seeds for cells and {pair_scanned} for pairs", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
