"""Print the entry's seed ranges and the overlap between its namespaces, measured on the parts that vary.

  python3 tools/split_report.py --train-bank TRAIN.json --heldout-bank HELDOUT.json [--n 2000] [--json OUT]

For each namespace the first --n seeds are turned into scenes. Overlap is then counted between the training
side (train, dev) and the held-out side (eval, fresh), and within each side for comparison: bank strings exact
and near, each varying part of a scene, all parts at once, and near-duplicate note content with the template
taken out (feeling_notes/overlap.py). The same arguments give the same output.

Exit code 1 when the ranges are unsound, or when a training-side scene shares any part other than the
strength pattern with a held-out scene, or a near-duplicate note; 0 otherwise.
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
from feeling_notes.bank import load_bank  # noqa: E402
from feeling_notes.overlap import PARTS, bank_overlap, scene_overlap  # noqa: E402
from feeling_notes.scenes import namespace_range, scene_from_seed  # noqa: E402
from feeling_notes.splits import PARTITION_OF, check_splits, ranges  # noqa: E402

CROSS = (("train", "eval"), ("train", "fresh"), ("dev", "eval"), ("dev", "fresh"))
WITHIN = (("train", "dev"), ("eval", "fresh"))


def scenes(namespace: str, n: int, bank: dict, values: dict) -> list:
    start, end = namespace_range(namespace, values)
    return [scene_from_seed(s, namespace, bank, values) for s in range(start, min(end, start + n))]


def report(train_bank: dict, heldout_bank: dict, values: dict, n: int) -> dict:
    banks = {"train": train_bank, "heldout": heldout_bank}
    drawn = {ns: scenes(ns, n, banks[PARTITION_OF[ns]], values) for ns in PARTITION_OF}
    out = {"ranges": {k: list(v) for k, v in ranges(values).items()}, "range_problems": check_splits(values),
           "seeds_per_namespace": n, "bank": bank_overlap(train_bank, heldout_bank), "pairs": {}}
    for a, b in CROSS + WITHIN:
        out["pairs"][f"{a}~{b}"] = scene_overlap(drawn[a], banks[PARTITION_OF[a]], drawn[b],
                                                 banks[PARTITION_OF[b]], values)
    leaks = []
    for a, b in CROSS:
        r = out["pairs"][f"{a}~{b}"]
        shared = {p: c for p, c in r["sharing_part"].items() if p != "strengths" and c}
        if shared or r["note_content_near"]:
            leaks.append(f"{a}~{b}: parts {shared}, near notes {r['note_content_near']}")
    if out["bank"]["exact"] or out["bank"]["near"]:
        leaks.append(f"bank strings: {out['bank']['exact']} exact, {out['bank']['near']} near")
    out["leaks"] = leaks
    return out


def print_report(r: dict) -> None:
    print("seed ranges (half-open):")
    for ns, (start, end, part) in sorted(r["ranges"].items(), key=lambda kv: kv[1][0]):
        print(f"  {ns:8s} [{start:>9d}, {end:>9d})  bank: {part}")
    print("range problems: " + ("; ".join(r["range_problems"]) or "none"))
    b = r["bank"]
    print(f"bank strings: training {b['strings_a']}, held-out {b['strings_b']}; exact shared {b['exact']}, "
          f"same after normalising {b['same_after_normalising']}, near (char {5}-gram Jaccard >= "
          f"{b['near_threshold']}) {b['near']}")
    for s, x in b["near_examples"]:
        print(f"    near: {s!r} ({x})")
    print(f"scenes per namespace: {r['seeds_per_namespace']}")
    head = "  " + f"{'sets':14s}" + "".join(f"{p:>12s}" for p in PARTS) + f"{'all-but-str':>12s}{'all':>6s}" \
        + f"{'near-note':>10s}{'max-J':>7s}"
    print("scenes of the first set sharing a part with some scene of the second:")
    print(head)
    for key, x in r["pairs"].items():
        print("  " + f"{key:14s}" + "".join(f"{x['sharing_part'][p]:>12d}" for p in PARTS)
              + f"{x['sharing_all_but_strengths']:>12d}{x['sharing_all_parts']:>6d}"
              + f"{x['note_content_near']:>10d}{x['note_content_max_jaccard']:>7.3f}")
    print("leaks between the training side and the held-out side: " + ("; ".join(r["leaks"]) or "none"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-bank", required=True)
    ap.add_argument("--heldout-bank", required=True)
    ap.add_argument("--n", type=int, default=2000, help="seeds per namespace, from its start")
    ap.add_argument("--json", help="also write the report as JSON here")
    args = ap.parse_args(argv)
    values = load_values()
    r = report(load_bank(args.train_bank, values), load_bank(args.heldout_bank, values), values, args.n)
    print_report(r)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(r, fh, indent=2, sort_keys=True)
            fh.write("\n")
    return 1 if (r["range_problems"] or r["leaks"]) else 0


if __name__ == "__main__":
    sys.exit(main())
