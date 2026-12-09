"""The fixed eval subset every checkpoint is read on: 75 eval and 75 fresh whole pairs, with both items of each.

  python -m viz.evalsub --run-dir RUNS/eval-1/eval-base-seed0 --out viz/evalsub.json

Pairs are drawn per namespace in strata of the pair's feeling and its high word, each stratum getting its share
of the 75 (largest remainder), so every feeling and strength word is read in proportion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys

_ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ENTRY not in sys.path:
    sys.path.insert(0, _ENTRY)

from eval import run_eval  # noqa: E402

SEED = 20261209
PER_NAMESPACE = 75


def _shares(sizes: dict, total: int) -> dict:
    """A count per stratum, summing to `total`, in proportion to the strata's sizes (largest remainder)."""
    n = sum(sizes.values())
    base = {k: v * total // n for k, v in sizes.items()}
    rest = sorted(sizes, key=lambda k: (-(sizes[k] * total % n), k))
    for k in rest[:total - sum(base.values())]:
        base[k] += 1
    return base


def build_evalsub(pairs: dict, items: list, seed: int = SEED, per_namespace: int = PER_NAMESPACE) -> dict:
    """{"pairs": sorted pair ids, "items": sorted ids of both items of each pair}."""
    chosen = []
    for ns in run_eval.NAMESPACES:
        strata = {}
        for pid in sorted(p for p, v in pairs.items() if v["namespace"] == ns):
            strata.setdefault((pairs[pid]["feeling"], pairs[pid]["high_word"]), []).append(pid)
        if sum(map(len, strata.values())) < per_namespace:
            raise ValueError(f"namespace {ns} has fewer than {per_namespace} pairs")
        rng = random.Random(f"{seed}|{ns}")
        want = _shares({k: len(v) for k, v in strata.items()}, per_namespace)
        for key in sorted(strata):
            chosen += rng.sample(strata[key], want[key])
    pair_ids = sorted(chosen)
    keep = set(pair_ids)
    item_ids = sorted(it["item_id"] for it in items if it["pair_id"] in keep)
    if len(item_ids) != 2 * len(pair_ids):
        raise ValueError("a chosen pair does not have both of its items")
    return {"pairs": pair_ids, "items": item_ids}


def filter_subset(spec: dict, items: list, pairs: dict) -> tuple:
    """(items, pairs) of the subset, in the source order."""
    ids, keep = set(spec["items"]), set(spec["pairs"])
    return [it for it in items if it["item_id"] in ids], {p: v for p, v in pairs.items() if p in keep}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="a scored eval run with items.jsonl and pairs.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    items = run_eval.read_jsonl(os.path.join(args.run_dir, "items.jsonl"))
    pairs_path = os.path.join(args.run_dir, "pairs.json")
    pairs = run_eval.read_json(pairs_path)
    spec = build_evalsub(pairs, items)
    pairs_sha = hashlib.sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest()
    run_eval.write_json(args.out, {"seed": SEED, "per_namespace": PER_NAMESPACE,
                                   "source": {"pairs_sha256": pairs_sha}, **spec})
    print(f"{len(spec['pairs'])} pairs, {len(spec['items'])} items -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
