"""Pick the fixed rows of each set once and write their ids to subsets.json.

    python general_check/build_subsets.py [--local-dir <dir with the pinned files>]

Rows are drawn with random.Random(SEED) from the pinned files (sets.py). IFEval draws only from prompts whose
instructions all have a standard-library checker and none draws at random (ifeval_checks.supported); MMLU-Pro draws the same number
from each of its 14 categories. Sizes are set so both sides of a run (base and adapter) fit about 15 minutes
on one H100 by estimate; run_general.py prints the measured time per set.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ifeval_checks  # noqa: E402
import sets  # noqa: E402

SEED = 20261201
SIZES = {"ifeval": 120, "gsm8k": 128, "mmlu_pro_per_category": 20, "bfcl_simple": 60, "bfcl_multiple": 60}


def build(local_dir=None):
    rng = lambda name: random.Random(f"{SEED}:{name}")  # noqa: E731  (one stream per set)
    out = {"seed": SEED, "sizes": SIZES}

    rows = sets.read_rows(sets.fetch("ifeval", local_dir)["data"])
    eligible = sorted(r["key"] for r in rows if ifeval_checks.supported(r["instruction_id_list"], r["kwargs"]))
    out["ifeval"] = sorted(rng("ifeval").sample(eligible, SIZES["ifeval"]))
    out["ifeval_eligible"] = len(eligible)

    rows = sets.read_rows(sets.fetch("gsm8k", local_dir)["data"])
    out["gsm8k"] = sorted(rng("gsm8k").sample(range(len(rows)), SIZES["gsm8k"]))

    rows = sets.read_rows(sets.fetch("mmlu_pro", local_dir)["data"])
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["question_id"])
    picked = []
    for cat in sorted(by_cat):
        picked += rng(f"mmlu_pro:{cat}").sample(sorted(by_cat[cat]), SIZES["mmlu_pro_per_category"])
    out["mmlu_pro"] = sorted(picked)
    out["mmlu_pro_categories"] = sorted(by_cat)

    files = sets.fetch("bfcl", local_dir)
    for cat in ("simple", "multiple"):
        ids = sorted((r["id"] for r in sets.read_rows(files[cat])), key=lambda s: int(s.rsplit("_", 1)[1]))
        out[f"bfcl_{cat}"] = sorted(rng(f"bfcl:{cat}").sample(ids, SIZES[f"bfcl_{cat}"]), key=lambda s: int(s.rsplit("_", 1)[1]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--local-dir", default=None, help="read the pinned files from here instead of the Hub")
    args = ap.parse_args(argv)
    out = build(args.local_dir)
    sets.SUBSETS.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print({k: len(v) if isinstance(v, list) else v for k, v in out.items()})


if __name__ == "__main__":
    main()
