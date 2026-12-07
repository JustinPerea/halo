"""Dev items: pairs from the dev seeds with the training bank, for runs that tune on dev only (PLAN, piece 11).

    python eval/dev_items.py --bank TRAIN_BANK.json --pairs N --out DIR

Writes DIR/items.jsonl and DIR/pairs.json in the form run_eval.py's items step writes them, drawn the same way as
the eval's pairs (eval_settings.json "pairs": per_word, shown_only, feeling_cap) but from the dev namespace, which
reads the training bank. run_eval.py --steps lines (and later steps) then reads them from DIR as it would its own.
The eval and fresh seeds and the held-out bank are never read here.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from datagen.common import append_jsonl, read_json, write_json  # noqa: E402
from eval.run_eval import SETTINGS_PATH, make_items  # noqa: E402
from feeling_notes import load_values  # noqa: E402
from feeling_notes.bank import validate  # noqa: E402

NAMESPACE = "dev"


def dev_items(bank: dict, values: dict, settings: dict, n: int) -> tuple:
    """(items, pairs) for n dev pairs, drawn with the eval's pair settings."""
    if bank.get("partition") != "train":
        raise ValueError(f"dev items read the training bank; this bank's partition is {bank.get('partition')!r}")
    counts = {k: v for k, v in settings["pairs"].items() if k not in ("eval", "fresh", "about")}
    counts[NAMESPACE] = n
    return make_items(bank, values, counts, namespaces=(NAMESPACE,))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bank", required=True)
    ap.add_argument("--pairs", type=int, required=True)
    ap.add_argument("--settings", default=SETTINGS_PATH)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    values = load_values()
    items, pairs = dev_items(validate(read_json(a.bank), values), values, read_json(a.settings), a.pairs)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "items.jsonl")):
        raise SystemExit(f"{a.out} already holds items.jsonl")
    append_jsonl(os.path.join(a.out, "items.jsonl"), items)
    write_json(os.path.join(a.out, "pairs.json"), pairs)
    print(f"dev items: {len(items)} from {len(pairs)} pairs into {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
