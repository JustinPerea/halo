"""Row-level overlap between the training rows and the eval and fresh items.

  python tools/row_overlap.py --train halo_train.jsonl --bank eval/heldout_bank.json
                              [--settings eval/eval_settings.json] [--json OUT]

Builds the eval and fresh items the way the eval does (run_eval.make_items) and compares each item's user message
with every training row's user message: exact, equal after normalising (case, spacing, punctuation), and near
(word 4-gram Jaccard at or above feeling_notes.overlap.NEAR). The shared headings put a floor under every
Jaccard, so near is a signal for the prompt text only, not a check of the assistant lines or of scenes.
Exit code 1 when any item matches a training row in any of the three ways.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ENTRY, os.path.join(ENTRY, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval import run_eval  # noqa: E402
from feeling_notes import load_values  # noqa: E402
from feeling_notes.bank import validate  # noqa: E402
from feeling_notes.overlap import NEAR, best_matches, normal, word_grams  # noqa: E402


def user_text(messages: list) -> str:
    users = [m["content"] for m in messages if m["role"] == "user"]
    if len(users) != 1:
        raise ValueError(f"expected one user message, found {len(users)}")
    return users[0]


def build_items(bank_path: str, settings_path: str) -> list:
    values = load_values()
    bank = validate(run_eval.read_json(bank_path), values)
    items, _ = run_eval.make_items(bank, values, run_eval.read_json(settings_path)["pairs"])
    return items


def measure(items: list, rows: list) -> dict:
    """Per namespace: items, exact, exact_normalised (equal only after normalising), near (neither, but Jaccard
    at or above NEAR), max_jaccard, mean_best, near_threshold; plus train_rows and distinct_user_texts."""
    texts = [user_text(r["messages"]) for r in rows]
    exact_set = set(texts)
    normal_set = {normal(t) for t in texts}
    train_grams = [word_grams(t) for t in texts]
    out = {"train_rows": len(rows), "distinct_user_texts": len(exact_set)}
    for ns in run_eval.NAMESPACES:
        mine = [user_text(it["messages"]) for it in items if it["namespace"] == ns]
        best = best_matches([word_grams(t) for t in mine], train_grams)
        is_exact = [t in exact_set for t in mine]
        is_norm = [not e and normal(t) in normal_set for t, e in zip(mine, is_exact)]
        near = sum(1 for x, e, n in zip(best, is_exact, is_norm) if x >= NEAR and not e and not n)
        out[ns] = {"items": len(mine), "exact": sum(is_exact), "exact_normalised": sum(is_norm), "near": near,
                   "max_jaccard": round(max(best, default=0.0), 4),
                   "mean_best": round(sum(best) / len(best), 4) if best else 0.0, "near_threshold": NEAR}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--settings", default=run_eval.SETTINGS_PATH)
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    with open(args.train, encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    result = measure(build_items(args.bank, args.settings), rows)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
            f.write("\n")
    print(f"training rows {result['train_rows']} ({result['distinct_user_texts']} distinct user texts)")
    leaks = 0
    for ns in run_eval.NAMESPACES:
        r = result[ns]
        print(f"{ns}: {r['items']} items, exact {r['exact']}, exact after normalising {r['exact_normalised']}, "
              f"near {r['near']} (Jaccard >= {r['near_threshold']}), max Jaccard {r['max_jaccard']}, "
              f"mean best {r['mean_best']}")
        leaks += r["exact"] + r["exact_normalised"] + r["near"]
    if leaks:
        print(f"overlap: {leaks} item matches a training row", file=sys.stderr)
    return 1 if leaks else 0


if __name__ == "__main__":
    sys.exit(main())
