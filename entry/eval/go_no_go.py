"""The go/no-go verdict for the Ministral track, from a base run's score.json and the threshold in go_no_go.json.

  python go_no_go.py --score RUN/score.json --lines RUN/lines.jsonl [--criterion PATH]

Prints one JSON object. Exit 0: go (score below the threshold). 3: no-go. 2: the input does not match the
criterion (missing score, other pair count, other samples per item), named on stderr.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def fail(field, why):
    print(f"go_no_go: {field}: {why}", file=sys.stderr)
    sys.exit(2)


def read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        fail(path, f"unreadable ({e})")


def dig(obj, dotted):
    for key in dotted.split("."):
        if not isinstance(obj, dict) or key not in obj:
            fail(dotted, "missing")
        obj = obj[key]
    return obj


def lines_shares(path):
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(x) for x in f if x.strip()]
    except (OSError, ValueError) as e:
        fail(path, f"unreadable ({e})")
    if not rows:
        fail(path, "no lines")
    n = len(rows)
    return (sum(1 for r in rows if not (r.get("line") or "").strip()) / n,
            sum(1 for r in rows if "\n" in (r.get("line") or "")) / n)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", required=True)
    ap.add_argument("--lines", required=True)
    ap.add_argument("--criterion", default=os.path.join(HERE, "go_no_go.json"))
    args = ap.parse_args(argv)
    crit = read(args.criterion)
    score_doc = read(args.score)
    score = dig(score_doc, crit["measure"])
    if not isinstance(score, (int, float)) or isinstance(score, bool):
        fail(crit["measure"], f"not a number: {score!r}")
    pairs = dig(score_doc, "summary.all.pairs")
    if pairs != crit["pairs"]:
        fail("summary.all.pairs", f"{pairs}, the criterion needs {crit['pairs']}")
    samples = dig(score_doc, "settings.generation.samples_per_item")
    if samples != crit["samples_per_item"]:
        fail("settings.generation.samples_per_item", f"{samples}, the criterion needs {crit['samples_per_item']}")
    empty, multi = lines_shares(args.lines)
    go = score < crit["go_below"]
    print(json.dumps({"verdict": "go" if go else "no-go", "score": score, "go_below": crit["go_below"],
                      "pairs": pairs, "samples_per_item": samples, "empty_share": round(empty, 4),
                      "multi_line_share": round(multi, 4),
                      "full_name_opener_share": dig(score_doc, "summary.full_name_openers.share")}))
    return 0 if go else 3


if __name__ == "__main__":
    sys.exit(main())
