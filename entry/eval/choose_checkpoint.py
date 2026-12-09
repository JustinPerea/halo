"""Apply checkpoint_rule.json: which checkpoint of train-1 is submitted.

  python eval/choose_checkpoint.py --curve-dir RUNS/curve-1 --out choice.json

Reads only the rule, each candidate's dev-1 order score (judge-j0/ck<N>/dev/score.json) and the held-apart IFEval
pass rates (judge-j0/ifeval-base.json and judge-j0/ifeval-ck<N>.json), plus the settings files that name the judge
for the status clause. It opens no eval-subset score and no reported general-check file; the record it writes lists
every path it opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from fractions import Fraction

_ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ENTRY not in sys.path:
    sys.path.insert(0, _ENTRY)

from eval import judge_check, report_scores, run_eval  # noqa: E402

RULE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoint_rule.json")
JUDGE_DIR = "judge-j0"
DEV_SLACK = Fraction(2, 100)


class Reader:
    """Reads JSON files and remembers the path of each one."""

    def __init__(self):
        self.files_read = []

    def json(self, path: str):
        self.files_read.append(path)
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def sha256(self, path: str) -> str:
        self.files_read.append(path)
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()


def load_rule(path: str, reader: Reader) -> dict:
    return reader.json(path)


def pass_rate(record: dict) -> Fraction:
    """passed / n exactly, so a drop that is exactly half the default's is not lost to rounding."""
    return Fraction(record["passed"], record["n"])


def read_inputs(curve_dir: str, rule: dict, reader: Reader) -> tuple:
    """({step: D}, {step: F}) as exact fractions: dev order score, and the base's IFEval pass rate minus the
    checkpoint's. A missing file raises FileNotFoundError naming it."""
    base = pass_rate(reader.json(os.path.join(curve_dir, JUDGE_DIR, "ifeval-base.json")))
    dev, drop = {}, {}
    for step in rule["candidates"]:
        label = f"ck{step}"
        score = reader.json(os.path.join(curve_dir, JUDGE_DIR, label, "dev", "score.json"))
        dev[step] = Fraction(str(score["summary"]["all"]["score"]))
        drop[step] = base - pass_rate(reader.json(os.path.join(curve_dir, JUDGE_DIR, f"ifeval-{label}.json")))
    return dev, drop


def choose(rule: dict, dev: dict, drop: dict) -> int:
    """The rule's formula: 116 (the default) when it loses nothing on IFEval; otherwise the earliest candidate whose
    dev order is within 0.02 of the default's and whose IFEval drop is at most half the default's; else the default."""
    last = rule["default_checkpoint"]
    if drop[last] <= 0:
        return last
    for step in rule["candidates"]:
        if step != last and dev[step] >= dev[last] - DEV_SLACK and drop[step] <= drop[last] / 2:
            return step
    return last


def build_record(rule_sha: str, rule: dict, dev: dict, drop: dict, files_read: list) -> dict:
    chosen = choose(rule, dev, drop)
    return {"chosen": chosen, "lines_run": "eval-1" if chosen == rule["default_checkpoint"] else "eval-2",
            "rule_sha256": rule_sha, "files_read": files_read,
            "candidates": {f"ck{s}": {"D": float(dev[s]), "F": round(float(drop[s]), 4)} for s in rule["candidates"]}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--curve-dir", required=True)
    ap.add_argument("--rule", default=RULE_PATH)
    ap.add_argument("--settings", default=run_eval.SETTINGS_PATH)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    reader = Reader()
    rule = load_rule(args.rule, reader)
    rule_sha = reader.sha256(args.rule)
    dev, drop = read_inputs(args.curve_dir, rule, reader)
    judge = reader.json(args.settings)["judge"]
    clause = report_scores.judge_clause(judge, judge_check.validate_judge_check(reader.json(judge_check.JUDGE_CHECK_PATH)),
                                       provisional=False)
    record = build_record(rule_sha, rule, dev, drop, reader.files_read)
    for step in rule["candidates"]:
        print(f"ck{step} D={float(dev[step])} F={round(float(drop[step]), 4)} {clause}")
    print(f"chosen: ck{record['chosen']} (lines from {record['lines_run']})")
    run_eval.write_json(args.out, record)
    return 0


if __name__ == "__main__":
    sys.exit(main())
