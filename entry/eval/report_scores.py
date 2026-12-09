"""Print the order scores of scored eval runs with the judge status beside every figure, and the general
check's deltas with their intervals.

  python eval/report_scores.py --runs RUN [RUN ...] [--provisional] [--out FILE]

Each RUN is a folder with score.json (and general/report.json when the general step ran). The judge is read
from the runs' recorded settings; the validation clause comes from submission/settings.json through
fill.judge_note. Runs judged by different judges or settings, or a base and a tuned run of one seed on other
pairs, are refused.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys

_ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ENTRY not in sys.path:
    sys.path.insert(0, _ENTRY)

from eval import run_eval  # noqa: E402
from submission import fill  # noqa: E402

ROLES = ("base", "tuned")
NAMESPACES = ("all",) + run_eval.NAMESPACES


def load_runs(run_dirs: list) -> list:
    """Each run's score.json with its folder and its general report (None when absent), in the order given."""
    runs = []
    for d in run_dirs:
        score = run_eval.read_json(os.path.join(d, "score.json"))
        gpath = os.path.join(d, "general", "report.json")
        runs.append({"dir": d, "score": score, "role": score["role"],
                     "seed": score["settings"]["generation"]["seed"],
                     "general": run_eval.read_json(gpath) if os.path.exists(gpath) else None})
    return runs


def check_runs(runs: list) -> dict:
    """The one judge of all runs. Refuses another judge, other settings (apart from the seed) or two roles of one
    seed on different pairs."""
    if not runs:
        raise ValueError("no runs given")
    judges = {(r["score"]["settings"]["judge"]["model"], r["score"]["settings"]["judge"]["revision"]) for r in runs}
    if len(judges) > 1:
        raise ValueError(f"the runs were judged by different judges: {sorted(judges)}")

    def core(settings):
        s = copy.deepcopy(settings)
        s["generation"].pop("seed")
        return run_eval.settings_sha(s)

    if len({core(r["score"]["settings"]) for r in runs}) > 1:
        raise ValueError("the runs were scored under different settings")
    by_seed = {}
    for r in runs:
        by_seed.setdefault(r["seed"], set()).add(r["score"]["pairs_sha256"])
    for seed, shas in by_seed.items():
        if len(shas) > 1:
            raise ValueError(f"seed {seed}: the runs differ in pairs_sha256 {sorted(shas)}")
    return runs[0]["score"]["settings"]["judge"]


def judge_clause(judge: dict, settings: dict, provisional: bool) -> str:
    """The status written beside an order figure: the judge as run, whether it passed its check against the
    team lead's labels, and 'provisional' until the final judge is named."""
    note = fill.judge_note(settings)
    if not note:
        jc = settings.get("judge_check")
        note = ("judge validated" + (f": against the team lead's labels it agreed on {jc['agreed']:g} of "
                                     f"{jc['decided']:g} decided pairs, pass mark {jc['pass_mark']:g}" if jc else ""))
    clause = f"[judge {judge['model']} at {judge['revision'][:12]}; {note}"
    return clause + ("; provisional until the final judge is named]" if provisional else "]")


def interval(block: dict) -> str:
    lo, hi = block["interval_95"]
    return f"[{lo}, {hi}]"


def order_lines(runs: list, clause: str, namespaces: tuple = NAMESPACES, per_seed_diffs: bool = True) -> list:
    """One line per figure: each run's score, the mean over seeds per role, and tuned minus base (per seed too
    unless per_seed_diffs is off), for the given namespaces."""
    out, score = [], {}
    for r in sorted(runs, key=lambda r: (ROLES.index(r["role"]), r["seed"])):
        for ns in namespaces:
            if ns in r["score"]["summary"]:
                b = r["score"]["summary"][ns]
                score[(r["role"], ns, r["seed"])] = b["score"]
                out.append(f"order {r['role']} {ns} seed {r['seed']}: {b['score']} (95% interval {interval(b)}) "
                           f"{clause}")
    keys = sorted(score, key=lambda k: (ROLES.index(k[0]), NAMESPACES.index(k[1]), k[2]))
    for role in ROLES:
        for ns in namespaces:
            vals = [score[k] for k in keys if k[:2] == (role, ns)]
            if vals:
                out.append(f"order mean of {len(vals)} seeds {role} {ns}: {round(sum(vals) / len(vals), 4)} {clause}")
    diffs = {}
    for ns in namespaces:
        for seed in sorted({k[2] for k in keys}):
            if ("base", ns, seed) in score and ("tuned", ns, seed) in score:
                d = round(score[("tuned", ns, seed)] - score[("base", ns, seed)], 4)
                diffs.setdefault(ns, []).append(d)
                if per_seed_diffs:
                        out.append(f"order tuned minus base {ns} seed {seed}: {d} {clause}")
    for ns, vals in diffs.items():
        out.append(f"order mean of {len(vals)} seeds tuned minus base {ns}: {round(sum(vals) / len(vals), 4)} {clause}")
    return out


def general_lines(runs: list) -> list:
    """The general check's sets per run: base, adapter, delta and its interval; a set whose interval lies wholly
    below zero is named as a drop."""
    out = []
    for r in sorted(runs, key=lambda r: (ROLES.index(r["role"]), r["seed"])):
        for row in (r["general"] or {}).get("sets", []):
            line = f"general {r['role']} seed {r['seed']} {row['set']} (n {row['n']}): base {row['base']}"
            if "adapter" in row:
                lo, hi = row["delta_ci95"]
                line += f", adapter {row['adapter']}, delta {row['delta']:g}, 95% interval [{lo:g}, {hi:g}]"
                if hi < 0:
                    line += ", DROP: the interval lies below zero"
            out.append(line)
    return out


def report(run_dirs: list, settings_path: str = fill.SETTINGS_PATH, provisional: bool = False) -> str:
    runs = load_runs(run_dirs)
    judge = check_runs(runs)
    clause = judge_clause(judge, run_eval.read_json(settings_path), provisional)
    return "\n".join(order_lines(runs, clause) + general_lines(runs))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, metavar="DIR")
    ap.add_argument("--settings", default=fill.SETTINGS_PATH, help="the submission settings holding judge_check")
    ap.add_argument("--provisional", action="store_true", help="mark every order figure provisional")
    ap.add_argument("--out", help="also write the report to this file")
    args = ap.parse_args(argv)
    text = report(args.runs, args.settings, args.provisional)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
