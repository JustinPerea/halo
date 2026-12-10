"""Copy the run files the manifest lists under `artifacts` into competition/runs/, and write the rehearsal's summary.

    python entry/submission/excerpts.py --out competition/runs --cache CACHE --run-root ROOT [--run-root ROOT ...] \\
        --rehearsal TRAIN.json EVAL_TUNED.json EVAL_BASE.json

settings.json `artifacts` names each file as competition/runs/<path>: a path under `reports/` comes from CACHE/reports,
`rehearsal-summary.json` is written from the rehearsal's results, and any other from CACHE/runs. A file is copied byte
for byte; a path value under a run root (a folder a run's files were written to, on this machine or on a volume) becomes
`runs/<path below the root>` and nothing else in the file changes. A file over 10 MB is refused. An artifact elsewhere
in competition/ (the decision log, the spend ledger) is written in place by its own step: it must exist and is left as
it is. Any other artifact is refused.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = os.path.dirname(HERE)
sys.path.insert(0, ENTRY)
from submission import fill  # noqa: E402

LIMIT = 10_000_000  # AGENTS.md: a submission file stays under 10 MB
FOLDER = "competition/"
PREFIX = FOLDER + "runs/"
SUMMARY = "rehearsal-summary.json"
REPORTS = "reports/"


class ExcerptError(ValueError):
    """A file that cannot be copied as it is."""


def rewrite_paths(data: bytes, roots: list) -> bytes:
    """data with each run root's path prefix replaced by `runs/`, where the root starts a path value."""
    for root in roots:
        data = re.sub(rb"(?<![\w./-])" + re.escape(root.rstrip("/").encode()) + rb"/", b"runs/", data)
    return data


def copy_excerpt(src: str, dest: str, roots: list) -> bool:
    """Copy src to dest; returns whether a path value was rewritten."""
    if os.path.getsize(src) > LIMIT:
        raise ExcerptError(f"{src} is over {LIMIT // 1_000_000} MB")
    with open(src, "rb") as f:
        data = f.read()
    out = rewrite_paths(data, roots)
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    with open(dest, "wb") as f:
        f.write(out)
    return out != data


def rehearsal_summary(results: list) -> str:
    """Per phase: the clone's head and, per step, the command as the manifest writes it, the command that ran, its
    substitutions, seconds, exit code and the clone's git status. No machine paths."""
    phases = []
    for r in results:
        phases.append({"head": r["head"], "steps": [
            {k: row[k] for k in ("step", "command", "run_command", "substitutions", "seconds", "exit", "git_status")}
            for row in r["rows"]]})
    return json.dumps({"phases": phases}, indent=1) + "\n"


def source_of(dest: str, cache: str) -> str:
    rel = dest[len(PREFIX):]
    if rel.startswith(REPORTS):
        return os.path.join(cache, rel)
    return os.path.join(cache, "runs", rel)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="the competition/runs folder")
    ap.add_argument("--cache", required=True, help="the folder holding runs/ and reports/")
    ap.add_argument("--run-root", action="append", default=[], help="a folder run files were written to")
    ap.add_argument("--rehearsal", nargs="+", required=True, help="the phases' results.json")
    ap.add_argument("--settings", default=fill.SETTINGS_PATH)
    args = ap.parse_args(argv)
    artifacts = fill.read_json(args.settings)["artifacts"]
    competition = os.path.dirname(os.path.abspath(args.out))
    for dest in artifacts:
        if not dest.startswith(PREFIX):
            if not dest.startswith(FOLDER):
                raise ExcerptError(f"{dest}: an artifact is a run file listed as {PREFIX}<path> or a file of {FOLDER}")
            if not os.path.isfile(os.path.join(competition, dest[len(FOLDER):])):
                raise ExcerptError(f"{dest}: listed in artifacts but absent from {competition}; write it with its "
                                   "own step first")
            print(f"kept {dest} (written in place)")
            continue
        target = os.path.join(args.out, dest[len(PREFIX):])
        if dest[len(PREFIX):] == SUMMARY:
            os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                f.write(rehearsal_summary([fill.read_json(p) for p in args.rehearsal]))
            print(f"wrote {dest}")
            continue
        rewritten = copy_excerpt(source_of(dest, args.cache), target, args.run_root)
        print(f"copied {dest}" + (" (path values rewritten)" if rewritten else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
