"""Carry a change of the judge's validation status (eval/judge_check.json) to every surface that states it.

  python -m viz.refresh_judge_status --manifest M --description D --template T [--dry-run]

Run from the entry folder. In order: the file is read and validated (an incomplete file stops here and nothing is
written); judge.status of schema.json in both export builds is rewritten, no other export byte moves; the export
scan reruns; the order report, the card text (with the rehearsal and dev-line sections when their inputs exist), the manifest and the description are rebuilt; both Space builds are
restaged, which rebuilds numbers.json and the writeup. Every input defaults to the run root; the stage options left unset take
space/publish_space.py's own defaults. Prints JUDGE_REFRESH_OK and the files whose bytes changed.
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import io
import os
import sys

_ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ENTRY, os.path.join(_ENTRY, "space")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_numbers  # noqa: E402
import publish_space  # noqa: E402
from cards import fill_cards  # noqa: E402
from eval import judge_check, report_scores  # noqa: E402
from submission import check as checker  # noqa: E402
from submission import fill  # noqa: E402
from submission.manifest import load  # noqa: E402
from viz import export_points, scan_export  # noqa: E402

CACHE = os.path.expanduser("~/.cache/halo-vis")
DEFAULT_REHEARSAL = os.path.join(CACHE, "rehearsal", "train", "results.json")
DEFAULT_TRAIN_LOSSES = os.path.join(CACHE, "runs", "train-1", "loss_per_step.json")
DEFAULT_DEV_LINE_CHECKS = os.path.join(CACHE, "reports", "dev-line-checks.json")
EXPORTS = {"default": "export", "notrain": "export-notrain"}
STAGE_OPTIONS = ("pin", "hub", "choice", "projection-meta", "overlap", "third-party", "vendor-pin", "vendor-cache",
                 "names", "source", "root", "loss")


class RefreshError(Exception):
    pass


def sha256_of(path: str):
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge-check", default=judge_check.JUDGE_CHECK_PATH)
    ap.add_argument("--export-root", default=os.path.join(CACHE, "viz"), help="holds export/ and export-notrain/")
    ap.add_argument("--points-meta", default=os.path.join(CACHE, "viz", "points-meta.json"))
    ap.add_argument("--reviewed-allow", default=os.path.join(CACHE, "viz", "scan-reviewed.json"))
    ap.add_argument("--dev-lines", nargs="+", help="default: the base dev run's lines and every curve checkpoint's")
    ap.add_argument("--runs-root", default=os.path.join(CACHE, "runs", "eval-1"), help="holds eval-{base,tuned}-seedN")
    ap.add_argument("--reports", default=os.path.join(CACHE, "reports"))
    ap.add_argument("--cards-out", default=os.path.join(CACHE, "runs", "eval-1", "card"))
    ap.add_argument("--train-file", default=os.path.join(CACHE, "inputs", "feeling-lines-sft", "halo_train.jsonl"))
    ap.add_argument("--train-config", help="default: the training config fill.py and fill_cards.py name")
    ap.add_argument("--settings", default=fill.SETTINGS_PATH)
    ap.add_argument("--rehearsal", help="the rehearsal's train-phase results.json (default: the rehearsal's own "
                                        "file, when it exists), so the refill keeps run.minutes")
    ap.add_argument("--train-losses", default=DEFAULT_TRAIN_LOSSES,
                    help="the published run's loss_per_step.json, which the card compares with the rehearsal's")
    ap.add_argument("--dev-line-checks", help="eval/line_checks.py --json output for the card's dev-line table "
                                              "(default: the reports folder's dev-line-checks.json, when it exists)")
    ap.add_argument("--dev-columns", default="dev-base=Base,dev-ck116=Fine-tuned",
                    help="the runs of --dev-line-checks the card shows, in order")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--description", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--stage-root", default=os.path.join(CACHE, "viz", "space-build"), help="gets default/ and notrain/")
    for name in STAGE_OPTIONS:
        ap.add_argument(f"--{name}", help="passed to publish_space stage when set")
    ap.add_argument("--dry-run", action="store_true", help="print the files it would write and write nothing")
    return ap


def rehearsal_path(a):
    return a.rehearsal or (DEFAULT_REHEARSAL if os.path.isfile(DEFAULT_REHEARSAL) else None)


def dev_line_files(a) -> list:
    if a.dev_lines:
        return a.dev_lines
    runs = os.path.join(CACHE, "runs")
    return [os.path.join(runs, "base-dev-1", "dev-base", "lines.jsonl"),
            *sorted(glob.glob(os.path.join(runs, "curve-1", "ck*", "dev", "lines.jsonl")))]


def outputs(a) -> dict:
    """Every file the refresh writes (a folder for a staged build), by step."""
    return {
        "schema": [os.path.join(a.export_root, d, "schema.json") for d in EXPORTS.values()],
        "report": [os.path.join(a.reports, "phase-2-eval.txt")],
        "cards": [os.path.join(a.cards_out, p) for p in ("model/README.md", "dataset/README.md", "pending.txt")],
        "submission": [a.manifest, a.description],
        "stage": [os.path.join(a.stage_root, b) for b in EXPORTS],
    }


def rewrite_status(a, status: str) -> None:
    """Replace judge.status in both exports' schema.json; no other export file records its sha256."""
    for d in EXPORTS.values():
        folder = os.path.join(a.export_root, d)
        path = os.path.join(folder, "schema.json")
        with open(path, "rb") as f:
            old = f.read()
        new = export_points.with_judge_status(old, status)
        if new == old:
            continue
        recorded = hashlib.sha256(old).hexdigest().encode()
        for name in sorted(os.listdir(folder)):
            if name != "schema.json":
                with open(os.path.join(folder, name), "rb") as f:
                    if recorded in f.read():
                        raise RefreshError(f"{d}/{name} records schema.json's sha256; update it with the same rule")
        with open(path, "wb") as f:
            f.write(new)


def scan_exports(a, status: str) -> list:
    sources = scan_export.sources_from_meta(a.points_meta)
    lines, devs = [], dev_line_files(a)
    for d in EXPORTS.values():
        folder = os.path.join(a.export_root, d)
        findings, reviewed = scan_export.scan(folder, sources, devs, status, a.reviewed_allow)
        lines += [f"scan of {folder}", *[f"reviewed: {r}" for r in reviewed], *[f"FINDING: {f}" for f in findings],
                  f"{len(findings)} findings"]
        if findings:
            raise RefreshError("\n".join(lines))
    return lines


def run_quietly(step: str, fn, *args) -> str:
    """fn(*args) with its stdout and stderr captured; the step fails when it returns non-zero."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = fn(*args)
    if rc != 0:
        raise RefreshError(f"{step} failed ({rc}): {err.getvalue().strip() or out.getvalue().strip()}")
    return err.getvalue()


def rebuild_report(a, dirs: dict, provisional: bool) -> None:
    folders = [d for role in ("base", "tuned") for _, d in sorted(dirs[role].items())]
    text = report_scores.report(folders, a.judge_check, provisional)
    os.makedirs(a.reports, exist_ok=True)
    with open(os.path.join(a.reports, "phase-2-eval.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def rebuild_cards(a, dirs: dict) -> None:
    folders = [d for role in ("base", "tuned") for _, d in sorted(dirs[role].items())]
    general = [os.path.join(d, "general", "report.json") for _, d in sorted(dirs["tuned"].items())]
    argv = ["--out", a.cards_out, "--judge-check", a.judge_check, "--score-runs", *folders, "--train-file", a.train_file, "--general", *general]
    if a.train_config:
        argv += ["--train-config", a.train_config]
    rehearsal = rehearsal_path(a)
    if rehearsal:
        argv += ["--rehearsal", rehearsal, "--train-losses", a.train_losses]
    checks = a.dev_line_checks or (DEFAULT_DEV_LINE_CHECKS if os.path.isfile(DEFAULT_DEV_LINE_CHECKS) else None)
    if checks:
        argv += ["--dev-lines", checks, "--dev-columns", a.dev_columns]
    notes = run_quietly("fill_cards", fill_cards.main, argv)
    with open(os.path.join(a.cards_out, "pending.txt"), "w", encoding="utf-8") as f:
        f.write(notes)


def rebuild_submission(a, dirs: dict) -> None:
    argv = ["--manifest", a.manifest, "--description", a.description, "--template", a.template,
            "--settings", a.settings, "--judge-check", a.judge_check,
            "--eval-base", *[d for _, d in sorted(dirs["base"].items())],
            "--eval-tuned", *[d for _, d in sorted(dirs["tuned"].items())]]
    if a.train_config:
        argv += ["--train-config", a.train_config]
    rehearsal = rehearsal_path(a)
    if rehearsal:
        argv += ["--rehearsal", rehearsal]
    run_quietly("fill", fill.main, argv)
    with open(a.manifest, encoding="utf-8") as f:
        manifest = f.read()
    with open(a.description, encoding="utf-8") as f:
        description = f.read()
    with open(a.template, encoding="utf-8") as f:
        template = f.read()
    m = load(manifest)
    errors = checker.check(manifest, description, template, os.path.dirname(os.path.dirname(os.path.abspath(a.manifest))),
                           m["track"], m["extra"]["model"])["errors"]
    if errors:
        raise RefreshError("check.py: " + "; ".join(errors))


def restage(a) -> None:
    for build, export in EXPORTS.items():
        argv = ["stage", "--out", os.path.join(a.stage_root, build), "--export-root", a.export_root,
                "--runs", a.runs_root, "--judge-check", a.judge_check, "--manifest", a.manifest,
                "--description", a.description, "--settings", a.settings, "--scan-reviewed", a.reviewed_allow,
                "--inline-data"]
        if build == "notrain":
            argv.append("--no-train-text")
        for name in STAGE_OPTIONS:
            if getattr(a, name.replace("-", "_")):
                argv += [f"--{name}", getattr(a, name.replace("-", "_"))]
        run_quietly(f"stage {build}", publish_space.main, argv)


def refresh(a) -> tuple:
    """(verdict, scan lines, files changed). Raises RefreshError, judge_check.JudgeCheckError or the failing step's
    error."""
    check = judge_check.read_judge_check(a.judge_check)
    plan = outputs(a)
    written = [p for key in ("schema", "report", "cards", "submission") for p in plan[key]]
    staged = [f"restaged {p}" for p in plan["stage"]]
    if a.dry_run:
        return check["verdict"], [], written + staged
    before = {p: sha256_of(p) for p in written}
    status = export_points.run_time_judge_status(a.judge_check)
    dirs = build_numbers.run_dirs(a.runs_root)
    rewrite_status(a, status)
    scanned = scan_exports(a, status)
    rebuild_report(a, dirs, check["verdict"] == "FAIL")
    rebuild_cards(a, dirs)
    rebuild_submission(a, dirs)
    restage(a)
    return check["verdict"], scanned, [p for p in written if before[p] != sha256_of(p)] + staged


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        verdict, scanned, changed = refresh(a)
    except (RefreshError, judge_check.JudgeCheckError, fill.FillError, fill_cards.FillError,
            build_numbers.NumbersError, publish_space.PublishError, ValueError, OSError) as e:
        print(f"refresh_judge_status: {e}", file=sys.stderr)
        return 2
    print(*scanned, sep="\n")
    print("would write:" if a.dry_run else "changed:")
    print(*changed, sep="\n")
    if not a.dry_run:
        print(f"JUDGE_REFRESH_OK {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
