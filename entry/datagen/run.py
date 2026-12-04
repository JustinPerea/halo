"""Run the training-data pipeline, step by step, into one run folder.

  python datagen/run.py --out RUN --mock [--per-cell 4 --pairs 6]                 # no model, no cost
  python datagen/run.py --out RUN --allow-paid --ledger LEDGER.md --state SPEND_DIR \\
                        [--steps bank,items,lines,filter,build] [--per-cell N --pairs M] [--workers W]

Steps (each skips what its output file already holds, so a stopped run starts again where it was):
  bank     draft the training and held-out banks, keep them apart, run the spread check    RUN/banks/
  items    training items from training seeds                                               RUN/items.jsonl
  lines    the teacher's candidate lines                                                    RUN/lines.jsonl
  filter   plain checks and the filter model's reading, one row per candidate               RUN/decisions.jsonl
  build    select, dedupe, overlap check, dataset rows; run_report.md   RUN/dataset/, RUN/run_report.md

--mock runs a local stand-in server for both models; its output is marked and the build says so. A live run
reads its keys from HALO_<PARTNER>_API_KEY (start it through with-key) and needs --allow-paid. Every call
goes through the budget guard and into the ledger. --teacher picks the teacher's host from settings.json
teacher.hosts (default teacher.use, Baseten).
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datagen import build, filter as filt, lines  # noqa: E402
from datagen.common import (FILTER_PATH, PROMPTS_PATH, SETTINGS_PATH, read_json, read_jsonl,  # noqa: E402
                            resolve_teacher, source_name, write_json, write_jsonl)
from datagen.draft_bank import Drafter  # noqa: E402
from eval.judge import load_prompt  # noqa: E402
from feeling_notes import load_values  # noqa: E402
from feeling_notes.bank import validate  # noqa: E402
from providers import Client, Ledger  # noqa: E402

STEPS = ("bank", "items", "lines", "filter", "build")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


@contextlib.contextmanager
def clients(args, settings, prompts, values):
    """(teacher client, filter client), with a mock server running for the length of the block when --mock."""
    ledger = Ledger(args.ledger, args.purpose)
    try:
        if args.mock:
            from datagen.mock import MockModel
            from providers.mock_server import MockServer
            with MockServer(MockModel(prompts, load_prompt(), values)) as srv:
                t = Client("mock", "mock/teacher", ledger, args.state, base_url=srv.url, backoff_seconds=0)
                f = Client("mock", "mock/filter", ledger, args.state, base_url=srv.url, backoff_seconds=0)
                yield t, f
        else:
            t = Client(settings["teacher"]["provider"], settings["teacher"]["model"], ledger, args.state,
                       allow_paid=args.allow_paid)
            f = Client(settings["filter"]["provider"], settings["filter"]["model"], ledger, args.state,
                       allow_paid=args.allow_paid)
            yield t, f
    finally:
        ledger.close()


def step_bank(run, teacher, prompts, settings, values):
    bdir = os.path.join(run, "banks")
    paths = {p: os.path.join(bdir, f"{p}.json") for p in ("train", "heldout")}
    if all(os.path.exists(p) for p in paths.values()):
        log("bank: both banks are there")
        return
    d = Drafter(teacher, prompts, settings, values, log=log)
    reports = {}
    if os.path.exists(paths["train"]):
        train = validate(read_json(paths["train"]), values)
    else:
        log("bank: drafting the training bank")
        train = d.bank("train", None)
        train, reports["train"] = d.fix_spread(train, None)
        write_json(paths["train"], train)
    log("bank: drafting the held-out bank")
    held = d.bank("heldout", train, other=train)
    held = d.separate(train, held)
    held, reports["heldout"] = d.fix_spread(held, train)
    write_json(paths["heldout"], held)
    write_json(os.path.join(bdir, "spread.json"), reports)
    for part, reps in reports.items():
        last = reps[-1]
        log(f"bank: {part} spread over {last['seeds']} {last['namespace']} seeds: "
            + ", ".join(f"{b} {s:.1%}" for b, s in last["share"].items())
            + (f"; missing {last['missing']}" if last["missing"] else "")
            + (f"; {last['dominates']} dominates" if last["dominates"] else "")
            + f" ({len(reps) - 1} redraft(s))")


def main(argv=None, make_clients=None) -> int:
    """make_clients(args, settings, prompts, values) replaces clients() (tests only)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--allow-paid", action="store_true")
    ap.add_argument("--ledger", help="the platform ledger (default for --mock: RUN/ledger.md)")
    ap.add_argument("--state", help="the budget's spend folder, shared by every run (default for --mock: RUN/state)")
    ap.add_argument("--purpose", default="training data")
    ap.add_argument("--teacher", help="the teacher's host, a key of settings.json teacher.hosts (default teacher.use)")
    ap.add_argument("--per-cell", type=int, default=4)
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--items-max-scan", type=int, help="seeds scanned for cells (default: settings.json)")
    ap.add_argument("--eval-items", help="the eval's items file, to check prompts against")
    ap.add_argument("--title", default="Feeling strength in character lines")
    args = ap.parse_args(argv)
    if args.mock:
        args.ledger = args.ledger or os.path.join(args.out, "ledger.md")
        args.state = args.state or os.path.join(args.out, "state")
    elif not (args.ledger and args.state):
        ap.error("a live run needs --ledger and --state")
    steps = [s for s in args.steps.split(",") if s]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        ap.error(f"unknown steps {bad}")
    os.makedirs(args.out, exist_ok=True)
    prompts, settings, fsettings = read_json(PROMPTS_PATH), read_json(SETTINGS_PATH), read_json(FILTER_PATH)
    try:
        settings = resolve_teacher(settings, args.teacher)
    except ValueError as e:
        ap.error(str(e))
    log(f"teacher: {source_name(settings['teacher']['provider'], settings['teacher']['model'])}"
        + (" (not called: --mock)" if args.mock else ""))
    values = load_values()
    run = args.out
    items_path, lines_path = os.path.join(run, "items.jsonl"), os.path.join(run, "lines.jsonl")
    dec_path = os.path.join(run, "decisions.jsonl")
    with (make_clients or clients)(args, settings, prompts, values) as (teacher, filter_client):
        if "bank" in steps:
            step_bank(run, teacher, prompts, settings, values)
        train = validate(read_json(os.path.join(run, "banks", "train.json")), values)
        if "items" in steps and not os.path.exists(items_path):
            max_scan = args.items_max_scan or settings["items_max_scan"]
            items, shortfall = lines.training_items(train, values, args.per_cell, args.pairs, max_scan)
            write_jsonl(items_path, items)
            write_json(os.path.join(run, "items_shortfall.json"),
                       [[c[0], c[1], n] for c, n in sorted(shortfall.items(), key=str)])
            log(f"items: {len(items)}; cells short after {max_scan} seeds: "
                + (", ".join(f"{c[0]} {c[1]} ({n})" for c, n in sorted(shortfall.items(), key=str)) or "none"))
        items = read_jsonl(items_path)
        if "lines" in steps:
            c = lines.write_lines(items, teacher, prompts, settings, lines_path, args.workers, log)
            log(f"lines: asked {c['asked']}, unreadable {c['unreadable']}, already there {c['already']}")
        if "filter" in steps:
            n = filt.run_filter(items, lines_path, filter_client, fsettings, values, dec_path, args.workers, log)
            log(f"filter: {n} items read")
        if "build" in steps:
            held = validate(read_json(os.path.join(run, "banks", "heldout.json")), values)
            problems = build.check_provenance(train, args.mock) + build.check_provenance(held, args.mock)
            decisions = read_jsonl(dec_path)
            kept = filt.select(items, decisions, fsettings)
            rates = filt.keep_rates(items, decisions, kept)
            kept, dupes = build.dedupe(kept)
            eval_items = read_jsonl(args.eval_items) if args.eval_items else None
            ov = build.overlap_check(kept, train, held, values, settings["overlap_seeds"], eval_items)
            teacher_src = source_name(teacher.provider, teacher.model)
            rows = build.rows_of(kept, teacher_src, source_name(filter_client.provider, filter_client.model))
            if any(r["teacher"].startswith("mock:") for r in rows) and not args.mock:
                problems.append("rows come from the mock provider")
            report = {"keep_rates": rates, "dropped_as_duplicates": dupes, "overlap": ov,
                      "provenance_problems": problems, "rows": len(rows)}
            if problems or ov["leaks"]:
                write_json(os.path.join(run, "build_refused.json"), report)
                log(f"build: refused: {problems + ov['leaks']}")
                return 1
            run_report = build.run_report_text(rows, settings, fsettings, values, dupes, args.mock, args.title)
            build.write_dataset(run, rows, run_report, report)
            log(f"build: {len(rows)} rows ({dupes} duplicates dropped); keep rates in build_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
