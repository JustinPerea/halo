"""Run the training-data pipeline, step by step, into one run folder.

  python datagen/run.py --out RUN --mock [--per-cell 4 --pairs 6]                 # no model, no cost
  python datagen/run.py --out RUN --allow-paid --ledger LEDGER.md --state SPEND_DIR \\
                        [--steps bank,items,lines,filter,build] [--per-cell N --pairs M] [--workers W]

Steps (each skips what its output file already holds, so a stopped run starts again where it was):
  bank     draft the training and held-out banks, keep them apart, run the spread check    RUN/banks/
  items    training items from training seeds                                               RUN/items.jsonl
  lines    the writer's candidate lines                                                     RUN/lines.jsonl
  filter   plain checks and the filter model's reading, one row per candidate               RUN/decisions.jsonl
  build    select, dedupe, overlap check, dataset rows; run_report.md   RUN/dataset/, RUN/run_report.md

Estimate the wall-clock time of bank, lines and filter at given limits (no call is made):
  python datagen/run.py --estimate [--lines 15000] [--rpm 15,120] [--tpm 100000,500000] [--items-per-request 1,5]

A live run needs --avoid-names: a file of words no bank, line or dataset row may use (feeling_notes/avoid.py),
made outside the entry. Banks are drafted and repaired against it, the filter drops a line that uses one, and the
build refuses rows or banks that do. --check-cmd runs one more check after the build ({run} is the run folder)
and refuses the dataset when it fails.

--mock runs a local stand-in server for both models; its output is marked and the build says so. A live run
reads its keys from HALO_<PARTNER>_API_KEY (start it through with-key) and needs --allow-paid. Every call
goes through the budget guard and into the ledger. --teacher picks the host that drafts the banks from
settings.json teacher.hosts (default teacher.use: Beam on Baseten), --writer the host that writes the lines
(default teacher.lines_use: GLM-5.3 on Baseten). The build refuses lines from any model but the writer.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import math
import os
import shlex
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from feeling_notes import avoid  # noqa: E402
from datagen import build, filter as filt, lines  # noqa: E402
from datagen.common import (FILTER_PATH, PROMPTS_PATH, SETTINGS_PATH, read_json, read_jsonl,  # noqa: E402
                            resolve_teacher, source_name, write_json, write_jsonl)
from datagen.draft_bank import TEMPLATE_KEYS, DraftFailed, Drafter, _summary, report_fails  # noqa: E402
from eval.judge import load_prompt  # noqa: E402
from eval.line_names import full_name_openers  # noqa: E402
from feeling_notes import load_values  # noqa: E402
from feeling_notes.bank import validate  # noqa: E402
from providers import Client, Ledger  # noqa: E402
from providers.client import TooManyCapped, load_config  # noqa: E402

STEPS = ("bank", "items", "lines", "filter", "build")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


@contextlib.contextmanager
def clients(args, settings, prompts, values):
    """(teacher client, writer client, filter client), with a mock server running for the length of the block when
    --mock. The teacher drafts the banks, the writer writes the candidate lines (settings.json teacher.use and
    teacher.lines_use); when both are one model they are one client."""
    ledger = Ledger(args.ledger, args.purpose)
    try:
        if args.mock:
            from datagen.mock import MockModel
            from providers.mock_server import MockServer
            with MockServer(MockModel(prompts, load_prompt(), values)) as srv:
                t = Client("mock", "mock/teacher", ledger, args.state, base_url=srv.url, backoff_seconds=0)
                f = Client("mock", "mock/filter", ledger, args.state, base_url=srv.url, backoff_seconds=0)
                yield t, t, f
        else:
            t = Client(settings["teacher"]["provider"], settings["teacher"]["model"], ledger, args.state,
                       allow_paid=args.allow_paid)
            tt = settings["teacher"]
            w = t if (tt["lines_provider"], tt["lines_model"]) == (tt["provider"], tt["model"]) else Client(
                tt["lines_provider"], tt["lines_model"], ledger, args.state, allow_paid=args.allow_paid)
            f = Client(settings["filter"]["provider"], settings["filter"]["model"], ledger, args.state,
                       allow_paid=args.allow_paid)
            yield t, w, f
    finally:
        ledger.close()


# Token sizes for the estimate. Our own figures, not measured on a real bank: the write_system text is 875 bytes
# and a mock note about 600 (median of a mock run's 114 items), at about 4 bytes a token for English; three
# lines of at most 30 words in a JSON array come to about 100 tokens. Generation speed is an assumption.
EST = {"system_tokens": 230, "note_tokens": 150, "out_tokens_per_item": 100, "reasoning_tokens_per_request": 0,
       "output_tokens_per_second": 100.0, "seconds_per_request": 1.0, "workers": 4,
       "bank_requests": 9, "bank_output_tokens": 25_000, "bank_input_tokens": 9 * 1_500,
       "filter_in": 260, "filter_out": 4, "plain_pass": 0.95}


def estimate(lines_wanted: int, rpm: float, tpm: float, items_per_request: int, k: int = 3,
             filter_rpm: float = 60, filter_tpm: float = 400_000, **over) -> dict:
    """Minutes for each step, as the slowest of: the request limit, the token limit, and generation time with
    `workers` requests in flight. The bank is drafted one request at a time. Every figure but the limits comes
    from EST (override any by keyword)."""
    e = {**EST, **over}

    def step(requests, tok_in, tok_out, r, t, workers):
        rate = requests / r if r else 0.0
        token = (tok_in + tok_out) / t if t else 0.0
        gen = (requests * e["seconds_per_request"] + tok_out / e["output_tokens_per_second"]) / workers / 60
        return {"requests": requests, "tokens": tok_in + tok_out, "minutes_by_requests": rate,
                "minutes_by_tokens": token, "minutes_generating": gen, "minutes": max(rate, token, gen)}

    items = math.ceil(lines_wanted / k)
    n = max(1, items_per_request)
    req = math.ceil(items / n)
    lines_in = req * e["system_tokens"] + items * e["note_tokens"]
    lines_out = items * e["out_tokens_per_item"] + req * e["reasoning_tokens_per_request"]
    reads = math.ceil(lines_wanted * e["plain_pass"])
    return {
        "bank": step(e["bank_requests"], e["bank_input_tokens"], e["bank_output_tokens"], rpm, tpm, 1),
        "lines": step(req, lines_in, lines_out, rpm, tpm, e["workers"]),
        "filter": step(reads, reads * e["filter_in"], reads * e["filter_out"], filter_rpm, filter_tpm, e["workers"]),
        "items": items}


def estimate_table(lines_wanted: int, rpms, tpms, ns, k: int, filter_rpm: float, filter_tpm: float) -> str:
    rows = ["| Teacher RPM | Teacher TPM | Items per request | Bank (min) | Lines requests | Lines (min) | "
            "Lines bound by | Filter reads | Filter (min) | Total (h) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for rpm, tpm in zip(rpms, tpms):
        for n in ns:
            r = estimate(lines_wanted, rpm, tpm, n, k, filter_rpm, filter_tpm)
            li = r["lines"]
            bound = max(("requests", li["minutes_by_requests"]), ("tokens", li["minutes_by_tokens"]),
                        ("generation", li["minutes_generating"]), key=lambda x: x[1])[0]
            total = (r["bank"]["minutes"] + li["minutes"] + r["filter"]["minutes"]) / 60
            rows.append(f"| {rpm:g} | {tpm:,.0f} | {n} | {r['bank']['minutes']:.1f} | {li['requests']:,} | "
                        f"{li['minutes']:.0f} | {bound} | {r['filter']['requests']:,} | {r['filter']['minutes']:.0f} | "
                        f"{total:.1f} |")
    return "\n".join(rows)


def estimate_main(argv) -> int:
    ap = argparse.ArgumentParser(description="wall-clock estimate for bank, lines and filter; makes no call")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--lines", type=int, default=15_000)
    ap.add_argument("--rpm", default="15,120", help="teacher requests per minute, comma-separated")
    ap.add_argument("--tpm", default="100000,500000", help="teacher tokens per minute, one per --rpm value")
    ap.add_argument("--items-per-request", default="1,5")
    ap.add_argument("--teacher", help="the teacher's host (default settings.json teacher.use)")
    args = ap.parse_args(argv)
    settings = resolve_teacher(read_json(SETTINGS_PATH), args.teacher)
    f = load_config()["providers"][settings["filter"]["provider"]]
    rpms = [float(x) for x in args.rpm.split(",")]
    tpms = [float(x) for x in args.tpm.split(",")]
    if len(tpms) != len(rpms):
        ap.error("give one --tpm value per --rpm value")
    ns = [int(x) for x in args.items_per_request.split(",")]
    print(f"{args.lines:,} lines at k={settings['lines']['k']}; filter on {settings['filter']['provider']} at "
          f"{f.get('requests_per_minute', 0)} RPM, {f.get('tokens_per_minute', 400_000):,} TPM; assumptions in run.py EST")
    print(estimate_table(args.lines, rpms, tpms, ns, settings["lines"]["k"], f.get("requests_per_minute", 0),
                         f.get("tokens_per_minute", 400_000)))
    return 0


ITEMS_BANK_ABOUT = ("The training bank the items were made from (sha256 of banks/train.json). The items step "
                   "will not use items.jsonl with a different bank: move it aside to make new items.")


def items_bank_path(run: str) -> str:
    return os.path.join(run, "items_bank.json")


def file_sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def items_bank_check(run: str, items_path: str, steps) -> None:
    """Stop when items.jsonl was made from another training bank than the one in banks/ (a repaired bank, say).
    Items made before the record existed (no items_bank.json) are used with a warning."""
    rec_path = items_bank_path(run)
    now = file_sha(os.path.join(run, "banks", "train.json"))
    if not os.path.exists(rec_path):
        log("items: no items_bank.json, so the bank the items came from is not known (items made before Dec 7)")
        return
    made = read_json(rec_path)["train_bank_sha256"]
    if made != now:
        raise SystemExit(f"items: items.jsonl was made from training bank {made[:12]}, but banks/train.json is "
                         f"{now[:12]}; move items.jsonl, items_shortfall.json and items_bank.json aside and run "
                         "the items step again")


def checked_template(d, bank: dict, values: dict) -> tuple:
    """(bank, repaired): the bank validated; a bank that breaks a rule in a part of the shared template (a rule
    added after it was drafted, such as values.json's feel_phrase_rule) gets that part repaired by the teacher
    (Drafter.repair_template_part) instead of stopping the step. Any other problem raises as before."""
    repaired = False
    for _ in range(len(TEMPLATE_KEYS)):
        try:
            return validate(bank, values), repaired
        except ValueError as e:
            where = str(e).split(":")[1].strip() if str(e).startswith("bank:") else ""
            key = where.split(".")[0]
            if key not in TEMPLATE_KEYS:
                raise
            log(f"bank: {bank['partition']} bank's template part {key} breaks a rule ({e}); repairing it")
            bank = d.repair_template_part(bank, key, str(e))
            repaired = True
    return validate(bank, values), repaired


def step_bank(run, teacher, prompts, settings, values):
    """Draft both banks, or check the ones there. A bank that fails the spread or coverage check, or a held-out
    bank that shares strings with the training bank, is repaired; the file it replaces is kept beside it as
    <name>.before-<date>.json. A bank that still fails is written as <name>.failed.json and the step stops."""
    bdir = os.path.join(run, "banks")
    paths = {p: os.path.join(bdir, f"{p}.json") for p in ("train", "heldout")}
    d = Drafter(teacher, prompts, settings, values, log=log)
    there = {p: os.path.exists(paths[p]) for p in paths}
    reports = {}
    template_repaired = False
    if there["train"]:
        train, template_repaired = checked_template(d, read_json(paths["train"]), values)
        reports["train"] = [d.spread(train)]
        if report_fails(reports["train"][-1]):
            log(f"bank: the training bank fails its checks ({_summary(reports['train'][-1])}); redrafting its kinds")
            train, more = d.fix_spread(train, None)
            reports["train"].extend(more[1:])
    else:
        log("bank: drafting the training bank")
        train = d.bank("train", None)
        train, reports["train"] = d.fix_spread(train, None)
    train_changed = not there["train"] or len(reports["train"]) > 1 or template_repaired
    if there["heldout"]:
        held = read_json(paths["heldout"])
        if template_repaired:  # the template is drafted once and shared: the held-out bank takes the repair
            held.update({k: copy.deepcopy(train[k]) for k in TEMPLATE_KEYS})
            held["provenance"]["template_repairs"] = copy.deepcopy(train["provenance"]["template_repairs"])
        held = validate(held, values)
        last = d.spread(held)
        shared = d.clashes(train, held)
        if not shared and not report_fails(last) and not train_changed:
            log("bank: both banks are there and pass their checks")
            return
        if shared:
            log(f"bank: the held-out bank shares strings with the training bank ({sum(map(len, shared.values()))} "
                f"in {', '.join(shared)}); separating it")
        if report_fails(last):
            log(f"bank: the held-out bank fails its checks ({_summary(last)}); repairing it")
    else:
        log("bank: drafting the held-out bank")
        held = d.bank("heldout", train, other=train)
    held, reports["heldout"] = d.keep_apart(train, held)
    failed = [p for p, b in (("train", train), ("heldout", held)) if report_fails(reports[p][-1])]
    if failed:
        for p, b in (("train", train), ("heldout", held)):
            if p in failed:
                write_json(os.path.join(bdir, f"{p}.failed.json"), b)
        write_json(os.path.join(bdir, "spread.failed.json"), reports)
        raise DraftFailed("bank: " + "; ".join(f"{p} still fails ({_summary(reports[p][-1])})" for p in failed)
                          + "; nothing written over")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for p, b in (("train", train), ("heldout", held)):
        if there[p] and read_json(paths[p]) != b:
            os.replace(paths[p], os.path.join(bdir, f"{p}.before-{stamp}.json"))
        write_json(paths[p], b)
    write_json(os.path.join(bdir, "spread.json"), reports)
    for part, reps in reports.items():
        last = reps[-1]
        cov = last.get("coverage") or {}
        log(f"bank: {part} spread over {last['seeds']} {last['namespace']} seeds: "
            + ", ".join(f"{b} {s:.1%}" for b, s in last["share"].items())
            + (f"; missing {last['missing']}" if last["missing"] else "")
            + (f"; {last['dominates']} dominates" if last["dominates"] else "")
            + f" ({len(reps) - 1} redraft(s))")
        if cov:
            log(f"bank: {part} feelings noted over {cov['seeds']} seeds: "
                + ", ".join(f"{f} {v:.1%}" for f, v in cov["share_per_feeling"].items())
                + (f"; short cells: {', '.join(cov['short_cells'])}" if cov["short_cells"] else ""))


def main(argv=None, make_clients=None) -> int:
    """make_clients(args, settings, prompts, values) replaces clients() (tests only)."""
    argv = sys.argv[1:] if argv is None else argv
    if "--estimate" in argv:
        return estimate_main(argv)
    try:
        return _main(argv, make_clients)
    except TooManyCapped as e:
        log(f"stopped: {e}")
        return 3


def _main(argv, make_clients) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--allow-paid", action="store_true")
    ap.add_argument("--ledger", help="the platform ledger (default for --mock: RUN/ledger.md)")
    ap.add_argument("--state", help="the budget's spend folder, shared by every run (default for --mock: RUN/state)")
    ap.add_argument("--purpose", default="training data")
    ap.add_argument("--teacher", help="the teacher's host, a key of settings.json teacher.hosts (default teacher.use)")
    ap.add_argument("--writer", help="the writer's host for the lines, a key of settings.json teacher.hosts (default "
                                     "teacher.lines_use)")
    ap.add_argument("--per-cell", type=int, default=4)
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--items-max-scan", type=int, help="seeds scanned for cells (default: settings.json)")
    ap.add_argument("--eval-items", help="the eval's items file, to check prompts against")
    ap.add_argument("--title", default="Feeling strength in character lines")
    ap.add_argument("--avoid-names", help="avoid file (feeling_notes/avoid.py): words no bank, line or row may use; "
                                          "a live run needs it")
    ap.add_argument("--check-cmd", help="command run after a build, {run} filled with the run folder; a non-zero "
                                        "exit refuses the dataset")
    args = ap.parse_args(argv)
    if args.mock:
        args.ledger = args.ledger or os.path.join(args.out, "ledger.md")
        args.state = args.state or os.path.join(args.out, "state")
    elif not (args.ledger and args.state):
        ap.error("a live run needs --ledger and --state")
    elif not args.avoid_names:
        ap.error("a live run needs --avoid-names (made outside the entry; see feeling_notes/avoid.py)")
    steps = [s for s in args.steps.split(",") if s]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        ap.error(f"unknown steps {bad}")
    os.makedirs(args.out, exist_ok=True)
    prompts, settings, fsettings = read_json(PROMPTS_PATH), read_json(SETTINGS_PATH), read_json(FILTER_PATH)
    try:
        settings = resolve_teacher(settings, args.teacher, args.writer)
    except ValueError as e:
        ap.error(str(e))
    tt = settings["teacher"]
    log(f"teacher (banks): {source_name(tt['provider'], tt['model'])}; writer (lines): "
        f"{source_name(tt['lines_provider'], tt['lines_model'])}" + (" (not called: --mock)" if args.mock else ""))
    values = load_values()
    if args.avoid_names:
        values["avoid_patterns"] = avoid.load(args.avoid_names)
        log(f"avoid file: {len(values['avoid_patterns'])} patterns")
    run = args.out
    items_path, lines_path = os.path.join(run, "items.jsonl"), os.path.join(run, "lines.jsonl")
    dec_path = os.path.join(run, "decisions.jsonl")
    with (make_clients or clients)(args, settings, prompts, values) as (teacher, writer, filter_client):
        if "bank" in steps:
            step_bank(run, teacher, prompts, settings, values)
        train = validate(read_json(os.path.join(run, "banks", "train.json")), values)
        if "items" in steps and not os.path.exists(items_path):
            max_scan = args.items_max_scan or settings["items_max_scan"]
            items, shortfall = lines.training_items(train, values, args.per_cell, args.pairs, max_scan)
            write_jsonl(items_path, items)
            write_json(items_bank_path(run), {"about": ITEMS_BANK_ABOUT, "train_bank_sha256": file_sha(
                os.path.join(run, "banks", "train.json"))})
            write_json(os.path.join(run, "items_shortfall.json"),
                       [[c[0], c[1], n] for c, n in sorted(shortfall.items(), key=str)])
            log(f"items: {len(items)}; cells short after {max_scan} seeds: "
                + (", ".join(f"{c[0]} {c[1]} ({n})" for c, n in sorted(shortfall.items(), key=str)) or "none"))
        items_bank_check(run, items_path, steps)
        items = read_jsonl(items_path)
        if "lines" in steps:
            c = lines.write_lines(items, writer, prompts, settings, lines_path, args.workers, log)
            log(f"lines: asked {c['asked']} in {c['requests']} requests, unreadable {c['unreadable']}, "
                f"asked again alone {c['asked_again_alone']}, already there {c['already']}")
        if "filter" in steps:
            n = filt.run_filter(items, lines_path, filter_client, fsettings, values, dec_path, args.workers, log)
            log(f"filter: {n} items read")
        if "build" in steps:
            held = validate(read_json(os.path.join(run, "banks", "heldout.json")), values)
            problems = build.check_provenance(train, args.mock) + build.check_provenance(held, args.mock)
            decisions, rechecked = filt.recheck(read_jsonl(dec_path), items, fsettings, values)
            if rechecked:
                log(f"build: candidates that pass the plain checks no longer, by check: {rechecked}")
            kept = filt.select(items, decisions, fsettings)
            rates = filt.keep_rates(items, decisions, kept)
            kept, dupes = build.dedupe(kept)
            eval_items = read_jsonl(args.eval_items) if args.eval_items else None
            ov = build.overlap_check(kept, train, held, values, settings["overlap_seeds"], eval_items)
            writer_src = source_name(writer.provider, writer.model)
            wrote = sorted({r.get("teacher") for r in read_jsonl(lines_path)})
            if wrote != [writer_src]:
                problems.append(f"the lines come from {wrote}, not the writer {writer_src}")
            rows = build.rows_of(kept, writer_src, source_name(filter_client.provider, filter_client.model))
            if any(r["teacher"].startswith("mock:") for r in rows) and not args.mock:
                problems.append("rows come from the mock provider")
            problems += build.avoid_problems(rows, [train, held], values)
            problems += build.punctuation_rows(rows)
            problems += build.proverb_rows(rows)
            problems += build.feeling_group_rows(rows, fsettings["plain"].get("filter_feeling_groups"))
            problems += build.addressee_rows(rows)
            problems += build.stated_feeling_rows(rows, fsettings["feeling_nouns"])
            report = {"rechecked": rechecked, "keep_rates": rates, "dropped_as_duplicates": dupes, "overlap": ov,
                      "provenance_problems": problems, "rows": len(rows),
                      "full_name_openers": {
                          "candidates": full_name_openers(items, decisions),
                          "rows": full_name_openers(items, [{"item_id": r["item_id"],
                                                             "line": r["messages"][-1]["content"]} for r in rows])}}
            if problems or ov["leaks"]:
                write_json(os.path.join(run, "build_refused.json"), report)
                log(f"build: refused: {problems + ov['leaks']}")
                return 1
            run_report = build.run_report_text(rows, settings, fsettings, values, dupes, args.mock, args.title,
                                               drafters=build.bank_drafters([train, held]))
            build.write_dataset(run, rows, run_report, report)
            if args.check_cmd:
                cmd = [part.replace("{run}", run) for part in shlex.split(args.check_cmd)]
                done = subprocess.run(cmd, capture_output=True, text=True)
                if done.returncode != 0:
                    refused = os.path.join(run, f"dataset.refused-{time.strftime('%Y%m%d-%H%M%S')}")
                    os.replace(os.path.join(run, "dataset"), refused)
                    write_json(os.path.join(run, "build_refused.json"),
                               dict(report, check_cmd=args.check_cmd, check_exit=done.returncode,
                                    check_output=done.stdout[-4000:] + done.stderr[-2000:]))
                    log(f"build: refused by --check-cmd (exit {done.returncode}); dataset moved to {refused}")
                    return 1
                log("build: --check-cmd passed")
            log(f"build: {len(rows)} rows ({dupes} duplicates dropped); keep rates in build_report.json")
            fn = report["full_name_openers"]
            log(f"build: lines opening with the listener's full name: {fn['candidates']['share']:.1%} of "
                f"candidates, {fn['rows']['share']:.1%} of rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
