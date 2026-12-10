"""Fill the model card and the dataset card from run metadata.

  python cards/fill_cards.py --out DIR [--run RUN] [--ledger LEDGER.md] [--ledger-purpose TEXT ...]
                             [--base-score SCORE.json] [--tuned-score SCORE.json] [--base-revision REV]
                             [--train-config YAML] [--train-file halo_train.jsonl] [--allow-mock]

Writes DIR/model/README.md and DIR/dataset/README.md from model_card.md and dataset_card.md.

  RUN            a data run folder (datagen/run.py): banks/{train,heldout}.json for which model drafted each bank
                 section, build_report.json for keep rates, duplicates and overlap, dataset/data/train.jsonl
                 for counts and the line and filter models, dataset/halo_train.jsonl for its sha256.
  --train-file   a halo_train.jsonl: its line count and sha256 fill the training rows and file sha256 when
                 no RUN holds the dataset build.
  LEDGER.md      the platform ledger (providers/ledger.py); its rows give calls and tokens per model, limited to
                 rows whose purpose is one of the --ledger-purpose values when given (repeat the flag).
  --score-runs   run folders (score.json each) of every seed and both roles; the card's eval section lists the means
                 over seeds and each seed's figures, each line carrying the judge status.
  SCORE.json     the eval command's score.json for the base model and for the fine-tuned one; the general check
                 comes from the fine-tuned run's report (base and adapter sides) unless --general names reports.
  --general      general_check/run_general.py report.json files, one per run, for the general check's table.
  --dev-lines    eval/line_checks.py --json output (dev items only), shown as a table; --dev-columns picks runs.
  --repro        the run records of two runs of the training config (notes/training), compared bitwise.
  --rehearsal    instead of --repro: the clean-clone rehearsal's train-phase results.json (rehearsal/steps.py),
                 whose checkpoints' logged loss is compared step by step with --train-losses, the published
                 run's loss_per_step.json.

Every value no input gives is written as PENDING and listed on stderr. A generating model that third_party.json
does not list, or a mock source without --allow-mock, stops the fill. Nothing is uploaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = os.path.dirname(HERE)
sys.path.insert(0, ENTRY)

from eval import report_scores  # noqa: E402
from eval import judge_check  # noqa: E402

PENDING = "PENDING"
WORDS = ("none", "slight", "mild", "moderate", "strong")
SECTIONS = ("template", "people", "places", "topics", "kinds")
# A provider's slug (the ledger's name for it) to its service name (the sources' name), as datagen/common.SERVICES.
SERVICES = {"baseten": "Baseten", "nebius": "Nebius Token Factory", "openrouter": "OpenRouter", "mock": "mock"}
CARD_NAMESPACES = ("eval", "fresh")
TRAINING_KEYS = ("lora_r", "lora_alpha", "lora_target_modules", "per_device_train_batch_size",
                 "gradient_accumulation_steps", "num_train_epochs", "learning_rate", "lr_scheduler_type",
                 "warmup_steps", "max_length", "packing", "seed", "data_seed", "full_determinism")


class FillError(Exception):
    pass


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def table(head, rows) -> str:
    if not rows:
        return PENDING
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def model_of(source: str) -> str:
    """The model id in a "<service>: <model>" source name."""
    return source.split(": ", 1)[1] if ": " in source else source


def fill(template: str, values: dict) -> tuple:
    """(text, names left PENDING). A slot the values do not hold is PENDING."""
    pending = []

    def one(m):
        v = values.get(m.group(1))
        if v is None or v == "":
            pending.append(m.group(1))
            return PENDING
        return str(v)

    return re.sub(r"\{\{(\w+)\}\}", one, template), pending


# ---- third-party models and datasets

def third_party_table(tp: dict) -> str:
    rows = []
    for kind in ("models", "datasets"):
        for name, m in tp[kind].items():
            role = m["role"] + (f" (served by {m['served_by']})" if m.get("served_by") else "")
            rows.append((kind[:-1], f"`{name}`", f"`{m['revision']}`", m["licence"], role))
    return table(("Kind", "Name", "Revision", "Licence", "Role"), rows)


def check_sources(sources: set, tp: dict, allow_mock: bool) -> bool:
    """True when a source is the mock provider. Raises FillError for a model third_party.json does not list."""
    mock = False
    for s in sorted(sources):
        if s.startswith("mock:"):
            if not allow_mock:
                raise FillError(f"{s} is the mock provider; pass --allow-mock for a card of a mock run")
            mock = True
        elif model_of(s) not in tp["models"]:
            raise FillError(f"{s} generated data but cards/third_party.json does not list {model_of(s)}")
        else:
            served = tp["models"][model_of(s)].get("served_by")
            service = s.split(": ", 1)[0] if ": " in s else ""
            if served and service and SERVICES.get(service, service) != served:
                raise FillError(f"{s}: cards/third_party.json says {model_of(s)} is served by {served}; set "
                                "served_by to the service this run used")
    return mock


# ---- dataset

def generator_rows(run: str, rows: list | None = None) -> list:
    """(part, "service: model", attempt, drafted) for every model that wrote or read part of a run's data: each
    bank section of the train and held-out banks, the teacher's candidate lines and the filter's readings."""
    banks = {p: read_json(os.path.join(run, "banks", f"{p}.json")) for p in ("train", "heldout")}
    if rows is None:
        rows = read_jsonl(os.path.join(run, "dataset", "data", "train.jsonl"))
    out = []
    for part, bank in banks.items():
        for sec in SECTIONS:
            p = (bank.get("provenance") or {}).get(sec) or {}
            if not p.get("source"):
                raise FillError(f"{part} bank section {sec} names no model")
            out.append((f"{part} bank: {sec}", p["source"], p.get("attempt", "?"), p.get("drafted", "?")))
    for field, step in (("teacher", "candidate lines"), ("filter", "filter reading")):
        for s in sorted({r[field] for r in rows}):
            out.append((step, s, "", ""))
    return out


def dataset_values(run: str | None, ledger: str | None, purpose, tp: dict, allow_mock: bool,
                   since: str | None = None, train_file: str | None = None) -> dict:
    v = {}
    if train_file:
        v["rows"] = len(read_jsonl(train_file))
        v["train_file_sha256"] = f"`{sha256(train_file)}`"
    if run:
        rows = read_jsonl(os.path.join(run, "dataset", "data", "train.jsonl"))
        report = read_json(os.path.join(run, "build_report.json"))
        gen_rows = generator_rows(run, rows)
        mock = check_sources({g[1] for g in gen_rows}, tp, allow_mock)
        v["mock_note"] = "Mock run: every model-written string comes from a local stand-in." if mock else ""
        v["generator_table"] = table(("Part", "Service: model", "Attempt", "Drafted (UTC)"), gen_rows)

        singles = [r for r in rows if not r.get("pair_id")]
        per_word = Counter(r["chosen_for"][1] for r in singles)
        pairs = len({r["pair_id"] for r in rows if r.get("pair_id")})
        v["rows"] = len(rows)
        v["counts_table"] = table(("Count", "Value"), [
            ("rows", len(rows)), ("single-scene rows", len(singles)), ("pairs", pairs),
            ("rows from pairs", len(rows) - len(singles)), ("dropped as duplicates", report["dropped_as_duplicates"]),
        ] + [(f"single rows with note word {w}", per_word.get(w, 0)) for w in WORDS])
        kr = report["keep_rates"]
        keep = [("all", kr["candidates"], "", "", "", "", "", kr["kept"])]
        for w in WORDS:
            d = kr["per_note_word"].get(w)
            if d:
                rate = f"{d['pass'] / d['candidates']:.3f}" if d["candidates"] else "-"
                keep.append((w, d["candidates"], d["plain_fail"], d["unreadable"], d["out_of_range"], d["pass"], rate,
                             f"{d['items_kept']} of {d['items']} items"))
        keep.append(("pairs", "", "", "", "", "", "", f"{kr['pairs']['kept']} of {kr['pairs']['items']} items"))
        filters = sorted({r["filter"] for r in rows})
        v["filter_note"] = (
            f"The filter, {', '.join(filters) or 'the filter model'}, read each candidate line's strength. It ran on "
            f"{', '.join(sorted({f.split(':')[0] for f in filters})) or 'its provider'}'s API with the provider's "
            "default generation settings and a token cap. Only its verdicts (every published row is a kept line) and "
            "a reason code per row are published; its replies are not.")
        v["keep_table"] = table(("Note word", "Candidates", "Plain fail", "Unreadable", "Out of range", "Pass",
                                 "Pass rate", "Kept"), keep)
        v["plain_table"] = table(("Check", "Candidates failing"), sorted(kr["per_plain_check"].items())) \
            if kr["per_plain_check"] else "None failed."
        ov = report["overlap"]
        v["overlap_table"] = table(("Check", "Value"), [
            ("training scenes compared", ov.get("training_scenes")),
            ("training prompts equal to an eval prompt", ov.get("exact_prompts_shared")),
            ("leaks", len(ov.get("leaks", [])))])
        files = [(name, f"`{sha256(os.path.join(run, 'dataset', name))}`")
                 for name in ("halo_train.jsonl", os.path.join("data", "train.jsonl"))]
        v["files_table"] = table(("File", "sha256"), files)
        v["train_file_sha256"] = f"`{sha256(os.path.join(run, 'dataset', 'halo_train.jsonl'))}`"
    if ledger:
        v["calls_table"] = ledger_table(ledger, purpose, tp, allow_mock, since)
    return v


def ledger_table(path: str, purpose, tp: dict | None = None, allow_mock: bool = False, since: str | None = None) -> str:
    """Calls, tokens and cost per provider and model. purpose: one purpose, a list of them, or None for all rows.
    since: "YYYY-MM-DD HH:MM" (UTC); rows stamped earlier are left out (a row's stamp is its session's end)."""
    purposes = {purpose} if isinstance(purpose, str) else set(purpose or ())
    totals = {}
    pat = re.compile(r"^\| ([^|]+) \| (\S+) \| `([^`]+)` \| (\d+) \| (\d+) \| (\d+) \| ([0-9.]+) \| (.*) \|$")
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = pat.match(line.rstrip("\n"))
            if not m or (purposes and m.group(8).strip() not in purposes):
                continue
            if since and m.group(1).strip()[:16] < since:
                continue
            t = totals.setdefault((m.group(2), m.group(3)), [0, 0, 0, 0.0])
            for i, g in enumerate((4, 5, 6)):
                t[i] += int(m.group(g))
            t[3] += float(m.group(7))
    if tp is not None:
        check_sources({f"{p}: {m}" if p != "mock" else f"mock: {m}" for p, m in totals}, tp, allow_mock)
    return table(("Provider", "Model", "Calls", "Input tokens", "Output tokens", "Estimated cost (USD)"),
                 [(p, f"`{m}`", c, i, o, f"{u:.2f}") for (p, m), (c, i, o, u) in sorted(totals.items())])


# ---- model

def training_settings(config_path: str) -> tuple:
    import yaml
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    rows = [(f"`{k}`", ", ".join(cfg[k]) if isinstance(cfg[k], list) else cfg[k]) for k in TRAINING_KEYS if k in cfg]
    return cfg, table(("Setting", "Value"), rows)


def eval_lead(score: dict, check: dict) -> str:
    """The line above the eval table: which eval seed it shows, and the judge's check against the team lead's
    labels when it failed (eval/judge_check.judge_note, the same words as the manifest)."""
    seed = score.get("settings", {}).get("generation", {}).get("seed")
    note = judge_check.judge_note(check)
    lead = f"Eval seed {seed}; the manifest's result gives every seed." if seed is not None else ""
    return (lead + (f" {note[0].upper()}{note[1:]}." if note else "")).strip()


def eval_section(run_dirs: list, base: str, check: dict) -> str:
    """The card's eval section from scored runs of every seed: the means over seeds first, then each seed's
    figure, one line each, every line ending with the judge status (report_scores.judge_clause), provisional."""
    runs = report_scores.load_runs(run_dirs)
    judge = report_scores.check_runs(runs)
    for r in runs:
        s = r["score"]
        if s.get("model") != base or bool(s.get("lora")) != (r["role"] == "tuned"):
            raise FillError(f"{r['dir']} is for {s.get('model')} with lora {s.get('lora')}, "
                            f"not the {r['role']} role of {base}")
    seeds = {role: sorted(r["seed"] for r in runs if r["role"] == role) for role in report_scores.ROLES}
    if not seeds["base"] or seeds["base"] != seeds["tuned"]:
        raise FillError(f"the base and tuned runs cover different seeds: {seeds}")
    clause = report_scores.judge_clause(judge, check, True)
    lines = report_scores.order_lines(runs, clause, CARD_NAMESPACES, per_seed_diffs=False)
    means = [ln for ln in lines if ln.startswith("order mean")]
    each = [ln for ln in lines if not ln.startswith("order mean")]
    lead = (f"Seeds {', '.join(map(str, seeds['base']))} of the eval command, {len(seeds['base'])} runs per role. "
            "Means first, then each seed's score with its 95% interval.")
    return "\n\n".join((lead, "\n".join(f"- {ln}" for ln in means), "\n".join(f"- {ln}" for ln in each)))


def eval_table(base: dict | None, tuned: dict | None) -> str | None:
    if not base and not tuned:
        return None
    rows = []
    for key in ("all", "eval", "fresh"):
        cells = []
        for s in (base, tuned):
            b = (s or {}).get("summary", {}).get(key)
            cells.append(f"{b['score']} [{b['interval_95'][0]}, {b['interval_95'][1]}] over {b['pairs']} pairs"
                         if b and b.get("interval_95") else (f"{b['score']} over {b['pairs']} pairs" if b else PENDING))
        rows.append((key, *cells))
    return table(("Pairs", "Base: score [95% interval]", "Fine-tuned: score [95% interval]"), rows)


def general_table(tuned: dict | None) -> str | None:
    g = (tuned or {}).get("general")
    if not g:
        return None
    rows = []
    for r in g["sets"]:
        ci = r.get("delta_ci95")
        rows.append((r["set"], r["n"], r["base"], r.get("adapter", PENDING), r.get("delta", PENDING),
                     f"[{ci[0]}, {ci[1]}]" if ci else PENDING))
    return table(("Set", "Items", "Base", "Fine-tuned", "Difference", "95% interval"), rows)


def general_rows(reports: list) -> list:
    """The general check from several runs' reports (each run scores the base and the adapter): per set, in report
    order, the items, the means over the runs, each run's difference and whether any run flagged a clear drop."""
    by_set: dict = {}
    for rep in reports:
        for r in rep["sets"]:
            by_set.setdefault(r["set"], []).append(r)
    rows = []
    for name, rs in by_set.items():
        if len(rs) != len(reports) or len({r["n"] for r in rs}) != 1:
            raise FillError(f"the general-check reports do not all hold set {name} with the same items")
        mean = lambda k: round(sum(r[k] for r in rs) / len(rs), 4)  # noqa: E731
        rows.append({"set": name, "n": rs[0]["n"], "base": mean("base"), "adapter": mean("adapter"),
                     "delta": mean("delta"), "deltas": [r["delta"] for r in rs],
                     "drop": any(r.get("clear_drop") for r in rs)})
    return rows


def general_table_runs(paths: list) -> str | None:
    """The general check from several runs of general_check/run_general.py as a table."""
    if not paths:
        return None
    reports = [read_json(p) for p in paths]
    rows = [(r["set"], r["n"], r["base"], r["adapter"], f"{r['delta']:+.4f}",
             ", ".join(f"{d:+.4f}" for d in r["deltas"]), "yes" if r["drop"] else "no") for r in general_rows(reports)]
    return f"Means of {len(reports)} runs; each run scores the base and the adapter on the same items.\n\n" + table(
        ("Set", "Items", "Base", "Fine-tuned", "Difference", "Difference by run", "Clear drop in a run"), rows)


DEV_CHECK_NAMES = {"dash": "Dash", "semicolon": "Semicolon", "ellipsis": "Ellipsis",
                   "addresses_someone_else": "Calls someone else by name",
                   "names_a_stated_feeling": "Names a feeling the note states",
                   "opens_with_full_name": "Opens with the listener's full name",
                   "two_or_more_sentences": "Two or more sentences", "cut_at_token_limit": "Cut at the token limit",
                   "stock_proverb": "Quotes a stock proverb", "proverb_or_saying": "Quotes or frames a saying",
                   "opens_with_proverb_or_saying": "Opens with a saying",
                   "apology": "Apologises (sorry, my fault)",
                   "stated_feeling": "Says how the speaker feels (feel bad, glad, proud and the like)",
                   "narrates": "Retells events from the outside"}


def dev_lines_table(path: str | None, columns: str | None) -> str | None:
    """eval/line_checks.py --json output as a table. columns: "KEY=Label,KEY=Label" (default: every run as named)."""
    if not path:
        return None
    rates = read_json(path)
    cols = [c.split("=", 1) for c in columns.split(",")] if columns else [(k, k) for k in rates]
    missing = [k for k, _ in cols if k not in rates]
    if missing:
        raise FillError(f"the dev-line checks hold no run {missing}")
    rows = [("Lines", *(rates[k]["lines"] for k, _ in cols))]
    for check, label in DEV_CHECK_NAMES.items():
        if all(check in rates[k] for k, _ in cols):
            rows.append((label, *(f"{rates[k][check]['n']} ({100 * rates[k][check]['share']:.1f}%)" for k, _ in cols)))
    rows.append(("Median words", *(rates[k]["median_words"] for k, _ in cols)))
    return table(("Check", *(label for _, label in cols)), rows)


def repro_text(paths: list, card_data_sha256: str | None = None) -> str | None:
    """Two run records of the training config (notes/training/*.json) compared bitwise. The table names the data
    the two runs trained on and says so when it is not the card's training data (card_data_sha256)."""
    if not paths:
        return None
    recs = [read_json(p) for p in paths]
    if len(recs) != 2:
        raise FillError("--repro takes the records of two runs")
    a, b = (r["result"] for r in recs)
    cmp = a["against_the_other_det_run"]
    if not (cmp["files_equal"] and cmp["tensors_bitwise_equal"] == cmp["tensors"] and cmp["step_losses_equal"]):
        raise FillError("the two runs' records do not show equal adapters and step losses")
    if a["run_config_sha256"] != b["run_config_sha256"]:
        raise FillError("the two runs used different run configs")
    data = [r.get("data") or {} for r in recs]
    if not data[0].get("sha256") or data[0].get("sha256") != data[1].get("sha256"):
        raise FillError("the two runs' records do not name the same training data (data.sha256)")
    same = card_data_sha256 is None or data[0]["sha256"] == card_data_sha256
    rows = [("Runs", f"{recs[0]['run']}, {recs[1]['run']}"),
            ("Training data", f"`{data[0]['sha256'][:12]}`, {data[0].get('rows')} rows"
                              + ("" if same else " (not this card's training data)")),
            ("Adapter file sha256", f"`{cmp['adapter_file_sha256']}` (both)"),
            ("Tensors bitwise equal", f"{cmp['tensors_bitwise_equal']} of {cmp['tensors']}"),
            ("Step losses equal", f"all {cmp['steps_compared']}"),
            ("Training time", f"{a['train_runtime_s']} s and {b['train_runtime_s']} s on {a['gpu_landed']}")]
    head = "Two training runs of this config" if same else "Two training runs of this config on other training data"
    return table((head, "Result"), rows)


def rehearsal_text(results_path: str | None, losses_path: str | None, card_data_sha256: str | None = None) -> str | None:
    """The clean-clone rehearsal of run.command against the published run: every loss the rehearsal's checkpoints
    logged is compared exactly with the published run's loss at that step. Raises on a rehearsal that did not finish
    or a step the published run did not log."""
    if not results_path:
        return None
    if not losses_path:
        raise FillError("--rehearsal needs --train-losses, the published run's loss_per_step.json")
    rec = read_json(results_path)
    step = next((r for r in rec["rows"] if r["step"] == "run_command"), None)
    if step is None or int(step["exit"]) != 0:
        raise FillError("the rehearsal record holds no run_command step that exited 0")
    logged = {e["step"]: e["loss"] for state in step["collected"].values() if isinstance(state, dict)
              for e in state.get("log_history_tail", []) if "loss" in e}
    if not logged:
        raise FillError("the rehearsal record holds no logged loss")
    published = {e["step"]: e["loss"] for e in read_json(losses_path) if "loss" in e}
    missing = sorted(set(logged) - set(published))
    if missing:
        raise FillError(f"the published run logged no loss at the rehearsal's steps {missing}")
    equal = sum(logged[s] == published[s] for s in logged)
    run = "`run.command` from a clean clone of the submission branch"
    if rec.get("token_seen") is False:
        run += ", with no Hub token"
    rows = [("Run", run), ("GPU", rec["machine"].split(",")[0])]
    for sub in step.get("substitutions", []):
        if sub.get("sha256"):
            same = card_data_sha256 is None or sub["sha256"] == card_data_sha256
            rows.append(("Training data", f"`{sub['sha256'][:12]}`: {sub['why']}"
                                          + ("" if same else " (not this card's training data)")))
    rows += [("Logged loss compared", f"{len(logged)} steps, from {min(logged)} to {max(logged)}"),
             ("Equal to the published run's loss", f"{equal} of {len(logged)}"),
             ("Adapter weights", "not compared")]
    return table(("Rehearsal of the training command", "Result"), rows)


def model_values(args, tp: dict, card_data_sha256: str | None = None) -> dict:
    v = {}
    check = judge_check.read_judge_check(args.judge_check)
    cfg, v["training_settings"] = training_settings(args.train_config)
    base = cfg["model_name_or_path"]
    if base not in tp["models"]:
        raise FillError(f"the base model {base} is not in cards/third_party.json")
    v["base_model"] = base
    v["base_licence"] = tp["models"][base]["licence"]
    # The revision pinned in the training config; --base-revision (what the run's log shows it loaded) must agree.
    pinned = cfg.get("model_revision")
    if args.base_revision and pinned and args.base_revision != pinned:
        raise FillError(f"--base-revision {args.base_revision} is not the config's model_revision {pinned}")
    rev = args.base_revision or pinned
    v["base_revision"] = f"`{rev}`" if rev else None
    v["config_sha256"] = f"`{sha256(args.train_config)}`"
    judge = read_json(os.path.join(ENTRY, "eval", "eval_settings.json"))["judge"]
    if judge["model"] not in tp["models"]:
        raise FillError(f"the judge {judge['model']} is not in cards/third_party.json")
    v["judge_model"] = f"`{judge['model']}`"
    v["judge_revision"] = f"`{judge['revision']}`"
    base_s = read_json(args.base_score) if args.base_score else None
    tuned_s = read_json(args.tuned_score) if args.tuned_score else None
    for s, role in ((base_s, "base"), (tuned_s, "tuned")):
        if not s:
            continue
        if s.get("model") != base:
            raise FillError(f"the {role} score.json is for {s.get('model')}, not {base}")
        if s.get("role") != role or bool(s.get("lora")) != (role == "tuned"):
            raise FillError(f"the {role} score.json has role {s.get('role')} and lora {s.get('lora')}: "
                            "the base run has no adapter and the tuned run has one")
    if base_s and tuned_s and base_s.get("pairs_sha256") != tuned_s.get("pairs_sha256"):
        raise FillError("the base and tuned runs read different pairs (pairs_sha256 differs)")
    if args.score_runs:
        v["eval_table"] = eval_section(args.score_runs, base, check)
    else:
        v["eval_table"] = eval_table(base_s, tuned_s)
    if v["eval_table"] and not args.score_runs:
        v["eval_table"] = eval_lead(base_s or tuned_s, check) + "\n\n" + v["eval_table"]
    v["general_table"] = general_table_runs(args.general) or general_table(tuned_s)
    v["dev_lines_table"] = dev_lines_table(args.dev_lines, args.dev_columns)
    if args.repro and args.rehearsal:
        raise FillError("--repro and --rehearsal fill the same section; give one")
    v["repro_text"] = (repro_text(args.repro, card_data_sha256)
                       or rehearsal_text(args.rehearsal, args.train_losses, card_data_sha256))
    return v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run")
    ap.add_argument("--ledger")
    ap.add_argument("--ledger-purpose", action="append", default=[])
    ap.add_argument("--ledger-since", help='"YYYY-MM-DD HH:MM" (UTC): leave out ledger rows stamped earlier')
    ap.add_argument("--base-score")
    ap.add_argument("--tuned-score")
    ap.add_argument("--base-revision", help="the base model revision the training run loaded (default: the config's model_revision)")
    ap.add_argument("--train-config", default=os.path.join(ENTRY, "train", "sft_feeling_lines_lora_ministral3.yaml"))
    ap.add_argument("--train-file", help="a halo_train.jsonl: fills the training rows and file sha256 without --run")
    ap.add_argument("--score-runs", nargs="+", metavar="DIR",
                    help="scored run folders of every seed, base and tuned: the eval section shows the means over "
                         "seeds and each seed, instead of one --base-score/--tuned-score pair")
    ap.add_argument("--allow-mock", action="store_true")
    ap.add_argument("--judge-check", default=judge_check.JUDGE_CHECK_PATH, help="the judge's validation status")
    ap.add_argument("--general", nargs="*", default=[], help="general_check/run_general.py reports, one per run")
    ap.add_argument("--dev-lines", help="eval/line_checks.py --json output for the dev lines")
    ap.add_argument("--dev-columns", help='which runs of --dev-lines, in order: "base=Base,det1=Fine-tuned"')
    ap.add_argument("--repro", nargs="*", default=[], help="the run records of two runs of the training config")
    ap.add_argument("--rehearsal", help="the clean-clone rehearsal's train-phase results.json")
    ap.add_argument("--train-losses", help="the published run's loss_per_step.json, for --rehearsal")
    args = ap.parse_args(argv)

    tp = read_json(os.path.join(HERE, "third_party.json"))
    cs = read_json(os.path.join(HERE, "card_settings.json"))
    try:
        dv = dataset_values(args.run, args.ledger, args.ledger_purpose, tp, args.allow_mock, args.ledger_since,
                         args.train_file)
        mv = model_values(args, tp, (dv.get("train_file_sha256") or "").strip("`") or None)
    except (FillError, FileNotFoundError, KeyError, judge_check.JudgeCheckError) as e:
        print(f"fill_cards: {e}", file=sys.stderr)
        return 2
    common = {"third_party_table": third_party_table(tp), "model_repo": cs["model_repo"],
              "dataset_repo": cs["dataset_repo"], "rows": dv.get("rows"),
              "train_file_sha256": dv.get("train_file_sha256")}
    pending_all = []
    for name, tmpl, values in (("model", "model_card.md", {**common, **mv, "licence": cs["model_licence"]}),
                               ("dataset", "dataset_card.md", {**common, **dv, "licence": cs["dataset_licence"]})):
        with open(os.path.join(HERE, tmpl), encoding="utf-8") as f:
            text, pending = fill(f.read(), values)
        if dv.get("mock_note"):
            text = text.replace("For the White Circle Halo Competition.",
                                dv["mock_note"] + "\n\nFor the White Circle Halo Competition.", 1)
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
        with open(os.path.join(args.out, name, "README.md"), "w", encoding="utf-8") as f:
            f.write(text)
        pending_all += [f"{name}: {p}" for p in pending]
    placeholders = [k for k in ("model_repo", "dataset_repo") if cs[k].startswith(PENDING)]
    print(f"cards written to {args.out}/model/README.md and {args.out}/dataset/README.md", file=sys.stderr)
    if pending_all or placeholders:
        print("PENDING: " + ", ".join(pending_all + [f"card_settings: {k}" for k in placeholders]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
