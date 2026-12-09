"""Fill competition/submission.yaml and competition/SUBMISSION.md from the eval runs, the data run and the
settings in submission/settings.json, then check both (submission/check.py).

    python submission/fill.py --manifest ../competition/submission.yaml \\
        --description ../competition/SUBMISSION.md --template TEMPLATE.yaml \\
        --eval-base runs/base-s0 runs/base-s1 runs/base-s2 \\
        --eval-tuned runs/tuned-s0 runs/tuned-s1 runs/tuned-s2 --run RUN [--final-review]

Run from the entry folder (`entry/` in the competition fork).

Where each value comes from:

  settings.json        what was decided rather than measured (builds_on "third_party": the list is made
                       from cards/third_party.json): track, partner tracks, commands, hardware, the
                       Hub repositories, eval data, branch, agents, trajectories, builds_on, writeup and post
                       addresses, title, description, the description's prose sections, notes, and the
                       limitations after the judge's sentence.
                       A null leaves the field as the manifest has it; nothing here is invented.
  --eval-base/-tuned   each run's score.json (the first tuned run's also gives the vLLM launch lines the eval
                       printed, for How to reproduce). result.baseline and result.value are the means of the runs'
                       scores (baseline rounded up, value rounded down, at six decimals, so rounding never
                       favours the entry); one point per seed; repeats is the number of runs per side. The runs
                       must share their pairs (pairs_sha256), their settings and their seeds, base without an
                       adapter and tuned with one, both on extra.model.
  --judge-check        eval/judge_check.json, the judge's validation status: its clause goes beside every order
                       figure, and the limitations text starts with a sentence generated from it.
  generated_with       (settings.json) a list of "<service>: <model>", spelled as the dataset card's Generators table
                       spells it; a model cards/third_party.json does not list is refused.
  --rehearsal          the train phase's results.json from the clean-clone rehearsal (rehearsal/steps.py): run.minutes
                       is its run_command step's seconds divided by 60, rounded up.
  --run                build_report's data run: finetune.generated_with lists every "<service>: <model>" that
                       wrote or read part of the data (cards/fill_cards.generator_rows). A mock source is
                       refused unless --allow-mock.
  the train config     result.seed is the training config's seed (finetune.command's seed, as the template
                       asks); finetune.recipe is the config's path.
  base_commit          kept as setup.sh wrote it; --base-commit replaces it only with 40 lowercase hex.
  --final-review       sets final_review: true. Only on the participant's word (AGENTS.md); without the flag
                       the field keeps its value.

The description's Track, Result, How to reproduce, What it builds on and Limits sections are written from the
filled manifest, so the two stay in step; its other text and its Acknowledgment are kept. Both files are written
only when the check finds no error; the check's report is printed either way.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = os.path.dirname(HERE)
if ENTRY not in sys.path:
    sys.path.insert(0, ENTRY)

from cards import fill_cards  # noqa: E402
from eval import judge_check  # noqa: E402
from submission import check as checker  # noqa: E402
from submission.manifest import ManifestError, load, set_values  # noqa: E402

SETTINGS_PATH = os.path.join(HERE, "settings.json")
# Fixed text with the launch lines the eval printed (fill.launch_lines); check.py looks for both.
EVAL_SERVER_NOTE = ("Leave `VLLM_SERVER_URL` unset: the eval starts its vLLM servers, printing these lines (port as "
                    "PORT, adapter as Hub repository):")
DESCRIPTION_ONLY = {"about", "recipe", "branch", "what_changed", "runtime"}  # settings keys that fill no manifest field
TRAIN_CONFIG = os.path.join(ENTRY, "train", "sft_feeling_lines_lora_ministral3.yaml")
SETTABLE = {  # settings.json key -> manifest key
    "track": "track", "partner_tracks": "partner_tracks", "title": "title", "description": "description",
    "run_command": "run.command", "run_config": "run.config", "run_gpus": "run.gpus",
    "run_hardware": "run.hardware", "run_minutes": "run.minutes", "metric": "result.metric",
    "unit": "result.unit", "checkpoint": "finetune.checkpoint", "train_command": "finetune.command",
    "dataset": "finetune.dataset", "dataset_code": "finetune.dataset_code", "eval_command": "finetune.eval_command",
    "eval_data": "finetune.eval_data", "post": "finetune.post", "partner_used": "partner.used",
    "partner_url": "partner.url", "partner_video": "partner.video", "trajectories": "trajectories",
    "builds_on": "builds_on", "writeup": "writeup", "artifacts": "artifacts", "agents": "agents",
    "notes": "notes", "limitations": "limitations", "generated_with": "finetune.generated_with",
}


class FillError(ValueError):
    pass


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def ceil6(x):
    return math.ceil(x * 1e6 - 1e-9) / 1e6


def floor6(x):
    return math.floor(x * 1e6 + 1e-9) / 1e6


def result_from_runs(base_dirs: list, tuned_dirs: list, model: str) -> dict:
    """result.* from the eval runs' score.json files."""
    if not base_dirs or not tuned_dirs:
        raise FillError("pass the base runs and the tuned runs")
    base = [read_json(os.path.join(d, "score.json")) for d in base_dirs]
    tuned = [read_json(os.path.join(d, "score.json")) for d in tuned_dirs]
    every = base + tuned
    if len({s["pairs_sha256"] for s in every}) != 1:
        raise FillError("the runs were not scored on the same pairs")
    core = lambda s: {k: v for k, v in s["settings"].items() if k != "generation"}  # noqa: E731
    gen = lambda s: {k: v for k, v in s["settings"]["generation"].items() if k != "seed"}  # noqa: E731
    if any(core(s) != core(every[0]) or gen(s) != gen(every[0]) for s in every):
        raise FillError("the runs differ in their eval settings (apart from the seed)")
    for s in every:
        if s["model"] != model:
            raise FillError(f"a run scored {s['model']}, the manifest's model is {model}")
    if any(s["role"] != "base" or s["lora"] for s in base):
        raise FillError("a base run is not role base without an adapter")
    if any(s["role"] != "tuned" or not s["lora"] for s in tuned):
        raise FillError("a tuned run is not role tuned with an adapter")
    seed_of = lambda s: s["settings"]["generation"]["seed"]  # noqa: E731
    bs, ts = [seed_of(s) for s in base], [seed_of(s) for s in tuned]
    if len(set(bs)) != len(bs) or sorted(bs) != sorted(ts):
        raise FillError(f"base seeds {bs} and tuned seeds {ts} must be the same distinct seeds")
    by_seed = {seed_of(s): s for s in tuned}
    points = [{"label": f"eval seed {seed_of(b)}", "baseline": b["summary"]["all"]["score"],
               "value": by_seed[seed_of(b)]["summary"]["all"]["score"]} for b in sorted(base, key=seed_of)]
    st = every[0]["settings"]
    g, j, summ = st["generation"], st["judge"], every[0]["summary"]
    counts = ", ".join(f"{summ[ns]['pairs']} {ns}" for ns in ("eval", "fresh") if ns in summ)
    conditions = (f"{summ['all']['pairs']} pairs ({counts}), {g['samples_per_item']} lines per item; sampling "
                  f"temperature {g['temperature']}, top-p {g['top_p']}, top-k {g['top_k']}, max tokens "
                  f"{g['max_tokens']}; judge {j['model']} at revision {j['revision']}; eval seeds "
                  f"{', '.join(str(x) for x in sorted(bs))}")
    return {"result.baseline": ceil6(sum(p["baseline"] for p in points) / len(points)),
            "result.value": floor6(sum(p["value"] for p in points) / len(points)),
            "result.repeats": len(points), "result.conditions": conditions, "result.points": points}


def generated_with(run: str, allow_mock: bool) -> list:
    tp = read_json(os.path.join(ENTRY, "cards", "third_party.json"))
    sources = sorted({g[1] for g in fill_cards.generator_rows(run)})
    try:
        fill_cards.check_sources(set(sources), tp, allow_mock)
    except fill_cards.FillError as e:
        raise FillError(str(e)) from None
    return sources


def builds_on_from_third_party(tp: dict) -> list:
    """builds_on from cards/third_party.json: every model and dataset the entry uses, with its role, revision and
    licence, so the manifest and the cards name the same versions."""
    out = []
    for kind in ("models", "datasets"):
        for name, e in tp[kind].items():
            if e.get("in_builds_on") is False:
                continue
            rev = e.get("revision") or "unrevisioned"
            out.append(f"{name} ({e['role']}), revision {rev[:12]}, {e['licence']}")
    return out


def rehearsal_minutes(path: str) -> int:
    """The rehearsal's run_command step, in whole minutes rounded up."""
    rows = [r for r in read_json(path)["rows"] if r["step"] == "run_command"]
    if len(rows) != 1 or rows[0]["exit"] != 0:
        raise FillError(f"{path}: needs one run_command step that exited 0")
    return -(-int(rows[0]["seconds"]) // 60)


def manifest_values(settings: dict, check: dict, args, template_values: dict) -> dict:
    unknown = sorted(set(settings) - set(SETTABLE) - DESCRIPTION_ONLY)
    if unknown:
        raise FillError(f"settings.json: unknown keys {unknown}")
    v = {}
    for sk, mk in SETTABLE.items():
        if settings.get(sk) is not None:
            v[mk] = settings[sk]
    if settings.get("generated_with") is not None:
        tp = read_json(os.path.join(ENTRY, "cards", "third_party.json"))
        try:
            fill_cards.check_sources(set(settings["generated_with"]), tp, False)
        except fill_cards.FillError as e:
            raise FillError(f"settings.json generated_with: {e}") from None
    if settings.get("builds_on") == "third_party":
        v["builds_on"] = builds_on_from_third_party(read_json(os.path.join(ENTRY, "cards", "third_party.json")))
    with open(args.train_config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    v["result.seed"] = int(cfg["seed"])
    recipe = settings.get("recipe") or os.path.relpath(os.path.abspath(args.train_config), args.repo_root)
    if recipe.startswith(".."):
        raise FillError("the training config is outside the repository; name its path in settings.json recipe")
    v["finetune.recipe"] = recipe
    model = template_values["extra"]["model"]
    if cfg["model_name_or_path"] != model:
        raise FillError(f"the training config trains {cfg['model_name_or_path']}, the manifest names {model}")
    if args.eval_base or args.eval_tuned:
        v.update(result_from_runs(args.eval_base or [], args.eval_tuned or [], model))
        v["result.conditions"] += f"; {judge_check.judge_status(check)}"
        if judge_check.judge_note(check):  # a failed judge is named beside every order figure
            for p in v["result.points"]:
                p["label"] += f" ({judge_check.NOT_VALIDATED})"
    if settings.get("limitations") is not None:
        v["limitations"] = f"{judge_check.judge_limitation(check)} {settings['limitations']}"
    if getattr(args, "rehearsal", None):
        v["run.minutes"] = rehearsal_minutes(args.rehearsal)
    if args.run:
        v["finetune.generated_with"] = generated_with(args.run, args.allow_mock)
    if args.base_commit:
        if not checker.HEX40.match(args.base_commit):
            raise FillError("--base-commit must be 40 lowercase hex characters")
        v["base_commit"] = args.base_commit
    if args.final_review:
        v["final_review"] = True
    return v


def _replace_section(md: str, name: str, body: str) -> str:
    pat = re.compile(rf"(^## {re.escape(name)}\n)(.*?)(?=^## |\Z)", re.S | re.M)
    if not pat.search(md):
        raise FillError(f"SUBMISSION.md has no section {name!r}")
    return pat.sub(lambda m: m.group(1) + "\n" + body.strip("\n") + "\n\n", md, count=1)


def _set_line(md: str, label: str, value: str) -> str:
    pat = re.compile(rf"^(- {re.escape(label)}:)[ \t]*.*$", re.M)
    if not pat.search(md):
        raise FillError(f"SUBMISSION.md has no line '- {label}:'")
    return pat.sub(lambda m: f"{m.group(1)} {value}", md, count=1)


def fmt(x) -> str:
    return f"{x:g}" if isinstance(x, float) else str(x)


def description(md: str, m: dict, settings: dict, check: dict, launch: list | None = None) -> str:
    md = _set_line(md, "Track", m["track"])
    if m["track"].partition("-")[0] == "ft":
        # The template's optimization-track lines keep only placeholders here, which render as empty labels.
        md = re.sub(r"^- [^\n]*\(optimization tracks\):.*\n", "", md, flags=re.M)
    md = _set_line(md, "Model", m["extra"]["model"])
    md = _set_line(md, "Best-use tracks", ", ".join(m["partner_tracks"]) or "none")
    if settings.get("branch"):
        md = _set_line(md, "Branch of the public fork that holds the final code", settings["branch"])
    if settings.get("what_changed"):
        md = _replace_section(md, "What changed and why",
                              settings["what_changed"].replace("{judge_aside}", judge_check.judge_aside(check)))
    r, run = m["result"], m["run"]
    if r["baseline"] is not None and r["value"] is not None:
        note = judge_check.judge_note(check)
        lines = [f"- {r['metric']} ({r['unit']}): {fmt(r['baseline'])} for the base model, {fmt(r['value'])} "
                 f"fine-tuned; mean of {r['repeats']} eval seeds each; training seed {r['seed']}."
                 + (" Judge not validated (see Conditions)." if note else "")]
        if r["conditions"]:
            lines.append(f"- Conditions: {r['conditions']}.")
        if run["hardware"]:
            lines.append(f"- Hardware: {run['gpus']} × {run['hardware']}.")
        lines += [f"- {p['label']}: {fmt(p['baseline'])} base, {fmt(p['value'])} fine-tuned." for p in r["points"]]
        md = _replace_section(md, "Result", "\n".join(lines))
    if run["command"]:
        after = []
        if run["minutes"] is not None:
            after.append(f"about {fmt(run['minutes'])} minutes")
        if settings.get("runtime"):
            after.append(settings["runtime"])
        tail = ("\n\n" + ". ".join(after) + ".") if after else ""
        body = f"```bash\n{run['command']}\n```{tail}"
        ev = (m.get("finetune") or {}).get("eval_command")
        if ev and launch:
            body += ("\n\nThe eval, `finetune.eval_command`:\n\n"
                     f"```bash\n{ev}\n```\n\n"
                     f"{EVAL_SERVER_NOTE}\n\n```bash\n" + "\n".join(dict.fromkeys(launch)) + "\n```")
        md = _replace_section(md, "How to reproduce", body)
    if settings.get("builds_on") is not None:
        md = _replace_section(md, "What it builds on",
                              "\n".join(f"- {b}" for b in m["builds_on"]) if m["builds_on"] else "Nothing.")
    if m["limitations"]:
        md = _replace_section(md, "Limits", m["limitations"])
    return md


def launch_lines(run_dirs: list, adapter: str | None = None) -> list:
    """The vLLM launch lines the eval command printed on its first run (the generation server's, then the general
    check's), from score.json's timing, with the port written as PORT (each run picks a free one). With adapter
    (the eval command's --lora), the adapter path the run served is written as that adapter: the scored run read
    a copy on the training volume, and the published command reads the Hub repository. A run that used a server
    at VLLM_SERVER_URL printed none and is refused."""
    if not run_dirs:
        return []
    timing = read_json(os.path.join(run_dirs[0], "score.json")).get("timing") or {}
    lines = [timing.get("launch_lines"), timing.get("launch_general")]
    if not all(lines):
        raise FillError(f"{run_dirs[0]} records no launch line for the generation server and the general check: "
                        "run the eval with VLLM_SERVER_URL unset, as the manifest's eval command does")
    lines = [re.sub(r"--port \d+", "--port PORT", x) for x in lines]
    if adapter:
        lines = [re.sub(r"(--lora-modules tuned=)\S+", lambda m: m.group(1) + adapter, x) for x in lines]
    return lines


def fill(manifest_text: str, md_text: str, template_text: str, settings: dict, check: dict, args) -> tuple:
    values = manifest_values(settings, check, args, load(manifest_text))
    new_manifest = set_values(manifest_text, values)
    lora = re.search(r"--lora (\S+)", settings.get("eval_command") or "")
    launch = launch_lines(args.eval_tuned or args.eval_base or [], lora.group(1) if lora else None)
    new_md = description(md_text, load(new_manifest), settings, check, launch)
    report = checker.check(new_manifest, new_md, template_text, args.repo_root, settings.get("track") or "ft-mistral",
                           load(new_manifest)["extra"]["model"])
    return new_manifest, new_md, report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--description", required=True)
    ap.add_argument("--template", required=True, help="the competition branch's submission.yaml")
    ap.add_argument("--settings", default=SETTINGS_PATH)
    ap.add_argument("--judge-check", default=judge_check.JUDGE_CHECK_PATH, help="the judge's validation status")
    ap.add_argument("--eval-base", nargs="+")
    ap.add_argument("--eval-tuned", nargs="+")
    ap.add_argument("--rehearsal", help="the rehearsal's train-phase results.json (sets run.minutes)")
    ap.add_argument("--run", help="the data run folder (banks, dataset, build_report.json)")
    ap.add_argument("--train-config", default=TRAIN_CONFIG)
    ap.add_argument("--repo-root", help="the repository root (default: the manifest's folder's parent)")
    ap.add_argument("--base-commit")
    ap.add_argument("--final-review", action="store_true")
    ap.add_argument("--allow-mock", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the report and write nothing")
    args = ap.parse_args(argv)
    args.repo_root = args.repo_root or os.path.dirname(os.path.dirname(os.path.abspath(args.manifest)))
    read = lambda p: open(p, encoding="utf-8").read()  # noqa: E731
    settings = read_json(args.settings)
    try:
        manifest, md, report = fill(read(args.manifest), read(args.description), read(args.template), settings,
                                    judge_check.read_judge_check(args.judge_check), args)
    except (FillError, ManifestError, judge_check.JudgeCheckError) as e:
        print(f"fill refused: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    if report["errors"]:
        print("not written: the check found errors", file=sys.stderr)
        return 1
    if not args.dry_run:
        for path, text in ((args.manifest, manifest), (args.description, md)):
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
