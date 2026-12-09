"""The per-checkpoint curve: lines from the base and train-1 checkpoints on one server, then the judge once.

  python eval/curve.py lines --labels JSON --route-flags JSON --model ID --revision SHA --evalsub-items F ...
  python eval/curve.py judge --labels JSON --evalsub-items F ... --out RUN

lines   one vLLM server holds the base and every labelled adapter by name. Per label, one at a time: the eval
        subset (1 sample), dev-1 (3 samples, adapters only) and the greedy replies to the held-apart IFEval
        prompts of checkpoint_rule.json, into OUT/<label>/. Each label prints CURVE_LABEL_DONE when written.
judge   the judge of eval_settings.json is loaded once; per label it scores the dev and eval-subset lines into
        OUT/judge-j0/<label>/<set>/{grid.jsonl,score.json} and the IFEval replies into
        OUT/judge-j0/ifeval-<label>.json. No score is printed.

Both commands skip what is already written, so a stopped run starts again where it was.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time

_ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ENTRY, os.path.join(_ENTRY, "tools"), os.path.join(_ENTRY, "general_check")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_general  # noqa: E402
import vllm_model  # noqa: E402
from eval import judge, run_eval, vllm_io  # noqa: E402

RULE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoint_rule.json")
JUDGE_DIR = "judge-j0"
BASE = "base"
MARKER = "CURVE_LABEL_DONE"
MAX_LORA_RANK = 64
log = vllm_io.log


# ---- pure parts --------------------------------------------------------------------------------------------

def adapter_flags(labels: list) -> list:
    """`--enable-lora --lora-modules NAME=PATH ... --max-lora-rank N` for the labels that carry an adapter; no
    --max-loras, so the server keeps vLLM's default and one label's requests run before the next label's."""
    named = [f"{s['label']}={s['adapter_path']}" for s in labels if s["adapter_path"]]
    if not named:
        return []
    return ["--enable-lora", "--lora-modules", *named, "--max-lora-rank", str(MAX_LORA_RANK)]


def one_sample_settings(settings: dict) -> dict:
    """The settings with one sample per item: the eval subset's copy, otherwise identical."""
    out = copy.deepcopy(settings)
    out["generation"]["samples_per_item"] = 1
    return out


def lines_complete(path: str, items: list, gen: dict) -> bool:
    done = {(r["item_id"], r["sample"]) for r in run_eval.read_jsonl(path)}
    return all((it["item_id"], s) in done for it in items for s in range(gen["samples_per_item"]))


def ifeval_keys(rule: dict, limit: int = 0) -> list:
    keys = list(rule["ifeval_heldout"]["ids"])
    return keys[:limit] if limit else keys


def ifeval_record(label: str, items: list, replies: list) -> dict:
    """Strict pass rate of one label's replies; refuses a replies file whose ids are not the items'."""
    want = [it["id"] for it in items]
    if sorted(r["id"] for r in replies) != sorted(want):
        raise ValueError(f"{label}: the IFEval replies are not the {len(want)} held-apart prompts")
    by_id = {r["id"]: r for r in replies}
    results = {it["id"]: run_general.score("ifeval", it, by_id[it["id"]]) for it in items}
    return {"label": label, "n": len(items), "passed": sum(results.values()),
            "pass_rate": round(sum(results.values()) / len(items), 4), "results": results}


def score_record(label: str, who: dict, items: list, pairs: dict, grid: list, settings: dict) -> dict:
    """score.json in the shape run_eval writes it, for one folder of one label; who holds model, revision and
    adapter_path."""
    outcomes = run_eval.pair_outcomes(items, grid, pairs, settings["order"]["tie_width"])
    return {"label": label, "role": label, "model": who["model"], "revision": who["revision"],
            "lora": who["adapter_path"] or None, "judge_path": "transformers", "settings": settings,
            "pairs_sha256": hashlib.sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest(),
            "summary": run_eval.summarize(outcomes, pairs, grid, settings),
            "pair_scores": run_eval.pair_scores(outcomes), "outcomes": outcomes}


# ---- lines -------------------------------------------------------------------------------------------------

def read_inputs(items_path: str, pairs_path: str) -> tuple:
    return run_eval.read_jsonl(items_path), run_eval.read_json(pairs_path)


def write_run_json(path: str, record: dict) -> None:
    if os.path.exists(path) and run_eval.read_json(path) != record:
        raise SystemExit(f"curve: {path} holds a run with other settings; use another run name")
    run_eval.write_json(path, record)


def write_ifeval_replies(model, served: str, items: list, path: str, workers: int) -> dict:
    if os.path.exists(path) and len(run_eval.read_jsonl(path)) == len(items):
        return {"asked": 0, "seconds": 0.0}
    t0 = time.time()
    model.served = served
    replies = model.generate(items, run_general.MAX_NEW_TOKENS["ifeval"])
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({"id": it["id"], **replies[it["id"]]}, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return {"asked": len(items), "seconds": round(time.time() - t0, 1)}


def run_lines(args) -> int:
    settings = run_eval.read_json(args.settings)
    one = one_sample_settings(settings)
    rule = run_eval.read_json(args.rule)
    labels = json.loads(args.labels)
    route = json.loads(args.route_flags)
    sub_items, sub_pairs = read_inputs(args.evalsub_items, args.evalsub_pairs)
    dev_items, _ = read_inputs(args.dev_items, args.dev_pairs)
    if_items = run_general.ifeval_items(ifeval_keys(rule, args.ifeval_limit), args.ifeval_dir)
    model = vllm_model.VLLMModel(args.model, None, revision=args.revision, workers=args.workers)
    max_len = vllm_model.needed_model_len(model, {"ifeval": if_items}, run_general.MAX_NEW_TOKENS)
    port = vllm_io.free_port()
    tag = "+".join(s["label"] for s in labels)
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    cmd = vllm_io.serve_command(args.model, port, revision=args.revision, seed=settings["generation"]["seed"],
                                max_model_len=max_len, extra=route + adapter_flags(labels))
    sub_sha = hashlib.sha256(json.dumps(sub_pairs, sort_keys=True).encode()).hexdigest()
    with vllm_io.Server(command=cmd, port=port, log_path=os.path.join(args.out, "logs", f"server-{tag}.log"),
                        log=log) as srv:
        model.connect(srv.url)
        for spec in labels:
            label = spec["label"]
            served = label if spec["adapter_path"] else args.model
            out = os.path.join(args.out, label)
            for sub in ("evalsub", "dev", "ifeval"):
                os.makedirs(os.path.join(out, sub), exist_ok=True)
            write_run_json(os.path.join(out, "run.json"), {
                "label": label, "model": args.model, "revision": args.revision,
                "lora": spec["adapter_path"] or None, "route_flags": route,
                "settings_sha256": run_eval.settings_sha(settings),
                "evalsub_settings_sha256": run_eval.settings_sha(one), "evalsub_pairs_sha256": sub_sha})
            meta = {"role": label, "model": args.model, "revision": args.revision,
                    "lora": spec["adapter_path"] or None, "served": served}
            timing = {"server_start_seconds": srv.started_seconds}
            jobs = [("evalsub", sub_items, one["generation"])]
            if label != BASE:  # base-dev-1 holds the base's dev lines and the rule never reads them
                jobs.append(("dev", dev_items, settings["generation"]))
            for name, items, gen in jobs:
                t0 = time.time()
                path = os.path.join(out, name, "lines.jsonl")
                c = run_eval.write_lines(srv.url, served, items, gen, path, args.workers, meta)
                timing[name] = {"asked": c["asked"], "seconds": round(time.time() - t0, 1)}
                if not lines_complete(path, items, gen):
                    raise SystemExit(f"curve: {path} is missing lines after the run")
            timing["ifeval"] = write_ifeval_replies(model, served, if_items,
                                                    os.path.join(out, "ifeval", "replies.jsonl"), args.workers)
            run_eval.write_json(os.path.join(out, "timing.json"), timing)
            log(f"label {label}: " + ", ".join(f"{k} {v['seconds']} s for {v['asked']}"
                                               for k, v in timing.items() if isinstance(v, dict)))
            print(f"{MARKER} {label}", flush=True)
    return 0


# ---- judge -------------------------------------------------------------------------------------------------

def run_judge(args) -> int:
    settings = run_eval.read_json(args.settings)
    one = one_sample_settings(settings)
    prompt = judge.load_prompt()
    run_eval.check_settings(settings, prompt, "base")
    rule = run_eval.read_json(args.rule)
    labels = json.loads(args.labels)
    if_items = run_general.ifeval_items(ifeval_keys(rule), args.ifeval_dir)
    folders = {"evalsub": read_inputs(args.evalsub_items, args.evalsub_pairs),
               "dev": read_inputs(args.dev_items, args.dev_pairs)}
    j = settings["judge"]
    backend = judge.TransformersBackend(j["model"], revision=j["revision"], dtype=j["dtype"], device="cuda",
                                        attn_implementation=j["attn"], batch_size=j["batch_size"])
    out = os.path.join(args.out, JUDGE_DIR)
    for spec in labels:
        label = spec["label"]
        t0 = time.time()
        for name, (items, pairs) in folders.items():
            if name == "dev" and label == BASE:
                continue
            gen = (settings if name == "dev" else one)["generation"]
            lines_path = os.path.join(args.out, label, name, "lines.jsonl")
            if not lines_complete(lines_path, items, gen):
                raise SystemExit(f"curve: {lines_path} does not hold every line; run the lines step first")
            folder = os.path.join(out, label, name)
            os.makedirs(folder, exist_ok=True)
            grid_path = os.path.join(folder, "grid.jsonl")
            questions = run_eval.judge_questions(items, run_eval.read_jsonl(lines_path))
            c, _ = run_eval.transformers_judge_step(None, settings, prompt, questions, grid_path, backend)
            record = score_record(label, {**spec, "model": args.model, "revision": args.revision}, items, pairs,
                                  run_eval.read_jsonl(grid_path), settings if name == "dev" else one)
            run_eval.write_json(os.path.join(folder, "score.json"), record)
            log(f"{label} {name}: judged {c['asked']} lines, {c['already']} already there")
        replies = run_eval.read_jsonl(os.path.join(args.out, label, "ifeval", "replies.jsonl"))
        record = ifeval_record(label, if_items, replies)
        run_eval.write_json(os.path.join(out, f"ifeval-{label}.json"), record)
        log(f"{label}: IFEval scored on {record['n']} prompts ({round(time.time() - t0, 1)} s)")
        print(f"{MARKER} {label}", flush=True)
    return 0


# ---- command -----------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("lines", "judge"):
        p = sub.add_parser(name)
        p.add_argument("--labels", required=True, help='JSON list of {"label", "adapter_path"} (path "" for base)')
        p.add_argument("--model", required=True)
        p.add_argument("--revision", required=True)
        p.add_argument("--settings", default=run_eval.SETTINGS_PATH)
        p.add_argument("--rule", default=RULE_PATH)
        p.add_argument("--evalsub-items", required=True)
        p.add_argument("--evalsub-pairs", required=True)
        p.add_argument("--dev-items", required=True)
        p.add_argument("--dev-pairs", required=True)
        p.add_argument("--ifeval-dir", required=True)
        p.add_argument("--out", required=True)
    lines = sub.choices["lines"]
    lines.add_argument("--route-flags", required=True, help="JSON list of vLLM tokens")
    lines.add_argument("--workers", type=int, default=128)
    lines.add_argument("--ifeval-limit", type=int, default=0)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return run_lines(args) if args.command == "lines" else run_judge(args)


if __name__ == "__main__":
    sys.exit(main())
