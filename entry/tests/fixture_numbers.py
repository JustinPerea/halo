"""Fixture run files for numbers.json: two seeds of a base and a tuned eval run, a general-check report per tuned
run (one set flags a clear drop in one run), a pin, a hub record, a choice, a projection meta and settings; the
findings' files (a choice with its candidates, an overlap report, a reviewed scan) and the writeup's manifest and
description."""
import json
import os
import sys

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ENTRY not in sys.path:
    sys.path.insert(0, ENTRY)

from eval import report_scores  # noqa: E402

JUDGE = {"model": "fixture/judge", "revision": "0123456789abcdef0123456789abcdef01234567"}
JUDGE_CHECK = {"verdict": "FAIL", "agreed": 8, "decided": 10, "pass_mark": 0.8, "per_writer": {"teacher": [4, 5]},
               "source": "a fixture"}
BASE_MODEL = ("fixture/base-model", "fedcba9876543210fedcba9876543210fedcba98")
SCORES = {  # (role, seed) -> {namespace: (score, interval)}
    ("base", 0): {"all": (0.70, [0.6, 0.8]), "eval": (0.72, [0.6, 0.84]), "fresh": (0.68, [0.55, 0.81])},
    ("base", 1): {"all": (0.72, [0.62, 0.82]), "eval": (0.74, [0.62, 0.86]), "fresh": (0.70, [0.57, 0.83])},
    ("tuned", 0): {"all": (0.80, [0.7, 0.9]), "eval": (0.82, [0.7, 0.94]), "fresh": (0.78, [0.65, 0.91])},
    ("tuned", 1): {"all": (0.82, [0.72, 0.92]), "eval": (0.84, [0.72, 0.96]), "fresh": (0.80, [0.67, 0.93])},
}
GENERAL = {  # seed -> sets
    0: [{"set": "ifeval", "n": 20, "base": 0.5, "adapter": 0.25, "delta": -0.25, "delta_ci95": [-0.4, -0.1], "clear_drop": True},
        {"set": "gsm8k", "n": 30, "base": 0.9, "adapter": 0.9, "delta": 0.0, "delta_ci95": [-0.1, 0.1], "clear_drop": False}],
    1: [{"set": "ifeval", "n": 20, "base": 0.55, "adapter": 0.3, "delta": -0.25, "delta_ci95": [-0.3, 0.1], "clear_drop": False},
        {"set": "gsm8k", "n": 30, "base": 0.9, "adapter": 0.92, "delta": 0.02, "delta_ci95": [-0.1, 0.1], "clear_drop": False}],
}
FIT = [(1, 0, 0), (-1, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)]  # 3 train, 2 base, 2 tuned
CHECKPOINT = [(0, 0, 0), (0, 0, 0), (3, 0, 0), (3, 0, 0), (3, 4, 0), (3, 4, 0)]  # two lines at each of steps 0, 8, 16
CANDIDATES = {"ck8": {"D": 0.55, "F": 0.3}, "ck16": {"D": 0.7, "F": 0.35}}
OVERLAP = {"eval": {"exact": 0, "near": 0, "max_jaccard": 0.41, "near_threshold": 0.5},
           "fresh": {"exact": 0, "near": 0, "max_jaccard": 0.4, "near_threshold": 0.5}}
SCAN = [{"line": "a", "sources": ["dev: x", "text_train"]}, {"line": "b", "sources": ["text_train"]},
        {"line": "c", "sources": ["text_checkpoints", "text_eval"]}]
DESCRIPTION = ("# Submission\n\n- Team lead: @someone\n\n## Acknowledgment\n\n"
               "- Rules read and accepted by: @{handle}, 2026-12-04\n")
MANIFEST = {"description": "A fixture adapter, trained on 3 rows.", "run": {"command": "run-it --out here", "gpus": 1,
            "hardware": "H100", "minutes": 6}, "finetune": {"eval_command": "eval-it --seed 0"},
            "agents": [{"name": "Claude Code", "model": "claude-opus-5-5"}]}


def judge_status():
    return report_scores.judge_clause(JUDGE, JUDGE_CHECK, False)


def schema_extras():
    return {"codes": {"steps": [0, 8, 16]}, "tuned_checkpoint": 16,
            "embedder": {"model": "fixture/embedder", "revision": "abcdef0123456789abcdef0123456789abcdef01"},
            "projection": {"version": "v1"}, "judge": {"status": judge_status()}}


def ids_json():
    return json.dumps({"items": ["eval-1", "eval-2", "fresh-1"], "subset": ["eval-1", "fresh-1"]}).encode()


def put(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)
    return path


LOSS = [{"step": 1, "loss": 3.0, "epoch": 0.02}, {"step": 2, "loss": 3.25, "epoch": 0.04}, {"step": 3, "loss": 1.5, "epoch": 0.06}]


def score_json(role, seed):
    summary = {ns: {"pairs": 10, "comparisons": 30, "score": s, "interval_95": i} for ns, (s, i) in SCORES[(role, seed)].items()}
    return {"role": role, "model": BASE_MODEL[0], "revision": BASE_MODEL[1], "lora": role == "tuned", "pairs_sha256": "p" * 64,
            "settings": {"generation": {"seed": seed, "temperature": 0.7}, "judge": dict(JUDGE, workers=2)}, "summary": summary}


def write_runs(tmp):
    """Returns the option paths for build_numbers.build / publish_space stage."""
    runs = os.path.join(tmp, "runs")
    for (role, seed) in SCORES:
        folder = os.path.join(runs, f"eval-{role}-seed{seed}")
        put(os.path.join(folder, "score.json"), score_json(role, seed))
        if role == "tuned":
            put(os.path.join(folder, "general", "report.json"), {"sets": GENERAL[seed]})
    return {
        "runs": runs,
        "pin": put(os.path.join(tmp, "PIN.json"), {"repo": "owner/dataset", "revision": "1" * 40, "path": "train.jsonl",
                                                 "sha256": "2" * 64, "rows": 7}),
        "hub": put(os.path.join(tmp, "hub.json"), {"repo": "owner/adapter", "commit": "3" * 40, "checkpoint": "/x/checkpoint-16"}),
        "choice": put(os.path.join(tmp, "choice.json"), {"chosen": 16}),
        "projection_meta": put(os.path.join(tmp, "meta.json"), {
            "counts": {"fit": 11, "transform": 4}, "sha256": {"coords": "4" * 64}, "version": "v1",
            "umap": {"metric": "cosine", "min_dist": 0.1, "n_components": 3, "n_neighbors": 30, "random_state": 42}}),
        "judge_check": put(os.path.join(tmp, "judge_check.json"), JUDGE_CHECK),
        "loss": put(os.path.join(tmp, "loss_per_step.json"), LOSS),
    }


def write_findings(tmp, opts, handle="someone"):
    """opts with the findings' files and the writeup's manifest and description added; the choice gains its
    candidates, so numbers.json carries the curve and the jump (the export needs checkpoint lines at three steps)."""
    put(opts["choice"], {"chosen": 16, "candidates": CANDIDATES})
    manifest = os.path.join(tmp, "manifest.yaml")
    with open(manifest, "w", encoding="utf-8") as f:
        json.dump(MANIFEST, f)
    description = os.path.join(tmp, "SUBMISSION.md")
    with open(description, "w", encoding="utf-8") as f:
        f.write(DESCRIPTION.format(handle=handle))
    return {**opts, "overlap": put(os.path.join(tmp, "overlap.json"), OVERLAP),
            "scan_reviewed": put(os.path.join(tmp, "scan-reviewed.json"), SCAN), "manifest": manifest,
            "description": description}


def write_third_party(tmp, opts, vendor_pin):
    """opts with a copy of the shipped third_party.json whose three.js version is the fixture vendor pin's."""
    with open(os.path.join(ENTRY, "cards", "third_party.json"), encoding="utf-8") as f:
        tp = json.load(f)
    with open(vendor_pin, encoding="utf-8") as f:
        tp["libraries"]["three.js"]["version"] = json.load(f)["version"]
    return {**opts, "third_party": put(os.path.join(tmp, "third_party.json"), tp)}


def stage_argv(opts):
    argv = ["--runs", opts["runs"], "--pin", opts["pin"], "--hub", opts["hub"], "--choice", opts["choice"],
            "--projection-meta", opts["projection_meta"], "--judge-check", opts["judge_check"], "--loss", opts["loss"]]
    for key in ("overlap", "scan_reviewed", "manifest", "description", "third_party"):
        if key in opts:
            argv += [f"--{key.replace('_', '-')}", opts[key]]
    return argv
