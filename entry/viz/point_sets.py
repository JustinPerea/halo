"""The point manifest: every point the painting draws, in one fixed order, with its attributes.

  python viz/point_sets.py [--root ~/.cache/halo-vis] [--out ~/.cache/halo-vis/viz]

Order: train rows by row index, base lines by (item, sample), tuned lines the same, then the checkpoint lines
step-major (0, 8, ..., 116) in the item order of viz/evalsub.json. Writes points.jsonl, texts.jsonl (index and
text only, for the embedder) and points-meta.json (sha256 of every source read, counts, empty lines).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

_ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ENTRY not in sys.path:
    sys.path.insert(0, _ENTRY)

from viz import note_parse  # noqa: E402

ROOT = os.path.expanduser("~/.cache/halo-vis")
EVALSUB = os.path.join(_ENTRY, "viz", "evalsub.json")
MODEL_BASE, MODEL_TUNED, MODEL_CHECKPOINT = 0, 1, 2
CURVE_LABEL = re.compile(r"^(base|ck(\d+))$")


class _Sources:
    """Opens every source through one door and remembers its sha256."""

    def __init__(self):
        self.sha = {}

    def read(self, path: str) -> bytes:
        with open(path, "rb") as f:
            data = f.read()
        self.sha[path] = hashlib.sha256(data).hexdigest()
        return data

    def jsonl(self, path: str) -> list:
        return [json.loads(line) for line in self.read(path).decode("utf-8").splitlines() if line.strip()]

    def json(self, path: str):
        return json.loads(self.read(path).decode("utf-8"))


def _point(set_, text, feeling, strength, model, step, judge, item, sample=None) -> dict:
    return {"set": set_, "feeling": feeling, "strength": strength, "model": model, "step": step, "judge": judge,
            "item": item, "sample": sample, "text": text}


def _train_points(src: _Sources, path: str, tables: dict) -> list:
    out = []
    for i, row in enumerate(src.jsonl(path)):
        user = next(m["content"] for m in row["messages"] if m["role"] == "user")
        text = next(m["content"] for m in row["messages"] if m["role"] == "assistant")
        try:
            feeling, strength, _ = note_parse.parse_feel(user, tables)
        except ValueError as e:
            raise ValueError(f"training row {i}: {e}") from e
        out.append(_point("train", text, feeling, strength, None, None, None, i))
    return out


def _grid_index(rows: list) -> dict:
    return {(r["item_id"], r["sample"]): r for r in rows}


def _line_points(set_: str, lines: list, grid: list, strongest: dict, model, step, samples: bool) -> list:
    g = _grid_index(grid)
    out = []
    for r in sorted(lines, key=lambda r: (r["item_id"], r["sample"])):
        key = (r["item_id"], r["sample"])
        if key not in g or g[key]["line"] != r["line"]:
            raise ValueError(f"line and grid disagree for {key}")
        feeling, strength = strongest[r["item_id"]]
        out.append(_point(set_, r["line"], feeling, strength, model, step, g[key]["expected"], r["item_id"],
                          r["sample"] if samples else None))
    return out


def build_points(root: str = ROOT, evalsub_path: str = EVALSUB) -> tuple:
    """(points, meta). Refuses a choice.json that is not lines_ready or whose tuned run is not the chosen checkpoint."""
    src = _Sources()
    runs = os.path.join(root, "runs")
    choice = src.json(os.path.join(runs, "curve-1", "choice.json"))
    if choice.get("lines_ready") is not True:
        raise ValueError("choice.json: lines_ready is not true")
    lines_run = choice["lines_run"]
    chosen = choice["chosen"]
    seed0 = {role: os.path.join(runs, lines_run, f"eval-{role}-seed0") for role in ("base", "tuned")}
    tuned_run = src.json(os.path.join(seed0["tuned"], "run.json"))
    if not str(tuned_run["lora"]).endswith(f"checkpoint-{chosen}"):
        raise ValueError(f"seed-0 tuned run used {tuned_run['lora']}, not checkpoint-{chosen}")

    tables = note_parse.load_tables()
    points = _train_points(src, os.path.join(root, "inputs", "feeling-lines-sft", "halo_train.jsonl"), tables)
    items = src.jsonl(os.path.join(seed0["tuned"], "items.jsonl"))
    strongest = {it["item_id"]: tuple(it["strongest"]) for it in items}
    for role, model in (("base", MODEL_BASE), ("tuned", MODEL_TUNED)):
        points += _line_points(role, src.jsonl(os.path.join(seed0[role], "lines.jsonl")),
                               src.jsonl(os.path.join(seed0[role], "grid.jsonl")), strongest, model, None, True)

    sub = src.json(evalsub_path)
    labels = sorted((l for l in os.listdir(os.path.join(runs, "curve-1")) if CURVE_LABEL.match(l)),
                    key=lambda l: 0 if l == "base" else int(l[2:]))
    steps = [0 if l == "base" else int(l[2:]) for l in labels]
    for label, step in zip(labels, steps):
        lines = src.jsonl(os.path.join(runs, "curve-1", label, "evalsub", "lines.jsonl"))
        grid = src.jsonl(os.path.join(runs, "curve-1", "judge-j0", label, "evalsub", "grid.jsonl"))
        by_item = {r["item_id"]: r for r in lines}
        if set(by_item) != set(sub["items"]) or len(lines) != len(sub["items"]):
            raise ValueError(f"{label}: lines are not exactly the eval subset, one sample each")
        ordered = [by_item[i] for i in sub["items"]]
        g = _grid_index(grid)
        for r in ordered:
            key = (r["item_id"], r["sample"])
            if key not in g or g[key]["line"] != r["line"]:
                raise ValueError(f"{label}: line and grid disagree for {key}")
            feeling, strength = strongest[r["item_id"]]
            points.append(_point("checkpoint", r["line"], feeling, strength,
                                 MODEL_BASE if step == 0 else MODEL_CHECKPOINT, step, g[key]["expected"],
                                 r["item_id"], r["sample"]))

    counts, empty = {}, {}
    for p in points:
        counts[p["set"]] = counts.get(p["set"], 0) + 1
        if not p["text"].strip():
            empty[p["set"]] = empty.get(p["set"], 0) + 1
    meta = {"chosen": chosen, "lines_run": lines_run, "steps": steps, "counts": counts, "empty_lines": empty,
            "total": len(points), "sources_sha256": dict(sorted(src.sha.items()))}
    return points, meta


def write_points(points: list, meta: dict, out: str) -> None:
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "points.jsonl"), "w", encoding="utf-8") as f:
        for i, p in enumerate(points):
            f.write(json.dumps({"i": i} | p, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "texts.jsonl"), "w", encoding="utf-8") as f:
        for i, p in enumerate(points):
            f.write(json.dumps({"i": i, "text": p["text"]}, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "points-meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
        f.write("\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--out", default=os.path.join(ROOT, "viz"))
    args = ap.parse_args(argv)
    points, meta = build_points(args.root)
    write_points(points, meta, args.out)
    print(json.dumps({"total": meta["total"], "counts": meta["counts"], "empty_lines": meta["empty_lines"]}))


if __name__ == "__main__":
    main()
