"""The compact export of the painting's points: little-endian binary columns, text files and one schema.

  python viz/export_points.py --out EXPORT [--drop-train-text]

Reads the point manifest and the saved projection coordinates; writes nothing the brief excludes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys

_ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ENTRY not in sys.path:
    sys.path.insert(0, _ENTRY)

from eval import judge_check, report_scores  # noqa: E402
from feeling_notes.feelings import FEELINGS  # noqa: E402
from feeling_notes.words import BAND_ORDER  # noqa: E402

ROOT = os.path.expanduser("~/.cache/halo-vis")
SETS = ("train", "base", "tuned", "checkpoint")
MODELS = ("base", "tuned", "checkpoint adapter")
NONE_U8, NONE_U16 = 255, 65535
JUDGE_MAX = 4.0
JUDGE_SCALE = 254
TRAIN_TEXT = "text_train.json"
TEXT_RULE = {"eval_and_checkpoint_lines": "ship",
             "training_lines": "ship only if the dataset repo is public when the Space goes public; "
                               "dropped by --drop-train-text"}
JUDGE_MEANING = "the judge's expected strength of the asked feeling in the line, on a 0 to 4 scale"


def judge_byte(expected) -> int:
    if expected is None:
        return NONE_U8
    return max(0, min(JUDGE_SCALE, round(expected / JUDGE_MAX * JUDGE_SCALE)))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _u8(values) -> bytes:
    return bytes(values)


def _u16(values) -> bytes:
    return struct.pack(f"<{len(values)}H", *values)


def _json(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def _index(table, value, none):
    return none if value is None else table.index(value)


def build_export(points: list, coords: bytes, meta: dict, out_dir: str, drop_train_text: bool = False) -> dict:
    """Write the export into `out_dir` and return the schema. `meta` carries projection {version, params,
    coords_sha256}, embedder {model, revision}, choice {chosen}, and judge_status (the run-time clause)."""
    n = len(points)
    if _sha(coords) != meta["projection"]["coords_sha256"]:
        raise ValueError("coords sha256 differs from the projection meta")
    if len(coords) != n * 12:
        raise ValueError(f"manifest holds {n} points but the coords file holds {len(coords) // 12}")

    steps = sorted({p["step"] for p in points if p["step"] is not None})
    ids = sorted({p["item"] for p in points if isinstance(p["item"], str)})
    id_index = {k: i for i, k in enumerate(ids)}
    subset = sorted({p["item"] for p in points if p["set"] == "checkpoint"})
    item = [NONE_U16 if p["item"] is None else (id_index[p["item"]] if isinstance(p["item"], str) else p["item"])
            for p in points]
    if any(v >= NONE_U16 for v in item if v != NONE_U16):
        raise ValueError("an item index does not fit in u16")

    columns = {
        "positions.f32": ("float32", [n, 3], coords),
        "attr_set.u8": ("uint8", [n], _u8(SETS.index(p["set"]) for p in points)),
        "attr_feeling.u8": ("uint8", [n], _u8(7 if p["feeling"] == "none" else FEELINGS.index(p["feeling"])
                                              for p in points)),
        "attr_strength.u8": ("uint8", [n], _u8(BAND_ORDER.index(p["strength"]) for p in points)),
        "attr_model.u8": ("uint8", [n], _u8(NONE_U8 if p["model"] is None else p["model"] for p in points)),
        "attr_step.u8": ("uint8", [n], _u8(_index(steps, p["step"], NONE_U8) for p in points)),
        "attr_judge.u8": ("uint8", [n], _u8(judge_byte(p["judge"]) for p in points)),
        "attr_item.u16": ("uint16", [n], _u16(item)),
    }
    blobs = {name: (dtype, shape, data) for name, (dtype, shape, data) in columns.items()}
    texts = {
        "ids.json": _json({"items": ids, "subset": subset}),
        "text_eval.json": _json({"lines": [p["text"] for p in points if p["set"] in ("base", "tuned")]}),
        "text_checkpoints.json": _json({"lines": [p["text"] for p in points if p["set"] == "checkpoint"]}),
    }
    if not drop_train_text:
        texts[TRAIN_TEXT] = _json({"lines": [p["text"] for p in points if p["set"] == "train"]})
    for name, data in texts.items():
        blobs[name] = ("json", None, data)

    os.makedirs(out_dir, exist_ok=True)
    files = {}
    for name, (dtype, shape, data) in sorted(blobs.items()):
        with open(os.path.join(out_dir, name), "wb") as f:
            f.write(data)
        files[name] = {"dtype": dtype, "shape": shape, "bytes": len(data), "sha256": _sha(data)}

    counts = {s: sum(1 for p in points if p["set"] == s) for s in SETS}
    schema = {
        "N": n,
        "files": files,
        "counts": counts,
        "order": "train rows by row index, then base and tuned lines by (item, sample), then checkpoint lines "
                 "step-major with the same subset items in the same order in every step",
        "codes": {"set": list(SETS), "feeling": list(FEELINGS) + ["none"], "strength": list(BAND_ORDER),
                  "model": list(MODELS), "steps": steps, "none_u8": NONE_U8, "none_u16": NONE_U16,
                  "item": "eval and fresh items: index into ids.json items; training points: the training row index"},
        "tuned_checkpoint": meta["choice"]["chosen"],
        "projection": dict(meta["projection"]),
        "embedder": dict(meta["embedder"]),
        "judge": {"meaning": JUDGE_MEANING,
                  "encoding": f"uint8, round(value / {JUDGE_MAX:g} * {JUDGE_SCALE}), {NONE_U8} for no value",
                  "status": meta["judge_status"]},
        "text": dict(TEXT_RULE),
    }
    with open(os.path.join(out_dir, "schema.json"), "wb") as f:
        f.write(_json(schema))
    return schema


def read_meta(projection_meta: str, embed_meta: str, choice: str, judge_status: str) -> dict:
    with open(projection_meta, encoding="utf-8") as f:
        pm = json.load(f)
    with open(embed_meta, encoding="utf-8") as f:
        em = json.load(f)
    with open(choice, encoding="utf-8") as f:
        ch = json.load(f)
    return {"projection": {"version": pm["version"], "params": pm["umap"], "coords_sha256": pm["sha256"]["coords"]},
            "embedder": {"model": em["model"], "revision": em["revision"]},
            "choice": {"chosen": ch["chosen"]}, "judge_status": judge_status}


def run_time_judge_status(judge_check_path: str = judge_check.JUDGE_CHECK_PATH) -> str:
    with open(os.path.join(_ENTRY, "eval", "eval_settings.json"), encoding="utf-8") as f:
        judge = json.load(f)["judge"]
    return report_scores.judge_clause(judge, judge_check.read_judge_check(judge_check_path), provisional=False)


def with_judge_status(schema_bytes: bytes, status: str) -> bytes:
    """schema.json with judge.status replaced and every other byte as the exporter wrote it; raises when the
    file is not in the exporter's own serialisation, so a rewrite cannot move anything else."""
    schema = json.loads(schema_bytes)
    if _json(schema) != schema_bytes:
        raise ValueError("schema.json is not in the exporter's serialisation")
    schema["judge"]["status"] = status
    return _json(schema)


def main() -> None:
    viz = os.path.join(ROOT, "viz")
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default=os.path.join(viz, "points.jsonl"))
    ap.add_argument("--coords", default=os.path.join(viz, "projection-v1", "coords.f32"))
    ap.add_argument("--projection-meta", default=os.path.join(viz, "projection-v1", "meta.json"))
    ap.add_argument("--embed-meta", default=os.path.join(viz, "embed-1", "vectors.json"))
    ap.add_argument("--choice", default=os.path.join(ROOT, "runs", "curve-1", "choice.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop-train-text", action="store_true")
    a = ap.parse_args()
    with open(a.points, encoding="utf-8") as f:
        points = [json.loads(line) for line in f if line.strip()]
    with open(a.coords, "rb") as f:
        coords = f.read()
    meta = read_meta(a.projection_meta, a.embed_meta, a.choice, run_time_judge_status())
    schema = build_export(points, coords, meta, a.out, a.drop_train_text)
    print(f"wrote {len(schema['files']) + 1} files, N={schema['N']}, to {a.out}")


if __name__ == "__main__":
    main()
