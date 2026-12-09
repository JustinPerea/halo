"""The VDATA-04 scan of the export folder: allowlists first, then the denylist. Exits 1 on any finding.

  python viz/scan_export.py --export DIR [--points-meta FILE] --dev-lines FILE... [--reviewed-allow FILE]

Names are matched on JSON keys and file names only; string values are judged by provenance, dev-line equality and,
for judge.status, exact equality with the run-time judge clause.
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

from viz import export_points  # noqa: E402

ROOT = os.path.expanduser("~/.cache/halo-vis")
FILE_ALLOW = re.compile(r"^(positions\.f32|attr_(set|feeling|strength|model|step|judge)\.u8|attr_item\.u16|"
                        r"ids\.json|text_(eval|checkpoints|train)\.json|schema\.json)$")
EXCLUDED_NAME = re.compile(r"white.?circle|wc_|verdict|filter|reject|candidate|teacher|decision|flags|"
                           r"wrong_feeling|answers?\.json|audit|label", re.I)
ITEM_ID = re.compile(r"^(eval|fresh)-\d+-(low|high)$")
TEXT_KEYS = {"lines"}
FILE_KEYS = {"dtype", "shape", "bytes", "sha256"}
SCHEMA_KEYS = {
    "N": None, "counts": None, "order": None, "tuned_checkpoint": None,
    "files": "files",
    "codes": {"set", "feeling", "strength", "model", "steps", "none_u8", "none_u16", "item"},
    "projection": {"version", "params", "coords_sha256"},
    "embedder": {"model", "revision"},
    "judge": {"meaning", "encoding", "status"},
    "text": {"eval_and_checkpoint_lines", "training_lines"},
}
PARAM_KEYS = {"n_components", "n_neighbors", "min_dist", "metric", "random_state", "n_jobs"}
COUNT_KEYS = set(export_points.SETS)


def normalise(text: str) -> str:
    return " ".join(text.split()).lower()


def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _jsonl(path: str) -> list:
    return [json.loads(line) for line in _read(path).decode("utf-8").splitlines() if line.strip()]


def _name_findings(keys, where: str) -> list:
    return [f"{where}: name '{k}' matches the excluded-field pattern" for k in keys if EXCLUDED_NAME.search(str(k))]


def _keys_finding(keys, allowed: set, where: str) -> list:
    return [f"{where}: unknown key '{k}'" for k in sorted(keys - allowed)]


def _scan_schema(schema: dict, folder: set, judge_status: str) -> list:
    out = _keys_finding(set(schema), set(SCHEMA_KEYS), "schema.json")
    out += _name_findings(schema, "schema.json")
    for key, allowed in SCHEMA_KEYS.items():
        sub = schema.get(key)
        if not isinstance(sub, dict):
            continue
        out += _name_findings(sub, f"schema.json {key}")
        if allowed == "files":
            for name, rec in sub.items():
                if not FILE_ALLOW.match(name) or name == "schema.json":
                    out.append(f"schema.json files: '{name}' is not an allowed export file")
                out += _keys_finding(set(rec), FILE_KEYS, f"schema.json files.{name}")
                out += _name_findings(rec, f"schema.json files.{name}")
        elif allowed:
            out += _keys_finding(set(sub), allowed, f"schema.json {key}")
    out += _keys_finding(set(schema.get("projection", {}).get("params", {})), PARAM_KEYS, "schema.json projection.params")
    out += _name_findings(schema.get("projection", {}).get("params", {}), "schema.json projection.params")
    out += _keys_finding(set(schema.get("counts", {})), COUNT_KEYS, "schema.json counts")
    if schema.get("judge", {}).get("status") != judge_status:
        out.append("schema.json: judge.status is not the run-time judge clause")
    return out


def _sources(sources: dict) -> dict:
    train = set()
    for row in _jsonl(sources["train"]):
        train.update(m["content"] for m in row["messages"] if m["role"] == "assistant")
    return {"train": train,
            "eval": {r["line"] for p in sources["eval"] for r in _jsonl(p)},
            "checkpoints": {r["line"] for p in sources["checkpoints"] for r in _jsonl(p)}}


def _dev_lines(paths: list) -> set:
    return {normalise(r["line"]) for p in paths for r in _jsonl(p)}


def scan(export_dir: str, sources: dict, dev_line_files: list, judge_status: str, reviewed_allow: str = None):
    """(findings, reviewed): findings are strings, reviewed are the dev-line collisions an allow entry covers."""
    findings, reviewed = [], []
    names = set(os.listdir(export_dir))
    findings += _name_findings(names, "export folder")
    findings += [f"export folder: '{n}' is not an allowed export file" for n in sorted(names)
                 if not FILE_ALLOW.match(n)]
    if "schema.json" not in names:
        return findings + ["export folder: schema.json is missing"], reviewed
    schema = json.loads(_read(os.path.join(export_dir, "schema.json")).decode("utf-8"))
    findings += _scan_schema(schema, names, judge_status)
    listed = set(schema.get("files", {}))
    findings += [f"export folder: '{n}' is not listed in schema.json" for n in sorted(names - listed - {"schema.json"})]
    for n in sorted(listed - names):
        findings.append(f"schema.json lists '{n}' but the file is absent")
    for n in sorted(listed & names):
        data = _read(os.path.join(export_dir, n))
        rec = schema["files"][n]
        if hashlib.sha256(data).hexdigest() != rec.get("sha256") or len(data) != rec.get("bytes"):
            findings.append(f"{n}: sha256 or size differs from schema.json")

    allowed = _sources(sources)
    dev = _dev_lines(dev_line_files)
    allow = set()
    if reviewed_allow and os.path.exists(reviewed_allow):
        allow = {normalise(e["line"]) for e in json.loads(_read(reviewed_allow).decode("utf-8"))}

    def text_file(name: str, pools: list):
        if name not in names:
            return
        doc = json.loads(_read(os.path.join(export_dir, name)).decode("utf-8"))
        findings.extend(_keys_finding(set(doc), TEXT_KEYS, name))
        findings.extend(_name_findings(doc, name))
        for s in doc.get("lines", []):
            if not isinstance(s, str) or not any(s in allowed[p] for p in pools):
                findings.append(f"{name}: a string is not byte-equal to any source line")
            elif normalise(s) in dev:
                (reviewed if normalise(s) in allow else findings).append(
                    f"{name}: line equals a dev-1 line: {s[:60]!r}")

    text_file("text_train.json", ["train"])
    text_file("text_eval.json", ["eval"])
    text_file("text_checkpoints.json", ["checkpoints"])
    if "ids.json" in names:
        ids = json.loads(_read(os.path.join(export_dir, "ids.json")).decode("utf-8"))
        findings += _keys_finding(set(ids), {"items", "subset"}, "ids.json")
        findings += _name_findings(ids, "ids.json")
        for i in list(ids.get("items", [])) + list(ids.get("subset", [])):
            if str(i).startswith("dev-"):
                findings.append(f"ids.json: dev id '{i}'")
            elif not ITEM_ID.match(str(i)):
                findings.append(f"ids.json: id '{i}' is not an eval or fresh item id")
    return findings, reviewed


def sources_from_meta(meta_path: str) -> dict:
    """Source files by role from points-meta.json; refuses a file whose sha256 differs from the meta."""
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    out = {"train": None, "eval": [], "checkpoints": []}
    for path, sha in meta["sources_sha256"].items():
        if hashlib.sha256(_read(path)).hexdigest() != sha:
            raise ValueError(f"{path}: sha256 differs from points-meta.json")
        if path.endswith("halo_train.jsonl"):
            out["train"] = path
        elif re.search(r"/eval-(base|tuned)-seed0/lines\.jsonl$", path):
            out["eval"].append(path)
        elif path.endswith("/evalsub/lines.jsonl"):
            out["checkpoints"].append(path)
    if not (out["train"] and len(out["eval"]) == 2 and out["checkpoints"]):
        raise ValueError("points-meta.json does not list the training file, two seed-0 line files and the curve")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--points-meta", default=os.path.join(ROOT, "viz", "points-meta.json"))
    ap.add_argument("--dev-lines", nargs="+", required=True)
    ap.add_argument("--reviewed-allow", default=os.path.join(ROOT, "viz", "scan-reviewed.json"))
    a = ap.parse_args()
    findings, reviewed = scan(a.export, sources_from_meta(a.points_meta), a.dev_lines,
                              export_points.run_time_judge_status(), a.reviewed_allow)
    print(f"scan of {a.export}")
    for r in reviewed:
        print(f"reviewed: {r}")
    for f in findings:
        print(f"FINDING: {f}")
    print(f"{len(findings)} findings")
    sys.exit(1 if findings else 0)


if __name__ == "__main__":
    main()
