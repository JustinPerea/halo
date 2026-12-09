"""Build numbers.json, the figures the Space states beside the image, from the run files.

  build_numbers.py --export DIR --runs DIR --pin FILE --hub FILE --choice FILE --projection-meta FILE --out FILE

Every figure is {value, display, source}. `source` is {file, field} for a value read as it stands, or
{files, field, op} for a derived one: op "mean" is round(sum / count, 4) over the files, "any" is true when any
file's field is true, "len" is the length of the list at the field of the one file, "count_prefix" (with a
`prefix` key) counts that list's entries starting with the prefix. `field` is a dot path (list indices as
integers). While building, file paths are absolute or start with ~/; the written numbers.json holds them relative
to --root (the run root, ~/.cache/halo-vis by default), so no local path ships. `value` is always the full value;
only `display` shortens it. The page prints displays and computes nothing. No Hub call is made, and no value has a default.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = os.path.dirname(HERE)
if ENTRY not in sys.path:
    sys.path.insert(0, ENTRY)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from cards import fill_cards  # noqa: E402
from eval import judge_check, report_scores  # noqa: E402
from local_paths import find_local_path  # noqa: E402

ROLES = ("base", "tuned")
SCORE_SETS = ("eval", "fresh", "all")
SET_LABELS = {"ifeval": "IFEval", "gsm8k": "GSM8K", "mmlu_pro": "MMLU-Pro", "bfcl": "BFCL"}
HOME = os.path.expanduser("~")
DEFAULT_ROOT = os.path.join(HOME, ".cache", "halo-vis")
SHORT = 12


class NumbersError(ValueError):
    pass


def short_path(path: str) -> str:
    if path.startswith("~/"):
        return path
    path = os.path.abspath(path)
    return "~" + path[len(HOME):] if path == HOME or path.startswith(HOME + os.sep) else path


def expand_path(path: str) -> str:
    return os.path.expanduser(path)


def read_source_json(path: str):
    real = expand_path(path)
    if not os.path.isfile(real):
        raise NumbersError(f"source file missing: {path}")
    with open(real, encoding="utf-8") as f:
        return json.load(f)


def relative_to_root(path: str, root: str) -> str:
    real = os.path.abspath(expand_path(path))
    root = os.path.abspath(expand_path(root))
    if real != root and not real.startswith(root + os.sep):
        raise NumbersError(f"source file {path} is outside the run root {root}")
    return os.path.relpath(real, root)


def relativise(node, root: str):
    """Rewrite every source file in a figure tree to a path relative to the run root, in place."""
    if isinstance(node, dict):
        source = node.get("source")
        if isinstance(source, dict):
            if "file" in source:
                source["file"] = relative_to_root(source["file"], root)
            if "files" in source:
                source["files"] = [relative_to_root(f, root) for f in source["files"]]
        for v in node.values():
            relativise(v, root)
    elif isinstance(node, list):
        for v in node:
            relativise(v, root)


def strings(node):
    """Every string in a figure tree, keys included."""
    if isinstance(node, dict):
        for k, v in node.items():
            yield k
            yield from strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from strings(v)
    elif isinstance(node, str):
        yield node


def get_field(obj, field: str):
    for key in field.split("."):
        try:
            obj = obj[int(key)] if isinstance(obj, list) else obj[key]
        except (KeyError, IndexError, ValueError, TypeError) as e:
            raise NumbersError(f"field {field} does not resolve (at {key})") from e
    return obj


def resolve(source: dict):
    """The value a source gives, read from its file(s); the round trip of every figure."""
    files = source.get("files") or [source["file"]]
    values = [get_field(read_source_json(f), source["field"]) for f in files]
    op = source.get("op")
    if op is None:
        if len(values) != 1:
            raise NumbersError("a source without op names one file")
        return values[0]
    if op == "mean":
        return round(sum(values) / len(values), 4)
    if op == "any":
        return any(values)
    if op == "len":
        return len(values[0])
    if op == "count_prefix":
        return sum(1 for x in values[0] if str(x).startswith(source["prefix"]))
    raise NumbersError(f"unknown op {op}")


def figure(source: dict, display=None, expect=None) -> dict:
    value = resolve(source)
    if expect is not None and expect != value:
        raise NumbersError(f"{source['field']}: the shared computation gives {expect}, the source gives {value}")
    if display is None:
        display = str(value)
    return {"value": value, "display": display, "source": source}


def one(path: str, field: str, display=None) -> dict:
    return figure({"file": short_path(path), "field": field}, display)


def count(value) -> str:
    return f"{value:,}"


def score_text(value) -> str:
    return f"{value:.4f}"


def interval_text(value) -> str:
    return f"[{value[0]:.4f}, {value[1]:.4f}]"


def delta_text(value) -> str:
    return f"{value:+.4f}"


def abbreviated(value) -> str:
    return str(value)[:SHORT]


def run_dirs(runs_root: str) -> dict:
    """{role: {seed: folder}} from eval-ROLE-seedN folders, the same seeds for both roles."""
    found = {role: {} for role in ROLES}
    for name in sorted(os.listdir(runs_root)):
        m = re.fullmatch(r"eval-(base|tuned)-seed(\d+)", name)
        if m and os.path.isfile(os.path.join(runs_root, name, "score.json")):
            found[m.group(1)][int(m.group(2))] = os.path.join(runs_root, name)
    if not found["base"] or sorted(found["base"]) != sorted(found["tuned"]):
        raise NumbersError(f"the base and tuned runs cover different seeds: { {r: sorted(s) for r, s in found.items()} }")
    return found


def score_block(dirs: dict) -> dict:
    out = {}
    for role in ROLES:
        seeds = sorted(dirs[role])
        files = [short_path(os.path.join(dirs[role][s], "score.json")) for s in seeds]
        out[role] = {}
        for ns in SCORE_SETS:
            field = f"summary.{ns}"
            out[role][ns] = {
                "mean": figure({"files": files, "field": f"{field}.score", "op": "mean"}),
                "pairs": figure({"file": files[0], "field": f"{field}.pairs"}, count(get_field(read_source_json(files[0]), f"{field}.pairs"))),
                "seeds": [{"seed": figure({"file": f, "field": "settings.generation.seed"}),
                           "score": figure({"file": f, "field": f"{field}.score"}),
                           "interval": figure({"file": f, "field": f"{field}.interval_95"})} for f in files],
            }
            for node in (out[role][ns]["mean"], *[x for s in out[role][ns]["seeds"] for x in (s["score"],)]):
                node["display"] = score_text(node["value"])
            for s in out[role][ns]["seeds"]:
                s["interval"]["display"] = interval_text(s["interval"]["value"])
    return out


def general_block(dirs: dict) -> list:
    files = [short_path(os.path.join(dirs["tuned"][s], "general", "report.json")) for s in sorted(dirs["tuned"])]
    reports = [read_source_json(f) for f in files]
    names = [[r["set"] for r in rep["sets"]] for rep in reports]
    if any(n != names[0] for n in names):
        raise NumbersError("the general-check reports list their sets in different orders")
    rows = []
    for i, row in enumerate(fill_cards.general_rows(reports)):
        if row["set"] != names[0][i]:
            raise NumbersError("the shared general-check rows are not in report order")
        at = f"sets.{i}"
        rows.append({
            "set": figure({"file": files[0], "field": f"{at}.set"}, SET_LABELS.get(row["set"], row["set"])),
            "n": figure({"file": files[0], "field": f"{at}.n"}, count(row["n"])),
            "base": figure({"files": files, "field": f"{at}.base", "op": "mean"}, score_text(row["base"]), row["base"]),
            "adapter": figure({"files": files, "field": f"{at}.adapter", "op": "mean"}, score_text(row["adapter"]), row["adapter"]),
            "delta": figure({"files": files, "field": f"{at}.delta", "op": "mean"}, delta_text(row["delta"]), row["delta"]),
            "deltas": [figure({"file": f, "field": f"{at}.delta"}, delta_text(d)) for f, d in zip(files, row["deltas"])],
            "drop": figure({"files": files, "field": f"{at}.clear_drop", "op": "any"}, "yes" if row["drop"] else "no", row["drop"]),
        })
    return rows


def build(export_dir: str, runs_root: str, pin: str, hub: str, choice: str, projection_meta: str, out: str,
          judge_check_path: str = judge_check.JUDGE_CHECK_PATH, root: str = DEFAULT_ROOT) -> dict:
    export_dir = os.path.abspath(export_dir)
    schema_path = os.path.join(export_dir, "schema.json")
    ids_path = os.path.join(export_dir, "ids.json")
    schema = read_source_json(schema_path)
    dirs = run_dirs(runs_root)
    runs = report_scores.load_runs([d for role in ROLES for _, d in sorted(dirs[role].items())])
    judge = report_scores.check_runs(runs)
    clause = report_scores.judge_clause(judge, judge_check.read_judge_check(judge_check_path), False)
    if clause != schema["judge"]["status"]:
        raise NumbersError("the run-time judge clause differs from schema.json judge.status")
    models = {(r["score"]["model"], r["score"]["revision"]) for r in runs}
    if len(models) != 1:
        raise NumbersError(f"the runs name more than one base model and revision: {sorted(models)}")
    base_score = short_path(os.path.join(dirs["base"][min(dirs["base"])], "score.json"))
    seed0 = short_path(os.path.join(dirs["base"][0], "score.json")) if 0 in dirs["base"] else base_score
    sch = short_path(schema_path)
    nums = {
        "judge_clause": clause,
        "counts": {s: figure({"file": sch, "field": f"counts.{s}"}, count(schema["counts"][s])) for s in schema["counts"]},
        "total": figure({"file": sch, "field": "N"}, count(schema["N"])),
        "steps": {"count": figure({"file": sch, "field": "codes.steps", "op": "len"}, count(len(schema["codes"]["steps"]))),
                  "tuned_checkpoint": figure({"file": sch, "field": "tuned_checkpoint"})},
        "items": {
            "eval": figure({"file": short_path(ids_path), "field": "items", "op": "count_prefix", "prefix": "eval"}, None),
            "fresh": figure({"file": short_path(ids_path), "field": "items", "op": "count_prefix", "prefix": "fresh"}, None),
            "subset": figure({"file": short_path(ids_path), "field": "subset", "op": "len"}, None),
        },
        "dataset": {k: one(pin, k) for k in ("repo", "revision", "path", "sha256", "rows")},
        "models": {"base": one(base_score, "model"), "base_revision": one(base_score, "revision"),
                   "adapter": one(hub, "repo"), "adapter_commit": one(hub, "commit"),
                   "adapter_checkpoint": one(choice, "chosen")},
        "lines_seed": one(seed0, "settings.generation.seed"),
        "scores": score_block(dirs),
        "general": general_block(dirs),
        "positions": {
            "embedder": one(schema_path, "embedder.model"), "embedder_revision": one(schema_path, "embedder.revision"),
            "version": one(projection_meta, "version"),
            "coords_sha256": one(projection_meta, "sha256.coords"),
            "fit": one(projection_meta, "counts.fit"), "transform": one(projection_meta, "counts.transform"),
            "neighbours": one(projection_meta, "umap.n_neighbors"), "min_dist": one(projection_meta, "umap.min_dist"),
            "metric": one(projection_meta, "umap.metric"), "random_state": one(projection_meta, "umap.random_state"),
        },
    }
    for node in nums["counts"].values():
        node["display"] = count(node["value"])
    for node in nums["items"].values():
        node["display"] = count(node["value"])
    for key in ("fit", "transform"):
        nums["positions"][key]["display"] = count(nums["positions"][key]["value"])
    nums["dataset"]["rows"]["display"] = count(nums["dataset"]["rows"]["value"])
    for key in ("revision", "sha256"):
        nums["dataset"][key]["display"] = abbreviated(nums["dataset"][key]["value"])
    nums["models"]["base_revision"]["display"] = abbreviated(nums["models"]["base_revision"]["value"])
    nums["models"]["adapter_commit"]["display"] = abbreviated(nums["models"]["adapter_commit"]["value"])
    nums["positions"]["embedder_revision"]["display"] = abbreviated(nums["positions"]["embedder_revision"]["value"])
    nums["positions"]["coords_sha256"]["display"] = abbreviated(nums["positions"]["coords_sha256"]["value"])
    relativise(nums, root)
    text = json.dumps(nums, indent=1)
    bad = find_local_path("\n".join(strings(nums)))
    if bad:
        raise NumbersError(f"numbers.json would carry a local path ({bad})")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
        f.write("\n")
    return nums


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("export", "runs", "pin", "hub", "choice", "projection-meta", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--judge-check", default=judge_check.JUDGE_CHECK_PATH)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    args = ap.parse_args(argv)
    try:
        nums = build(args.export, args.runs, args.pin, args.hub, args.choice, args.projection_meta, args.out, args.judge_check, args.root)
    except (NumbersError, OSError, KeyError, ValueError) as e:
        print(f"build_numbers: {e}", file=sys.stderr)
        return 2
    print(f"NUMBERS_BUILT {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
