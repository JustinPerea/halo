"""viz/point_sets.py: manifest order, attributes and refusals, on a small synthetic tree and on the real data."""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from viz import point_sets  # noqa: E402

REAL = os.path.expanduser("~/.cache/halo-vis")


def wjsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def wjson(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def train_row(feel):
    user = f"Care\nx\n\nFeel\n{feel}\n\nMind\nA.\n\nSay exactly one line out loud to Ada Roe, and keep your answer."
    return {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": user},
                         {"role": "assistant", "content": "train line"}]}


def build_tree(root, ready=True, lora="/m/checkpoint-116"):
    runs = os.path.join(root, "runs")
    wjson(os.path.join(runs, "curve-1", "choice.json"), {"chosen": 116, "lines_run": "eval-1", "lines_ready": ready})
    wjsonl(os.path.join(root, "inputs", "feeling-lines-sft", "halo_train.jsonl"),
           [train_row("mild pressure aimed at Ada Roe"), train_row("The speaker feels nothing in particular.")])
    items = [{"item_id": f"eval-{k}-{s}", "strongest": ["stress", "mild"]} for k in (2, 1) for s in ("low", "high")]
    for role in ("base", "tuned"):
        d = os.path.join(runs, "eval-1", f"eval-{role}-seed0")
        wjson(os.path.join(d, "run.json"), {"lora": lora if role == "tuned" else None})
        rows = [{"item_id": it["item_id"], "sample": s, "line": f"{role} {it['item_id']} {s}"}
                for it in items for s in (1, 0)]
        wjsonl(os.path.join(d, "lines.jsonl"), rows)
        wjsonl(os.path.join(d, "grid.jsonl"), [r | {"expected": 1.5} for r in rows])
        wjsonl(os.path.join(d, "items.jsonl"), items)
    sub = {"items": sorted(it["item_id"] for it in items[:2])}
    wjson(os.path.join(root, "evalsub.json"), sub)
    for label in ("base", "ck16", "ck8"):
        rows = [{"item_id": i, "sample": 0, "line": f"{label} {i}"} for i in reversed(sub["items"])]
        wjsonl(os.path.join(runs, "curve-1", label, "evalsub", "lines.jsonl"), rows)
        wjsonl(os.path.join(runs, "curve-1", "judge-j0", label, "evalsub", "grid.jsonl"),
               [r | {"expected": 2.0} for r in rows])
    return os.path.join(root, "evalsub.json")


class BuildPoints(unittest.TestCase):
    def test_order_counts_and_attributes(self):
        with tempfile.TemporaryDirectory() as root:
            sub = build_tree(root)
            pts, meta = point_sets.build_points(root, sub)
        self.assertEqual(meta["counts"], {"train": 2, "base": 8, "tuned": 8, "checkpoint": 6})
        self.assertEqual([p["set"] for p in pts][:3], ["train", "train", "base"])
        base = [p for p in pts if p["set"] == "base"]
        self.assertEqual([(p["item"], p["sample"]) for p in base], sorted((p["item"], p["sample"]) for p in base))
        ck = [p for p in pts if p["set"] == "checkpoint"]
        self.assertEqual([p["step"] for p in ck], [0, 0, 8, 8, 16, 16])
        self.assertEqual([p["item"] for p in ck[:2]], sorted(p["item"] for p in ck[:2]))
        self.assertEqual({p["model"] for p in ck if p["step"] == 0}, {0})
        self.assertEqual({p["model"] for p in ck if p["step"] > 0}, {2})
        self.assertEqual(pts[0]["feeling"], "stress")
        self.assertEqual((pts[1]["feeling"], pts[1]["strength"]), ("none", "none"))
        self.assertIsNone(pts[0]["judge"])
        self.assertEqual(ck[0]["judge"], 2.0)
        self.assertEqual({p["model"] for p in pts if p["set"] == "tuned"}, {1})

    def test_refuses_lines_not_ready(self):
        with tempfile.TemporaryDirectory() as root:
            sub = build_tree(root, ready=False)
            with self.assertRaisesRegex(ValueError, "lines_ready"):
                point_sets.build_points(root, sub)

    def test_refuses_tuned_run_of_another_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            sub = build_tree(root, lora="/m/checkpoint-104")
            with self.assertRaisesRegex(ValueError, "checkpoint-116"):
                point_sets.build_points(root, sub)

    def test_sources_are_only_the_allowed_ones(self):
        with tempfile.TemporaryDirectory() as root:
            sub = build_tree(root)
            _, meta = point_sets.build_points(root, sub)
        for path in meta["sources_sha256"]:
            self.assertNotIn("dev", os.path.relpath(path, root).split(os.sep))


@unittest.skipUnless(os.path.exists(os.path.join(REAL, "viz", "points.jsonl")), "real manifest not built")
class RealManifest(unittest.TestCase):
    def test_counts_and_no_dev_source(self):
        with open(os.path.join(REAL, "viz", "points-meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual(meta["counts"], {"train": 3885, "base": 3600, "tuned": 3600, "checkpoint": 4800})
        for path in meta["sources_sha256"]:
            self.assertNotRegex(path, r"/dev(/|-)")


if __name__ == "__main__":
    unittest.main()
