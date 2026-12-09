"""viz/export_points.py: binary layout, codes, sha256 in the schema, the train-text flag and the refusals."""
import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from viz import export_points as ex  # noqa: E402

STATUS = "[judge test-judge at abc; status for the test]"


def points():
    return [
        {"set": "train", "feeling": "pride", "strength": "mild", "model": None, "step": None, "judge": None,
         "item": 0, "sample": None, "text": "train line"},
        {"set": "base", "feeling": "sadness", "strength": "strong", "model": 0, "step": None, "judge": 4.0,
         "item": "eval-1-high", "sample": 0, "text": "base line"},
        {"set": "checkpoint", "feeling": "none", "strength": "none", "model": 2, "step": 8, "judge": 2.0,
         "item": "eval-1-high", "sample": 0, "text": "ck line"},
    ]


def coords_for(pts):
    return struct.pack(f"<{3 * len(pts)}f", *[float(i) for i in range(3 * len(pts))])


def meta_for(coords):
    return {"projection": {"version": "v1", "params": {"n_components": 3},
                           "coords_sha256": hashlib.sha256(coords).hexdigest()},
            "embedder": {"model": "m", "revision": "r"}, "choice": {"chosen": 116}, "judge_status": STATUS}


class Export(unittest.TestCase):
    def build(self, **kw):
        d = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(d))
        pts = points()
        c = coords_for(pts)
        return d, ex.build_export(pts, c, meta_for(c), d, **kw)

    def test_positions_and_codes_read_back(self):
        d, _ = self.build()
        raw = open(os.path.join(d, "positions.f32"), "rb").read()
        self.assertEqual(len(raw), 36)
        self.assertEqual(struct.unpack("<9f", raw), tuple(float(i) for i in range(9)))
        self.assertEqual(list(open(os.path.join(d, "attr_set.u8"), "rb").read()), [0, 1, 3])
        self.assertEqual(list(open(os.path.join(d, "attr_feeling.u8"), "rb").read()), [6, 1, 7])
        self.assertEqual(list(open(os.path.join(d, "attr_step.u8"), "rb").read()), [255, 255, 0])
        self.assertEqual(list(open(os.path.join(d, "attr_model.u8"), "rb").read()), [255, 0, 2])
        self.assertEqual(struct.unpack("<3H", open(os.path.join(d, "attr_item.u16"), "rb").read()), (0, 0, 0))

    def test_judge_byte(self):
        self.assertEqual([ex.judge_byte(v) for v in (None, 0.0, 2.0, 4.0)], [255, 0, 127, 254])
        d, _ = self.build()
        self.assertEqual(list(open(os.path.join(d, "attr_judge.u8"), "rb").read()), [255, 254, 127])

    def test_schema_matches_files(self):
        d, schema = self.build()
        self.assertEqual(schema["N"], 3)
        self.assertEqual(set(schema["files"]) | {"schema.json"}, set(os.listdir(d)))
        for name, rec in schema["files"].items():
            data = open(os.path.join(d, name), "rb").read()
            self.assertEqual(rec["bytes"], len(data))
            self.assertEqual(rec["sha256"], hashlib.sha256(data).hexdigest())
        for name in ("positions.f32", "attr_set.u8", "attr_item.u16"):
            self.assertEqual(schema["files"][name]["shape"][0], 3)
        self.assertEqual(schema["judge"]["status"], STATUS)
        self.assertEqual(json.load(open(os.path.join(d, "schema.json"))), schema)

    def test_drop_train_text_changes_no_other_file(self):
        d1, s1 = self.build()
        d2, s2 = self.build(drop_train_text=True)
        self.assertIn(ex.TRAIN_TEXT, s1["files"])
        self.assertNotIn(ex.TRAIN_TEXT, s2["files"])
        self.assertNotIn(ex.TRAIN_TEXT, os.listdir(d2))
        for name in s2["files"]:
            self.assertEqual(s1["files"][name]["sha256"], s2["files"][name]["sha256"])

    def test_refuses_coords_with_other_sha(self):
        pts = points()
        c = coords_for(pts)
        m = meta_for(c)
        m["projection"]["coords_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            ex.build_export(pts, c, m, tempfile.mkdtemp())

    def test_refuses_count_mismatch(self):
        pts = points()
        c = coords_for(pts[:2])
        with self.assertRaises(ValueError):
            ex.build_export(pts, c, meta_for(c), tempfile.mkdtemp())


if __name__ == "__main__":
    unittest.main()
