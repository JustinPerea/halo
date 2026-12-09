"""viz/scan_export.py: a clean export scans to zero findings; each excluded kind is caught."""
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from viz import export_points as ex  # noqa: E402
from viz import scan_export as sc  # noqa: E402

STATUS = "[judge j at abc; judge not validated: against the team lead's labels it agreed on 1 of 2]"


def pt(set_, text, item, step=None):
    return {"set": set_, "feeling": "pride", "strength": "mild", "model": None if set_ == "train" else 0,
            "step": step, "judge": None if set_ == "train" else 1.5, "item": item, "sample": 0, "text": text}


POINTS = [pt("train", "a train line", 0), pt("base", "a base line", "eval-1-high"),
          pt("tuned", "a tuned line", "eval-1-high"), pt("checkpoint", "a step line", "eval-1-high", 0)]


def write_lines(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps({"line": line}) + "\n")


class Scan(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)
        self.export = os.path.join(self.d, "export")
        c = struct.pack("<12f", *range(12))
        meta = {"projection": {"version": "v1", "params": {"n_components": 3}, "coords_sha256": hashlib.sha256(c).hexdigest()},
                "embedder": {"model": "m", "revision": "r"}, "choice": {"chosen": 116}, "judge_status": STATUS}
        ex.build_export(POINTS, c, meta, self.export)
        train = os.path.join(self.d, "halo_train.jsonl")
        with open(train, "w") as f:
            f.write(json.dumps({"messages": [{"role": "user", "content": "u"},
                                             {"role": "assistant", "content": "a train line"}]}) + "\n")
        base, tuned, ck = (os.path.join(self.d, n, "lines.jsonl") for n in ("base", "tuned", "ck"))
        write_lines(base, ["a base line"])
        write_lines(tuned, ["a tuned line"])
        write_lines(ck, ["a step line"])
        self.sources = {"train": train, "eval": [base, tuned], "checkpoints": [ck]}
        self.dev = os.path.join(self.d, "dev", "lines.jsonl")
        write_lines(self.dev, ["some dev line"])

    def run_scan(self, status=STATUS, allow=None):
        return sc.scan(self.export, self.sources, [self.dev], status, allow)

    def rewrite(self, name, fn):
        p = os.path.join(self.export, name)
        with open(p) as f:
            doc = json.load(f)
        fn(doc)
        with open(p, "w") as f:
            json.dump(doc, f)

    def relist(self, name):
        """Keep schema.json consistent with a changed file, so only the intended finding is left."""
        with open(os.path.join(self.export, name), "rb") as f:
            data = f.read()

        def fix(s):
            s["files"][name]["sha256"] = hashlib.sha256(data).hexdigest()
            s["files"][name]["bytes"] = len(data)
        self.rewrite("schema.json", fix)

    def assertFinding(self, needle):
        findings, _ = self.run_scan()
        self.assertTrue(any(needle in f for f in findings), (needle, findings))

    def test_clean_export_with_real_style_judge_clause_has_no_findings(self):
        self.assertEqual(self.run_scan(), ([], []))

    def test_wrong_judge_status_is_caught(self):
        findings, _ = self.run_scan(status="[something else]")
        self.assertIn("schema.json: judge.status is not the run-time judge clause", findings)

    def test_extra_file(self):
        open(os.path.join(self.export, "answers.json"), "w").write("{}")
        self.assertFinding("answers.json")

    def test_sha_mismatch(self):
        open(os.path.join(self.export, "attr_set.u8"), "ab").write(b"\0")
        self.assertFinding("attr_set.u8: sha256 or size differs")

    def test_unknown_schema_key_named_like_an_excluded_field(self):
        self.rewrite("schema.json", lambda s: s.update(white_circle_verdict=1))
        self.assertFinding("excluded-field pattern")
        self.assertFinding("unknown key 'white_circle_verdict'")

    def test_unknown_key_in_text_and_ids_files(self):
        self.rewrite("text_eval.json", lambda s: s.update(wrong_feeling=[]))
        self.relist("text_eval.json")
        self.assertFinding("text_eval.json: unknown key 'wrong_feeling'")
        self.rewrite("ids.json", lambda s: s.update(extra=[]))
        self.relist("ids.json")
        self.assertFinding("ids.json: unknown key 'extra'")

    def test_text_not_from_a_source(self):
        self.rewrite("text_eval.json", lambda s: s["lines"].append("a rejected candidate line"))
        self.relist("text_eval.json")
        self.assertFinding("not byte-equal to any source line")

    def test_dev_id(self):
        self.rewrite("ids.json", lambda s: s["items"].append("dev-2000008-low"))
        self.relist("ids.json")
        self.assertFinding("dev id 'dev-2000008-low'")

    def test_dev_line_collision_after_normalisation_and_reviewed_allow(self):
        write_lines(self.dev, ["A  Base\nLINE"])
        findings, reviewed = self.run_scan()
        self.assertTrue(any("equals a dev-1 line" in f for f in findings))
        allow = os.path.join(self.d, "allow.json")
        json.dump([{"line": "a base line", "sources": ["x", "y"], "reason": "short generic line"}], open(allow, "w"))
        self.assertEqual(self.run_scan(allow=allow)[0], [])
        self.assertEqual(len(self.run_scan(allow=allow)[1]), 1)

    def test_excluded_names_in_a_key_or_file_name(self):
        for name in ("audit.jsonl", "wc_rows.json", "filter_verdicts.json"):
            self.assertTrue(sc.EXCLUDED_NAME.search(name), name)
        self.assertFalse(sc.EXCLUDED_NAME.search("pair_id"))
        open(os.path.join(self.export, "wc_rows.json"), "w").write("{}")
        self.assertFinding("excluded-field pattern")

    def test_string_values_are_not_matched_by_the_name_pattern(self):
        line = "the verdict was a label, said the filter"
        write_lines(self.sources["eval"][0], [line])
        self.rewrite("text_eval.json", lambda s: s["lines"].__setitem__(0, line))
        self.relist("text_eval.json")
        self.assertEqual(self.run_scan()[0], [])


if __name__ == "__main__":
    unittest.main()
