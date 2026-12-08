"""eval/go_no_go.py: the verdict from a base score.json and the threshold in go_no_go.json."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ENTRY, "eval", "go_no_go.py")
CRITERION = os.path.join(ENTRY, "eval", "go_no_go.json")


def score_json(score=0.5, pairs=300, samples=3, lines=None, share=0.1):
    return {"settings": {"generation": {"samples_per_item": samples}},
            "summary": {"all": {"score": score, "pairs": pairs},
                        "lines": {"judged": 4, "empty": 1},
                        "full_name_openers": {"lines": 4, "opens_with_full_name": 1, "share": share}}}


class GoNoGoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def run_script(self, score, lines=None, criterion=None):
        sp = os.path.join(self.tmp.name, "score.json")
        lp = os.path.join(self.tmp.name, "lines.jsonl")
        with open(sp, "w") as f:
            json.dump(score, f)
        rows = lines if lines is not None else [{"line": "a"}, {"line": "b\nc"}, {"line": ""}, {"line": None}]
        with open(lp, "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        cmd = [sys.executable, "-B", SCRIPT, "--score", sp, "--lines", lp]
        if criterion:
            cmd += ["--criterion", criterion]
        p = subprocess.run(cmd, capture_output=True, text=True)
        return p.returncode, p.stdout, p.stderr

    def test_below_the_threshold_is_go(self):
        rc, out, _ = self.run_script(score_json(0.6999))
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["verdict"], "go")

    def test_at_the_threshold_is_no_go(self):
        rc, out, _ = self.run_script(score_json(0.70))
        self.assertEqual(rc, 3)
        self.assertEqual(json.loads(out)["verdict"], "no-go")

    def test_wrong_pair_count_is_malformed(self):
        rc, out, err = self.run_script(score_json(0.5, pairs=299))
        self.assertEqual(rc, 2)
        self.assertIn("pairs", err)

    def test_wrong_samples_per_item_is_malformed(self):
        rc, _, err = self.run_script(score_json(0.5, samples=1))
        self.assertEqual(rc, 2)
        self.assertIn("samples_per_item", err)

    def test_missing_score_is_malformed(self):
        s = score_json()
        del s["summary"]["all"]["score"]
        rc, _, err = self.run_script(s)
        self.assertEqual(rc, 2)
        self.assertIn("summary.all.score", err)

    def test_reports_shares_without_gating(self):
        rc, out, _ = self.run_script(score_json(0.5, share=0.25))
        info = json.loads(out)
        self.assertEqual(rc, 0)
        self.assertEqual(info["score"], 0.5)
        self.assertEqual(info["empty_share"], 0.5)
        self.assertEqual(info["multi_line_share"], 0.25)
        self.assertEqual(info["full_name_opener_share"], 0.25)

    def test_threshold_comes_only_from_the_criterion_file(self):
        crit = os.path.join(self.tmp.name, "c.json")
        with open(CRITERION) as f:
            c = json.load(f)
        c["go_below"] = 0.40
        with open(crit, "w") as f:
            json.dump(c, f)
        rc, out, _ = self.run_script(score_json(0.5), criterion=crit)
        self.assertEqual(rc, 3)
        self.assertEqual(json.loads(out)["go_below"], 0.40)

    def test_criterion_on_record(self):
        with open(CRITERION) as f:
            c = json.load(f)
        self.assertEqual((c["measure"], c["go_below"], c["pairs"], c["samples_per_item"]),
                         ("summary.all.score", 0.70, 300, 3))


if __name__ == "__main__":
    unittest.main()
