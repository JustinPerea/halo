"""choose_checkpoint.py: the rule's formula, fail-loud inputs, and the structural read test (D-05)."""
import builtins
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from fractions import Fraction
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = os.path.dirname(HERE)
sys.path.insert(0, ENTRY)

from eval import choose_checkpoint, report_scores, run_eval  # noqa: E402
from submission import fill  # noqa: E402

RULE = run_eval.read_json(choose_checkpoint.RULE_PATH)
STEPS = RULE["candidates"]
N = 120
BASE_PASS = 60


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def dev_score(value):
    return {"summary": {"all": {"score": value}}}


def build_curve(root, dev, ifeval):
    """dev and ifeval: {step: value}; ifeval[0] is the base."""
    j = os.path.join(root, "judge-j0")
    write(os.path.join(j, "ifeval-base.json"), {"passed": ifeval[0], "n": N})
    for s in STEPS:
        write(os.path.join(j, f"ck{s}", "dev", "score.json"), dev_score(float(dev[s])))
        write(os.path.join(j, f"ifeval-ck{s}.json"), {"passed": ifeval[s], "n": N})


def flat(dev="0.70", drop=0):
    """dev order as decimal strings, IFEval passes as counts out of N; every checkpoint starts with `drop` fewer
    passes than the base."""
    return {s: dev for s in STEPS}, {0: BASE_PASS, **{s: BASE_PASS - drop for s in STEPS}}


class ChooseTest(unittest.TestCase):
    def pick(self, dev, ifeval):
        d = {s: Fraction(str(v)) for s, v in dev.items()}
        drop = {s: Fraction(ifeval[0] - ifeval[s], N) for s in STEPS}
        return choose_checkpoint.choose(RULE, d, drop)

    def test_no_drop_keeps_116(self):
        dev, ife = flat()
        ife[8] = 60
        self.assertEqual(self.pick(dev, ife), 116)
        ife[116] = 70
        self.assertEqual(self.pick(dev, ife), 116)

    def test_earliest_qualifying_candidate_wins(self):
        dev, ife = flat(drop=30)
        for s in (24, 56):
            ife[s] = 48  # drop 12 of 120 <= 15
        self.assertEqual(self.pick(dev, ife), 24)

    def test_dev_order_must_stay_within_the_slack(self):
        dev, ife = flat(drop=30)
        ife[8] = ife[40] = 54
        dev[8] = "0.6799"  # below 0.70 - 0.02
        dev[40] = "0.68"  # exactly the slack: qualifies
        self.assertEqual(self.pick(dev, ife), 40)

    def test_drop_exactly_half_qualifies_and_one_more_pass_lost_does_not(self):
        dev, ife = flat(drop=34)  # base 60, default 26: half of 34 is 17
        ife[8] = 42  # drop 18
        ife[16] = 43  # drop 17, exactly half: with rates rounded to 4 places this would be refused
        self.assertEqual(self.pick(dev, ife), 16)

    def test_no_qualifying_candidate_keeps_116(self):
        dev, ife = flat(drop=30)
        ife[8] = 48
        dev[8] = "0.5"
        self.assertEqual(self.pick(dev, ife), 116)


class MainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.curve = os.path.join(self.tmp.name, "runs", "curve-1")
        self.out = os.path.join(self.tmp.name, "choice.json")
        self.rule = os.path.join(self.tmp.name, "rule.json")
        shutil.copy(choose_checkpoint.RULE_PATH, self.rule)

    def run_main(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = choose_checkpoint.main(["--curve-dir", self.curve, "--rule", self.rule, "--out", self.out])
        self.assertEqual(rc, 0)
        return buf.getvalue()

    def test_missing_file_raises_and_names_it(self):
        dev, ife = flat()
        build_curve(self.curve, dev, ife)
        gone = os.path.join(self.curve, "judge-j0", "ck24", "dev", "score.json")
        os.remove(gone)
        with self.assertRaises(FileNotFoundError) as cm:
            self.run_main()
        self.assertIn("ck24", str(cm.exception))
        build_curve(self.curve, dev, ife)
        os.remove(os.path.join(self.curve, "judge-j0", "ifeval-ck40.json"))
        with self.assertRaises(FileNotFoundError) as cm:
            self.run_main()
        self.assertIn("ifeval-ck40", str(cm.exception))

    def test_record_and_status_clause(self):
        dev, ife = flat(dev="0.7", drop=30)
        ife[16] = 54
        build_curve(self.curve, dev, ife)
        out = self.run_main()
        rec = run_eval.read_json(self.out)
        self.assertEqual(set(rec), {"chosen", "lines_run", "rule_sha256", "files_read", "candidates"})
        self.assertEqual((rec["chosen"], rec["lines_run"]), (16, "eval-2"))
        with open(self.rule, "rb") as f:
            self.assertEqual(rec["rule_sha256"], hashlib.sha256(f.read()).hexdigest())
        self.assertEqual(rec["candidates"]["ck16"], {"D": 0.7, "F": 0.05})
        self.assertEqual(set(rec["candidates"]), {f"ck{s}" for s in STEPS})
        self.assertIn(os.path.join(self.curve, "judge-j0", "ck16", "dev", "score.json"), rec["files_read"])
        clause = report_scores.judge_clause(run_eval.read_json(run_eval.SETTINGS_PATH)["judge"],
                                            run_eval.read_json(fill.SETTINGS_PATH), provisional=False)
        d_lines = [ln for ln in out.splitlines() if " D=" in ln]
        self.assertEqual(len(d_lines), len(STEPS))
        self.assertTrue(all(ln.endswith(clause) for ln in d_lines))

    def test_default_checkpoint_gives_eval_1(self):
        dev, ife = flat()
        build_curve(self.curve, dev, ife)
        self.run_main()
        rec = run_eval.read_json(self.out)
        self.assertEqual((rec["chosen"], rec["lines_run"]), (116, "eval-1"))

    def test_decoys_are_never_opened_and_change_nothing(self):
        dev, ife = flat(dev="0.7", drop=30)
        ife[24] = 54
        build_curve(self.curve, dev, ife)
        self.run_main()
        plain = run_eval.read_json(self.out)
        # eval-subset scores and a reported general-check file whose values would flip the choice
        for s in STEPS:
            write(os.path.join(self.curve, "judge-j0", f"ck{s}", "evalsub", "score.json"),
                  dev_score(0.0 if s == 24 else 1.0))
        for seed_dir in ("eval-base-seed0", "eval-tuned-seed0"):
            write(os.path.join(self.tmp.name, "runs", "eval-1", seed_dir, "general", "report.json"),
                  {"sets": [{"set": "ifeval", "base": 0.0, "adapter": 1.0}]})
        opened = []
        real_open = builtins.open

        def spy(file, *a, **k):
            opened.append(str(file))
            return real_open(file, *a, **k)

        with mock.patch("builtins.open", spy):
            self.run_main()
        self.assertTrue(opened)
        self.assertEqual([p for p in opened if "evalsub" in p or "general" in p], [])
        self.assertEqual(run_eval.read_json(self.out)["chosen"], plain["chosen"])
        self.assertEqual(plain["chosen"], 24)
        self.assertEqual([p for p in plain["files_read"] if "evalsub" in p or "general" in p], [])


if __name__ == "__main__":
    unittest.main()
