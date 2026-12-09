"""eval/report_scores.py: order figures with the judge status beside each, general deltas with their interval,
and the refusals. Fixture runs carry a made-up judge id, never the real one."""
import copy
import json
import os
import sys
import tempfile
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)

from eval import report_scores, run_eval  # noqa: E402
from submission import fill  # noqa: E402

JUDGE = {"model": "fake-org/fake-judge", "revision": "c" * 40}
PAIRS = "p" * 64
SCORES = {("base", 0): (0.50, 0.40, 0.60), ("base", 1): (0.52, 0.42, 0.62),
          ("tuned", 0): (0.70, 0.60, 0.80), ("tuned", 1): (0.72, 0.64, 0.80)}


def block(value):
    return {"pairs": 4, "comparisons": 8, "high": 4, "tie": 2, "low": 2, "score": value,
            "interval_95": [round(value - 0.1, 4), round(value + 0.1, 4)]}


def score_json(role, seed, judge=JUDGE, pairs=PAIRS, tweak=None):
    st = copy.deepcopy(run_eval.read_json(run_eval.SETTINGS_PATH))
    st["judge"].update(judge)
    st["generation"]["seed"] = seed
    if tweak:
        tweak(st)
    allv, ev, fr = SCORES[(role, seed)]
    return {"label": role, "role": role, "settings": st, "pairs_sha256": pairs,
            "summary": {"all": block(allv), "eval": block(ev), "fresh": block(fr)}}


def general(drop):
    sets = [{"set": "gsm8k", "n": 100, "floor": 0.0, "base": 0.80, "adapter": 0.78, "delta": -0.02,
             "delta_ci95": [-0.05, 0.01], "clear_drop": False},
            {"set": "ifeval", "n": 100, "floor": 0.0, "base": 0.70, "adapter": 0.60, "delta": -0.10,
             "delta_ci95": [-0.15, -0.05] if drop else [-0.15, 0.02], "clear_drop": drop}]
    return {"sets": sets}


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def run_dir(self, role, seed, with_general=False, drop=True, **kw):
        d = os.path.join(self.tmp.name, f"eval-{role}-seed{seed}")
        os.makedirs(d)
        run_eval.write_json(os.path.join(d, "score.json"), score_json(role, seed, **kw))
        if with_general:
            os.makedirs(os.path.join(d, "general"))
            run_eval.write_json(os.path.join(d, "general", "report.json"), general(drop))
        return d

    def all_runs(self, **kw):
        return [self.run_dir(r, s, with_general=(r == "tuned" and s == 0), **kw)
                for r in ("base", "tuned") for s in (0, 1)]

    def report(self, runs, provisional=False, settings=None):
        return report_scores.report(runs, settings or fill.SETTINGS_PATH, provisional)

    def order_lines(self, text):
        return [ln for ln in text.splitlines() if ln.startswith("order")]


class ReportTests(Case):
    def test_every_order_figure_line_carries_the_judge_status(self):
        text = self.report(self.all_runs(), provisional=True)
        lines = self.order_lines(text)
        self.assertGreaterEqual(len(lines), 4 * 3 + 2 * 3 + 2 * 3)  # per seed, per mean, per difference
        note = fill.judge_note(run_eval.read_json(fill.SETTINGS_PATH))
        self.assertTrue(note)
        for ln in lines:
            self.assertIn("fake-org/fake-judge", ln)
            self.assertIn("c" * 12, ln)
            self.assertIn(note, ln)
            self.assertIn("provisional", ln)
        for ln in text.splitlines():
            if not ln.startswith("general"):
                self.assertTrue(ln.startswith("order"), ln)

    def test_without_provisional_the_word_is_absent(self):
        self.assertNotIn("provisional", self.report(self.all_runs()))

    def test_a_passing_judge_is_still_named_and_says_validated(self):
        st = run_eval.read_json(fill.SETTINGS_PATH)
        st["judge_check"] = dict(st["judge_check"], verdict="PASS", agreed=55, decided=63)
        path = os.path.join(self.tmp.name, "settings-pass.json")
        run_eval.write_json(path, st)
        text = self.report(self.all_runs(), settings=path)
        for ln in self.order_lines(text):
            self.assertIn("fake-org/fake-judge", ln)
            self.assertIn("validated", ln)
            self.assertNotIn("judge not validated", ln)
            self.assertIn("55 of 63", ln)
            self.assertIn("0.8", ln)

    def test_scores_intervals_means_and_differences(self):
        text = self.report(self.all_runs())
        self.assertIn("order base eval seed 0: 0.4 (95% interval [0.3, 0.5])", text)
        self.assertIn("order mean of 2 seeds base all: 0.51", text)
        self.assertIn("order mean of 2 seeds tuned minus base all: 0.2", text)
        self.assertIn("order tuned minus base fresh seed 1: 0.18", text)

    def test_general_deltas_print_with_interval_and_a_drop_is_named(self):
        text = self.report(self.all_runs())
        gen = [ln for ln in text.splitlines() if ln.startswith("general")]
        gsm = next(ln for ln in gen if "gsm8k" in ln)
        self.assertIn("base 0.8", gsm)
        self.assertIn("adapter 0.78", gsm)
        self.assertIn("delta -0.02", gsm)
        self.assertIn("[-0.05, 0.01]", gsm)
        self.assertNotIn("DROP", gsm)
        ife = next(ln for ln in gen if "ifeval" in ln)
        self.assertIn("DROP", ife)
        self.assertIn("[-0.15, -0.05]", ife)

    def test_no_drop_when_the_interval_reaches_zero(self):
        runs = [self.run_dir("base", 0), self.run_dir("tuned", 0, with_general=True, drop=False)]
        self.assertNotIn("DROP", self.report(runs))


class RefusalTests(Case):
    def test_mixed_judges_are_refused(self):
        runs = [self.run_dir("base", 0), self.run_dir("tuned", 0, judge={"model": "fake-org/other", "revision": "d" * 40})]
        with self.assertRaises(ValueError) as cm:
            self.report(runs)
        self.assertIn("judge", str(cm.exception))

    def test_mixed_settings_are_refused(self):
        def tweak(st):
            st["order"]["tie_width"] = 0.5
        runs = [self.run_dir("base", 0), self.run_dir("tuned", 0, tweak=tweak)]
        with self.assertRaises(ValueError) as cm:
            self.report(runs)
        self.assertIn("settings", str(cm.exception))

    def test_a_pair_of_one_seed_on_other_pairs_is_refused(self):
        runs = [self.run_dir("base", 0), self.run_dir("tuned", 0, pairs="q" * 64)]
        with self.assertRaises(ValueError) as cm:
            self.report(runs)
        self.assertIn("pairs_sha256", str(cm.exception))

    def test_the_seed_alone_does_not_count_as_other_settings(self):
        self.report(self.all_runs())


if __name__ == "__main__":
    unittest.main()
