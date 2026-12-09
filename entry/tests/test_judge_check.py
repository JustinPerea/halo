"""eval/judge_check.json is the one home of the judge's validation status: the loader, the sentences built from
it, and the guarantee that every reader's wording equals what it was when the status lived in settings.json."""
import ast
import json
import os
import sys
import tempfile
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cards import fill_cards  # noqa: E402
from eval import judge_check, report_scores, run_eval  # noqa: E402
from submission import fill  # noqa: E402
from viz import export_points  # noqa: E402
import fixture_judge as fj  # noqa: E402

JUDGE = run_eval.read_json(run_eval.SETTINGS_PATH)["judge"]
NAMED = f"{JUDGE['model']} at {JUDGE['revision'][:12]}"  # the judge as eval_settings.json names it
# What each reader wrote with the status in settings.json (captured at the head before it moved).
NOTE = "judge not validated: against the team lead's labels the judge scored 48 of 63 (0.762) on decided pairs, a tie counting half, under the pass mark of 0.8; under 0.8 by writer: teacher lines 38 of 49 (0.776), base model lines 10 of 14 (0.714)"
CLAUSE = "[judge " + NAMED + "; judge not validated: against the team lead's labels the judge scored 48 of 63 (0.762) on decided pairs, a tie counting half, under the pass mark of 0.8; under 0.8 by writer: teacher lines 38 of 49 (0.776), base model lines 10 of 14 (0.714)]"
PROVISIONAL = "[judge " + NAMED + "; judge not validated: against the team lead's labels the judge scored 48 of 63 (0.762) on decided pairs, a tie counting half, under the pass mark of 0.8; under 0.8 by writer: teacher lines 38 of 49 (0.776), base model lines 10 of 14 (0.714); provisional until the final judge is named]"
LEAD = "Eval seed 0; the manifest's result gives every seed. Judge not validated: against the team lead's labels the judge scored 48 of 63 (0.762) on decided pairs, a tie counting half, under the pass mark of 0.8; under 0.8 by writer: teacher lines 38 of 49 (0.776), base model lines 10 of 14 (0.714)."
LIMITATION = ("The eval's judge is not validated: against the team lead's labels it scored 48 of 63 (0.762), under the "
              "pass mark of 0.8, and under it for both writers.")


class PinnedWording(unittest.TestCase):
    def test_every_reader_writes_what_it_wrote_before(self):
        check = fj.FAIL_CHECK
        self.assertEqual(judge_check.judge_note(check), NOTE)
        self.assertEqual(report_scores.judge_clause(JUDGE, check, False), CLAUSE)
        self.assertEqual(report_scores.judge_clause(JUDGE, check, True), PROVISIONAL)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(export_points.run_time_judge_status(fj.write_check(tmp, check)), CLAUSE)
        self.assertEqual(fill_cards.eval_lead({"settings": {"generation": {"seed": 0}}}, check), LEAD)

    def test_the_generated_limitation_is_the_sentence_settings_held(self):
        self.assertEqual(judge_check.judge_limitation(fj.FAIL_CHECK), LIMITATION)

    def test_a_passing_judge_is_stated_with_its_agreed_share(self):
        text = judge_check.judge_limitation(fj.passing())
        self.assertIn("passed its check", text)
        self.assertIn("55 of 63", text)
        self.assertNotIn("not validated", text)
        self.assertEqual(judge_check.judge_aside(fj.passing()), "")
        self.assertEqual(judge_check.judge_aside(fj.FAIL_CHECK), ", which is not validated")


class Loader(unittest.TestCase):
    def test_a_missing_key_raises_naming_it(self):
        for key in judge_check.KEYS:
            check = {k: v for k, v in judge_check.read_judge_check().items() if k != key}
            with self.assertRaises(judge_check.JudgeCheckError) as cm:
                judge_check.validate_judge_check(check)
            self.assertIn(key, str(cm.exception))

    def test_an_unknown_verdict_raises(self):
        with self.assertRaises(judge_check.JudgeCheckError):
            judge_check.validate_judge_check(dict(judge_check.read_judge_check(), verdict="MAYBE"))

    def test_settings_json_holds_no_judge_check(self):
        with open(fill.SETTINGS_PATH, encoding="utf-8") as f:
            self.assertNotIn("judge_check", json.load(f))

    def test_a_stale_settings_block_makes_the_manifest_values_raise(self):
        with open(fill.SETTINGS_PATH, encoding="utf-8") as f:
            settings = json.load(f)
        settings["judge_check"] = fj.FAIL_CHECK
        with self.assertRaises(fill.FillError):
            fill.manifest_values(settings, fj.FAIL_CHECK, None, {})


class Structure(unittest.TestCase):
    def parse(self, path):
        with open(path, encoding="utf-8") as f:
            return ast.parse(f.read())

    def test_the_loader_module_imports_nothing_from_the_entry(self):
        names = set()
        for n in ast.walk(self.parse(judge_check.__file__)):
            if isinstance(n, ast.ImportFrom):
                names.add(n.module.split(".")[0])
            elif isinstance(n, ast.Import):
                names.update(a.name.split(".")[0] for a in n.names)
        self.assertEqual(names, {"__future__", "json", "os"})

    def test_the_readers_import_at_the_top_of_the_module(self):
        for rel in ("submission/fill.py", "cards/fill_cards.py", "eval/report_scores.py"):
            for fn in ast.walk(self.parse(os.path.join(ENTRY, rel))):
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for n in ast.walk(fn):
                        if isinstance(n, ast.ImportFrom):
                            self.assertNotIn((n.module or "").split(".")[0], ("cards", "eval", "submission"), rel)
                        elif isinstance(n, ast.Import):
                            self.assertFalse(any(a.name.split(".")[0] in ("fill_cards", "fill", "report_scores")
                                                 for a in n.names), rel)


if __name__ == "__main__":
    unittest.main()
