"""The avoid file: words no bank, line or dataset row may use (feeling_notes/avoid.py), and the build's check
command. The patterns here are made up; real ones come from a file made outside the entry."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixture_bank import make_bank  # noqa: E402

from datagen import build, filter as filt  # noqa: E402
from datagen.common import FILTER_PATH, read_json  # noqa: E402
from feeling_notes import avoid, load_values  # noqa: E402
from feeling_notes.bank import validate  # noqa: E402

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_PY = os.path.join(ENTRY, "datagen", "run.py")
# The shape check_entry's term patterns take: whole word, any case.
PAT = r"(?-i:(?:(?<![A-Za-z])|(?<=[a-z])(?=[A-Z])))(?i:Brisa)(?-i:(?:(?![A-Za-z])|(?<=[a-z])(?=[A-Z])))"


def write_avoid(folder, pats):
    path = os.path.join(folder, "avoid.json")
    with open(path, "w") as f:
        json.dump({"about": "test", "patterns": pats}, f)
    return path


class AvoidFileTests(unittest.TestCase):
    def test_load_refuses_a_file_without_patterns(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                avoid.load(write_avoid(d, []))
            self.assertEqual(avoid.load(write_avoid(d, [PAT])), [PAT])

    def test_hit_is_whole_word_any_case(self):
        self.assertEqual(avoid.hit("ask brisa now", [PAT]), "brisa")
        self.assertIsNone(avoid.hit("Brisanta came", [PAT]))
        self.assertIsNone(avoid.hit("anything", []))

    def test_validate_refuses_a_bank_that_uses_an_avoided_word(self):
        values = load_values()
        bank = make_bank()
        validate(bank, values)
        values["avoid_patterns"] = [PAT]
        with self.assertRaisesRegex(ValueError, "Brisa"):
            validate(bank, values)

    def test_validate_checks_ids_too(self):
        values = load_values()
        bank = make_bank(tag="south")
        bank["people"][0]["id"] = "brisa_south"  # an id never reaches a note, but the bank file ships
        validate(bank, values)
        values["avoid_patterns"] = [PAT]
        with self.assertRaisesRegex(ValueError, "brisa"):
            validate(bank, values)

    def test_filter_drops_a_line_with_an_avoided_word(self):
        values = dict(load_values(), avoid_patterns=[PAT])
        fs = read_json(FILTER_PATH)
        self.assertIn("avoided_word", filt.plain_problems("Brisa, hand me the rope.", {"noted": []}, fs, values))
        self.assertNotIn("avoided_word", filt.plain_problems("Hand me the rope.", {"noted": []}, fs, values))

    def test_build_refuses_rows_and_banks_with_an_avoided_word(self):
        values = dict(load_values(), avoid_patterns=[PAT])
        rows = [{"messages": [{"role": "user", "content": "talk to Brisa"}]},
                {"messages": [{"role": "user", "content": "plain"}]}]
        probs = build.avoid_problems(rows, [make_bank(tag="south")], values)
        self.assertEqual(len(probs), 2)
        self.assertIn("1 rows", probs[0])
        self.assertEqual(build.avoid_problems(rows, [], load_values()), [])

    def test_a_live_run_needs_an_avoid_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run([sys.executable, "-B", RUN_PY, "--out", d, "--allow-paid", "--ledger",
                                os.path.join(d, "l.md"), "--state", d, "--steps", "build"],
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 2)
            self.assertIn("--avoid-names", p.stderr)


class CheckCmdTests(unittest.TestCase):
    """A mock run, then the build again with a check command: a failing check moves the dataset aside."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.run_dir = os.path.join(cls.tmp.name, "run")
        cls.avoid = write_avoid(cls.tmp.name, [r"(?i:\bzzqxv\b)"])
        cls.proc = subprocess.run([sys.executable, "-B", RUN_PY, "--out", cls.run_dir, "--mock", "--per-cell", "1",
                                   "--pairs", "3", "--items-max-scan", "20000", "--avoid-names", cls.avoid],
                                  capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def build_again(self, check):
        run = os.path.join(self.tmp.name, f"again-{abs(hash(check))}")
        shutil.copytree(self.run_dir, run)
        shutil.rmtree(os.path.join(run, "dataset"))
        p = subprocess.run([sys.executable, "-B", RUN_PY, "--out", run, "--mock", "--steps", "build",
                            "--avoid-names", self.avoid, "--check-cmd", check], capture_output=True, text=True)
        return run, p

    def test_mock_run_with_an_avoid_file(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr[-2000:])
        self.assertIn("avoid file: 1 patterns", self.proc.stderr)

    def test_a_failing_check_refuses_the_dataset(self):
        run, p = self.build_again(f"{sys.executable} -c \"import sys; sys.exit(1)\" {{run}}")
        self.assertEqual(p.returncode, 1, p.stderr[-1500:])
        self.assertFalse(os.path.exists(os.path.join(run, "dataset")))
        self.assertTrue([n for n in os.listdir(run) if n.startswith("dataset.refused-")])
        self.assertEqual(json.load(open(os.path.join(run, "build_refused.json")))["check_exit"], 1)

    def test_a_passing_check_keeps_the_dataset(self):
        run, p = self.build_again(f"{sys.executable} -c \"import sys; sys.exit(0)\" {{run}}")
        self.assertEqual(p.returncode, 0, p.stderr[-1500:])
        self.assertTrue(os.path.exists(os.path.join(run, "dataset", "data", "train.jsonl")))
        self.assertIn("--check-cmd passed", p.stderr)


if __name__ == "__main__":
    unittest.main()
