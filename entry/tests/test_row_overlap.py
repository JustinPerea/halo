"""tools/row_overlap.py on a fixture bank: exact, normalised and near matches between training rows and the eval
and fresh items, and the exit code."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fixture_bank import ENTRY, make_bank  # noqa: E402

sys.path.insert(0, os.path.join(ENTRY, "tools"))
import row_overlap  # noqa: E402

SCRIPT = os.path.join(ENTRY, "tools", "row_overlap.py")
COUNTS = {"eval": 3, "fresh": 3}


def row(user):
    return {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": user},
                         {"role": "assistant", "content": "a"}]}


class RowOverlapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.bank = os.path.join(cls.tmp.name, "bank.json")
        with open(cls.bank, "w", encoding="utf-8") as f:
            json.dump(make_bank("north", "heldout"), f)
        cls.settings = os.path.join(cls.tmp.name, "settings.json")
        with open(cls.settings, "w", encoding="utf-8") as f:
            json.dump({"pairs": COUNTS}, f)
        cls.items = row_overlap.build_items(cls.bank, cls.settings)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def target(self, ns="eval"):
        return next(it for it in self.items if it["namespace"] == ns)["messages"][1]["content"]

    def unrelated(self):
        return "zzz qqq xxx " * 40

    def measure(self, users):
        return row_overlap.measure(self.items, [row(u) for u in users])

    def test_the_fixture_items_are_two_per_pair_per_namespace(self):
        r = self.measure([self.unrelated()])
        self.assertEqual((r["eval"]["items"], r["fresh"]["items"]), (6, 6))

    def test_exact_row(self):
        r = self.measure([self.target(), self.unrelated()])
        self.assertEqual((r["eval"]["exact"], r["eval"]["exact_normalised"]), (1, 0))
        self.assertEqual(r["fresh"]["exact"], 0)

    def test_case_and_whitespace_difference_is_exact_normalised(self):
        text = self.target().upper().replace("\n", "  \n ")
        r = self.measure([text])
        self.assertEqual((r["eval"]["exact"], r["eval"]["exact_normalised"]), (0, 1))

    def test_mostly_shared_four_grams_is_near_not_exact(self):
        words = self.target().split(" ")
        text = " ".join(words[:-1] + ["different", "ending"]) + " extra words here"
        r = self.measure([text])
        self.assertEqual((r["eval"]["exact"], r["eval"]["exact_normalised"]), (0, 0))
        self.assertGreaterEqual(r["eval"]["near"], 1)
        self.assertGreaterEqual(r["eval"]["max_jaccard"], row_overlap.NEAR)

    def test_unrelated_row_matches_nothing(self):
        r = self.measure([self.unrelated()])
        for ns in ("eval", "fresh"):
            self.assertEqual((r[ns]["exact"], r[ns]["exact_normalised"], r[ns]["near"]), (0, 0, 0))
            self.assertEqual(r[ns]["max_jaccard"], 0.0)
            self.assertEqual(r[ns]["near_threshold"], row_overlap.NEAR)

    def test_row_counts(self):
        r = self.measure([self.unrelated(), self.unrelated(), "other " * 30])
        self.assertEqual((r["train_rows"], r["distinct_user_texts"]), (3, 2))

    def test_a_row_without_a_user_message_is_refused(self):
        with self.assertRaises(ValueError):
            row_overlap.measure(self.items, [{"messages": [{"role": "assistant", "content": "a"}]}])

    def run_cli(self, users):
        train = os.path.join(self.tmp.name, "train.jsonl")
        with open(train, "w", encoding="utf-8") as f:
            for u in users:
                f.write(json.dumps(row(u)) + "\n")
        out = os.path.join(self.tmp.name, "out.json")
        p = subprocess.run([sys.executable, "-B", SCRIPT, "--train", train, "--bank", self.bank,
                            "--settings", self.settings, "--json", out], capture_output=True, text=True)
        return p, out

    def test_exit_code_is_zero_without_overlap_and_the_json_is_written(self):
        p, out = self.run_cli([self.unrelated()])
        self.assertEqual(p.returncode, 0, p.stderr[-1500:])
        j = json.load(open(out))
        self.assertEqual(j["train_rows"], 1)
        self.assertEqual(j["eval"]["items"], 6)

    def test_exit_code_is_nonzero_on_a_leak(self):
        p, out = self.run_cli([self.target("fresh"), self.unrelated()])
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(json.load(open(out))["fresh"]["exact"], 1)


if __name__ == "__main__":
    unittest.main()
