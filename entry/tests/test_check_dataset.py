"""train/check_dataset.py: rows checked as Halo's SFT reads them, and the steps one epoch gives (no network)."""
import os
import sys
import unittest

import yaml

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENTRY, "train"))
import check_dataset as cd  # noqa: E402

with open(cd.CONFIG, encoding="utf-8") as f:
    CFG = yaml.safe_load(f)


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(CFG["model_name_or_path"], revision=CFG["model_revision"],
                                         local_files_only=True)


def row(user="What they feel\nmild irritation\n\nSay one line.", reply="Not again, Tam."):
    return {"messages": [{"role": "system", "content": "Speak as the person."},
                         {"role": "user", "content": user}, {"role": "assistant", "content": reply}]}


class RowShapeTests(unittest.TestCase):
    def test_roles_and_empty_messages(self):
        self.assertIsNone(cd.row_problem(row(), "messages"))
        self.assertIn("roles", cd.row_problem({"messages": row()["messages"][1:]}, "messages"))
        self.assertEqual(cd.row_problem(row(reply="  "), "messages"), "an empty message")
        self.assertIn("no 'messages'", cd.row_problem({}, "messages"))


class TokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.tok = tokenizer()
        except Exception as exc:  # the base model's tokenizer is not in the local cache
            raise unittest.SkipTest(f"tokenizer not cached: {exc}")

    def test_good_rows_pass_and_steps_are_counted(self):
        rep = cd.check([row()] * 40, CFG, self.tok)
        self.assertEqual((rep["kept"], rep["refused"]), (40, {}))
        self.assertGreater(rep["completion_tokens"]["median"], 0)
        self.assertEqual(rep["steps_per_epoch_at_least"], 1)
        self.assertFalse(rep["warmup_shorter_than_an_epoch"])
        self.assertEqual(rep["warmup_at_5_percent"], 1)

    def test_long_rows_and_a_template_that_never_matches_are_refused(self):
        rep = cd.check([row(user="word " * 50)], dict(CFG, max_length=40), self.tok)
        self.assertEqual(list(rep["refused"]), [next(iter(rep["refused"]))])
        self.assertIn("over max_length", next(iter(rep["refused"])))
        rep = cd.check([row()], dict(CFG, assistant_message_template="<|assistant|>"), self.tok)
        self.assertIn("occurs 0 times", next(iter(rep["refused"])))


if __name__ == "__main__":
    unittest.main()
