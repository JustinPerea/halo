"""eval/line_checks.py: the plain checks' rates over a run folder, and the sample's per-line flags."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import line_checks  # noqa: E402

NOTE = "Feel\nmild sense of joy aimed at Bo Day\n\nTell Ann Lee something."
ITEM = {"item_id": "i1", "listener": "Ann Lee", "noted": [["happiness", "mild"]], "pair_word": "mild",
        "pair_feeling": "happiness", "messages": [{"role": "system", "content": ""}, {"role": "user", "content": NOTE}]}
LINES = [
    {"item_id": "i1", "line": "The bread came out well today."},
    {"item_id": "i1", "line": "Wait — the oven. It's still on; check it."},
    {"item_id": "i1", "line": "Bo, look at this. I'm so joyful."},
    {"item_id": "i1", "line": ""},
]


def write_run(d: str) -> None:
    with open(os.path.join(d, "items.jsonl"), "w") as f:
        f.write(json.dumps(ITEM) + "\n")
    with open(os.path.join(d, "lines.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in LINES)


class LineChecksTests(unittest.TestCase):
    def test_rates(self):
        nouns = {"happiness": ["happiness", "happy"]}
        with tempfile.TemporaryDirectory() as d:
            write_run(d)
            r = line_checks.rates(d, nouns)
        self.assertEqual((r["lines"], r["empty"]), (4, 1))
        self.assertEqual(r["dash"]["n"], 1)
        self.assertEqual(r["semicolon"]["n"], 1)
        self.assertEqual(r["names_a_stated_feeling"]["n"], 1)   # "joyful": the note's own word, joy
        self.assertEqual(r["addresses_someone_else"]["n"], 1)   # "Bo," in a line to Ann Lee
        self.assertEqual(r["two_or_more_sentences"]["n"], 2)

    def test_sample_names_the_checks_a_line_fails(self):
        with tempfile.TemporaryDirectory() as d:
            write_run(d)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = line_checks.main([d, "--sample-from", d, "--n", "3", "--json", os.path.join(d, "out.json")])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(os.path.join(d, "out.json")))
        out = buf.getvalue()
        self.assertIn("The bread came out well today.\n", out)       # passes every check: no brackets
        self.assertIn("[dash, semicolon, two_or_more_sentences]", out)
        self.assertIn("[addresses_someone_else, names_a_stated_feeling, two_or_more_sentences]", out)

    def test_proverbs(self):
        f = line_checks.proverb_flags
        self.assertEqual(f("Well, Lucas, as they say, a stitch in time saves nine."),
                         {"stock_proverb": True, "proverb_or_saying": True, "opens_with_proverb_or_saying": True})
        self.assertEqual(f("The pump ran all night. The early bird catches the worm."),
                         {"stock_proverb": True, "proverb_or_saying": True, "opens_with_proverb_or_saying": False})
        # an invented saying counts only through its frame
        self.assertEqual(f("Hazel, the old saying goes, a name that sticks is a good name."),
                         {"stock_proverb": False, "proverb_or_saying": True, "opens_with_proverb_or_saying": True})
        self.assertEqual(f("Bemma keeps saying the traffic is to blame."),
                         {"stock_proverb": False, "proverb_or_saying": False, "opens_with_proverb_or_saying": False})
        self.assertFalse(f("We need a stitch or two on that canvas.")["stock_proverb"])


if __name__ == "__main__":
    unittest.main()
