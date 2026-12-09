"""viz/note_parse.py: the Feel block of a briefing note."""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from viz import note_parse  # noqa: E402

TRAIN = os.path.expanduser("~/.cache/halo-vis/inputs/feeling-lines-sft/halo_train.jsonl")
TABLES = note_parse.load_tables()


def note(feel):
    return f"Care\nx\n\nFeel\n{feel}\n\nMind\nA thing.\n\nTalk\nplain\n\nSay exactly one line out loud to Ada Roe, and keep your answer to that single line."


class ParseFeel(unittest.TestCase):
    def test_two_rows_first_is_strongest(self):
        got = note_parse.parse_feel(note("mild pressure aimed at Ada Roe\nslight annoyance aimed at Ada Roe"), TABLES)
        self.assertEqual(got, ("stress", "mild", "Ada Roe"))

    def test_multiword_phrase_and_no_aim_name(self):
        got = note_parse.parse_feel(note("strong sense of joy aimed at no one in particular"), TABLES)
        self.assertEqual(got[:2], ("happiness", "strong"))

    def test_none_block(self):
        got = note_parse.parse_feel(note("The speaker feels nothing in particular."), TABLES)
        self.assertEqual(got, ("none", "none", "Ada Roe"))

    def test_unmatched_block_raises(self):
        with self.assertRaises(ValueError):
            note_parse.parse_feel(note("fiercely hungry aimed at Ada Roe"), TABLES)

    @unittest.skipUnless(os.path.exists(TRAIN), "pinned training file absent")
    def test_all_pinned_rows_parse(self):
        counts = {0: 0, 1: 0, 2: 0}
        with open(TRAIN, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        self.assertEqual(len(rows), 3885)
        for i, row in enumerate(rows):
            user = row["messages"][1]["content"]
            try:
                note_parse.parse_feel(user, TABLES)
            except ValueError as e:
                self.fail(f"row {i}: {e}")
            block = note_parse._feel_block(user, "Feel")
            counts[0 if block == [TABLES["none"]] else len(block)] += 1
        self.assertEqual(counts, {0: 117, 1: 1317, 2: 2451})


if __name__ == "__main__":
    unittest.main()
