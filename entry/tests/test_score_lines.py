import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)

from eval import judge, score_lines  # noqa: E402

PROMPT = judge.load_prompt()

ITEMS = [
    {"item_id": "a", "feelings": {"stress": "strong", "pride": "mild"}, "noted": ["stress", "pride"],
     "messages": []},
    {"item_id": "b", "feelings": {"guilt": "slight"}, "noted": ["guilt"], "messages": []},
    {"item_id": "c", "feelings": {}, "noted": [], "messages": []},
]
LINES = [{"item_id": "a", "line": "I can't do this, there is too much to do!"},
         {"item_id": "b", "line": "Sorry, I should have called.\nReally.\nReally."},
         {"item_id": "c", "line": "Fine. It's 3 o'clock and I feel pride in the shop, honestly " + "x " * 30}]


def answer_by_feeling(conv):
    user = conv[-1]["content"]
    if "stress" in user:
        return "strong"
    if "pride" in user:
        return "moderate"
    return "slight"


class ChooseTests(unittest.TestCase):
    def test_modes(self):
        a = ITEMS[0]
        self.assertEqual(score_lines.choose_feelings(a, "noted"), ["stress", "pride"])
        self.assertEqual(len(score_lines.choose_feelings(a, "all")), 7)
        self.assertEqual(score_lines.choose_feelings(a, "strongest"), ["stress"])
        self.assertEqual(score_lines.choose_feelings(ITEMS[2], "strongest"), [])

    def test_strongest_is_the_first_feeling_in_the_note(self):
        # The note lists feelings strongest first (by level, finer than the band word), so the first row is
        # the strongest even when a later feeling carries the same band word.
        item = {"item_id": "t", "feelings": {"pride": "strong", "stress": "strong", "guilt": "mild"},
                "noted": ["pride", "guilt", "stress"], "messages": []}
        self.assertEqual(score_lines.choose_feelings(item, "strongest"), ["pride"])
        self.assertEqual(score_lines.choose_feelings(item, "noted"), ["stress", "guilt", "pride"])

    def test_rows_as_the_generator_writes_them(self):
        # make_items writes each noted feeling as [feeling, band, target name]
        item = {"item_id": "r", "feelings": {"shame": "strong", "stress": "moderate", "pride": "slight"},
                "noted": [["shame", "strong", "Ada North"], ["stress", "moderate", None]], "messages": []}
        self.assertEqual(score_lines.noted_names(item), ["shame", "stress"])
        self.assertEqual(score_lines.choose_feelings(item, "noted"), ["stress", "shame"])
        self.assertEqual(score_lines.choose_feelings(item, "strongest"), ["shame"])
        self.assertEqual(score_lines.truth_band(item, "shame"), "strong")
        self.assertEqual(score_lines.truth_band(item, "pride"), "none")  # slight, but the note left it out

    def test_scores_real_generator_output(self):
        from fixture_bank import make_bank
        from feeling_notes import load_values
        sys.path.insert(0, os.path.join(ENTRY, "tools"))
        import make_items
        values, bank = load_values(), make_bank("north", "pilot")
        quotas = {("sadness", "mild"): 2, ("guilt", "strong"): 1, (None, "none"): 1}
        items, _, _, _ = make_items.build("pilot", bank, values, quotas, 1)
        lines = [{"item_id": it["item_id"], "line": "A line."} for it in items]
        records, summ, _ = score_lines.score(items, lines, judge.FakeBackend(["mild"]), PROMPT, "all")
        self.assertEqual(len(records), 7 * len(items))
        self.assertEqual(summ["n"], 7 * len(items))
        first = {r["item_id"]: r for r in score_lines.score(items, lines, judge.FakeBackend(["mild"]), PROMPT,
                                                           "strongest")[0]}
        for it in items:
            if it["strongest"]:
                self.assertEqual((first[it["item_id"]]["feeling"], first[it["item_id"]]["truth"]),
                                 tuple(it["strongest"]))
            else:
                self.assertNotIn(it["item_id"], first)

    def test_truth_is_none_when_not_noted(self):
        self.assertEqual(score_lines.truth_band(ITEMS[0], "guilt"), "none")
        self.assertEqual(score_lines.truth_band(ITEMS[0], "pride"), "mild")


class ScoreTests(unittest.TestCase):
    def test_all_mode_scores_every_feeling(self):
        records, summ, checks = score_lines.score(ITEMS, LINES, judge.FakeBackend(answer_by_feeling), PROMPT, "all")
        self.assertEqual(len(records), 21)
        rec = {(r["item_id"], r["feeling"]): r for r in records}
        self.assertEqual(rec[("a", "stress")]["truth"], "strong")
        self.assertEqual(rec[("a", "stress")]["guess"], "strong")
        self.assertEqual(rec[("a", "pride")]["guess"], "moderate")
        self.assertEqual(rec[("a", "guilt")]["truth"], "none")
        self.assertEqual(summ["n"], 21)

    def test_line_checks(self):
        c = score_lines.line_checks([x["line"] for x in LINES], PROMPT)
        self.assertEqual(c["lines"], 3)
        self.assertAlmostEqual(c["over_30_words"], 1 / 3)
        self.assertAlmostEqual(c["more_than_one_line_break"], 1 / 3)
        self.assertAlmostEqual(c["contains_digit"], 1 / 3)
        self.assertAlmostEqual(c["names_a_feeling"], 1 / 3)

    def test_line_checks_boundaries(self):
        c = score_lines.line_checks(["w " * 30, "w " * 31], PROMPT)
        self.assertEqual(c["over_30_words"], 0.5)  # exactly 30 words is not over, 31 is
        c = score_lines.line_checks(["a\nb", "a\nb\nc", "a\nb\nc\n", "\na\n"], PROMPT)
        self.assertEqual(c["more_than_one_line_break"], 0.5)  # "a\nb\nc" and its trailing-break twin; edge breaks are trimmed
        self.assertEqual(score_lines.line_checks([], PROMPT)["names_a_feeling"], 0.0)

    def test_every_listed_noun_and_everyday_forms_are_detected(self):
        for noun in PROMPT["feeling_nouns"]:
            self.assertEqual(score_lines.line_checks([f"Honestly, {noun.upper()}!"], PROMPT)["names_a_feeling"], 1.0, noun)
        for text in ("I'm so stressed.", "She is ashamed and guilty", "happy and proud", "I feel sad",
                     "angry!", "I'm annoyed", "so irritated", "I'm anxious"):
            self.assertEqual(score_lines.line_checks([text], PROMPT)["names_a_feeling"], 1.0, text)
        for text in ("Fine. Whatever.", "The shop opens at nine.", "Stressing? Not me", "Sadly the bus left"):
            self.assertEqual(score_lines.line_checks([text], PROMPT)["names_a_feeling"], 0.0, text)

    def test_checks_cover_only_scored_items(self):
        # item c has no noted feeling, so in noted mode its line (digit, long, names pride) is not counted
        _, _, checks = score_lines.score(ITEMS, LINES, judge.FakeBackend(answer_by_feeling), PROMPT, "noted")
        self.assertEqual(checks["lines"], 2)
        self.assertEqual(checks["contains_digit"], 0.0)
        self.assertEqual(checks["over_30_words"], 0.0)
        self.assertEqual(checks["names_a_feeling"], 0.0)
        _, _, checks = score_lines.score(ITEMS, LINES, judge.FakeBackend(answer_by_feeling), PROMPT, "all")
        self.assertEqual(checks["lines"], 3)
        self.assertAlmostEqual(checks["contains_digit"], 1 / 3)

    def test_missing_line_raises(self):
        with self.assertRaises(KeyError):
            score_lines.score(ITEMS, LINES[:1], judge.FakeBackend(["none"]), PROMPT)

    def run_main(self, extra=(), feelings="noted"):
        tmp = tempfile.mkdtemp()
        try:
            ip, lp, out = (os.path.join(tmp, n) for n in ("items.jsonl", "lines.jsonl", "out.jsonl"))
            for path, rows in ((ip, ITEMS), (lp, LINES)):
                with open(path, "w", encoding="utf-8") as f:
                    f.writelines(json.dumps(r) + "\n" for r in rows)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = score_lines.main(["--items", ip, "--lines", lp, "--out", out, "--feelings", feelings, *extra],
                                      backend=judge.FakeBackend(answer_by_feeling))
            self.assertEqual(rc, 0)
            with open(out, "rb") as f:
                return f.read(), buf.getvalue()
        finally:
            shutil.rmtree(tmp)

    def test_main_writes_same_bytes_twice(self):
        first, _ = self.run_main()
        second, _ = self.run_main()
        self.assertEqual(first, second)
        self.assertEqual(len(first.splitlines()), 3)

    def test_output_keys_are_sorted(self):
        data, _ = self.run_main()
        for line in data.decode("utf-8").splitlines():
            keys = list(json.loads(line))
            self.assertEqual(keys, sorted(keys))
            self.assertTrue(line.startswith('{"feeling"'))  # sorted order, not the order the record was built in

    def test_main_prints_summary_and_checks(self):
        _, text = self.run_main()
        self.assertIn("| truth \\ judge |", text)
        self.assertIn("Checks on the lines themselves:", text)
        self.assertIn("- names a feeling outright: 0.000", text)
        self.assertIn("- over 30 words: 0.000", text)
        self.assertNotIn("95% interval", text)

    def test_bootstrap_flag_adds_intervals(self):
        _, text = self.run_main(["--bootstrap", "20"])
        self.assertIn("- 95% interval for exact: ", text)


if __name__ == "__main__":
    unittest.main()
