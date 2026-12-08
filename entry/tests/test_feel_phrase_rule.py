"""values.json feel_phrase_rule: a feeling phrase holds no article and no strength word, checked in bank.validate;
a bank drafted before the rule gets only that template part repaired by the teacher (no network: a stub client)."""
import copy
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixture_bank import make_bank  # noqa: E402

from datagen import run as run_mod  # noqa: E402
from datagen.common import PROMPTS_PATH, SETTINGS_PATH, read_json  # noqa: E402
from datagen.draft_bank import DraftFailed, Drafter  # noqa: E402
from feeling_notes import load_values  # noqa: E402
from feeling_notes.bank import feel_phrase_problem, validate  # noqa: E402

V = load_values()
RULE = V["scene_spread"]["feel_phrase_rule"]


class Reply:
    def __init__(self, text):
        self.text = text


class StubClient:
    provider, model = "stub", "stub/teacher"

    def __init__(self, answers):
        self.answers, self.sent = list(answers), []

    def chat(self, messages, max_tokens=None, temperature=None):
        self.sent.append(messages)
        return Reply(self.answers.pop(0))


def old_bank():
    b = make_bank()
    b["feel_phrases"] = dict(b["feel_phrases"], guilt="a heavy guilt", shame="burning shame")
    return b


class RuleTests(unittest.TestCase):
    def test_articles_and_strength_words(self):
        self.assertIsNone(feel_phrase_problem("guilt", RULE))
        self.assertIsNone(feel_phrase_problem("sense of joy", RULE))
        self.assertIn("opens with 'a'", feel_phrase_problem("a heavy guilt", RULE))
        self.assertIn("'burning'", feel_phrase_problem("burning shame", RULE))
        self.assertIn("'barely'", feel_phrase_problem("barely joy", RULE, {"barely"}))  # the bank's own band words

    def test_validate_refuses_the_old_phrases_and_names_the_part(self):
        validate(make_bank(), V)
        with self.assertRaisesRegex(ValueError, r"^bank: feel_phrases\.guilt: opens with 'a'"):
            validate(old_bank(), V)


class RepairTests(unittest.TestCase):
    def drafter(self, answers):
        return Drafter(StubClient(answers), read_json(PROMPTS_PATH), read_json(SETTINGS_PATH), V, log=lambda m: None)

    def test_only_the_part_changes_and_provenance_says_so(self):
        b = old_bank()
        fixed = dict(b["feel_phrases"], guilt="guilt", shame="shame")
        d = self.drafter(["still " + json.dumps({"feel_phrases": dict(fixed, guilt="a guilt")}),
                          json.dumps({"feel_phrases": fixed})])
        out = d.repair_template_part(b, "feel_phrases", "opens with 'a'")
        self.assertEqual(out["feel_phrases"], fixed)
        self.assertEqual({k: v for k, v in out.items() if k not in ("feel_phrases", "provenance")},
                         {k: v for k, v in b.items() if k not in ("feel_phrases", "provenance")})
        self.assertEqual(out["provenance"]["template_repairs"][0]["attempt"], 2)
        self.assertIn("opens with 'a'", d.client.sent[0][1]["content"])
        validate(out, V)

    def test_gives_up_after_the_attempts(self):
        b = old_bank()
        n = read_json(SETTINGS_PATH)["draft_attempts"]
        d = self.drafter([json.dumps(b["feel_phrases"])] * n)
        with self.assertRaises(DraftFailed):
            d.repair_template_part(b, "feel_phrases", "x")

    def test_the_bank_step_repairs_a_template_part_and_nothing_else(self):
        b = old_bank()
        fixed = dict(b["feel_phrases"], guilt="guilt", shame="shame")
        d = self.drafter([json.dumps(fixed)])
        out, repaired = run_mod.checked_template(d, copy.deepcopy(b), V)
        self.assertTrue(repaired)
        self.assertEqual(out["feel_phrases"], fixed)
        good, repaired = run_mod.checked_template(self.drafter([]), make_bank(), V)
        self.assertFalse(repaired)
        bad = make_bank()
        bad["people"][0]["name"] = ""
        with self.assertRaises(ValueError):  # a problem outside the template still stops the step
            run_mod.checked_template(self.drafter([]), bad, V)


class ItemsBankTests(unittest.TestCase):
    """Items made from one training bank are not used with another (run.py items_bank_check)."""

    def test_a_changed_bank_stops_the_run(self):
        import tempfile
        with tempfile.TemporaryDirectory() as run:
            os.makedirs(os.path.join(run, "banks"))
            bank = os.path.join(run, "banks", "train.json")
            json.dump(make_bank(), open(bank, "w"))
            items = os.path.join(run, "items.jsonl")
            open(items, "w").close()
            run_mod.items_bank_check(run, items, ["items"])  # no record: used, with a warning
            json.dump({"train_bank_sha256": run_mod.file_sha(bank)}, open(run_mod.items_bank_path(run), "w"))
            run_mod.items_bank_check(run, items, ["items"])
            json.dump(old_bank(), open(bank, "w"))
            with self.assertRaisesRegex(SystemExit, "move items.jsonl"):
                run_mod.items_bank_check(run, items, ["items"])


if __name__ == "__main__":
    unittest.main()
