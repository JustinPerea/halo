import copy
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fixture_bank import ENTRY, make_bank  # noqa: E402

from feeling_notes import load_values, v1_values  # noqa: E402
from feeling_notes.bank import disjoint, load_bank, rating_of, texts, validate  # noqa: E402

V = v1_values(load_values())  # these tests pin the v1 note (values.json "note" switches on v2)
PILOT = os.path.join(os.path.dirname(ENTRY), "pilot", "bank_pilot.json")


def broken(mutate):
    bank = make_bank()
    mutate(bank)
    return bank


class BankTests(unittest.TestCase):
    def assert_refused(self, mutate, fragment):
        with self.assertRaises(ValueError) as cm:
            validate(broken(mutate), V)
        self.assertIn(fragment, str(cm.exception))

    def test_fixture_is_valid_and_rating_maps_short_keys(self):
        bank = validate(make_bank(), V)
        r = rating_of(next(k for k in bank["kinds"] if k["id"] == "wronged_c"))
        self.assertEqual((r.importance, r.goal_bearing, r.blame_self, r.blame_other, r.harm_to_other, r.uncertainty),
                         (.9, -.9, 0, 1, 0, .2))

    def test_load_bank_reads_a_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bank.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(make_bank(), fh)
            self.assertEqual(load_bank(path, V)["partition"], "pilot")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("{not json")
            with self.assertRaises(ValueError):
                load_bank(path, V)

    def test_refusals_name_the_problem(self):
        self.assert_refused(lambda b: b.update(partition="other"), "partition")
        self.assert_refused(lambda b: b["people"].pop(), "people: needs at least 8")
        self.assert_refused(lambda b: b["places"].__delitem__(slice(3, None)), "places: needs at least 6")
        self.assert_refused(lambda b: b["kinds"].__delitem__(slice(12, None)), "kinds: needs at least 16")
        self.assert_refused(lambda b: b["people"][1].update(id=b["people"][0]["id"]), "duplicate id")
        self.assert_refused(lambda b: b["people"][1].update(name=b["people"][0]["name"]), "share a name")
        self.assert_refused(lambda b: b["places"][0].update(text="the yard 7"), "contains a digit")
        self.assert_refused(lambda b: b["headings"].update(mind="Mind 2"), "headings.mind")
        self.assert_refused(lambda b: b["topics"][0]["want"].append("ask {nobody}"), "unknown placeholder")
        self.assert_refused(lambda b: b["people"][0]["cares"].append("uses {listener}"), "unknown placeholder")
        self.assert_refused(lambda b: b["kinds"][0]["memory"].append("A {other} thing"), "only a kind about another")
        self.assert_refused(lambda b: b["kinds"][4]["memory"].append("No name here"), "must name them")
        self.assert_refused(lambda b: b["topics"][0]["belief"].append("a {{b}} c"), "escaped braces")
        self.assert_refused(lambda b: b["people"][0]["cares"].append("a {{b}} c"), "escaped braces")
        self.assert_refused(lambda b: b.pop("mind_none"), "mind_none")
        self.assert_refused(lambda b: b["people"][0]["talk"].append("is proud of the work"), "feeling word")
        self.assert_refused(lambda b: b["people"][0]["cares"].append("a nervous reader"), "feeling word")
        self.assert_refused(lambda b: b["kinds"][0]["memory"].append("I laughed at the news"), "feeling word")
        self.assert_refused(lambda b: b["topics"][0]["stance"].append("Is Happy to swap"), "feeling word")

    def test_feeling_words_are_checked_but_ordinary_words_pass(self):
        bank = make_bank()
        bank["people"][0]["talk"].append("made a happy-looking sign; what happened next was a surprise")
        with self.assertRaises(ValueError):
            validate(bank, V)  # "happy" is a feeling word
        bank["people"][0]["talk"][-1] = "made a sign; it happened on a Monday and was contented with nothing"
        # "contented" is not a listed stem and "happened" must not match "happy"
        validate(bank, V)

    def test_pilot_people_lines_state_no_feeling(self):
        import re
        if os.path.exists(PILOT):  # the pilot bank is in the private repository only
            bank = load_bank(PILOT, V)
            words = r"proud|pride|annoy|worr|nervous|cheer|laugh|happy|sad|stress|irritat|guilt|shame|angr|anxi"
            for p in bank["people"]:
                for line in p["cares"] + p["talk"]:
                    self.assertIsNone(re.search(words, line, re.IGNORECASE), (p["name"], line))
        self.assert_refused(lambda b: b["kinds"][0]["rating"].update(g=1.5), "goal_bearing")
        self.assert_refused(lambda b: b["kinds"][0]["rating"].pop("u"), "rating")
        self.assert_refused(lambda b: b["kinds"][0].update(about="everyone"), "about")
        self.assert_refused(lambda b: b["headings"].pop("mind"), "headings")
        self.assert_refused(lambda b: b["band_words"].pop("none"), "band_words")
        self.assert_refused(lambda b: b["aim"].update(at="at someone"), "{name}")
        self.assert_refused(lambda b: b["fixed_prompt"].update(ask="Say {oops}."), "fixed_prompt.ask")
        self.assert_refused(lambda b: b.update(feel_none=""), "feel_none")
        self.assert_refused(lambda b: b["places"][0].update(text="the level crossing"), "never contain")
        self.assert_refused(lambda b: b["places"][0].update(text="a brace { here"), "braces")

    def test_first_problem_is_reported(self):
        bank = make_bank()
        bank["partition"] = "nope"
        bank["people"] = []
        with self.assertRaises(ValueError) as cm:
            validate(bank, V)
        self.assertIn("partition", str(cm.exception))

    def test_texts_and_disjoint(self):
        a, b = make_bank("north"), make_bank("south")
        self.assertIn("Alwin North", texts(a))
        self.assertIn("Believes", texts(a))
        self.assertIn("Say one thing to {listener}.", texts(a))
        self.assertEqual(disjoint(a, b), [])  # same template, different content
        b2 = copy.deepcopy(b)
        b2["places"][2]["text"] = a["places"][2]["text"]
        b2["kinds"][3]["memory"][0] = a["kinds"][3]["memory"][0]
        self.assertEqual(disjoint(a, b2), sorted([a["places"][2]["text"], a["kinds"][3]["memory"][0]]))
        # a shared heading is template, so it is not counted
        b2["headings"]["mind"] = a["headings"]["mind"]
        self.assertEqual(len(disjoint(a, b2)), 2)

    @unittest.skipUnless(os.path.exists(PILOT), "pilot bank not present")
    def test_pilot_bank_loads(self):
        bank = load_bank(PILOT, V)
        self.assertEqual(bank["partition"], "pilot")
        self.assertGreaterEqual(len(bank["kinds"]), 16)
        self.assertEqual(disjoint(bank, make_bank("north")), [])


if __name__ == "__main__":
    unittest.main()
