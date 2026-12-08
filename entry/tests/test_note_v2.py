"""Note v2 (values.json "note"): the main feeling and at most one weaker one, each with the memory of its cause;
only the listed sections; the request in a seeded share of notes; pairs that differ only in the feel section."""
import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixture_bank import make_bank  # noqa: E402

from feeling_notes import load_values, v1_values  # noqa: E402
from feeling_notes.bank import validate  # noqa: E402
from feeling_notes.feelings import Event, Rating, levels_at_scene  # noqa: E402
from feeling_notes.note import note_text  # noqa: E402
from feeling_notes.scenes import causes, noted, pair_from_seed, scene_from_seed  # noqa: E402
from feeling_notes.words import BAND_ORDER  # noqa: E402

V = load_values()
BANK = make_bank("north", "pilot")
SEEDS = range(9000000, 9000600)


def blocks(text, bank=BANK):
    key_of = {v: k for k, v in bank["headings"].items()}
    return {key_of[b.split("\n")[0]]: b.split("\n")[1:] for b in text.split("\n\n")}


class NoteV2Tests(unittest.TestCase):
    def test_the_shipped_values_switch_v2_on(self):
        self.assertIn("note", V)
        self.assertNotIn("note", v1_values(V))

    def test_at_most_two_feelings_and_the_second_weaker(self):
        seen_two = 0
        for seed in SEEDS:
            rows = noted(scene_from_seed(seed, "pilot", BANK, V), V)
            self.assertLessEqual(len(rows), 2)
            if len(rows) == 2:
                seen_two += 1
                self.assertLess(BAND_ORDER.index(rows[1][1]), BAND_ORDER.index(rows[0][1]))
        self.assertGreater(seen_two, 0)

    def test_the_main_feeling_is_v1s_strongest(self):
        for seed in SEEDS:
            s = scene_from_seed(seed, "pilot", BANK, V)
            a, b = noted(s, V), noted(s, v1_values(V))
            self.assertEqual(a[:1], b[:1])

    def test_mind_holds_the_causes_memories_newest_first(self):
        for seed in SEEDS:
            s = scene_from_seed(seed, "pilot", BANK, V)
            rows = noted(s, V)
            got = blocks(note_text(s, BANK, V))["mind"]
            why = causes(s, V)
            if rows:
                idx = sorted({why[f] for f, _w, _t in rows}, reverse=True)
                want = []
                for i in idx:
                    if s.memories[i] not in want:
                        want.append(s.memories[i])
                self.assertEqual(got, want, seed)
            elif s.memories:
                self.assertEqual(got, [s.memories[-1]])

    def test_the_cause_is_the_event_that_names_the_target(self):
        ev_old = Event(30.0, "a", Rating(1.0, -1.0, 0.0, 1.0, 0.0, 0.0), "x")
        ev_new = Event(1.0, "b", Rating(1.0, -1.0, 0.0, 1.0, 0.0, 0.0), "y")
        person = scene_from_seed(9000002, "pilot", BANK, V).person
        st = levels_at_scene(person, [ev_old, ev_new], V)["irritation"]
        self.assertEqual((st.target, st.cause), ("y", 1))
        st = levels_at_scene(person, [ev_new, ev_old], V)["irritation"]  # input order: the index follows it
        self.assertEqual((st.target, st.cause), ("y", 0))

    def test_only_the_listed_sections_and_one_line_each(self):
        want_shown = 0
        for seed in SEEDS:
            got = blocks(note_text(scene_from_seed(seed, "pilot", BANK, V), BANK, V))
            self.assertLessEqual(set(got), set(V["note"]["sections"]))
            self.assertNotIn("believe", got)
            self.assertNotIn("stand", got)
            self.assertEqual(len(got["talk"]), 1)
            self.assertEqual(len(got["care"]), 1)
            want_shown += "want" in got
        share = want_shown / len(SEEDS)
        self.assertTrue(0.4 < share < 0.6, share)

    def test_order_of_headings_is_the_banks(self):
        order = list(BANK["headings"])
        for seed in list(SEEDS)[:50]:
            text = note_text(scene_from_seed(seed, "pilot", BANK, V), BANK, V)
            keys = list(blocks(text))
            self.assertEqual(keys, [k for k in order if k in keys])

    def test_pair_sides_differ_only_in_the_feel_section(self):
        found = 0
        for seed in range(9000000, 9003000):
            p = pair_from_seed(seed, "pilot", BANK, V)
            if not p:
                continue
            found += 1
            a, b = (blocks(note_text(x, BANK, V)) for x in p)
            self.assertEqual(set(a), set(b))
            for k in a:
                if k != "feel":
                    self.assertEqual(a[k], b[k], (seed, k))
            self.assertNotEqual(a["feel"], b["feel"])
        self.assertGreater(found, 10)

    def test_a_long_request_is_refused_under_v2_only(self):
        bank = copy.deepcopy(make_bank("north", "pilot"))
        bank["topics"][0]["want"][0] = "north wants a great many things from the listener today"
        validate(bank, v1_values(V))
        with self.assertRaisesRegex(ValueError, "at most 8 words"):
            validate(bank, V)


if __name__ == "__main__":
    unittest.main()
