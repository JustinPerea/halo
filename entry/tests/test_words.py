import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from feeling_notes import load_values, v1_values  # noqa: E402
from feeling_notes.feelings import FEELINGS, FeelingState, Person  # noqa: E402
from feeling_notes.words import BAND_ORDER, EDGE_TOLERANCE, band_index, in_note, strength, word  # noqa: E402

V = v1_values(load_values())  # these tests pin the v1 note (values.json "note" switches on v2)


def person(home=None):
    homes = {f: V["feelings"][f]["home"] for f in FEELINGS}
    homes.update(home or {})
    return Person("person_1", homes, {f: 2.0 for f in FEELINGS}, {f: 1.0 for f in FEELINGS}, 0.5)


def states_with_strength(person_, strengths):
    out = {}
    for f in FEELINGS:
        out[f] = FeelingState(person_.home[f] + strengths.get(f, 0.0), f"target_{f}")
    return out


class WordTests(unittest.TestCase):
    def test_edges_from_both_sides(self):
        cases = [(0.15, "slight", "none"), (0.35, "mild", "slight"), (0.55, "moderate", "mild"),
                 (0.75, "strong", "moderate")]
        for edge, at, below in cases:
            self.assertEqual(word(edge, V), at)
            self.assertEqual(word(edge + 0.01, V), at)
            self.assertEqual(word(edge - 0.01, V), below)

    def test_zero_and_one(self):
        self.assertEqual(word(0.0, V), "none")
        self.assertEqual(word(1.0, V), "strong")

    def test_tolerance(self):
        self.assertEqual(word(0.35 - 1e-12, V), "mild")
        self.assertEqual(word(0.15 - 1e-12, V), "slight")
        self.assertEqual(word(0.35 - 1e-6, V), "slight")

    def test_tolerance_is_pinned_at_every_edge(self):
        self.assertEqual(EDGE_TOLERANCE, 1e-9)
        for edge, at, below in [(0.15, "slight", "none"), (0.35, "mild", "slight"),
                                (0.55, "moderate", "mild"), (0.75, "strong", "moderate")]:
            self.assertEqual(word(edge - 0.5e-9, V), at, msg=edge)
            self.assertEqual(word(edge - 2e-9, V), below, msg=edge)

    def test_strength_never_negative(self):
        self.assertEqual(strength(0.3, 0.5), 0.0)
        self.assertAlmostEqual(strength(0.7, 0.5), 0.2)

    def test_band_index(self):
        self.assertEqual([band_index(w) for w in BAND_ORDER], [0, 1, 2, 3, 4])
        with self.assertRaises(ValueError):
            band_index("loud")


class InNoteTests(unittest.TestCase):
    def test_order_strongest_first(self):
        p = person()
        st = states_with_strength(p, {"sadness": 0.4, "stress": 0.8, "guilt": 0.2})
        self.assertEqual([(f, w) for f, w, _ in in_note(st, p, V)],
                         [("stress", "strong"), ("sadness", "mild"), ("guilt", "slight")])

    def test_cut_is_slight_or_above(self):
        p = person()
        st = states_with_strength(p, {"sadness": 0.14, "stress": 0.15})
        self.assertEqual([f for f, _, _ in in_note(st, p, V)], ["stress"])
        self.assertEqual(in_note(states_with_strength(p, {}), p, V), [])

    def test_cap_of_five(self):
        p = person()
        st = states_with_strength(p, {f: 0.2 + 0.05 * i for i, f in enumerate(FEELINGS)})
        out = in_note(st, p, V)
        self.assertEqual(len(out), 5)
        weakest_two = sorted(FEELINGS, key=lambda f: st[f].level - p.home[f])[:2]
        self.assertTrue(all(f not in [o[0] for o in out] for f in weakest_two))

    def test_ties_broken_by_name(self):
        p = person()
        st = states_with_strength(p, {"stress": 0.5, "sadness": 0.5, "guilt": 0.5})
        self.assertEqual([f for f, _, _ in in_note(st, p, V)], ["guilt", "sadness", "stress"])

    def test_home_is_subtracted(self):
        p = person()
        # happiness at 0.7 is only 0.15 above its home of 0.55, so it reads slight, not moderate.
        st = states_with_strength(p, {})
        st["happiness"] = FeelingState(0.7, "x")
        self.assertEqual(in_note(st, p, V)[0][:2], ("happiness", "slight"))

    def test_target_is_carried(self):
        p = person()
        st = states_with_strength(p, {"pride": 0.4})
        self.assertEqual(in_note(st, p, V), [("pride", "mild", "target_pride")])

    def test_real_output_shape(self):
        # Targets are opaque ids and may contain digits; the feeling and the word never do.
        p = person()
        st = states_with_strength(p, {f: 0.2 + 0.1 * i for i, f in enumerate(FEELINGS)})
        st = {f: FeelingState(s.level, f"target_{i + 1}") for i, (f, s) in enumerate(st.items())}
        out = in_note(st, p, V)
        self.assertTrue(out)
        for row in out:
            self.assertEqual(len(row), 3)
            feeling, w, target = row
            self.assertIsNone(re.search(r"\d", feeling + w))
            self.assertEqual(target, st[feeling].target)

    def test_none_target_passes_through(self):
        p = person()
        st = {f: FeelingState(p.home[f] + 0.4, None) for f in FEELINGS}
        for _, _, target in in_note(st, p, V):
            self.assertIsNone(target)


if __name__ == "__main__":
    unittest.main()
