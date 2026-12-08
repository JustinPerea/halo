import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fixture_bank import make_bank  # noqa: E402

from feeling_notes import load_values  # noqa: E402
from feeling_notes.pick import (NONE_CELL, all_cells, cell_of, pick, quota_report, reachable,  # noqa: E402
                                reachable_cells, top_strength)
from feeling_notes.scenes import namespace_range, noted, scene_from_seed  # noqa: E402

V = load_values()
BANK = make_bank("north", "pilot")
LO, HI = namespace_range("pilot", V)


def brute_cell(seed):
    """The cell of a seed worked out straight from noted(), without the picker's helper."""
    rows = noted(scene_from_seed(seed, "pilot", BANK, V), V)
    return (rows[0][0], rows[0][1]) if rows else (None, "none")


class PickTests(unittest.TestCase):
    QUOTAS = {NONE_CELL: 3, ("sadness", "mild"): 2, ("guilt", "strong"): 1}

    def test_pinned_result(self):
        chosen, scanned = pick("pilot", self.QUOTAS, BANK, V)
        self.assertEqual(chosen, [(9000001, NONE_CELL), (9000003, NONE_CELL), (9000005, NONE_CELL),
                                  (9000008, ("sadness", "mild")), (9000009, ("sadness", "mild")),
                                  (9000187, ("guilt", "strong"))])
        self.assertEqual(scanned, 188)

    def test_matches_a_brute_force_scan_in_seed_order(self):
        chosen, scanned = pick("pilot", self.QUOTAS, BANK, V)
        seeds = [s for s, _ in chosen]
        self.assertEqual(seeds, sorted(seeds))
        for cell, n in self.QUOTAS.items():
            expected = [s for s in range(LO, LO + scanned) if brute_cell(s) == cell][:n]
            self.assertEqual([s for s, c in chosen if c == cell], expected)
        self.assertTrue(all(LO <= s < HI for s in seeds))
        self.assertEqual(scanned, seeds[-1] - LO + 1)

    def test_a_seed_fills_one_cell_only(self):
        chosen, _ = pick("pilot", {("sadness", "mild"): 5, ("sadness", "moderate"): 5, NONE_CELL: 5}, BANK, V)
        seeds = [s for s, _ in chosen]
        self.assertEqual(len(seeds), len(set(seeds)))
        for s, cell in chosen:
            self.assertEqual(brute_cell(s), cell)

    def test_start_moves_the_scan(self):
        chosen, scanned = pick("pilot", {NONE_CELL: 2}, BANK, V, start=LO + 500)
        self.assertTrue(all(s >= LO + 500 for s, _ in chosen))
        self.assertEqual(chosen[0][0], next(s for s in range(LO + 500, HI) if brute_cell(s) == NONE_CELL))

    def test_same_arguments_same_result(self):
        self.assertEqual(pick("pilot", self.QUOTAS, BANK, V), pick("pilot", self.QUOTAS, BANK, V))

    def test_never_leaves_the_namespace(self):
        last = HI - 3
        chosen, scanned = pick("pilot", {NONE_CELL: 1}, BANK, V, start=last)
        self.assertTrue(all(last <= s < HI for s, _ in chosen))
        # a cell that never comes up stops at the end of the range instead of running past it
        with self.assertRaises(ValueError) as cm:
            pick("pilot", {("irritation", "strong"): 1}, BANK, V, start=last)
        self.assertIn("in 3 seeds", str(cm.exception))

    def test_unfillable_cell_names_the_cell_and_count(self):
        with self.assertRaises(ValueError) as cm:
            pick("pilot", {("irritation", "strong"): 2, NONE_CELL: 1}, BANK, V, max_scan=300)
        msg = str(cm.exception)
        self.assertIn("irritation", msg)
        self.assertIn("found 0 of 2", msg)
        self.assertIn("300 seeds", msg)
        with self.assertRaises(ValueError) as cm:
            pick("pilot", {("sadness", "strong"): 500}, BANK, V, max_scan=1000)
        self.assertIn("found", str(cm.exception))

    def test_top_strength_comes_from_the_home_and_its_lowest_jitter(self):
        jitter = V["person_spread"]["home"]["jitter_lo"]
        for f, spec in V["feelings"].items():
            lowest = max(spec["home"] + jitter, V["person_spread"]["home"]["clip_lo"])
            self.assertAlmostEqual(top_strength(f, V), 1.0 - lowest)
        # a home of 0 cannot be jittered below the clip, so the whole range is open
        self.assertAlmostEqual(top_strength("guilt", V), 1.0)

    def test_reachable_follows_the_values_not_a_list_of_names(self):
        self.assertFalse(reachable(("happiness", "moderate"), V))
        self.assertFalse(reachable(("happiness", "strong"), V))
        self.assertTrue(reachable(("happiness", "mild"), V))
        self.assertTrue(reachable(NONE_CELL, V))
        self.assertEqual([c for c in all_cells() if c not in reachable_cells(V)],
                         [("happiness", "moderate"), ("happiness", "strong")])
        # the same test with other values: a low home for happiness opens every band, a high home for
        # sadness closes its top bands
        import copy
        other = copy.deepcopy(V)
        other["feelings"]["happiness"]["home"] = 0.2
        other["feelings"]["sadness"]["home"] = 0.7
        self.assertTrue(reachable(("happiness", "strong"), other))
        self.assertFalse(reachable(("sadness", "moderate"), other))
        self.assertTrue(reachable(("sadness", "mild"), other))

    def test_a_cell_out_of_reach_is_refused_before_any_scan(self):
        with self.assertRaises(ValueError) as cm:
            pick("pilot", {("happiness", "strong"): 1, NONE_CELL: 1}, BANK, V)
        msg = str(cm.exception)
        self.assertIn("out of reach", msg)
        self.assertIn("happiness", msg)
        self.assertNotIn("seeds", msg)
        # a count of 0 for such a cell asks for nothing and is allowed
        chosen, _ = pick("pilot", {("happiness", "strong"): 0, NONE_CELL: 1}, BANK, V)
        self.assertEqual(len(chosen), 1)

    def test_every_reachable_cell_does_come_up(self):
        counts = quota_report("pilot", BANK, V, 3000)
        self.assertEqual([c for c in reachable_cells(V) if counts[c] == 0], [])
        self.assertEqual([c for c in all_cells() if not reachable(c, V) and counts[c] > 0], [])

    def test_bad_arguments(self):
        for args in ({("sadness", "none"): 1}, {("joy", "mild"): 1}, {NONE_CELL: -1}, {NONE_CELL: 1.5}):
            with self.assertRaises(ValueError):
                pick("pilot", args, BANK, V)
        with self.assertRaises(ValueError):
            pick("pilot", {NONE_CELL: 1}, BANK, V, start=LO - 1)
        with self.assertRaises(ValueError):
            pick("train", {NONE_CELL: 1}, BANK, V)  # a pilot bank is not a train bank

    def test_quota_report(self):
        r = quota_report("pilot", BANK, V, 1000)
        self.assertEqual(sum(r.values()), 1000)
        self.assertEqual(list(r), all_cells())
        self.assertEqual(r[NONE_CELL], 240)
        self.assertEqual(r[("guilt", "strong")], 8)
        self.assertEqual(r[("happiness", "strong")], 0)
        self.assertEqual(sum(1 for s in range(LO, LO + 200) if brute_cell(s) == NONE_CELL),
                         quota_report("pilot", BANK, V, 200)[NONE_CELL])

    def test_cell_of_matches_noted(self):
        for s in range(LO, LO + 50):
            self.assertEqual(cell_of(scene_from_seed(s, "pilot", BANK, V), V), brute_cell(s))


if __name__ == "__main__":
    unittest.main()
