import math
import os
import sys
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)

from eval import stats  # noqa: E402

N, S, M, MO, ST = "none", "slight", "mild", "moderate", "strong"


class BasicTests(unittest.TestCase):
    def test_confusion_with_none_column(self):
        c = stats.confusion([N, M, M, ST], [N, M, None, M])
        self.assertEqual(c[0], [1, 0, 0, 0, 0, 0])
        self.assertEqual(c[2], [0, 0, 1, 0, 0, 1])
        self.assertEqual(c[4], [0, 0, 1, 0, 0, 0])
        self.assertEqual(sum(map(sum, c)), 4)

    def test_exact_within_one_and_none_rate(self):
        t, g = [M, M, M], [M, MO, None]
        self.assertAlmostEqual(stats.exact(t, g), 1 / 3)
        self.assertAlmostEqual(stats.within_one(t, g), 2 / 3)
        self.assertAlmostEqual(stats.none_rate(t, g), 1 / 3)

    def test_off_by_three_or_more_is_a_count(self):
        # none vs strong is 4 steps, strong vs none is 4, none vs mild is 2; the None guess is skipped
        self.assertEqual(stats.off_by_three_or_more([N, ST, N, N], [ST, N, M, None]), 2)
        self.assertEqual(stats.off_by_three_or_more([N, S], [MO, MO]), 1)  # none vs moderate is 3

    def test_mean_signed_error(self):
        self.assertEqual(stats.mean_signed_error([M, M], [ST, N]), 0.0)
        self.assertEqual(stats.mean_signed_error([N, M], [M, M]), 1.0)
        self.assertIsNone(stats.mean_signed_error([M], [None]))

    def test_per_band_recall(self):
        r = stats.per_band_recall([N, N, M, ST], [N, S, M, None])
        self.assertEqual(r[N], 0.5)
        self.assertEqual(r[M], 1.0)
        self.assertEqual(r[ST], 0.0)
        self.assertIsNone(r[S])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            stats.exact([N], [N, N])


class KappaTests(unittest.TestCase):
    def test_perfect_is_one(self):
        t = [N, S, M, MO, ST, M]
        self.assertAlmostEqual(stats.quadratic_weighted_kappa(t, list(t)), 1.0)

    def test_swapped_extremes_is_minus_one(self):
        # observed weighted disagreement: 16 + 16 = 32. Chance: rows none=1, strong=1 and columns
        # strong=1, none=1, n=2, so 16*1*1/2 + 16*1*1/2 = 16. Kappa = 1 - 32/16 = -1.
        self.assertAlmostEqual(stats.quadratic_weighted_kappa([N, ST], [ST, N]), -1.0)

    def test_hand_worked_partial(self):
        # truth none..moderate, guess none, slight, mild, strong. One miss of one step: observed 1.
        # Chance: (1/4) * sum over rows {0,1,2,3} and columns {0,1,2,4} of squared gaps = 56/4 = 14.
        # Kappa = 1 - 1/14 = 13/14.
        k = stats.quadratic_weighted_kappa([N, S, M, MO], [N, S, M, ST])
        self.assertAlmostEqual(k, 13 / 14)

    def test_constant_both_sides_is_none(self):
        self.assertIsNone(stats.quadratic_weighted_kappa([M, M], [M, M]))

    def test_none_guesses_are_skipped(self):
        self.assertAlmostEqual(stats.quadratic_weighted_kappa([N, ST, M], [N, ST, None]), 1.0)


class SpearmanTests(unittest.TestCase):
    def test_perfect_and_reversed(self):
        self.assertAlmostEqual(stats.spearman([N, S, M], [S, M, MO]), 1.0)
        self.assertAlmostEqual(stats.spearman([N, S, M], [MO, S, N]), -1.0)

    def test_tie_heavy_case(self):
        # truth indices 0,0,2,2,4 -> average ranks 1.5,1.5,3.5,3.5,5 (mean 3)
        # guess indices 0,1,2,2,3 -> average ranks 1,2,3.5,3.5,5 (mean 3)
        # deviations x: -1.5,-1.5,.5,.5,2   y: -2,-1,.5,.5,2
        # sxy = 3 + 1.5 + .25 + .25 + 4 = 9; sxx = 9; syy = 4 + 1 + .25 + .25 + 4 = 9.5
        # rho = 9 / sqrt(9 * 9.5)
        got = stats.spearman([N, N, M, M, ST], [N, S, M, M, MO])
        self.assertAlmostEqual(got, 9 / math.sqrt(9 * 9.5))

    def test_constant_side_is_none(self):
        self.assertIsNone(stats.spearman([N, S, M], [M, M, M]))
        self.assertIsNone(stats.spearman([M, M, M], [N, S, M]))

    def test_none_guess_skipped(self):
        self.assertAlmostEqual(stats.spearman([N, S, M, ST], [N, S, M, None]), 1.0)


class FloorTests(unittest.TestCase):
    def test_constant_floors(self):
        f = stats.constant_floors([N, N, M, ST])
        self.assertEqual(f[N], {"exact": 0.5, "within_one": 0.5})
        self.assertEqual(f[M], {"exact": 0.25, "within_one": 0.25})
        self.assertEqual(f[S], {"exact": 0.0, "within_one": 0.75})
        self.assertEqual(set(f), set(stats.BANDS))

    def test_compressed_floor(self):
        # none -> slight and strong -> moderate cannot be exact, but each is one step away
        f = stats.compressed_floor([N, S, M, MO, ST])
        self.assertAlmostEqual(f["exact"], 0.6)
        self.assertAlmostEqual(f["within_one"], 1.0)


PIN_EXACT = (0.25, 0.875)


class BootstrapTests(unittest.TestCase):
    T = [N, S, M, MO, ST, M, S, N]
    G = [N, S, M, M, ST, MO, S, S]

    def test_deterministic(self):
        a = stats.bootstrap_interval(self.T, self.G, stats.exact, n=200, seed=3)
        b = stats.bootstrap_interval(self.T, self.G, stats.exact, n=200, seed=3)
        self.assertEqual(a, b)
        self.assertLessEqual(a[0], a[1])

    def test_seed_changes_result_space_but_stays_in_range(self):
        lo, hi = stats.bootstrap_interval(self.T, self.G, stats.within_one, n=200, seed=4)
        self.assertTrue(0 <= lo <= hi <= 1)

    def test_perfect_guess_gives_point_interval(self):
        self.assertEqual(stats.bootstrap_interval(self.T, list(self.T), stats.exact, n=50, seed=1), (1.0, 1.0))

    def test_empty(self):
        self.assertEqual(stats.bootstrap_interval([], [], stats.exact), (None, None))

    def record(self, n, seed=0):
        """Run the bootstrap with a statistic that records each resample and returns the call number."""
        seen = []

        def stat(t, g):
            seen.append((list(t), list(g)))
            return len(seen) - 1

        return seen, stats.bootstrap_interval(self.T, self.G, stat, n=n, seed=seed)

    def test_resample_i_uses_its_own_named_draw_and_resamples_with_replacement(self):
        from feeling_notes.rng import Draws
        seen, _ = self.record(30, seed=5)
        self.assertEqual(len(seen), 30)
        m = len(self.T)
        for i, (t, g) in enumerate(seen):
            r = Draws(5).rng("bootstrap", i)
            idx = [r.randrange(m) for _ in range(m)]
            self.assertEqual(t, [self.T[j] for j in idx])
            self.assertEqual(g, [self.G[j] for j in idx])  # truth and guess are resampled together
            self.assertEqual(len(t), m)
        self.assertGreater(len({tuple(t) for t, _ in seen}), 1)  # the resamples differ from one another
        self.assertTrue(any(t != self.T for t, _ in seen))  # and are not just the original order

    def test_percentile_positions_at_95_percent(self):
        # the statistic returns 0..99 in call order, so the sorted values are their own positions.
        # a = 0.025: lo = values[floor(2.5)] = 2, hi = values[ceil(97.5) - 1] = 97
        _, iv = self.record(100)
        self.assertEqual(iv, (2, 97))

    def test_percentile_positions_at_other_levels_and_sizes(self):
        stat_calls = []

        def stat(t, g):
            stat_calls.append(1)
            return len(stat_calls) - 1

        # level 0.5 over 100 values: a = 0.25, lo = values[25], hi = values[ceil(75) - 1] = 74
        self.assertEqual(stats.bootstrap_interval(self.T, self.G, stat, n=100, level=0.5), (25, 74))
        # n = 40 at 95%: lo = values[floor(1.0)] = 1, hi = values[ceil(39) - 1] = 38
        stat_calls.clear()
        self.assertEqual(stats.bootstrap_interval(self.T, self.G, stat, n=40), (1, 38))

    def test_resamples_where_statistic_is_none_are_left_out(self):
        calls = []

        def stat(t, g):
            calls.append(1)
            return None if len(calls) % 2 else len(calls)

        lo, hi = stats.bootstrap_interval(self.T, self.G, stat, n=100)
        # even calls 2..100 survive: 50 values; lo = values[floor(1.25)] = 4, hi = values[ceil(48.75) - 1] = 98
        self.assertEqual((lo, hi), (4, 98))
        self.assertEqual(stats.bootstrap_interval(self.T, self.G, lambda t, g: None, n=10), (None, None))

    def test_pinned_values(self):
        # values from the code, matched by an independent recomputation with the same named draws
        self.assertEqual(stats.bootstrap_interval(self.T, self.G, stats.exact, n=2000, seed=0), PIN_EXACT)
        self.assertNotEqual(stats.bootstrap_interval(self.T, self.G, stats.exact, n=2000, seed=1), PIN_EXACT)

    def test_matches_independent_recomputation(self):
        from feeling_notes.rng import Draws
        m, vals = len(self.T), []
        for i in range(300):
            r = Draws(2).rng("bootstrap", i)
            idx = [r.randrange(m) for _ in range(m)]
            vals.append(sum(self.T[j] == self.G[j] for j in idx) / m)
        vals.sort()
        # percentile positions: floor(0.025 * 300) = 7 and ceil(0.975 * 300) - 1 = 292
        want = (vals[int(0.025 * 300)], vals[math.ceil(0.975 * 300) - 1])
        self.assertEqual(stats.bootstrap_interval(self.T, self.G, stats.exact, n=300, seed=2), want)


class SummaryTests(unittest.TestCase):
    def test_summary_and_format(self):
        t = [N, S, M, MO, ST, M]
        g = [N, S, M, MO, None, MO]
        s = stats.summary(t, g, bootstrap_n=20, seed=1)
        self.assertEqual(s["n"], 6)
        self.assertAlmostEqual(s["exact"], 4 / 6)
        self.assertAlmostEqual(s["within_one"], 5 / 6)
        self.assertIn("intervals", s)
        text = stats.format_summary(s)
        self.assertIn("| truth \\ judge |", text)
        self.assertIn("| strong |", text)
        self.assertEqual(text, stats.format_summary(stats.summary(t, g, bootstrap_n=20, seed=1)))

    def test_format_labels_and_numbers(self):
        t = [N, S, M, MO, ST, M]
        g = [N, S, M, MO, None, MO]
        text = stats.format_summary(stats.summary(t, g, bootstrap_n=20, seed=1))
        lines = text.splitlines()
        self.assertEqual(lines[0], "Pairs: 6   unreadable answers: 0.167")
        for want in ("- exact: 0.667", "- within one band: 0.833", "- off by three or more: 0",
                     "- mean signed error: 0.200",
                     "- ceiling for a judge that never says none or strong: exact 0.667, within one 1.000",
                     "Constant answers (exact / within one):", "- always mild: 0.333 / 0.667",
                     "- always none: 0.167 / 0.333",
                     "Recall per band: none 1.000, slight 1.000, mild 0.500, moderate 1.000, strong 0.000",
                     "Confusion (rows truth, columns judge):",
                     "| truth \\ judge | none | slight | mild | moderate | strong | unreadable |",
                     "| strong | 0 | 0 | 0 | 0 | 0 | 1 |",
                     "| mild | 0 | 0 | 1 | 1 | 0 | 0 |"):
            self.assertIn(want, lines)
        for name in ("exact", "within_one", "quadratic_weighted_kappa"):
            self.assertTrue(any(l.startswith(f"- 95% interval for {name}: ") and " to " in l for l in lines), name)
        self.assertTrue(any(l.startswith("- quadratic weighted kappa: ") for l in lines))
        self.assertTrue(any(l.startswith("- Spearman: ") for l in lines))
        self.assertNotIn("intervals", stats.format_summary(stats.summary(t, g)))
        self.assertNotIn("95% interval", stats.format_summary(stats.summary(t, g)))


if __name__ == "__main__":
    unittest.main()
