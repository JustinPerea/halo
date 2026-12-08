import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from feeling_notes import load_values  # noqa: E402
from feeling_notes.feelings import (FEELINGS, Event, Person, Rating, event_kicks, fade, kick,  # noqa: E402
                                    levels_at_scene, person_from_seed)
from feeling_notes.rng import Draws  # noqa: E402

V = load_values()


def person(likes=None, s=0.5, reactivity=1.0, half_life=2.0, name="person_1"):
    return Person(name, {f: V["feelings"][f]["home"] for f in FEELINGS},
                  {f: half_life for f in FEELINGS}, {f: reactivity for f in FEELINGS}, s, likes or {})


def rating(I=1.0, g=0.0, bs=0.0, bo=0.0, h=0.0, u=0.0):
    return Rating(I, g, bs, bo, h, u)


class FadeKickTests(unittest.TestCase):
    def test_fade_exact(self):
        self.assertAlmostEqual(fade(0.8, 0.2, 2.0, 2.0), 0.2 + 0.6 * 0.5, places=15)
        self.assertAlmostEqual(fade(0.8, 0.2, 2.0, 4.0), 0.35, places=15)
        self.assertEqual(fade(0.8, 0.2, 2.0, 0.0), 0.8)

    def test_fade_composes(self):
        once = fade(0.9, 0.1, 3.0, 2.0)
        twice = fade(fade(0.9, 0.1, 3.0, 1.0), 0.1, 3.0, 1.0)
        self.assertAlmostEqual(once, twice, places=12)

    def test_fade_from_above_and_below(self):
        self.assertLess(fade(0.9, 0.5, 2.0, 1.0), 0.9)
        self.assertGreater(fade(0.9, 0.5, 2.0, 1.0), 0.5)
        self.assertGreater(fade(0.1, 0.5, 2.0, 1.0), 0.1)
        self.assertLess(fade(0.1, 0.5, 2.0, 1.0), 0.5)

    def test_fade_rejects_negative_hours(self):
        with self.assertRaises(ValueError):
            fade(0.5, 0.2, 2.0, -1.0)

    def test_kick_range_and_value(self):
        self.assertAlmostEqual(kick(0.5, 0.5), 0.75)
        self.assertEqual(kick(0.5, 7.0), 1.0)
        self.assertEqual(kick(0.0, 0.0), 0.0)
        for level in (0.0, 0.3, 1.0):
            for share in (0.0, 0.4, 1.0, 5.0):
                self.assertTrue(0.0 <= kick(level, share) <= 1.0)

    def test_kick_rejects_negative_share(self):
        with self.assertRaises(ValueError):
            kick(0.5, -0.01)

    def test_rating_validation(self):
        with self.assertRaises(ValueError):
            Rating(1.1, 0, 0, 0, 0, 0)
        with self.assertRaises(ValueError):
            Rating(0.5, -1.1, 0, 0, 0, 0)
        with self.assertRaises(ValueError):
            Rating(0.5, 0, 0, 0, 0, -0.1)
        Rating(0.0, -1.0, 1.0, 1.0, 1.0, 1.0)


class KickRowTests(unittest.TestCase):
    def kicks(self, r, p=None, kind="kind_1"):
        return event_kicks(r, p or person(), kind, V)

    def test_good_news_not_my_doing(self):
        self.assertEqual(self.kicks(rating(g=1.0)), {"happiness": 0.6})

    def test_good_news_by_me(self):
        k = self.kicks(rating(I=0.5, g=1.0, bs=1.0))
        self.assertEqual(set(k), {"happiness", "pride"})
        self.assertAlmostEqual(k["happiness"], 0.5)
        self.assertAlmostEqual(k["pride"], 0.5)

    def test_bad_news_wholly_other(self):
        k = self.kicks(rating(I=0.5, g=-1.0, bo=1.0))
        self.assertEqual(set(k), {"irritation", "stress"})
        self.assertAlmostEqual(k["irritation"], 0.5)
        self.assertAlmostEqual(k["stress"], 0.25)

    def test_bad_news_no_blame(self):
        k = self.kicks(rating(I=0.5, g=-1.0, bo=0.0, u=1.0))
        self.assertEqual(set(k), {"sadness", "stress"})
        self.assertAlmostEqual(k["sadness"], 0.5)
        self.assertAlmostEqual(k["stress"], 0.5)

    def test_harm_by_me_guilt_or_shame(self):
        self.assertEqual(set(self.kicks(rating(I=0.5, h=1.0, bs=1.0), person(s=0.0))), {"guilt"})
        self.assertEqual(set(self.kicks(rating(I=0.5, h=1.0, bs=1.0), person(s=1.0))), {"shame"})
        k = self.kicks(rating(I=0.5, h=1.0, bs=1.0), person(s=0.25))
        self.assertAlmostEqual(k["guilt"], 0.5 * 0.75)
        self.assertAlmostEqual(k["shame"], 0.5 * 0.25)

    def test_harm_needs_self_blame(self):
        self.assertEqual(self.kicks(rating(h=1.0, bs=0.0)), {})

    def test_neutral_event_kicks_nothing(self):
        self.assertEqual(self.kicks(rating(g=0.0)), {})

    def test_cap(self):
        k = self.kicks(rating(I=1.0, g=1.0))
        self.assertEqual(k["happiness"], V["k_max"])
        self.assertEqual(k["happiness"], 0.6)

    def test_importance_scales(self):
        self.assertAlmostEqual(self.kicks(rating(I=0.2, g=1.0))["happiness"], 0.2)

    def test_like_changes_v(self):
        self.assertAlmostEqual(self.kicks(rating(I=0.5, g=0.5), person({"k": 0.5}), "k")["happiness"], 0.5 * 0.75)
        self.assertAlmostEqual(self.kicks(rating(I=0.5, g=0.5), person({"k": -0.5}), "k")["happiness"], 0.5 * 0.25)
        # a missing kind means a like of 0
        self.assertAlmostEqual(self.kicks(rating(I=0.5, g=0.5), person({"k": 0.5}), "other")["happiness"], 0.25)

    def test_like_scales_bad_news_too(self):
        k = self.kicks(rating(I=0.5, g=-0.5, bo=0.0), person({"k": 0.5}), "k")
        self.assertAlmostEqual(k["sadness"], 0.5 * 0.75)

    def test_v_is_clipped(self):
        self.assertAlmostEqual(self.kicks(rating(I=0.5, g=0.8), person({"k": 0.5}), "k")["happiness"], 0.5)
        self.assertAlmostEqual(self.kicks(rating(I=0.5, g=-0.8), person({"k": 0.5}), "k")["sadness"], 0.5)

    def test_different_people_different_kicks(self):
        r = rating(I=0.5, g=0.5, h=1.0, bs=1.0)
        a = self.kicks(r, person({"k": 0.5}, s=0.0), "k")
        b = self.kicks(r, person({"k": -0.5}, s=1.0), "k")
        self.assertNotEqual(a, b)
        self.assertGreater(a["happiness"], b["happiness"])
        self.assertIn("guilt", a)
        self.assertIn("shame", b)


class LevelsAtSceneTests(unittest.TestCase):
    def test_no_events_gives_homes(self):
        p = person()
        out = levels_at_scene(p, [], V)
        for f in FEELINGS:
            self.assertEqual(out[f].level, p.home[f])
            self.assertIsNone(out[f].target)

    def test_worked_example(self):
        # Person: all half-lives 2 h, reactivity 1, like 0. Homes: happiness 0.55, sadness/stress/irritation 0.2,
        # guilt/shame/pride 0.
        # Event 1, 6 h before the scene, target place_1: I=0.5, g=-1, blame_other=1, u=0.
        #   v = -1, v_minus = 1. irritation row = 1 * 1 = 1, K = 0.5. stress row = 0.5 + 0 = 0.5, K = 0.25.
        #   sadness row = 1 * (1 - 1) = 0.
        #   irritation: 0.2 + 0.8 * 0.5 = 0.6. stress: 0.2 + 0.8 * 0.25 = 0.4.
        # Event 2, 2 h before the scene, target person_1: I=1, g=0.5, blame_self=1.
        #   v = 0.5. happiness row 0.5, pride row 0.5 * 1 = 0.5, K = 0.5 each.
        #   Fade from 6 h to 2 h is 4 h = two half-lives, factor 0.25:
        #     irritation: 0.2 + (0.6 - 0.2) * 0.25 = 0.3. stress: 0.2 + (0.4 - 0.2) * 0.25 = 0.25.
        #     happiness and pride stay at home (0.55, 0).
        #   Kick: happiness 0.55 + 0.45 * 0.5 = 0.775. pride 0 + 1 * 0.5 = 0.5.
        # Fade the last 2 h = one half-life, factor 0.5:
        #   irritation 0.2 + 0.1 * 0.5 = 0.25. stress 0.2 + 0.05 * 0.5 = 0.225.
        #   happiness 0.55 + 0.225 * 0.5 = 0.6625. pride 0.25.
        # sadness, guilt and shame stay at home.
        p = person()
        events = [
            Event(2.0, "kind_2", rating(I=1.0, g=0.5, bs=1.0), "person_1"),
            Event(6.0, "kind_1", rating(I=0.5, g=-1.0, bo=1.0), "place_1"),
        ]
        out = levels_at_scene(p, events, V)
        expect = {"irritation": (0.25, "place_1"), "stress": (0.225, "place_1"),
                  "happiness": (0.6625, "person_1"), "pride": (0.25, "person_1"),
                  "sadness": (0.2, None), "guilt": (0.0, None), "shame": (0.0, None)}
        for f, (level, target) in expect.items():
            self.assertAlmostEqual(out[f].level, level, places=12, msg=f)
            self.assertEqual(out[f].target, target, msg=f)

    def test_reactivity_scales_the_kick(self):
        p = person(reactivity=0.5)
        out = levels_at_scene(p, [Event(0.0, "k", rating(I=0.4, g=1.0), "x")], V)
        # K = 0.4, share = 0.5 * 0.4 = 0.2: 0.55 + 0.45 * 0.2 = 0.64
        self.assertAlmostEqual(out["happiness"].level, 0.64)

    def test_target_is_largest_remaining_contribution(self):
        p = person()
        # Older event kicks harder (0.4 at 4 h ago), newer kicks less (0.1 now). Remaining amounts:
        # older 0.4 * 0.25 = 0.1; newer jump = (1 - 0.1) * 0.1 = 0.09. The older event still counts more.
        events = [Event(4.0, "k", rating(I=0.4, g=1.0), "old"), Event(0.0, "k", rating(I=0.1, g=1.0), "new")]
        self.assertEqual(levels_at_scene(p, events, V)["happiness"].target, "old")
        # With a stronger newer event (I=0.3) its jump is 0.9 * 0.3 = 0.27, above the old 0.1, so it wins.
        events = [Event(4.0, "k", rating(I=0.4, g=1.0), "old"), Event(0.0, "k", rating(I=0.3, g=1.0), "new")]
        self.assertEqual(levels_at_scene(p, events, V)["happiness"].target, "new")

    def test_target_tie_goes_to_more_recent(self):
        # Guilt, home 0, half-life 2, reactivity 1, shame proneness 0.
        # Old event 2 h ago: I=0.4, h=1, blame_self=1 -> K=0.4, jump 0.4, still counts 0.4 * 0.5 = 0.2.
        # Fade 2 h: level 0.2. New event now: I=0.25 -> jump (1 - 0.2) * 0.25 = 0.2, counts 0.2. Tie.
        p = person(s=0.0)
        events = [Event(2.0, "k", rating(I=0.4, h=1.0, bs=1.0), "old"),
                  Event(0.0, "k", rating(I=0.25, h=1.0, bs=1.0), "new")]
        out = levels_at_scene(p, events, V)
        self.assertEqual(out["guilt"].target, "new")
        self.assertAlmostEqual(out["guilt"].level, 0.4)

    def test_tolerance_pairs_nearly_equal_amounts(self):
        # Old event counts 0.2 at the scene; the new jump is (1 - 0.2) * share with share chosen to differ by 1e-15.
        p = person(s=0.0)
        old = Event(2.0, "k", rating(I=0.4, h=1.0, bs=1.0), "old")
        new = Event(0.0, "k", rating(I=0.25 - 1e-15, h=1.0, bs=1.0), "new")
        self.assertEqual(levels_at_scene(p, [old, new], V)["guilt"].target, "new")

    def test_tolerance_does_not_chain(self):
        # Three same-time guilt kicks whose jumps are a, a - 0.9e-12 and a - 1.8e-12. The second ties the
        # first, the third is more than the tolerance below the largest, so the target is t2.
        p = Person("A", {f: 0.0 for f in FEELINGS}, {f: 2.0 for f in FEELINGS}, {f: 1.0 for f in FEELINGS}, 0.0)
        i1 = 0.2
        i2 = (0.2 - 0.9e-12) / 0.8
        level2 = i1 + (1 - i1) * i2
        i3 = (0.2 - 1.8e-12) / (1 - level2)
        events = [Event(0.0, "k", rating(I=i, h=1.0, bs=1.0), t) for i, t in ((i1, "t1"), (i2, "t2"), (i3, "t3"))]
        self.assertEqual(levels_at_scene(p, events, V)["guilt"].target, "t2")

    def test_nan_is_rejected(self):
        nan = math.nan
        with self.assertRaises(ValueError):
            Event(nan, "k", rating(), "t")
        with self.assertRaises(ValueError):
            Event(math.inf, "k", rating(), "t")
        with self.assertRaises(ValueError):
            fade(0.8, 0.2, 2.0, nan)
        with self.assertRaises(ValueError):
            fade(0.8, 0.2, nan, 1.0)
        with self.assertRaises(ValueError):
            kick(0.2, nan)
        with self.assertRaises(ValueError):
            kick(nan, 0.5)
        homes = {f: V["feelings"][f]["home"] for f in FEELINGS}
        ones = {f: 1.0 for f in FEELINGS}
        with self.assertRaises(ValueError):
            Person("A", homes, ones, {**ones, "stress": nan}, 0.5)
        with self.assertRaises(ValueError):
            Person("A", homes, {**ones, "stress": nan}, ones, 0.5)

    def test_kick_rejects_level_outside_unit(self):
        for level in (1.2, -0.3):
            with self.assertRaises(ValueError):
                kick(level, 0.5)

    def test_two_names_from_one_draws_differ(self):
        d = Draws(1)
        a = person_from_seed(d, "A", V, ("k",))
        b = person_from_seed(d, "B", V, ("k",))
        self.assertNotEqual(a.home, b.home)
        self.assertNotEqual(a.reactivity, b.reactivity)
        self.assertNotEqual(a.likes, b.likes)
        self.assertEqual(a, person_from_seed(Draws(1), "A", V, ("k",)))

    def test_event_order_in_input_does_not_matter(self):
        p = person()
        a = Event(5.0, "k", rating(I=0.5, g=-0.7, bo=0.3, u=0.4), "a")
        b = Event(1.0, "k", rating(I=0.6, g=0.9, bs=0.5), "b")
        self.assertEqual(levels_at_scene(p, [a, b], V), levels_at_scene(p, [b, a], V))

    def test_levels_stay_in_range(self):
        p = person()
        events = [Event(i * 0.1, "k", rating(I=1.0, g=1.0, bs=1.0, h=1.0), "x") for i in range(40)]
        for st in levels_at_scene(p, events, V).values():
            self.assertTrue(0.0 <= st.level <= 1.0)


if __name__ == "__main__":
    unittest.main()
