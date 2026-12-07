import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fixture_bank import make_bank  # noqa: E402

from feeling_notes import load_values, v1_values  # noqa: E402
from feeling_notes.feelings import FEELINGS, Event, Person, Rating, person_from_seed  # noqa: E402
from feeling_notes.rng import Draws  # noqa: E402
from feeling_notes.scenes import (Scene, levels, namespace_range, noted, pair_from_seed,  # noqa: E402
                                  scene_from_seed, words)

V = v1_values(load_values())  # these tests pin the v1 note (values.json "note" switches on v2)
BANK = make_bank("north", "pilot")
SEED = 9000002


def hand_scene(events, home=0.2, reactivity=1.0, half_life=2.0):
    person = Person("hand", {f: home for f in FEELINGS}, {f: half_life for f in FEELINGS},
                    {f: reactivity for f in FEELINGS}, 0.5, {})
    sp, li = BANK["people"][0], BANK["people"][1]
    return Scene(seed=1, namespace="pilot", speaker=sp, listener=li, place=BANK["places"][0],
                 topic=BANK["topics"][0], person=person, events=tuple(events),
                 memories=tuple("m" for _ in events), names={"x": "Xavier"})


class NamespaceTests(unittest.TestCase):
    def test_ranges_from_values(self):
        self.assertEqual(namespace_range("explore", V), (500000, 600000))
        self.assertEqual(namespace_range("train", V), (1000000, 2000000))
        self.assertEqual(namespace_range("dev", V), (2000000, 2100000))
        self.assertEqual(namespace_range("eval", V), (3000000, 3100000))
        self.assertEqual(namespace_range("fresh", V), (4000000, 5000000))
        self.assertEqual(namespace_range("pilot", V), (9000000, 9100000))

    def test_seed_outside_range_is_refused(self):
        for seed in (8999999, 9100000, 0):
            with self.assertRaises(ValueError):
                scene_from_seed(seed, "pilot", BANK, V)
        scene_from_seed(9000000, "pilot", BANK, V)
        scene_from_seed(9099999, "pilot", BANK, V)

    def test_unknown_namespace_is_refused(self):
        with self.assertRaises(ValueError):
            scene_from_seed(1, "nowhere", BANK, V)
        with self.assertRaises(ValueError):
            scene_from_seed(1, "about", BANK, V)

    def test_partition_must_match(self):
        cases = {"train": ("heldout", 1000000), "dev": ("pilot", 2000000), "eval": ("train", 3000000),
                 "fresh": ("train", 4000000), "pilot": ("heldout", 9000000)}
        for ns, (wrong, seed) in cases.items():
            with self.assertRaises(ValueError, msg=ns) as cm:
                scene_from_seed(seed, ns, make_bank("north", wrong), V)
            self.assertIn("needs a", str(cm.exception))
        right = {"train": "train", "dev": "train", "eval": "heldout", "fresh": "heldout", "pilot": "pilot"}
        for ns, part in right.items():
            scene_from_seed(namespace_range(ns, V)[0], ns, make_bank("north", part), V)

    def test_explore_takes_any_partition(self):
        for part in ("train", "heldout", "pilot"):
            scene_from_seed(500000, "explore", make_bank("north", part), V)


class SceneDrawTests(unittest.TestCase):
    def test_people_place_topic_follow_the_draw_paths(self):
        d = Draws(SEED)
        sp, li = d.sample(BANK["people"], 2, "scene", "people")
        s = scene_from_seed(SEED, "pilot", BANK, V)
        self.assertEqual((s.speaker["id"], s.listener["id"]), (sp["id"], li["id"]))
        self.assertEqual(s.place, d.choice(BANK["places"], "scene", "place"))
        self.assertEqual(s.topic, d.choice(BANK["topics"], "scene", "topic"))
        expected = person_from_seed(d, sp["id"], V, kinds=[k["id"] for k in BANK["kinds"]])
        self.assertEqual(s.person, expected)
        self.assertNotEqual(s.speaker["id"], s.listener["id"])

    def test_pinned_scene(self):
        s = scene_from_seed(SEED, "pilot", BANK, V)
        self.assertEqual((s.speaker["name"], s.listener["name"]), ("Corvo North", "Delia North"))
        self.assertEqual((s.place["id"], s.topic["id"]), ("pl0x", "t3x"))
        self.assertEqual([e.kind for e in s.events], ["own_c", "harm_b"])
        self.assertEqual([e.target for e in s.events], [None, "p4x"])
        self.assertEqual(list(s.memories), ["A north eleventh thing occurred.",
                                            "A north thirteenth thing occurred with Evander North."])
        self.assertAlmostEqual(s.events[0].hours_before_scene, 0.5037, places=4)
        self.assertEqual(noted(s, V), [("stress", "mild", None), ("guilt", "mild", "p4x"),
                                       ("sadness", "mild", None), ("shame", "slight", "p4x")])
        self.assertEqual(scene_from_seed(9000001, "pilot", BANK, V).events, ())

    def test_same_seed_same_scene_whatever_came_before(self):
        a = scene_from_seed(9000100, "pilot", BANK, V)
        for s in range(9000000, 9000030):
            scene_from_seed(s, "pilot", BANK, V)
        self.assertEqual(a, scene_from_seed(9000100, "pilot", BANK, V))

    def test_event_structure(self):
        counts = set()
        for seed in range(9000000, 9000400):
            s = scene_from_seed(seed, "pilot", BANK, V)
            counts.add(len(s.events))
            hours = [e.hours_before_scene for e in s.events]
            self.assertEqual(hours, sorted(hours, reverse=True))  # oldest first
            self.assertTrue(all(h >= 0 for h in hours))
            self.assertLessEqual(len(s.events), 15)
            kinds = {k["id"]: k for k in BANK["kinds"]}
            for e, m in zip(s.events, s.memories):
                k = kinds[e.kind]
                if k["about"] == "other":
                    self.assertIsNotNone(e.target)
                    self.assertNotEqual(e.target, s.speaker["id"])
                    self.assertIn(s.names[e.target], m)
                else:
                    self.assertIsNone(e.target)
                self.assertNotIn("{", m)
        self.assertIn(0, counts)
        self.assertTrue(max(counts) >= 5)

    def test_a_repeated_kind_takes_an_unused_sentence_while_one_is_left(self):
        # Each kind in the test bank has two sentences. Wherever a kind (with the same person) comes up
        # twice in a scene, its two memories differ; only a third repeat can read the same as an earlier one.
        checked = 0
        lo, _ = namespace_range("pilot", V)
        for seed in range(lo, lo + 400):
            s = scene_from_seed(seed, "pilot", BANK, V)
            seen = {}
            for e, m in zip(s.events, s.memories):
                key = (e.kind, e.target)
                seen.setdefault(key, []).append(m)
            for key, told in seen.items():
                if len(told) >= 2:
                    checked += 1
                    self.assertNotEqual(told[0], told[1], (seed, key))
        self.assertGreater(checked, 20)

    def test_none_target_draw_is_redrawn_among_people(self):
        # A kind about another person that draws "none" is redrawn between listener and other, so the
        # listener's share is L + N * L / (L + O) = 0.35 + 0.2 * 0.35 / 0.8 = 0.4375, not the plain 0.35.
        tw = V["scene_spread"]["target_weights"]
        expect = tw["listener"] + tw["none"] * tw["listener"] / (tw["listener"] + tw["other"])
        kinds = {k["id"]: k for k in BANK["kinds"]}
        hits = total = 0
        for seed in range(9000000, 9002000):
            s = scene_from_seed(seed, "pilot", BANK, V)
            for e in s.events:
                if kinds[e.kind]["about"] == "other":
                    total += 1
                    hits += e.target == s.listener["id"]
        self.assertGreater(total, 3000)
        self.assertAlmostEqual(hits / total, expect, delta=0.03)
        self.assertGreater(hits / total, tw["listener"] + 0.05)

    def test_episodes_cluster(self):
        # Within one episode the gaps are 2 to 20 minutes, so some neighbours sit close together.
        close = 0
        for seed in range(9000000, 9000200):
            h = [e.hours_before_scene for e in scene_from_seed(seed, "pilot", BANK, V).events]
            close += sum(1 for a, b in zip(h, h[1:]) if (a - b) * 60 <= 20.0001)
        self.assertGreater(close, 100)


class WordsTests(unittest.TestCase):
    def test_hand_computed_levels_and_words(self):
        # One event now: irritation K = 1 * 1 * 1 = 0.6 -> 0.2 + 0.8 * 0.6 = 0.68 (strength 0.48, mild).
        # Stress K = 1 * 1 * (0.5 + 0.5 * 0) = 0.5 -> 0.2 + 0.8 * 0.5 = 0.60 (strength 0.40, mild).
        ev = Event(0.0, "k", Rating(1.0, -1.0, 0.0, 1.0, 0.0, 0.0), "x")
        s = hand_scene([ev])
        st = levels(s, V)
        self.assertAlmostEqual(st["irritation"].level, 0.68)
        self.assertAlmostEqual(st["stress"].level, 0.60)
        self.assertEqual(st["irritation"].target, "x")
        self.assertEqual(words(s, V), {"happiness": "none", "sadness": "none", "stress": "mild",
                                       "irritation": "mild", "guilt": "none", "shame": "none", "pride": "none"})
        self.assertEqual(noted(s, V), [("irritation", "mild", "x"), ("stress", "mild", "x")])

    def test_fade_moves_a_word_down(self):
        # Two hours later (one half-life) irritation strength 0.24 -> slight.
        ev = Event(2.0, "k", Rating(1.0, -1.0, 0.0, 1.0, 0.0, 0.0), "x")
        s = hand_scene([ev])
        self.assertAlmostEqual(levels(s, V)["irritation"].level, 0.2 + 0.48 * 0.5)
        self.assertEqual(words(s, V)["irritation"], "slight")


class PairTests(unittest.TestCase):
    def test_pair_shares_everything_but_reactivity(self):
        found = 0
        for seed in range(9000000, 9000100):
            pair = pair_from_seed(seed, "pilot", BANK, V)
            if pair is None:
                continue
            found += 1
            low, high = pair
            for field in ("seed", "speaker", "listener", "place", "topic", "events", "memories", "names"):
                self.assertEqual(getattr(low, field), getattr(high, field))
            r = V["person_spread"]["reactivity"]
            self.assertEqual(set(low.person.reactivity.values()), {r["lo"]})
            self.assertEqual(set(high.person.reactivity.values()), {r["hi"]})
            self.assertEqual(low.person.home, high.person.home)
            self.assertEqual(low.person.half_life_hours, high.person.half_life_hours)
            self.assertNotEqual(noted(low, V), noted(high, V))
        self.assertGreater(found, 20)

    def test_no_events_gives_no_pair(self):
        self.assertIsNone(pair_from_seed(9000001, "pilot", BANK, V))

    def test_pair_refuses_wrong_namespace(self):
        with self.assertRaises(ValueError):
            pair_from_seed(1, "pilot", BANK, V)


if __name__ == "__main__":
    unittest.main()
