import copy
import hashlib
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fixture_bank import ENTRY, make_bank  # noqa: E402,F401

from eval import judge  # noqa: E402
from feeling_notes import load_values  # noqa: E402
from feeling_notes.bank import validate  # noqa: E402
from feeling_notes.overlap import bank_overlap, note_content, scene_overlap, scene_parts  # noqa: E402
from feeling_notes.scenes import scene_from_seed  # noqa: E402
from feeling_notes.splits import PARTITION_OF, check_splits, ranges  # noqa: E402


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.values = load_values()

    def test_shipped_ranges_are_sound(self):
        self.assertEqual(check_splits(self.values), [])

    def test_shipped_ranges_are_the_fixed_ones(self):
        # Changing a range moves every item drawn from it; this test makes that a visible decision.
        want = {"explore": (500000, 600000, "any"), "train": (1000000, 2000000, "train"),
                "dev": (2000000, 2100000, "train"), "eval": (3000000, 3100000, "heldout"),
                "fresh": (4000000, 5000000, "heldout"), "pilot": (9000000, 9100000, "pilot")}
        self.assertEqual(ranges(self.values), want)

    def test_overlapping_ranges_are_reported(self):
        v = copy.deepcopy(self.values)
        v["splits"]["dev"]["start"] = 1999999
        self.assertTrue(any("'dev' and 'train' overlap" in p for p in check_splits(v)))

    def test_entry_range_into_pilot_is_reported(self):
        v = copy.deepcopy(self.values)
        v["splits"]["fresh"]["end"] = 9000001
        self.assertTrue(any("pilot" in p for p in check_splits(v)))

    def test_wrong_partition_is_reported(self):
        v = copy.deepcopy(self.values)
        v["splits"]["eval"]["partition"] = "train"
        self.assertTrue(any("'eval' must read" in p for p in check_splits(v)))

    def test_judge_wording_is_the_frozen_one(self):
        wording = json.dumps(judge.load_prompt(), sort_keys=True, ensure_ascii=False).encode("utf-8")
        self.assertTrue(hashlib.sha256(wording).hexdigest().startswith("62c3f96e1ca3"))


class OverlapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.values = load_values()
        cls.train = validate(make_bank("north", "train"), cls.values)
        cls.held = validate(make_bank("south", "heldout"), cls.values)
        cls.train_scenes = [scene_from_seed(s, "train", cls.train, cls.values) for s in range(1000000, 1000200)]
        cls.eval_scenes = [scene_from_seed(s, "eval", cls.held, cls.values) for s in range(3000000, 3000200)]
        cls.dev_scenes = [scene_from_seed(s, "dev", cls.train, cls.values) for s in range(2000000, 2000200)]

    def test_disjoint_banks_share_no_exact_string(self):
        r = bank_overlap(self.train, self.held)
        self.assertEqual(r["exact"], 0)

    def test_near_duplicates_are_found(self):
        # The fixture banks differ only in their tag word, so their strings are near copies of each other.
        r = bank_overlap(self.train, self.held)
        self.assertGreater(r["near"], 0)

    def test_same_bank_is_all_exact(self):
        r = bank_overlap(self.train, self.train)
        self.assertEqual(r["exact"], r["strings_a"])

    def test_cross_side_scenes_share_only_strength_patterns(self):
        r = scene_overlap(self.train_scenes, self.train, self.eval_scenes, self.held, self.values)
        for part, count in r["sharing_part"].items():
            if part != "strengths":
                self.assertEqual(count, 0, part)
        self.assertEqual(r["sharing_all_parts"], 0)
        self.assertEqual(r["note_content_near"], 0)

    def test_same_side_scenes_share_parts(self):
        r = scene_overlap(self.train_scenes, self.train, self.dev_scenes, self.train, self.values)
        self.assertEqual(r["sharing_part"]["speaker"], len(self.train_scenes))

    def test_empty_parts_never_match(self):
        empty = [s for s in self.train_scenes if not s.memories]
        self.assertTrue(empty, "the fixture should give some scene with no events")
        r = scene_overlap(empty, self.train, empty, self.train, self.values)
        self.assertEqual(r["sharing_part"]["event_kinds"], 0)

    def test_note_content_leaves_out_template_and_feelings(self):
        s = next(x for x in self.train_scenes if x.memories)
        text = note_content(s, self.train, self.values)
        for heading in self.train["headings"].values():
            self.assertNotIn(heading + "\n", text + "\n")
        for word in self.train["band_words"].values():
            self.assertNotIn(word, text)
        self.assertTrue(any(m in text for m in s.memories), text)  # v2 shows the causes' memories, v1 the newest

    def test_parts_are_text_not_ids(self):
        p = scene_parts(self.train_scenes[0], self.values)
        self.assertIn("north", p["speaker"])


if __name__ == "__main__":
    unittest.main()
