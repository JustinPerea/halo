"""eval/dev_items.py: dev pairs read the training bank only, and draw from the dev seeds."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import dev_items, run_eval  # noqa: E402
from feeling_notes import load_values  # noqa: E402


class DevItems(unittest.TestCase):
    def test_the_held_out_bank_is_refused(self):
        settings = run_eval.read_json(run_eval.SETTINGS_PATH)
        with self.assertRaisesRegex(ValueError, "training bank"):
            dev_items.dev_items({"partition": "heldout"}, load_values(), settings, 3)

    def test_only_the_dev_namespace_is_drawn(self):
        seen = []

        def fake_make_items(bank, values, counts, namespaces=run_eval.NAMESPACES):
            seen.append((namespaces, counts))
            return [], {}

        real = dev_items.make_items
        dev_items.make_items = fake_make_items
        try:
            dev_items.dev_items({"partition": "train"}, load_values(), run_eval.read_json(run_eval.SETTINGS_PATH), 7)
        finally:
            dev_items.make_items = real
        (namespaces, counts), = seen
        self.assertEqual(namespaces, ("dev",))
        self.assertEqual(counts["dev"], 7)
        self.assertNotIn("eval", counts)
        self.assertNotIn("fresh", counts)
        lo, hi = load_values()["splits"]["dev"]["start"], load_values()["splits"]["dev"]["end"]
        self.assertLess(lo, hi)


if __name__ == "__main__":
    unittest.main()
