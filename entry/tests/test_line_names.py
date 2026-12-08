"""eval/line_names.py: lines that open with the listener's full name (report only)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.line_names import full_name_openers, opens_with_full_name  # noqa: E402


class OpensWithFullName(unittest.TestCase):
    def test_counts_the_full_name_at_the_start_only(self):
        self.assertTrue(opens_with_full_name("Clara Dunn, the tap's shared.", "Clara Dunn"))
        self.assertTrue(opens_with_full_name('"clara dunn — share it."', "Clara Dunn"))
        self.assertFalse(opens_with_full_name("Clara, the tap's shared.", "Clara Dunn"))
        self.assertFalse(opens_with_full_name("The tap's shared, Clara Dunn.", "Clara Dunn"))
        self.assertFalse(opens_with_full_name("Clara Dunnes left early.", "Clara Dunn"))
        self.assertFalse(opens_with_full_name("Clara Dunn's tap.", "Clara Dunn"))

    def test_share_over_lines_whose_item_names_a_listener(self):
        items = [{"item_id": "a", "listener": "Ben Torres"}, {"item_id": "b", "listener": "Ben Torres"},
                 {"item_id": "c"}]
        lines = [{"item_id": "a", "line": "Ben Torres, wait."}, {"item_id": "b", "line": "Wait, Ben."},
                 {"item_id": "c", "line": "Wait."}]
        self.assertEqual(full_name_openers(items, lines), {"lines": 2, "opens_with_full_name": 1, "share": 0.5})


if __name__ == "__main__":
    unittest.main()
