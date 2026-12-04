import os
import subprocess
import sys
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)

from feeling_notes import load_values  # noqa: E402
from feeling_notes.feelings import person_from_seed  # noqa: E402
from feeling_notes.rng import Draws  # noqa: E402

SNIPPET = (
    "import sys; sys.path.insert(0, sys.argv[1]);"
    "from feeling_notes import load_values;"
    "from feeling_notes.feelings import person_from_seed;"
    "from feeling_notes.rng import Draws;"
    "print(repr(person_from_seed(Draws(42), 'person_1', load_values(), ('kind_1', 'kind_2'))))"
)


class RngTests(unittest.TestCase):
    def test_same_seed_and_path(self):
        self.assertEqual(Draws(7).uniform(0, 1, "a", 1), Draws(7).uniform(0, 1, "a", 1))

    def test_different_paths_differ(self):
        d = Draws(7)
        self.assertNotEqual(d.uniform(0, 1, "a"), d.uniform(0, 1, "b"))
        self.assertNotEqual(d.uniform(0, 1, "a", 1), d.uniform(0, 1, "a", 2))

    def test_different_seeds_differ(self):
        self.assertNotEqual(Draws(1).uniform(0, 1, "a"), Draws(2).uniform(0, 1, "a"))

    def test_call_order_does_not_matter(self):
        d1, d2 = Draws(3), Draws(3)
        d1.uniform(0, 1, "x")
        self.assertEqual(d1.uniform(0, 1, "y"), d2.uniform(0, 1, "y"))

    def test_person_stays_inside_spread(self):
        v = load_values()
        p = person_from_seed(Draws(5), "person_1", v, ("kind_1",))
        for f in p.home:
            self.assertTrue(0.0 <= p.home[f] <= 0.9)
            self.assertTrue(0.6 <= p.reactivity[f] <= 1.4)
            self.assertTrue(1.0 <= p.half_life_hours[f] <= 4.0)
        self.assertTrue(-0.5 <= p.likes["kind_1"] <= 0.5)

    def test_person_same_under_other_hash_seed(self):
        outs = set()
        for hs in ("0", "1", "12345"):
            env = dict(os.environ, PYTHONHASHSEED=hs, PYTHONDONTWRITEBYTECODE="1")
            r = subprocess.run([sys.executable, "-c", SNIPPET, ENTRY], env=env,
                               capture_output=True, text=True, check=True)
            outs.add(r.stdout)
        self.assertEqual(len(outs), 1)
        here = repr(person_from_seed(Draws(42), "person_1", load_values(), ("kind_1", "kind_2")))
        self.assertEqual(outs.pop().strip(), here)


if __name__ == "__main__":
    unittest.main()
