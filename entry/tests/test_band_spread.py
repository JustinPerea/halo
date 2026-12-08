import os
import subprocess
import sys
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ENTRY, "tools", "band_spread.py")


def run(*args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, SCRIPT, *args], env=env, capture_output=True,
                          text=True, check=True).stdout


class BandSpreadTests(unittest.TestCase):
    def test_identical_output_twice(self):
        a = run("--seeds", "200")
        self.assertEqual(a, run("--seeds", "200"))
        self.assertIn("seed base: 500000", a)
        self.assertIn("seeds: 200", a)
        self.assertIn("SHA-256", a)
        for title in ("Table A", "Table B", "Table C", "Table D"):
            self.assertIn(title, a)

    def test_pinned_cells(self):
        out = run("--seeds", "50")
        rows = {}
        section = None
        for line in out.splitlines():
            if line.startswith("## "):
                section = line
            elif line.startswith("| ") and section:
                rows.setdefault(section, []).append([c.strip() for c in line.strip("|").split("|")])
        table_a = next(v for k, v in rows.items() if k.startswith("## Table A"))
        header = table_a[0]
        a_home = {r[0]: dict(zip(header[1:], r[1:])) for r in table_a[1:]}
        self.assertEqual(a_home["0.2"]["0"], "0.480 mild")
        self.assertEqual(a_home["0.0"]["4"], "0.150 slight")
        table_b = next(v for k, v in rows.items() if k.startswith("## Table B") and "home 0.2" in k)
        header = table_b[0]
        b = {r[0]: dict(zip(header[1:], r[1:])) for r in table_b[1:]}
        self.assertEqual(b["4"]["0"], "0.780 strong")
        self.assertEqual(b["2"]["4"], "0.528 mild")

    def test_same_output_across_hash_seeds(self):
        outs = []
        for hs in ("0", "1234"):
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED=hs)
            outs.append(subprocess.run([sys.executable, SCRIPT, "--seeds", "100"], env=env,
                                       capture_output=True, text=True, check=True).stdout)
        self.assertEqual(outs[0], outs[1])

    def test_table_d_differs_from_c_only_in_newest_event_time(self):
        sys.path.insert(0, ENTRY)
        from feeling_notes import load_values
        from feeling_notes.rng import Draws
        import importlib.util
        spec = importlib.util.spec_from_file_location("band_spread", SCRIPT)
        bs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bs)
        values = load_values()
        zero_seen = False
        for seed in range(500000, 500060):
            n_c = Draws(seed).randint(0, 6, "mix", "n")
            zero_seen = zero_seen or n_c == 0
            # Same drawn count in both tables apart from the single event given to a zero-event seed.
            self.assertEqual(max(n_c, 1), len(self._events(bs, seed, values, True)))
            self.assertEqual(n_c, len(self._events(bs, seed, values, False)))
            c = self._events(bs, seed, values, False)
            d = self._events(bs, seed, values, True)
            for ec, ed in zip(c, d):
                self.assertEqual((ec.kind, ec.rating, ec.target), (ed.kind, ed.rating, ed.target))
            if c:
                newest = min(range(len(c)), key=lambda i: c[i].hours_before_scene)
                self.assertLessEqual(d[newest].hours_before_scene, 0.5)
                for i, (ec, ed) in enumerate(zip(c, d)):
                    if i != newest:
                        self.assertEqual(ec.hours_before_scene, ed.hours_before_scene)
        self.assertTrue(zero_seen)

    @staticmethod
    def _events(bs, seed, values, recent):
        captured = []
        original = bs.levels_at_scene
        bs.levels_at_scene = lambda person, events, vals: (captured.extend(events), original(person, events, vals))[1]
        try:
            bs.mixture_note(seed, values, recent)
        finally:
            bs.levels_at_scene = original
        return captured

    def test_seed_base_changes_output(self):
        self.assertNotEqual(run("--seeds", "200"), run("--seeds", "200", "--seed-base", "600000"))


if __name__ == "__main__":
    unittest.main()
