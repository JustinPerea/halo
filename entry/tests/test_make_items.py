import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fixture_bank import ENTRY, make_bank  # noqa: E402

SCRIPT = os.path.join(ENTRY, "tools", "make_items.py")
FIELDS = ["item_id", "seed", "namespace", "speaker", "listener", "feelings", "noted", "strongest", "chosen_for",
          "pair_id", "pair_side", "messages"]
BANDS = ("none", "slight", "mild", "moderate", "strong")
QUOTAS = [[None, "none", 2], ["sadness", "mild", 2], ["guilt", "strong", 1]]


def run(args, hashseed="0", check=True):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED=hashseed)
    return subprocess.run([sys.executable, SCRIPT, *args], env=env, capture_output=True, text=True, check=check)


class MakeItemsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.bank = os.path.join(cls.tmp.name, "bank.json")
        cls.quotas = os.path.join(cls.tmp.name, "quotas.json")
        with open(cls.bank, "w", encoding="utf-8") as fh:
            json.dump(make_bank("north", "pilot"), fh)
        with open(cls.quotas, "w", encoding="utf-8") as fh:
            json.dump(QUOTAS, fh)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def args(self, out, *extra):
        return ["--namespace", "pilot", "--bank", self.bank, "--quota-file", self.quotas, "--out", out, *extra]

    def lines(self, out):
        with open(out, "rb") as fh:
            raw = fh.read()
        return raw, [json.loads(x) for x in raw.decode("utf-8").splitlines()]

    def test_same_bytes_across_hash_seeds(self):
        outs = []
        for hs, name in (("0", "a.jsonl"), ("1234", "b.jsonl")):
            out = os.path.join(self.tmp.name, name)
            run(self.args(out, "--pairs", "4"), hashseed=hs)
            outs.append(self.lines(out)[0])
        self.assertEqual(outs[0], outs[1])
        self.assertGreater(len(outs[0]), 1000)

    def test_fields_and_values(self):
        out = os.path.join(self.tmp.name, "c.jsonl")
        proc = run(self.args(out, "--pairs", "3"))
        _, items = self.lines(out)
        self.assertEqual(len(items), 5 + 6)
        self.assertIn("scanned", proc.stderr)
        self.assertEqual(proc.stdout, "")
        singles, paired = items[:5], items[5:]
        for it in items:
            self.assertEqual(list(it), FIELDS)
            self.assertEqual(it["namespace"], "pilot")
            self.assertTrue(9000000 <= it["seed"] < 9100000)
            self.assertEqual(sorted(it["feelings"]), sorted(["happiness", "sadness", "stress", "irritation",
                                                            "guilt", "shame", "pride"]))
            self.assertTrue(set(it["feelings"].values()) <= set(BANDS))
            for f, b, t in it["noted"]:
                self.assertEqual(it["feelings"][f], b)
                self.assertTrue(t is None or isinstance(t, str))
            self.assertEqual(it["strongest"], it["noted"][0][:2] if it["noted"] else None)
            self.assertEqual([m["role"] for m in it["messages"]], ["system", "user"])
            text = json.dumps({k: v for k, v in it.items() if k not in ("seed", "item_id", "pair_id")})
            self.assertIsNone(re.search(r"\d", text), text)
        self.assertEqual([it["chosen_for"] for it in singles],
                         [[None, "none"], [None, "none"], ["sadness", "mild"], ["sadness", "mild"],
                          ["guilt", "strong"]])
        self.assertEqual([it["seed"] for it in singles], [9000001, 9000003, 9000008, 9000009, 9000187])
        self.assertEqual(singles[0]["strongest"], None)
        self.assertEqual(singles[0]["feelings"]["stress"], "none")
        self.assertEqual(singles[2]["strongest"], ["sadness", "mild"])
        self.assertEqual(singles[4]["strongest"], ["guilt", "strong"])
        self.assertTrue(all(it["pair_id"] is None and it["pair_side"] is None for it in singles))
        for low, high in zip(paired[0::2], paired[1::2]):
            self.assertEqual((low["pair_side"], high["pair_side"]), ("low", "high"))
            self.assertEqual(low["pair_id"], high["pair_id"])
            self.assertEqual(low["seed"], high["seed"])
            self.assertEqual(low["chosen_for"], [None, "pair"])
            self.assertNotEqual(low["noted"], high["noted"])
            self.assertEqual(low["messages"][0], high["messages"][0])

    def test_pair_seeds_do_not_reuse_single_seeds(self):
        out = os.path.join(self.tmp.name, "d.jsonl")
        run(self.args(out, "--pairs", "10"))
        _, items = self.lines(out)
        singles = {it["seed"] for it in items if it["pair_id"] is None}
        pairs = {it["seed"] for it in items if it["pair_id"] is not None}
        self.assertFalse(singles & pairs)
        self.assertEqual(len(pairs), 10)

    def test_start_seed_and_feelings_per_note(self):
        first = os.path.join(self.tmp.name, "s1.jsonl")
        run(self.args(first))
        _, a = self.lines(first)
        later = max(it["seed"] for it in a) + 1
        second = os.path.join(self.tmp.name, "s2.jsonl")
        run(self.args(second, "--start", str(later)))
        _, b = self.lines(second)
        self.assertEqual(len(b), len(a))
        self.assertTrue(all(it["seed"] >= later for it in b))
        third = os.path.join(self.tmp.name, "s3.jsonl")
        run(self.args(third, "--start", str(later), "--max-in-note", "1"))
        _, c = self.lines(third)
        # the cell a scene fills is its strongest feeling, so the same seeds are chosen; only the note is shorter
        self.assertEqual([it["seed"] for it in c], [it["seed"] for it in b])
        self.assertEqual([it["strongest"] for it in c], [it["strongest"] for it in b])
        self.assertTrue(any(len(it["noted"]) > 1 for it in b))
        self.assertTrue(all(len(it["noted"]) <= 1 for it in c))

        feel_heading = json.load(open(self.bank))["headings"]["feel"]

        def feeling_rows(item):  # the note's feelings section: its heading, then one row per feeling
            block = next(b for b in item["messages"][1]["content"].split("\n\n") if b.startswith(feel_heading + "\n"))
            return block.split("\n")[1:]

        for short, full in zip(c, b):
            self.assertEqual(len(feeling_rows(full)), max(1, len(full["noted"])))
            self.assertEqual(len(feeling_rows(short)), 1)
            self.assertEqual(feeling_rows(short)[0], feeling_rows(full)[0])  # the strongest feeling's row stays
        p = run(self.args(third, "--max-in-note", "0"), check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("at least 1", p.stderr)
        p = run(self.args(third, "--start", "5"), check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("outside namespace", p.stderr)

    def test_per_cell_and_errors(self):
        out = os.path.join(self.tmp.name, "e.jsonl")
        # happiness can never be strong or moderate under the stated home value, so --per-cell leaves those
        # two cells out and says so
        p = run(["--namespace", "pilot", "--bank", self.bank, "--per-cell", "1", "--out", out,
                 "--max-scan", "3000"], check=False)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("left out", p.stderr)
        self.assertIn("happiness moderate, happiness strong", p.stderr)
        with open(out, encoding="utf-8") as fh:
            cells = [tuple(json.loads(line)["chosen_for"]) for line in fh]
        self.assertEqual(len(cells), 27)
        self.assertEqual(len(set(cells)), 27)
        self.assertNotIn(("happiness", "moderate"), cells)
        # a quota file that asks for such a cell is refused with the reason
        q = os.path.join(self.tmp.name, "q.json")
        with open(q, "w", encoding="utf-8") as fh:
            json.dump([["happiness", "strong", 1]], fh)
        p = run(["--namespace", "pilot", "--bank", self.bank, "--quota-file", q, "--out", out], check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("out of reach", p.stderr)
        p = run(["--namespace", "fresh", "--bank", self.bank, "--per-cell", "1", "--out", out], check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("needs a", p.stderr)
        p = run(["--namespace", "pilot", "--bank", self.bank, "--out", out], check=False)
        self.assertNotEqual(p.returncode, 0)

    def test_bad_input_gives_a_one_line_error_and_no_output(self):
        out = os.path.join(self.tmp.name, "bad.jsonl")
        bad = os.path.join(self.tmp.name, "bad_quota.json")
        for rows in ([[["a"], "mild", 1]], [["sadness", "mild", "x"]], [["sadness", "mild", -1]],
                     [["sadness", "mild", True]], [["sadness", 5, 1]], [["nope", "mild", 1]], [["sadness"]]):
            with open(bad, "w", encoding="utf-8") as fh:
                json.dump(rows, fh)
            p = run(["--namespace", "pilot", "--bank", self.bank, "--quota-file", bad, "--out", out], check=False)
            self.assertEqual(p.returncode, 2, rows)
            self.assertNotIn("Traceback", p.stderr, rows)
            self.assertTrue(p.stderr.startswith("make_items: error:"), p.stderr)
            self.assertFalse(os.path.exists(out), rows)
        p = run(["--namespace", "fresh", "--bank", self.bank, "--quota-file", self.quotas, "--out", out],
                check=False)
        self.assertEqual(p.returncode, 2)
        self.assertNotIn("Traceback", p.stderr)

    def test_item_line_refuses_a_banned_word_in_the_note(self):
        from feeling_notes import load_values
        from feeling_notes.bank import load_bank
        from feeling_notes.scenes import scene_from_seed
        sys.path.insert(0, os.path.join(ENTRY, "tools"))
        import make_items
        values = load_values()
        bank = load_bank(self.bank, values)
        scene = scene_from_seed(9000000, "pilot", bank, values)
        make_items.item_line(scene, bank, values, [None, "none"])  # fine as built
        # Slip a banned word in after validation: the writer must still refuse the line. Every note shows a care.
        scene.speaker["cares"][:] = ["a level of trust"]
        with self.assertRaises(ValueError) as cm:
            make_items.item_line(scene, bank, values, [None, "none"])
        self.assertIn("level", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
