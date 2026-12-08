"""The spend guard (providers/spend_guard.py): refusal past $50, settle, both ledgers, fail closed, and an AST check
that every Modal call of the launcher passes through it. Nothing here touches the network or imports Modal."""
import ast
import json
import os
import sys
import tempfile
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)

from providers import budget as B  # noqa: E402
from providers import spend_guard as SG  # noqa: E402

H100 = 0.001192
ENV_KEYS = ("HALO_VIS_SPEND_DIR", "HALO_VIS_LEDGER", "HALO_PLATFORM_LEDGER")


class App:
    name = "feeling-lines-ministral"
    app_id = "ap-test1"


class GuardCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = {k: os.environ.get(k) for k in ENV_KEYS}
        self.spend = os.path.join(self.tmp.name, "spend")
        self.human = os.path.join(self.tmp.name, "ledger.md")
        self.machine = os.path.join(self.tmp.name, "platform-ledger.md")
        os.environ["HALO_VIS_SPEND_DIR"] = self.spend
        os.environ["HALO_VIS_LEDGER"] = self.human
        os.environ["HALO_PLATFORM_LEDGER"] = self.machine
        with open(self.human, "w", encoding="utf-8") as f:
            f.write("# Ledger\n\n| Date (ET) | Platform | Credit | What ran | Units | USD | Running total |\n"
                    "|---|---|---|---|---|---|---|\n| 2026-12-08 | none | none | setup | 0 | 0.00 | 0.00 |\n")

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def run_guard(self, call, timeout_s=600, gpu="H100!"):
        return SG.guarded(call, app=App(), function="train_remote", gpu=gpu, timeout_s=timeout_s,
                          purpose="unit test", code="entry/train/modal_app.py")

    def human_rows(self):
        with open(self.human, encoding="utf-8") as f:
            return [ln for ln in f.read().splitlines() if ln.startswith("| 2026") or ln.startswith("| 20")]

    def seed_spent(self, usd):
        os.makedirs(self.spend, exist_ok=True)
        with open(os.path.join(self.spend, "spend-modal.json"), "w", encoding="utf-8") as f:
            json.dump({"provider": "modal", "spent_usd": usd, "reserved": {}, "calls": 0, "prompt_tokens": 0,
                       "completion_tokens": 0, "by_model": {}, "reserved_model": {}}, f)

    def test_1_run_settles_and_writes_both_ledgers(self):
        rc = self.run_guard(lambda: {"rc": 0, "gpu_landed": "H100"})
        self.assertEqual(rc, 0)
        state = B.Budget(self.spend, "modal", SG.CAP_USD).state()
        self.assertEqual(state["reserved"], {})
        with open(self.machine + ".calls.jsonl", encoding="utf-8") as f:
            runs = [json.loads(ln) for ln in f if ln.strip()]
        self.assertEqual([r["kind"] for r in runs], ["run"])
        rows = self.human_rows()
        self.assertEqual(len(rows), 2)  # the seeded setup row and one new row
        new = rows[-1]
        self.assertIn("Modal", new)
        self.assertEqual(new.rstrip(" |").split("|")[-1].strip(), "%.2f" % state["spent_usd"])

    def test_2_refuses_past_the_cap_before_the_call(self):
        self.seed_spent(49.99)
        ran = []
        with self.assertRaises(B.BudgetExceeded):
            self.run_guard(lambda: ran.append(1) or 0, timeout_s=600)
        self.assertEqual(ran, [])
        self.assertFalse(os.path.exists(self.machine + ".calls.jsonl"))
        self.assertEqual(len(self.human_rows()), 1)
        self.assertAlmostEqual(600 * H100, 0.7152, places=4)

    def test_3_ledger_off_fails_closed(self):
        os.environ["HALO_PLATFORM_LEDGER"] = "off"
        ran = []
        with self.assertRaises(SG.SpendGuardError):
            self.run_guard(lambda: ran.append(1) or 0)
        self.assertEqual(ran, [])

    def test_4_a_raising_call_settles_and_reraises(self):
        def boom():
            raise RuntimeError("container died")
        with self.assertRaises(RuntimeError):
            self.run_guard(boom)
        self.assertEqual(B.Budget(self.spend, "modal", SG.CAP_USD).state()["reserved"], {})
        with open(self.machine + ".calls.jsonl", encoding="utf-8") as f:
            row = json.loads(f.readline())
        self.assertTrue(row["status"].startswith("error"))
        self.assertIn("error", self.human_rows()[-1])

    def test_5_adjust_adds_spend_and_respects_the_cap(self):
        SG.adjust(0.25, "billing reconcile")
        self.assertAlmostEqual(B.Budget(self.spend, "modal", SG.CAP_USD).state()["spent_usd"], 0.25)
        self.assertEqual(len(self.human_rows()), 2)
        with self.assertRaises(B.BudgetExceeded):
            SG.adjust(50.0, "too much")

    def test_cap_is_fixed(self):
        self.assertEqual(SG.CAP_USD, 50.0)


class LauncherAst(unittest.TestCase):
    """modal_app.py is parsed, never imported (it needs Modal)."""

    @classmethod
    def setUpClass(cls):
        path = os.path.join(ENTRY, "train", "modal_app.py")
        with open(path, encoding="utf-8") as f:
            cls.tree = ast.parse(f.read())

    def test_6a_every_function_timeout_reads_the_table(self):
        n = 0
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for dec in node.decorator_list:
                if (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "function"
                        and isinstance(dec.func.value, ast.Name) and dec.func.value.id == "app"):
                    n += 1
                    kws = {k.arg: k.value for k in dec.keywords}
                    t = kws.get("timeout")
                    self.assertIsInstance(t, ast.Subscript, f"{node.name}: timeout is not a TIMEOUTS lookup")
                    self.assertEqual(t.value.id, "TIMEOUTS")
                    self.assertEqual(t.slice.value, node.name)
        self.assertGreaterEqual(n, 10)

    def test_6b_table_names_defined_functions(self):
        table = None
        for node in self.tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TIMEOUTS"
                                                    for t in node.targets):
                table = node.value
        self.assertIsInstance(table, ast.Dict)
        defined = {n.name for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef)}
        for key in table.keys:
            self.assertIn(key.value, defined)

    def test_6c_recorded_goes_through_the_guard(self):
        fn = next(n for n in self.tree.body if isinstance(n, ast.FunctionDef) and n.name == "_recorded")
        guarded = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                   and c.func.attr == "guarded"]
        self.assertTrue(guarded, "_recorded does not call spend_guard.guarded")
        inside = {id(n) for g in guarded for n in ast.walk(g)}
        remotes = [c for n in ast.walk(self.tree) for c in [n]
                   if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "remote"]
        self.assertTrue(remotes)
        for c in remotes:
            self.assertIn(id(c), inside, f"a .remote() call at line {c.lineno} is outside spend_guard.guarded")


if __name__ == "__main__":
    unittest.main()
