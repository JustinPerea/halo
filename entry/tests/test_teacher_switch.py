"""The teacher switch (settings.json teacher.use, run.py --teacher) and the Nebius teacher behind the budget guard.

The pipeline runs end to end with the teacher and the filter as real Nebius clients whose base_url points at the
local mock server: the Nebius prices, cap, model cap and pacing apply, and nothing leaves this machine.
"""
import contextlib
import copy
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datagen import run  # noqa: E402
from datagen.common import SETTINGS_PATH, read_json, resolve_teacher  # noqa: E402
from providers import Client, Ledger  # noqa: E402
from providers.budget import Budget, BudgetExceeded  # noqa: E402
from providers.client import load_config  # noqa: E402

SETTINGS = read_json(SETTINGS_PATH)
TEACHER = "reflection/Beam-1.0"  # Baseten, the host on record (chosen Dec 6)
NEBIUS_TEACHER = "reflection/beam"  # the same model as Nebius names it
WRITER = "zai-org/GLM-5.3"  # Baseten, the writer of the lines (chosen Dec 7)
FILTER = SETTINGS["filter"]["model"]


class SwitchTests(unittest.TestCase):
    def test_default_stays_baseten(self):
        s = resolve_teacher(SETTINGS)
        self.assertEqual((s["teacher"]["provider"], s["teacher"]["model"], s["teacher"]["use"]),
                         ("baseten", TEACHER, "baseten"))
        self.assertEqual(s["teacher"]["lines_temperature"], SETTINGS["teacher"]["lines_temperature"])
        self.assertNotIn("provider", SETTINGS["teacher"])  # the file's settings are not changed in place

    def test_writer_is_glm_on_baseten_and_banks_stay_with_beam(self):
        s = resolve_teacher(SETTINGS)
        self.assertEqual((s["teacher"]["lines_provider"], s["teacher"]["lines_model"], s["teacher"]["lines_use"]),
                         ("baseten", WRITER, "baseten_glm"))
        s = resolve_teacher(SETTINGS, "nebius")  # --teacher moves the banks only
        self.assertEqual((s["teacher"]["model"], s["teacher"]["lines_model"]), (NEBIUS_TEACHER, WRITER))
        s = resolve_teacher(SETTINGS, None, "baseten")  # --writer moves the lines only
        self.assertEqual((s["teacher"]["model"], s["teacher"]["lines_model"]), (TEACHER, TEACHER))
        no_lines_use = copy.deepcopy(SETTINGS)
        del no_lines_use["teacher"]["lines_use"]  # without lines_use the bank's host writes the lines
        self.assertEqual(resolve_teacher(no_lines_use)["teacher"]["lines_model"], TEACHER)

    def test_a_writer_equal_to_the_filter_or_unknown_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown teacher host"):
            resolve_teacher(SETTINGS, None, "openai")
        bad = copy.deepcopy(SETTINGS)
        bad["teacher"]["hosts"]["baseten_glm"]["model"] = FILTER
        with self.assertRaisesRegex(ValueError, "filter's model"):
            resolve_teacher(bad)

    def test_nebius_host(self):
        s = resolve_teacher(SETTINGS, "nebius")
        self.assertEqual((s["teacher"]["provider"], s["teacher"]["model"]), ("nebius", NEBIUS_TEACHER))

    def test_unknown_host_and_teacher_equal_to_filter_are_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown teacher host"):
            resolve_teacher(SETTINGS, "openai")
        bad = copy.deepcopy(SETTINGS)
        bad["teacher"]["hosts"]["nebius"]["model"] = FILTER
        with self.assertRaisesRegex(ValueError, "filter's model"):
            resolve_teacher(bad, "nebius")

    def test_every_host_is_priced_and_capped(self):
        cfg = load_config()
        n = cfg["providers"]["nebius"]
        for host in SETTINGS["teacher"]["hosts"].values():
            price = cfg["providers"][host["provider"]]["models"][host["model"]]
            self.assertTrue(price["source"].startswith("https://"))
        self.assertEqual((n["models"][NEBIUS_TEACHER]["input_per_m"], n["models"][NEBIUS_TEACHER]["output_per_m"]), (0.25, 1.0))
        self.assertLess(n["model_caps_usd"][NEBIUS_TEACHER], n["cap_usd"])  # a share of Nebius's cap, not on top of it
        self.assertEqual(n["cap_usd"], 75)
        self.assertNotIn(FILTER, n["model_caps_usd"])  # the filter keeps the rest
        self.assertIn("rate-limits", n["rpm_source"])


class ModelCapTests(unittest.TestCase):
    def test_teacher_share_refused_while_the_filter_still_has_room(self):
        with tempfile.TemporaryDirectory() as d:
            b = Budget(d, "nebius", 75)
            t = b.reserve(29.0, NEBIUS_TEACHER, 30)
            b.settle(t, 29.0)
            with self.assertRaisesRegex(BudgetExceeded, "model's cap of \\$30.00"):
                b.reserve(2.0, NEBIUS_TEACHER, 30)
            t = b.reserve(40.0, FILTER, None)  # the filter is held only by the partner's cap
            b.settle(t, 40.0)
            with self.assertRaisesRegex(BudgetExceeded, "cap of \\$75.00"):
                b.reserve(7.0, FILTER, None)
            st = b.state()
            self.assertEqual(st["by_model"][NEBIUS_TEACHER]["spent_usd"], 29.0)
            self.assertEqual(st["spent_usd"], 69.0)

    def test_held_reservations_count_against_the_model_cap(self):
        with tempfile.TemporaryDirectory() as d:
            b = Budget(d, "nebius", 75)
            b.reserve(20.0, NEBIUS_TEACHER, 30)
            with self.assertRaises(BudgetExceeded):
                b.reserve(11.0, NEBIUS_TEACHER, 30)

    def test_a_spend_file_from_before_the_model_caps_still_reads(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "spend-nebius.json"), "w") as f:
                json.dump({"provider": "nebius", "spent_usd": 1.5, "reserved": {}, "calls": 3,
                           "prompt_tokens": 10, "completion_tokens": 5}, f)
            b = Budget(d, "nebius", 75)
            b.settle(b.reserve(0.5, NEBIUS_TEACHER, 30), 0.5)
            st = b.state()
            self.assertEqual((st["spent_usd"], st["calls"]), (2.0, 4))
            self.assertEqual(st["by_model"][NEBIUS_TEACHER], {"spent_usd": 0.5, "calls": 1})


class NebiusTeacherPipelineTests(unittest.TestCase):
    """The mock pipeline with --teacher nebius --writer nebius: the clients are Nebius clients aimed at the local mock
    server."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.run_dir = os.path.join(cls.tmp.name, "run")
        cls.state = os.path.join(cls.tmp.name, "state")
        cls.ledger = os.path.join(cls.tmp.name, "ledger.md")
        cls.avoid = os.path.join(cls.tmp.name, "avoid.json")  # a live run needs one; this word appears nowhere
        with open(cls.avoid, "w") as fh:
            json.dump({"about": "test", "patterns": [r"(?i:\bzzqxv\b)"]}, fh)
        cls.made = []
        cfg = load_config()
        cfg["providers"]["nebius"]["requests_per_minute"] = 0  # no pacing against a local server

        @contextlib.contextmanager
        def nebius_clients(args, settings, prompts, values):
            from datagen.mock import MockModel
            from eval.judge import load_prompt
            from providers.mock_server import MockServer
            ledger = Ledger(args.ledger, args.purpose)
            try:
                with MockServer(MockModel(prompts, load_prompt(), values)) as srv:
                    t = Client(settings["teacher"]["provider"], settings["teacher"]["model"], ledger, args.state,
                               allow_paid=args.allow_paid, base_url=srv.url, config=cfg, backoff_seconds=0)
                    f = Client(settings["filter"]["provider"], settings["filter"]["model"], ledger, args.state,
                               allow_paid=args.allow_paid, base_url=srv.url, config=cfg, backoff_seconds=0)
                    cls.made += [t, f]
                    yield t, t, f
            finally:
                ledger.close()

        err = io.StringIO()
        with mock.patch.dict(os.environ, {"HALO_NEBIUS_API_KEY": "not-a-key"}), redirect_stderr(err):
            cls.rc = run.main(["--out", cls.run_dir, "--teacher", "nebius", "--writer", "nebius", "--allow-paid", "--ledger", cls.ledger,
                               "--state", cls.state, "--per-cell", "1", "--pairs", "3", "--items-max-scan", "20000",
                               "--avoid-names", cls.avoid],
                              make_clients=nebius_clients)
        cls.log = err.getvalue()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_runs_with_the_nebius_teacher(self):
        self.assertEqual(self.rc, 0, self.log[-2000:])
        self.assertIn(f"teacher (banks): Nebius Token Factory: {NEBIUS_TEACHER}; writer (lines): Nebius Token Factory: {NEBIUS_TEACHER}", self.log)
        t, f = self.made
        self.assertEqual((t.provider, t.model, t.model_cap), ("nebius", NEBIUS_TEACHER, 30))
        self.assertEqual((f.provider, f.model, f.model_cap), ("nebius", FILTER, None))
        rows = [json.loads(x) for x in open(os.path.join(self.run_dir, "dataset", "data", "train.jsonl"))]
        self.assertTrue(rows)
        self.assertEqual({r["teacher"] for r in rows}, {"Nebius Token Factory: " + NEBIUS_TEACHER})
        self.assertEqual({r["filter"] for r in rows}, {"Nebius Token Factory: " + FILTER})
        bank = read_json(os.path.join(self.run_dir, "banks", "train.json"))
        self.assertEqual(bank["provenance"]["people"]["source"], "Nebius Token Factory: " + NEBIUS_TEACHER)

    def test_spend_is_split_by_model_at_nebius_prices(self):
        st = Budget(self.state, "nebius", 75).state()
        self.assertEqual(set(st["by_model"]), {NEBIUS_TEACHER, FILTER})
        self.assertAlmostEqual(sum(m["spent_usd"] for m in st["by_model"].values()), st["spent_usd"], places=9)
        self.assertEqual(sum(m["calls"] for m in st["by_model"].values()), st["calls"])
        self.assertFalse(os.path.exists(os.path.join(self.state, "spend-baseten.json")))
        calls = [json.loads(x) for x in open(self.ledger + ".calls.jsonl")]
        price = load_config()["providers"]["nebius"]["models"][NEBIUS_TEACHER]
        teacher_calls = [c for c in calls if c.get("model") == NEBIUS_TEACHER]
        self.assertTrue(teacher_calls)
        for c in teacher_calls:
            self.assertEqual(c["provider"], "nebius")
            want = (c["prompt_tokens"] * price["input_per_m"] + c["completion_tokens"] * price["output_per_m"]) / 1e6
            self.assertAlmostEqual(c["usd"], want, places=9)

    def test_the_two_nebius_clients_share_one_pacing_clock(self):
        t, f = self.made
        self.assertIs(t._pace_shared, f._pace_shared)


if __name__ == "__main__":
    unittest.main()
