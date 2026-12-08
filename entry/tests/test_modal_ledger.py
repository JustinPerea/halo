"""Modal runs in the platform ledger: the recorder (providers/modal_runs.py), the billing reconcile and the totals
(providers/modal_billing.py, providers/ledger.py). Nothing here touches the network or Modal: the billing report
is a made-up copy of the CLI's JSON, and the "app" is a stand-in with an app id."""
import ast
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest import mock

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)

from cards import fill_cards  # noqa: E402
from providers import Ledger  # noqa: E402
from providers import ledger as L  # noqa: E402
from providers import modal_billing as MB  # noqa: E402
from providers import modal_runs as MR  # noqa: E402
from providers.client import load_config  # noqa: E402

H100 = 0.001192


class FakeApp:
    name = "feeling-lines-sft"

    def __init__(self, app_id="ap-run1"):
        self.app_id = app_id


class Clock:
    """Each call moves 100 seconds on."""

    def __init__(self, t=1_764_870_000.0):
        self.t = t - 100

    def __call__(self):
        self.t += 100
        return self.t


def report(*rows):
    return [{"object_id": a, "description": n, "environment": "main", "interval_start": t, "resource": r,
             "cost": c} for a, n, t, r, c in rows]


def runs(path):
    return [r for r in L.read_calls(path) if r.get("kind") == "run"]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "ledger.md")

    def tearDown(self):
        self.tmp.cleanup()

    def rec(self, call, app=None, gpu="H100", function="smoke_remote", purpose="smoke run s1"):
        return MR.recorded(call, app=app or FakeApp(), function=function, gpu=gpu, purpose=purpose,
                           code="entry/train/modal_app.py", path=self.path, clock=Clock())


class RecorderTests(Base):
    def test_a_successful_run_writes_one_row(self):
        self.assertEqual(self.rec(lambda: 0), 0)
        [r] = runs(self.path)
        self.assertEqual((r["provider"], r["app_id"], r["app_name"], r["function"], r["gpu"], r["gpu_count"]),
                         ("modal", "ap-run1", "feeling-lines-sft", "smoke_remote", "H100", 1))
        self.assertEqual((r["seconds"], r["status"], r["purpose"]), (100.0, "ok", "smoke run s1"))
        self.assertAlmostEqual(r["usd"], 100 * H100, places=6)
        text = open(self.path).read()
        self.assertIn("| `ap-run1` feeling-lines-sft | smoke_remote | 1x H100 requested; landed: unknown | 0.028 h | - | $0.1192 | "
                      "- | ok |", text)

    def test_a_failed_run_writes_its_row_and_still_fails(self):
        with self.assertRaises(RuntimeError):
            self.rec(lambda: (_ for _ in ()).throw(RuntimeError("container died")))
        self.assertEqual(self.rec(lambda: 3, function="train_remote"), 3)
        a, b = runs(self.path)
        self.assertEqual((a["status"], b["status"]), ("error: RuntimeError", "exit 3"))
        self.assertIn("| failed |", open(self.path).read())

    def test_gpu_count_and_cpu_only(self):
        self.rec(lambda: 0, gpu="B200:2", app=FakeApp("ap-b"))
        self.rec(lambda: 0, gpu=None, app=FakeApp("ap-c"), function="check_train_image")
        b, c = runs(self.path)
        self.assertEqual((b["gpu"], b["gpu_count"]), ("B200", 2))
        self.assertAlmostEqual(b["usd"], 200 * 0.002081, places=6)
        self.assertEqual((c["gpu"], c["gpu_count"], c["usd"]), (None, 0, 0.0))

    def test_a_failing_ledger_write_does_not_fail_the_run(self):
        err = io.StringIO()
        with mock.patch.object(L, "add_record", side_effect=OSError("disk full")), redirect_stderr(err):
            self.assertEqual(self.rec(lambda: 0), 0)
            with self.assertRaises(ValueError):  # the run's own exception still comes through
                self.rec(lambda: (_ for _ in ()).throw(ValueError("bad input")))
        self.assertIn("warning: platform ledger: OSError: disk full; the run carries on", err.getvalue())
        self.assertFalse(os.path.exists(self.path))

    def test_an_unwritable_path_and_a_broken_app_only_warn(self):
        blocker = os.path.join(self.tmp.name, "file")
        open(blocker, "w").close()

        class NoId:
            name = "x"

            @property
            def app_id(self):
                raise RuntimeError("not running")
        err = io.StringIO()
        with redirect_stderr(err):
            r = MR.recorded(lambda: 0, app=NoId(), function="f", gpu="H100", purpose="p", code="c",
                            path=os.path.join(blocker, "ledger.md"), clock=Clock())
        self.assertEqual(r, 0)
        self.assertIn("warning: platform ledger", err.getvalue())

    def test_ledger_path_from_the_environment(self):
        with mock.patch.dict(os.environ, {MR.LEDGER_ENV: "off"}):
            self.assertIsNone(MR.ledger_path())
            self.assertIsNone(MR.record(app_id="a", app_name="n", function="f", gpu=None, started=0, seconds=1,
                                        status="ok", purpose="p", code="c"))
        with mock.patch.dict(os.environ, {MR.LEDGER_ENV: self.path}):
            self.assertEqual(MR.ledger_path(), self.path)
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch.object(MR, "DEFAULT_LEDGER", MR.Path(self.tmp.name) / "notes" / "ledger.md"):
                self.assertIsNone(MR.ledger_path())  # no notes folder beside the entry folder: record nothing
                os.mkdir(os.path.join(self.tmp.name, "notes"))
                self.assertEqual(MR.ledger_path(), os.path.join(self.tmp.name, "notes", "ledger.md"))

    def test_runs_that_end_together_all_reach_the_block(self):
        import threading
        ts = [threading.Thread(target=self.rec, args=(lambda: 0,), kwargs={"app": FakeApp(f"ap-t{i}")})
              for i in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        text = open(self.path).read()
        self.assertEqual(sum(f"`ap-t{i}`" in text for i in range(8)), 8)

    def test_prices_are_listed_with_source_and_date(self):
        m = load_config()["compute"]["modal"]
        self.assertEqual(m["gpu_usd_per_second"], {"H100": 0.001192, "H200": 0.001386, "B200": 0.002081,
                                                   "B300": 0.002497})
        self.assertEqual((m["source"], m["read"]), ("https://modal.com/pricing", "2026-12-05"))
        self.assertNotIn("modal", load_config()["providers"])  # the token partners' checks stay as they were


class LandedGpuTests(Base):
    def test_the_landed_gpu_is_recorded_and_the_exit_code_passes_on(self):
        rc = self.rec(lambda: {"rc": 0, "gpu_landed": "NVIDIA H100 80GB HBM3"}, gpu="H100!")
        self.assertEqual(rc, 0)
        self.assertEqual(self.rec(lambda: {"rc": 2, "gpu_landed": "NVIDIA H200"}, app=FakeApp("ap-2")), 2)
        a, b = runs(self.path)
        self.assertEqual((a["gpu"], a["gpu_requested"], a["gpu_landed"], a["status"]),
                         ("H100", "H100!", "NVIDIA H100 80GB HBM3", "ok"))
        self.assertAlmostEqual(a["usd"], 100 * H100, places=6)  # the "!" keeps H100's price
        self.assertEqual((b["gpu_landed"], b["status"]), ("NVIDIA H200", "exit 2"))
        self.assertIn("| 1x H100 requested; landed: NVIDIA H100 80GB HBM3 |", open(self.path).read())

    def test_a_failed_or_old_style_run_lands_unknown(self):
        with self.assertRaises(RuntimeError):
            self.rec(lambda: (_ for _ in ()).throw(RuntimeError("x")))
        self.rec(lambda: 0, app=FakeApp("ap-2"), gpu=None)
        a, b = runs(self.path)
        self.assertEqual((a["gpu_landed"], b["gpu_landed"]), ("unknown", None))

    def test_reconcile_takes_the_landed_gpu_from_the_notes(self):
        rep = report(("ap-k", "feeling-lines-blackwell-check", "2026-12-05T15:00:00", "B200", "1.1007385"))
        res = MB.reconcile(self.path, rep, {"ap-k": {"purpose": "Blackwell check", "landed": "NVIDIA B200"}})
        [r] = res["records"]
        self.assertEqual((r["gpu_types"], r["gpu_landed"], r["code"]),
                         (["B200"], "NVIDIA B200", "entry/train/modal_blackwell.py"))
        self.assertAlmostEqual(r["gpu_seconds"], 1.1007385 / 0.002081, places=0)
        self.assertIn("| B200 requested; landed: NVIDIA B200 |", open(self.path).read())


def gpu_requests(path):
    """Every gpu= a Modal function in the file asks for, with module-level constants resolved."""
    tree = ast.parse(open(path).read())
    consts = {t.id: n.value.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
              for t in n.targets if isinstance(t, ast.Name)}
    out = []
    for node in ast.walk(tree):  # the @app.function(...) decorators
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "function":
            for k in node.keywords:
                if k.arg == "gpu":
                    v = k.value
                    out.append(v.value if isinstance(v, ast.Constant) else consts.get(getattr(v, "id", None), "?"))
    return out


class GpuPinTests(unittest.TestCase):
    """The manifest declares one H100 and the judges rerun on the declared setup, so no function may be moved to
    another GPU type. "H100!" forbids Modal's automatic H200 upgrade; "B200" is exact, and "B200+" would allow a
    B300 (modal.com/docs/guide/gpu, read 2026-12-05)."""

    def test_every_modal_app_gpu_is_pinned(self):
        gpus = gpu_requests(os.path.join(ENTRY, "train", "modal_app.py"))
        self.assertGreaterEqual(len(gpus), 6)
        self.assertEqual(set(gpus), {"H100!"})

    def test_the_blackwell_check_asks_for_an_exact_b200(self):
        path = os.path.join(ENTRY, "train", "modal_blackwell.py")
        if not os.path.exists(path):
            self.skipTest("modal_blackwell.py is not in this tree")
        gpus = gpu_requests(path)
        self.assertTrue(gpus)
        self.assertEqual(set(gpus), {"B200"})


class TokenTableTests(Base):
    def test_token_rows_stay_in_the_token_table_and_cards_read_only_them(self):
        led = Ledger(self.path, "teacher run")
        led.call("baseten", "zai-org/GLM-5.3-Flash", 100, 20, 0.5, "ok")
        led.close()
        self.rec(lambda: 0)
        led.call("baseten", "zai-org/GLM-5.3-Flash", 10, 2, 0.25, "ok")
        led.close()
        text = open(self.path).read()
        head, block = text.split(L.BLOCK_START)
        self.assertEqual(head.count("| baseten | `zai-org/GLM-5.3-Flash` |"), 2)  # both above the block
        self.assertNotIn("| baseten | `zai-org", block)
        self.assertEqual(text.count(L.BLOCK_START), 1)
        self.assertTrue(text.rstrip().endswith(L.BLOCK_END))
        out = fill_cards.ledger_table(self.path, None)
        self.assertIn("| baseten | `zai-org/GLM-5.3-Flash` | 2 | 110 | 22 | 0.75 |", out)
        self.assertNotIn("modal", out)

    def test_a_ledger_without_the_block_reads_as_before(self):
        led = Ledger(self.path, "p")
        led.call("mock", "m", 1, 1, 0.0, "ok")
        led.close()
        self.assertEqual(open(self.path).read(), L.INTRO + L.HEADER + open(self.path).read().split(L.HEADER)[1])
        self.assertNotIn(L.BLOCK_START, open(self.path).read())


class ReconcileTests(Base):
    REPORT = report(("ap-run1", "feeling-lines-sft", "2026-12-04T18:00:00", "H100", "0.2384"),
                    ("ap-run1", "feeling-lines-sft", "2026-12-04T18:00:00", "CPU", "0.01"),
                    ("ap-run1", "feeling-lines-sft", "2026-12-04T19:00:00", "Memory", "0.002"),
                    ("ap-other", "halo-pilot-amendment1", "2026-12-04T17:00:00", "CPU", "0.0165"),
                    ("ap-ghost", "feeling-lines-sft", "2026-12-04T16:00:00", "CPU", "0.0002"))

    def test_matched_by_app_id(self):
        self.rec(lambda: 0, purpose="smoke run s1: 5 steps")
        res = MB.reconcile(self.path, self.REPORT)
        self.assertEqual(res["matched"], ["ap-run1"])
        [b] = [r for r in res["records"] if r["app_id"] == "ap-run1"]
        self.assertEqual((b["purpose"], b["purpose_source"], b["code"]), ("smoke run s1: 5 steps", "ledger run",
                                                                           "entry/train/modal_app.py"))
        self.assertAlmostEqual(b["billed_usd"], 0.2504, places=6)
        self.assertEqual(b["resources"], {"CPU": 0.01, "H100": 0.2384, "Memory": 0.002})
        self.assertEqual((b["gpu_types"], b["gpu_seconds"]), (["H100"], 200.0))
        row = [x for x in open(self.path) if "`ap-run1`" in x]
        self.assertEqual(len(row), 1)  # the billed cost sits on the run's own row
        self.assertIn("| 0.028 h | 0.056 h | $0.1192 | $0.2504 | ok | smoke run s1: 5 steps |", row[0])

    def test_unknown_app_and_purposes_from_notes(self):
        res = MB.reconcile(self.path, self.REPORT, {"ap-other": {"purpose": "pilot work: prefetch"}})
        self.assertEqual((res["from_notes"], sorted(res["unknown"])), (["ap-other"], ["ap-ghost", "ap-run1"]))
        by = {r["app_id"]: r for r in res["records"]}
        self.assertEqual((by["ap-ghost"]["purpose"], by["ap-ghost"]["purpose_source"]), (MB.UNKNOWN, "unknown"))
        self.assertEqual(by["ap-other"]["code"], "pilot/modal_amendment1.py")
        text = open(self.path).read()
        self.assertIn("2026-12-04 16:00 (first billed hour) | modal | `ap-ghost` feeling-lines-sft | - | CPU only |",
                      text)
        self.assertIn(f"| billing only | {MB.UNKNOWN} |", text)

    def test_a_guessed_purpose_still_counts_as_unknown(self):
        res = MB.reconcile(self.path, self.REPORT, {"ap-ghost": {"purpose": MB.UNKNOWN + " (likely an image check)"}})
        self.assertIn("ap-ghost", res["unknown"])
        [g] = [r for r in res["records"] if r["app_id"] == "ap-ghost"]
        self.assertEqual((g["purpose_source"], g["purpose"]), ("unknown", MB.UNKNOWN + " (likely an image check)"))

    def test_a_rerun_adds_nothing_and_totals_add_up(self):
        self.rec(lambda: 0)
        MB.reconcile(self.path, self.REPORT)
        again = MB.reconcile(self.path, self.REPORT)
        self.assertEqual((again["records"], len(again["skipped"])), ([], 3))
        t = L.totals(L.read_calls(self.path))["modal"]
        self.assertEqual((t["apps"], t["runs"]), (3, 1))
        self.assertAlmostEqual(t["billed_usd"], 0.2504 + 0.0165 + 0.0002, places=6)
        self.assertAlmostEqual(t["gpu_hours_billed"], 200 / 3600, places=6)
        self.assertEqual(t["code"], ["entry/train/modal_app.py", "pilot/modal_amendment1.py"])

    def test_fetch_runs_the_cli_without_a_key_on_its_command_line(self):
        seen = {}

        def fake_run(cmd, **kw):
            seen["cmd"] = cmd
            return subprocess.CompletedProcess(cmd, 0, json.dumps(self.REPORT), "")
        self.assertEqual(MB.fetch_report("2026-12-04", "2026-12-05", "modal", run=fake_run), self.REPORT)
        self.assertEqual(seen["cmd"], ["modal", "billing", "report", "--start", "2026-12-04", "--end", "2026-12-05",
                                       "--resolution", "h", "--json", "--show-resources"])
        with self.assertRaisesRegex(RuntimeError, "exited 1: no token"):
            MB.fetch_report("a", "b", run=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "no token"))

    def test_main_reconciles_a_saved_report_and_prints_the_summary(self):
        rep = os.path.join(self.tmp.name, "report.json")
        json.dump(self.REPORT, open(rep, "w"))
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            self.assertEqual(MB.main(["reconcile", "--report", rep, "--ledger", self.path]), 0)
            self.assertEqual(MB.main(["summary", "--ledger", self.path]), 0)
        summary = json.loads(out.getvalue()[out.getvalue().rindex("\n{") + 1:])
        self.assertAlmostEqual(summary["modal"]["billed_usd"], 0.2671, places=6)


if __name__ == "__main__":
    unittest.main()
