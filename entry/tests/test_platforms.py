"""The writeup's Platforms used section (submission/platforms.py): figures from ledger records, refusals for a
platform it would hide or a code link the fork does not hold."""
import copy
import json
import os
import sys
import tempfile
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)
from submission import platforms  # noqa: E402

SHIPPED_SPEC = json.load(open(platforms.SPEC_PATH))
# The shipped spec describes Modal only (this entry used no other partner); the tests still cover how token platforms
# and an audit render, with fixture entries beside the shipped Modal one.
SPEC = copy.deepcopy(SHIPPED_SPEC)
SPEC["partners"] += [
    {"key": "baseten", "ledger": "baseten", "name": "Baseten (Model APIs)", "what": "Wrote the text.",
     "code": ["entry/datagen/", "entry/providers/client.py"]},
    {"key": "nebius", "ledger": "nebius", "name": "Nebius Token Factory", "what": "Filtered the text.",
     "code": ["entry/datagen/filter.py", "entry/providers/client.py"]},
    {"key": "white-circle", "ledger": "whitecircle", "name": "White Circle",
     "what": "An audit, not a reward. Nothing in training read its results, and it was not used as an RL reward.",
     "code": ["entry/datagen/"]}]
SETTINGS = json.load(open(platforms.SETTINGS_PATH))
TRACKS = ["modal", "baseten", "nebius", "white-circle"]


APP = "app-a"


def tok(provider, n=1, pt=100, ct=50, usd=0.01, reasoning=None):
    r = {"provider": provider, "model": "m", "prompt_tokens": pt, "completion_tokens": ct, "usd": usd,
         "status": "ok", "time": "2026-12-05T10:00:00Z", "purpose": "p", "app_name": APP}
    if reasoning is not None:
        r["reasoning_tokens"] = reasoning
    return [dict(r) for _ in range(n)]


def run(app, code, seconds=3600, usd=4.0, billed=None, gpu="H100!", app_name=APP):
    out = [{"kind": "run", "provider": "modal", "app_id": app, "app_name": app_name, "function": "f", "gpu": gpu,
            "gpu_count": 1, "gpu_landed": "NVIDIA H100 80GB HBM3 (from the run's log)", "gpu_requested": gpu,
            "seconds": seconds, "started": "2026-12-07T22:00:00Z", "status": "ok", "usd": usd, "purpose": "p",
            "code": code}]
    if billed is not None:
        out.append({"kind": "billing", "provider": "modal", "app_id": app, "app_name": app_name, "day": "2026-12-07",
                    "first_seen": "2026-12-07T22:00:00Z", "billed_usd": billed, "gpu_seconds": seconds,
                    "gpu_types": ["H100"], "gpu_landed": None, "purpose": "p", "code": code})
    return out


def records():
    return (tok("baseten", 3, reasoning=10) + tok("nebius", 2) + tok("whitecircle", 4, pt=0, ct=0, usd=0.0025)
            + run("ap-1", "entry/train/modal_app.py", billed=4.5)
            + run("ap-2", "pilot/modal_amendment1.py", seconds=1800, usd=2.0, billed=2.5))


class Fork(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fork = self.tmp.name
        for p in ("entry/train/modal_app.py", "entry/providers/client.py",
                  "entry/datagen/filter.py", "pilot/modal_amendment1.py"):
            os.makedirs(os.path.dirname(os.path.join(self.fork, p)), exist_ok=True)
            open(os.path.join(self.fork, p), "w").close()
        for d in ("entry/datagen",):
            os.makedirs(os.path.join(self.fork, d), exist_ok=True)

    def tearDown(self):
        self.tmp.cleanup()

    def render(self, spec=SPEC, tracks=TRACKS, recs=None):
        return platforms.render(spec, tracks, records() if recs is None else recs, fork=self.fork)

    def test_figures_from_the_records(self):
        md = self.render()
        self.assertIn("### Modal (best-use track `modal`)", md)
        self.assertIn("2 apps with 2 recorded runs; 1.50 GPU-hours, $7.00 billed by the platform.", md)
        self.assertIn("1 apps ($2.50, 0.50 GPU-hours) ran code that is not in this fork: 1 ran "
                      "`pilot/modal_amendment1.py`", md)
        self.assertIn("GPUs requested: H100; GPUs the runs reported: H100 80GB HBM3.", md)
        self.assertIn("3 calls; 300 input and 150 output tokens (30 of them reasoning); about $0.03", md)
        self.assertIn("4 policy checks; about $0.01 at listed prices.", md)
        self.assertIn("as of 2026-12-07", md)

    def test_white_circle_is_an_audit_not_a_reward(self):
        md = self.render()
        wc = md.split("### White Circle", 1)[1].split("###", 1)[0]
        self.assertIn("An audit, not a reward.", wc)
        self.assertIn("not used as an RL reward", wc)

    def test_estimate_named_when_a_run_has_no_bill(self):
        recs = records()[:-1]  # drop ap-2's billing record
        self.assertIn("else the estimate from listed prices", self.render(recs=recs))

    def test_untracked_partner_has_no_track_label(self):
        md = self.render(tracks=["modal"])
        self.assertIn("### Baseten (Model APIs)\n", md)
        self.assertNotIn("track `baseten`", md)

    def test_records_of_another_app_are_left_out_of_every_figure(self):
        other = run("ap-9", "entry/train/modal_app.py", seconds=36000, usd=50.0, billed=60.0, app_name="app-b")
        for r in tok("baseten", 5, pt=9000, ct=9000, usd=3.0):
            other.append(dict(r, app_name="app-b"))
        mixed = platforms.only_apps(records() + other, [APP])
        self.assertEqual(mixed, records())
        self.assertEqual(self.render(recs=mixed), self.render())
        self.assertNotIn("60.00", self.render(recs=mixed))
        everything = self.render(recs=records() + other)
        self.assertIn("3 apps", everything)  # the unfiltered ledger would count the other app
        self.assertNotIn("3 apps", self.render(recs=mixed))
        self.assertEqual(platforms.only_apps(records() + other, [APP, "app-b"]), records() + other)

    def test_a_record_with_no_app_name_belongs_to_no_app(self):
        bare = [{k: v for k, v in r.items() if k != "app_name"} for r in tok("baseten", 2)]
        self.assertEqual(platforms.only_apps(bare, [APP]), [])

    def test_refuses_a_track_whose_platform_has_no_record(self):
        recs = [r for r in records() if r["provider"] != "nebius"]
        with self.assertRaisesRegex(platforms.PlatformsError, r"\['nebius'\].*no record"):
            self.render(recs=recs)
        self.render(recs=recs, tracks=["modal", "baseten", "white-circle"])  # untracked: no record needed

    def test_refuses_a_track_with_no_entry(self):
        spec = copy.deepcopy(SPEC)
        spec["partners"] = [p for p in spec["partners"] if p["key"] != "nebius"]
        with self.assertRaisesRegex(platforms.PlatformsError, "nebius"):
            self.render(spec=spec)

    def test_refuses_an_unknown_key(self):
        spec = copy.deepcopy(SPEC)
        spec["partners"][3]["key"] = "whitecircle"
        with self.assertRaisesRegex(platforms.PlatformsError, "unknown partner keys"):
            self.render(spec=spec, tracks=[])

    def test_refuses_a_provider_it_would_hide(self):
        with self.assertRaisesRegex(platforms.PlatformsError, "openrouter"):
            self.render(recs=records() + tok("openrouter"))

    def test_refuses_a_code_link_outside_entry(self):
        spec = copy.deepcopy(SPEC)
        spec["partners"][0]["code"].append("pilot/modal_amendment1.py")
        with self.assertRaisesRegex(platforms.PlatformsError, "not under entry/"):
            self.render(spec=spec)

    def test_refuses_a_missing_code_link(self):
        os.remove(os.path.join(self.fork, "entry/providers/client.py"))
        with self.assertRaisesRegex(platforms.PlatformsError, "client.py"):
            self.render()


class Ledger(unittest.TestCase):
    """The rendered Modal dollar total equals the human ledger's running total to the cent."""

    def test_main_total_matches_the_ledger_running_total(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ledger.md")
            recs = (run("ap-1", "entry/train/modal_app.py", usd=0.29, billed=0.3, app_name="mine")
                    + run("ap-2", "entry/train/modal_app.py", usd=0.6, billed=0.65, app_name="mine")
                    + run("ap-3", "entry/train/modal_app.py", usd=9.0, billed=9.5, app_name="not-mine"))
            with open(path + ".calls.jsonl", "w") as f:
                f.write("\n".join(json.dumps(r) for r in recs) + "\n")
            with open(path, "w") as f:
                f.write("| Date | Provider | Credit | Purpose | Seconds | Cost | Running |\n|---|---|---|---|---|---|---|\n"
                        "| 2026-12-08 | Modal | contest credit | a | 1 s | 0.30 | 0.30 |\n"
                        "| 2026-12-08 | Modal | contest credit | b | 1 s | 0.65 | 0.95 |\n")
            out = os.path.join(d, "section.md")
            self.assertEqual(platforms.main(["--ledger", path, "--app", "mine", "--out", out]), 0)
            text = open(out).read()
            rows = [x for x in open(path).read().splitlines() if x.startswith("|")]
            running = rows[-1].split("|")[-2].strip()
            self.assertEqual(running, "0.95")
            self.assertIn(f"${running} billed", text)
            self.assertNotIn("9.50", text)
            self.assertEqual(platforms.main(["--ledger", path, "--app", "nothing", "--out", out]), 1)
            with self.assertRaises(SystemExit):
                platforms.main(["--ledger", path, "--out", out])  # --app is required


class Shipped(unittest.TestCase):
    def test_spec_covers_the_chosen_tracks(self):
        keys = [p["key"] for p in SHIPPED_SPEC["partners"]]
        for t in SETTINGS["partner_tracks"] or []:
            self.assertIn(t, keys)

    def test_shipped_code_links_exist(self):
        fork = os.path.dirname(ENTRY)
        for p in SHIPPED_SPEC["partners"]:
            for c in p["code"]:
                self.assertTrue(platforms.in_entry(c, fork), c)

    def test_modal_is_the_only_partner_and_no_other_service_is_claimed(self):
        self.assertEqual(SETTINGS["partner_tracks"], ["modal"])
        self.assertEqual([p["key"] for p in SHIPPED_SPEC["partners"]], ["modal"])
        text = (SETTINGS["partner_used"] or "") + json.dumps(SHIPPED_SPEC)
        for name in ("Baseten", "Nebius", "White Circle"):
            self.assertNotIn(name, text)


if __name__ == "__main__":
    unittest.main()
