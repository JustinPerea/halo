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
# The shipped spec has no White Circle entry (this entry is not in that track); the tests still cover how one renders.
SPEC = copy.deepcopy(SHIPPED_SPEC)
SPEC["partners"].append({
    "key": "white-circle", "ledger": "whitecircle", "name": "White Circle",
    "what": "An audit, not a reward. Nothing in training read its results, and it was not used as an RL reward.",
    "code": ["entry/datagen/"]})
SETTINGS = json.load(open(platforms.SETTINGS_PATH))
TRACKS = ["modal", "baseten", "nebius", "white-circle"]


def tok(provider, n=1, pt=100, ct=50, usd=0.01, reasoning=None):
    r = {"provider": provider, "model": "m", "prompt_tokens": pt, "completion_tokens": ct, "usd": usd,
         "status": "ok", "time": "2026-12-05T10:00:00Z", "purpose": "p"}
    if reasoning is not None:
        r["reasoning_tokens"] = reasoning
    return [dict(r) for _ in range(n)]


def run(app, code, seconds=3600, usd=4.0, billed=None, gpu="H100!"):
    out = [{"kind": "run", "provider": "modal", "app_id": app, "app_name": "a", "function": "f", "gpu": gpu,
            "gpu_count": 1, "gpu_landed": "NVIDIA H100 80GB HBM3 (from the run's log)", "gpu_requested": gpu,
            "seconds": seconds, "started": "2026-12-07T22:00:00Z", "status": "ok", "usd": usd, "purpose": "p",
            "code": code}]
    if billed is not None:
        out.append({"kind": "billing", "provider": "modal", "app_id": app, "app_name": "a", "day": "2026-12-07",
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

    def test_partner_used_calls_white_circle_an_audit(self):
        used = SETTINGS["partner_used"] or ""
        self.assertIn("White Circle: an audit only, not an RL reward", used)


if __name__ == "__main__":
    unittest.main()
