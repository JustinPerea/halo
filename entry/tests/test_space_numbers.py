"""space/build_numbers.py: numbers.json from fixture run files, each figure re-read from its source."""
import json
import os
import sys
import tempfile
import unittest
from functools import reduce
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "space"))
sys.path.insert(0, HERE)
import build_numbers as bn  # noqa: E402
from eval import judge_check  # noqa: E402
import local_paths  # noqa: E402
import fixture_numbers as fx  # noqa: E402


def walk(node, found):
    if isinstance(node, dict):
        if "value" in node:
            found.append(node)
        else:
            for v in node.values():
                walk(v, found)
    elif isinstance(node, list):
        for v in node:
            walk(v, found)
    return found


ROOT = None


def reread(source):
    """An independent reader of a source (dot path, integer list indices)."""
    files = source.get("files") or [source["file"]]
    vals = []
    for f in files:
        with open(os.path.join(ROOT, f)) as fh:
            obj = json.load(fh)
        vals.append(obj if source["field"] == "" else reduce(lambda d, k: d[int(k)] if isinstance(d, list) else d[k], source["field"].split("."), obj))
    op = source.get("op")
    if op is None:
        return vals[0]
    if op == "pluck":
        return [row[source["key"]] for row in vals[0]]
    if op in ("max_of", "min_of"):
        return (max if op == "max_of" else min)(row[source["key"]] for row in vals[0])
    if op == "mean":
        return round(sum(vals) / len(vals), 4)
    if op == "any":
        return any(vals)
    if op == "len":
        return len(vals[0])
    return sum(1 for x in vals[0] if str(x).startswith(source["prefix"]))


class NumbersCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = self.tmp.name
        self.export = os.path.join(self.t, "export")
        schema = {"N": 9, "counts": {"train": 3, "base": 2, "tuned": 2, "checkpoint": 2}, **fx.schema_extras()}
        fx.put(os.path.join(self.export, "schema.json"), schema)
        with open(os.path.join(self.export, "ids.json"), "wb") as f:
            f.write(fx.ids_json())
        self.opts = fx.write_runs(self.t)
        self.out = os.path.join(self.t, "numbers.json")
        global ROOT
        ROOT = self.t

    def build(self, **over):
        o = {**self.opts, **over}
        return bn.build(self.export, o["runs"], o["pin"], o["hub"], o["choice"], o["projection_meta"], self.out, o["judge_check"], self.t,
                        loss=o["loss"])


class BuildTests(NumbersCase):
    def test_the_loss_block_holds_every_logged_step_and_its_extremes(self):
        loss = self.build()["loss"]
        self.assertEqual(loss["steps"]["value"], [row["step"] for row in fx.LOSS])
        self.assertEqual(loss["values"]["value"], [row["loss"] for row in fx.LOSS])
        self.assertEqual(loss["steps"]["display"], f"{len(fx.LOSS)} logged steps")
        self.assertEqual((loss["highest"]["value"], loss["highest"]["display"]), (3.25, "3.25"))
        self.assertEqual((loss["lowest"]["value"], loss["lowest"]["display"]), (1.5, "1.50"))

    def test_logged_steps_that_do_not_rise_are_refused(self):
        for rows in ([fx.LOSS[1], fx.LOSS[0], fx.LOSS[2]], [fx.LOSS[0], fx.LOSS[0], fx.LOSS[2]]):
            bad = fx.put(os.path.join(self.t, "bad_loss.json"), rows)
            with self.assertRaisesRegex(bn.NumbersError, "strictly rising"):
                self.build(loss=bad)

    def test_the_judge_block_is_the_judge_checks_tag_and_note(self):
        judge = self.build()["judge"]
        self.assertEqual(judge, {"tag": judge_check.judge_tag(fx.JUDGE_CHECK), "note": judge_check.judge_limitation(fx.JUDGE_CHECK)})
        self.assertEqual(judge["tag"], "judge not validated")
        self.assertEqual(judge_check.judge_tag(dict(fx.JUDGE_CHECK, verdict="PASS")), "judge validated")

    def test_means_per_seed_scores_and_general_rows_with_the_drop(self):
        n = self.build()
        tuned = n["scores"]["tuned"]["eval"]
        self.assertEqual((tuned["mean"]["value"], tuned["mean"]["display"]), (0.83, "0.8300"))
        self.assertEqual([s["score"]["value"] for s in tuned["seeds"]], [0.82, 0.84])
        self.assertEqual(tuned["seeds"][0]["interval"]["display"], "[0.7000, 0.9400]")
        self.assertEqual(n["scores"]["base"]["fresh"]["mean"]["value"], 0.69)
        row = n["general"][0]
        self.assertEqual((row["set"]["display"], row["base"]["value"], row["adapter"]["value"], row["delta"]["display"]),
                         ("IFEval", 0.525, 0.275, "-0.2500"))
        self.assertEqual([d["display"] for d in row["deltas"]], ["-0.2500", "-0.2500"])
        self.assertTrue(row["drop"]["value"])
        self.assertFalse(n["general"][1]["drop"]["value"])
        self.assertEqual(n["items"]["eval"]["value"], 2)
        self.assertEqual(n["items"]["fresh"]["value"], 1)
        self.assertEqual(n["items"]["subset"]["value"], 2)
        self.assertEqual(n["lines_seed"]["value"], 0)

    def test_every_figure_has_a_source_and_re_reading_it_gives_the_value(self):
        figs = walk(self.build(), [])
        self.assertGreaterEqual(len(figs), 60)
        for f in figs:
            self.assertEqual(set(f), {"value", "display", "source"}, f)
            self.assertEqual(reread(f["source"]), f["value"], f["source"])
        with open(self.out) as fh:
            self.assertEqual(walk(json.load(fh), []), figs)

    def test_no_source_or_value_carries_a_local_path(self):
        nums = self.build()
        text = json.dumps(nums)
        for bad in (*local_paths.local_path_markers(), self.t):
            self.assertNotIn(bad, text)
        for f in walk(nums, []):
            for name in f["source"].get("files") or [f["source"]["file"]]:
                self.assertFalse(os.path.isabs(name) or name.startswith("~"), name)

    def test_each_fixed_prefix_is_refused_in_numbers_json(self):
        for marker in local_paths.FIXED_MARKERS:
            with mock.patch.object(bn, "count", lambda v, m=marker: m + "x"):
                with self.assertRaisesRegex(bn.NumbersError, "local path"):
                    self.build()

    def test_a_source_outside_the_run_root_is_refused(self):
        with self.assertRaisesRegex(bn.NumbersError, "outside the run root"):
            bn.build(self.export, self.opts["runs"], self.opts["pin"], self.opts["hub"], self.opts["choice"],
                     self.opts["projection_meta"], self.out, self.opts["judge_check"], os.path.join(self.t, "export"))

    def test_display_strings_are_the_stated_formats_and_value_keeps_the_whole_hash(self):
        n = self.build()
        self.assertEqual(n["dataset"]["sha256"]["value"], "2" * 64)
        self.assertEqual(n["dataset"]["sha256"]["display"], "2" * 12)
        self.assertEqual(n["dataset"]["revision"]["value"], "1" * 40)
        self.assertEqual((n["dataset"]["repo"]["value"], n["dataset"]["rows"]["display"]), ("owner/dataset", "7"))
        self.assertEqual((n["models"]["adapter"]["value"], n["models"]["adapter_commit"]["display"], n["models"]["adapter_checkpoint"]["value"]),
                         ("owner/adapter", "3" * 12, 16))
        self.assertEqual((n["positions"]["fit"]["value"], n["positions"]["neighbours"]["value"], n["positions"]["metric"]["value"]), (11, 30, "cosine"))
        self.assertEqual(n["models"]["base"]["value"], fx.BASE_MODEL[0])

    def test_the_judge_clause_is_the_run_time_clause_and_equals_the_schema(self):
        n = self.build()
        self.assertEqual(n["judge_clause"], fx.judge_status())
        self.assertNotIn("provisional", n["judge_clause"])
        with open(os.path.join(self.export, "schema.json")) as f:
            self.assertEqual(n["judge_clause"], json.load(f)["judge"]["status"])

    def test_a_schema_clause_that_differs_is_refused(self):
        path = os.path.join(self.export, "schema.json")
        with open(path) as f:
            schema = json.load(f)
        schema["judge"]["status"] += "; provisional until the final judge is named"
        fx.put(path, schema)
        with self.assertRaisesRegex(bn.NumbersError, "judge"):
            self.build()

    def test_a_missing_source_file_is_refused_naming_it(self):
        os.remove(self.opts["pin"])
        with self.assertRaises(bn.NumbersError) as ctx:
            self.build()
        self.assertIn("PIN.json", str(ctx.exception))

    def test_a_missing_field_has_no_default(self):
        fx.put(self.opts["choice"], {})
        with self.assertRaises((bn.NumbersError, KeyError)):
            self.build()

    def test_runs_that_cover_different_seeds_are_refused(self):
        import shutil
        shutil.rmtree(os.path.join(self.opts["runs"], "eval-tuned-seed1"))
        with self.assertRaisesRegex(bn.NumbersError, "different seeds"):
            self.build()

    def test_no_hub_call_is_made(self):
        import huggingface_hub
        boom = mock.Mock(side_effect=AssertionError("the Hub was touched"))
        with mock.patch.object(huggingface_hub, "HfApi", boom), mock.patch.object(huggingface_hub, "hf_hub_download", boom):
            self.build()
        boom.assert_not_called()

    def test_main_returns_nonzero_and_names_the_missing_file(self):
        os.remove(self.opts["hub"])
        import contextlib
        import io
        err = io.StringIO()
        argv = ["--export", self.export, "--runs", self.opts["runs"], "--pin", self.opts["pin"], "--hub", self.opts["hub"],
                "--choice", self.opts["choice"], "--projection-meta", self.opts["projection_meta"], "--out", self.out,
                "--judge-check", self.opts["judge_check"]]
        with contextlib.redirect_stderr(err):
            self.assertEqual(bn.main(argv), 2)
        self.assertIn("hub.json", err.getvalue())


if __name__ == "__main__":
    unittest.main()
