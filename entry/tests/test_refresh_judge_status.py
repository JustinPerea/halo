"""viz/refresh_judge_status.py on fixture exports, runs, cards, manifest and Space page, every real step running
(scan, report, cards, fill, check, stage) with every path in a temporary folder. A swapped judge_check.json changes
every surface that states the judge's status and nothing else; an incomplete one changes nothing."""
import contextlib
import copy
import difflib
import hashlib
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from unittest import mock

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = os.path.dirname(HERE)
SPACE = os.path.join(ENTRY, "space")
sys.path.insert(0, ENTRY)
sys.path.insert(0, SPACE)
sys.path.insert(0, HERE)

from eval import judge_check  # noqa: E402
from submission import fill  # noqa: E402
from submission.manifest import load  # noqa: E402
from viz import export_points as ex  # noqa: E402
from viz import refresh_judge_status as refresh  # noqa: E402
import fixture_judge as fj  # noqa: E402
import fixture_numbers as fx  # noqa: E402
import test_submission as ts  # noqa: E402
from test_publish_space import FIXTURE_PAGE  # noqa: E402
from test_space_vendor import synthetic_tarball  # noqa: E402

SEEDS = (0, 1, 2)
SCORES = {"base": (0.50, 0.52, 0.51), "tuned": (0.61, 0.60, 0.62)}
REVISION = "9" * 40
WRITEUP_FILES = ("README.md", "writeup.html")


def pt(set_, text, item, step=None):
    return {"set": set_, "feeling": "pride", "strength": "mild", "model": None if set_ == "train" else 0,
            "step": step, "judge": None if set_ == "train" else 1.5, "item": item, "sample": 0, "text": text}


POINTS = [pt("train", "a train line", 0), pt("base", "a base line", "eval-1-high"),
          pt("tuned", "a tuned line", "eval-1-high"), pt("checkpoint", "a first step line", "eval-1-high", 0),
          pt("checkpoint", "an early step line", "eval-1-high", 8), pt("checkpoint", "a step line", "eval-1-high", 16)]


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def write_json(path, obj):
    return write(path, json.dumps(obj))


def lines_file(path, lines):
    return write(path, "".join(json.dumps({"line": x}) + "\n" for x in lines))


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def tree(root):
    """Relative path to sha256 for every file under root."""
    found = {}
    for here, _, names in os.walk(root):
        for n in names:
            p = os.path.join(here, n)
            found[os.path.relpath(p, root)] = sha(p)
    return found


class RefreshCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = self.tmp.name
        self.fail_check = fj.FAIL_CHECK
        self.check_path = fj.write_check(self.t, self.fail_check)
        self.build_inputs()
        self.build_exports()
        self.build_runs()
        self.build_submission()
        self.build_stage_inputs()

    def build_inputs(self):
        v = os.path.join(self.t, "viz")
        train = write(os.path.join(self.t, "halo_train.jsonl"), json.dumps(
            {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a train line"}]}) + "\n")
        self.runs = os.path.join(self.t, "runs")
        eval_lines = [lines_file(os.path.join(self.runs, f"eval-{r}-seed0", "lines.jsonl"), [f"a {r} line"])
                      for r in ("base", "tuned")]
        ck = lines_file(os.path.join(self.t, "curve", "evalsub", "lines.jsonl"),
                        [p["text"] for p in POINTS if p["set"] == "checkpoint"])
        self.dev = lines_file(os.path.join(self.t, "dev", "lines.jsonl"), ["some dev line"])
        sources = {p: sha(p) for p in [train, *eval_lines, ck]}
        self.points_meta = write_json(os.path.join(v, "points-meta.json"), {"sources_sha256": sources})
        self.train_file = train

    def build_exports(self):
        self.export_root = os.path.join(self.t, "viz")
        coords = struct.pack(f"<{3 * len(POINTS)}f", *range(3 * len(POINTS)))
        meta = {"projection": {"version": "v1", "params": {"n_components": 3},
                               "coords_sha256": hashlib.sha256(coords).hexdigest()},
                "embedder": {"model": "fixture/embedder", "revision": "abcdef0123456789abcdef0123456789abcdef01"},
                "choice": {"chosen": 16}, "judge_status": ex.run_time_judge_status(self.check_path)}
        ex.build_export(POINTS, coords, meta, os.path.join(self.export_root, "export"))
        ex.build_export(POINTS, coords, meta, os.path.join(self.export_root, "export-notrain"), True)
        self.projection_meta = write_json(os.path.join(self.t, "projection.json"), {
            "counts": {"fit": 11, "transform": 4}, "sha256": {"coords": hashlib.sha256(coords).hexdigest()},
            "version": "v1", "umap": {"metric": "cosine", "min_dist": 0.1, "n_components": 3, "n_neighbors": 30,
                                      "random_state": 42}})

    def build_runs(self):
        base = ts.score("base", 0, 0.5)["settings"]
        for role in ("base", "tuned"):
            for seed in SEEDS:
                s = ts.score(role, seed, SCORES[role][seed], lora="adapter" if role == "tuned" else None)
                s["model"], s["revision"] = ts.MODEL, REVISION
                s["settings"]["judge"] = copy.deepcopy(base["judge"])
                for ns, block in s["summary"].items():
                    pairs = block["pairs"]
                    v = SCORES[role][seed]
                    block.update(pairs=pairs, comparisons=3 * pairs, high=1, tie=1, low=1, score=v,
                                 interval_95=[round(v - 0.1, 4), round(v + 0.1, 4)])
                folder = os.path.join(self.runs, f"eval-{role}-seed{seed}")
                os.makedirs(folder, exist_ok=True)
                with open(os.path.join(folder, "score.json"), "w") as f:
                    json.dump(s, f)
                if role == "tuned":
                    write_json(os.path.join(folder, "general", "report.json"), {"sets": fx.GENERAL[min(seed, 1)]})

    def build_submission(self):
        comp = os.path.join(self.t, "repo", "competition")
        os.makedirs(comp)
        for n in ("submission.yaml", "SUBMISSION.md"):
            shutil.copy(os.path.join(ts.COMPETITION, n), os.path.join(comp, n))
        self.manifest, self.description = (os.path.join(comp, n) for n in ("submission.yaml", "SUBMISSION.md"))
        self.template = shutil.copy(self.manifest, os.path.join(self.t, "template.yaml"))
        with open(fill.TRAIN_CONFIG, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg["model_name_or_path"] = ts.MODEL
        self.train_config = write(os.path.join(self.t, "train.yaml"), yaml.safe_dump(cfg))
        # the shipped prose states the shipped row count, which the fixture numbers do not hold; the judge aside stays
        self.settings = write_json(os.path.join(self.t, "settings.json"), {
            **load_json(fill.SETTINGS_PATH), "description": "A fixture adapter.",
            "what_changed": "A fixture adapter. By the eval's judge{judge_aside}, its lines follow the feeling more "
                            "often than the base model's."})
        tail = [{"step": 1, "loss": 2.0}, {"step": 2, "loss": 1.5}]
        self.rehearsal = write_json(os.path.join(self.t, "rehearsal", "results.json"), {
            "machine": "Some GPU, 80 GiB", "token_seen": False,
            "rows": [{"step": "run_command", "seconds": 301, "exit": 0,
                      "collected": {"checkpoint-2/trainer_state.json": {"log_history_tail": tail}}}]})
        self.train_losses = write_json(os.path.join(self.t, "train", "loss_per_step.json"), tail)
        rate = {"lines": 3, "dash": {"n": 1, "share": 0.3333}, "median_words": 9.0}
        self.dev_checks = write_json(os.path.join(self.t, "dev-line-checks.json"), {"dev-base": rate, "dev-ck": rate})
        self.reports = os.path.join(self.t, "reports")
        self.cards = os.path.join(self.t, "card")

    def build_stage_inputs(self):
        cache, pin, _ = synthetic_tarball(self.t)
        self.vendor = (cache, pin)
        self.source = os.path.join(self.t, "source")
        for n, b in FIXTURE_PAGE.items():
            write(os.path.join(self.source, n), b.decode())
        write(os.path.join(self.source, "palette.json"), '{"name": "palette.json"}')
        shutil.copy(os.path.join(SPACE, "encoding.json"), os.path.join(self.source, "encoding.json"))
        self.names = write(os.path.join(self.t, "names.txt"), "zzforbiddenzz\n")
        sources = os.path.join(self.t, "numbers-sources")
        opts = fx.write_third_party(sources, fx.write_findings(sources, fx.write_runs(sources)), pin)
        self.pin, self.hub, self.choice = opts["pin"], opts["hub"], opts["choice"]
        self.overlap, self.reviewed, self.third_party = opts["overlap"], opts["scan_reviewed"], opts["third_party"]
        self.loss = opts["loss"]
        self.stage_root = os.path.join(self.t, "space-build")

    def argv(self, *extra):
        return ["--judge-check", self.check_path, "--export-root", self.export_root, "--points-meta", self.points_meta,
                "--dev-lines", self.dev, "--runs-root", self.runs, "--reports", self.reports,
                "--cards-out", self.cards, "--train-file", self.train_file, "--train-config", self.train_config,
                "--settings", self.settings, "--rehearsal", self.rehearsal, "--train-losses", self.train_losses,
                "--dev-line-checks", self.dev_checks, "--dev-columns", "dev-base=Base,dev-ck=Fine-tuned", "--manifest", self.manifest, "--description", self.description,
                "--template", self.template, "--stage-root", self.stage_root, "--pin", self.pin, "--hub", self.hub,
                "--choice", self.choice, "--projection-meta", self.projection_meta, "--overlap", self.overlap,
                "--reviewed-allow", self.reviewed, "--third-party", self.third_party, "--vendor-pin", self.vendor[1],
                "--vendor-cache", self.vendor[0], "--names", self.names, "--source", self.source,
                "--loss", self.loss, "--root", self.t, *extra]

    def run_refresh(self, *extra):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = refresh.main(self.argv(*extra))
        return rc, out.getvalue(), err.getvalue()

    def everything(self):
        """Every file the refresh may write or read, by path."""
        found = {}
        for root in (self.export_root, self.reports, self.cards, self.stage_root,
                     os.path.dirname(self.manifest)):
            found.update({os.path.join(root, k): v for k, v in tree(root).items()})
        return found

    def text(self, *parts):
        with open(os.path.join(*parts), encoding="utf-8") as f:
            return f.read()

    def swap_to_pass(self):
        fj.write_check(self.t, fj.passing())


class Refresh(RefreshCase):
    def settle(self):
        rc, out, err = self.run_refresh()
        self.assertEqual(rc, 0, err)
        self.assertIn("JUDGE_REFRESH_OK FAIL", out)
        return out

    def test_a_pass_file_changes_every_surface_and_nothing_else(self):
        self.settle()
        before = self.everything()
        schemas = {d: load_json(os.path.join(self.export_root, d, "schema.json")) for d in ("export", "export-notrain")}
        manifest_before = load(self.text(self.manifest))
        writeups = {(b, n): self.text(self.stage_root, b, n) for b in ("default", "notrain") for n in WRITEUP_FILES}
        self.swap_to_pass()
        rc, out, err = self.run_refresh()
        self.assertEqual(rc, 0, err)
        self.assertIn("JUDGE_REFRESH_OK PASS", out)
        after = self.everything()
        changed = {os.path.relpath(p, self.t) for p in after if before.get(p) != after[p]}
        expected = {os.path.join("viz", d, "schema.json") for d in ("export", "export-notrain")}
        expected |= {os.path.join("reports", "phase-2-eval.txt"), os.path.join("card", "model", "README.md"),
                     os.path.join("repo", "competition", "submission.yaml"),
                     os.path.join("repo", "competition", "SUBMISSION.md")}
        expected |= {os.path.join("space-build", b, "data.js") for b in ("default", "notrain")}
        expected |= {os.path.join("space-build", b, "space-build.json") for b in ("default", "notrain")}
        expected |= {os.path.join("space-build", b, n) for b in ("default", "notrain") for n in WRITEUP_FILES}
        self.assertEqual(changed, expected, sorted(changed ^ expected))
        # the writeup: every changed line carries the new clause or the generated limitation
        clause = load_json(os.path.join(self.export_root, "export", "schema.json"))["judge"]["status"]
        limit = judge_check.judge_limitation(fj.passing())
        for (build, name), old_text in writeups.items():
            diff = list(difflib.ndiff(old_text.splitlines(), self.text(self.stage_root, build, name).splitlines()))
            added = [ln[2:] for ln in diff if ln.startswith("+ ")]
            self.assertTrue(added, (build, name))
            for line in added:
                self.assertTrue(clause in line.replace("&amp;", "&") or limit in line, (build, name, line[:100]))
        # the exports: schema.json differs from the source in judge.status alone; every other file is byte-identical
        for d, old in schemas.items():
            new = load_json(os.path.join(self.export_root, d, "schema.json"))
            self.assertIn("judge validated", new["judge"]["status"])
            self.assertNotIn("not validated", new["judge"]["status"])
            old["judge"]["status"] = new["judge"]["status"]
            self.assertEqual(new, old)
        # every surface says it
        orders = [x for x in self.text(self.reports, "phase-2-eval.txt").splitlines() if x.startswith("order")]
        self.assertTrue(orders)
        for line in orders:
            self.assertIn("judge validated", line)
            self.assertNotIn("not validated", line)
        self.assertNotIn("Judge not validated", self.text(self.cards, "model", "README.md"))
        m = load(self.text(self.manifest))
        self.assertNotIn("not validated", m["result"]["conditions"])
        self.assertIn("judge validated", m["result"]["conditions"])
        self.assertEqual([p["label"] for p in m["result"]["points"]], [f"eval seed {i}" for i in SEEDS])
        self.assertNotIn("not validated", m["limitations"])
        self.assertTrue(m["limitations"].startswith("The eval's judge passed its check"))
        md = self.text(self.description)
        self.assertNotIn("not validated", md)
        self.assertNotIn("Judge not validated", md)
        for build in ("default", "notrain"):
            data = self.text(self.stage_root, build, "data.js")
            self.assertIn("judge validated", data)
            self.assertNotIn("judge not validated", data)
        # and in the manifest nothing else moved
        for key in ("conditions", "points"):
            manifest_before["result"].pop(key)
            m["result"].pop(key)
        manifest_before.pop("limitations")
        m.pop("limitations")
        self.assertEqual(m, manifest_before)

    def test_a_refill_keeps_the_rehearsal_minutes(self):
        self.settle()
        self.assertEqual(load(self.text(self.manifest))["run"]["minutes"], 6)
        self.swap_to_pass()
        rc, _, err = self.run_refresh()
        self.assertEqual(rc, 0, err)
        self.assertEqual(load(self.text(self.manifest))["run"]["minutes"], 6)

    def test_the_card_fills_the_rehearsal_and_dev_line_sections(self):
        self.settle()
        card = self.text(self.cards, "model", "README.md")
        repro = card.split("## Reproducibility", 1)[1].split("## ", 1)[0]
        dev = card.split("## Dev-line checks", 1)[1].split("## ", 1)[0]
        self.assertNotIn("PENDING", repro + dev)
        self.assertIn("| Equal to the published run's loss | 2 of 2 |", repro)
        self.assertIn("| Check | Base | Fine-tuned |", dev)

    def test_the_default_rehearsal_file_is_used_when_it_exists(self):
        argv = [a for i, a in enumerate(self.argv()) if a != "--rehearsal" and self.argv()[i - 1] != "--rehearsal"]
        default = os.path.join(self.t, "rehearsal", "results.json")
        with mock.patch.object(refresh, "DEFAULT_REHEARSAL", default), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(refresh.main(argv), 0)
        self.assertEqual(load(self.text(self.manifest))["run"]["minutes"], 6)
        os.remove(default)
        with mock.patch.object(refresh, "DEFAULT_REHEARSAL", default), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(refresh.main(argv), 0)
        self.assertEqual(load(self.text(self.manifest))["run"]["minutes"], 6)  # nothing to read: the field stays

    def test_the_unchanged_status_is_a_no_op(self):
        self.settle()
        before = self.everything()
        rc, out, err = self.run_refresh()
        self.assertEqual(rc, 0, err)
        after = self.everything()
        self.assertEqual({p for p in after if before.get(p) != after[p]}, set())
        self.assertNotIn("README.md", out.split("changed:")[1].split("restaged")[0])

    def test_an_incomplete_file_changes_nothing(self):
        self.settle()
        before = self.everything()
        fj.write_check(self.t, {k: v for k, v in self.fail_check.items() if k != "per_writer"})
        rc, out, err = self.run_refresh()
        self.assertEqual(rc, 2)
        self.assertIn("per_writer", err)
        self.assertNotIn("JUDGE_REFRESH_OK", out)
        self.assertEqual(self.everything(), before)

    def test_dry_run_lists_the_files_and_writes_nothing(self):
        before = self.everything()
        self.swap_to_pass()
        rc, out, err = self.run_refresh("--dry-run")
        self.assertEqual(rc, 0, err)
        self.assertIn("would write:", out)
        for name in ("schema.json", "phase-2-eval.txt", "submission.yaml", "SUBMISSION.md", "pending.txt"):
            self.assertIn(name, out)
        self.assertEqual(self.everything(), before)

    def test_a_scan_finding_stops_the_refresh_before_any_other_surface(self):
        self.settle()
        before_report = self.text(self.reports, "phase-2-eval.txt")
        path = os.path.join(self.export_root, "export", "answers.json")
        write(path, "{}")
        self.swap_to_pass()
        rc, out, err = self.run_refresh()
        self.assertEqual(rc, 2)
        self.assertIn("answers.json", err)
        self.assertEqual(self.text(self.reports, "phase-2-eval.txt"), before_report)


if __name__ == "__main__":
    unittest.main()
