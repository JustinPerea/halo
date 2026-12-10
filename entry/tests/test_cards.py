"""The card templates and cards/fill_cards.py, on a mock data run and made-up eval results."""
import contextlib
import copy
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

import yaml

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)
from cards import fill_cards  # noqa: E402
from eval import judge_check, run_eval  # noqa: E402

TP = fill_cards.read_json(os.path.join(ENTRY, "cards", "third_party.json"))
BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"


def score(model, all_score, general=None, role="base", lora=None, pairs_sha="p" * 64):
    block = {"pairs": 300, "comparisons": 900, "high": 1, "tie": 1, "low": 1, "score": all_score,
             "interval_95": [all_score - 0.05, all_score + 0.05]}
    return {"model": model, "role": role, "lora": lora, "pairs_sha256": pairs_sha, "summary": {"all": dict(block, pairs=600), "eval": block, "fresh": block},
            "general": general}


GENERAL = {"sets": [{"set": "gsm8k", "n": 200, "floor": 0.0, "base": 0.81, "adapter": 0.8, "delta": -0.01,
                     "delta_ci95": [-0.04, 0.02]}]}


class CardsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.run_dir = os.path.join(cls.tmp.name, "run")
        p = subprocess.run([sys.executable, "-B", os.path.join(ENTRY, "datagen", "run.py"), "--out", cls.run_dir,
                            "--mock", "--per-cell", "1", "--pairs", "2", "--items-max-scan", "20000"],
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-2000:]
        # The shipped config with its model and revision set to BASE, so the cards test does not depend on which model it trains.
        cfg = yaml.safe_load(open(os.path.join(ENTRY, "train", "sft_feeling_lines_lora_ministral3.yaml")))
        cfg["model_name_or_path"] = BASE
        cfg["model_revision"] = TP["models"][BASE]["revision"]
        cls.train_config = os.path.join(cls.tmp.name, "train.yaml")
        yaml.safe_dump(cfg, open(cls.train_config, "w"))
        cls.base_score = os.path.join(cls.tmp.name, "base.json")
        cls.tuned_score = os.path.join(cls.tmp.name, "tuned.json")
        for path, s in ((cls.base_score, score(BASE, 0.61)), (cls.tuned_score, score(BASE, 0.74, GENERAL, "tuned", "adapter"))):
            with open(path, "w") as f:
                json.dump(s, f)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def fill(self, *extra):
        out = tempfile.mkdtemp(dir=self.tmp.name)
        rc = fill_cards.main(["--out", out, "--train-config", self.train_config, *extra])
        cards = {}
        for name in ("model", "dataset"):
            path = os.path.join(out, name, "README.md")
            cards[name] = open(path).read() if os.path.exists(path) else None
        return rc, cards

    def test_full_fill(self):
        rc, c = self.fill("--run", self.run_dir, "--ledger", os.path.join(self.run_dir, "ledger.md"),
                          "--base-score", self.base_score, "--tuned-score", self.tuned_score, "--allow-mock",
                          "--base-revision", TP["models"][BASE]["revision"])
        self.assertEqual(rc, 0)
        for text in c.values():
            self.assertIn("white-circle-halo-competition", text)
            self.assertIn("For the White Circle Halo Competition.", text)
            self.assertIn("Mock run", text)
            self.assertNotIn("{{", text)
            for name, m in list(TP["models"].items()) + list(TP["datasets"].items()):
                self.assertIn(f"`{name}` | `{m['revision']}` | {m['licence']}", text)
        m, d = c["model"], c["dataset"]
        self.assertIn("base_model: " + BASE, m)
        self.assertIn(f"| Base model revision | `{TP['models'][BASE]['revision']}` |", m)
        self.assertIn("0.74 [0.69, 0.79] over 600 pairs", m)
        self.assertIn("| gsm8k | 200 | 0.81 | 0.8 | -0.01 | [-0.04, 0.02] |", m)
        self.assertIn("`lora_r` | 64", m)
        rows = [json.loads(x) for x in open(os.path.join(self.run_dir, "dataset", "data", "train.jsonl"))]
        self.assertIn(f"| rows | {len(rows)} |", d)
        self.assertIn("train bank: kinds | mock: mock/teacher", d)
        self.assertIn("| mock | `mock/teacher` |", d)
        report = json.load(open(os.path.join(self.run_dir, "build_report.json")))
        self.assertIn(f"| all | {report['keep_rates']['candidates']} |", d)
        sha = fill_cards.sha256(os.path.join(self.run_dir, "dataset", "halo_train.jsonl"))
        self.assertIn(sha, d)
        self.assertIn(sha, m)

    def test_train_file_fills_rows_and_sha(self):
        path = os.path.join(self.tmp.name, "halo_train_fixture.jsonl")
        with open(path, "w") as f:
            f.write('{"a": 1}\n{"a": 2}\n{"a": 3}\n')
        rc, c = self.fill("--train-file", path)
        self.assertEqual(rc, 0)
        sha = fill_cards.sha256(path)
        self.assertIn(f"| Training data file sha256 | `{sha}` |", c["model"])
        self.assertIn("| Training rows | 3 |", c["model"])

    def test_pending_without_runs(self):
        rc, c = self.fill()
        self.assertEqual(rc, 0)
        self.assertIn("## Strength-order eval", c["model"])
        self.assertRegex(c["model"], r"## General check\n\nPENDING")
        self.assertRegex(c["dataset"], r"## Counts\n\nPENDING")
        self.assertNotIn("Mock run", c["dataset"])
        self.assertIn(f"| Base model revision | `{TP['models'][BASE]['revision']}` |", c["model"])
        rc, _ = self.fill("--base-revision", "0" * 40)
        self.assertEqual(rc, 2)

    def test_mock_refused_without_flag(self):
        rc, c = self.fill("--run", self.run_dir)
        self.assertEqual(rc, 2)
        self.assertIsNone(c["dataset"])

    def test_unlisted_generator_refused(self):
        tp = copy.deepcopy(TP)
        with self.assertRaises(fill_cards.FillError):
            fill_cards.check_sources({"Baseten: some-org/unlisted-model"}, tp, False)
        # a model served by another service than third_party.json says is refused, by name or by ledger slug
        for src in ("Nebius Token Factory: reflection/Beam-1.0", "nebius: reflection/Beam-1.0"):
            with self.assertRaisesRegex(fill_cards.FillError, "served by Baseten"):
                fill_cards.check_sources({src}, tp, False)
        from datagen.common import SERVICES
        self.assertEqual(fill_cards.SERVICES, SERVICES)
        self.assertFalse(fill_cards.check_sources({"Baseten: reflection/Beam-1.0", "Nebius Token Factory: reflection/beam",
                                                    "Nebius Token Factory: deepseek-ai/DeepSeek-V4.1-Flash-1017"},
                                                   tp, False))

    def test_score_of_another_model_refused(self):
        other = os.path.join(self.tmp.name, "other.json")
        with open(other, "w") as f:
            json.dump(score("some-org/other", 0.5), f)
        rc, _ = self.fill("--base-score", other)
        self.assertEqual(rc, 2)

    def test_swapped_or_mismatched_scores_refused(self):
        rc, _ = self.fill("--base-score", self.tuned_score, "--tuned-score", self.base_score)
        self.assertEqual(rc, 2)
        other = os.path.join(self.tmp.name, "other_pairs.json")
        with open(other, "w") as f:
            json.dump(score(BASE, 0.7, None, "tuned", "adapter", "q" * 64), f)
        rc, _ = self.fill("--base-score", self.base_score, "--tuned-score", other)
        self.assertEqual(rc, 2)

    def test_unlisted_ledger_model_refused(self):
        path = os.path.join(self.tmp.name, "ledger_unlisted.md")
        with open(path, "w") as f:
            f.write("| 2026-12-04 10:00 | baseten | `some-org/unlisted` | 1 | 1 | 1 | 0.0001 | training data |\n")
        with self.assertRaises(fill_cards.FillError):
            fill_cards.ledger_table(path, None, TP)

    def test_ledger_purpose_filter(self):
        path = os.path.join(self.tmp.name, "ledger.md")
        with open(path, "w") as f:
            f.write("| Date (UTC) | Provider | Model | Calls | Input tokens | Output tokens | Estimated cost (USD) "
                    "| Purpose |\n|---|---|---|---|---|---|---|---|\n"
                    "| 2026-12-04 10:00 | baseten | `zai-org/GLM-5.3-Flash` | 3 | 100 | 50 | 0.0100 | training data |\n"
                    "| 2026-12-04 11:00 | baseten | `zai-org/GLM-5.3-Flash` | 2 | 10 | 5 | 0.0010 | training data |\n"
                    "| 2026-12-04 12:00 | nebius | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | 9 | 9 | 9 | 0.5 | pilot |\n")
        t = fill_cards.ledger_table(path, "training data")
        self.assertIn("| baseten | `zai-org/GLM-5.3-Flash` | 5 | 110 | 55 | 0.01 |", t)
        self.assertNotIn("nebius", t)
        t = fill_cards.ledger_table(path, "training data", since="2026-12-04 10:30")
        self.assertIn("| baseten | `zai-org/GLM-5.3-Flash` | 2 | 10 | 5 | 0.00 |", t)

    def test_third_party_covers_every_pinned_source(self):
        from general_check import sets
        for src in sets.SOURCES.values():
            d = TP["datasets"][src["repo"]]
            self.assertEqual((d["revision"], d["licence"]), (src["revision"], src["license"]))
        settings = json.load(open(os.path.join(ENTRY, "datagen", "settings.json")))
        for host in settings["teacher"]["hosts"].values():
            self.assertIn(host["model"], TP["models"])
        self.assertIn(settings["filter"]["model"], TP["models"])
        judge = json.load(open(os.path.join(ENTRY, "eval", "eval_settings.json")))["judge"]
        self.assertEqual(TP["models"][judge["model"]]["revision"], judge["revision"])
        for m in list(TP["models"].values()) + list(TP["datasets"].values()):
            self.assertRegex(m["revision"], r"^[0-9a-f]{40}$")
            self.assertTrue(m["licence_source"].startswith("https://huggingface.co/api/"))

    def test_templates_hold_facts_only(self):
        for name in ("model_card.md", "dataset_card.md"):
            text = open(os.path.join(ENTRY, "cards", name)).read()
            self.assertIn("white-circle-halo-competition", text)
            prose = [ln for ln in text.splitlines()
                     if ln and not ln.startswith(("|", "#", "-", "{{", "`", "---")) and ":" not in ln[:20]]
            self.assertLessEqual(sum(len(re.findall(r"\w+", ln)) for ln in prose), 90, prose)


class NewSectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, name, obj):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w") as f:
            json.dump(obj, f)
        return path

    def test_general_runs_are_averaged(self):
        one = {"sets": [{"set": "gsm8k", "n": 128, "base": 0.9, "adapter": 0.92, "delta": 0.02, "clear_drop": False}]}
        two = {"sets": [{"set": "gsm8k", "n": 128, "base": 0.8, "adapter": 0.86, "delta": 0.06, "clear_drop": True}]}
        t = fill_cards.general_table_runs([self.put("a.json", one), self.put("b.json", two)])
        self.assertIn("| gsm8k | 128 | 0.85 | 0.89 | +0.0400 | +0.0200, +0.0600 | yes |", t)
        other = {"sets": [{"set": "gsm8k", "n": 100, "base": 0.8, "adapter": 0.8, "delta": 0.0}]}
        with self.assertRaises(fill_cards.FillError):
            fill_cards.general_table_runs([self.put("a.json", one), self.put("c.json", other)])

    def test_dev_lines_table(self):
        rates = {"base": {"lines": 10, "dash": {"n": 5, "share": 0.5}, "median_words": 12},
                 "det1": {"lines": 10, "dash": {"n": 0, "share": 0.0}, "median_words": 18}}
        t = fill_cards.dev_lines_table(self.put("r.json", rates), "base=Base,det1=Fine-tuned")
        self.assertIn("| Check | Base | Fine-tuned |", t)
        self.assertIn("| Dash | 5 (50.0%) | 0 (0.0%) |", t)
        with self.assertRaises(fill_cards.FillError):
            fill_cards.dev_lines_table(self.put("r.json", rates), "nope=X")

    def test_repro_needs_two_equal_runs(self):
        res = {"against_the_other_det_run": {"files_equal": True, "tensors": 4, "tensors_bitwise_equal": 4,
                                             "step_losses_equal": True, "steps_compared": 3,
                                             "adapter_file_sha256": "ab"},
               "run_config_sha256": "c", "train_runtime_s": 10, "gpu_landed": "H100"}
        data = {"sha256": "d" * 64, "rows": 7}
        a = self.put("a.json", {"run": "r1", "data": data, "result": res})
        b = self.put("b.json", {"run": "r2", "data": data, "result": res})
        t = fill_cards.repro_text([a, b], "d" * 64)
        self.assertIn("| Tensors bitwise equal | 4 of 4 |", t)
        self.assertIn("| Two training runs of this config | Result |", t)
        self.assertIn("| Training data | `dddddddddddd`, 7 rows |", t)
        bad = dict(res, against_the_other_det_run=dict(res["against_the_other_det_run"], tensors_bitwise_equal=3))
        with self.assertRaises(fill_cards.FillError):
            fill_cards.repro_text([a, self.put("c.json", {"run": "r3", "data": data, "result": bad})][::-1])

    def test_repro_says_when_its_data_is_not_the_cards(self):
        res = {"against_the_other_det_run": {"files_equal": True, "tensors": 4, "tensors_bitwise_equal": 4,
                                             "step_losses_equal": True, "steps_compared": 3,
                                             "adapter_file_sha256": "ab"},
               "run_config_sha256": "c", "train_runtime_s": 10, "gpu_landed": "H100"}
        data = {"sha256": "d" * 64, "rows": 7}
        a = self.put("a.json", {"run": "r1", "data": data, "result": res})
        b = self.put("b.json", {"run": "r2", "data": data, "result": res})
        t = fill_cards.repro_text([a, b], "e" * 64)
        self.assertIn("| Two training runs of this config on other training data | Result |", t)
        self.assertIn("(not this card's training data)", t)
        other = self.put("o.json", {"run": "r2", "data": {"sha256": "e" * 64, "rows": 7}, "result": res})
        with self.assertRaises(fill_cards.FillError):
            fill_cards.repro_text([a, other])

    def rehearsal(self, exit=0, tail=None, sha="d" * 64):
        tail = tail or [{"step": 7, "loss": 1.25}, {"step": 8, "loss": 1.5}]
        sub = {"literal": "repo::file", "replacement": "/inputs/file", "why": "the shipped training file", "sha256": sha}
        return self.put("rehearsal.json", {
            "machine": "Some GPU 80GB, 81559 MiB, 1.0\n1\n", "token_seen": False,
            "rows": [{"step": "run_command", "exit": exit, "substitutions": [sub],
                      "collected": {"ck-8/trainer_state.json": {"log_history_tail": tail}, "ck-8/other.txt": "text"}}]})

    def test_rehearsal_compares_every_logged_loss_with_the_published_run(self):
        losses = self.put("losses.json", [{"step": 6, "loss": 2.0}, {"step": 7, "loss": 1.25}, {"step": 8, "loss": 1.5},
                                           {"step": 9}])
        t = fill_cards.rehearsal_text(self.rehearsal(), losses, "d" * 64)
        self.assertIn("| Rehearsal of the training command | Result |", t)
        self.assertIn("| Run | `run.command` from a clean clone of the submission branch, with no Hub token |", t)
        self.assertIn("| GPU | Some GPU 80GB |", t)
        self.assertIn("| Training data | `dddddddddddd`: the shipped training file |", t)
        self.assertIn("| Logged loss compared | 2 steps, from 7 to 8 |", t)
        self.assertIn("| Equal to the published run's loss | 2 of 2 |", t)
        off = self.rehearsal(tail=[{"step": 7, "loss": 1.25}, {"step": 8, "loss": 1.5000001}])
        self.assertIn("| Equal to the published run's loss | 1 of 2 |", fill_cards.rehearsal_text(off, losses))
        self.assertIn("(not this card's training data)", fill_cards.rehearsal_text(self.rehearsal(), losses, "e" * 64))

    def test_rehearsal_refuses_an_unfinished_run_or_an_unlogged_step(self):
        losses = self.put("losses.json", [{"step": 7, "loss": 1.25}])
        with self.assertRaisesRegex(fill_cards.FillError, "steps \\[8\\]"):
            fill_cards.rehearsal_text(self.rehearsal(), losses)
        with self.assertRaisesRegex(fill_cards.FillError, "exited 0"):
            fill_cards.rehearsal_text(self.rehearsal(exit=1), losses)
        with self.assertRaisesRegex(fill_cards.FillError, "--train-losses"):
            fill_cards.rehearsal_text(self.rehearsal(), None)
        self.assertIsNone(fill_cards.rehearsal_text(None, losses))

    def test_repro_and_rehearsal_are_not_given_together(self):
        losses = self.put("losses.json", [{"step": 7, "loss": 1.25}, {"step": 8, "loss": 1.5}])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = fill_cards.main(["--out", os.path.join(self.tmp.name, "out"), "--repro", "a.json", "b.json",
                                  "--rehearsal", self.rehearsal(), "--train-losses", losses])
        self.assertEqual(rc, 2)
        self.assertIn("fill the same section", err.getvalue())


class EvalSection(unittest.TestCase):
    """The card's eval section from scored runs of several seeds: means and each seed, the judge status on
    every figure line, and refusals for a role or seed set that does not match."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def run_dir(self, role, seed, value, model=BASE):
        st = copy.deepcopy(run_eval.read_json(run_eval.SETTINGS_PATH))
        st["generation"]["seed"] = seed
        block = {"pairs": 300, "comparisons": 900, "high": 1, "tie": 1, "low": 1, "score": value,
                 "interval_95": [round(value - 0.05, 4), round(value + 0.05, 4)]}
        d = os.path.join(self.tmp.name, f"eval-{role}-seed{seed}")
        os.makedirs(d)
        run_eval.write_json(os.path.join(d, "score.json"), {
            "model": model, "role": role, "lora": "x" if role == "tuned" else None, "settings": st,
            "pairs_sha256": "p" * 64, "summary": {"all": block, "eval": block, "fresh": block}})
        return d

    def runs(self, seeds=(0, 1)):
        return [self.run_dir(r, s, 0.5 if r == "base" else 0.75) for r in ("base", "tuned") for s in seeds]

    def test_means_and_every_figure_line_carry_the_judge_status(self):
        text = fill_cards.eval_section(self.runs(), BASE, judge_check.read_judge_check())
        figures = [ln for ln in text.splitlines() if ln.startswith("- order")]
        self.assertEqual(len(figures), 8 + 4 + 2)  # eval and fresh: each seed of both roles, the means, the mean difference
        for ln in figures:
            self.assertIn("provisional until the final judge is named]", ln)
        self.assertTrue(any("order mean of 2 seeds tuned minus base eval: 0.25" in ln for ln in figures))
        self.assertFalse(any("minus base eval seed" in ln for ln in figures))
        self.assertTrue(text.startswith("Seeds 0, 1 of the eval command, 2 runs per role."))

    def test_refuses_a_missing_seed_and_another_model(self):
        runs = self.runs()
        with self.assertRaises(fill_cards.FillError):
            fill_cards.eval_section(runs[:3], BASE, judge_check.read_judge_check())
        with self.assertRaises(fill_cards.FillError):
            fill_cards.eval_section(runs, "other/model", judge_check.read_judge_check())


if __name__ == "__main__":
    unittest.main()


class EvalLead(unittest.TestCase):
    """The line above the model card's eval table names the seed and carries the judge note when it failed."""

    def test_seed_and_judge_note(self):
        lead = fill_cards.eval_lead({"settings": {"generation": {"seed": 0}}}, judge_check.read_judge_check())
        self.assertTrue(lead.startswith("Eval seed 0; the manifest's result gives every seed."))
        failed = judge_check.read_judge_check()["verdict"] == "FAIL"
        self.assertEqual("Judge not validated:" in lead, failed)
