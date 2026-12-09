"""The training files (entry/train): the config, the dataset rewrite and the smoke script."""
import ast
import os
import subprocess
import sys
import tempfile
import unittest

import yaml

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ENTRY, "train")
CONFIG = os.path.join(TRAIN, "sft_feeling_lines_lora.yaml")
EXAMPLE = os.path.join(ENTRY, "..", "..", "..", "halo-private", "examples", "sft", "qwen3",
                       "qwen3-4b-ultrachat-lora.yaml")
NOTES = os.path.join(ENTRY, "..", "implementation-notes.md")
# Standard trainer arguments added to the example's keys (trl's SFTConfig extends transformers' TrainingArguments).
ADDED = {"seed", "data_seed", "model_revision", "full_determinism"}  # model_revision: trl's ModelConfig


class ConfigTests(unittest.TestCase):
    def setUp(self):
        with open(CONFIG, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

    def test_settings_from_the_brief(self):
        c = self.cfg
        self.assertEqual(c["model_name_or_path"], "Qwen/Qwen3-4B-Instruct-2507")
        # Rank 16 and alpha 32 since 8 December: variant V1, chosen under notes/training/variants-rule.json (data4's
        # recipe had 64 and 128).
        self.assertEqual((c["lora_r"], c["lora_alpha"], c["learning_rate"]), (16, 32, 1e-4))
        self.assertEqual(c["assistant_message_template"], "<|im_start|>assistant\n")
        self.assertEqual(c["conversation_field"], "messages")
        self.assertEqual((c["eval_strategy"], c["report_to"]), ("no", "none"))
        self.assertNotIn("test_size", c)
        self.assertTrue(c["packing"])
        # Halo merges a packed batch above 1 into one row; 1 x 2 keeps 2 packs of max_length a step (about 60 rows),
        # 2 epochs (Halo coordinator, 7 December).
        self.assertEqual(c["per_device_train_batch_size"], 1)
        self.assertEqual(c["per_device_train_batch_size"] * c["gradient_accumulation_steps"] * c["max_length"], 8192)
        self.assertEqual(c["num_train_epochs"], 2.0)
        tp = yaml.safe_load(open(os.path.join(ENTRY, "cards", "third_party.json")))
        self.assertEqual(c["model_revision"], tp["models"][c["model_name_or_path"]]["revision"])

    def test_recipe_is_the_chosen_variant(self):
        """The submitted recipe holds the same settings as sft_v1_rank16.yaml, the config the chosen adapter was
        trained with."""
        with open(os.path.join(os.path.dirname(CONFIG), "sft_v1_rank16.yaml"), encoding="utf-8") as f:
            self.assertEqual(self.cfg, yaml.safe_load(f))

    @unittest.skipUnless(os.path.exists(EXAMPLE), "the private Halo copy is not next to this worktree")
    def test_keys_are_the_examples_or_standard(self):
        with open(EXAMPLE, encoding="utf-8") as f:
            example = yaml.safe_load(f)
        self.assertEqual(set(self.cfg) - set(example), ADDED)
        self.assertEqual(self.cfg["lora_target_modules"], example["lora_target_modules"])

    def test_training_is_deterministic(self):
        # Two runs with it gave bitwise identical adapters (data3-sft-det-1 and -2); without it they differed.
        self.assertIs(self.cfg["full_determinism"], True)

    def test_with_dataset_rewrites_only_the_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            data = os.path.join(d, "halo_train.jsonl")
            open(data, "w").close()
            out = os.path.join(d, "c.yaml")
            r = subprocess.run([sys.executable, os.path.join(TRAIN, "with_dataset.py"), CONFIG, data, out],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            with open(out, encoding="utf-8") as f:
                new = yaml.safe_load(f)
            self.assertEqual(new["dataset"], [os.path.abspath(data)])
            self.assertEqual({k: v for k, v in new.items() if k != "dataset"},
                             {k: v for k, v in self.cfg.items() if k != "dataset"})

    def test_with_dataset_fetches_one_hub_file(self):
        """ORG/NAME::FILE downloads that file of a dataset repository and writes its local path (no network here:
        a stand-in huggingface_hub module)."""
        with tempfile.TemporaryDirectory() as d:
            data = os.path.join(d, "halo_train.jsonl")
            with open(data, "w") as f:
                f.write("{}\n")
            stub = os.path.join(d, "stub", "huggingface_hub")
            os.makedirs(stub)
            with open(os.path.join(stub, "__init__.py"), "w") as f:
                f.write(f"def hf_hub_download(repo, name, repo_type=None):\n"
                        f"    assert (repo, name, repo_type) == ('org/set', 'halo_train.jsonl', 'dataset')\n"
                        f"    return {data!r}\n")
            out = os.path.join(d, "c.yaml")
            env = dict(os.environ, PYTHONPATH=os.path.join(d, "stub"))
            r = subprocess.run([sys.executable, os.path.join(TRAIN, "with_dataset.py"), CONFIG,
                                "org/set::halo_train.jsonl", out], capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("org/set::halo_train.jsonl sha256 ", r.stdout)
            with open(out, encoding="utf-8") as f:
                self.assertEqual(yaml.safe_load(f)["dataset"], [os.path.abspath(data)])


class SmokeScriptTests(unittest.TestCase):
    def test_parses_and_checks_the_noted_warning(self):
        path = os.path.join(TRAIN, "smoke.sh")
        self.assertEqual(subprocess.run(["bash", "-n", path]).returncode, 0)
        with open(path, encoding="utf-8") as f:
            script = f.read()
        warning = "miscompiles fla's gated delta-rule chunk backward"
        self.assertIn(warning, script)
        if os.path.exists(NOTES):  # the notes are in the private repository only
            with open(NOTES, encoding="utf-8") as f:
                self.assertIn(warning, f.read())
        self.assertIn("import halo.model_loading.model_preparation, halo.model_loading.finalization", script)
        self.assertIn("--max_steps=5", script)





class HaloVersionCheckTests(unittest.TestCase):
    """modal_app's image check names Halo 1.3.0 and fails on any other version. modal itself is not needed: the
    check's code is read from the file and run here against a stand-in importlib.metadata."""

    def check_code(self, required):
        import ast
        src = open(os.path.join(TRAIN, "modal_app.py")).read()
        tree = ast.parse(src)
        keep = [n for n in tree.body if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "HALO_VERSION"
                                                                         for t in n.targets))
                or (isinstance(n, ast.FunctionDef) and n.name == "halo_version_check")]
        ns = {}
        exec(compile(ast.Module(body=keep, type_ignores=[]), "modal_app", "exec"), ns)
        self.assertEqual(ns["HALO_VERSION"], "1.3.0")
        return ns["halo_version_check"](required)

    def run_check(self, code, installed):
        import importlib.metadata as md
        from unittest import mock

        def version(name):
            if name in installed:
                return installed[name]
            raise md.PackageNotFoundError(name)

        with mock.patch.object(md, "version", version):
            try:
                exec(code, {})
            except SystemExit as e:
                return e.code or 0
        return 0

    def test_names_1_3_0_and_fails_otherwise(self):
        code = self.check_code(True)
        self.assertIn("1.3.0", code)
        self.assertEqual(self.run_check(code, {"whitehalo": "1.3.0"}), 0)
        self.assertEqual(self.run_check(code, {"halo": "1.3.0"}), 0)
        self.assertEqual(self.run_check(code, {"whitehalo": "1.2.9"}), 1)
        self.assertEqual(self.run_check(code, {}), 1)
        self.assertEqual(self.run_check(self.check_code(False), {}), 0)
        self.assertEqual(self.run_check(self.check_code(False), {"halo": "1.4.0"}), 1)

    def test_both_image_checks_call_it(self):
        src = open(os.path.join(TRAIN, "modal_app.py")).read()
        self.assertIn("halo_version_check(required=True)", src)
        self.assertIn("halo_version_check(required=False)", src)


class EvalImageTests(unittest.TestCase):
    """The vLLM image is set up as Halo's Modal guide says: Modal's client installed into it, its own PYTHONPATH
    kept (the first entry loads Halo's vLLM patches), and a `python` on the path, without which Modal cannot read
    the image's Python version (seen on the first image check, Dec 4)."""

    def setUp(self):
        src = open(os.path.join(TRAIN, "modal_app.py")).read()
        tree = ast.parse(src)
        self.src = src
        self.env_expr = next(ast.get_source_segment(src, n.value) for n in tree.body
                             if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "EVAL_ENV")
        self.image_expr = next(ast.get_source_segment(src, n.value) for n in tree.body
                               if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "eval_image")

    def test_keeps_the_image_pythonpath(self):
        self.assertIn('k != "PYTHONPATH"', self.env_expr)
        self.assertIn(".env(EVAL_ENV)", self.image_expr)
        self.assertNotIn(".env(ENV)", self.image_expr)

    def test_installs_modal_and_links_python(self):
        self.assertIn("modal=={modal.__version__}", self.image_expr)
        self.assertIn("/usr/local/bin/python", self.image_expr)

    def test_dev_routes_off(self):
        self.assertIn('"VLLM_SERVER_DEV_MODE": "0"', self.env_expr)


if __name__ == "__main__":
    unittest.main()
