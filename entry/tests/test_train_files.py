"""The training files (entry/train): the config, the dataset rewrite and the smoke script."""
import ast
import os
import re
import subprocess
import sys
import tempfile
import unittest

import yaml

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ENTRY, "train")
CONFIG = os.path.join(TRAIN, "sft_feeling_lines_lora_ministral3.yaml")
EXAMPLE = os.path.join(ENTRY, "..", "examples", "sft", "ministral3", "ministral3-14b-ultrachat-lora.yaml")
NOTES = os.path.join(ENTRY, "..", "implementation-notes.md")
# Standard trainer arguments added to the example's keys (trl's SFTConfig extends transformers' TrainingArguments).
ADDED = {"seed", "data_seed", "model_revision", "full_determinism", "save_strategy", "save_steps"}  # model_revision: trl's ModelConfig


class ConfigTests(unittest.TestCase):
    def setUp(self):
        with open(CONFIG, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

    def test_settings_from_the_brief(self):
        c = self.cfg
        self.assertEqual(c["model_name_or_path"], "mistralai/Ministral-3-8B-Instruct-2512-BF16")
        self.assertEqual((c["lora_r"], c["lora_alpha"], c["learning_rate"]), (64, 128, 1e-4))
        self.assertEqual(c["assistant_message_template"], "[/INST]")
        self.assertIs(c["use_liger_kernel"], False)
        self.assertNotIn("text_only_model", c)  # refused for mistral3
        self.assertEqual(c["conversation_field"], "messages")
        self.assertEqual((c["eval_strategy"], c["report_to"]), ("no", "none"))
        self.assertNotIn("test_size", c)
        self.assertTrue(c["packing"])
        self.assertEqual(c["max_length"], 4096)
        # Halo merges a packed batch above 1 into one row; 1 x 2 keeps 2 packs of max_length a step (about 60 rows),
        # 2 epochs (Halo coordinator, 7 December).
        self.assertEqual(c["per_device_train_batch_size"], 1)
        self.assertEqual(c["gradient_accumulation_steps"], 2)
        self.assertEqual(c["per_device_train_batch_size"] * c["gradient_accumulation_steps"] * c["max_length"], 8192)
        self.assertEqual(c["num_train_epochs"], 2.0)
        self.assertEqual(c["seed"], 42)
        self.assertEqual(c["data_seed"], 42)
        tp = yaml.safe_load(open(os.path.join(ENTRY, "cards", "third_party.json")))
        self.assertEqual(c["model_revision"], tp["models"][c["model_name_or_path"]]["revision"])

    def test_every_checkpoint_is_kept(self):
        c = self.cfg
        self.assertEqual(c["save_strategy"], "steps")
        self.assertIsInstance(c["save_steps"], int)
        self.assertGreater(c["save_steps"], 0)
        self.assertNotIn("save_total_limit", c)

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
    def setUp(self):
        self.path = os.path.join(TRAIN, "smoke.sh")
        with open(self.path, encoding="utf-8") as f:
            self.script = f.read()

    def test_parses(self):
        self.assertEqual(subprocess.run(["bash", "-n", self.path]).returncode, 0)
        self.assertIn("import halo.model_loading.model_preparation, halo.model_loading.finalization", self.script)

    def test_saves_the_adapter_at_step_5(self):
        self.assertIn("--max_steps=5", self.script)
        self.assertIn("--save_strategy=steps", self.script)
        self.assertIn("--save_steps=5", self.script)
        self.assertNotIn("--save_strategy=no", self.script)

    def test_names_only_the_ministral_config_as_its_default(self):
        names = re.findall(r"[\w.-]+\.yaml", self.script)
        self.assertEqual(set(names), {"sft_feeling_lines_lora_ministral3.yaml", "config.yaml"})
        self.assertIn('config="${4:-$here/sft_feeling_lines_lora_ministral3.yaml}"', self.script)

    def test_checks_rendered_rows_and_adapter_keys(self):
        self.assertIn("STOP: D-07", self.script)
        self.assertIn("The current date is", self.script)
        self.assertIn("STOP: adapter", self.script)
        self.assertIn("base_model.model.model.language_model.layers.", self.script)
        self.assertIn("checkpoint-5/adapter_model.safetensors", self.script)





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


class RouteTests(unittest.TestCase):
    """dev_lines serves both roles on a named route of eval/serve_routes.json. modal is not needed: the route
    function is read from modal_app.py and run here."""

    def setUp(self):
        with open(os.path.join(TRAIN, "modal_app.py"), encoding="utf-8") as f:
            self.src = f.read()
        tree = ast.parse(self.src)
        keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_route_flags"]
        ns = {"json": __import__("json"), "Path": __import__("pathlib").Path, "ROUTES": None}
        exec(compile(ast.Module(body=keep, type_ignores=[]), "modal_app", "exec"), ns)
        self.route_flags = ns["_route_flags"]
        self.routes_path = os.path.join(ENTRY, "eval", "serve_routes.json")
        self.dev_lines = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "dev_lines")

    def table(self, chosen):
        import json
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d)
        path = os.path.join(d, "serve_routes.json")
        with open(path, "w") as f:
            json.dump({"routes": {"a": ["--x", "1"], "b": ["--y"]}, "chosen": chosen}, f)
        return __import__("pathlib").Path(path)

    def test_shipped_routes(self):
        import json
        with open(self.routes_path, encoding="utf-8") as f:
            table = json.load(f)
        self.assertEqual(set(table["routes"]), {"hf", "mistral", "merged"})
        self.assertEqual(table["routes"]["hf"], ["--config-format", "hf", "--load-format", "hf",
                                                 "--tokenizer-mode", "hf"])
        self.assertEqual(table["chosen"], "hf")  # set by plan 01-04 after the serving test

    def test_named_route_wins_over_chosen(self):
        self.assertEqual(self.route_flags("b", self.table("a")), ("b", ["--y"]))

    def test_chosen_is_the_default(self):
        self.assertEqual(self.route_flags("", self.table("a")), ("a", ["--x", "1"]))

    def test_neither_named_nor_chosen_stops_and_names_the_file(self):
        with self.assertRaises(SystemExit) as cm:
            self.route_flags("", self.table(None))
        self.assertIn("serve_routes.json", str(cm.exception))

    def test_unknown_route_lists_the_known_ones(self):
        with self.assertRaises(SystemExit) as cm:
            self.route_flags("zz", self.table("a"))
        self.assertIn("a, b", str(cm.exception))

    def test_base_alone_needs_no_adapter_run_and_stage_is_selectable(self):
        args = {a.arg: d for a, d in zip(self.dev_lines.args.args[-len(self.dev_lines.args.defaults):],
                                         self.dev_lines.args.defaults)}
        self.assertEqual(args["adapter_run"].value, "")
        self.assertEqual(args["adapter_stage"].value, "train")
        self.assertEqual(args["route"].value, "")

    def test_remote_passes_each_flag_as_a_serve_arg(self):
        self.assertIn('--serve-arg={shlex.quote(tok)}', self.src)
        self.assertIn("json.loads(serve_args)", self.src)


class EvalJobTests(unittest.TestCase):
    """The eval and rescore jobs name the serving route and are bounded for the spend guard (D-07, D-13)."""

    def setUp(self):
        self.src = open(os.path.join(TRAIN, "modal_app.py")).read()
        self.tree = ast.parse(self.src)

    def fn(self, name):
        node = next(n for n in self.tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        return node, ast.get_source_segment(self.src, node)

    def test_eval_seed_job_carries_the_route(self):
        node, text = self.fn("eval_seed_remote")
        self.assertEqual(node.args.args[-1].arg, "route")
        self.assertIn("--route {shlex.quote(route)}", text)

    def test_eval_seeds_resolves_the_route_name_and_passes_it_to_every_job(self):
        node, text = self.fn("eval_seeds")
        self.assertEqual(node.args.defaults[-len(node.args.defaults):][-1].value, "")
        self.assertIn("route_name, _ = _route_flags(route)", text)
        self.assertIn("run, r, adapter, s, route_name", text)

    def test_bounds(self):
        self.assertIn('"eval_seed_remote": 45 * 60', self.src)
        self.assertIn('"rescore_remote": 20 * 60', self.src)

    def test_rescore_copies_the_three_files_and_runs_judge_and_score_only(self):
        _, text = self.fn("rescore_remote")
        self.assertIn('("items.jsonl", "lines.jsonl", "pairs.json")', text)
        self.assertIn("--steps judge,score", text)
        self.assertIn("--route {shlex.quote(route)}", text)
        self.assertIn("shutil.copy2", text)
        self.assertIn("score.json", text)

    def test_rescore_entrypoint_exists(self):
        node, text = self.fn("rescore")
        names = [a.arg for a in node.args.args]
        self.assertEqual(names[:5], ["run", "label", "settings", "bank", "adapter_run"])
        self.assertIn("rescore_remote", text)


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
