"""The rehearsal harness: steps.py's phases on a bundle of a throwaway fork, launch.py's checks, and the shape of the
Modal functions (parsed, never imported: modal_app.py needs Modal). Every path is built in a temporary folder."""
import ast
import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)
from rehearsal import launch, steps  # noqa: E402

NVIDIA_SMI = textwrap.dedent("""\
    #!/usr/bin/env bash
    case "$*" in *memory.used*) echo "1, 81000, 81559";; *) echo "H100, 81559 MiB, 570";; esac
""")


def make_exec(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)


def git(*args, cwd=None):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True,
                          capture_output=True, text=True).stdout.strip()


class Fork:
    """A throwaway fork with a manifest, its bundle, and a fake nvidia-smi on the PATH."""

    def __init__(self, d, track="ft-mistral", run=None, train=None, ev=None):
        self.d = d
        self.src = os.path.join(d, "src")
        os.makedirs(os.path.join(self.src, "competition"))
        self.out = os.path.join(d, "out")
        self.dataset = "org/set::halo_train.jsonl"
        self.adapter = "org/adapter"
        run = run or f"echo train-ok {self.dataset} --output_dir={self.out}/lora"
        train = run if train is None else train
        ev = ev or (f"echo install && echo run_eval.py --bank b.json --role tuned --model base/m --revision abc "
                    f"--lora {self.adapter} --seed 0 --out {self.out}/tuned-s0 && echo starting: vllm serve m "
                    f"&& echo judge peak GPU memory: 28 GiB")
        self.commands = {"run": run, "train": train, "eval": ev}
        with open(os.path.join(self.src, "competition", "submission.yaml"), "w", encoding="utf-8") as f:
            f.write(f"track: {track}\nbase_commit: x\nrun:\n  command: {json.dumps(run)}\nfinetune:\n"
                    f"  command: {json.dumps(train)}\n  eval_command: {json.dumps(ev)}\n")
        git("init", "-q", "-b", "ft-mistral", self.src)
        git("-C", self.src, "add", ".")
        git("-C", self.src, "commit", "-q", "-m", "c")
        self.head = git("-C", self.src, "rev-parse", "HEAD")
        git("-C", self.src, "update-ref", "refs/remotes/origin/ft-mistral", self.head)
        self.bundle = os.path.join(d, "fork.bundle")
        git("-C", self.src, "bundle", "create", self.bundle, "origin/ft-mistral")
        self.bin = os.path.join(d, "bin")
        os.makedirs(self.bin)
        make_exec(os.path.join(self.bin, "nvidia-smi"), NVIDIA_SMI)
        self.env = dict(os.environ, PATH=self.bin + os.pathsep + os.environ["PATH"])

    def sub(self, literal, replacement="X", **kw):
        return {"literal": literal, "replacement": replacement, "why": "test", "sha256": None, **kw}

    def run(self, phase, settings=None, env=None, runner=steps.run_shell):
        return steps.run_phase(phase, self.bundle, self.head, os.path.join(self.d, "work-" + phase), env or self.env,
                               settings or {}, runner=runner)


class TrainPhase(unittest.TestCase):
    def test_the_run_command_runs_once_with_its_substitution_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fork(d)
            local = os.path.join(d, "local.jsonl")
            r = f.run("train", {"substitutions": [f.sub(f.dataset, local)]})
            self.assertEqual(r["head"], f.head)
            self.assertEqual(r["clone"]["exit"], 0)
            self.assertEqual([x["step"] for x in r["rows"]], ["run_command"])  # finetune.command equals it: not rerun
            row = r["rows"][0]
            self.assertEqual((row["exit"], row["git_status"]), (0, ""))
            self.assertEqual(row["command"], f.commands["run"])
            self.assertEqual(row["run_command"], f.commands["run"].replace(f.dataset, local))
            self.assertEqual([s["literal"] for s in row["substitutions"]], [f.dataset])
            self.assertIn(local, r["logs"]["run_command"])
            self.assertEqual(row["outputs"], [{"path": os.path.join(f.out, "lora"), "exists": False, "size": None}])

    def test_collected_files_leave_the_container_in_the_row(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "made")
            state = {"global_step": 9, "log_history": [{"loss": i} for i in range(5)]}
            f = Fork(d, run=f"mkdir -p {out}/checkpoint-9 && echo '{json.dumps(state)}' > {out}/checkpoint-9/"
                            f"trainer_state.json && echo '{{\"order\": 0.7}}' > {out}/score.json && "
                            f"echo --output_dir={out}")
            row = f.run("train", {"collect": ["score.json", "trainer_state.json"]})["rows"][0]
            self.assertEqual(row["collected"], {
                os.path.join(out, "score.json"): {"order": 0.7},
                os.path.join(out, "checkpoint-9", "trainer_state.json"): {
                    "global_step": 9, "log_history_tail": [{"loss": 2}, {"loss": 3}, {"loss": 4}]}})
            self.assertEqual(f.run("train")["rows"][0]["collected"], {})  # nothing asked for, nothing returned

    def test_the_output_reaches_this_process_as_well_as_the_log(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fork(d, run="echo visible-line")
            seen = subprocess.run([sys.executable, "-c", textwrap.dedent(f"""
                import sys; sys.path.insert(0, {ENTRY!r})
                from rehearsal import steps
                steps.run_phase("train", {f.bundle!r}, {f.head!r}, {os.path.join(d, "w")!r}, {f.env!r}, {{}})
            """)], capture_output=True, text=True, check=True).stdout
            self.assertIn("visible-line", seen)

    def test_a_failed_clone_keeps_gits_complaint(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fork(d)
            r = steps.run_phase("train", os.path.join(d, "missing.bundle"), f.head, os.path.join(d, "w"), f.env, {})
            self.assertTrue(r["clone"]["stderr_tail"])

    def test_the_checkout_can_stand_where_the_images_pythonpath_points(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fork(d, run='echo "pp=$PYTHONPATH"')
            env = dict(f.env, PYTHONPATH="/image/copy")
            kept = f.run("train", env=env)
            self.assertIn("pp=/image/copy", kept["logs"]["run_command"])
            r = f.run("train", {"checkout_on_pythonpath": True}, env=env)
            self.assertIn("pp=" + os.path.join(d, "work-train", "fork"), r["logs"]["run_command"])
            self.assertEqual(r["pythonpath"], os.path.join(d, "work-train", "fork"))

    def test_a_different_finetune_command_runs_too(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fork(d, train="echo second")
            r = f.run("train")
            self.assertEqual([x["step"] for x in r["rows"]], ["run_command", "finetune_command"])

    def test_outputs_are_found_by_their_flags_and_sized(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "made")
            f = Fork(d, run=f"mkdir -p {out} && printf abc > {out}/f && echo --output_dir={out}")
            row = f.run("train")["rows"][0]
            self.assertEqual(row["outputs"], [{"path": out, "exists": True, "size": 3}])

    def test_a_substitution_must_occur_exactly_once(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fork(d, run="echo a a")
            for literal in ("zzz", "a"):
                with self.assertRaises(steps.PhaseRefused):
                    f.run("train", {"substitutions": [f.sub(literal)]})

    def test_a_dirty_clone_is_recorded_not_hidden(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fork(d, run="touch stray.txt")
            row = f.run("train")["rows"][0]
            self.assertEqual(row["exit"], 0)
            self.assertIn("stray.txt", row["git_status"])

    def test_a_failing_command_is_recorded_with_its_exit(self):
        with tempfile.TemporaryDirectory() as d:
            row = Fork(d, run="exit 3").run("train")["rows"][0]
            self.assertEqual(row["exit"], 3)

    def test_tokens_and_server_urls_never_reach_a_command(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fork(d, run='echo "t=${HF_TOKEN:-none} m=${MODAL_TOKEN_ID:-none} u=${VLLM_SERVER_URL:-none}"')
            env = dict(f.env, HF_TOKEN="x", MODAL_TOKEN_ID="y", VLLM_SERVER_URL="http://h:1")
            r = f.run("train", env=env)
            self.assertIn("t=none m=none u=none", r["logs"]["run_command"])
            self.assertFalse(r["token_seen"])

    def test_the_stub_runner_records_the_command_without_running_it(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fork(d, run="touch stray.txt")
            row = f.run("train", runner=launch.stub_runner)["rows"][0]
            self.assertEqual((row["exit"], row["git_status"]), (0, ""))

    def test_only_a_post_training_track_is_rehearsed(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(steps.PhaseRefused):
                Fork(d, track="other").run("train")

    def test_a_server_url_in_the_eval_command_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(steps.PhaseRefused):
                Fork(d, ev="VLLM_SERVER_URL=http://h:1 echo run_eval.py").run("train")

    def test_a_clone_that_fails_returns_no_rows(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fork(d)
            r = steps.run_phase("train", os.path.join(d, "missing.bundle"), f.head, os.path.join(d, "w"), f.env, {})
            self.assertNotEqual(r["clone"]["exit"], 0)
            self.assertEqual((r["rows"], r["head"]), ([], ""))


class EvalPhase(unittest.TestCase):
    def test_tuned_runs_the_downloads_then_the_eval_with_the_adapter_substituted(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fork(d)
            local = os.path.join(d, "adapter-local")
            r = f.run("eval", {"role": "tuned", "substitutions": [f.sub(f.adapter, local)]})
            self.assertEqual([x["step"] for x in r["rows"]], ["downloads", "eval_command"])
            self.assertTrue(all(x["exit"] == 0 and x["git_status"] == "" for x in r["rows"]))
            self.assertIn(f"run_eval.py --prefetch --model base/m --revision abc --lora {local}",
                          r["rows"][0]["run_command"])
            self.assertIn(f"--lora {local}", r["rows"][1]["run_command"])
            self.assertEqual(r["rows"][1]["command"], f.commands["eval"])
            self.assertIn("judge peak GPU memory: 28 GiB", r["eval_memory"])
            self.assertEqual(r["gpu_memory"][0], ["before eval_command", "1", "81000", "81559"])
            self.assertIn(f"{f.out}/tuned-s0", [o["path"] for o in r["rows"][1]["outputs"]])

    def test_a_machine_without_nvidia_smi_still_runs_the_phase(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fork(d)
            os.remove(os.path.join(f.bin, "nvidia-smi"))
            env = dict(f.env, PATH=f.bin + os.pathsep + "/usr/bin" + os.pathsep + "/bin")
            r = f.run("eval", {"role": "tuned"}, env=env)
            self.assertEqual([x["exit"] for x in r["rows"]], [0, 0])
            self.assertEqual(r["gpu_memory"][0], ["before eval_command", ""])

    def test_base_derives_from_the_tuned_command_and_records_why(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fork(d)
            r = f.run("eval", {"role": "base", "substitutions": []})
            row = r["rows"][1]
            self.assertNotIn("--lora", row["run_command"])
            self.assertNotIn("--role tuned", row["run_command"])
            self.assertIn("--role base", row["run_command"])
            self.assertIn(f"--out {f.out}/base-s0", row["run_command"])
            self.assertEqual([s["literal"] for s in row["substitutions"]],
                             ["--role tuned", f" --lora {f.adapter}", f"--out {f.out}/tuned-s0"])
            self.assertTrue(all(s["why"] == "base role, as the judges run the command on the base model"
                                for s in row["substitutions"]))

    def test_base_refuses_a_command_it_cannot_derive_from(self):
        with self.assertRaises(steps.PhaseRefused):
            steps.base_role("echo run_eval.py --role base --out x/base-s0")

    def test_a_failed_downloads_step_stops_before_the_eval(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fork(d, ev="exit 1 && echo run_eval.py --model m")
            r = f.run("eval", {"role": "tuned"})
            self.assertEqual([(x["step"], x["exit"]) for x in r["rows"]], [("downloads", 1)])

    def test_summary_lists_each_step_and_the_head(self):
        with tempfile.TemporaryDirectory() as d:
            f = Fork(d)
            text = steps.summary([f.run("train")])
            self.assertIn("run_command", text)
            self.assertIn(f.head[:12], text)
            self.assertIn("clean", text)


class Launch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name
        self.train = os.path.join(self.d, "train.jsonl")
        self.adapter_dir = os.path.join(self.d, "adapter")
        os.makedirs(self.adapter_dir)
        for name, text in (("adapter_config.json", "{}\n"), ("adapter_model.safetensors", "weights")):
            with open(os.path.join(self.adapter_dir, name), "w", encoding="utf-8") as f:
                f.write(text)
        with open(self.train, "w", encoding="utf-8") as f:
            f.write("row\n")
        self.pin = {"repo": "org/set", "path": "halo_train.jsonl", "revision": "r" * 40,
                    "sha256": launch.file_sha256(self.train)}
        self.adapter = {"repo": "org/adapter", "commit": "c" * 40}
        self.meta = {"repo": "org/adapter", "revision": "c" * 40, "files": {
            "adapter_config.json": {"blob_id": launch.git_blob_id(os.path.join(self.adapter_dir, "adapter_config.json")),
                                    "lfs_sha256": None},
            "adapter_model.safetensors": {"blob_id": "b", "lfs_sha256": launch.file_sha256(
                os.path.join(self.adapter_dir, "adapter_model.safetensors"))}}}

    def build(self, **over):
        args = {"pin": self.pin, "adapter": self.adapter, "hub_meta": self.meta, "train_file": self.train,
                "adapter_dir": self.adapter_dir} | over
        return launch.build_substitutions(args["pin"], args["adapter"], args["hub_meta"], args["train_file"],
                                          args["adapter_dir"])

    def test_the_git_blob_id_is_what_git_hash_object_prints(self):
        path = os.path.join(self.adapter_dir, "adapter_config.json")
        self.assertEqual(launch.git_blob_id(path), git("hash-object", path))

    def test_a_matching_set_of_files_gives_one_substitution_per_phase(self):
        subs = self.build()
        self.assertEqual(subs["eval-base"], [])
        self.assertEqual(subs["train"][0]["literal"], "org/set::halo_train.jsonl")
        self.assertEqual(subs["train"][0]["sha256"], self.pin["sha256"])
        tuned = subs["eval-tuned"][0]
        self.assertEqual(tuned["literal"], "org/adapter")
        self.assertEqual(tuned["sha256"], self.meta["files"]["adapter_model.safetensors"]["lfs_sha256"])
        self.assertIn("git blob id equals the Hub's blob id", tuned["compared"])
        self.assertIn("LFS sha256", tuned["compared"])

    def test_each_file_is_compared_by_its_own_kind_of_hash(self):
        bad = json.loads(json.dumps(self.meta))
        bad["files"]["adapter_config.json"]["blob_id"] = launch.file_sha256(
            os.path.join(self.adapter_dir, "adapter_config.json"))  # a sha256 is not a git blob id
        with self.assertRaises(launch.Refused):
            self.build(hub_meta=bad)

    def test_a_changed_file_or_pin_is_refused(self):
        bad = json.loads(json.dumps(self.meta))
        bad["files"]["adapter_model.safetensors"]["lfs_sha256"] = "0" * 64
        with self.assertRaises(launch.Refused):
            self.build(hub_meta=bad)
        with self.assertRaises(launch.Refused):
            self.build(pin=dict(self.pin, sha256="0" * 64))
        with self.assertRaises(launch.Refused):
            self.build(hub_meta=dict(self.meta, revision="d" * 40))

    def test_stage_adapter_copies_only_the_two_files(self):
        src = os.path.join(self.d, "checkpoint")
        os.makedirs(src)
        for name in (*launch.ADAPTER_FILES, "trainer_state.json", "scheduler.pt"):
            open(os.path.join(src, name), "w").close()
        dest = os.path.join(self.d, "staged")
        launch.stage_adapter(src, dest)
        self.assertEqual(sorted(os.listdir(dest)), sorted(launch.ADAPTER_FILES))

    def test_the_gate_refuses_above_the_cap_and_reports_its_numbers(self):
        self.assertIn("ok", launch.gate(8.15, 2.15))
        self.assertIn("ok", launch.gate(20.0, 3.15))  # exactly at the cap
        with self.assertRaises(launch.Refused) as e:
            launch.gate(20.0, 3.16)
        self.assertIn("$23.1600 against $23.15", str(e.exception))

    def prepare(self, bundle, repo):
        spend = os.path.join(self.d, "spend")
        os.makedirs(spend, exist_ok=True)
        with open(os.path.join(spend, "spend-modal.json"), "w", encoding="utf-8") as f:
            json.dump({"spent_usd": 8.15}, f)
        paths = {"pin": os.path.join(self.d, "pin.json"), "adapter": os.path.join(self.d, "adapter.json"),
                 "hub_meta": os.path.join(self.d, "meta.json"), "train_file": self.train,
                 "adapter_dir": self.adapter_dir}
        for key, obj in (("pin", self.pin), ("adapter", self.adapter), ("hub_meta", self.meta)):
            with open(paths[key], "w", encoding="utf-8") as f:
                json.dump(obj, f)
        return launch.prepare("eval", "tuned", bundle, 3.0, spend, repo, paths)

    def test_prepare_requires_the_bundle_to_be_the_branch_head(self):
        os.makedirs(os.path.join(self.d, "fork"))
        f = Fork(os.path.join(self.d, "fork"))
        plan = self.prepare(f.bundle, f.src)
        self.assertEqual(plan["head"], f.head)
        self.assertIn("ok", plan["gate"])
        self.assertEqual([s["literal"] for s in plan["settings"]["substitutions"]], ["org/adapter"])
        self.assertFalse(plan["settings"]["checkout_on_pythonpath"])  # the eval image keeps its own PYTHONPATH
        git("-C", f.src, "commit", "-q", "--allow-empty", "-m", "later")
        git("-C", f.src, "update-ref", "refs/remotes/origin/ft-mistral", "HEAD")
        with self.assertRaises(launch.Refused):
            self.prepare(f.bundle, f.src)


class ModalFunctions(unittest.TestCase):
    """modal_app.py is parsed, never imported (it needs Modal)."""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ENTRY, "train", "modal_app.py"), encoding="utf-8") as f:
            cls.tree = ast.parse(f.read())

    def functions(self):
        return {n.name: n for n in self.tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("rehearsal_")}

    def test_both_functions_are_priced_by_the_guard(self):
        timeouts = next(n.value for n in self.tree.body if isinstance(n, ast.Assign)
                        and any(getattr(t, "id", "") == "TIMEOUTS" for t in n.targets))
        keys = [k.value for k in timeouts.keys]
        self.assertEqual(sorted(self.functions()), ["rehearsal_eval_remote", "rehearsal_train_remote"])
        for name in self.functions():
            self.assertIn(name, keys)

    def test_the_functions_take_no_volume_and_no_secret(self):
        for fn in self.functions().values():
            kws = {k.arg for dec in fn.decorator_list for k in dec.keywords}
            self.assertEqual(kws, {"image", "gpu", "timeout"}, fn.name)

    def test_the_entrypoint_goes_through_the_guarded_call(self):
        fn = next(n for n in self.tree.body if isinstance(n, ast.FunctionDef) and n.name == "rehearse")
        calls = [c.func.id for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)]
        self.assertIn("_recorded", calls)
        self.assertNotIn("print_exc", calls)

    def test_the_first_entrys_wrapper_is_gone(self):
        self.assertFalse(os.path.exists(os.path.join(ENTRY, "rehearsal", "modal_rehearsal.py")))
        self.assertFalse(os.path.exists(os.path.join(ENTRY, "rehearsal", "go.sh")))


if __name__ == "__main__":
    unittest.main()
