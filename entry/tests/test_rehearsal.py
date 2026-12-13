"""rehearse.sh end to end with stand-in docker and nvidia-smi commands and a throwaway fork."""
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ENTRY, "rehearsal", "rehearse.sh")

# The stand-in docker: `pull` does nothing; `run ... IMAGE python -c CODE` and `run ... IMAGE bash -c CMD` run the
# code in the folder mounted at /workspace, and record the image and command.
DOCKER = textwrap.dedent("""\
    #!/usr/bin/env bash
    if [ "$1" = "pull" ]; then echo "pulled $2"; exit 0; fi
    if [ "$1" = "--version" ]; then echo "Docker stand-in"; exit 0; fi
    args=("$@")
    src=""
    for ((i=0; i<${#args[@]}; i++)); do
        if [ "${args[$i]}" = "-v" ]; then
            m="${args[$((i+1))]}"
            case "$m" in *:/workspace) src="${m%:/workspace}";; esac
        fi
    done
    n=${#args[@]}
    prog="${args[$((n-3))]}"
    code="${args[$((n-1))]}"
    image="${args[$((n-4))]}"
    echo "$image | $code" >> "$DOCKER_LOG"
    cd "$src" || exit 9
    if [ "$prog" = "python" ]; then exec "$PY" -c "$code"; fi
    exec bash -c "$code"
""")


# The stand-in nvidia-smi: the memory query rehearse.sh makes before and after each eval, or the machine line.
NVIDIA_SMI = textwrap.dedent("""\
    #!/usr/bin/env bash
    case "$*" in *memory.used*) echo "1, 81000, 81559";; *) echo "H100, 81559 MiB, 570";; esac
""")
# A stand-in eval command: prints the lines run_eval.py prints, and whether VLLM_SERVER_URL reached it.
EVAL = ("echo eval-ok url=${VLLM_SERVER_URL:-unset} && "
        "echo starting: vllm serve base/m --port 41233 && "
        "echo gpu memory as the judge loads: 78.6 GiB free of 79.19 GiB && "
        "echo judge peak GPU memory: 28.09 GiB")


def make_exec(path, text):
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)


class RehearsalTests(unittest.TestCase):
    def rehearse(self, d, eval_command, track="", run="echo run-ok", prefetch="echo prefetch-ok"):
        """A throwaway fork with a manifest holding eval_command, rehearsed with VLLM_SERVER_URL set on the host."""
        fork = os.path.join(d, "fork")
        os.makedirs(os.path.join(fork, "competition"))
        git = ["git", "-C", fork, "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", "-b", "main", fork], check=True)
        open(os.path.join(fork, "README"), "w").write("base\n")
        subprocess.run(git + ["add", "README"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "base"], check=True)
        base = subprocess.run(["git", "-C", fork, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        with open(os.path.join(fork, "competition", "submission.yaml"), "w") as f:
            f.write((f'track: "{track}"\n' if track else "") + f'base_commit: "{base}"\nrun:\n  command: "{run}"\n'
                    f'finetune:\n  command: "echo train-ok"\n  eval_command: "{eval_command}"\n')
        subprocess.run(git + ["add", "competition"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "ours"], check=True)
        bin_dir = os.path.join(d, "bin")
        os.makedirs(bin_dir)
        make_exec(os.path.join(bin_dir, "docker"), DOCKER)
        make_exec(os.path.join(bin_dir, "nvidia-smi"), NVIDIA_SMI)
        env = dict(os.environ, PATH=bin_dir + os.pathsep + os.environ["PATH"], PY=sys.executable,
                   DOCKER_LOG=os.path.join(d, "docker.log"), EVAL_REPEATS="2",
                   VLLM_SERVER_URL="http://127.0.0.1:9")
        if prefetch:
            env["PREFETCH_COMMAND"] = prefetch
        work = os.path.join(d, "work")
        r = subprocess.run(["bash", SCRIPT, fork, "main", work], env=env, capture_output=True, text=True)
        return r, work

    def test_runs_the_manifest_commands_and_times_them(self):
        with tempfile.TemporaryDirectory() as d:
            r, work = self.rehearse(d, EVAL)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            res = os.path.join(work, "results")
            summary = open(os.path.join(res, "summary.txt")).read()
            for step in ("clone", "run_command_base_1", "run_command_ours_2", "train_command", "downloads",
                         "eval_command_2"):
                self.assertRegex(summary, step + r"\s+\d+\s+0\s+\S+\s+ok")
            self.assertIn("run.command and downloads:", summary)
            self.assertIn("halo:vllm-0.32.0-1.3.0 | echo prefetch-ok", open(os.path.join(d, "docker.log")).read())
            # the eval ran as the manifest writes it, with VLLM_SERVER_URL unset although the host had it set
            self.assertIn("eval-ok url=unset", open(os.path.join(res, "eval_command_1.log")).read())
            log = open(os.path.join(d, "docker.log")).read()
            self.assertIn("halo:vllm-0.32.0-1.3.0 | " + EVAL, log)
            self.assertIn("VLLM_SERVER_URL: unset", open(os.path.join(res, "commands.txt")).read())
            # GPU memory around each eval run, and the eval's own memory and launch lines, reach the summary
            mem = open(os.path.join(res, "gpu_memory.tsv")).read().splitlines()
            self.assertEqual(mem[1:], ["before eval_command_1\t1\t81000\t81559", "after eval_command_1\t1\t81000\t81559",
                                       "before eval_command_2\t1\t81000\t81559", "after eval_command_2\t1\t81000\t81559"])
            self.assertIn("judge peak GPU memory: 28.09 GiB", summary)
            self.assertIn("gpu memory as the judge loads: 78.6 GiB free of 79.19 GiB", summary)
            self.assertIn("starting: vllm serve base/m --port 41233", summary)
            self.assertIn("before eval_command_1", summary)
            self.assertIn("halo:hopper-1.3.0 | echo train-ok", log)
            # The base side ran at the base commit, where the manifest does not exist yet.
            self.assertFalse(os.path.exists(os.path.join(work, "base", "competition")))

    def test_post_training_runs_the_training_once_and_derives_the_downloads(self):
        """On an ft- track run.command is the training run: once, on ours, never at the base commit; the downloads
        step is the eval command's install and run_eval.py with --prefetch and the same model flags."""
        ev = "echo install-ok && echo run_eval.py --bank b.json --role tuned --model base/m --revision abc --lora org/ad --seed 0 --out runs/t"
        with tempfile.TemporaryDirectory() as d:
            r, work = self.rehearse(d, ev, track="ft-hf", run="echo train-ok", prefetch="")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            summary = open(os.path.join(work, "results", "summary.txt")).read()
            self.assertNotIn("run_command_base", summary)
            self.assertNotIn("run_command_ours", summary)
            self.assertEqual(summary.count("train_command"), 1)
            self.assertRegex(summary, r"downloads\s+\d+\s+0\s+\S+\s+ok")
            log = open(os.path.join(d, "docker.log")).read()
            self.assertEqual(log.count("| echo train-ok"), 1)
            self.assertIn("halo:vllm-0.32.0-1.3.0 | echo install-ok && echo run_eval.py --prefetch --model base/m "
                          "--revision abc --lora org/ad", log)
            self.assertFalse(os.path.exists(os.path.join(work, "base")))

    def test_an_eval_command_that_sets_the_server_url_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            r, work = self.rehearse(d, "VLLM_SERVER_URL=http://h:8000 echo eval-ok")
            self.assertEqual(r.returncode, 1)
            self.assertIn("sets VLLM_SERVER_URL", r.stdout)
            self.assertFalse(os.path.exists(os.path.join(work, "results", "eval_command_1.log")))


GO = os.path.join(ENTRY, "rehearsal", "go.sh")


class GoTests(unittest.TestCase):
    """go.sh's checks, with stand-in brev, curl and brev_rehearsal.sh, on a throwaway copy laid out like the fork."""

    def go(self, d, code, dirty=False, extra=None):
        top = os.path.join(d, "top")
        os.makedirs(os.path.join(top, "competition"))
        os.makedirs(os.path.join(top, "entry", "rehearsal"))
        with open(GO) as f:
            make_exec(os.path.join(top, "entry", "rehearsal", "go.sh"), f.read())
        make_exec(os.path.join(top, "entry", "rehearsal", "brev_rehearsal.sh"),
                  'echo "args: $*" > "$CALLS"; test -s "$2" && echo bundle-ok >> "$CALLS"\n')
        with open(os.path.join(top, "competition", "submission.yaml"), "w") as f:
            f.write('run:\n  command: "python t.py"\nfinetune:\n  checkpoint: "org/ad"  # note\n'
                    '  command: "python t.py"\n  dataset: "org/set"\n  dataset_code: "x"\n'
                    '  eval_command: "python e.py"\n')
        git = ["git", "-C", top, "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", "-b", "work", top], check=True)
        subprocess.run(git + ["add", "."], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "c"], check=True)
        if dirty:
            open(os.path.join(top, "new"), "w").close()
        bin_dir = os.path.join(d, "bin")
        os.makedirs(bin_dir)
        make_exec(os.path.join(bin_dir, "brev"), "#!/usr/bin/env bash\necho 'NAME STATUS'; echo 'h100-a RUNNING'\n")
        make_exec(os.path.join(bin_dir, "curl"), '#!/usr/bin/env bash\necho "$*" >> "$CURLS"; printf %s "$CODE"\n')
        env = dict(os.environ, PATH=bin_dir + os.pathsep + os.environ["PATH"], CODE=code,
                   CALLS=os.path.join(d, "calls"), CURLS=os.path.join(d, "curls"), **(extra or {}))
        r = subprocess.run(["bash", os.path.join(top, "entry", "rehearsal", "go.sh"), "h100-a"], env=env,
                           capture_output=True, text=True)
        return r, d

    def test_private_hub_repos_stop_it_before_anything_runs(self):
        with tempfile.TemporaryDirectory() as d:
            r, _ = self.go(d, "401")
            self.assertEqual(r.returncode, 1)
            self.assertIn("models repository org/ad is not public", r.stdout)
            self.assertIn("datasets repository org/set is not public", r.stdout)
            self.assertFalse(os.path.exists(os.path.join(d, "calls")))

    def test_a_dirty_tree_stops_it(self):
        with tempfile.TemporaryDirectory() as d:
            r, _ = self.go(d, "200", dirty=True)
            self.assertEqual(r.returncode, 1)
            self.assertIn("uncommitted changes", r.stdout)

    def test_modal_target_checks_modal_and_runs_the_modal_app_on_the_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            modal = os.path.join(d, "modal")
            make_exec(modal, '#!/usr/bin/env bash\nif [ "$1" = profile ]; then exit 0; fi\n'
                             'echo "modal $* bundle=$REHEARSAL_BUNDLE" > "$CALLS"; test -s "$REHEARSAL_BUNDLE" && '
                             'echo bundle-ok >> "$CALLS"\n')
            r, _ = self.go(d, "200", extra={"TARGET": "modal", "MODAL_CMD": modal})
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            calls = open(os.path.join(d, "calls")).read()
            self.assertRegex(calls, r"modal run rehearsal/modal_rehearsal.py --branch work --out \S+ bundle=\S+fork.bundle")
            self.assertIn("bundle-ok", calls)
            self.assertNotIn("Brev", r.stdout)

    def test_ready_runs_the_rehearsal_on_a_bundle_of_the_branch(self):
        with tempfile.TemporaryDirectory() as d:
            r, _ = self.go(d, "200")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            calls = open(os.path.join(d, "calls")).read()
            self.assertRegex(calls, r"args: h100-a \S+/fork.bundle work")
            self.assertIn("bundle-ok", calls)
            self.assertIn("api/models/org/ad", open(os.path.join(d, "curls")).read())


class StepsTests(unittest.TestCase):
    """rehearsal/steps.py, the Modal target's steps, run here on a bundle of a throwaway ft- fork."""

    def test_train_and_eval_phases(self):
        sys.path.insert(0, os.path.join(ENTRY, "rehearsal"))
        import steps
        with tempfile.TemporaryDirectory() as d:
            fork = os.path.join(d, "src")
            os.makedirs(os.path.join(fork, "competition"))
            git = ["git", "-C", fork, "-c", "user.name=t", "-c", "user.email=t@t"]
            subprocess.run(["git", "init", "-q", "-b", "work", fork], check=True)
            with open(os.path.join(fork, "competition", "submission.yaml"), "w") as f:
                f.write('track: "ft-hf"\nbase_commit: "x"\nrun:\n  command: "echo train-ok"\nfinetune:\n'
                        '  command: "echo train-ok"\n  eval_command: "echo install && echo run_eval.py --model m '
                        '--lora o/a --seed 0 && echo starting: vllm serve m && echo judge peak GPU memory: 28 GiB"\n')
            subprocess.run(git + ["add", "."], check=True)
            subprocess.run(git + ["commit", "-q", "-m", "c"], check=True)
            bundle = os.path.join(d, "fork.bundle")
            subprocess.run(git + ["bundle", "create", bundle, "work"], check=True, capture_output=True)
            bin_dir = os.path.join(d, "bin")
            os.makedirs(bin_dir)
            make_exec(os.path.join(bin_dir, "nvidia-smi"), NVIDIA_SMI)
            env = dict(os.environ, PATH=bin_dir + os.pathsep + os.environ["PATH"], VLLM_SERVER_URL="http://h:1")
            train = steps.run_phase("train", bundle, "work", os.path.join(d, "w1"), env, {})
            ev = steps.run_phase("eval", bundle, "work", os.path.join(d, "w2"), env, {})
            self.assertEqual([r[0] for r in train["rows"]], ["clone", "train_command"])
            self.assertEqual([r[0] for r in ev["rows"]], ["clone", "downloads", "eval_command_1"])
            self.assertTrue(all(r[2] == 0 for r in train["rows"] + ev["rows"]))
            self.assertIn("train-ok", train["logs"]["train_command"])
            self.assertIn("run_eval.py --prefetch --model m --lora o/a", ev["logs"]["downloads"])
            self.assertIn("judge peak GPU memory: 28 GiB", ev["eval_memory"])
            text = steps.write_results([train, ev], os.path.join(d, "results"))
            self.assertRegex(text, r"eval_command_1\s+\d+\s+0\s+7200\s+ok")
            self.assertIn("before eval_command_1\t1\t81000\t81559", text)

    def test_checkout_at_takes_the_place_of_the_images_own_copy(self):
        """The Modal target checks the fork out at /workspace, where PYTHONPATH points, so the fork's own Halo runs and
        not the image's (13 December: the fork's sft.py against the image's Halo failed on an argument)."""
        sys.path.insert(0, os.path.join(ENTRY, "rehearsal"))
        import steps
        with tempfile.TemporaryDirectory() as d:
            fork = os.path.join(d, "src")
            os.makedirs(os.path.join(fork, "competition"))
            git = ["git", "-C", fork, "-c", "user.name=t", "-c", "user.email=t@t"]
            subprocess.run(["git", "init", "-q", "-b", "work", fork], check=True)
            with open(os.path.join(fork, "competition", "submission.yaml"), "w") as f:
                f.write('track: "ft-hf"\nbase_commit: "x"\nrun:\n  command: "pwd && cat which.txt && echo $PYTHONPATH"\n'
                        'finetune:\n  command: "pwd && cat which.txt && echo $PYTHONPATH"\n  eval_command: "pwd"\n')
            with open(os.path.join(fork, "which.txt"), "w") as f:
                f.write("the fork\n")
            subprocess.run(git + ["add", "."], check=True)
            subprocess.run(git + ["commit", "-q", "-m", "c"], check=True)
            bundle = os.path.join(d, "fork.bundle")
            subprocess.run(git + ["bundle", "create", bundle, "work"], check=True, capture_output=True)
            ws = os.path.join(d, "workspace")
            os.makedirs(ws)
            with open(os.path.join(ws, "which.txt"), "w") as f:
                f.write("the image\n")
            env = dict(os.environ, PYTHONPATH=ws)
            train = steps.run_phase("train", bundle, "work", os.path.join(d, "w1"), env, {}, checkout_at=ws)
            self.assertEqual([r[2] for r in train["rows"]], [0, 0])
            log = train["logs"]["train_command"].splitlines()
            self.assertEqual(os.path.realpath(log[0]), os.path.realpath(ws))
            self.assertEqual(log[1:], ["the fork", ws])
            with open(os.path.join(ws + ".image", "which.txt")) as f:
                self.assertEqual(f.read(), "the image\n")


if __name__ == "__main__":
    unittest.main()
