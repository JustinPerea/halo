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


def make_exec(path, text):
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)


class RehearsalTests(unittest.TestCase):
    def test_runs_the_manifest_commands_and_times_them(self):
        with tempfile.TemporaryDirectory() as d:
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
                f.write(f'base_commit: "{base}"\nrun:\n  command: "echo run-ok"\n'
                        'finetune:\n  command: "echo train-ok"\n  eval_command: "echo eval-ok && exit 0"\n')
            subprocess.run(git + ["add", "competition"], check=True)
            subprocess.run(git + ["commit", "-q", "-m", "ours"], check=True)
            bin_dir = os.path.join(d, "bin")
            os.makedirs(bin_dir)
            make_exec(os.path.join(bin_dir, "docker"), DOCKER)
            make_exec(os.path.join(bin_dir, "nvidia-smi"), "#!/usr/bin/env bash\necho 'H100, 81559 MiB, 570'\n")
            env = dict(os.environ, PATH=bin_dir + os.pathsep + os.environ["PATH"], PY=sys.executable,
                       DOCKER_LOG=os.path.join(d, "docker.log"), EVAL_REPEATS="2",
                       PREFETCH_COMMAND="echo prefetch-ok")
            work = os.path.join(d, "work")
            r = subprocess.run(["bash", SCRIPT, fork, "main", work], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            res = os.path.join(work, "results")
            summary = open(os.path.join(res, "summary.txt")).read()
            for step in ("clone", "run_command_base_1", "run_command_ours_2", "train_command", "downloads",
                         "eval_command_2"):
                self.assertRegex(summary, step + r"\s+\d+\s+0\s+\S+\s+ok")
            self.assertIn("run.command and downloads:", summary)
            self.assertIn("halo:vllm-0.32.0-1.3.0 | echo prefetch-ok", open(os.path.join(d, "docker.log")).read())
            self.assertIn("eval-ok", open(os.path.join(res, "eval_command_1.log")).read())
            log = open(os.path.join(d, "docker.log")).read()
            self.assertIn("halo:vllm-0.32.0-1.3.0 | echo eval-ok && exit 0", log)
            self.assertIn("halo:hopper-1.3.0 | echo train-ok", log)
            # The base side ran at the base commit, where the manifest does not exist yet.
            self.assertFalse(os.path.exists(os.path.join(work, "base", "competition")))


if __name__ == "__main__":
    unittest.main()
