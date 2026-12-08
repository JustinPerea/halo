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
    def rehearse(self, d, eval_command):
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
            f.write(f'base_commit: "{base}"\nrun:\n  command: "echo run-ok"\n'
                    f'finetune:\n  command: "echo train-ok"\n  eval_command: "{eval_command}"\n')
        subprocess.run(git + ["add", "competition"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "ours"], check=True)
        bin_dir = os.path.join(d, "bin")
        os.makedirs(bin_dir)
        make_exec(os.path.join(bin_dir, "docker"), DOCKER)
        make_exec(os.path.join(bin_dir, "nvidia-smi"), NVIDIA_SMI)
        env = dict(os.environ, PATH=bin_dir + os.pathsep + os.environ["PATH"], PY=sys.executable,
                   DOCKER_LOG=os.path.join(d, "docker.log"), EVAL_REPEATS="2",
                   PREFETCH_COMMAND="echo prefetch-ok", VLLM_SERVER_URL="http://127.0.0.1:9")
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

    def test_an_eval_command_that_sets_the_server_url_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            r, work = self.rehearse(d, "VLLM_SERVER_URL=http://h:8000 echo eval-ok")
            self.assertEqual(r.returncode, 1)
            self.assertIn("sets VLLM_SERVER_URL", r.stdout)
            self.assertFalse(os.path.exists(os.path.join(work, "results", "eval_command_1.log")))


if __name__ == "__main__":
    unittest.main()
