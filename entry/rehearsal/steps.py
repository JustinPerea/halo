"""The rehearsal's phases, run inside one Halo image: a clone of the git bundle, then the manifest's commands as
written, each timed, with the clone's git status and the named outputs recorded after it. Standard library only,
so it runs in any image (yaml is the image's own).

    phase "train": run.command once (this is a post-training track: it is the training run); finetune.command
                   too when it differs.
    phase "eval":  the downloads step (the eval command's install, then run_eval.py --prefetch with its model flags),
                   then the eval command, with nvidia-smi memory before and after.

A substitution replaces text of a command before it runs: {literal, replacement, why, sha256, compared}. Its
literal must occur exactly once in the command or the phase refuses. A phase returns {"head", "clone", "rows",
"token_seen", "machine", "gpu_memory", "eval_memory", "logs", "commands"}; rows hold one dict per step
(its outputs, and "collected": the settings' file names found under them).
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time

MAX_COLLECT = 1_000_000  # bytes of one collected file
LOG_TAIL = 200  # lines of each step's log returned to the caller (the full log stays in the container)
SERVER_VARS = ("VLLM_SERVER_URL", "JUDGE_SERVER_URL", "HALO_VLLM_API_KEY")
OUTPUT_FLAGS = re.compile(r"--(?:output_dir|output-dir)[= ]\s*(\S+)|--out\s+(\S+)")
BASE_FROM, BASE_TO = "tuned", "base"


class PhaseRefused(ValueError):
    """The phase cannot run as asked (a substitution that does not apply once, a track that is not post-training)."""


def read_manifest(fork: str) -> dict:
    """The manifest's commands and track, read with the image's yaml."""
    import yaml  # the image's own; not needed to import this module
    with open(os.path.join(fork, "competition", "submission.yaml"), encoding="utf-8") as f:
        m = yaml.safe_load(f)
    ft = m.get("finetune") or {}
    return {"track": str(m.get("track") or ""), "run_command": (m.get("run") or {}).get("command") or "",
            "train_command": ft.get("command") or "", "eval_command": ft.get("eval_command") or ""}


def apply_substitutions(command: str, substitutions: list) -> tuple[str, list]:
    """The command with each literal replaced; every literal must occur exactly once."""
    for s in substitutions:
        n = command.count(s["literal"])
        if n != 1:
            raise PhaseRefused(f"substitution {s['literal']!r} occurs {n} times in the command, not once")
        command = command.replace(s["literal"], s["replacement"])
    return command, list(substitutions)


def output_paths(command: str) -> list:
    """The values of the command's --output_dir and --out flags."""
    return [a or b for a, b in OUTPUT_FLAGS.findall(command)]


def base_role(command: str) -> tuple[str, list]:
    """The eval command for the base model, as the judges run it: the tuned role becomes base, --lora and its value
    go, and the output folder is named for the base run. Returns the command and the substitutions that did it."""
    why = "base role, as the judges run the command on the base model"
    lora = re.search(r" --lora\s+\S+", command)
    out = next(iter(output_paths(command)), "")
    if not lora or f"--role {BASE_FROM}" not in command or BASE_FROM not in out.rsplit("/", 1)[-1]:
        raise PhaseRefused("the eval command has no --role tuned, --lora and a tuned output folder to derive from")
    named = out.rsplit("/", 1)
    renamed = "/".join(named[:-1] + [named[-1].replace(BASE_FROM, BASE_TO)])
    subs = [{"literal": f"--role {BASE_FROM}", "replacement": f"--role {BASE_TO}", "why": why, "sha256": None},
            {"literal": lora.group(0), "replacement": "", "why": why, "sha256": None},
            {"literal": f"--out {out}", "replacement": f"--out {renamed}", "why": why, "sha256": None}]
    return apply_substitutions(command, subs)[0], subs


def prefetch_for(eval_command: str) -> str:
    """The eval command's steps before run_eval.py (the install), then run_eval.py --prefetch with its --model,
    --revision and --lora. Empty when the command does not call run_eval.py."""
    if "run_eval.py" not in eval_command:
        return ""
    parts = eval_command.split("&&")
    at = next(i for i, part in enumerate(parts) if "run_eval.py" in part)
    head, words = "&&".join(parts[:at]).strip(), shlex.split(parts[at])
    keep = [words[0], words[1], "--prefetch"]
    for flag in ("--model", "--revision", "--lora"):
        if flag in words:
            keep += [flag, words[words.index(flag) + 1]]
    return (head + " && " if head else "") + " ".join(shlex.quote(w) for w in keep)


def run_shell(command: str, cwd: str, env: dict, log_path: str) -> int:
    """Run a command through bash, its output to log_path and to this process's own output, so the launcher's log
    holds everything even when the run is killed."""
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(["bash", "-c", command], cwd=cwd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        for line in proc.stdout:
            log.write(line)
            print(line.decode("utf-8", "replace"), end="", flush=True)
        return proc.wait()


def git_out(fork: str, *args: str) -> str:
    return subprocess.run(["git", "-C", fork, *args], capture_output=True, text=True, check=False).stdout


def collect(paths: list, names: list) -> dict:
    """What a run left that its caller needs, since the container's files are gone when it returns: each file of
    the given names found under the output paths. A trainer_state.json gives its step and the last log entries; any
    other file is parsed as JSON (at most MAX_COLLECT bytes)."""
    found = {}
    for top in paths:
        for folder, _, files in os.walk(top):
            for name in sorted(set(files) & set(names)):
                path = os.path.join(folder, name)
                if os.path.getsize(path) > MAX_COLLECT:
                    continue
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                if name == "trainer_state.json":
                    data = {"global_step": data.get("global_step"), "log_history_tail": data.get("log_history", [])[-3:]}
                found[path] = data
    return found


def size_of(path: str) -> int | None:
    if os.path.isfile(path):
        return os.path.getsize(path)
    if os.path.isdir(path):
        return sum(os.path.getsize(os.path.join(d, f)) for d, _, names in os.walk(path) for f in names)
    return None


class Phase:
    def __init__(self, work: str, env: dict, fork: str = "", runner=run_shell, collect_names=()):
        self.work, self.env, self.fork, self.runner = work, env, fork, runner
        self.collect_names = list(collect_names)
        self.rows, self.logs, self.gpu_memory, self.eval_memory = [], {}, [], ""
        self.logdir = os.path.join(work, "logs")
        os.makedirs(self.logdir, exist_ok=True)

    def timed(self, step: str, literal: str, command: str, substitutions: list) -> int:
        """Run one command in the clone; record its time, exit code, git status after it and its named outputs."""
        path = os.path.join(self.logdir, step + ".log")
        t0 = time.time()
        rc = self.runner(command, self.fork, self.env, path)
        secs = int(time.time() - t0)
        if not os.path.exists(path):
            open(path, "wb").close()
        with open(path, encoding="utf-8", errors="replace") as f:
            self.logs[step] = "".join(f.readlines()[-LOG_TAIL:])
        outputs = [{"path": p, "exists": os.path.exists(p), "size": size_of(p)} for p in output_paths(command)]
        self.rows.append({"step": step, "seconds": secs, "exit": rc, "git_status": git_out(self.fork, "status",
                          "--porcelain").strip(), "command": literal, "run_command": command,
                          "substitutions": substitutions, "outputs": outputs,
                          "collected": collect([o["path"] for o in outputs if o["exists"]], self.collect_names)})
        print(f"{step}: exit {rc} after {secs} s", flush=True)
        return rc

    def memory(self, label: str) -> None:
        """GPU 0's memory used, free and total in MiB; empty where there is no nvidia-smi (the local dry run)."""
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total",
                                  "--format=csv,noheader,nounits", "-i", "0"], capture_output=True, text=True,
                                 env=self.env, check=False).stdout
        except FileNotFoundError:
            out = ""
        self.gpu_memory.append([label] + [x.strip() for x in out.strip().split(",")])

    def result(self, head: str, clone: dict, commands: dict) -> dict:
        machine = subprocess.run(["bash", "-c", "nvidia-smi --query-gpu=name,memory.total,driver_version "
                                  "--format=csv,noheader; nproc; df -h . | tail -n 1"],
                                 cwd=self.work, capture_output=True, text=True, env=self.env, check=False).stdout
        return {"head": head, "clone": clone, "rows": self.rows, "token_seen": any("TOKEN" in k for k in self.env), "pythonpath": self.env.get("PYTHONPATH"),
                "machine": machine, "gpu_memory": self.gpu_memory, "eval_memory": self.eval_memory,
                "logs": self.logs, "commands": commands}


def checkout(work: str, bundle: str, head: str, env: dict) -> tuple[str, dict]:
    """Clone the bundle and check out its head; returns the clone's path and {seconds, exit}."""
    fork = os.path.join(work, "fork")
    t0 = time.time()
    # a bundle of a remote-tracking branch has no branch a plain clone would take, so fetch every ref it holds
    run = subprocess.run(["bash", "-c", f"git init --quiet {shlex.quote(fork)} && git -C {shlex.quote(fork)} fetch "
                         f"--quiet {shlex.quote(bundle)} '+refs/*:refs/bundle/*' "
                         f"&& git -C {shlex.quote(fork)} checkout --quiet --detach {shlex.quote(head)}"],
                        cwd=work, env=env, capture_output=True, check=False)
    tail = run.stderr.decode("utf-8", "replace").splitlines()[-LOG_TAIL:]
    return fork, {"seconds": int(time.time() - t0), "exit": run.returncode, "stderr_tail": "\n".join(tail)}


def run_phase(phase: str, bundle: str, head: str, work: str, env: dict, settings: dict, runner=run_shell) -> dict:
    """One phase in the current container. settings: {"role": "tuned"|"base", "substitutions": [...],
    "collect": [file names to return from the output folders], "checkout_on_pythonpath": bool}. env is the
    environment every command gets; token and server variables are dropped from it."""
    if phase not in ("train", "eval"):
        raise PhaseRefused(f"unknown phase {phase}")
    env = {k: v for k, v in env.items() if k not in SERVER_VARS and "TOKEN" not in k}
    os.makedirs(work, exist_ok=True)
    fork, clone = checkout(work, bundle, head, env)
    if settings.get("checkout_on_pythonpath"):
        # The judges mount the checkout where the image's PYTHONPATH points, so the checkout's own halo package is
        # the one a command imports, not the copy baked into the image.
        env = env | {"PYTHONPATH": fork}
    ph = Phase(work, env, fork, runner, settings.get("collect") or ())
    if clone["exit"] != 0:
        return ph.result("", clone, {})
    actual = git_out(fork, "rev-parse", "HEAD").strip()
    c = read_manifest(fork)
    if not c["track"].startswith("ft-"):
        raise PhaseRefused(f"track {c['track']!r}: only a post-training track's commands run once, as the training run")
    if "VLLM_SERVER_URL=" in c["eval_command"]:
        raise PhaseRefused("the manifest's eval command sets VLLM_SERVER_URL; it should leave it unset")
    subs = settings.get("substitutions") or []
    if phase == "train":
        run, applied = apply_substitutions(c["run_command"], subs)
        ph.timed("run_command", c["run_command"], run, applied)
        if c["train_command"] and c["train_command"] != c["run_command"]:
            train, applied = apply_substitutions(c["train_command"], subs)
            ph.timed("finetune_command", c["train_command"], train, applied)
    else:
        command, derived = c["eval_command"], []
        if settings.get("role", BASE_FROM) == BASE_TO:
            command, derived = base_role(command)
        command, applied = apply_substitutions(command, subs)
        applied = derived + applied
        prefetch = prefetch_for(command)
        if prefetch and ph.timed("downloads", prefetch_for(c["eval_command"]), prefetch, applied) != 0:
            return ph.result(actual, clone, c)  # the eval would only repeat the failed downloads
        ph.memory("before eval_command")
        ph.timed("eval_command", c["eval_command"], command, applied)
        ph.memory("after eval_command")
        lines = [x for x in ph.logs["eval_command"].splitlines()
                 if re.search(r"starting: vllm serve|gpu memory|judge peak GPU memory|refused", x)]
        ph.eval_memory = "eval_command:\n" + ("\n".join(lines) or "  (no memory or launch lines in the log)") + "\n"
    return ph.result(actual, clone, c)


def summary(results: list) -> str:
    """One line per step of every phase, then GPU memory and the eval's own lines."""
    out = [f"{'step':20s} {'seconds':>8s} {'exit':>5s}  git status"]
    for res in results:
        out.append(f"{'clone':20s} {res['clone']['seconds']:>8d} {res['clone']['exit']:>5d}  head {res['head'][:12]}")
        out += [f"{r['step']:20s} {r['seconds']:>8d} {r['exit']:>5d}  {r['git_status'] or 'clean'}" for r in res["rows"]]
    mem = [m for res in results for m in res["gpu_memory"]]
    if mem:
        out += ["", "GPU memory (MiB, nvidia-smi on GPU 0): when, used, free, total"] + ["\t".join(m) for m in mem]
        out += ["", "From the eval's own log:"] + [res["eval_memory"].rstrip() for res in results if res["eval_memory"]]
    return "\n".join(out) + "\n"


def write_results(result: dict, path: str) -> None:
    """One phase's result as JSON at path."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
