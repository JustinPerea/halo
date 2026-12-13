"""The rehearsal's steps for a target that runs each step inside Halo's image itself (Modal), not through docker.
rehearse.sh does the same on a plain GPU machine with docker; the two read the manifest and order the steps the
same way. Standard library only, so it runs in any image; yaml is the image's own.

    phase "train": a fresh checkout from the git bundle; run.command (on an ft- track once, as the training run;
                   otherwise RUN_REPEATS times on the base commit and on ours) and finetune.command when it differs.
    phase "eval":  a fresh checkout; the downloads step (PREFETCH_COMMAND, else the eval command's install and
                   run_eval.py --prefetch with the same model flags), then the eval command EVAL_REPEATS times, with
                   nvidia-smi memory before and after each run and the eval's own memory and launch lines.

Each phase returns {"rows": [[step, seconds, exit, limit_seconds], ...], "logs": {step: tail}, "commands": {...},
"machine": str, "gpu_memory": [...], "eval_memory": str}. summary() formats rows as rehearse.sh's summary.txt.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time

LOG_TAIL = 200  # lines of each step's log returned to the caller (the full log stays in the container)


def read_manifest(fork: str) -> dict:
    """The manifest's commands and track, read with the image's yaml (as rehearse.sh reads them)."""
    import yaml  # the image's own; not needed to import this module
    with open(os.path.join(fork, "competition", "submission.yaml"), encoding="utf-8") as f:
        m = yaml.safe_load(f)
    ev = (m.get("finetune") or {}).get("eval_command") or ""
    return {"base_commit": m.get("base_commit") or "", "track": str(m.get("track") or ""),
            "run_command": (m.get("run") or {}).get("command") or "",
            "train_command": (m.get("finetune") or {}).get("command") or "",
            "eval_command": ev, "prefetch_command": prefetch_for(str(m.get("track") or ""), ev)}


def prefetch_for(track: str, eval_command: str) -> str:
    """On an ft- track: the eval command's install, then run_eval.py --prefetch with its --model, --revision and
    --lora. Empty otherwise."""
    if not track.startswith("ft-") or "run_eval.py" not in eval_command:
        return ""
    parts = eval_command.split("&&")
    at = next(i for i, part in enumerate(parts) if "run_eval.py" in part)
    head, call = "&&".join(parts[:at]), parts[at]  # the steps before run_eval.py (the install), then its call
    words = shlex.split(call)
    keep = [words[0], words[1], "--prefetch"]
    for flag in ("--model", "--revision", "--lora"):
        if flag in words:
            keep += [flag, words[words.index(flag) + 1]]
    return (head.strip() + " && " if head.strip() else "") + " ".join(shlex.quote(w) for w in keep)


class Phase:
    def __init__(self, work: str, env: dict):
        self.work, self.env = work, env
        self.rows, self.logs, self.gpu_memory, self.eval_memory = [], {}, [], ""
        self.logdir = os.path.join(work, "logs")
        os.makedirs(self.logdir, exist_ok=True)

    def timed(self, name: str, limit: int, cmd: str, cwd: str) -> int:
        path = os.path.join(self.logdir, name + ".log")
        t0 = time.time()
        with open(path, "wb") as log:
            rc = subprocess.run(["bash", "-c", cmd], cwd=cwd, env=self.env, stdout=log, stderr=subprocess.STDOUT).returncode
        secs = int(time.time() - t0)
        self.rows.append([name, secs, rc, limit])
        with open(path, encoding="utf-8", errors="replace") as f:
            self.logs[name] = "".join(f.readlines()[-LOG_TAIL:])
        print(f"{name}: exit {rc} after {secs} s", flush=True)
        return rc

    def memory(self, label: str) -> None:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total",
                              "--format=csv,noheader,nounits", "-i", "0"], capture_output=True, text=True,
                             env=self.env)
        self.gpu_memory.append([label] + [x.strip() for x in out.stdout.strip().split(",")])

    def result(self, commands: dict) -> dict:
        machine = subprocess.run(["bash", "-c", "nvidia-smi --query-gpu=name,memory.total,driver_version "
                                  "--format=csv,noheader; nproc; df -h . | tail -n 1"],
                                 cwd=self.work, capture_output=True, text=True, env=self.env).stdout
        return {"rows": self.rows, "logs": self.logs, "commands": commands, "machine": machine,
                "gpu_memory": self.gpu_memory, "eval_memory": self.eval_memory}


def checkout(ph: Phase, bundle: str, branch: str, at: str | None = None) -> str | None:
    """Clone the bundle to WORK/fork, or to `at` when given. A folder already at `at` (the image's own Halo at
    /workspace) is moved aside to `at`.image first, so the checkout is what that path holds, as rehearse.sh's
    `-v checkout:/workspace` and the judges' whitehalo launch make it."""
    fork = at or os.path.join(ph.work, "fork")
    if at and os.path.lexists(at):
        os.rename(at, at + ".image")
    if ph.timed("clone", 0, f"git clone --branch {shlex.quote(branch)} {shlex.quote(bundle)} {shlex.quote(fork)}",
                ph.work) != 0:
        return None
    return fork


def run_phase(phase: str, bundle: str, branch: str, work: str, env: dict, settings: dict,
              checkout_at: str | None = None) -> dict:
    """One phase in the current container. env is the environment every command gets (rehearse.sh's docker -e
    list); VLLM_SERVER_URL and the other server variables are never in it. checkout_at puts the checkout at that
    path (the Modal target passes /workspace, where PYTHONPATH points), with every command run from there."""
    env = {k: v for k, v in env.items() if k not in ("VLLM_SERVER_URL", "JUDGE_SERVER_URL", "HALO_VLLM_API_KEY")}
    ph = Phase(work, env)
    fork = checkout(ph, bundle, branch, checkout_at)
    if fork is None:
        return ph.result({})
    c = read_manifest(fork)
    if "VLLM_SERVER_URL=" in c["eval_command"]:
        ph.rows.append(["manifest_check", 0, 1, 0])
        ph.logs["manifest_check"] = "the manifest's eval command sets VLLM_SERVER_URL; it should leave it unset\n"
        return ph.result(c)
    if phase == "train":
        if c["track"].startswith("ft-"):
            if settings.get("SKIP_TRAIN") != "1" and c["run_command"]:
                ph.timed("train_command", 0, c["run_command"], fork)
            if c["train_command"] and c["train_command"] != c["run_command"] and settings.get("SKIP_TRAIN") != "1":
                ph.timed("finetune_command", 0, c["train_command"], fork)
        elif c["run_command"]:
            base = os.path.join(work, "base")
            subprocess.run(["bash", "-c", f"git clone --quiet {shlex.quote(fork)} {shlex.quote(base)} && "
                            f"git -C {shlex.quote(base)} checkout --quiet {shlex.quote(c['base_commit'])}"], check=False)
            for i in range(1, int(settings.get("RUN_REPEATS", "2")) + 1):
                ph.timed(f"run_command_base_{i}", 1800, c["run_command"], base)
                ph.timed(f"run_command_ours_{i}", 1800, c["run_command"], fork)
    elif phase == "eval":
        prefetch = settings.get("PREFETCH_COMMAND") or c["prefetch_command"]
        if prefetch:
            ph.timed("downloads", 1800, prefetch, fork)
        for i in range(1, int(settings.get("EVAL_REPEATS", "1")) + 1):
            ph.memory(f"before eval_command_{i}")
            ph.timed(f"eval_command_{i}", 7200, c["eval_command"], fork)
            ph.memory(f"after eval_command_{i}")
            lines = [x for x in ph.logs[f"eval_command_{i}"].splitlines()
                     if re.search(r"starting: vllm serve|gpu memory|judge peak GPU memory|refused", x)]
            ph.eval_memory += f"eval_command_{i}:\n" + ("\n".join(lines) or "  (no memory or launch lines in the log)") + "\n"
    else:
        raise ValueError(f"unknown phase {phase}")
    return ph.result(c)


def summary(results: list) -> str:
    """rehearse.sh's summary.txt for the rows of every phase, then GPU memory and the eval's own lines."""
    rows = [r for res in results for r in res["rows"]]
    other = sum(r[1] for r in rows if r[0].startswith("run_command") or r[0] == "downloads")
    out = [f"{'step':28s} {'seconds':>8s} {'exit':>5s} {'limit':>6s}  verdict"]
    for name, secs, rc, limit in rows:
        verdict = "FAILED" if rc != 0 else ("OVER LIMIT" if limit and secs > limit else "ok")
        out.append(f"{name:28s} {secs:>8d} {rc:>5d} {limit or '-':>6}  {verdict}")
    out.append(f"run.command and downloads: {other} s of the 1800 s that everything apart from training and eval "
               f"has ({'ok' if other <= 1800 else 'OVER LIMIT'}), counting downloads there (the strict reading)")
    mem = [m for res in results for m in res["gpu_memory"]]
    if mem:
        out += ["", "GPU memory (MiB, nvidia-smi on GPU 0): when, used, free, total"] + ["\t".join(m) for m in mem]
        out += ["", "From the eval's own log (the launch lines, free GiB as the judge loads, the judge's peak):"]
        out += [res["eval_memory"].rstrip() for res in results if res["eval_memory"]]
    return "\n".join(out) + "\n"


def write_results(results: list, out_dir: str) -> str:
    """results/ as rehearse.sh writes it: summary.txt, commands.txt, machine.txt, one log tail per step."""
    os.makedirs(out_dir, exist_ok=True)
    text = summary(results)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(text)
    c = next((r["commands"] for r in results if r["commands"]), {})
    with open(os.path.join(out_dir, "commands.txt"), "w") as f:
        f.write("".join(f"{k}: {v}\n" for k, v in c.items()) + "VLLM_SERVER_URL: unset (the eval starts its own server)\n")
    with open(os.path.join(out_dir, "machine.txt"), "w") as f:
        f.write("\n".join(r["machine"] for r in results))
    for r in results:
        for name, tail in r["logs"].items():
            with open(os.path.join(out_dir, name + ".log"), "a") as f:
                f.write(tail)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    return text
