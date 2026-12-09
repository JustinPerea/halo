"""The rehearsal's local half: what runs on this machine before a Modal launch, and the free dry run.

    python entry/rehearsal/launch.py dry-run --phase train --out RESULTS.json     # no Modal, no spend

`prepare` refuses a bundle that is not origin/ft-mistral's head, checks the two private-repo substitutions against
the shipped files and the Hub's recorded hashes, and prices the launch against the spend guard. Standard library
only (the container reads the manifest with its own yaml).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rehearsal import steps  # noqa: E402

CACHE = os.path.join(os.path.expanduser("~"), ".cache", "halo-vis")
REHEARSAL = os.path.join(CACHE, "rehearsal")
PHASE_CAP_USD = 23.15  # the spend before phase 5 (8.15) plus the phase's budget (15)
COLLECT = ["score.json", "trainer_state.json"]  # what the container returns from the outputs
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
REMOTE_TRAIN_FILE = "/rehearsal/inputs/halo_train.jsonl"
REMOTE_ADAPTER = "/rehearsal/inputs/adapter-116"


class Refused(RuntimeError):
    """The launch must not start."""


def file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def git_blob_id(path: str) -> str:
    """The id git gives a file's content (what `git hash-object` prints)."""
    with open(path, "rb") as f:
        data = f.read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 - git's own object id


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def stage_adapter(checkpoint: str, dest: str) -> None:
    """Copy only the adapter's two files out of a checkpoint folder."""
    os.makedirs(dest, exist_ok=True)
    for name in ADAPTER_FILES:
        shutil.copyfile(os.path.join(checkpoint, name), os.path.join(dest, name))


def build_substitutions(pin: dict, adapter: dict, hub_meta: dict, train_file: str, adapter_dir: str) -> dict:
    """The substitutions per phase ("train", "eval-tuned"), each checked against a recorded hash; raises Refused on
    a mismatch. pin is the dataset's PIN.json, adapter the training run's hub.json, hub_meta the Hub's file metadata
    for the adapter repository at its pinned commit (hub_meta.py)."""
    got = file_sha256(train_file)
    if got != pin["sha256"]:
        raise Refused(f"the shipped training file's sha256 {got} is not the pin's {pin['sha256']}")
    if hub_meta["repo"] != adapter["repo"] or hub_meta["revision"] != adapter["commit"]:
        raise Refused("the Hub metadata is not for the adapter repository at the pinned commit")
    files = {}
    for name in ADAPTER_FILES:
        meta = hub_meta["files"][name]
        path = os.path.join(adapter_dir, name)
        if name.endswith(".safetensors"):
            want, have, how = meta["lfs_sha256"], file_sha256(path), "sha256 equals the Hub's LFS sha256"
        else:
            want, have, how = meta["blob_id"], git_blob_id(path), "git blob id equals the Hub's blob id"
        if have != want:
            raise Refused(f"{name}: {how.split(' equals')[0]} {have} is not the Hub's {want}")
        files[name] = {"value": have, "compared": how}
    rev = adapter["commit"][:8]
    return {
        "train": [{"literal": f"{pin['repo']}::{pin['path']}", "replacement": REMOTE_TRAIN_FILE,
                   "why": "private dataset repository replaced by the shipped training file",
                   "sha256": got, "compared": f"sha256 equals the pin in PIN.json (dataset revision "
                                              f"{pin['revision'][:8]})"}],
        "eval-tuned": [{"literal": adapter["repo"], "replacement": REMOTE_ADAPTER,
                        "why": "private adapter repository replaced by the shipped checkpoint-116 adapter files",
                        "sha256": files[ADAPTER_FILES[1]]["value"],
                        "compared": f"at Hub commit {rev}: adapter_model.safetensors {files[ADAPTER_FILES[1]]['compared']}"
                                    f"; adapter_config.json {files[ADAPTER_FILES[0]]['compared']} "
                                    f"({files[ADAPTER_FILES[0]]['value']})"}],
        "eval-base": []}


def bundle_head(bundle: str) -> str:
    out = subprocess.run(["git", "bundle", "list-heads", bundle], capture_output=True, text=True, check=True).stdout
    return out.split()[0]


def spent_usd(spend_dir: str) -> float:
    return float(read_json(os.path.join(spend_dir, "spend-modal.json"))["spent_usd"])


def gate(spent: float, worst: float, cap: float = PHASE_CAP_USD) -> str:
    """The gate line for a launch; raises Refused when the spend plus its worst case is above the cap."""
    line = f"gate: spent ${spent:.4f} + worst case ${worst:.4f} = ${spent + worst:.4f} against ${cap:.2f}"
    if spent + worst > cap:
        raise Refused(line + ": refused")
    return line + ": ok"


def prepare(phase: str, role: str, bundle: str, worst_usd: float, spend_dir: str, repo: str, paths: dict) -> dict:
    """Everything a launch needs: the settings for steps.run_phase, the bundle's head and the gate line. Refuses
    before anything is sent when the bundle is not origin/ft-mistral's head or the gate fails."""
    if not os.path.isfile(bundle):
        raise Refused(f"no bundle at {bundle}")
    head = bundle_head(bundle)
    want = subprocess.run(["git", "-C", repo, "rev-parse", "origin/ft-mistral"], capture_output=True, text=True,
                          check=True).stdout.strip()
    if head != want:
        raise Refused(f"the bundle's head {head[:12]} is not origin/ft-mistral {want[:12]}; make a new bundle")
    key = "train" if phase == "train" else f"eval-{role}"
    subs = build_substitutions(read_json(paths["pin"]), read_json(paths["adapter"]), read_json(paths["hub_meta"]),
                               paths["train_file"], paths["adapter_dir"])
    if key not in subs:
        raise Refused(f"no substitutions for phase {phase} role {role}")
    line = gate(spent_usd(spend_dir), worst_usd)
    return {"head": head, "gate": line, "settings": {"role": role, "substitutions": subs[key], "collect": COLLECT,
                             "checkout_on_pythonpath": phase == "train"}}


def default_paths() -> dict:
    return {"pin": os.path.join(CACHE, "inputs", "feeling-lines-sft", "PIN.json"),
            "adapter": os.path.join(CACHE, "runs", "train-1", "hub.json"),
            "hub_meta": os.path.join(REHEARSAL, "inputs", "hub-meta.json"),
            "train_file": os.path.join(CACHE, "inputs", "feeling-lines-sft", "halo_train.jsonl"),
            "adapter_dir": os.path.join(REHEARSAL, "inputs", "adapter-116")}


def stub_runner(command: str, cwd: str, env: dict, log_path: str) -> int:
    """Stands in for a run: records nothing but that the command was not executed."""
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("dry run: the command was not executed\n")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=["dry-run"])
    ap.add_argument("--phase", choices=["train", "eval"], required=True)
    ap.add_argument("--role", default="tuned", choices=["tuned", "base"])
    ap.add_argument("--bundle", default=os.path.join(REHEARSAL, "fork.bundle"))
    ap.add_argument("--repo", required=True, help="the worktree whose origin/ft-mistral the bundle must match")
    ap.add_argument("--spend-dir", default=os.path.join(CACHE, "spend"))
    ap.add_argument("--worst-usd", type=float, default=0.0, help="the launch's worst case, for the printed gate")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        plan = prepare(args.phase, args.role, args.bundle, args.worst_usd, args.spend_dir, args.repo, default_paths())
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(plan["gate"])
    work = tempfile.mkdtemp(prefix="rehearsal-dry-")
    try:
        result = steps.run_phase(args.phase, args.bundle, plan["head"], work, dict(os.environ), plan["settings"],
                                 runner=stub_runner)
    except steps.PhaseRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    finally:
        shutil.rmtree(work, ignore_errors=True)
    steps.write_results(result, args.out)
    print(f"dry run at head {result['head'][:12]}: {len(result['rows'])} step(s), results in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
