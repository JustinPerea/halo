"""The go-public gate: one command that checks a Space commit and the entry folder before any visibility change.

  python -m space.go_public_gate --space-commit <40 hex> --work <new folder> [--repo ID] [--tools DIR] [--pins FILE]
                                 [--entry-root DIR] [--python EXE]

The Hub token is read from the environment by huggingface_hub (run it under the key wrapper); nothing here prints it.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

from huggingface_hub import snapshot_download

HERE = os.path.dirname(os.path.abspath(__file__))
SPACE_ID = "JustinGoodMachines/feeling-lines-field"
DEFAULT_TOOLS = os.path.join("~", ".cache", "halo-vis", "tools")
PINNED = ("check_entry.py", "check_entry_public.txt", "seeds.json", "allow-vis.txt")
COMMIT_SHAPE = re.compile(r"[0-9a-f]{40}")
SUMMARY = re.compile(r"scanned (\d+) files, (\d+) findings, (\d+) suppressed")
UNUSED_NOTE = re.compile(r"note: (\d+) allowlist entries matched nothing")
DATA_PREFIX = "globalThis.__spaceData = "
VENDOR_DIR = "vendor"
VENDOR_SUBDIR = "three"
NOT_CODE = {"data.js"}


class GateError(Exception):
    """A step of the gate failed; the message names the step and what broke."""


def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def validate_commit(commit: str) -> str:
    """The full 40-hex commit, else raises; a short or malformed value never reaches a download."""
    if not COMMIT_SHAPE.fullmatch(commit):
        raise GateError("--space-commit must be a full 40-character lowercase hex commit")
    return commit


def verify_pins(tools: str, pins_path: str) -> None:
    """Raises naming the first pinned tool file that is missing, unpinned or whose sha256 differs from its pin."""
    with open(pins_path, encoding="utf-8") as f:
        pins = json.load(f)
    for name in PINNED:
        path = os.path.join(tools, name)
        if name not in pins:
            raise GateError(f"step 1 pins: {name} has no entry in {os.path.basename(pins_path)}")
        if not os.path.isfile(path):
            raise GateError(f"step 1 pins: {name} is missing from {tools}")
        if sha256_file(path) != pins[name]:
            raise GateError(f"step 1 pins: {name} does not match its pinned sha256")


def list_files(folder: str) -> list:
    """Relative paths of every file under folder, skipping hidden directories (the download's own cache)."""
    out = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        out.extend(os.path.relpath(os.path.join(root, fn), folder) for fn in sorted(files))
    return out


def verify_vendor(space_dir: str, vendor_pin_path: str) -> int:
    """Checks vendor/three/ against VENDOR.json: every pinned file present with its sha256, no other file; returns the count."""
    with open(vendor_pin_path, encoding="utf-8") as f:
        pin = json.load(f)
    want = {os.path.join(VENDOR_DIR, VENDOR_SUBDIR, os.path.basename(member)): meta["sha256"]
            for member, meta in pin["files"].items()}
    have = [rel for rel in list_files(space_dir) if rel.split(os.sep)[0] == VENDOR_DIR]
    for rel in have:
        if rel not in want:
            raise GateError(f"step 3 vendor: {rel} is not listed in VENDOR.json")
    for rel, digest in want.items():
        path = os.path.join(space_dir, rel)
        if not os.path.isfile(path):
            raise GateError(f"step 3 vendor: {rel} is listed in VENDOR.json and missing from the Space")
        if sha256_file(path) != digest:
            raise GateError(f"step 3 vendor: {rel} does not match VENDOR.json")
    return len(want)


def decode_inline_payloads(data_js: bytes) -> dict:
    """File name to scannable text for every payload of a staged data.js; fails closed.

    A text payload is its own text. A base64 payload is decoded and read as UTF-8 with errors replaced, its null
    bytes turned to spaces so the checker reads it as text. An unknown encoding or malformed base64 raises.
    """
    body = data_js.decode("utf-8").strip()
    if not body.startswith(DATA_PREFIX) or not body.endswith(";"):
        raise GateError("step 4 decode: data.js is not the inline payload form")
    payload = json.loads(body[len(DATA_PREFIX):-1])
    out = {}
    for name, item in payload.items():
        if os.path.basename(name) != name or name.startswith("."):
            raise GateError("step 4 decode: a payload name is not a plain file name")
        enc = item.get("enc")
        if enc == "text":
            out[name] = item["data"]
        elif enc == "base64":
            try:
                raw = base64.b64decode(item["data"], validate=True)
            except ValueError:
                raise GateError(f"step 4 decode: payload {name} is not valid base64") from None
            out[name] = raw.decode("utf-8", errors="replace").replace("\x00", " ")
        else:
            raise GateError(f"step 4 decode: payload {name} has an unknown encoding {enc!r}")
    return out


def build_scan_folder(space_dir: str, scan_dir: str) -> int:
    """Every decoded payload at data/<name>.txt beside the Space's own code files; returns the payload count."""
    os.makedirs(os.path.join(scan_dir, "data"))
    for rel in list_files(space_dir):
        if rel.split(os.sep)[0] == VENDOR_DIR or rel in NOT_CODE:
            continue
        target = os.path.join(scan_dir, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(os.path.join(space_dir, rel), target)
    data_js = os.path.join(space_dir, "data.js")
    if not os.path.isfile(data_js):
        raise GateError("step 4 decode: the Space has no data.js")
    with open(data_js, "rb") as f:
        texts = decode_inline_payloads(f.read())
    for name, text in texts.items():
        with open(os.path.join(scan_dir, "data", name + ".txt"), "w", encoding="utf-8") as f:
            f.write(text)
    return len(texts)


def run_process(argv: list) -> tuple:
    done = subprocess.run(argv, capture_output=True, text=True, check=False)
    return done.returncode, done.stdout, done.stderr


def run_checker(runner, python: str, tools: str, root: str, repo: str, step: str) -> dict:
    """Runs the pinned checker on root with every path explicit; returns files, findings, suppressed and unused counts."""
    argv = [python, "-I", "-B", os.path.join(tools, "check_entry.py"), "--root", root, "--repo", repo,
            "--seeds", os.path.join(tools, "seeds.json"), "--public", os.path.join(tools, "check_entry_public.txt"),
            "--allow", os.path.join(tools, "allow-vis.txt")]
    code, out, err = runner(argv)
    found = SUMMARY.search(out)
    if code not in (0, 1) or not found:
        raise GateError(f"{step}: the checker did not finish (exit {code})")
    unused = UNUSED_NOTE.search(err)
    return {"files": int(found.group(1)), "findings": int(found.group(2)), "suppressed": int(found.group(3)),
            "unused": int(unused.group(1)) if unused else 0}


def download_space(repo: str, commit: str, dest: str) -> None:
    snapshot_download(repo_id=repo, repo_type="space", revision=commit, local_dir=dest)


def prepare_work(work: str) -> None:
    """Creates the fresh work folder; refuses one that exists and holds anything."""
    if os.path.exists(work) and (not os.path.isdir(work) or os.listdir(work)):
        raise GateError(f"--work {work} exists and is not an empty folder")
    os.makedirs(work, exist_ok=True)


def run_gate(args, download=download_space, runner=run_process) -> str:
    """Runs the steps in order and returns the output lines; raises GateError naming the step that broke."""
    commit = validate_commit(args.space_commit)
    tools = os.path.expanduser(args.tools)
    pins = os.path.expanduser(args.pins) if args.pins else os.path.join(tools, "pins.json")
    work = os.path.abspath(os.path.expanduser(args.work))
    repo_root = os.path.dirname(os.path.abspath(args.entry_root))
    verify_pins(tools, pins)
    prepare_work(work)
    space_dir, scan_dir = os.path.join(work, "space"), os.path.join(work, "scan")
    download(args.repo, commit, space_dir)
    verify_vendor(space_dir, os.path.join(args.entry_root, "space", "VENDOR.json"))
    build_scan_folder(space_dir, scan_dir)
    on_space = run_checker(runner, args.python, tools, scan_dir, repo_root, "step 5 space scan")
    if on_space["findings"] or on_space["unused"]:
        raise GateError(f"step 5 space scan: {on_space['findings']} findings, {on_space['unused']} unused allowlist entries")
    on_entry = run_checker(runner, args.python, tools, os.path.abspath(args.entry_root), repo_root, "step 6 entry scan")
    if on_entry["findings"] or on_entry["suppressed"]:
        raise GateError(f"step 6 entry scan: {on_entry['findings']} findings, {on_entry['suppressed']} suppressed")
    files = on_space["files"] + on_entry["files"]
    suppressed = on_space["suppressed"] + on_entry["suppressed"]
    return f"space_commit={commit}\nGO_PUBLIC_GATE_OK files={files} findings=0 suppressed={suppressed}"


def main(argv=None, download=download_space, runner=run_process) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space-commit", required=True)
    ap.add_argument("--repo", default=SPACE_ID)
    ap.add_argument("--tools", default=DEFAULT_TOOLS)
    ap.add_argument("--pins")
    ap.add_argument("--work", required=True)
    ap.add_argument("--entry-root", default=os.path.dirname(HERE))
    ap.add_argument("--python", default="/opt/homebrew/bin/python3.12")
    args = ap.parse_args(argv)
    try:
        print(run_gate(args, download, runner))
    except (GateError, OSError, ValueError, KeyError) as e:
        print(f"go_public_gate: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
