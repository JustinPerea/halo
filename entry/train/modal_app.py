"""Training on Modal: Halo's Hopper image on one H100, files kept on a Modal Volume.

  modal run entry/train/modal_app.py::check_images                                  # imports only, no GPU
  modal run entry/train/modal_app.py::smoke --data DATASET/halo_train.jsonl --run NAME
  modal run entry/train/modal_app.py::train --data DATASET/halo_train.jsonl --run NAME
  modal run entry/train/modal_app.py::general_parity --run NAME [--limit N]
  modal run entry/train/modal_app.py::general_check --run NAME --adapter-run TRAIN_RUN [--seeds 0,1,2]
  modal run entry/train/modal_app.py::dev_lines --items-dir DIR --bank TRAIN_BANK.json --run NAME --adapter-run TRAIN_RUN
  modal run entry/train/modal_app.py::eval_order --bank BANK.json --settings SETTINGS.json --run NAME
  modal run entry/train/modal_app.py::dev_judge --spec SPEC.json --bank TRAIN_BANK.json --run NAME
  modal run entry/train/modal_app.py::eval_seeds --bank HELDOUT.json --settings SETTINGS.json --run NAME \
      --adapter-run TRAIN_RUN [--seeds 0,1,2] [--roles base,tuned]
  REHEARSAL_BUNDLE=FORK.bundle modal run entry/train/modal_app.py::rehearse --phase train|eval \
      [--role tuned|base] --out RESULTS.json

`check_images` prints the installed Halo package version in each image and fails unless it is 1.3.0 (the
training image must have it; the eval image is checked only if Halo is installed there). `smoke` runs entry/train/smoke.sh: the import check, the rendered-row check, 5 training steps with the adapter saved at step 5, and the adapter-key check. `train` runs
the full LoRA SFT of entry/train/sft_feeling_lines_lora_ministral3.yaml. The dataset file is copied to the volume under
inputs/<sha256 prefix>-<name>, so a run names the exact data it read; checkpoints and logs go to runs/<NAME>/.
`general_parity` scores the base model's general check twice, through transformers in the training image and
through vLLM in the eval image, and serves a zero-initialised LoRA (made with peft in the training image, so
its adapter side must match the base) beside the base in the vLLM run. Reports go to runs/<NAME>/general-*/.
Nothing is pushed to the Hub from here.

Each entrypoint takes `--purpose TEXT` (one line, no |) and records every remote call in the platform ledger
when it ends, on success or failure: app id, function, GPU, wall-clock seconds and the estimated cost at Modal's
listed price (entry/providers/modal_runs.py). Every call first passes the $50 spend guard
(entry/providers/spend_guard.py): the call's timeout at the H100 price is reserved before it runs, and a call that
would pass the cap is refused. The machine ledger is HALO_PLATFORM_LEDGER, else ~/.cache/halo-vis/platform-ledger.md;
HALO_PLATFORM_LEDGER=off refuses the call, since a paid run needs a ledger.

The images are Halo's published 1.3.0 tags. Modal's Image Builder 2025.06 or newer keeps Modal's runtime apart
from Halo's packages (Halo's Modal guide); set MODAL_IMAGE_BUILDER_VERSION=2025.06 if the workspace is older.
No secret is attached: the model and data are public, as in the judges' rerun.
"""
from __future__ import annotations

import filecmp
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROUTES = HERE.parent / "eval" / "serve_routes.json"
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
EVAL_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME = "halo-vis-runs"
MNT = "/mnt/halo"
CODE = "/opt/feeling/train"
ENTRY_CODE = "/opt/feeling/entry"
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"

# "H100!", not "H100": Modal may otherwise run an H100 request on an H200 at the same price (modal.com/docs/guide/gpu,
# "Automatic upgrades to H200s"; smoke-mock-1 landed on one on Dec 4). The manifest declares one H100.
GPU = "H100!"
HALO_VERSION = "1.3.0"  # RULES.md, Technical limits: Halo 1.3.0 and whitehalo==1.3.0 only


def halo_version_check(required: bool) -> str:
    """Python that prints the installed Halo package version (whitehalo, else halo) and exits 1 unless it is
    HALO_VERSION. Where Halo is not installed, it exits 1 when required and passes otherwise."""
    return ("import importlib.metadata as md, sys\n"
            "v = None\n"
            "for name in ('whitehalo', 'halo'):\n"
            "    try:\n"
            "        v = md.version(name); print(f'Halo package {name} {v}'); break\n"
            "    except md.PackageNotFoundError:\n"
            "        pass\n"
            f"if v is None:\n"
            f"    print('Halo package not installed'); sys.exit({1 if required else 0})\n"
            f"if v != {HALO_VERSION!r}:\n"
            f"    print('Halo version ' + v + ', need {HALO_VERSION}'); sys.exit(1)\n")


ENV = {
    "PYTHONPATH": "/workspace",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": f"{MNT}/hf",
    "HF_DATASETS_CACHE": f"{MNT}/hf/datasets",
    "TMPDIR": f"{MNT}/tmp",
    "HALO_DATA_ROOT": MNT,
}

# Seconds each remote function may run; the spend guard reserves a call's worst case from this table.
TIMEOUTS = {
    "check_train_image": 20 * 60,
    "check_eval_image": 20 * 60,
    "smoke_remote": 30 * 60,
    "train_remote": 45 * 60,
    "make_zero_adapter": 20 * 60,
    "general_transformers": 60 * 60,
    "general_vllm": 60 * 60,
    "general_vllm_adapter": 60 * 60,
    "dev_lines_remote": 60 * 60,
    "eval_order_remote": 90 * 60,
    "dev_judge_remote": 60 * 60,
    "eval_seed_remote": 45 * 60,
    "rescore_remote": 20 * 60,
    "curve_lines_remote": 45 * 60,
    "curve_judge_remote": 25 * 60,
    "embed_remote": 15 * 60,
    "rehearsal_train_remote": 30 * 60,
    "rehearsal_eval_remote": 45 * 60,
}

app = modal.App("feeling-lines-ministral")
# The entry folder rides along (mounted at start, not built into the image) for the general check's runs.
_ENTRY_IGNORE = ["**/__pycache__", "**/tests/fixtures"]
train_image = (modal.Image.from_registry(TRAIN_IMAGE).entrypoint([]).env(ENV).add_local_dir(HERE, CODE)
               .add_local_dir(HERE.parent, ENTRY_CODE, ignore=_ENTRY_IGNORE))
# The vLLM image, as Halo's Modal guide sets it up ("Serving with vLLM", human-docs/modal.md on the competition
# branch from Dec 4): Modal's own client installed into the image, so Modal starts from the image's packages,
# and the image's PYTHONPATH kept as it is, since its first entry loads Halo's vLLM patches. The development
# routes stay off on a server that only answers requests.
EVAL_ENV = {k: v for k, v in ENV.items() if k != "PYTHONPATH"} | {"VLLM_SERVER_DEV_MODE": "0"}
eval_image = (modal.Image.from_registry(EVAL_IMAGE).entrypoint([])
              .run_commands('test -e /usr/local/bin/python || ln -s "$(command -v python3)" /usr/local/bin/python',
                            f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
              .env(EVAL_ENV)
              .add_local_dir(HERE.parent, ENTRY_CODE, ignore=_ENTRY_IGNORE))
volume = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)

# The rehearsal: the manifest's commands from a clean clone of a git bundle in the same two Halo images, with no
# entry mount, no volume and no secret, so every download starts cold. The inputs that stand in for the two private
# Hub repositories ride in the image (entry/rehearsal/launch.py checks their hashes before a launch).
REHEARSAL_DIR = "/rehearsal"
REHEARSAL_BUNDLE = os.environ.get("REHEARSAL_BUNDLE", "")
REHEARSAL_STEPS = HERE.parent / "rehearsal" / "steps.py"
REHEARSAL_HOME = Path.home() / ".cache" / "halo-vis" / "rehearsal"
REHEARSAL_TRAIN_FILE = Path.home() / ".cache" / "halo-vis" / "inputs" / "feeling-lines-sft" / "halo_train.jsonl"
REHEARSAL_ADAPTER = REHEARSAL_HOME / "inputs" / "adapter-116"
SCRATCH = "/scratch"
REHEARSAL_ENV = {k: v.replace(MNT, SCRATCH) for k, v in ENV.items() if k != "PYTORCH_CUDA_ALLOC_CONF"} | {
    "HF_HUB_DISABLE_TELEMETRY": "1"}


def _rehearsal_image(ref: str, env: dict, needs_modal_client: bool) -> modal.Image:
    img = modal.Image.from_registry(ref).entrypoint([])
    if needs_modal_client:
        img = img.run_commands('test -e /usr/local/bin/python || ln -s "$(command -v python3)" /usr/local/bin/python',
                               f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    img = img.env(env).add_local_file(REHEARSAL_STEPS, f"{REHEARSAL_DIR}/steps.py")
    if modal.is_local() and REHEARSAL_BUNDLE:
        img = img.add_local_file(REHEARSAL_BUNDLE, f"{REHEARSAL_DIR}/fork.bundle")
        img = img.add_local_file(REHEARSAL_TRAIN_FILE, f"{REHEARSAL_DIR}/inputs/halo_train.jsonl")
        img = img.add_local_dir(REHEARSAL_ADAPTER, f"{REHEARSAL_DIR}/inputs/adapter-116")
    return img


rehearsal_train_image = _rehearsal_image(TRAIN_IMAGE, REHEARSAL_ENV, needs_modal_client=False)
rehearsal_eval_image = _rehearsal_image(
    EVAL_IMAGE, {k: v for k, v in REHEARSAL_ENV.items() if k != "PYTHONPATH"} | {"VLLM_SERVER_DEV_MODE": "0"},
    needs_modal_client=True)


def _dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "inputs", "runs"):
        (Path(MNT) / sub).mkdir(parents=True, exist_ok=True)


def _landed_gpu() -> str | None:
    """The GPU this container got, as nvidia-smi names it; None without a GPU."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30)
        names = [x.strip() for x in out.stdout.splitlines() if x.strip()]
        return ", ".join(dict.fromkeys(names)) or None
    except Exception:  # noqa: BLE001 - no GPU, or no nvidia-smi
        return None


def _result(rc: int) -> dict:
    """What a remote function returns: its exit code and the GPU it landed on, for the platform ledger."""
    gpu = _landed_gpu()
    print(f"landed GPU: {gpu or 'none'}")
    return {"rc": rc, "gpu_landed": gpu}


def _rc(result) -> int:
    """The exit code from a remote function's result (an older deploy may still return a bare int)."""
    return result["rc"] if isinstance(result, dict) else result


def _run(cmd: list, log_path: Path) -> int:
    """Run a command, writing its output to log_path on the volume and to this function's log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in proc.stdout:
            log.write(line)
            print(line.decode("utf-8", "replace"), end="")
        return proc.wait()


@app.function(image=train_image, volumes={MNT: volume}, timeout=TIMEOUTS["check_train_image"])
def check_train_image() -> int:
    """The first check of the GPU session (Halo's version, then imports), with no GPU attached."""
    _dirs()
    log = Path(MNT) / "runs" / "image-checks" / "train.log"
    rc = _run(["python", "-c", halo_version_check(required=True)], log)
    if rc:
        return _result(rc)
    return _result(_run(["python", "-c", "import halo.model_loading.model_preparation, halo.model_loading.finalization;"
                 "import torch, transformers, peft, trl, datasets, pyarrow, yaml;"
                 "print({m.__name__: getattr(m, '__version__', '?') for m in "
                 "(torch, transformers, peft, trl, datasets, pyarrow)})"],
                Path(MNT) / "runs" / "image-checks" / "train.log"))


@app.function(image=eval_image, volumes={MNT: volume}, timeout=TIMEOUTS["check_eval_image"])
def check_eval_image() -> int:
    """The eval image has what entry/eval/run_eval.py and the general check import, and Halo at 1.3.0 if it is
    installed there."""
    _dirs()
    rc = _run(["python", "-c", halo_version_check(required=False)], Path(MNT) / "runs" / "image-checks" / "eval.log")
    if rc:
        return _result(rc)
    # Each module on its own line, so one missing module does not hide the next (peft hid pyarrow on Dec 4).
    code = ("import importlib, sys\n"
            "need = ['vllm', 'torch', 'transformers', 'huggingface_hub', 'yaml']\n"
            "probe = ['peft', 'pyarrow', 'pandas', 'fastparquet', 'polars', 'duckdb', 'datasets']\n"
            "missing = []\n"
            "for name in need + probe:\n"
            "    try:\n"
            "        m = importlib.import_module(name); print(name, getattr(m, '__version__', '?'))\n"
            "    except Exception as e:\n"
            "        print(name, 'MISSING', type(e).__name__); missing += [name] if name in need else []\n"
            "sys.exit(1 if missing else 0)\n")
    return _result(_run(["python", "-c", code], Path(MNT) / "runs" / "image-checks" / "eval.log"))


@app.function(image=train_image, gpu=GPU, volumes={MNT: volume}, timeout=TIMEOUTS["smoke_remote"])
def smoke_remote(data_rel: str, run: str) -> int:
    _dirs()
    out = Path(MNT) / "runs" / run / "smoke"
    rc = _run(["bash", f"{CODE}/smoke.sh", f"{MNT}/{data_rel}", str(out), "/workspace"], out / "modal.log")
    volume.commit()
    return _result(rc)


# The training config (a file in entry/train). train --config names another file there, for a variant run.
TRAIN_CONFIG = "sft_feeling_lines_lora_ministral3.yaml"


@app.function(image=train_image, gpu=GPU, volumes={MNT: volume}, timeout=TIMEOUTS["train_remote"])
def train_remote(data_rel: str, run: str, config: str = TRAIN_CONFIG) -> int:
    _dirs()
    out = Path(MNT) / "runs" / run / "train"
    out.mkdir(parents=True, exist_ok=True)
    cfg = out / "config.yaml"
    rc = _run(["python", f"{CODE}/with_dataset.py", f"{CODE}/{config}", f"{MNT}/{data_rel}",
               str(cfg)], out / "train.log")
    if rc == 0:
        rc = _run(["bash", "-c", f"cd /workspace && python scripts/training/sft.py {cfg} "
                   f"--output_dir={out / 'checkpoints'} --report_to=none"], out / "train.log")
    volume.commit()
    return _result(rc)


def _run_committing(cmd: list, log_path: Path, marker: str) -> int:
    """_run, committing the volume each time the command prints the marker, so a timeout loses at most the
    label in progress."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in proc.stdout:
            log.write(line)
            print(line.decode("utf-8", "replace"), end="")
            if line.startswith(marker.encode()):
                volume.commit()
        return proc.wait()


ZERO_ADAPTER = "adapters/zero-r64"


@app.function(image=train_image, gpu=GPU, volumes={MNT: volume}, timeout=TIMEOUTS["make_zero_adapter"])
def make_zero_adapter() -> int:
    """A LoRA with the training config's rank, alpha and modules, as peft initialises it (B = 0, so it changes
    nothing): the adapter side of the vLLM general check must then score as the base does."""
    _dirs()
    out = Path(MNT) / ZERO_ADAPTER
    if (out / "adapter_config.json").exists():
        return _result(0)
    code = ("import yaml, torch\n"
            "from transformers import AutoModelForCausalLM\n"
            "from peft import LoraConfig, get_peft_model\n"
            f"c = yaml.safe_load(open('{CODE}/sft_feeling_lines_lora_ministral3.yaml'))\n"
            f"m = AutoModelForCausalLM.from_pretrained('{BASE_MODEL}', revision='{BASE_REVISION}', dtype=torch.bfloat16)\n"
            "cfg = LoraConfig(r=c['lora_r'], lora_alpha=c['lora_alpha'], target_modules=c['lora_target_modules'],"
            " task_type='CAUSAL_LM')\n"
            f"get_peft_model(m, cfg).save_pretrained('{out}')\n"
            "print('saved', c['lora_r'], c['lora_alpha'])\n")
    rc = _run(["python", "-c", code], Path(MNT) / "runs" / "adapters.log")
    volume.commit()
    return _result(rc)


def _general(run: str, backend: str, adapter, limit: int | None, seed: int | None = None) -> int:
    """adapter: False for the base alone, True for the zero adapter, or a path inside the volume (a trained
    adapter). seed, when given, is run_general's bootstrap seed and names the output folder."""
    _dirs()
    out = Path(MNT) / "runs" / run / (f"general-{backend}" + (f"-seed{seed}" if seed is not None else ""))
    cmd = ["python", f"{ENTRY_CODE}/general_check/run_general.py", "--backend", backend, "--model", BASE_MODEL,
           "--revision", BASE_REVISION, "--out", str(out)]
    if adapter is True:
        cmd += ["--adapter", f"{MNT}/{ZERO_ADAPTER}"]
    elif adapter:
        cmd += ["--adapter", f"{MNT}/{adapter}"]
    if limit:
        cmd += ["--limit", str(limit)]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    rc = 0
    if backend == "vllm":  # as the eval command starts in this image (entry/eval/USAGE.md)
        rc = _run(["python", "-m", "pip", "install", "--no-cache-dir", "-r", f"{ENTRY_CODE}/eval/requirements.txt"],
                  out / "run.log")
    if rc == 0:
        rc = _run(cmd, out / "run.log")
    volume.commit()
    return _result(rc)


@app.function(image=train_image, gpu=GPU, volumes={MNT: volume}, timeout=TIMEOUTS["general_transformers"])
def general_transformers(run: str, limit: int | None = None) -> int:
    return _general(run, "transformers", False, limit)


@app.function(image=eval_image, gpu=GPU, volumes={MNT: volume}, timeout=TIMEOUTS["general_vllm"])
def general_vllm(run: str, limit: int | None = None) -> int:
    return _general(run, "vllm", True, limit)


@app.function(image=eval_image, gpu=GPU, volumes={MNT: volume}, timeout=TIMEOUTS["general_vllm_adapter"])
def general_vllm_adapter(run: str, adapter_rel: str, seed: int) -> int:
    """The general check as the eval command runs it (vLLM, eval image): the base and a trained adapter."""
    return _general(run, "vllm", adapter_rel, None, seed)


@app.function(image=eval_image, gpu=GPU, volumes={MNT: volume}, timeout=TIMEOUTS["dev_lines_remote"])
def dev_lines_remote(items_rel: str, pairs_rel: str, bank_rel: str, run: str, role: str, adapter_rel: str,
                     serve_args: str) -> int:
    """The eval command's lines step on given items (eval/dev_items.py: dev seeds, training bank), for the base
    (role base) or the base with a trained adapter (role tuned). No judge and no score. serve_args is the JSON list
    of one serving route's flags, given to the generation server for both roles."""
    _dirs()
    out = Path(MNT) / "runs" / run / f"dev-{role}"
    out.mkdir(parents=True, exist_ok=True)
    for rel, name in ((items_rel, "items.jsonl"), (pairs_rel, "pairs.json")):
        if not (out / name).exists():
            shutil.copy(f"{MNT}/{rel}", out / name)
    log = Path(MNT) / "runs" / run / f"dev-{role}.log"
    rc = _run(["python", "-m", "pip", "install", "--no-cache-dir", "-r", f"{ENTRY_CODE}/eval/requirements.txt"], log)
    if rc == 0:
        cmd = (f"cd {ENTRY_CODE} && python eval/run_eval.py --steps lines --bank {MNT}/{bank_rel} --role {role} "
               f"--model {BASE_MODEL} --revision {BASE_REVISION} --out {out}")
        if role == "tuned":
            cmd += f" --lora {MNT}/{adapter_rel}"
        cmd += "".join(f" --serve-arg={shlex.quote(tok)}" for tok in json.loads(serve_args))
        rc = _run(["bash", "-c", cmd], log)
    volume.commit()
    return _result(rc)


@app.function(image=eval_image, gpu=GPU, volumes={MNT: volume}, timeout=TIMEOUTS["eval_order_remote"])
def eval_order_remote(bank_rel: str, settings_rel: str, run: str) -> int:
    """The eval command end to end on one GPU, as the rerun calls it: the pinned install, then every step with
    the defaults (generation server, in-process judge, the general check's server), on the base model."""
    _dirs()
    out = Path(MNT) / "runs" / run / "eval"
    log = Path(MNT) / "runs" / run / "eval.log"
    rc = _run(["python", "-m", "pip", "install", "--no-cache-dir", "-r", f"{ENTRY_CODE}/eval/requirements.txt"], log)
    if rc == 0:
        rc = _run(["bash", "-c", f"cd {ENTRY_CODE} && nvidia-smi --query-gpu=name,memory.total --format=csv && "
                   f"time python eval/run_eval.py --settings {MNT}/{settings_rel} --bank {MNT}/{bank_rel} "
                   f"--role base --model {BASE_MODEL} --revision {BASE_REVISION} --out {out}"], log)
    volume.commit()
    return _result(rc)


@app.function(image=eval_image, gpu=GPU, volumes={MNT: volume}, timeout=TIMEOUTS["dev_judge_remote"])
def dev_judge_remote(items_rel: str, lines_rel: str, pairs_rel: str, bank_rel: str, run: str, label: str, role: str,
                     adapter_rel: str) -> int:
    """The eval command's judge and score steps on dev lines already written (no generation), into
    runs/<run>/dev-judge-<label>. adapter_rel only labels the run (run.json, score.json): no step here loads it."""
    _dirs()
    out = Path(MNT) / "runs" / run / f"dev-judge-{label}"
    out.mkdir(parents=True, exist_ok=True)
    for rel, name in ((items_rel, "items.jsonl"), (lines_rel, "lines.jsonl"), (pairs_rel, "pairs.json")):
        if not (out / name).exists():
            shutil.copy(f"{MNT}/{rel}", out / name)
    log = Path(MNT) / "runs" / run / f"dev-judge-{label}.log"
    rc = _run(["python", "-m", "pip", "install", "--no-cache-dir", "-r", f"{ENTRY_CODE}/eval/requirements.txt"], log)
    if rc == 0:
        cmd = (f"cd {ENTRY_CODE} && python eval/run_eval.py --steps judge,score --bank {MNT}/{bank_rel} "
               f"--role {role} --model {BASE_MODEL} --revision {BASE_REVISION} --out {out}")
        if adapter_rel:
            cmd += f" --lora {MNT}/{adapter_rel}"
        rc = _run(["bash", "-c", cmd], log)
    volume.commit()
    return _result(rc)


@app.function(image=eval_image, gpu=GPU, volumes={MNT: volume}, timeout=TIMEOUTS["eval_seed_remote"])
def eval_seed_remote(bank_rel: str, settings_rel: str, run: str, role: str, adapter_rel: str, seed: int,
                     route: str) -> int:
    """The eval command end to end on one GPU for one role and one seed, as the judges rerun it, into
    runs/<run>/eval-<role>-seed<seed>, serving on the named route. The fine-tuned role needs frozen settings
    (run_eval refuses otherwise)."""
    _dirs()
    out = Path(MNT) / "runs" / run / f"eval-{role}-seed{seed}"
    log = Path(MNT) / "runs" / run / f"eval-{role}-seed{seed}.log"
    rc = _run(["python", "-m", "pip", "install", "--no-cache-dir", "-r", f"{ENTRY_CODE}/eval/requirements.txt"], log)
    if rc == 0:
        cmd = (f"cd {ENTRY_CODE} && nvidia-smi --query-gpu=name,memory.total --format=csv && "
               f"time python eval/run_eval.py --settings {MNT}/{settings_rel} --bank {MNT}/{bank_rel} "
               f"--role {role} --model {BASE_MODEL} --revision {BASE_REVISION} --seed {seed} "
               f"--route {shlex.quote(route)} --out {out}")
        if role == "tuned":
            cmd += f" --lora {MNT}/{adapter_rel}"
        rc = _run(["bash", "-c", cmd], log)
    volume.commit()
    return _result(rc)


@app.function(image=eval_image, gpu=GPU, volumes={MNT: volume}, timeout=TIMEOUTS["rescore_remote"])
def rescore_remote(bank_rel: str, settings_rel: str, run: str, label: str, role: str, adapter_rel: str, seed: int,
                   route: str) -> int:
    """A scored eval run judged again under other settings: its items, lines and pairs are copied into
    runs/<run>/rescore-<label>-<role>-seed<seed> and only the judge and score steps run there, so the lines the
    first judge read are the lines this one reads. adapter_rel only labels a tuned run: no step here loads it."""
    _dirs()
    if not label:
        print("rescore: a label is needed")
        return _result(2)
    src = Path(MNT) / "runs" / run / f"eval-{role}-seed{seed}"
    out = Path(MNT) / "runs" / run / f"rescore-{label}-{role}-seed{seed}"
    log = Path(MNT) / "runs" / run / f"rescore-{label}-{role}-seed{seed}.log"
    if (out / "score.json").exists():
        print(f"rescore: {out} already holds a score; nothing to do")
        return _result(0)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("items.jsonl", "lines.jsonl", "pairs.json"):
        if (out / name).exists() and not filecmp.cmp(src / name, out / name, shallow=False):
            print(f"rescore: {out / name} differs from {src / name}; this folder holds another run")
            return _result(2)
        shutil.copy2(src / name, out / name)
    rc = _run(["python", "-m", "pip", "install", "--no-cache-dir", "-r", f"{ENTRY_CODE}/eval/requirements.txt"], log)
    if rc == 0:
        cmd = (f"cd {ENTRY_CODE} && python eval/run_eval.py --steps judge,score --settings {MNT}/{settings_rel} "
               f"--bank {MNT}/{bank_rel} --role {role} --model {BASE_MODEL} --revision {BASE_REVISION} "
               f"--seed {seed} --route {shlex.quote(route)} --out {out}")
        if role == "tuned":
            cmd += f" --lora {MNT}/{adapter_rel}"
        rc = _run(["bash", "-c", cmd], log)
    volume.commit()
    return _result(rc)


def _curve_inputs(evalsub_items_rel: str, evalsub_pairs_rel: str, dev_items_rel: str, dev_pairs_rel: str,
                  ifeval_rel: str) -> list:
    return ["--evalsub-items", f"{MNT}/{evalsub_items_rel}", "--evalsub-pairs", f"{MNT}/{evalsub_pairs_rel}",
            "--dev-items", f"{MNT}/{dev_items_rel}", "--dev-pairs", f"{MNT}/{dev_pairs_rel}",
            "--ifeval-dir", f"{MNT}/{ifeval_rel}"]


@app.function(image=eval_image, gpu=GPU, volumes={MNT: volume}, timeout=TIMEOUTS["curve_lines_remote"])
def curve_lines_remote(labels: str, route_flags: str, evalsub_items_rel: str, evalsub_pairs_rel: str,
                       dev_items_rel: str, dev_pairs_rel: str, ifeval_rel: str, run: str, ifeval_limit: int) -> int:
    """entry/eval/curve.py lines: one server holding the base and the labelled adapters, the eval subset, dev-1 and
    the held-apart IFEval replies per label into runs/<run>/<label>/. labels is a JSON list of {label,
    adapter_path} with paths inside the container."""
    _dirs()
    out = Path(MNT) / "runs" / run
    log = out / "lines.log"
    rc = _run(["python", "-m", "pip", "install", "--no-cache-dir", "-r", f"{ENTRY_CODE}/eval/requirements.txt"], log)
    if rc == 0:
        rc = _run_committing(["python", f"{ENTRY_CODE}/eval/curve.py", "lines", "--labels", labels, "--route-flags",
                              route_flags, "--model", BASE_MODEL, "--revision", BASE_REVISION, "--out", str(out),
                              "--ifeval-limit", str(ifeval_limit),
                              *_curve_inputs(evalsub_items_rel, evalsub_pairs_rel, dev_items_rel, dev_pairs_rel,
                                             ifeval_rel)], log, "CURVE_LABEL_DONE")
    volume.commit()
    return _result(rc)


@app.function(image=eval_image, gpu=GPU, volumes={MNT: volume}, timeout=TIMEOUTS["curve_judge_remote"])
def curve_judge_remote(labels: str, evalsub_items_rel: str, evalsub_pairs_rel: str, dev_items_rel: str,
                       dev_pairs_rel: str, ifeval_rel: str, run: str) -> int:
    """entry/eval/curve.py judge: the judge loaded once, then dev and eval-subset scores and the IFEval pass rate
    of each label into runs/<run>/judge-j0/."""
    _dirs()
    out = Path(MNT) / "runs" / run
    log = out / "judge.log"
    rc = _run(["python", "-m", "pip", "install", "--no-cache-dir", "-r", f"{ENTRY_CODE}/eval/requirements.txt"], log)
    if rc == 0:
        rc = _run_committing(["python", f"{ENTRY_CODE}/eval/curve.py", "judge", "--labels", labels, "--model",
                              BASE_MODEL, "--revision", BASE_REVISION, "--out", str(out),
                              *_curve_inputs(evalsub_items_rel, evalsub_pairs_rel, dev_items_rel, dev_pairs_rel,
                                             ifeval_rel)], log, "CURVE_LABEL_DONE")
    volume.commit()
    return _result(rc)


@app.function(image=train_image, gpu=GPU, volumes={MNT: volume}, timeout=TIMEOUTS["embed_remote"])
def embed_remote(texts_rel: str, out_rel: str) -> dict:
    """Embed the lines of one texts.jsonl on the volume with the pinned public embedder (viz/embed_texts.py)."""
    _dirs()
    out = Path(MNT) / out_rel
    rc = _run(["python", f"{ENTRY_CODE}/viz/embed_texts.py", "--texts", f"{MNT}/{texts_rel}", "--out", str(out)],
              out / "embed.log")
    volume.commit()
    return _result(rc)


def _rehearsal(phase: str, head: str, settings: dict) -> dict:
    """One phase of the rehearsal in this container (entry/rehearsal/steps.py); no token reaches a command."""
    sys.path.insert(0, REHEARSAL_DIR)
    import steps
    for sub in ("hf/datasets", "tmp"):
        (Path(SCRATCH) / sub).mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("MODAL_") and "TOKEN" not in k}
    return steps.run_phase(phase, f"{REHEARSAL_DIR}/fork.bundle", head, "/work", env, settings)


@app.function(image=rehearsal_train_image, gpu=GPU, timeout=TIMEOUTS["rehearsal_train_remote"])
def rehearsal_train_remote(head: str, settings: dict) -> dict:
    return _rehearsal("train", head, settings)


@app.function(image=rehearsal_eval_image, gpu=GPU, timeout=TIMEOUTS["rehearsal_eval_remote"])
def rehearsal_eval_remote(head: str, settings: dict) -> dict:
    return _rehearsal("eval", head, settings)


def _keep_phase(result, keep: dict | None):
    """A rehearsal phase's result: kept in keep["result"], and reduced to {rc, gpu_landed} for the guarded call."""
    if keep is None:
        return result
    keep["result"] = result
    bad = result["clone"]["exit"] != 0 or any(r["exit"] != 0 for r in result["rows"])
    return {"rc": 1 if bad else 0, "gpu_landed": (result["machine"].splitlines() or [""])[0].split(",")[0].strip() or None}


def _recorded(fn, name: str, gpu: str | None, purpose: str, *args, app_=None, code: str = "entry/train/modal_app.py",
              keep: dict | None = None):
    """fn.remote(*args)'s exit code, held under the spend cap and recorded in both ledgers when it ends. Runs on this
    machine only (a local entrypoint), so the containers never import the guard. A guard that cannot load stops the run.
    With keep, the remote result is stored in keep["result"] (see _keep_phase)."""
    if name not in TIMEOUTS:
        raise SystemExit(f"{name} has no entry in TIMEOUTS; the spend guard cannot price it")
    try:
        if str(HERE.parent) not in sys.path:
            sys.path.insert(0, str(HERE.parent))
        from providers import spend_guard
    except Exception as e:  # noqa: BLE001 - the guard is not optional
        raise SystemExit(f"spend guard not loaded ({type(e).__name__}: {e}); refusing to launch") from e
    return spend_guard.guarded(lambda: _keep_phase(fn.remote(*args), keep), app=app_ or app, function=name, gpu=gpu,
                               timeout_s=TIMEOUTS[name], purpose=purpose, code=code)


def _upload(data: str) -> str:
    """Copy the dataset file to the volume once; returns its path inside the volume."""
    path = Path(data)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    rel = f"inputs/{digest}-{path.name}"
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(path), "/" + rel)
    print(f"dataset {path} sha256 {digest}... at {VOLUME}:/{rel}")
    return rel


@app.local_entrypoint()
def check_eval(purpose: str = "eval image check (imports, Halo version), no GPU") -> None:
    print(f"eval image check: exit code {_recorded(check_eval_image, 'check_eval_image', None, purpose)}")


@app.local_entrypoint()
def check_images(purpose: str = "image checks (imports, Halo version), no GPU") -> None:
    for name, fn in (("train", check_train_image), ("eval", check_eval_image)):
        rc = _recorded(fn, f"check_{name}_image", None, purpose)
        print(f"{name} image check: exit code {rc}")


@app.local_entrypoint()
def smoke(data: str, run: str, purpose: str = "") -> None:
    rc = _recorded(smoke_remote, "smoke_remote", GPU, purpose or f"smoke run {run}: 5 training steps", _upload(data),
                   run)
    print(f"smoke: exit code {rc}; log at {VOLUME}:/runs/{run}/smoke/smoke.log")
    if rc:
        raise SystemExit(rc)


@app.local_entrypoint()
def general_parity(run: str, limit: int = 0, sides: str = "transformers,vllm", purpose: str = "") -> None:
    purpose = purpose or f"general check {run}: transformers against vLLM on the base model"
    rc = _recorded(make_zero_adapter, "make_zero_adapter", GPU, purpose)
    if rc:
        raise SystemExit(f"zero adapter: exit code {rc}")
    fns = {"transformers": general_transformers, "vllm": general_vllm}
    # The sides run at once, each in its own thread, so each record times its own call.
    with ThreadPoolExecutor(len(sides.split(","))) as pool:
        futs = {k: pool.submit(_recorded, fns[k], f"general_{k}", GPU, purpose, run, limit or None)
                for k in sides.split(",")}
        codes = {k: f.result() for k, f in futs.items()}
    print(f"general parity: exit codes {codes}; reports at {VOLUME}:/runs/{run}/general-*/report.json")
    if any(codes.values()):
        raise SystemExit(1)


@app.local_entrypoint()
def general_check(run: str, adapter_run: str, checkpoint: str = "", seeds: str = "0,1,2", purpose: str = "") -> None:
    """The general check on the base and a trained adapter (runs/<adapter_run>/train/checkpoints/<checkpoint>, the
    last checkpoint when not given), once per seed, each in its own container. Decoding is greedy: the seed is
    the bootstrap seed, so the runs differ only by the serving's own run-to-run variation."""
    rel = _last_checkpoint(adapter_run, checkpoint)
    purpose = purpose or f"general check {run}: base and {rel}"
    print(f"adapter {VOLUME}:/{rel}")
    seed_list = [int(x) for x in seeds.split(",")]
    with ThreadPoolExecutor(len(seed_list)) as pool:
        futs = {k: pool.submit(_recorded, general_vllm_adapter, "general_vllm_adapter", GPU, f"{purpose}, seed {k}",
                               run, rel, k) for k in seed_list}
        codes = {k: f.result() for k, f in futs.items()}
    print(f"general check: exit codes {codes}; reports at {VOLUME}:/runs/{run}/general-vllm-seed*/report.json")
    if any(codes.values()):
        raise SystemExit(1)


def _last_checkpoint(adapter_run: str, checkpoint: str = "", stage: str = "train") -> str:
    """A checkpoint folder of a run's stage (train, or smoke for the smoke adapter): the named one, else the last."""
    base = f"runs/{adapter_run}/{stage}/checkpoints"
    if checkpoint:
        return f"{base}/{checkpoint}"
    ckpts = sorted((e.path for e in volume.listdir(base)
                    if e.path.rsplit("/", 1)[-1].startswith("checkpoint-")),
                   key=lambda p: int(p.rsplit("-", 1)[-1]))
    if not ckpts:
        raise SystemExit(f"no checkpoint under {VOLUME}:/{base}")
    return ckpts[-1]


def _route_flags(route: str, path: Path = ROUTES) -> tuple[str, list]:
    """(name, flags) of a serving route in eval/serve_routes.json; the file's chosen route when none is named."""
    table = json.loads(path.read_text())
    name = route or table.get("chosen")
    if not name:
        raise SystemExit(f"no serving route: pass --route NAME, or set \"chosen\" in {path.name} "
                         f"(routes: {', '.join(table['routes'])})")
    if name not in table["routes"]:
        raise SystemExit(f"unknown route {name!r} in {path.name}; known: {', '.join(table['routes'])}")
    return name, table["routes"][name]


@app.local_entrypoint()
def dev_lines(items_dir: str, bank: str, run: str, adapter_run: str = "", checkpoint: str = "", purpose: str = "",
              roles: str = "base,tuned", adapter_stage: str = "train", route: str = "") -> None:
    """Lines from the base and from a trained adapter on dev items (items_dir from eval/dev_items.py), each side in
    its own container, into runs/<run>/dev-base and dev-tuned. --roles base needs no adapter run; --roles tuned
    runs the adapter side only. --adapter-stage smoke reads the smoke run's adapter. Both roles serve on one route
    of eval/serve_routes.json (--route NAME, else its chosen route)."""
    wanted = [r for r in roles.split(",") if r]
    if not wanted or any(r not in ("base", "tuned") for r in wanted):
        raise SystemExit(f"--roles takes base and/or tuned, not {roles!r}")
    if "tuned" in wanted and not adapter_run:
        raise SystemExit("--roles tuned needs --adapter-run (the run whose adapter is served); "
                         "--roles base runs the base alone")
    route_name, flags = _route_flags(route)
    rel = _last_checkpoint(adapter_run, checkpoint, adapter_stage) if "tuned" in wanted else ""
    items_rel, pairs_rel = _upload(f"{items_dir}/items.jsonl"), _upload(f"{items_dir}/pairs.json")
    bank_rel = _upload(bank)
    purpose = purpose or f"dev lines {run}: {' and '.join(wanted)} on route {route_name}" + (f" ({rel})" if rel else "")
    if rel:
        print(f"adapter {VOLUME}:/{rel}")
    print(f"route {route_name}: {' '.join(flags)}")
    with ThreadPoolExecutor(len(wanted)) as pool:
        futs = {role: pool.submit(_recorded, dev_lines_remote, "dev_lines_remote", GPU, f"{purpose}, {role}",
                                  items_rel, pairs_rel, bank_rel, run, role, rel, json.dumps(flags))
                for role in wanted}
        codes = {k: f.result() for k, f in futs.items()}
    print(f"dev lines: exit codes {codes}; lines at {VOLUME}:/runs/{run}/dev-*/lines.jsonl")
    if any(codes.values()):
        raise SystemExit(1)


@app.local_entrypoint()
def eval_order(bank: str, settings: str, run: str, purpose: str = "") -> None:
    rc = _recorded(eval_order_remote, "eval_order_remote", GPU, purpose or f"eval order {run}: the eval command end to "
                   "end on the base model", _upload(bank), _upload(settings), run)
    print(f"eval order: exit code {rc}; log at {VOLUME}:/runs/{run}/eval.log")
    if rc:
        raise SystemExit(rc)


@app.local_entrypoint()
def dev_judge(spec: str, bank: str, run: str, purpose: str = "", adapter_stage: str = "train") -> None:
    """Judge and score dev lines already written, one container per entry of SPEC (a JSON list of {"label",
    "dir", "role", "adapter_run"}; dir holds items.jsonl, lines.jsonl and pairs.json; adapter_run is "" for the
    base); --adapter-stage smoke labels runs of the smoke adapter. Scores at runs/<run>/dev-judge-<label>/score.json."""
    entries = json.loads(Path(spec).read_text())
    if not entries or any(set(e) != {"label", "dir", "role", "adapter_run"} for e in entries):
        raise SystemExit("--spec is a list of {label, dir, role, adapter_run}")
    bank_rel = _upload(bank)
    jobs = []
    for e in entries:
        if e["role"] not in ("base", "tuned") or (e["role"] == "tuned") != bool(e["adapter_run"]):
            raise SystemExit(f"{e['label']}: role base takes no adapter_run, role tuned needs one")
        rels = [_upload(f"{e['dir']}/{n}") for n in ("items.jsonl", "lines.jsonl", "pairs.json")]
        adapter = _last_checkpoint(e["adapter_run"], stage=adapter_stage) if e["adapter_run"] else ""
        jobs.append((e["label"], rels, e["role"], adapter))
    purpose = purpose or f"dev judging {run}"
    with ThreadPoolExecutor(len(jobs)) as pool:
        futs = {label: pool.submit(_recorded, dev_judge_remote, "dev_judge_remote", GPU, f"{purpose}, {label}",
                                   *rels, bank_rel, run, label, role, adapter) for label, rels, role, adapter in jobs}
        codes = {k: f.result() for k, f in futs.items()}
    print(f"dev judge: exit codes {codes}; scores at {VOLUME}:/runs/{run}/dev-judge-*/score.json")
    if any(codes.values()):
        raise SystemExit(1)


@app.local_entrypoint()
def eval_seeds(bank: str, settings: str, run: str, adapter_run: str, checkpoint: str = "", seeds: str = "0,1,2",
               roles: str = "base,tuned", route: str = "", purpose: str = "") -> None:
    """The eval command for each role and seed, one container each, all at once, on one route of
    eval/serve_routes.json (--route NAME, else its chosen route). Refuses before any GPU starts when the
    fine-tuned role is asked for and SETTINGS is not frozen."""
    wanted = [r for r in roles.split(",") if r]
    if not wanted or any(r not in ("base", "tuned") for r in wanted):
        raise SystemExit(f"--roles takes base and/or tuned, not {roles!r}")
    if "tuned" in wanted and not json.loads(Path(settings).read_text()).get("frozen"):
        raise SystemExit(f"{settings} is not frozen; the fine-tuned model is not run on the held-out bank")
    seed_list = [int(x) for x in seeds.split(",") if x != ""]
    route_name, _ = _route_flags(route)
    adapter = _last_checkpoint(adapter_run, checkpoint) if "tuned" in wanted else ""
    bank_rel, settings_rel = _upload(bank), _upload(settings)
    purpose = purpose or f"eval {run} on route {route_name}"
    jobs = [(r, s) for r in wanted for s in seed_list]
    with ThreadPoolExecutor(len(jobs)) as pool:
        futs = {f"{r}-seed{s}": pool.submit(_recorded, eval_seed_remote, "eval_seed_remote", GPU,
                                            f"{purpose}, {r}, seed {s}", bank_rel, settings_rel, run, r, adapter, s, route_name)
                for r, s in jobs}
        codes = {k: f.result() for k, f in futs.items()}
    print(f"eval seeds on route {route_name}: exit codes {codes}; scores at {VOLUME}:/runs/{run}/eval-*-seed*/score.json")
    if any(codes.values()):
        raise SystemExit(1)


@app.local_entrypoint()
def rescore(run: str, label: str, settings: str, bank: str, adapter_run: str = "", checkpoint: str = "",
            seeds: str = "0,1,2", roles: str = "base,tuned", route: str = "", purpose: str = "") -> None:
    """Judge the scored eval runs of RUN again under SETTINGS, one container per role and seed: judge and score
    only, on copies of the saved lines, into runs/<run>/rescore-<label>-<role>-seed<N>. Refuses before any GPU
    starts without a label, or when the fine-tuned role is asked for and SETTINGS is not frozen."""
    wanted = [r for r in roles.split(",") if r]
    if not label or not wanted or any(r not in ("base", "tuned") for r in wanted):
        raise SystemExit(f"--label is needed and --roles takes base and/or tuned, not {roles!r}")
    if "tuned" in wanted and not json.loads(Path(settings).read_text()).get("frozen"):
        raise SystemExit(f"{settings} is not frozen; the fine-tuned model is not run on the held-out bank")
    seed_list = [int(x) for x in seeds.split(",") if x != ""]
    route_name, _ = _route_flags(route)
    adapter = _last_checkpoint(adapter_run, checkpoint) if "tuned" in wanted else ""
    bank_rel, settings_rel = _upload(bank), _upload(settings)
    purpose = purpose or f"rescore {run} as {label} on route {route_name}"
    jobs = [(r, s) for r in wanted for s in seed_list]
    with ThreadPoolExecutor(len(jobs)) as pool:
        futs = {f"{r}-seed{s}": pool.submit(_recorded, rescore_remote, "rescore_remote", GPU,
                                            f"{purpose}, {r}, seed {s}", bank_rel, settings_rel, run, label, r,
                                            adapter, s, route_name)
                for r, s in jobs}
        codes = {k: f.result() for k, f in futs.items()}
    print(f"rescore: exit codes {codes}; scores at {VOLUME}:/runs/{run}/rescore-{label}-*-seed*/score.json")
    if any(codes.values()):
        raise SystemExit(1)


def _checkpoint_rel(step: str, adapter_run: str = "train-1") -> str:
    """The volume path of checkpoint-<step> of a run, checked to exist."""
    rel = _last_checkpoint(adapter_run, f"checkpoint-{step}")
    if not any(e.path.endswith("adapter_config.json") for e in volume.listdir(rel)):
        raise SystemExit(f"no adapter at {VOLUME}:/{rel}")
    return rel


def _curve_labels(labels: str) -> str:
    """The JSON label list curve.py takes, from `base,ck8,ck116`; adapter paths are inside the container."""
    out = []
    for label in [x for x in labels.split(",") if x]:
        if label == "base":
            out.append({"label": label, "adapter_path": ""})
        elif label.startswith("ck") and label[2:].isdigit():
            out.append({"label": label, "adapter_path": f"{MNT}/{_checkpoint_rel(label[2:])}"})
        else:
            raise SystemExit(f"label {label!r}: use base or ck<step>")
    if not out:
        raise SystemExit("--labels is empty")
    return json.dumps(out)


def _curve_uploads() -> list:
    """Put the eval subset, dev-1 and the IFEval file on the volume; returns the five relative paths."""
    if str(HERE.parent) not in sys.path:
        sys.path.insert(0, str(HERE.parent))
    from viz import evalsub  # lazily: the containers never import it
    spec_path = HERE.parent / "viz" / "evalsub.json"
    spec = json.loads(spec_path.read_text())
    src = Path.home() / ".cache" / "halo-vis" / "runs" / "eval-1" / "eval-base-seed0"
    pairs = json.loads((src / "pairs.json").read_text())
    got = hashlib.sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest()
    if got != spec["source"]["pairs_sha256"]:
        raise SystemExit("evalsub.json was drawn from other pairs than eval-base-seed0's")
    items = [json.loads(x) for x in (src / "items.jsonl").read_text().splitlines() if x.strip()]
    sub_items, sub_pairs = evalsub.filter_subset(spec, items, pairs)
    sub_dir = Path.home() / ".cache" / "halo-vis" / "inputs" / "evalsub-1"
    sub_dir.mkdir(parents=True, exist_ok=True)
    (sub_dir / "items.jsonl").write_text("".join(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n"
                                                 for it in sub_items), encoding="utf-8")
    (sub_dir / "pairs.json").write_text(json.dumps(sub_pairs, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    dev = Path.home() / ".cache" / "halo-vis" / "inputs" / "dev-1"
    ifeval = Path.home() / ".cache" / "halo-vis" / "inputs" / "ifeval" / "ifeval_input_data.jsonl"
    ifeval_dir = "inputs/ifeval"
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(ifeval), f"/{ifeval_dir}/{ifeval.name}")
    return [_upload(str(sub_dir / "items.jsonl")), _upload(str(sub_dir / "pairs.json")),
            _upload(str(dev / "items.jsonl")), _upload(str(dev / "pairs.json")), ifeval_dir]


@app.local_entrypoint()
def curve_lines(labels: str, run: str = "curve-1", route: str = "", ifeval_limit: int = 0, purpose: str = "") -> None:
    """Lines for the labelled checkpoints (base, ck<step>) on one server and one container, into runs/<run>/<label>/.
    --route names a route of eval/serve_routes.json (else its chosen route)."""
    route_name, flags = _route_flags(route)
    label_json = _curve_labels(labels)
    inputs = _curve_uploads()
    purpose = purpose or f"curve lines {run}: {labels} on route {route_name}"
    rc = _recorded(curve_lines_remote, "curve_lines_remote", GPU, purpose, label_json, json.dumps(flags), *inputs, run,
                   ifeval_limit)
    print(f"curve lines: exit code {rc}; lines at {VOLUME}:/runs/{run}/<label>/")
    if rc:
        raise SystemExit(rc)


@app.local_entrypoint()
def curve_judge(labels: str, run: str = "curve-1", purpose: str = "") -> None:
    """Judge and IFEval-score the labels' saved lines with the judge loaded once, into runs/<run>/judge-j0/."""
    label_json = _curve_labels(labels)
    inputs = _curve_uploads()
    rc = _recorded(curve_judge_remote, "curve_judge_remote", GPU, purpose or f"curve judge {run}: {labels}",
                   label_json, *inputs, run)
    print(f"curve judge: exit code {rc}; scores at {VOLUME}:/runs/{run}/judge-j0/")
    if rc:
        raise SystemExit(rc)


@app.local_entrypoint()
def embed(texts: str, run: str = "embed-1", purpose: str = "") -> None:
    """Embed every line of a texts.jsonl once, into runs/<run>/ (vectors.f32, vectors.json)."""
    rc = _recorded(embed_remote, "embed_remote", GPU, purpose or f"embed {run}: one pass over {Path(texts).name}",
                   _upload(texts), f"runs/{run}")
    print(f"embed: exit code {rc}; vectors at {VOLUME}:/runs/{run}/")
    if rc:
        raise SystemExit(rc)


@app.local_entrypoint()
def train(data: str, run: str, purpose: str = "", config: str = TRAIN_CONFIG) -> None:
    if "/" in config or not (HERE / config).is_file():
        raise SystemExit(f"--config names a file in entry/train; {config!r} is not one")
    rc = _recorded(train_remote, "train_remote", GPU, purpose or f"training run {run}: LoRA SFT ({config})",
                   _upload(data), run, config)
    print(f"train: exit code {rc}; checkpoints at {VOLUME}:/runs/{run}/train/checkpoints")
    if rc:
        raise SystemExit(rc)


@app.local_entrypoint()
def rehearse(phase: str, role: str = "tuned", out: str = "", purpose: str = "") -> None:
    """One phase of the clean-clone rehearsal under the spend guard: refused unless the bundle is origin/ft-mistral's
    head and the launch's worst case keeps the phase's spend within its cap."""
    if phase not in ("train", "eval") or role not in ("tuned", "base") or not out:
        raise SystemExit("--phase train|eval, --role tuned|base and --out RESULTS.json are needed")
    sys.path.insert(0, str(HERE.parent))
    from providers import modal_runs, spend_guard
    from rehearsal import launch, steps
    name = f"rehearsal_{phase}_remote"
    worst = TIMEOUTS[name] * modal_runs.prices()["H100"]
    try:
        plan = launch.prepare(phase, role, REHEARSAL_BUNDLE, worst, spend_guard.spend_dir(), str(HERE.parent.parent),
                              launch.default_paths())
    except launch.Refused as e:
        raise SystemExit(f"refused: {e}") from e
    print(plan["gate"])
    kept = {}
    what = f"clean-clone rehearsal, {phase} phase" + (f", {role} role" if phase == "eval" else "")
    rc = _recorded(rehearsal_train_remote if phase == "train" else rehearsal_eval_remote, name, GPU, purpose or what,
                   plan["head"], plan["settings"], code="entry/rehearsal/steps.py", keep=kept)
    if "result" in kept:
        steps.write_results(kept["result"], out)
    print(f"rehearse {phase}: exit code {rc}; results in {out}")
    if rc:
        raise SystemExit(rc)
