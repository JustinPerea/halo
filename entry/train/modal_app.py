"""Training on Modal: Halo's Hopper image on one H100, files kept on a Modal Volume.

  modal run entry/train/modal_app.py::check_images                                  # imports only, no GPU
  modal run entry/train/modal_app.py::smoke --data DATASET/halo_train.jsonl --run NAME
  modal run entry/train/modal_app.py::train --data DATASET/halo_train.jsonl --run NAME
  modal run entry/train/modal_app.py::general_parity --run NAME [--limit N]
  modal run entry/train/modal_app.py::eval_order --bank BANK.json --settings SETTINGS.json --run NAME

`check_images` prints the installed Halo package version in each image and fails unless it is 1.3.0 (the
training image must have it; the eval image is checked only if Halo is installed there). `smoke` runs entry/train/smoke.sh: the import check, 5 training steps and the Triton warning check. `train` runs
the full LoRA SFT of entry/train/sft_feeling_lines_lora.yaml. The dataset file is copied to the volume under
inputs/<sha256 prefix>-<name>, so a run names the exact data it read; checkpoints and logs go to runs/<NAME>/.
`general_parity` scores the base model's general check twice, through transformers in the training image and
through vLLM in the eval image, and serves a zero-initialised LoRA (made with peft in the training image, so
its adapter side must match the base) beside the base in the vLLM run. Reports go to runs/<NAME>/general-*/.
Nothing is pushed to the Hub from here.

Each entrypoint takes `--purpose TEXT` (one line, no |) and records every remote call in the platform ledger
when it ends, on success or failure: app id, function, GPU, wall-clock seconds and the estimated cost at Modal's
listed price (entry/providers/modal_runs.py). The ledger is HALO_PLATFORM_LEDGER, else platform-ledger.md in
the notes folder beside the entry folder when there is one; HALO_PLATFORM_LEDGER=off records nothing. A failed
write warns and the run carries on.

The images are Halo's published 1.3.0 tags. Modal's Image Builder 2025.06 or newer keeps Modal's runtime apart
from Halo's packages (Halo's Modal guide); set MODAL_IMAGE_BUILDER_VERSION=2025.06 if the workspace is older.
No secret is attached: the model and data are public, as in the judges' rerun.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
EVAL_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME = "halo-runs"
MNT = "/mnt/halo"
CODE = "/opt/feeling/train"
ENTRY_CODE = "/opt/feeling/entry"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"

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

app = modal.App("feeling-lines-sft")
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


@app.function(image=train_image, volumes={MNT: volume}, timeout=20 * 60)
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


@app.function(image=eval_image, volumes={MNT: volume}, timeout=20 * 60)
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


@app.function(image=train_image, gpu=GPU, volumes={MNT: volume}, timeout=30 * 60)
def smoke_remote(data_rel: str, run: str) -> int:
    _dirs()
    out = Path(MNT) / "runs" / run / "smoke"
    rc = _run(["bash", f"{CODE}/smoke.sh", f"{MNT}/{data_rel}", str(out), "/workspace"], out / "modal.log")
    volume.commit()
    return _result(rc)


@app.function(image=train_image, gpu=GPU, volumes={MNT: volume}, timeout=4 * 3600)
def train_remote(data_rel: str, run: str) -> int:
    _dirs()
    out = Path(MNT) / "runs" / run / "train"
    out.mkdir(parents=True, exist_ok=True)
    cfg = out / "config.yaml"
    rc = _run(["python", f"{CODE}/with_dataset.py", f"{CODE}/sft_feeling_lines_lora.yaml", f"{MNT}/{data_rel}",
               str(cfg)], out / "train.log")
    if rc == 0:
        rc = _run(["bash", "-c", f"cd /workspace && python scripts/training/sft.py {cfg} "
                   f"--output_dir={out / 'checkpoints'} --report_to=none"], out / "train.log")
    volume.commit()
    return _result(rc)


ZERO_ADAPTER = "adapters/zero-r64"


@app.function(image=train_image, gpu=GPU, volumes={MNT: volume}, timeout=20 * 60)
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
            f"c = yaml.safe_load(open('{CODE}/sft_feeling_lines_lora.yaml'))\n"
            f"m = AutoModelForCausalLM.from_pretrained('{BASE_MODEL}', revision='{BASE_REVISION}', dtype=torch.bfloat16)\n"
            "cfg = LoraConfig(r=c['lora_r'], lora_alpha=c['lora_alpha'], target_modules=c['lora_target_modules'],"
            " task_type='CAUSAL_LM')\n"
            f"get_peft_model(m, cfg).save_pretrained('{out}')\n"
            "print('saved', c['lora_r'], c['lora_alpha'])\n")
    rc = _run(["python", "-c", code], Path(MNT) / "runs" / "adapters.log")
    volume.commit()
    return _result(rc)


def _general(run: str, backend: str, adapter: bool, limit: int | None) -> int:
    _dirs()
    out = Path(MNT) / "runs" / run / f"general-{backend}"
    cmd = ["python", f"{ENTRY_CODE}/general_check/run_general.py", "--backend", backend, "--model", BASE_MODEL,
           "--revision", BASE_REVISION, "--out", str(out)]
    if adapter:
        cmd += ["--adapter", f"{MNT}/{ZERO_ADAPTER}"]
    if limit:
        cmd += ["--limit", str(limit)]
    rc = 0
    if backend == "vllm":  # as the eval command starts in this image (entry/eval/USAGE.md)
        rc = _run(["python", "-m", "pip", "install", "--no-cache-dir", "-r", f"{ENTRY_CODE}/eval/requirements.txt"],
                  out / "run.log")
    if rc == 0:
        rc = _run(cmd, out / "run.log")
    volume.commit()
    return _result(rc)


@app.function(image=train_image, gpu=GPU, volumes={MNT: volume}, timeout=60 * 60)
def general_transformers(run: str, limit: int | None = None) -> int:
    return _general(run, "transformers", False, limit)


@app.function(image=eval_image, gpu=GPU, volumes={MNT: volume}, timeout=60 * 60)
def general_vllm(run: str, limit: int | None = None) -> int:
    return _general(run, "vllm", True, limit)


@app.function(image=eval_image, gpu=GPU, volumes={MNT: volume}, timeout=90 * 60)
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


def _recorded(fn, name: str, gpu: str | None, purpose: str, *args, app_=None, code: str = "entry/train/modal_app.py"):
    """fn.remote(*args)'s exit code, recorded in the platform ledger when it ends (with the GPU it landed on). Runs on this machine only (a local
    entrypoint), so the containers never import the recorder. If the recorder cannot load, warn and run anyway."""
    try:
        if str(HERE.parent) not in sys.path:
            sys.path.insert(0, str(HERE.parent))
        from providers.modal_runs import recorded
    except Exception as e:  # noqa: BLE001 - recording must never fail a run
        print(f"warning: platform ledger: recorder not loaded ({type(e).__name__}: {e}); the run carries on",
              file=sys.stderr)
        return _rc(fn.remote(*args))
    return recorded(lambda: fn.remote(*args), app=app_ or app, function=name, gpu=gpu, purpose=purpose, code=code)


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
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(len(sides.split(","))) as pool:
        futs = {k: pool.submit(_recorded, fns[k], f"general_{k}", GPU, purpose, run, limit or None)
                for k in sides.split(",")}
        codes = {k: f.result() for k, f in futs.items()}
    print(f"general parity: exit codes {codes}; reports at {VOLUME}:/runs/{run}/general-*/report.json")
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
def train(data: str, run: str, purpose: str = "") -> None:
    rc = _recorded(train_remote, "train_remote", GPU, purpose or f"training run {run}: LoRA SFT", _upload(data), run)
    print(f"train: exit code {rc}; checkpoints at {VOLUME}:/runs/{run}/train/checkpoints")
    if rc:
        raise SystemExit(rc)
