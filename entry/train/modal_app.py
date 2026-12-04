"""Training on Modal: Halo's Hopper image on one H100, files kept on a Modal Volume.

  modal run entry/train/modal_app.py::check_images                                  # imports only, no GPU
  modal run entry/train/modal_app.py::smoke --data DATASET/halo_train.jsonl --run NAME
  modal run entry/train/modal_app.py::train --data DATASET/halo_train.jsonl --run NAME

`check_images` prints the installed Halo package version in each image and fails unless it is 1.3.0 (the
training image must have it; the eval image is checked only if Halo is installed there). `smoke` runs entry/train/smoke.sh: the import check, 5 training steps and the Triton warning check. `train` runs
the full LoRA SFT of entry/train/sft_feeling_lines_lora.yaml. The dataset file is copied to the volume under
inputs/<sha256 prefix>-<name>, so a run names the exact data it read; checkpoints and logs go to runs/<NAME>/.
Nothing is pushed to the Hub from here.

The images are Halo's published 1.3.0 tags. Modal's Image Builder 2025.06 or newer keeps Modal's runtime apart
from Halo's packages (Halo's Modal guide); set MODAL_IMAGE_BUILDER_VERSION=2025.06 if the workspace is older.
No secret is attached: the model and data are public, as in the judges' rerun.
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
EVAL_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME = "halo-runs"
MNT = "/mnt/halo"
CODE = "/opt/feeling/train"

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
train_image = modal.Image.from_registry(TRAIN_IMAGE).entrypoint([]).env(ENV).add_local_dir(HERE, CODE)
# The vLLM image, as Halo's Modal guide sets it up ("Serving with vLLM", human-docs/modal.md on the competition
# branch from Dec 4): Modal's own client installed into the image, so Modal starts from the image's packages,
# and the image's PYTHONPATH kept as it is, since its first entry loads Halo's vLLM patches. The development
# routes stay off on a server that only answers requests.
EVAL_ENV = {k: v for k, v in ENV.items() if k != "PYTHONPATH"} | {"VLLM_SERVER_DEV_MODE": "0"}
eval_image = (modal.Image.from_registry(EVAL_IMAGE).entrypoint([])
              .run_commands('test -e /usr/local/bin/python || ln -s "$(command -v python3)" /usr/local/bin/python',
                            f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
              .env(EVAL_ENV))
volume = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)


def _dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "inputs", "runs"):
        (Path(MNT) / sub).mkdir(parents=True, exist_ok=True)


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
        return rc
    return _run(["python", "-c", "import halo.model_loading.model_preparation, halo.model_loading.finalization;"
                 "import torch, transformers, peft, trl, datasets, pyarrow, yaml;"
                 "print({m.__name__: getattr(m, '__version__', '?') for m in "
                 "(torch, transformers, peft, trl, datasets, pyarrow)})"],
                Path(MNT) / "runs" / "image-checks" / "train.log")


@app.function(image=eval_image, volumes={MNT: volume}, timeout=20 * 60)
def check_eval_image() -> int:
    """The eval image has what entry/eval/run_eval.py and the general check import, and Halo at 1.3.0 if it is
    installed there."""
    _dirs()
    rc = _run(["python", "-c", halo_version_check(required=False)], Path(MNT) / "runs" / "image-checks" / "eval.log")
    if rc:
        return rc
    return _run(["python", "-c", "import vllm, torch, transformers, peft, huggingface_hub, pyarrow;"
                 "print({m.__name__: getattr(m, '__version__', '?') for m in "
                 "(vllm, torch, transformers, peft, huggingface_hub, pyarrow)})"],
                Path(MNT) / "runs" / "image-checks" / "eval.log")


@app.function(image=train_image, gpu="H100", volumes={MNT: volume}, timeout=30 * 60)
def smoke_remote(data_rel: str, run: str) -> int:
    _dirs()
    out = Path(MNT) / "runs" / run / "smoke"
    rc = _run(["bash", f"{CODE}/smoke.sh", f"{MNT}/{data_rel}", str(out), "/workspace"], out / "modal.log")
    volume.commit()
    return rc


@app.function(image=train_image, gpu="H100", volumes={MNT: volume}, timeout=4 * 3600)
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
    return rc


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
def check_images() -> None:
    for name, fn in (("train", check_train_image), ("eval", check_eval_image)):
        rc = fn.remote()
        print(f"{name} image check: exit code {rc}")


@app.local_entrypoint()
def smoke(data: str, run: str) -> None:
    rc = smoke_remote.remote(_upload(data), run)
    print(f"smoke: exit code {rc}; log at {VOLUME}:/runs/{run}/smoke/smoke.log")
    if rc:
        raise SystemExit(rc)


@app.local_entrypoint()
def train(data: str, run: str) -> None:
    rc = train_remote.remote(_upload(data), run)
    print(f"train: exit code {rc}; checkpoints at {VOLUME}:/runs/{run}/train/checkpoints")
    if rc:
        raise SystemExit(rc)
