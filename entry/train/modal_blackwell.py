"""The Blackwell check on Modal: the 5-step smoke run in Halo's Blackwell image on one B200, then a short eval.

  modal run entry/train/modal_blackwell.py --data DATASET/halo_train.jsonl --bank BANK.json --run NAME

The judges rerun the eval and retrain the top 5 on "the setup you declare, if we have it. Otherwise a B200 or B300
node" (the Discord FAQ, Dec 5). The manifest declares one H100. On Blackwell, Halo trains in a different image
(`halo:blackwell-1.3.0`, FlashAttention 4, against `hopper-1.3.0` with FlashAttention 3; Halo's human-docs/modal.md),
so this checks that the recipe trains there and that the eval command runs there.

- smoke: entry/train/smoke.sh in the Blackwell image, unchanged (5 steps, the import check, the Triton warning check).
- eval: entry/eval/run_eval.py in the same vLLM image as modal_app.py's eval_order, on the base model, with the pair
  counts cut to `--pairs` eval and `--pairs` fresh (default 10 each) and every other setting from eval_settings.json.

Cost bound: each function's timeout caps its GPU time, 25 minutes for the smoke run and 35 for the eval, which at
B200's listed $0.002081 a second (modal.com/pricing, read 2026-12-05) is at most about $7.50 of GPU in all. Logs go to
the halo-runs volume under runs/<NAME>/. No secret is attached and nothing is pushed.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import modal

from modal_app import (BASE_MODEL, BASE_REVISION, CODE, ENTRY_CODE, ENV, HERE, MNT, VOLUME, _ENTRY_IGNORE, _dirs,
                       _recorded, _result, _run, _upload, eval_image, volume)

BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
# Plain "B200" is exact: Modal documents "B200+" as the opt-in that may land on a B300, and no "B200!" (the "!" is
# H100's, against the H200 upgrade; modal.com/docs/guide/gpu, read 2026-12-05).
GPU = "B200"

app = modal.App("feeling-lines-blackwell-check")
# modal_app.py rides along so this module's import of it works in the container; the eval image is modal_app's own.
train_image = (modal.Image.from_registry(BLACKWELL_IMAGE).entrypoint([]).env(ENV).add_local_dir(HERE, CODE)
               .add_local_dir(HERE.parent, ENTRY_CODE, ignore=_ENTRY_IGNORE).add_local_python_source("modal_app"))
eval_image = eval_image.add_local_python_source("modal_app")


@app.function(image=train_image, gpu=GPU, volumes={MNT: volume}, timeout=25 * 60)
def smoke_b200(data_rel: str, run: str) -> int:
    _dirs()
    out = Path(MNT) / "runs" / run / "smoke"
    rc = _run(["bash", f"{CODE}/smoke.sh", f"{MNT}/{data_rel}", str(out), "/workspace"], out / "modal.log")
    volume.commit()
    return _result(rc)


@app.function(image=eval_image, gpu=GPU, volumes={MNT: volume}, timeout=35 * 60)
def eval_b200(bank_rel: str, settings_rel: str, run: str) -> int:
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


@app.local_entrypoint()
def main(data: str, bank: str, run: str, pairs: int = 10, purpose: str = "") -> None:
    purpose = purpose or (f"Blackwell check {run}: 5-step smoke in halo:blackwell-1.3.0, then {pairs}+{pairs}-pair "
                          "eval on the base model")
    code = "entry/train/modal_blackwell.py"
    settings = json.loads((HERE.parent / "eval" / "eval_settings.json").read_text())
    settings["pairs"] = {"eval": pairs, "fresh": pairs}
    cut = Path(tempfile.mkdtemp()) / f"eval_settings-{pairs}x2.json"
    cut.write_text(json.dumps(settings, indent=2) + "\n")
    rc = _recorded(smoke_b200, "smoke_b200", GPU, purpose, _upload(data), run, app_=app, code=code)
    print(f"smoke on {GPU}: exit code {rc}; log at {VOLUME}:/runs/{run}/smoke/smoke.log")
    if rc:
        raise SystemExit(rc)
    rc = _recorded(eval_b200, "eval_b200", GPU, purpose, _upload(bank), _upload(str(cut)), run, app_=app, code=code)
    print(f"eval on {GPU}: exit code {rc}; log at {VOLUME}:/runs/{run}/eval.log")
    if rc:
        raise SystemExit(rc)
