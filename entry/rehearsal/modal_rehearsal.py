"""The clean-machine rehearsal on Modal: each phase in Halo's public image, on the GPU the manifest declares, from a
fresh checkout of a git bundle, with no token, no secret and no cache volume (every download starts cold).

    REHEARSAL_BUNDLE=fork.bundle modal run rehearsal/modal_rehearsal.py --branch BRANCH --out DIR

rehearsal/go.sh (TARGET=modal) makes the bundle and calls this after its checks. Phase "train" runs in the
training image and phase "eval" in the vLLM image, as rehearse.sh runs them through docker; rehearsal/steps.py holds
the steps. Settings from the environment: TRAIN_IMAGE, EVAL_IMAGE, REHEARSAL_GPU (default H100), EVAL_REPEATS (1),
SKIP_TRAIN, RUN_REPEATS, PREFETCH_COMMAND, REHEARSAL_MAX_USD (default 10).

Spend: the two functions' timeouts are set so that both running to their limits stay under REHEARSAL_MAX_USD at
Modal's listed H100 price; the run is refused before it starts if they cannot. Each call goes into the platform
ledger (providers/modal_runs.py) like the other Modal runs.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
TRAIN_IMAGE = os.environ.get("TRAIN_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
EVAL_IMAGE = os.environ.get("EVAL_IMAGE", "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
GPU = os.environ.get("REHEARSAL_GPU", "H100")
BUNDLE = os.environ.get("REHEARSAL_BUNDLE", "")
H100_USD_PER_S = 0.001097  # Modal's listed H100 price, as entry/providers/modal_runs.py uses it
TRAIN_TIMEOUT = 30 * 60   # a 3-minute training run plus the model's download, with room
EVAL_TIMEOUT = 115 * 60   # the downloads step and the eval (the judges give one eval 2 hours)
SCRATCH = "/scratch"
# rehearse.sh's docker -e list, so a step sees what it sees there; no token, no server URL.
ENV = {"HF_HOME": f"{SCRATCH}/hf", "HF_DATASETS_CACHE": f"{SCRATCH}/hf/datasets", "TMPDIR": f"{SCRATCH}/tmp",
       "HALO_DATA_ROOT": SCRATCH, "PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
       "HF_HUB_DISABLE_TELEMETRY": "1"}
REMOTE_BUNDLE = "/rehearsal/fork.bundle"
REMOTE_STEPS = "/rehearsal/steps.py"
CHECKOUT = "/workspace"  # where the fork is checked out in each phase, as rehearse.sh mounts it


def _image(ref: str, needs_modal_client: bool) -> modal.Image:
    img = modal.Image.from_registry(ref).entrypoint([])
    if needs_modal_client:
        # The vLLM image needs Modal's client to run a Modal function at all (Halo's Modal guide does the same).
        img = img.run_commands('test -e /usr/local/bin/python || ln -s "$(command -v python3)" /usr/local/bin/python',
                               f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    img = img.add_local_file(HERE / "steps.py", REMOTE_STEPS)
    if modal.is_local() and BUNDLE:
        img = img.add_local_file(BUNDLE, REMOTE_BUNDLE)
    return img


app = modal.App("halo-rehearsal")
train_image = _image(TRAIN_IMAGE, needs_modal_client=False)
eval_image = _image(EVAL_IMAGE, needs_modal_client=True)


def _phase(phase: str, branch: str, settings: dict) -> dict:
    sys.path.insert(0, "/rehearsal")
    import steps
    for sub in ("hf/datasets", "tmp"):
        os.makedirs(f"{SCRATCH}/{sub}", exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("MODAL_") and "TOKEN" not in k} | ENV
    # The checkout goes where the judges' whitehalo launch and rehearse.sh mount it, /workspace (PYTHONPATH and the
    # working folder), so its own Halo runs; the image's copy is moved aside to /workspace.image.
    return steps.run_phase(phase, REMOTE_BUNDLE, branch, "/work", env, settings, checkout_at=CHECKOUT)


@app.function(image=train_image, gpu=GPU, timeout=TRAIN_TIMEOUT)
def train_phase(branch: str, settings: dict) -> dict:
    return _phase("train", branch, settings)


@app.function(image=eval_image, gpu=GPU, timeout=EVAL_TIMEOUT)
def eval_phase(branch: str, settings: dict) -> dict:
    return _phase("eval", branch, settings)


def worst_case_usd() -> float:
    return (TRAIN_TIMEOUT + EVAL_TIMEOUT) * H100_USD_PER_S


@app.local_entrypoint()
def main(branch: str, out: str, purpose: str = "clean-machine rehearsal on Modal"):
    if not BUNDLE or not Path(BUNDLE).is_file():
        sys.exit("set REHEARSAL_BUNDLE to the git bundle (rehearsal/go.sh makes it)")
    cap = float(os.environ.get("REHEARSAL_MAX_USD", "10"))
    if GPU != "H100" or worst_case_usd() > cap:
        sys.exit(f"refused: worst case ${worst_case_usd():.2f} on {GPU} against a cap of ${cap:.2f}")
    settings = {k: os.environ[k] for k in ("EVAL_REPEATS", "SKIP_TRAIN", "RUN_REPEATS", "PREFETCH_COMMAND")
                if os.environ.get(k)}
    sys.path.insert(0, str(HERE.parent))
    sys.path.insert(0, str(HERE))
    import steps
    try:
        from providers.modal_runs import recorded
    except Exception as e:  # noqa: BLE001 - recording must never stop a run
        print(f"warning: platform ledger: recorder not loaded ({e}); the run carries on", file=sys.stderr)
        recorded = None
    results = []
    for name, fn in (("train_phase", train_phase), ("eval_phase", eval_phase)):
        box = {}

        def call(fn=fn):
            box["r"] = fn.remote(branch, settings)
            bad = any(r[2] != 0 for r in box["r"]["rows"])
            return {"rc": 1 if bad else 0, "gpu_landed": (box["r"]["machine"].splitlines() or [""])[0]}

        if recorded:
            recorded(call, app=app, function=name, gpu=GPU, purpose=purpose, code="entry/rehearsal/modal_rehearsal.py")
        else:
            call()
        results.append(box["r"])
        if name == "train_phase" and any(r[2] != 0 for r in box["r"]["rows"]):
            print("the train phase failed; the eval phase still runs, since it does not read the training output")
    print(steps.write_results(results, out))
    print(f"results in {out}")
