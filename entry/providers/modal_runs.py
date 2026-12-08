"""Record each Modal remote call in the platform ledger when it ends, on success or failure.

A local entrypoint (entry/train/modal_app.py, entry/train/modal_blackwell.py) wraps each `.remote()` call:

    rc = recorded(lambda: smoke_remote.remote(rel, run), app=app, function="smoke_remote", gpu="H100",
                  purpose=purpose, code="entry/train/modal_app.py")

One `run` record goes to the ledger's .calls.jsonl: provider "modal", the app id (read from the running app),
app name, function, the GPU type and count requested, the GPU the container reported (a remote function may
return {"rc": N, "gpu_landed": name}; the caller then gets N), wall-clock seconds timed on this machine, the
estimated GPU cost at Modal's listed price (providers.json, `compute.modal`), status and purpose. Any other
result, and any exception, passes through unchanged. Recording never fails a run: any error while writing is
printed as a warning.

The ledger is HALO_PLATFORM_LEDGER when set ("off" records nothing), else platform-ledger.md in the notes
folder beside the entry folder, when that folder exists; where it does not (a copy of the entry folder alone),
nothing is recorded. Standard library only, so it imports without Modal.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ENTRY = Path(__file__).resolve().parent.parent
if str(ENTRY) not in sys.path:
    sys.path.insert(0, str(ENTRY))

from providers import ledger as _ledger  # noqa: E402

PROVIDER = "modal"
LEDGER_ENV = "HALO_PLATFORM_LEDGER"
DEFAULT_LEDGER = ENTRY.parent / "notes" / "platform-ledger.md"
CONFIG = ENTRY / "providers" / "providers.json"


def ledger_path() -> str | None:
    v = os.environ.get(LEDGER_ENV)
    if v == "off":
        return None
    if v:
        return v
    return str(DEFAULT_LEDGER) if DEFAULT_LEDGER.parent.is_dir() else None


def prices(config_path: str | os.PathLike = CONFIG) -> dict:
    with open(config_path, encoding="utf-8") as f:
        return json.load(f)["compute"][PROVIDER]["gpu_usd_per_second"]


def parse_gpu(gpu: str | None) -> tuple:
    """("H100", 1) from "H100" or "H100!", ("B200", 2) from "B200:2", (None, 0) for no GPU. The "!" (no automatic
    upgrade) does not change the listed price."""
    if not gpu:
        return None, 0
    name, _, n = gpu.partition(":")
    return name.upper().rstrip("!"), int(n or 1)


def estimate(gpu: str | None, count: int, seconds: float, table: dict) -> float:
    """GPU dollars at the listed price; 0 for a CPU-only call. An unlisted GPU raises KeyError."""
    return 0.0 if not gpu else seconds * count * table[gpu]


def _warn(msg: str) -> None:
    print(f"warning: platform ledger: {msg}; the run carries on", file=sys.stderr)


def record(*, app_id: str | None, app_name: str, function: str, gpu: str | None, started: float, seconds: float,
           status: str, purpose: str, code: str, path: str | None = None, config_path=CONFIG,
           gpu_landed: str | None = None) -> dict | None:
    """Write one run record; returns it, or None when recording is off or failed (with a warning)."""
    try:
        path = path or ledger_path()
        if path is None:
            return None
        name, count = parse_gpu(gpu)
        try:
            usd = estimate(name, count, seconds, prices(config_path))
        except KeyError:
            _warn(f"no listed price for {name}; cost left at 0")
            usd = 0.0
        row = {"kind": "run", "provider": PROVIDER, "app_id": app_id or "unknown", "app_name": app_name,
               "function": function, "gpu": name, "gpu_count": count, "gpu_requested": gpu or None,
               "gpu_landed": (gpu_landed or "unknown") if name else None,
               "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
               "seconds": round(seconds, 3), "usd": round(usd, 6), "status": status,
               "purpose": " ".join(purpose.replace("|", "/").split()), "code": code}
        _ledger.add_record(path, row)
        return row
    except Exception as e:  # noqa: BLE001 - recording must never fail a run
        _warn(f"{type(e).__name__}: {e}")
        return None


def status_of(result) -> str:
    """ok for a 0 or None result, `exit N` for another integer exit code."""
    if result is None or result == 0 or isinstance(result, bool):
        return "ok"
    return f"exit {result}" if isinstance(result, int) else "ok"


def recorded(call, *, app, function: str, gpu: str | None, purpose: str, code: str, path: str | None = None,
             clock=time.time):
    """Run call() and record it when it ends; returns its result or re-raises its exception."""
    started = clock()
    status, landed = "error", None
    try:
        result = call()
        if isinstance(result, dict) and "rc" in result:
            landed, result = result.get("gpu_landed"), result["rc"]
        status = status_of(result)
        return result
    except BaseException as e:
        status = f"error: {type(e).__name__}"
        raise
    finally:
        try:
            app_id, app_name = getattr(app, "app_id", None), getattr(app, "name", None) or "?"
        except Exception:  # noqa: BLE001
            app_id, app_name = None, "?"
        record(app_id=app_id, app_name=app_name, function=function, gpu=gpu, started=started,
               seconds=clock() - started, status=status, purpose=purpose, code=code, path=path, gpu_landed=landed)
