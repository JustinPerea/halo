"""The one spend guard every Modal call of this entry passes: reserve the worst case, run, settle, write the ledgers.

The cap is a constant, not a setting. A call whose timeout, at the H100 price, would take the total past it is
refused before `.remote()` runs. Each guarded call adds a machine-ledger row (providers/modal_runs.py) and a row
in the human ledger with a running total. A ledger switched off refuses the call.
"""
from __future__ import annotations

import fcntl
import os
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from providers import modal_runs
from providers.budget import Budget, BudgetExceeded

CAP_USD = 50.0
DEFAULT_SPEND_DIR = Path.home() / ".cache" / "halo-vis" / "spend"
DEFAULT_HUMAN_LEDGER = Path.home() / ".cache" / "halo-vis" / "ledger.md"
SPEND_DIR_ENV = "HALO_VIS_SPEND_DIR"
HUMAN_LEDGER_ENV = "HALO_VIS_LEDGER"
PRICED_GPU = "H100"  # the price used for every worst case, CPU-only calls included, as an upper bound


class SpendGuardError(RuntimeError):
    """Raised before a call when the guard cannot account for it."""


def spend_dir() -> str:
    return os.environ.get(SPEND_DIR_ENV) or str(DEFAULT_SPEND_DIR)


def human_ledger() -> str:
    return os.environ.get(HUMAN_LEDGER_ENV) or str(DEFAULT_HUMAN_LEDGER)


def _budget() -> Budget:
    return Budget(spend_dir(), "modal", CAP_USD)


def _append_human_row(what: str, units: str, usd: float, total: float) -> None:
    path = human_ledger()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    day = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    row = f"| {day} | Modal | contest credit | {' '.join(what.replace('|', '/').split())} | {units} | {usd:.2f} | {total:.2f} |\n"
    with open(path, "a+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0, os.SEEK_END)
            if f.tell():
                f.seek(f.tell() - 1)
                if f.read(1) != "\n":
                    f.write("\n")
            f.write(row)
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def guarded(call, *, app, function: str, gpu: str | None, timeout_s: int, purpose: str, code: str):
    """Run call() under the cap and return its result; raises BudgetExceeded or SpendGuardError before it runs."""
    if modal_runs.ledger_path() is None:
        raise SpendGuardError("the platform ledger is off; unset HALO_PLATFORM_LEDGER=off, a paid run needs a ledger")
    budget = _budget()
    budget.clear_stale()
    table = modal_runs.prices()
    _, count = modal_runs.parse_gpu(gpu)
    worst = timeout_s * max(count, 1) * table[PRICED_GPU]
    name = getattr(app, "name", None) or "?"
    if spend_dir() != str(DEFAULT_SPEND_DIR):
        print(f"spend guard: WARNING non-default spend state {spend_dir()}")
    try:
        ticket = budget.reserve(worst)
    except BudgetExceeded as e:
        print(f"spend guard: refused {function}: {e}")
        raise
    print(f"spend guard: reserved ${worst:.4f} for {function} (spent ${budget.state()['spent_usd']:.2f}, "
          f"cap ${CAP_USD:.2f}, state {spend_dir()})")
    started = time.time()
    status = "error"
    try:
        result = modal_runs.recorded(call, app=app, function=function, gpu=gpu, purpose=purpose, code=code)
        status = modal_runs.status_of(result)
        return result
    except BaseException as e:
        status = f"error: {type(e).__name__}"
        raise
    finally:
        seconds = time.time() - started
        gpu_name, count = modal_runs.parse_gpu(gpu)
        try:
            usd = modal_runs.estimate(gpu_name, count, seconds, table)
        except KeyError:
            usd = worst  # an unlisted GPU keeps its worst case
        budget.settle(ticket, usd)
        _append_human_row(f"{name}:{function}: {purpose} ({status})", f"{seconds:.0f} s, {gpu_name or 'CPU'}", usd,
                          budget.state()["spent_usd"])


def adjust(usd: float, note: str) -> None:
    """Add a billed difference to the total (a billing reconcile); raises BudgetExceeded past the cap."""
    budget = _budget()
    ticket = budget.reserve(usd)
    budget.settle(ticket, usd)
    _append_human_row(f"Billing adjustment: {note}", "n/a", usd, budget.state()["spent_usd"])
