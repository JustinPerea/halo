"""Write Modal's billed cost next to each app's ledger row, and print the totals per platform.

    with-key halo/modal -- python entry/providers/modal_billing.py reconcile --start 2026-12-04 --end 2026-12-05 \\
        [--modal PATH/TO/modal] [--purposes PURPOSES.json] [--ledger LEDGER.md]
    python entry/providers/modal_billing.py reconcile --report REPORT.json ...   # a saved report, no network
    python entry/providers/modal_billing.py summary [--ledger LEDGER.md]

`reconcile` reads `modal billing report --json --show-resources` for the date range (start inclusive, end
exclusive, UTC), or a saved copy of it, and adds one `billing` record per app and day to the ledger's
.calls.jsonl (hourly buckets summed by UTC day): the billed cost in all, by resource, the GPU types, and GPU-seconds derived from the billed GPU
cost at the listed price per second (providers.json, `compute.modal`). An app is matched to the ledger's run
records by its app id, and takes their purpose and code. An app with no run record takes its purpose from
--purposes ({app_id: {"purpose": ..., "code": ..., "landed": GPU the run's log shows}}) when given, else "from billing, purpose unknown"; a given purpose that starts with those words is a guess and
is still counted as unknown. A
rerun adds nothing for an app and day whose billed cost is already recorded. The billing report is the only
call that leaves this machine; the Modal client reads its token from the environment.

`summary` rewrites the ledger's generated block (compute apps and totals) and prints the totals per platform
as JSON: calls, tokens, GPU-hours and dollars, with the code that calls each one.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ENTRY = Path(__file__).resolve().parent.parent
if str(ENTRY) not in sys.path:
    sys.path.insert(0, str(ENTRY))

from providers import ledger as _ledger  # noqa: E402
from providers.modal_runs import CONFIG, PROVIDER, ledger_path, prices  # noqa: E402

UNKNOWN = "from billing, purpose unknown"
# The code behind each Modal app name, for apps the recorder never saw.
APP_CODE = {
    "feeling-lines-sft": "entry/train/modal_app.py",
    "feeling-lines-blackwell-check": "entry/train/modal_blackwell.py",
    "halo-pilot-amendment1": "pilot/modal_amendment1.py",
}


def fetch_report(start: str, end: str, modal_bin: str = "modal", run=subprocess.run) -> list:
    """The billing report as a list of {object_id, description, interval_start, resource, cost}."""
    # Hourly buckets, so an app's first billed hour stands in for its start when the recorder never saw it.
    cmd = [modal_bin, "billing", "report", "--start", start, "--end", end, "--resolution", "h", "--json",
           "--show-resources"]
    p = run(cmd, capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"modal billing report exited {p.returncode}: {(p.stderr or '').strip()[-500:]}")
    return json.loads(p.stdout)


def per_app_day(report: list, gpu_prices: dict) -> list:
    """One entry per (app id, UTC day): billed dollars in all and by resource, GPU types and derived GPU-seconds."""
    out = {}
    for r in report:
        day = r["interval_start"][:10]
        a = out.setdefault((r["object_id"], day), {
            "app_id": r["object_id"], "app_name": r.get("description") or "?", "day": day,
            "first_seen": r["interval_start"], "billed_usd": 0.0, "resources": {}, "gpu_types": set(),
            "gpu_seconds": 0.0})
        usd = float(r["cost"])
        res = r.get("resource") or "total"
        a["billed_usd"] += usd
        a["resources"][res] = a["resources"].get(res, 0.0) + usd
        a["first_seen"] = min(a["first_seen"], r["interval_start"])
        if res.upper() in gpu_prices:
            a["gpu_types"].add(res.upper())
            a["gpu_seconds"] += usd / gpu_prices[res.upper()]
    for a in out.values():
        a["billed_usd"] = round(a["billed_usd"], 8)
        a["resources"] = {k: round(v, 8) for k, v in sorted(a["resources"].items())}
        a["gpu_types"] = sorted(a["gpu_types"])
        a["gpu_seconds"] = round(a["gpu_seconds"], 1)
    return sorted(out.values(), key=lambda a: (a["first_seen"], a["app_id"]))


def reconcile(path: str, report: list, purposes: dict | None = None, config_path=CONFIG) -> dict:
    """Add the billing records the ledger lacks; returns {matched, from_notes, unknown, skipped, records}."""
    purposes = purposes or {}
    existing = _ledger.read_calls(path)
    runs = {}
    for r in existing:
        if r.get("kind") == "run" and r.get("provider") == PROVIDER:
            runs.setdefault(r["app_id"], []).append(r)
    done = {(r["app_id"], r["day"], round(r["billed_usd"], 6)) for r in existing
            if r.get("kind") == "billing" and r.get("provider") == PROVIDER}
    res = {"matched": [], "from_notes": [], "unknown": [], "skipped": [], "records": []}
    for a in per_app_day(report, prices(config_path)):
        if (a["app_id"], a["day"], round(a["billed_usd"], 6)) in done:
            res["skipped"].append(a["app_id"])
            continue
        given = purposes.get(a["app_id"])
        given = {"purpose": given} if isinstance(given, str) else (given or {})
        if a["app_id"] in runs:
            src, purpose, code = "ledger run", runs[a["app_id"]][-1]["purpose"], runs[a["app_id"]][-1]["code"]
            res["matched"].append(a["app_id"])
        elif given.get("purpose"):
            # A purpose that only guesses (it starts with UNKNOWN) still counts as unknown.
            src, purpose = ("unknown" if given["purpose"].startswith(UNKNOWN) else "notes"), given["purpose"]
            code = given.get("code") or APP_CODE.get(a["app_name"], "?")
            res["from_notes" if src == "notes" else "unknown"].append(a["app_id"])
        else:
            src, purpose, code = "unknown", UNKNOWN, APP_CODE.get(a["app_name"], "?")
            res["unknown"].append(a["app_id"])
        landed = given.get("landed") or next((r.get("gpu_landed") for r in reversed(runs.get(a["app_id"], []))
                                              if r.get("gpu_landed") not in (None, "unknown")), None)
        rec = {"kind": "billing", "provider": PROVIDER, **a, "gpu_landed": landed if a["gpu_types"] else None,
               "purpose": " ".join(purpose.replace("|", "/").split()),
               "purpose_source": src, "code": code,
               "reconciled": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        _ledger._append(path + ".calls.jsonl", json.dumps(rec, sort_keys=True) + "\n")
        res["records"].append(rec)
    _ledger.render(path)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rc = sub.add_parser("reconcile")
    rc.add_argument("--start", help="first day, UTC (YYYY-MM-DD)")
    rc.add_argument("--end", help="the day after the last, UTC (exclusive)")
    rc.add_argument("--report", help="a saved `modal billing report --json --show-resources` instead of fetching")
    rc.add_argument("--modal", default=os.environ.get("MODAL_CLI", "modal"), help="the modal client to run")
    rc.add_argument("--purposes", help="JSON {app_id: {purpose, code}} for apps the recorder never saw")
    rc.add_argument("--ledger", default=None)
    sm = sub.add_parser("summary")
    sm.add_argument("--ledger", default=None)
    args = ap.parse_args(argv)
    path = args.ledger or ledger_path()
    if not path:
        ap.error("no ledger: pass --ledger or set HALO_PLATFORM_LEDGER")
    if args.cmd == "summary":
        _ledger.render(path)
        print(json.dumps(_ledger.totals(_ledger.read_calls(path)), indent=2, sort_keys=True))
        return 0
    if args.report:
        with open(args.report, encoding="utf-8") as f:
            report = json.load(f)
    elif args.start and args.end:
        report = fetch_report(args.start, args.end, args.modal)
    else:
        ap.error("reconcile needs --report, or --start and --end")
    purposes = None
    if args.purposes:
        with open(args.purposes, encoding="utf-8") as f:
            purposes = json.load(f)
    res = reconcile(path, report, purposes)
    print(json.dumps({k: v for k, v in res.items() if k != "records"}, indent=2))
    for r in res["records"]:
        print(f"{r['app_id']} {r['app_name']} {r['day']}: billed ${r['billed_usd']:.4f}, "
              f"{r['gpu_seconds'] / 3600:.3f} GPU-h {'/'.join(r['gpu_types']) or 'CPU only'} ({r['purpose_source']}): "
              f"{r['purpose']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
