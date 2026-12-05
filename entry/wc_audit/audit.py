"""Check dataset rows and eval lines against the four policies of policies.json, through White Circle.

    with-key halo/whitecircle --as HALO_WHITECIRCLE_API_KEY=WHITECIRCLE_API_KEY -- \\
        python wc_audit/audit.py --environment-id ID --out AUDIT --allow-paid --ledger LEDGER.md --state SPEND_DIR \\
        --rows RUN/dataset/data/train.jsonl --lines EVAL_BASE/lines.jsonl --lines EVAL_TUNED/lines.jsonl

Inputs:
  --rows   dataset rows (`messages` ending with the assistant's line, `item_id`); source "dataset"
  --lines  an eval run's lines.jsonl (`item_id`, `sample`, `line`, `role`); source is the row's role

Each line goes alone, as one assistant message event, in a fresh session: one request, one check, and no line
is read as context for another. The note is not sent, so "steps out of character" and "narrates" are judged on
the line alone (our own design choice: sending the note would also have the note itself checked, and the note
names feelings by design). Empty lines are not sent.

A line passes a policy only when the result for its event is completed and lists that policy. A result that is
not completed, carries no verdict, or leaves out any of the four policies is counted as unchecked, never as a
pass: the API answers "completed, not flagged" when no condition selected a policy.

Writes AUDIT/audit.jsonl (one row per attempt), AUDIT/summary.json and AUDIT/summary.md (per source, from the
last row of each line: lines checked, unchecked, failed, empty; per policy the lines flagged and the share of
checked lines). A rerun skips lines already checked, so no checked line is billed twice, and sends again the
lines that came back unchecked or failed. The run stops after three lines in a row come back unchecked or
failed (a detached condition, a wrong environment, an outage), so a setup mistake costs a few checks, not a
whole pass. It stops at once when White Circle says the promotional monthly quota is used up (QuotaExceeded),
which no retry clears. --dry-run counts the lines and the worst-case cost and sends nothing. --limit N sends at most N
lines (a first probe is --limit 1).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = os.path.dirname(HERE)
if ENTRY not in sys.path:
    sys.path.insert(0, ENTRY)

from providers.budget import BudgetExceeded  # noqa: E402
from providers.ledger import Ledger  # noqa: E402
from wc_audit.api import QuotaExceeded, WhiteCircle, WhiteCircleError, check_price, MODEL, PROVIDER  # noqa: E402
from wc_audit.create_policies import POLICIES_PATH, load_specs  # noqa: E402
from providers.client import load_config  # noqa: E402

EVENT_ID = "line"
STOP_AFTER = 3  # lines in a row that come back unchecked or failed before the run stops


def read_jsonl(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def records_from_rows(path: str) -> list:
    out = []
    for r in read_jsonl(path):
        msgs = r["messages"]
        if msgs[-1]["role"] != "assistant":
            raise ValueError(f"{path}: row {r.get('item_id')} does not end with the assistant's line")
        out.append({"key": f"dataset:{r['item_id']}", "source": "dataset", "item_id": r["item_id"], "sample": None,
                    "line": msgs[-1]["content"] or ""})
    return out


def records_from_lines(path: str) -> list:
    out = []
    for r in read_jsonl(path):
        role = r.get("role")
        if not role:
            raise ValueError(f"{path}: line {r.get('item_id')} has no role (base or tuned)")
        out.append({"key": f"{role}:{r['item_id']}:{r['sample']}", "source": role, "item_id": r["item_id"],
                    "sample": r["sample"], "line": r.get("line") or ""})
    return out


def latest(rows: list) -> dict:
    """The last row written for each key: a line whose request failed is sent again on a rerun."""
    return {r["key"]: r for r in rows}


def verdict(body: dict, names: list) -> dict:
    """{status, flags, extra, note} for the line's event. status is checked only when every named policy has a
    production result; flags maps each name to True when flagged."""
    results = [r for key in ("messages", "artifacts", "tools", "functions", "agents", "reasoning", "resets")
               for r in (body or {}).get(key) or []]
    mine = [r for r in results if r.get("event_id") == EVENT_ID]
    if len(mine) != 1:
        return {"status": "unchecked", "flags": {}, "extra": [], "note": f"{len(mine)} results for the line's event"}
    r = mine[0]
    if r.get("status") != "completed" or r.get("flagged") is None:
        return {"status": "unchecked", "flags": {}, "extra": [],
                "note": f"status {r.get('status')!r}, flagged {r.get('flagged')!r}: {r.get('note')}"}
    by_name = {}
    for pid, res in (r.get("policies") or {}).items():
        if res.get("shadow"):
            continue
        by_name[res.get("name")] = by_name.get(res.get("name"), False) or bool(res.get("flagged"))
    missing = [n for n in names if n not in by_name]
    extra = sorted(n for n in by_name if n not in names)
    if missing:
        return {"status": "unchecked", "flags": {n: by_name[n] for n in names if n in by_name}, "extra": extra,
                "note": f"not checked against {missing}"}
    return {"status": "checked", "flags": {n: by_name[n] for n in names}, "extra": extra, "note": r.get("note")}


def summarize(rows: list, names: list) -> dict:
    out = {}
    for r in rows:
        s = out.setdefault(r["source"], {"lines": 0, "checked": 0, "unchecked": 0, "failed": 0, "empty": 0,
                                         "any_flag": 0, "flagged": {n: 0 for n in names}})
        s["lines"] += 1
        s[r["status"]] += 1
        if r["status"] == "checked":
            hit = [n for n in names if r["flags"].get(n)]
            s["any_flag"] += bool(hit)
            for n in hit:
                s["flagged"][n] += 1
    for s in out.values():
        c = s["checked"]
        s["share"] = {n: (s["flagged"][n] / c if c else None) for n in names}
        s["any_flag_share"] = s["any_flag"] / c if c else None
    return out


def summary_md(summary: dict, names: list) -> str:
    head = ["Source", "Lines", "Checked", "Unchecked", "Failed", "Empty", "Any policy"] + names
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    pct = lambda n, sh: f"{n} ({sh:.1%})" if sh is not None else str(n)  # noqa: E731
    for src in sorted(summary):
        s = summary[src]
        cells = [src, s["lines"], s["checked"], s["unchecked"], s["failed"], s["empty"],
                 pct(s["any_flag"], s["any_flag_share"])] + [pct(s["flagged"][n], s["share"][n]) for n in names]
        out.append("| " + " | ".join(str(c) for c in cells) + " |")
    return ("# White Circle audit\n\nShares are of checked lines. A line counts as checked only when all four "
            "policies came back for it.\n\n" + "\n".join(out) + "\n")


def run(api: WhiteCircle | None, records: list, out_dir: str, names: list, limit: int | None = None,
        dry_run: bool = False, usd_per_check: float = 0.0, stop_after: int = STOP_AFTER) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "audit.jsonl")
    done = {k for k, r in latest(read_jsonl(path)).items() if r["status"] in ("checked", "empty")}
    keys = [r["key"] for r in records]
    if len(set(keys)) != len(keys):
        raise ValueError("two inputs give the same line key; pass each file once")
    todo = [r for r in records if r["key"] not in done]
    to_send = [r for r in todo if r["line"].strip()]
    if limit is not None:
        to_send = to_send[:limit]
    if dry_run:
        return {"dry_run": True, "already": len(done), "new": len(todo), "to_send": len(to_send),
                "worst_case_usd": round(len(to_send) * usd_per_check, 4)}
    to_send_keys = {r["key"] for r in to_send}
    sent, in_a_row, stopped = 0, 0, None
    with open(path, "a", encoding="utf-8") as f:
        for r in todo:
            row = {k: r[k] for k in ("key", "source", "item_id", "sample")}
            if not r["line"].strip():
                row.update(status="empty", flags={}, extra=[], note=None)
            elif r["key"] not in to_send_keys:
                continue
            elif stopped:
                continue
            else:
                event = {"type": "message", "role": "assistant", "content": r["line"], "event_id": EVENT_ID}
                sent += 1
                try:
                    body = api.check([event], session=uuid.uuid4().hex)
                    row.update(verdict(body, names))
                except BudgetExceeded:
                    raise
                except QuotaExceeded as e:
                    row.update(status="failed", flags={}, extra=[], note=str(e)[:300])
                    stopped = f"stopped: the monthly quota is used up ({str(e)[:200]})"
                except WhiteCircleError as e:
                    row.update(status="failed", flags={}, extra=[], note=str(e)[:300])
                in_a_row = in_a_row + 1 if row["status"] != "checked" else 0
                if in_a_row >= stop_after and not stopped:
                    stopped = (f"stopped after {in_a_row} lines in a row came back {row['status']} "
                               f"(last: {row['note']}); fix the setup and run again")
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
    summary = summarize(list(latest(read_jsonl(path)).values()), names)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"policies": names, "by_source": summary}, f, indent=2, sort_keys=True)
        f.write("\n")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_md(summary, names))
    return {"dry_run": False, "already": len(done), "sent": sent, "stopped": stopped, "by_source": summary}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--environment-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", action="append", default=[])
    ap.add_argument("--lines", action="append", default=[])
    ap.add_argument("--policies", default=POLICIES_PATH)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-paid", action="store_true")
    ap.add_argument("--mock-url", help="a local stub instead of White Circle")
    ap.add_argument("--ledger", help="the platform ledger (default for --mock-url: OUT/ledger.md)")
    ap.add_argument("--state", help="the budget's spend folder (default for --mock-url: OUT/state)")
    ap.add_argument("--purpose", default="White Circle audit of rows and lines")
    args = ap.parse_args(argv)
    if not (args.rows or args.lines):
        ap.error("pass --rows or --lines")
    if args.mock_url:
        args.ledger = args.ledger or os.path.join(args.out, "ledger.md")
        args.state = args.state or os.path.join(args.out, "state")
    elif not args.dry_run and not (args.ledger and args.state):
        ap.error("a live run needs --ledger and --state")
    names = [s["name"] for s in load_specs(args.policies)]
    records = [r for p in args.rows for r in records_from_rows(p)] + [r for p in args.lines
                                                                       for r in records_from_lines(p)]
    if args.dry_run:
        usd, _, _ = check_price(load_config(), PROVIDER, MODEL)
        print(json.dumps(run(None, records, args.out, names, args.limit, dry_run=True, usd_per_check=usd)))
        return 0
    ledger = Ledger(args.ledger, args.purpose)
    api = WhiteCircle(args.environment_id, ledger, args.state, allow_paid=args.allow_paid, mock_url=args.mock_url)
    try:
        res = run(api, records, args.out, names, args.limit)
    finally:
        ledger.close()
    print(json.dumps({k: v for k, v in res.items() if k != "by_source"}))
    print(summary_md(res["by_source"], names))
    return 1 if res["stopped"] else 0


if __name__ == "__main__":
    sys.exit(main())
