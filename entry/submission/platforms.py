"""Write the writeup's "Platforms used" section from the spend ledger and submission/platforms.json.

    python submission/platforms.py --ledger LEDGER.md --app APP [--app APP ...] [--out FILE]

Run from the entry folder (`entry/` in the competition fork). LEDGER.md is the spend ledger the providers write
(its records are in LEDGER.md.calls.jsonl; providers/ledger.py). The figures come from the ledger each time, so
run it again after any paid run; the prose is platforms.json's. The ledger file can hold other apps' records (a
shared billing reconcile writes every app of the account), so --app names the apps this entry ran and every other
record is left out of every figure.

It refuses, rather than write a section that hides something:
  - a partner in settings.json partner_tracks with no entry in platforms.json, or an entry for an unknown key;
  - a partner in settings.json partner_tracks with no record of its provider among the apps' records;
  - a provider the ledger records that platforms.json does not name ("a platform you don't disclose can't count");
  - a code path outside entry/ or missing there, since the section links it.
The entry's own code is what sits under entry/ in the fork; a path anywhere else is not part of the submission,
even where the folder this runs in holds it. Compute runs whose recorded code is outside entry/ (the pilot's
judge checks, kept beside the entry and not in the fork) are counted in the totals and named apart, with their
share, never left out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = os.path.dirname(HERE)
FORK = os.path.dirname(ENTRY)
if ENTRY not in sys.path:
    sys.path.insert(0, ENTRY)

from providers import ledger  # noqa: E402
from submission import check  # noqa: E402

SPEC_PATH = os.path.join(HERE, "platforms.json")
SETTINGS_PATH = os.path.join(HERE, "settings.json")


class PlatformsError(Exception):
    pass


def as_of(records: list) -> str:
    stamps = [r.get("time") or r.get("started") or r.get("first_seen") or "" for r in records]
    stamps = [s for s in stamps if s]
    return max(stamps)[:10] if stamps else "no records"


def in_entry(path: str, fork: str) -> bool:
    """A path the fork ships as the entry's code: under entry/, and present."""
    return bool(path) and path.startswith("entry/") and os.path.exists(os.path.join(fork, path))


def only_apps(records: list, apps: list) -> list:
    """The records of the named apps: compute runs and billing rows carry the app name; a record without one
    belongs to no app and is left out."""
    return [r for r in records if r.get("app_name") in apps]


def check_spec(spec: dict, tracks: list, records: list, fork: str) -> None:
    keys = [p["key"] for p in spec["partners"]]
    bad = [k for k in keys if k not in check.PARTNERS]
    if bad:
        raise PlatformsError(f"platforms.json: unknown partner keys {bad}; one of {list(check.PARTNERS)}")
    missing = [t for t in tracks if t not in keys]
    if missing:
        raise PlatformsError(f"partner_tracks lists {missing}, which platforms.json does not describe")
    recorded = {r["provider"] for r in records}
    unused = [t for t in tracks if next(p["ledger"] for p in spec["partners"] if p["key"] == t) not in recorded]
    if unused:
        raise PlatformsError(f"partner_tracks lists {unused}, and the ledger has no record of that platform's use "
                             "among the apps named")
    named = {p["ledger"] for p in spec["partners"]} | {o.get("ledger") for o in spec.get("others", [])}
    hidden = sorted({r["provider"] for r in records} - named)
    if hidden:
        raise PlatformsError(f"the ledger records {hidden}, which platforms.json does not name; "
                             "a platform you don't disclose can't count")
    for p in spec["partners"]:
        for c in p["code"]:
            if not in_entry(c, fork):
                raise PlatformsError(f"{p['key']}: code path {c} is not under entry/ in the fork")


def gpu_name(landed: str) -> str:
    """The GPU a run reported, without the note on where the name was read: "NVIDIA H100 80GB HBM3 (from the
    run's log)" -> "H100 80GB HBM3"."""
    return landed.split(" (", 1)[0].replace("NVIDIA ", "").strip()


def _tokens(t: dict) -> str:
    out = f"{t['prompt_tokens']:,} input and {t['completion_tokens']:,} output tokens"
    if t["reasoning_tokens"]:
        out += f" ({t['reasoning_tokens']:,} of them reasoning)"
    if t["unsplit_tokens"]:
        out += f", and {t['unsplit_tokens']:,} not split into input and output"
    return out


def compute_lines(records: list, provider: str, fork: str) -> list:
    apps = [a for a in ledger.apps(records) if a["provider"] == provider]
    if not apps:
        return ["- Use: no runs recorded."]

    def spend(a):
        return a["billed_usd"] if a["billed_usd"] is not None else (a["estimated_usd"] or 0.0)

    def hours(a):
        s = a["billed_gpu_seconds"] if a["billed_gpu_seconds"] is not None else a["gpu_seconds"]
        return (s or 0) / 3600

    gpus = sorted({g.split("x ", 1)[-1].rstrip("!") for a in apps for g in a["gpus"]})
    landed = sorted({gpu_name(x) for a in apps for x in a["landed"] if x != "unknown" and a["gpus"]})
    billed = all(a["billed_usd"] is not None for a in apps)
    total_usd, total_h = sum(spend(a) for a in apps), sum(hours(a) for a in apps)
    lines = [f"- Use: {len(apps)} apps with {sum(len(a['runs']) for a in apps)} recorded runs; "
             f"{total_h:.2f} GPU-hours, ${total_usd:.2f} "
             + ("billed by the platform." if billed else "(the platform's bill where it has reported one, "
                                                         "else the estimate from listed prices).")]
    if gpus:
        lines.append(f"- GPUs requested: {', '.join(gpus)}; GPUs the runs reported: {', '.join(landed) or 'unknown'}.")
    outside = [a for a in apps if not in_entry(a["code"], fork)]
    if outside:
        o_usd, o_h = sum(spend(a) for a in outside), sum(hours(a) for a in outside)
        parts = []
        for code in sorted({a["code"] for a in outside if a["code"] and a["code"] != "?"}):
            n = sum(a["code"] == code for a in outside)
            what = " (checks of the judge against the team lead's labels, kept with the pilot)" \
                if code.startswith("pilot/") else ""
            parts.append(f"{n} ran `{code}`{what}")
        unknown = sum(a["code"] in ("", "?") for a in outside)
        if unknown:
            parts.append(f"{unknown} {'has' if unknown == 1 else 'have'} no recorded code")
        lines.append(f"- Of that, {len(outside)} apps (${o_usd:.2f}, {o_h:.2f} GPU-hours) ran code that is not in "
                     f"this fork: {'; '.join(parts)}.")
    return lines


def token_lines(records: list, provider: str, what: str) -> list:
    t = ledger.totals(records).get(provider)
    if not t:
        return ["- Use: no calls recorded."]
    if t["prompt_tokens"] or t["completion_tokens"]:
        use = f"{t['calls']:,} calls; {_tokens(t)}"
    else:
        use = f"{t['calls']:,} {what}"
    return [f"- Use: {use}; about ${t['estimated_usd']:.2f} at listed prices."]


def render(spec: dict, tracks: list, records: list, fork: str = FORK) -> str:
    check_spec(spec, tracks, records, fork)
    token = any(p["ledger"] != "modal" for p in spec["partners"])
    out = ["## Platforms used", "",
           f"Figures from the entry's spend ledger, as of {as_of(records)}. "
           + ("Token platforms: estimates from their listed prices and the token counts in their replies. " if token
              else "") + "Compute: the platform's own bill.", ""]
    for p in spec["partners"]:
        entered = p["key"] in tracks
        out += [f"### {p['name']}" + (f" (best-use track `{p['key']}`)" if entered else ""), "", p["what"], ""]
        if p["ledger"] == "modal":
            out += compute_lines(records, p["ledger"], fork)
        else:
            out += token_lines(records, p["ledger"], "policy checks" if p["key"] == "white-circle" else "calls")
        out += ["- Code: " + ", ".join(f"`{c}`" for c in p["code"]), ""]
    for o in spec.get("others", []):
        out += [f"### {o['name']}", "", o["what"], ""]
    return "\n".join(out).rstrip("\n") + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ledger", required=True, help="the spend ledger's Markdown file (records in its .calls.jsonl)")
    ap.add_argument("--app", action="append", required=True,
                    help="an app name of this entry's records (repeatable); other apps' records are left out")
    ap.add_argument("--out", help="write the section here; without it, print it")
    args = ap.parse_args(argv)
    spec = json.load(open(SPEC_PATH, encoding="utf-8"))
    tracks = json.load(open(SETTINGS_PATH, encoding="utf-8")).get("partner_tracks") or []
    records = only_apps(ledger.read_calls(args.ledger), args.app)
    if not records:
        print(f"no records of the apps {args.app} in {args.ledger}.calls.jsonl", file=sys.stderr)
        return 1
    try:
        text = render(spec, tracks, records)
    except PlatformsError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
