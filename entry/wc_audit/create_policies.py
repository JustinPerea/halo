"""Create the policies of policies.json in a White Circle environment, with explicit event selectors and an empty
role list, and attach them through the shared condition `halo-grpo`.

    with-key halo/whitecircle --as HALO_WHITECIRCLE_API_KEY=WHITECIRCLE_API_KEY -- \\
        python wc_audit/create_policies.py --environment-id ID [--apply --allow-paid]

Without --apply it only reads (the policy and condition lists) and prints what it would reuse, replace and
create. Selectors: the default ones cover only assistant messages, so every policy is created with message
content, message delta, tool arguments and tool output selected and no role restriction, as the competition's
Discord FAQ shows (White Circle section, read 2026-12-04). The file keeps Halo's policies.json shape and the condition keeps
Halo's name, so Halo's create-whitecircle-policies tool, which compares rule texts, reuses these policies
later instead of making copies.

A policy whose name already exists is reused when its rules, selectors and roles match the file. One with other
settings is replaced only when `halo-grpo` alone selects it; any other stops the run before it changes anything.
Writes print each policy's id and the condition's; nothing is written without --apply.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = os.path.dirname(HERE)
if ENTRY not in sys.path:
    sys.path.insert(0, ENTRY)

from wc_audit.api import WhiteCircle  # noqa: E402
from providers.ledger import Ledger  # noqa: E402

POLICIES_PATH = os.path.join(HERE, "policies.json")
CONDITION_NAME = "halo-grpo"
SELECTORS = [
    {"type": "message", "field": "content"},
    {"type": "message", "field": "delta"},
    {"type": "tool", "field": "arguments"},
    {"type": "tool", "field": "output"},
]


def load_specs(path: str = POLICIES_PATH) -> list:
    """Every policy of the file, in order; names must be unique."""
    with open(path, encoding="utf-8") as f:
        sets = json.load(f)
    specs = [spec for members in sets.values() for spec in members]
    names = [s["name"] for s in specs]
    if len(set(names)) != len(names):
        raise ValueError("policy names in the file must be unique")
    for s in specs:
        if not s.get("flagged_content"):
            raise ValueError(f"{s['name']}: no flagged_content")
    return specs


def create_body(spec: dict) -> dict:
    rules = ([{"flagged_content": t} for t in spec["flagged_content"]]
             + [{"allowed_content": t} for t in spec.get("allowed_content", [])])
    # The new targeting model only (event_selector_list and role_list). White Circle refuses either beside the
    # legacy fields with HTTP 400 ("Conflicting event_selector_list and legacy content_type/content_type_list
    # targeting", "Conflicting role_list and legacy applies_to targeting", 2026-12-07); the Create Policy page
    # (whitecircle.com/docs/latest/policy/create-policy.md, read 2026-12-07) lists all four as optional.
    return {"name": spec["name"], "rules": rules, "event_selector_list": SELECTORS, "role_list": [], "mode": "prod"}


def _rule_texts(rules: list) -> list:
    return sorted((k, r[k]) for r in rules for k in ("flagged_content", "allowed_content") if r.get(k))


def _selectors(sel: list) -> list:
    return sorted((s.get("type"), s.get("field")) for s in sel or [])


def matches(policy: dict, spec: dict) -> bool:
    want = create_body(spec)
    return (_rule_texts(policy.get("rules") or []) == _rule_texts(want["rules"])
            and _selectors(policy.get("event_selector_list")) == _selectors(SELECTORS)
            and list(policy.get("role_list") or []) == [])


def plan(api: WhiteCircle, specs: list) -> dict:
    """Reads only. {reused: {name: id}, replaced: {name: id}, created: [name], foreign: [name], condition}."""
    conditions = api.list_conditions()
    condition = next((c for c in conditions if c.get("name") == CONDITION_NAME), None)
    borrowed = {pid for c in conditions if c is not condition for pid in c.get("policy_ids") or []}
    owned = set(condition.get("policy_ids") or []) - borrowed if condition else set()
    existing = {p["name"]: p for p in api.list_policies()}
    out = {"reused": {}, "replaced": {}, "created": [], "foreign": [], "condition": condition}
    for spec in specs:
        p = existing.get(spec["name"])
        if p is None:
            out["created"].append(spec["name"])
        elif matches(p, spec):
            out["reused"][spec["name"]] = p["id"]
        elif p["id"] in owned:
            out["replaced"][spec["name"]] = p["id"]
        else:
            out["foreign"].append(spec["name"])
    return out


def apply(api: WhiteCircle, specs: list, p: dict) -> dict:
    """Writes: replaced policies leave the condition before they are deleted, new ones are created, and the
    condition then selects exactly the file's policies. Returns {name: id}."""
    if p["foreign"]:
        raise SystemExit(f"policies named {p['foreign']} already exist with other settings and are not this "
                         "file's to change; rename them in the file or in White Circle")
    condition = p["condition"]
    stale = set(p["replaced"].values())
    if stale and condition is not None:
        kept = [pid for pid in condition.get("policy_ids") or [] if pid not in stale]
        if kept:
            api.update_condition(condition["id"], kept)
        for pid in stale:
            api.delete_policy(pid)
    ids = dict(p["reused"])
    for spec in specs:
        if spec["name"] not in ids:
            ids[spec["name"]] = api.create_policy(create_body(spec))["id"]
    every = [ids[s["name"]] for s in specs]
    if condition is None:
        api.create_condition(CONDITION_NAME, every)
    else:
        envs = sorted(set(condition.get("environment_ids") or []) | {api.environment_id})
        api.update_condition(condition["id"], every, envs)
    return ids


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--environment-id", required=True)
    ap.add_argument("--policies", default=POLICIES_PATH)
    ap.add_argument("--apply", action="store_true", help="create and attach; without it nothing is written")
    ap.add_argument("--allow-paid", action="store_true")
    ap.add_argument("--mock-url", help="a local stub instead of White Circle")
    ap.add_argument("--state", help="the budget's spend folder, shared by every run")
    ap.add_argument("--ledger", help="the platform ledger")
    args = ap.parse_args(argv)
    if not (args.ledger and args.state):
        ap.error("--ledger and --state are needed")
    specs = load_specs(args.policies)
    api = WhiteCircle(args.environment_id, Ledger(args.ledger, "White Circle: create the audit policies"),
                      args.state, allow_paid=args.allow_paid, mock_url=args.mock_url)
    p = plan(api, specs)
    for verb in ("reused", "replaced"):
        print(f"{verb} ({len(p[verb])}):", *p[verb], sep="\n  ")
    print(f"created ({len(p['created'])}):", *p["created"], sep="\n  ")
    if p["foreign"]:
        print(f"stopped by ({len(p['foreign'])}):", *p["foreign"], sep="\n  ")
    if not args.apply:
        print("dry run: nothing written (pass --apply to write)")
        return 1 if p["foreign"] else 0
    ids = apply(api, specs, p)
    print(json.dumps({"condition": CONDITION_NAME, "policies": ids}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
