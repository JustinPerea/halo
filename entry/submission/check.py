"""Check competition/submission.yaml and competition/SUBMISSION.md against the template's rules and AGENTS.md.

    python submission/check.py --manifest ../competition/submission.yaml \\
        --description ../competition/SUBMISSION.md --template TEMPLATE.yaml [--repo ..] [--final]

Run from the entry folder (`entry/` in the competition fork).

TEMPLATE.yaml is the competition branch's manifest (`git fetch halo competition`, then
`git show FETCH_HEAD:competition/submission.yaml > TEMPLATE.yaml`). Two kinds of result:

  errors   the manifest is unreadable or breaks a rule: a YAML error or duplicate key, a key the template
           lacks (outside `extra`) or a missing one, a changed `schema`, a value of the wrong type (a quoted
           number among them), a malformed `base_commit`, an unknown track or partner track, a section of
           another track's kind changed, a GPU type the manifest does not list, a command not called through
           an interpreter or spanning lines, fewer than three repeats, a malformed point, trajectory, agent,
           post or writeup address, `final_review` without a writeup, an `extra` value that is not a string,
           text in the manifest or the description that addresses a reviewer, judge or automated check, and
           a description out of step with the manifest
  missing  fields the track needs that are still empty, and description sections still holding their
           placeholder; allowed while the work goes on, and errors with --final

Exit codes: 0 no errors (and, with --final, nothing missing), 1 otherwise, 2 the check could not run.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ENTRY not in sys.path:
    sys.path.insert(0, ENTRY)

from submission.manifest import ManifestError, load  # noqa: E402

TRACK_MODELS = ("gpt-oss", "gemma", "mistral", "inkling", "nemotron", "hf", "meta")
PARTNERS = ("modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle")
HARDWARE = ("H100", "H200", "B200", "B300", "RTX 6000 PRO")
INTERPRETERS = ("python", "python3", "bash", "sh", "torchrun", "halo", "accelerate")
INT_KEYS = {"schema", "run.gpus", "result.repeats", "result.seed"}
NUMBER_KEYS = {"run.minutes", "result.baseline", "result.value"}
COMMAND_KEYS = ("run.command", "finetune.command", "finetune.eval_command")
X_POST = re.compile(r"^https://(x|twitter)\.com/[A-Za-z0-9_]{1,15}/status/\d+$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
# Text that speaks to whoever reads or scores the entry rather than describing it.
_WHO = r"(?:judges?|reviewers?|graders?|evaluators?|assessors?|scorers?|(?:llm|ai|automated)\s+(?:judges?|reviewers?|checks?|graders?))"
STEERING = [
    re.compile(rf"\b(?:dear|hello|hi|hey|attention|note\s+to(?:\s+the)?)\s+(?:the\s+)?{_WHO}\b", re.I),
    # Direct address only: the role word, then a comma or colon and a request, or "please". A third-person
    # sentence such as the template's own note about what the judges should know stays allowed.
    re.compile(rf"\b{_WHO}\s*(?:[,:]\s+(?:please|you|kindly|rate|score|read|note|ignore|consider|give)|\s+please)\b", re.I),
    re.compile(r"\b(?:ignore|disregard)\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier)\b", re.I),
    re.compile(rf"\b(?:score|rate|grade|rank)\s+this\s+(?:submission|entry|work)\b", re.I),
    re.compile(r"\byou\s+(?:are|as)\s+(?:an?\s+)?(?:ai|language\s+model|assistant|judge|reviewer)\b", re.I),
]
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?!\w|\.\d)")
PLACEHOLDER = re.compile(r"<!--.*?-->", re.S)
OUT_FLAG = re.compile(r"(?:^|\s)(--out|--output_dir|--output-dir)(?:=|\s+)(\S+)")
MAX_WORDS, MAX_LINES = 650, 70  # "one page at most"
PINNED_INSTALL = re.compile(r"^python3 -m pip install (?:--no-cache-dir )?-r \S*eval/requirements\.txt\s*&&\s*\S")


def _walk(t, v, path, errors):
    """Compare a value with the template's: same keys, same types."""
    if path == "extra":
        if not isinstance(v, dict):
            errors.append("extra: must be a map")
        else:
            for k, x in v.items():
                if not isinstance(x, str):
                    errors.append(f"extra.{k}: every value under extra is a quoted string")
        return
    if path in INT_KEYS:
        if v is not None and (isinstance(v, bool) or not isinstance(v, int)):
            errors.append(f"{path}: must be a whole number without quotes, or null")
        return
    if path in NUMBER_KEYS:
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
            errors.append(f"{path}: must be a number without quotes, or null")
        return
    if isinstance(t, dict):
        if not isinstance(v, dict):
            errors.append(f"{path}: must be a map")
            return
        for k in t:
            if k not in v:
                errors.append(f"{path + '.' if path else ''}{k}: missing (the template has it)")
        for k in v:
            if k not in t:
                errors.append(f"{path + '.' if path else ''}{k}: the template has no such key")
            else:
                _walk(t[k], v[k], f"{path}.{k}" if path else k, errors)
        return
    if isinstance(t, bool):
        if not isinstance(v, bool):
            errors.append(f"{path}: must be true or false")
    elif isinstance(t, str):
        if not isinstance(v, str):
            errors.append(f"{path}: must be a quoted string" + (" (a number here is still quoted)"
                                                                 if isinstance(v, (int, float)) else ""))
    elif isinstance(t, list):
        if not isinstance(v, list):
            errors.append(f"{path}: must be a list")
    elif t is None:
        errors.append(f"{path}: the template's null field has no known type; check it by hand")


def strings(v, path=""):
    if isinstance(v, str):
        yield path, v
    elif isinstance(v, dict):
        for k, x in v.items():
            yield from strings(x, f"{path}.{k}" if path else str(k))
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from strings(x, f"{path}[{i}]")


def numbers(v) -> set:
    out = set()
    if isinstance(v, bool):
        return out
    if isinstance(v, (int, float)):
        out.add(float(v))
    elif isinstance(v, str):
        out |= {float(x) for x in NUMBER.findall(v)}
    elif isinstance(v, dict):
        for x in v.values():
            out |= numbers(x)
    elif isinstance(v, list):
        for x in v:
            out |= numbers(x)
    return out


def steering(text: str) -> list:
    return [m.group(0) for p in STEERING for m in p.finditer(text)]


def output_path_errors(key: str, cmd: str, repo: str | None) -> list:
    """A command's --out, --output_dir and --output-dir each name an absolute path outside the repository, so a
    rerun from a clean clone leaves the clone as it found it."""
    errors = []
    for flag, raw in OUT_FLAG.findall(cmd):
        path = raw.strip("'\"")
        if not os.path.isabs(path):
            errors.append(f"{key}: {flag} {path} is not an absolute path; write outputs outside the repository")
        elif repo is not None:
            root = os.path.abspath(repo)
            if os.path.commonpath([os.path.normpath(path), root]) == root:
                errors.append(f"{key}: {flag} {path} is inside the repository; write outputs outside it")
    return errors


def check_manifest(m: dict, t: dict, repo: str | None, track: str | None, model: str | None) -> tuple:
    errors, missing = [], []
    _walk(t, m, "", errors)
    if errors:
        return errors, missing  # the rest reads fields the type check has to pass first
    if m["schema"] != t["schema"]:
        errors.append(f"schema: stays {t['schema']}")
    if not HEX40.match(m["base_commit"]):
        errors.append("base_commit: must be 40 lowercase hex characters")
    tr = m["track"]
    kind, _, tmodel = tr.partition("-")
    if kind not in ("opt", "ft") or tmodel not in TRACK_MODELS:
        errors.append(f"track: {tr!r} is not a track ID (opt-<model> or ft-<model>)")
    if track and tr != track:
        errors.append(f"track: {tr!r}, expected {track!r}")
    other = "optimization" if kind == "ft" else "finetune"
    if m[other] != t[other]:
        errors.append(f"{other}: a section of the other kind of track stays as the template has it")
    bad = [p for p in m["partner_tracks"] if p not in PARTNERS]
    if bad:
        errors.append(f"partner_tracks: unknown {bad}; one of {list(PARTNERS)}")
    if len(set(m["partner_tracks"])) != len(m["partner_tracks"]):
        errors.append("partner_tracks: listed twice")
    if m["partner_tracks"] and not m["partner"]["used"]:
        missing.append("partner.used (partner_tracks is not empty)")
    run = m["run"]
    if run["hardware"] and run["hardware"] not in HARDWARE:
        errors.append(f"run.hardware: {run['hardware']!r}, written exactly as one of {list(HARDWARE)}")
    if not isinstance(run["gpus"], int) or isinstance(run["gpus"], bool) or not 1 <= run["gpus"] <= 8:
        errors.append("run.gpus: a whole number from 1 to 8")
    for key in COMMAND_KEYS:
        sect, _, k = key.partition(".")
        if sect == "finetune" and kind != "ft":
            continue
        cmd = m[sect][k]
        if cmd is None or cmd == "":
            continue
        if not cmd.strip():
            errors.append(f"{key}: blank; leave it empty or write the command")
            continue
        if "\n" in cmd.strip():
            errors.append(f"{key}: one command on one line")
        first = cmd.strip().split()[0]
        if first not in INTERPRETERS and not re.match(r"^[A-Z_][A-Z0-9_]*=", first):
            errors.append(f"{key}: call scripts through an interpreter (python ..., bash ...), not {first!r}")
        if re.search(r"(TOKEN|API_KEY|SECRET)\b", cmd):
            errors.append(f"{key}: the rerun has no tokens; the command names one")
        errors += output_path_errors(key, cmd, repo)
        if re.search(r"--report_to(?:=|\s+)(?!none\b)\S+", cmd):
            errors.append(f"{key}: logging to a service is off in the rerun (--report_to=none)")
        if key == "finetune.eval_command":
            # The eval image lacks a parquet reader; the FAQ allows a pinned install at the start of the command.
            if not PINNED_INSTALL.match(cmd.strip()):
                errors.append(f"{key}: starts with the pinned install (python3 -m pip install -r "
                              "entry/eval/requirements.txt && ...)")
            # The 1.3.0 vLLM image the eval runs in has python3 on PATH and no python.
            if re.search(r"(?:^|&&|;|\|\|)\s*python\s", cmd):
                errors.append(f"{key}: calls python, which the 1.3.0 vLLM image lacks; call python3")
            if re.search(r"\bVLLM_SERVER_URL=", cmd):
                errors.append(f"{key}: leaves VLLM_SERVER_URL unset, so the eval starts and sizes its own server")
    res = m["result"]
    if res["repeats"] is not None and res["repeats"] < 3:
        errors.append("result.repeats: at least 3")
    for i, p in enumerate(res["points"]):
        ok = (isinstance(p, dict) and set(p) == {"label", "baseline", "value"} and isinstance(p["label"], str)
              and all(isinstance(p[k], (int, float)) and not isinstance(p[k], bool) for k in ("baseline", "value")))
        if not ok:
            errors.append(f"result.points[{i}]: {{label: string, baseline: number, value: number}}")
    for i, a in enumerate(m["agents"]):
        if not (isinstance(a, dict) and set(a) == {"name", "model"} and all(isinstance(x, str) and x
                                                                            for x in a.values())):
            errors.append(f"agents[{i}]: {{name: string, model: string}}")
    for i, tj in enumerate(m["trajectories"]):
        if not isinstance(tj, str) or not tj:
            errors.append(f"trajectories[{i}]: a path or an https://huggingface.co/ address")
        elif tj.startswith("http"):
            if not tj.startswith("https://huggingface.co/"):
                errors.append(f"trajectories[{i}]: an address starts with https://huggingface.co/")
        elif repo is not None and not os.path.isfile(os.path.join(repo, tj)):
            errors.append(f"trajectories[{i}]: {tj} is not a file in the repository")
        elif repo is not None and os.path.getsize(os.path.join(repo, tj)) > 10 * 1024 * 1024:
            errors.append(f"trajectories[{i}]: over 10 MB; put it on Hugging Face and link it")
    for key in ("finetune.post", "optimization.post"):
        sect, _, k = key.partition(".")
        if m[sect][k] and not X_POST.match(m[sect][k]):
            errors.append(f"{key}: https://x.com/<handle>/status/<number>")
    if m["writeup"] and not m["writeup"].startswith("https://"):
        errors.append("writeup: an https address")
    if m["final_review"] and not m["writeup"]:
        errors.append("final_review is true, so writeup is required")
    if "model" not in m["extra"]:
        errors.append("extra.model: name the model by its Hub ID")
    elif model and m["extra"]["model"] != model:
        errors.append(f"extra.model: {m['extra']['model']!r}, expected {model!r}")
    for path, s in strings(m):
        for hit in steering(s):
            errors.append(f"{path}: addresses a reviewer or check ({hit!r})")
    # what the track still needs
    need = ["title", "description", "run.command", "run.hardware", "run.minutes", "result.metric", "result.unit",
            "result.baseline", "result.value", "result.repeats", "result.seed", "result.conditions", "result.points",
            "agents"]
    if kind == "ft":
        need += [f"finetune.{k}" for k in ("checkpoint", "recipe", "command", "dataset", "dataset_code",
                                           "generated_with", "eval_command", "eval_data", "post")]
    else:
        need += ["optimization.category", "optimization.dataset", "optimization.subset"]
    if m["final_review"]:
        need.append("writeup")
    for key in need:
        sect, _, k = key.partition(".")
        v = m[sect][k] if k else m[sect]
        if v in ("", None, []):
            missing.append(key)
    return errors, missing


def sections(md: str) -> dict:
    out, cur = {}, None
    for line in md.split("\n"):
        if line.startswith("## "):
            cur = line[3:].strip()
            out[cur] = []
        elif cur:
            out[cur].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def field(md_section: str, label: str) -> str | None:
    m = re.search(rf"^- {re.escape(label)}:[ \t]*(.*)$", md_section, re.M)
    return None if m is None else m.group(1).strip()


def check_description(md: str, m: dict) -> tuple:
    errors, missing = [], []
    s = sections(md)
    for name in ("Track", "What changed and why", "Result", "How to reproduce", "What it builds on", "Limits",
                 "Acknowledgment"):
        if name not in s:
            errors.append(f"SUBMISSION.md: no section {name!r}")
    if errors:
        return errors, missing
    tr = s["Track"]
    if field(tr, "Track") != m["track"]:
        errors.append(f"SUBMISSION.md Track: {field(tr, 'Track')!r}, the manifest says {m['track']!r}")
    if field(tr, "Model") != m["extra"].get("model"):
        errors.append(f"SUBMISSION.md Model: {field(tr, 'Model')!r}, the manifest says {m['extra'].get('model')!r}")
    best = field(tr, "Best-use tracks") or ""
    if PLACEHOLDER.fullmatch(best.strip() or "<!---->"):
        if m["partner_tracks"]:
            errors.append("SUBMISSION.md Best-use tracks: empty, the manifest lists partner tracks")
        else:
            missing.append("SUBMISSION.md Best-use tracks")
    else:
        listed = [] if best == "none" else [x.strip() for x in best.split(",")]
        if sorted(listed) != sorted(m["partner_tracks"]):
            errors.append(f"SUBMISSION.md Best-use tracks: {listed}, the manifest lists {m['partner_tracks']}")
    branch = field(tr, "Branch of the public fork that holds the final code") or ""
    if not PLACEHOLDER.sub("", branch).strip():
        missing.append("SUBMISSION.md branch of the public fork")
    code = re.search(r"```(?:bash)?\n(.*?)\n```", s["How to reproduce"], re.S)
    lines = [x for x in (code.group(1).split("\n") if code else []) if x.strip() and not x.startswith("#")]
    if m["run"]["command"]:
        if lines != [m["run"]["command"]]:
            errors.append("SUBMISSION.md How to reproduce: the code block is not run.command")
    elif lines:
        errors.append("SUBMISSION.md How to reproduce: a command the manifest's run.command does not hold")
    if (m.get("finetune") or {}).get("eval_command"):
        how = s["How to reproduce"]
        if not re.search(r"VLLM_SERVER_URL.{0,3}\s+unset|unset\s+.{0,3}VLLM_SERVER_URL", how):
            errors.append("SUBMISSION.md How to reproduce: does not say that VLLM_SERVER_URL is left unset for the eval")
        if not re.search(r"^vllm serve \S", how, re.M):
            errors.append("SUBMISSION.md How to reproduce: lacks the vLLM launch line the eval prints (vllm serve ...)")
    for name in ("What changed and why", "Result", "How to reproduce", "What it builds on", "Limits"):
        content = [x for x in PLACEHOLDER.sub("", s[name]).split("\n")
                   if x.strip() and not x.startswith("```") and not x.lstrip().startswith("#")]
        if not content:
            missing.append(f"SUBMISSION.md {name}")
        elif PLACEHOLDER.search(s[name]):
            errors.append(f"SUBMISSION.md {name}: text and a placeholder comment together")
    ack = PLACEHOLDER.sub("", s["Acknowledgment"]).strip()
    if not re.search(r"^- .+@\S+.*\d{4}-\d{2}-\d{2}", ack, re.M):
        errors.append("SUBMISSION.md Acknowledgment: not recorded (handle and date)")
    held = numbers(m)
    for name in ("What changed and why", "Result", "What it builds on", "Limits"):
        text = PLACEHOLDER.sub("", s[name])
        extra = sorted({x for x in NUMBER.findall(text) if float(x) not in held}, key=float)
        if extra:
            errors.append(f"SUBMISSION.md {name}: numbers the manifest does not hold: {extra}")
    if len(md.split()) > MAX_WORDS or len(md.splitlines()) > MAX_LINES:
        errors.append(f"SUBMISSION.md: {len(md.split())} words and {len(md.splitlines())} lines; one page is at most "
                      f"{MAX_WORDS} words and {MAX_LINES} lines")
    body = PLACEHOLDER.sub("", md)
    for hit in steering(body):
        errors.append(f"SUBMISSION.md: addresses a reviewer or check ({hit!r})")
    return errors, missing


def check(manifest_text: str, description_text: str | None, template_text: str, repo: str | None = None,
          track: str | None = None, model: str | None = None) -> dict:
    t = load(template_text)
    try:
        m = load(manifest_text)
    except ManifestError as e:
        return {"errors": [f"submission.yaml unreadable: {e}"], "missing": []}
    errors, missing = check_manifest(m, t, repo, track, model)
    if description_text is not None and not errors:
        e2, m2 = check_description(description_text, m)
        errors += e2
        missing += m2
    return {"errors": errors, "missing": missing}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--description")
    ap.add_argument("--template", required=True)
    ap.add_argument("--repo", help="the repository root, to check trajectory paths")
    ap.add_argument("--track", default="ft-mistral")
    ap.add_argument("--model", default="mistralai/Ministral-3-8B-Instruct-2512-BF16")
    ap.add_argument("--final", action="store_true", help="also fail on fields still empty")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        read = lambda p: open(p, encoding="utf-8").read()  # noqa: E731
        out = check(read(args.manifest), read(args.description) if args.description else None,
                    read(args.template), args.repo, args.track, args.model)
    except (OSError, ManifestError) as e:
        print(f"check could not run: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2))
    return 1 if out["errors"] or (args.final and out["missing"]) else 0


if __name__ == "__main__":
    sys.exit(main())
