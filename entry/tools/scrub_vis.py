"""This entry's scrub of session logs (and Markdown text) for publishing, built on the two pinned tools.

  scrub_vis.py --src FOLDER_OR_FILE --out STAGING --owner keep|replace [--names F --private-names F --local-patterns F]

The pinned first-entry scrub (structure, keys, trufflehog) and the pinned checker (its patterns) are imported by
path after their sha256 is checked against scrub-pin.json; a mismatch stops the run before any transcript is read.
Every private list is read at run time from an uncommitted file and never copied. The copies go to
STAGING/trajectories/ and the counts to STAGING/report.json, which holds no matched text. A record type the pinned
scrub does not handle keeps only its structural keys, and the account ids those records held are removed wherever
they appear. A base64 run of OPAQUE_RUN's length (an image, a file copy, a signature) becomes a marker before any name
rule runs: no scan reads pixels, and the pinned checker's line join is quadratic in a run's length. The checker reads
each line as written, so every string is checked again in its escaped form, where an escape's letter or backslash can
complete an email or path pattern, and a 6 or 8 digit #reference goes when its record's line holds a board word.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import hashlib
import importlib.util
import json
import os
import re
import secrets
import subprocess
import sys
from pathlib import Path

CACHE = os.path.join(os.path.expanduser("~"), ".cache", "halo-vis")
DEFAULT_TOOLS = os.path.join(CACHE, "tools")
MAX_BYTES = 9_500_000
PINNED = ("scrub_trajectories.py", "check_entry.py")
CHECKER_PYTHON = "/opt/homebrew/bin/python3.12"
FINDING = re.compile(r"^(?P<path>.+?):(?P<line>\d+): (?P<rule>[\w-]+): (?P<excerpt>.*)$")
SUMMARY = re.compile(r"scanned (\d+) files, (\d+) findings, (\d+) suppressed")
OPAQUE_RUN = re.compile(r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/=_-]{4096,}")
CONVERSATION = frozenset({"user", "assistant", "attachment", "system", "queue-operation"})
ESCAPE_UNIT = re.compile(r"\\u[0-9a-fA-F]{4}|\\.|[^\\]", re.DOTALL)
NEEDS_ESCAPE = re.compile(r'["\\\x00-\x1f]')
ID_KEYS = frozenset({"accountUuid", "organizationUuid", "ownerAccountUuid", "ownerOrganizationUuid", "account",
                     "bridgeSessionId"})


class ScrubError(Exception):
    pass


def removed(kind: str) -> str:
    return f"[removed: {kind}]"


def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_pinned(tools: str) -> tuple:
    """(scrub module, checker module), each imported by path after its sha256 matched scrub-pin.json."""
    with open(os.path.join(tools, "scrub-pin.json"), encoding="utf-8") as f:
        pins = json.load(f)
    mods = []
    for name in PINNED:
        path = os.path.join(tools, name)
        if name not in pins or sha256_file(path) != pins[name]:
            raise ScrubError(f"{name} does not match its pin")
        spec = importlib.util.spec_from_file_location("pinned_" + name[:-3], path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        mods.append(mod)
    return tuple(mods)


def read_list(path: str) -> list:
    """The non-empty lines of a private list; raises when the file is missing or holds none (an empty pattern matches all)."""
    if not os.path.isfile(path):
        raise ScrubError(f"{os.path.basename(path)} is missing")
    with open(path, encoding="utf-8") as f:
        items = [ln.rstrip("\n") for ln in f if ln.strip()]
    if not items:
        raise ScrubError(f"{os.path.basename(path)} holds no entry")
    return items


def alternation(items: list):
    return re.compile("|".join(re.escape(i) for i in sorted(items, key=len, reverse=True)), re.IGNORECASE)


class Rules:
    """The replacements of this entry, in order: opaque runs, account ids, names, local details, the owner's name,
    the checker's rules, then the checker's email and path rules on the string as written in its JSON line."""

    def __init__(self, check, names, private_names, local_patterns, seeds, public, owner_name, owner_mode, ids=frozenset()):
        self.check = check
        self.ids = ids
        self.names = alternation(names)
        self.private_names = alternation(private_names)
        self.local = local_patterns
        self.cast = sum(check.load_cast(Path(seeds)), [])
        patterns = check.owner_patterns(owner_name)
        parts = owner_name.split()
        self.kept = {owner_name, *[w for w in parts if len(w) >= 3], "".join(parts)} if owner_mode == "keep" else set()
        self.owner = check.Owner(patterns, check.load_public_ids(Path(public), patterns))

    def has_board_word(self, line: str) -> bool:
        """Whether the checker reads a 6 or 8 digit #reference on this line as a board reference; a board-reference
        marker the scrub writes brings the word with it."""
        return bool(self.check.BOARD_WORDS.search(line)) or any(
            len(m.group(1)) not in (6, 8) for m in self.check.BOARD_REF.finditer(line))

    def apply(self, s: str, counts: collections.Counter, board: bool = True) -> str:
        s, n = OPAQUE_RUN.subn(removed("opaque data"), s)
        counts["opaque data"] += n
        for value in self.ids:
            n = s.count(value)
            if n:
                s = s.replace(value, removed("account id"))
                counts["account id"] += n
        for kind, rx in (("name", self.names), ("private name", self.private_names)):
            s, n = rx.subn(removed("name"), s)
            counts[kind] += n
        for fixed in self.local:
            n = s.count(fixed)
            if n:
                s = s.replace(fixed, removed("local detail"))
                counts["local detail"] += n
        s = self.owner_pass(s, counts)
        for pattern in self.check.PRIVATE_PATTERNS:
            s, n = pattern.subn(removed("private-string"), s)
            counts["private-string"] += n
        s, n = self.check.BOARD_REF.subn(
            lambda m: m.group(0) if len(m.group(1)) in (6, 8) and not board else removed("board-reference"), s)
        counts["board-reference"] += n
        s, n = self.check.EMAIL.subn(removed("email"), s)
        counts["email"] += n
        for pattern in self.cast:
            s, n = pattern.subn(removed("cast"), s)
            counts["cast"] += n
        for kind, patterns in (("secret-token", self.check.SECRET_PATTERNS),
                               ("reviewer-manipulation", self.check.MANIPULATION_PATTERNS)):
            for pattern in patterns:
                s, n = pattern.subn(removed(kind), s)
                counts[kind] += n
        return self.escaped_view(s, counts) if NEEDS_ESCAPE.search(s) else s

    def escaped_view(self, s: str, counts: collections.Counter) -> str:
        """s with every match of the checker's email and path rules in its JSON-escaped form replaced, each widened
        to whole escapes so the result still decodes."""
        enc = json.dumps(s, ensure_ascii=False)[1:-1]
        found = [(m.start(), m.end(), "email") for m in self.check.EMAIL.finditer(enc)]
        found += [(m.start(), m.end(), "private-string") for p in self.check.PRIVATE_PATTERNS for m in p.finditer(enc)]
        if not found:
            return s
        starts = [m.start() for m in ESCAPE_UNIT.finditer(enc)]

        def unit(i):
            k = bisect.bisect_right(starts, i) - 1
            return starts[k], starts[k + 1] if k + 1 < len(starts) else len(enc)

        spans = []
        for start, end, kind in sorted((unit(a)[0], unit(b - 1)[1], kind) for a, b, kind in found):
            if spans and start < spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], end)
            else:
                spans.append([start, end, kind])
        out, at = [], 0
        for start, end, kind in spans:
            out += [enc[at:start], removed(kind)]
            counts[kind] += 1
            at = end
        out.append(enc[at:])
        return json.loads('"' + "".join(out) + '"')

    def owner_pass(self, s: str, counts: collections.Counter) -> str:
        public = [m.span() for p in self.owner.public for m in p.finditer(s)]
        spans = []
        for pattern in self.owner.patterns:
            for m in pattern.finditer(s):
                if not any(a <= m.start() and m.end() <= b for a, b in public):
                    spans.append((m.start(), m.end(), m.group(0)))
        spans.sort(key=lambda x: (x[0], -x[1]))
        out, at = [], 0
        for start, end, text in spans:
            if start < at:
                continue
            out.append(s[at:start])
            if text in self.kept:
                out.append(text)
                counts["owner_kept"] += 1
            else:
                out.append(removed("owner name"))
                counts["owner name"] += 1
            at = end
        out.append(s[at:])
        return "".join(out)


def build_scrubber(pinned, rules, home: str, secrets_found=()):
    structural = pinned.STRUCTURAL | {"agentId"}

    class VisScrubber(pinned.Scrubber):
        board = True

        def record(self, r):
            t = r.get("type")
            if t not in CONVERSATION and any(k not in structural for k in r):
                self.counts[f"metadata:{t}"] += 1
                r = {k: (v if k in structural else removed("metadata")) for k, v in r.items()}
            self.board = rules.has_board_word(json.dumps(r, ensure_ascii=False))
            try:
                return super().record(r)
            finally:
                self.board = True

        def text(self, s):
            return super().text(rules.apply(s, self.counts, self.board) if s else s)
    return VisScrubber(home, [], {}, secrets_found)


def collect_ids(sources: list) -> frozenset:
    """The account and bridge ids held by the source logs' non-conversation records."""
    found = set()
    for src, _ in sources:
        if src.suffix != ".jsonl":
            continue
        with open(src, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and rec.get("type") not in CONVERSATION:
                    found.update(v for k, v in rec.items() if k in ID_KEYS and isinstance(v, str) and v)
    return frozenset(found)


def line_count(path) -> int:
    with open(path, encoding="utf-8") as f:
        return sum(1 for _ in f)


def split_file(path: Path, max_bytes: int) -> list:
    """The file as is when it fits, else parts at line boundaries; returns the paths written."""
    if path.stat().st_size <= max_bytes:
        return [path]
    parts, current, size, number = [], [], 0, 1

    def flush():
        nonlocal current, size, number
        target = path.with_name(f"{path.stem}.part{number:02d}{path.suffix}")
        target.write_text("".join(current), encoding="utf-8")
        parts.append(target)
        current, size, number = [], 0, number + 1

    with open(path, encoding="utf-8") as f:
        for line in f:
            width = len(line.encode("utf-8"))
            if width > max_bytes:
                raise ScrubError(f"one line of {path.name} is larger than --max-bytes")
            if current and size + width > max_bytes:
                flush()
            current.append(line)
            size += width
    if current:
        flush()
    path.unlink()
    return parts


def gather(src: Path) -> list:
    """(source file, label) for a session folder's .jsonl files, or the one file named."""
    if src.is_file():
        return [(src, src.name)]
    found = [(f, str(Path(src.name) / f.relative_to(src))) for f in sorted(src.rglob("*.jsonl"))]
    if not found:
        raise ScrubError(f"no .jsonl files in {src}")
    return found


def scrub_text_file(sc, src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
        for line in fin:
            fout.write(sc.text(line.rstrip("\n")) + "\n")


def scrub_sources(pinned, rules, sources: list, out_dir: Path, home: str, secrets_found=()):
    sc = build_scrubber(pinned, rules, home, secrets_found)
    for src, label in sources:
        if src.suffix == ".jsonl":
            sc.file(src, out_dir / label, label)
        else:
            scrub_text_file(sc, src, out_dir / label)
    return sc


def run_process(argv: list) -> tuple:
    done = subprocess.run(argv, capture_output=True, text=True, check=False)
    return done.returncode, done.stdout, done.stderr


def run_checker(runner, tools: str, root: str, owner_name: str, python: str = CHECKER_PYTHON) -> tuple:
    """(finding lines, files, findings, suppressed) of the pinned checker on root with every path explicit."""
    argv = [python, "-I", "-B", os.path.join(tools, "check_entry.py"), "--root", root, "--repo", tools,
            "--seeds", os.path.join(tools, "seeds.json"), "--public", os.path.join(tools, "check_entry_public.txt"),
            "--allow", os.path.join(tools, "allow-vis.txt"), "--owner-name", owner_name]
    code, out, _ = runner(argv)
    found = SUMMARY.search(out)
    if code not in (0, 1) or not found:
        raise ScrubError(f"the pinned checker did not finish (exit {code})")
    lines = [ln for ln in out.splitlines() if FINDING.match(ln)]
    return lines, int(found.group(1)), int(found.group(2)), int(found.group(3))


def count_matches(rx, files: list) -> int:
    total = 0
    for path in files:
        with open(path, encoding="utf-8") as f:
            total += sum(len(rx.findall(line)) for line in f)
    return total


def count_fixed(values, files: list) -> int:
    total = 0
    for path in files:
        with open(path, encoding="utf-8") as f:
            total += sum(line.count(v) for line in f for v in values)
    return total


def run_gitleaks(runner, folder: str, report: str) -> list:
    """Gitleaks' hits on folder as (rule, file name, line); the matched text is never read."""
    code, _, err = runner(["gitleaks", "dir", folder, "--redact", "--no-banner", "--report-path", report])
    if code not in (0, 1):
        raise ScrubError(f"gitleaks did not finish (exit {code}): {err.strip()[-200:]}")
    with open(report, encoding="utf-8") as f:
        return [(h["RuleID"], os.path.basename(h["File"]), int(h["StartLine"])) for h in json.load(f) or []]


def scan_output(pinned, check, rules, tools, out_dir: Path, owner_name: str, runner, trufflehog, image, gitleaks_report,
                gitleaks_reviewed=()):
    """The scan set over the copies; every count except owner_kept must read 0."""
    files = sorted(p for p in out_dir.rglob("*") if p.is_file())
    leaks = run_gitleaks(runner, str(out_dir), gitleaks_report)
    secret_rx = [*(rx for _, rx in pinned.KEY_PATTERNS), *check.SECRET_PATTERNS]
    scans = {
        "forbidden_names": count_matches(rules.names, files),
        "private_names": count_matches(rules.private_names, files),
        "local_detail": count_fixed(rules.local, files),
        "secret_patterns": sum(count_matches(rx, files) for rx in secret_rx),
        "trufflehog": len(trufflehog(out_dir, image)),
        "gitleaks_unreviewed": sum(1 for hit in leaks if hit not in gitleaks_reviewed),
        "account_ids": count_fixed(rules.ids, files),
    }
    kept = rules.kept
    lines, _, _, _ = run_checker(runner, tools, str(out_dir), owner_name)
    other = 0
    owner_kept = 0
    for ln in lines:
        m = FINDING.match(ln)
        if m["rule"] == "private-string" and m["excerpt"] in kept:
            owner_kept += 1
        else:
            other += 1
    probe = secrets.token_hex(8)
    if count_matches(re.compile(re.escape(probe)), files):
        raise ScrubError("the pass B probe string occurs in the copies")
    _, _, found_b, suppressed_b = run_checker(runner, tools, str(out_dir), probe)
    scans.update({"checker_pass_a_other": other, "owner_kept": owner_kept, "checker_pass_b": found_b + suppressed_b})
    return scans


def run(args, runner=run_process, trufflehog=None) -> dict:
    """The scrub: copies into out/trajectories, report.json beside them; returns the report."""
    pinned, check = load_pinned(args.tools)
    trufflehog = trufflehog or pinned.run_trufflehog
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise ScrubError(f"{out} is not empty")
    owner_name = args.owner_name or check.read_owner_name(os.getcwd())
    sources = gather(Path(args.src))
    rules = Rules(check, read_list(args.names), read_list(args.private_names), read_list(args.local_patterns),
                  os.path.join(args.tools, "seeds.json"), os.path.join(args.tools, "check_entry_public.txt"),
                  owner_name, args.owner, collect_ids(sources))
    out_dir = out / "trajectories"
    home = os.path.expanduser("~")
    sc = scrub_sources(pinned, rules, sources, out_dir, home)
    found = trufflehog(out_dir, args.image)
    if found:
        extra = set()
        for rec in found:
            for key in ("Raw", "RawV2"):
                if rec.get(key):
                    extra.update(pinned.raw_forms(rec[key]))
        for p in out_dir.rglob("*"):
            if p.is_file():
                p.unlink()
        sc = scrub_sources(pinned, rules, sources, out_dir, home, extra)
    written = {}
    for src, label in sources:
        if src.suffix == ".jsonl":
            written[label] = split_file(out_dir / label, args.max_bytes)
    lines_equal = all(sum(line_count(p) for p in written[label]) == line_count(src)
                      for src, label in sources if src.suffix == ".jsonl")
    reviewed = {(rule, name, int(line)) for rule, name, line in (r.split(":") for r in args.gitleaks_reviewed)}
    scans = scan_output(pinned, check, rules, args.tools, out_dir, owner_name, runner, trufflehog, args.image,
                        str(out / "gitleaks.json"), reviewed)
    report = {"files": len(sources), "removals": dict(sorted(sc.counts.items())), "scans": scans, "lines_equal": lines_equal,
              "file_bytes": {p.name: p.stat().st_size for p in sorted(out_dir.rglob("*")) if p.is_file()},
              "gitleaks_reviewed": sorted(args.gitleaks_reviewed),
              "flagged": [{"file": f["file"], "line": f["line"]} for f in sc.flags]}
    with open(out / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
        f.write("\n")
    return report


def main(argv=None, runner=run_process, trufflehog=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--owner", required=True, choices=("keep", "replace"))
    ap.add_argument("--owner-name")
    ap.add_argument("--names", default=os.path.join(CACHE, "forbidden-names.txt"))
    ap.add_argument("--private-names", default=os.path.join(CACHE, "private-names.txt"))
    ap.add_argument("--local-patterns", default=os.path.join(CACHE, "local-patterns.txt"))
    ap.add_argument("--tools", default=DEFAULT_TOOLS)
    ap.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    ap.add_argument("--gitleaks-reviewed", action="append", default=[], metavar="RULE:FILE:LINE",
                    help="a gitleaks hit a person read and found not to be a secret; recorded in the report")
    ap.add_argument("--image", default="trufflesecurity/trufflehog:latest")
    args = ap.parse_args(argv)
    try:
        report = run(args, runner, trufflehog)
    except (ScrubError, OSError, ValueError, KeyError) as e:
        print(f"scrub_vis: {e}", file=sys.stderr)
        return 2
    bad = {k: v for k, v in report["scans"].items() if k != "owner_kept" and v}
    print(f"scrubbed {report['files']} files; owner_kept {report['scans']['owner_kept']}; "
          + (f"scans not zero: {sorted(bad)}" if bad else "every scan reads 0"))
    return 1 if bad or not report["lines_equal"] else 0


if __name__ == "__main__":
    sys.exit(main())
