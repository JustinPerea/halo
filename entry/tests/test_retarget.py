"""Every name the first entry used, found in entry/, is either gone or on ALLOWED with a reason.

The identifiers live here and nowhere else in the tree. An ALLOWED entry that matches nothing also fails, so the
list cannot outlive the thing it excuses."""
import os
import re
import sys
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)

SELF = os.path.relpath(os.path.abspath(__file__), ENTRY)
SKIP_DIRS = {"__pycache__"}

# Each pattern names one thing the first entry owned.
FIRST_ENTRY = {
    "old Modal volume": re.compile(r"halo-runs"),
    "old base revision": re.compile(r"cdbee75f17c0"),
    "old model repo": re.compile(r"qwen3-4b-feeling-lines-lora"),
    "Qwen family or model id": re.compile(r"Qwen|qwen"),
    # the dataset repo JustinGoodMachines/feeling-lines-sft is this entry's too, so only a bare name is the old app
    "old Modal app": re.compile(r"(?<![/\w-])feeling-lines-sft|feeling-lines-blackwell-check"),
    "old notes-folder ledger": re.compile(r"notes/platform-ledger"),
}

# (path under entry/, substring of the offending line, reason). Plan 01-02 removes the entries marked as its own.
ALLOWED = (
    ("eval/eval_settings.json", "Qwen", "names the first entry's base as the source of the sampling values"),
    ("eval/go_no_go.json", "qwen3_4b_base_dev", "names the first entry's base as the source of a reference score"),
    ("submission/settings.json", "(ft-hf, Qwen3-4B)",
     "credits the first entry by its track and base, which the writeup must do"),
    ("space/writeup.py", 'FIRST_ENTRY = "ft-hf, Qwen3-4B"',
     "credits the first entry by its track and base in the writeup, as the directive asks"),
    ("eval/judge.py", "Qwen3-style", "describes a family of chat templates the judge handles, not this entry's model"),
    ("general_check/scorers.py", "Qwen and others", "names a tool-call format some models emit, not this entry's model"),
    ("viz/point_sets.py", '"feeling-lines-sft", "halo_train.jsonl"',
     "the local inputs folder is named after this entry's dataset repo, not the old Modal app"),
    ("viz/refresh_judge_status.py", '"inputs", "feeling-lines-sft", "halo_train.jsonl"',
     "the local inputs folder is named after this entry's dataset repo, not the old Modal app"),
    ("space/publish_space.py", '"inputs", "feeling-lines-sft", "PIN.json"',
     "the local inputs folder is named after this entry's dataset repo, not the old Modal app"),
    ("rehearsal/launch.py", '"inputs", "feeling-lines-sft", "PIN.json"',
     "the local inputs folder is named after this entry's dataset repo, not the old Modal app"),
    ("rehearsal/launch.py", '"inputs", "feeling-lines-sft", "halo_train.jsonl"',
     "the local inputs folder is named after this entry's dataset repo, not the old Modal app"),
    ("train/modal_app.py", '"inputs" / "feeling-lines-sft" / "halo_train.jsonl"',
     "the local inputs folder is named after this entry's dataset repo, not the old Modal app"),
    ("tests/test_point_sets.py", '"feeling-lines-sft", "halo_train.jsonl"',
     "the local inputs folder is named after this entry's dataset repo, not the old Modal app"),
)

TEXT_SUFFIXES = {".py", ".json", ".md", ".yaml", ".yml", ".sh", ".txt", ".html", ".js", ".css"}


def entry_text_files():
    for root, dirs, files in os.walk(ENTRY):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            path = os.path.join(root, name)
            rel = os.path.relpath(path, ENTRY)
            if rel != SELF and os.path.splitext(name)[1] in TEXT_SUFFIXES:
                yield rel, path


def hits():
    out = []
    for rel, path in entry_text_files():
        with open(path, encoding="utf-8", errors="replace") as f:
            for n, line in enumerate(f, 1):
                for what, pat in FIRST_ENTRY.items():
                    if pat.search(line):
                        out.append((rel, n, what, line.rstrip("\n")))
    return out


def allowed(rel, line):
    return any(rel == p and sub in line for p, sub, _ in ALLOWED)


class Retarget(unittest.TestCase):
    def test_every_first_entry_name_is_gone_or_explained(self):
        bad = [f"{rel}:{n}: {what}: {line.strip()[:100]}" for rel, n, what, line in hits() if not allowed(rel, line)]
        self.assertEqual(bad, [], "first-entry names not on the allowed list:\n" + "\n".join(bad))

    def test_every_allowed_entry_still_matches_something(self):
        found = hits()
        stale = [f"{p}: {sub!r}" for p, sub, _ in ALLOWED if not any(rel == p and sub in line for rel, _, _, line in found)]
        self.assertEqual(stale, [], "allowed entries that match nothing:\n" + "\n".join(stale))

    def test_every_allowed_entry_has_a_reason(self):
        for p, sub, reason in ALLOWED:
            self.assertTrue(reason.strip(), f"{p}: {sub!r} has no reason")


if __name__ == "__main__":
    unittest.main()
