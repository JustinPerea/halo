"""The judge's model id and revision are written in eval/eval_settings.json and nowhere else under entry/.

A judge change after revalidation then edits one file. cards/third_party.json may name the judge too, but only
with the same revision, so the card has to follow the change. This file holds neither string: it reads them."""
import json
import os
import shutil
import tempfile
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = ENTRY  # the tree scanned; a test points it elsewhere
SETTINGS = "eval/eval_settings.json"
CARD = "cards/third_party.json"
SKIP_DIRS = {"__pycache__"}


def judge(root):
    with open(os.path.join(root, SETTINGS), encoding="utf-8") as f:
        j = json.load(f)["judge"]
    return j["model"], j["revision"]


def text_files(root):
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            path = os.path.join(dirpath, name)
            try:
                with open(path, encoding="utf-8") as f:
                    yield os.path.relpath(path, root), f.read()
            except (UnicodeDecodeError, OSError):
                continue  # binary


def scan(root):
    """path:line for every use of the judge's id or revision outside the two files that may hold them."""
    model, revision = judge(root)
    bad = []
    for rel, text in text_files(root):
        if rel == SETTINGS:
            continue
        if rel == CARD:
            entry = json.loads(text).get("models", {}).get(model)
            if entry is not None and entry.get("revision") == revision:
                continue
            bad.append(f"{rel}: the judge's entry is missing or carries another revision than {SETTINGS}")
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if model in line or revision in line:
                bad.append(f"{rel}:{n}")
    return bad


class JudgeSourceTests(unittest.TestCase):
    def test_the_judge_is_named_only_in_the_settings_and_the_card(self):
        self.assertEqual(scan(ROOT), [], "the judge's id or revision outside eval_settings.json")

    def test_scan_finds_a_py_file_naming_the_revision(self):
        with tempfile.TemporaryDirectory() as d:
            for rel in (SETTINGS, CARD):
                os.makedirs(os.path.join(d, os.path.dirname(rel)), exist_ok=True)
                shutil.copy(os.path.join(ENTRY, rel), os.path.join(d, rel))
            self.assertEqual(scan(d), [])
            _, revision = judge(d)
            with open(os.path.join(d, "x.py"), "w") as f:
                f.write(f"A = 1\nREV = '{revision}'\n")
            self.assertEqual(scan(d), ["x.py:2"])

    def test_scan_finds_a_card_with_another_revision(self):
        with tempfile.TemporaryDirectory() as d:
            for rel in (SETTINGS, CARD):
                os.makedirs(os.path.join(d, os.path.dirname(rel)), exist_ok=True)
                shutil.copy(os.path.join(ENTRY, rel), os.path.join(d, rel))
            model, _ = judge(d)
            path = os.path.join(d, CARD)
            with open(path) as f:
                card = json.load(f)
            card["models"][model]["revision"] = "0" * 40
            with open(path, "w") as f:
                json.dump(card, f)
            self.assertEqual(len(scan(d)), 1)


if __name__ == "__main__":
    unittest.main()
