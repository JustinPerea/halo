"""Docs and scripts in the entry folder cite paths that are right both in the working repository, where the folder
is halo/entry, and in the competition fork, where it is entry: relative to the entry folder, never through the
working repository's prefix or into its folders the fork does not have."""
import os
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Folders of the working repository that the fork does not have.
PREFIXES = ["halo" + "/entry/", "halo" + "/notes/", "notes" + "/guide-pages/"]
TEXT = (".md", ".py", ".sh", ".json", ".yaml", ".yml", ".txt", ".html", ".js", ".css")


class EntryPathTests(unittest.TestCase):
    def test_no_path_into_the_working_repository(self):
        hits = []
        for root, dirs, files in os.walk(ENTRY):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for name in files:
                if name.endswith(TEXT):
                    path = os.path.join(root, name)
                    for n, line in enumerate(open(path, encoding="utf-8", errors="replace"), 1):
                        if any(p in line for p in PREFIXES):
                            hits.append(f"{os.path.relpath(path, ENTRY)}:{n}")
        self.assertEqual(hits, [], "cite paths relative to the entry folder")


if __name__ == "__main__":
    unittest.main()
