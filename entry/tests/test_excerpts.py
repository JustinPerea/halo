"""submission/excerpts.py: byte-for-byte copies, rewritten run-root paths, the size limit and the settings list.
Every path is built in a temporary folder."""
import json
import os
import sys
import tempfile
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)
from submission import excerpts, fill  # noqa: E402


class Excerpts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name
        self.root = os.path.join(self.d, "somewhere", "runs")  # a synthetic run root, with a space-free name
        self.vol = os.path.join(self.d, "volume", "runs")

    def write(self, name, data: bytes):
        path = os.path.join(self.d, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def read(self, path):
        with open(path, "rb") as f:
            return f.read()

    def test_a_file_without_a_local_path_is_copied_byte_for_byte(self):
        data = b'{"a":  1,\n "b": "x/y"}\r\n\xff'
        src = self.write("in/a.json", data)
        dest = os.path.join(self.d, "out", "a.json")
        self.assertFalse(excerpts.copy_excerpt(src, dest, [self.root]))
        self.assertEqual(self.read(dest), data)

    def test_only_path_values_under_a_run_root_are_rewritten(self):
        data = (f'{{"lora": "{self.root}/train-1/checkpoints/ck", "n": 1,\n "vol": "{self.vol}/x", '
                f'"other": "{self.root}x/keep", "text": "see {self.d}/elsewhere"}}\n').encode()
        src = self.write("in/b.json", data)
        dest = os.path.join(self.d, "out", "b.json")
        self.assertTrue(excerpts.copy_excerpt(src, dest, [self.root, self.vol]))
        want = (f'{{"lora": "runs/train-1/checkpoints/ck", "n": 1,\n "vol": "runs/x", '
                f'"other": "{self.root}x/keep", "text": "see {self.d}/elsewhere"}}\n').encode()
        self.assertEqual(self.read(dest), want)
        self.assertEqual(json.loads(self.read(dest))["lora"], "runs/train-1/checkpoints/ck")

    def test_a_root_inside_a_longer_path_is_left_alone(self):
        data = f"x{self.root}/a and /pre{self.root}/b".encode()
        src = self.write("in/c.txt", data)
        dest = os.path.join(self.d, "out", "c.txt")
        self.assertFalse(excerpts.copy_excerpt(src, dest, [self.root]))
        self.assertEqual(self.read(dest), data)

    def test_a_file_over_ten_megabytes_is_refused(self):
        src = self.write("in/big.bin", b"x" * (excerpts.LIMIT + 1))
        with self.assertRaises(excerpts.ExcerptError):
            excerpts.copy_excerpt(src, os.path.join(self.d, "out", "big.bin"), [])
        self.assertFalse(os.path.exists(os.path.join(self.d, "out", "big.bin")))

    def test_the_summary_keeps_the_commands_and_substitutions_and_no_logs(self):
        row = {"step": "run_command", "command": "c", "run_command": "r", "seconds": 5, "exit": 0, "git_status": "",
               "substitutions": [{"literal": "l", "replacement": "p", "why": "w", "sha256": "s"}],
               "outputs": [{"path": "o"}], "collected": {"k": 1}}
        text = excerpts.rehearsal_summary([{"head": "h", "rows": [row], "logs": {"run_command": "secret log"}}])
        got = json.loads(text)
        self.assertEqual(got["phases"][0]["steps"][0]["substitutions"][0]["why"], "w")
        self.assertNotIn("outputs", got["phases"][0]["steps"][0])
        self.assertNotIn("secret log", text)

    def test_main_copies_the_listed_artifacts_and_writes_the_summary(self):
        cache = os.path.join(self.d, "cache")
        self.write("cache/runs/eval-1/s/score.json", f'{{"lora": "{self.vol}/t"}}'.encode())
        self.write("cache/reports/r.txt", b"report\n")
        results = self.write("res.json", json.dumps({"head": "h", "rows": []}).encode())
        settings = self.write("settings.json", json.dumps({"artifacts": [
            "competition/runs/eval-1/s/score.json", "competition/runs/reports/r.txt",
            "competition/runs/rehearsal-summary.json"]}).encode())
        out = os.path.join(self.d, "out")
        rc = excerpts.main(["--out", out, "--cache", cache, "--run-root", self.vol, "--rehearsal", results,
                            "--settings", settings])
        self.assertEqual(rc, 0)
        self.assertEqual(self.read(os.path.join(out, "eval-1", "s", "score.json")), b'{"lora": "runs/t"}')
        self.assertEqual(self.read(os.path.join(out, "reports", "r.txt")), b"report\n")
        self.assertEqual(json.loads(self.read(os.path.join(out, "rehearsal-summary.json")))["phases"][0]["head"], "h")

    def test_an_artifact_outside_the_runs_folder_is_refused(self):
        settings = self.write("settings.json", json.dumps({"artifacts": ["elsewhere/a.json"]}).encode())
        with self.assertRaises(excerpts.ExcerptError):
            excerpts.main(["--out", self.d, "--cache", self.d, "--rehearsal", settings, "--settings", settings])

    def test_the_shipped_settings_list_files_the_script_can_place(self):
        artifacts = fill.read_json(fill.SETTINGS_PATH)["artifacts"]
        if artifacts is None:
            self.skipTest("no artifacts listed yet")
        self.assertEqual(len(artifacts), len(set(artifacts)))
        kept = [a for a in artifacts if not a.startswith(excerpts.PREFIX)]
        self.assertTrue(all(a.startswith(excerpts.FOLDER) for a in kept))
        repo = os.path.dirname(ENTRY)
        self.assertEqual([a for a in kept if not os.path.isfile(os.path.join(repo, a))], [])
        self.assertIn(excerpts.PREFIX + excerpts.SUMMARY, artifacts)

    def test_a_file_written_in_place_is_kept_and_a_missing_one_refused(self):
        results = self.write("res.json", json.dumps({"head": "h", "rows": []}).encode())
        log = self.write("competition/decision-log.md", b"# log\n")
        out = os.path.join(self.d, "competition", "runs")
        settings = self.write("settings.json", json.dumps({"artifacts": [
            "competition/decision-log.md", "competition/runs/rehearsal-summary.json"]}).encode())
        rc = excerpts.main(["--out", out, "--cache", self.d, "--rehearsal", results, "--settings", settings])
        self.assertEqual(rc, 0)
        self.assertEqual(self.read(log), b"# log\n")
        self.assertEqual(os.listdir(out), ["rehearsal-summary.json"])
        missing = self.write("missing.json", json.dumps({"artifacts": ["competition/spend-ledger.md"]}).encode())
        with self.assertRaises(excerpts.ExcerptError):
            excerpts.main(["--out", out, "--cache", self.d, "--rehearsal", results, "--settings", missing])


if __name__ == "__main__":
    unittest.main()
