"""space/go_public_gate.py on fixture tools, a fixture Space and canned checker output, with no network."""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPACE = os.path.join(ENTRY, "space")
sys.path.insert(0, SPACE)
import go_public_gate as gate  # noqa: E402
import publish_space as ps  # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "go_public")
COMMIT = "0123456789abcdef0123456789abcdef01234567"
PAYLOAD = {"schema.json": b'{"files": {}}', "text_eval.json": b'{"lines": ["near the shore"]}', "positions.f32": b"\x00\x01\x02"}


def canned(name):
    with open(os.path.join(FIX, "checker", name), encoding="utf-8") as f:
        return f.read()


class Harness:
    """A temp tree with tools, an entry root and a work path, plus an injected downloader and checker."""

    def __init__(self, test):
        self.tmp = tempfile.mkdtemp()
        test.addCleanup(shutil.rmtree, self.tmp)
        self.tools = os.path.join(self.tmp, "tools")
        shutil.copytree(os.path.join(FIX, "tools"), self.tools)
        self.root = os.path.join(self.tmp, "repo", "entry")
        os.makedirs(os.path.join(self.root, "space"))
        shutil.copy(os.path.join(FIX, "VENDOR.json"), os.path.join(self.root, "space", "VENDOR.json"))
        self.work = os.path.join(self.tmp, "work")
        self.downloads = []
        self.calls = []
        self.space_result = (0, canned("clean.out"), "")
        self.entry_result = (0, canned("clean.out").replace("4 suppressed", "0 suppressed"), "")
        self.extra_space_files = {}

    def download(self, repo, commit, dest):
        self.downloads.append((repo, commit))
        shutil.copytree(os.path.join(FIX, "space"), dest)
        for rel, blob in {"index.html": b"<p>x</p>", "app.js": b"1", "README.md": b"r",
                          "data.js": ps.inline_payload(PAYLOAD), **self.extra_space_files}.items():
            path = os.path.join(dest, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(blob)
        os.makedirs(os.path.join(dest, ".cache", "huggingface"))
        with open(os.path.join(dest, ".cache", "huggingface", "state"), "w") as f:
            f.write("ignored")

    def runner(self, argv):
        self.calls.append(argv)
        root = argv[argv.index("--root") + 1]
        return self.entry_result if root == os.path.abspath(self.root) else self.space_result

    def args(self, **over):
        values = {"space_commit": COMMIT, "repo": "owner/space", "tools": self.tools, "pins": None,
                  "work": self.work, "entry_root": self.root, "python": "python-fixture"}
        values.update(over)
        return type("Args", (), values)

    def run(self, **over):
        return gate.run_gate(self.args(**over), self.download, self.runner)


class PinTests(unittest.TestCase):
    def test_changed_tool_file_fails_naming_it_before_any_download(self):
        h = Harness(self)
        with open(os.path.join(h.tools, "seeds.json"), "a") as f:
            f.write(" ")
        with self.assertRaises(gate.GateError) as ctx:
            h.run()
        self.assertIn("seeds.json", str(ctx.exception))
        self.assertEqual(h.downloads, [])

    def test_missing_pin_entry_fails(self):
        h = Harness(self)
        path = os.path.join(h.tools, "pins.json")
        with open(path, encoding="utf-8") as f:
            pins = json.load(f)
        del pins["allow-vis.txt"]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(pins, f)
        with self.assertRaises(gate.GateError) as ctx:
            h.run()
        self.assertIn("allow-vis.txt", str(ctx.exception))
        self.assertEqual(h.downloads, [])

    def test_matching_pins_pass(self):
        h = Harness(self)
        self.assertIn("GO_PUBLIC_GATE_OK", h.run())


class CommitTests(unittest.TestCase):
    def test_short_or_malformed_commit_refused_before_anything(self):
        for bad in ("0123456", COMMIT[:39], COMMIT.upper(), COMMIT + "0", "main", ""):
            h = Harness(self)
            with self.assertRaises(gate.GateError):
                h.run(space_commit=bad)
            self.assertEqual(h.downloads, [])
            self.assertFalse(os.path.exists(h.work))

    def test_commit_reaches_the_downloader_and_the_output(self):
        h = Harness(self)
        out = h.run().splitlines()
        self.assertEqual(h.downloads, [("owner/space", COMMIT)])
        self.assertEqual(out[0], "space_commit=" + COMMIT)
        self.assertTrue(out[1].startswith("GO_PUBLIC_GATE_OK"))


class VendorTests(unittest.TestCase):
    def test_changed_vendored_file_fails_naming_it(self):
        h = Harness(self)
        h.extra_space_files = {"vendor/three/three.core.js": b"changed"}
        with self.assertRaises(gate.GateError) as ctx:
            h.run()
        self.assertIn("three.core.js", str(ctx.exception))

    def test_unlisted_file_under_vendor_fails_naming_it(self):
        h = Harness(self)
        h.extra_space_files = {"vendor/three/extra.js": b"x"}
        with self.assertRaises(gate.GateError) as ctx:
            h.run()
        self.assertIn("vendor/three/extra.js", str(ctx.exception))

    def test_listed_file_missing_fails(self):
        h = Harness(self)
        original = h.download

        def drop(repo, commit, dest):
            original(repo, commit, dest)
            os.remove(os.path.join(dest, "vendor", "three", "three.core.js"))
        with self.assertRaises(gate.GateError) as ctx:
            gate.run_gate(h.args(), drop, h.runner)
        self.assertIn("missing", str(ctx.exception))


class DecodeTests(unittest.TestCase):
    def test_every_payload_is_written_at_data_name_txt(self):
        h = Harness(self)
        h.run()
        scan = os.path.join(h.work, "scan")
        self.assertEqual(sorted(os.listdir(os.path.join(scan, "data"))),
                         ["positions.f32.txt", "schema.json.txt", "text_eval.json.txt"])
        with open(os.path.join(scan, "data", "text_eval.json.txt"), encoding="utf-8") as f:
            self.assertEqual(f.read(), PAYLOAD["text_eval.json"].decode())

    def test_space_code_is_copied_and_vendor_data_js_and_cache_are_not(self):
        h = Harness(self)
        h.run()
        scan = os.path.join(h.work, "scan")
        for rel in ("index.html", "app.js", "README.md"):
            self.assertTrue(os.path.isfile(os.path.join(scan, rel)), rel)
        for rel in ("vendor", "data.js", ".cache"):
            self.assertFalse(os.path.exists(os.path.join(scan, rel)), rel)

    def test_not_the_payload_form_fails(self):
        with self.assertRaises(gate.GateError):
            gate.decode_inline_payloads(b"alert(1);")

    def test_payload_name_with_a_path_fails(self):
        blob = b'globalThis.__spaceData = {"a/b.json":{"enc":"text","data":"x"}};\n'
        with self.assertRaises(gate.GateError):
            gate.decode_inline_payloads(blob)

    def test_unknown_encoding_raises_naming_the_payload(self):
        blob = b'globalThis.__spaceData = {"p.bin":{"enc":"hex","data":"00"}};\n'
        with self.assertRaisesRegex(gate.GateError, "p.bin"):
            gate.decode_inline_payloads(blob)

    def test_malformed_base64_raises(self):
        blob = b'globalThis.__spaceData = {"p.f32":{"enc":"base64","data":"@@not base64"}};\n'
        with self.assertRaisesRegex(gate.GateError, "p.f32"):
            gate.decode_inline_payloads(blob)

    def test_string_planted_in_base64_payload_reaches_the_scan_folder(self):
        planted = b"\x00\x01 planted-marker-string \xff\x00"
        out = gate.decode_inline_payloads(ps.inline_payload({"p.f32": planted}))
        self.assertIn("planted-marker-string", out["p.f32"])
        self.assertNotIn("\x00", out["p.f32"])
        h = Harness(self)
        h.extra_space_files = {"data.js": ps.inline_payload({**PAYLOAD, "extra.f32": planted})}
        h.run()
        with open(os.path.join(h.work, "scan", "data", "extra.f32.txt"), encoding="utf-8") as f:
            self.assertIn("planted-marker-string", f.read())


class VerdictTests(unittest.TestCase):
    def test_clean_pair_prints_the_counts(self):
        h = Harness(self)
        self.assertTrue(h.run().endswith("GO_PUBLIC_GATE_OK files=24 findings=0 suppressed=4"))

    def test_checker_gets_every_path_explicit_for_both_runs(self):
        h = Harness(self)
        h.run()
        self.assertEqual(len(h.calls), 2)
        for argv in h.calls:
            for flag in ("--root", "--repo", "--seeds", "--public", "--allow"):
                self.assertIn(flag, argv)
        self.assertEqual(h.calls[0][h.calls[0].index("--root") + 1], os.path.join(h.work, "scan"))
        self.assertEqual(h.calls[1][h.calls[1].index("--root") + 1], os.path.abspath(h.root))
        self.assertEqual(h.calls[1][h.calls[1].index("--repo") + 1], os.path.dirname(os.path.abspath(h.root)))

    def test_findings_on_the_space_fail(self):
        h = Harness(self)
        h.space_result = (1, canned("findings.out"), "")
        with self.assertRaises(gate.GateError) as ctx:
            h.run()
        self.assertIn("step 5", str(ctx.exception))
        self.assertEqual(len(h.calls), 1)

    def test_unused_allowlist_note_on_the_space_fails(self):
        h = Harness(self)
        h.space_result = (0, canned("clean.out"), canned("unused.err"))
        with self.assertRaises(gate.GateError) as ctx:
            h.run()
        self.assertIn("unused allowlist", str(ctx.exception))

    def test_unused_allowlist_note_on_entry_is_fine(self):
        h = Harness(self)
        h.entry_result = (0, canned("clean.out").replace("4 suppressed", "0 suppressed"), canned("unused.err"))
        self.assertIn("GO_PUBLIC_GATE_OK", h.run())

    def test_any_suppression_on_entry_fails(self):
        h = Harness(self)
        h.entry_result = (0, canned("suppressed.out"), "")
        with self.assertRaises(gate.GateError) as ctx:
            h.run()
        self.assertIn("step 6", str(ctx.exception))

    def test_findings_on_entry_fail(self):
        h = Harness(self)
        h.entry_result = (1, canned("findings.out"), "")
        with self.assertRaises(gate.GateError) as ctx:
            h.run()
        self.assertIn("step 6", str(ctx.exception))

    def test_checker_that_did_not_finish_fails(self):
        h = Harness(self)
        h.space_result = (2, "", "check_entry: scan folder not found")
        with self.assertRaises(gate.GateError) as ctx:
            h.run()
        self.assertIn("did not finish", str(ctx.exception))


class WorkFolderTests(unittest.TestCase):
    def test_nonempty_work_folder_refused_before_download(self):
        h = Harness(self)
        os.makedirs(h.work)
        with open(os.path.join(h.work, "old"), "w") as f:
            f.write("x")
        with self.assertRaises(gate.GateError):
            h.run()
        self.assertEqual(h.downloads, [])

    def test_empty_existing_work_folder_is_fine(self):
        h = Harness(self)
        os.makedirs(h.work)
        self.assertIn("GO_PUBLIC_GATE_OK", h.run())


class MainTests(unittest.TestCase):
    def test_exit_codes_and_streams(self):
        h = Harness(self)
        argv = ["--space-commit", COMMIT, "--tools", h.tools, "--work", h.work, "--entry-root", h.root]
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = gate.main(argv, h.download, h.runner)
        self.assertEqual(code, 0)
        self.assertIn("GO_PUBLIC_GATE_OK", out.getvalue())
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = gate.main(["--space-commit", "abc", "--work", h.work + "-2"], h.download, h.runner)
        self.assertEqual(code, 2)
        self.assertNotIn("GO_PUBLIC_GATE_OK", out.getvalue())
        self.assertIn("go_public_gate:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
