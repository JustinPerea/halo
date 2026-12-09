"""space/publish_space.py: the stager on a fixture export and fixture page files, with no network."""
import base64
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPACE = os.path.join(ENTRY, "space")
sys.path.insert(0, SPACE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import publish_space as ps  # noqa: E402
from test_space_vendor import MEMBERS, synthetic_tarball  # noqa: E402

PAGE_SCRIPT = b'<script type="module" src="./app.js"></script>'
FIXTURE_PAGE = {
    "index.html": b"<!doctype html><meta charset=utf-8><link rel=stylesheet href=./style.css>" + PAGE_SCRIPT,
    "style.css": b"body{margin:0}",
    "app.js": b"import './loader.js';",
    "loader.js": b"export const loadData = () => 0;",
}


def fixture_export(tmp, with_train=True, name="export"):
    """A 3-point export folder with every schema file and a correct schema.json."""
    folder = os.path.join(tmp, name)
    os.makedirs(folder)
    files = {"positions.f32": bytes(range(36)), "attr_set.u8": b"\x00\x01\x03",
             "ids.json": b'{"items":["a"],"subset":["a"]}',
             "text_eval.json": b'{"lines":["x"]}', "text_checkpoints.json": b'{"lines":["y"]}'}
    if with_train:
        files["text_train.json"] = b'{"lines":["z"]}'
    schema = {"N": 3, "files": {n: {"dtype": "x", "shape": None, "bytes": len(b),
                                    "sha256": hashlib.sha256(b).hexdigest()} for n, b in files.items()}}
    for n, b in files.items():
        with open(os.path.join(folder, n), "wb") as f:
            f.write(b)
    with open(os.path.join(folder, "schema.json"), "w") as f:
        json.dump(schema, f)
    return folder, files


def parse_frontmatter(text):
    lines = text.split("\n")
    assert lines[0] == "---"
    end = lines.index("---", 1)
    out = {}
    for ln in lines[1:end]:
        key, _, value = ln.partition(":")
        out[key.strip()] = value.strip().strip('"')
    return out


class StageCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = self.tmp.name
        self.cache, self.pin, self.contents = synthetic_tarball(self.t)
        self.source = os.path.join(self.t, "source")
        os.makedirs(self.source)
        for n, b in FIXTURE_PAGE.items():
            with open(os.path.join(self.source, n), "wb") as f:
                f.write(b)
        with open(os.path.join(self.source, "publish_space.py"), "w") as f:
            f.write("# not a page file")
        self.names = os.path.join(self.t, "names.txt")
        with open(self.names, "w") as f:
            f.write("zzforbiddenzz\n")
        self.export, self.export_files = fixture_export(self.t)
        self.out = os.path.join(self.t, "stage")

    def run_stage(self, *extra, export=None):
        err = io.StringIO()
        argv = ["stage", "--out", self.out, "--export", export or self.export, "--source", self.source,
                "--vendor-pin", self.pin, "--vendor-cache", self.cache, "--names", self.names, *extra]
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = ps.main(argv)
        return code, err.getvalue()

    def listing(self):
        found = []
        for root, _, files in os.walk(self.out):
            found += [os.path.relpath(os.path.join(root, f), self.out) for f in files]
        return sorted(found)

    def read(self, rel):
        with open(os.path.join(self.out, rel), "rb") as f:
            return f.read()


class StageTests(StageCase):
    def test_stage_holds_the_page_vendor_data_readme_and_manifest_and_nothing_else(self):
        code, err = self.run_stage()
        self.assertEqual(code, 0, err)
        want = ["README.md", "app.js", "index.html", "loader.js", "space-build.json", "style.css",
                "vendor/three/LICENSE", "vendor/three/three.core.js", "vendor/three/three.tsl.js",
                "vendor/three/three.webgpu.js", "data/schema.json"] + [f"data/{n}" for n in self.export_files]
        self.assertEqual(self.listing(), sorted(want))
        for n, b in self.export_files.items():
            self.assertEqual(self.read(f"data/{n}"), b)
        manifest = json.loads(self.read("space-build.json"))
        self.assertEqual((manifest["repo"], manifest["build"]), (ps.REPO, "default"))
        self.assertEqual(manifest["files"]["index.html"]["sha256"], hashlib.sha256(self.read("index.html")).hexdigest())
        self.assertNotIn("space-build.json", manifest["files"])

    def test_an_export_file_that_differs_from_its_schema_is_refused_by_name(self):
        with open(os.path.join(self.export, "positions.f32"), "ab") as f:
            f.write(b"\x00")
        code, err = self.run_stage()
        self.assertNotEqual(code, 0)
        self.assertIn("positions.f32", err)

    def test_readme_frontmatter(self):
        self.run_stage()
        meta = parse_frontmatter(self.read("README.md").decode())
        self.assertEqual((meta["sdk"], meta["app_file"], meta["license"], meta["header"]),
                         ("static", "index.html", "apache-2.0", "mini"))

    def test_a_forbidden_name_in_a_staged_file_stops_the_stage(self):
        with open(os.path.join(self.source, "app.js"), "wb") as f:
            f.write(b"// ZzForbiddenZz")
        code, err = self.run_stage()
        self.assertNotEqual(code, 0)
        self.assertIn("app.js", err)

    def test_a_token_shaped_string_stops_the_stage(self):
        for blob in (b"const t = 'hf_" + b"a" * 24 + b"';", b"fetch(u,{headers:{a:'Bearer x'}})"):
            with open(os.path.join(self.source, "app.js"), "wb") as f:
                f.write(blob)
            code, err = self.run_stage()
            self.assertNotEqual(code, 0)
            self.assertIn("token", err)

    def test_inline_data_writes_data_js_that_decodes_to_the_export_and_no_data_folder(self):
        code, err = self.run_stage("--inline-data")
        self.assertEqual(code, 0, err)
        self.assertFalse(os.path.exists(os.path.join(self.out, "data")))
        text = self.read("data.js").decode()
        prefix = "globalThis.__spaceData = "
        self.assertTrue(text.startswith(prefix))
        payload = json.loads(text[len(prefix):].rstrip().rstrip(";"))
        for n, b in self.export_files.items():
            item = payload[n]
            got = item["data"].encode() if item["enc"] == "text" else base64.b64decode(item["data"])
            self.assertEqual(got, b)
        self.assertIn("schema.json", payload)
        index = self.read("index.html").decode()
        self.assertLess(index.index("./data.js"), index.index("./app.js"))
        self.assertEqual(json.loads(self.read("space-build.json"))["build"], "inline")

    def test_no_train_text_stages_the_build_without_it_and_refuses_one_that_has_it(self):
        notrain, _ = fixture_export(self.t, with_train=False, name="export-notrain")
        code, err = self.run_stage("--no-train-text", export=notrain)
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(self.read("space-build.json"))["build"], "notrain")
        self.assertNotIn("data/text_train.json", self.listing())
        code, err = self.run_stage("--no-train-text")
        self.assertNotEqual(code, 0)
        self.assertIn("text_train.json", err)

    def test_export_root_picks_the_folder_by_build(self):
        root = os.path.join(self.t, "root")
        os.makedirs(root)
        os.rename(self.export, os.path.join(root, "export"))
        err = io.StringIO()
        argv = ["stage", "--out", self.out, "--export-root", root, "--source", self.source,
                "--vendor-pin", self.pin, "--vendor-cache", self.cache, "--names", self.names]
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ps.main(argv), 0, err.getvalue())

    def test_a_stage_never_clears_a_folder_that_is_not_a_stage(self):
        os.makedirs(self.out)
        with open(os.path.join(self.out, "keep.txt"), "w") as f:
            f.write("mine")
        code, _ = self.run_stage()
        self.assertNotEqual(code, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out, "keep.txt")))

    def test_a_second_stage_replaces_the_first(self):
        self.run_stage()
        self.assertEqual(self.run_stage("--inline-data")[0], 0)
        self.assertIn("data.js", self.listing())
        self.assertNotIn("data/positions.f32", self.listing())


if __name__ == "__main__":
    unittest.main()
