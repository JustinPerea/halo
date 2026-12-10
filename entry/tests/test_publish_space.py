"""space/publish_space.py: the stager on a fixture export and fixture page files, with no network."""
import base64
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import types
import unittest

import httpx

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPACE = os.path.join(ENTRY, "space")
sys.path.insert(0, SPACE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import local_paths  # noqa: E402
import publish_space as ps  # noqa: E402
from test_space_vendor import MEMBERS, synthetic_tarball  # noqa: E402
import fixture_numbers as fx  # noqa: E402

PAGE_DATA = ("palette.json", "encoding.json", "numbers.json")
# The fixture export's files the page reads, and the line texts it never shows.
PAGE_FILES = ("positions.f32", "attr_set.u8", "ids.json", "text_eval.json")
UNREAD_TEXT = ("text_checkpoints.json", "text_train.json")
PAGE_SCRIPT = b'<script type="module" src="./app.js"></script>'
FIXTURE_PAGE = {
    "index.html": b"<!doctype html><meta charset=utf-8><link rel=stylesheet href=./style.css>" + PAGE_SCRIPT,
    "style.css": b"body{margin:0}",
    "app.js": b"import './loader.js';",
    "loader.js": b"export const loadData = () => 0;",
}


def fixture_export(tmp, with_train=True, name="export"):
    """A 13-point export folder (three training rows, two base and tuned pairs, two checkpoint lines at each of three
    steps) with every schema file and a correct schema.json."""
    folder = os.path.join(tmp, name)
    os.makedirs(folder)
    points = [*fx.FIT, *fx.CHECKPOINT]
    positions = struct.pack(f"<{3 * len(points)}f", *[c for p in points for c in p])
    files = {"positions.f32": positions, "attr_set.u8": bytes([0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3]),
             "ids.json": fx.ids_json(),
             "text_eval.json": b'{"lines":["x"]}', "text_checkpoints.json": b'{"lines":["y"]}'}
    if with_train:
        files["text_train.json"] = b'{"lines":["z"]}'
    schema = {"N": 13, "counts": {"train": 3, "base": 2, "tuned": 2, "checkpoint": 6}, **fx.schema_extras(), "files": {n: {"dtype": "x", "shape": None, "bytes": len(b),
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
        with open(os.path.join(self.source, "palette.json"), "w") as f:
            f.write('{"name": "palette.json"}')
        shutil.copy(os.path.join(SPACE, "encoding.json"), os.path.join(self.source, "encoding.json"))
        with open(os.path.join(self.source, "publish_space.py"), "w") as f:
            f.write("# not a page file")
        self.names = os.path.join(self.t, "names.txt")
        with open(self.names, "w") as f:
            f.write("zzforbiddenzz\n")
        self.export, self.export_files = fixture_export(self.t)
        sources = os.path.join(self.t, "numbers-sources")
        self.opts = fx.write_third_party(sources, fx.write_findings(sources, fx.write_runs(sources)), self.pin)
        self.out = os.path.join(self.t, "stage")

    def run_stage(self, *extra, export=None):
        err = io.StringIO()
        argv = ["stage", "--out", self.out, "--export", export or self.export, "--source", self.source,
                "--vendor-pin", self.pin, "--vendor-cache", self.cache, "--names", self.names,
                *fx.stage_argv(self.opts), "--root", self.t, *extra]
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
                "vendor/three/BloomNode.js", "vendor/three/LICENSE", "vendor/three/three.core.js", "vendor/three/three.tsl.js",
                "vendor/three/three.webgpu.js", "writeup.html", "data/schema.json"] + [f"data/{n}" for n in (*PAGE_FILES, *PAGE_DATA)]
        self.assertEqual(self.listing(), sorted(want))
        for n in PAGE_FILES:
            self.assertEqual(self.read(f"data/{n}"), self.export_files[n])
        manifest = json.loads(self.read("space-build.json"))
        self.assertEqual((manifest["repo"], manifest["build"]), (ps.REPO, "default"))
        numbers = json.loads(self.read("data/numbers.json"))
        self.assertEqual(numbers["loss"]["steps"]["value"], [row["step"] for row in fx.LOSS])
        self.assertEqual(set(numbers["judge"]), {"tag", "note"})
        self.assertEqual(manifest["files"]["index.html"]["sha256"], hashlib.sha256(self.read("index.html")).hexdigest())
        self.assertNotIn("space-build.json", manifest["files"])

    def test_the_staged_schema_lists_only_the_files_the_page_reads_and_keeps_the_rest(self):
        code, err = self.run_stage()
        self.assertEqual(code, 0, err)
        staged = json.loads(self.read("data/schema.json"))
        with open(os.path.join(self.export, "schema.json"), encoding="utf-8") as f:
            source = json.load(f)
        self.assertTrue(set(UNREAD_TEXT) <= set(source["files"]))
        self.assertEqual(staged["files"], {n: source["files"][n] for n in PAGE_FILES})
        self.assertEqual({k: v for k, v in staged.items() if k != "files"}, {k: v for k, v in source.items() if k != "files"})

    def test_an_export_without_a_file_the_page_reads_is_refused_by_name(self):
        path = os.path.join(self.export, "schema.json")
        with open(path, encoding="utf-8") as f:
            schema = json.load(f)
        del schema["files"]["text_eval.json"]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(schema, f)
        code, err = self.run_stage()
        self.assertNotEqual(code, 0)
        self.assertIn("text_eval.json", err)

    def test_an_export_file_that_differs_from_its_schema_is_refused_by_name(self):
        with open(os.path.join(self.export, "positions.f32"), "ab") as f:
            f.write(b"\x00")
        code, err = self.run_stage()
        self.assertNotEqual(code, 0)
        self.assertIn("positions.f32", err)

    def test_a_source_without_the_encoding_file_is_refused(self):
        os.remove(os.path.join(self.source, "encoding.json"))
        code, err = self.run_stage()
        self.assertNotEqual(code, 0)
        self.assertIn("encoding.json", err)

    def test_the_stage_carries_numbers_built_from_the_run_files_and_refuses_when_one_is_missing(self):
        self.assertEqual(self.run_stage()[0], 0)
        numbers = json.loads(self.read("data/numbers.json"))
        self.assertEqual(numbers["dataset"]["rows"]["value"], 7)
        self.assertEqual(numbers["judge_clause"], fx.judge_status())
        os.remove(self.opts["hub"])
        code, err = self.run_stage()
        self.assertNotEqual(code, 0)
        self.assertIn("hub.json", err)

    def test_the_stage_renders_the_writeup_from_the_numbers_it_stages(self):
        code, err = self.run_stage()
        self.assertEqual(code, 0, err)
        numbers = json.loads(self.read("data/numbers.json"))
        readme, page = self.read("README.md").decode(), self.read("writeup.html").decode()
        for want in (numbers["jump"]["move"]["display"], numbers["collisions"]["total"]["display"],
                     numbers["overlap"]["eval_max"]["display"], "Team lead: @someone"):
            self.assertIn(want, readme)
            self.assertIn(want, page)
        low = json.loads(self.read("data/encoding.json"))["low_power"]
        self.assertIn(f"fewer than {low['fps_floor']} frames a second", readme)
        self.assertIn('href="./index.html"', page)

    def test_a_writeup_that_does_not_render_leaves_no_stage(self):
        with open(self.opts["description"], "w", encoding="utf-8") as f:
            f.write("# Submission\n")
        code, err = self.run_stage()
        self.assertNotEqual(code, 0)
        self.assertIn("the writeup was not rendered", err)
        self.assertFalse(os.path.exists(self.out))

    def test_readme_frontmatter(self):
        self.run_stage()
        meta = parse_frontmatter(self.read("README.md").decode())
        self.assertEqual((meta["sdk"], meta["app_file"], meta["license"], meta["header"]),
                         ("static", "index.html", "apache-2.0", "mini"))
        self.assertEqual([k for k, v in meta.items() if not v], [], "the Hub rejects an empty metadata value")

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
        for n in PAGE_FILES:
            item = payload[n]
            got = item["data"].encode() if item["enc"] == "text" else base64.b64decode(item["data"])
            self.assertEqual(got, self.export_files[n])
        for n in UNREAD_TEXT:
            self.assertNotIn(n, payload)
        self.assertIn("schema.json", payload)
        for n in PAGE_DATA:
            self.assertIn(n, payload)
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

    def test_the_stage_scan_refuses_every_fixed_prefix_and_the_home_path(self):
        folder = os.path.join(self.t, "scan")
        os.makedirs(folder, exist_ok=True)
        for marker in (*local_paths.FIXED_MARKERS, os.path.expanduser("~")):
            with open(os.path.join(folder, "n.json"), "wb") as f:
                f.write(('{"x": "%ssomeone/file"}' % marker).encode())
            self.assertEqual(ps.scan_stage(folder, []), ["n.json: a local path"], marker)

    def test_a_home_whose_parent_is_the_root_gives_no_separator_pattern(self):
        for home in ("/", "//", "\\", ""):
            markers = local_paths.local_path_markers(home)
            self.assertEqual(markers, local_paths.local_path_markers("/some/where")[:-1])
            self.assertTrue(all(m.strip("/\\") for m in markers))
        self.assertIsNone(local_paths.find_local_path(b"a/b/c and /usr/lib", "/"))

    def test_export_root_picks_the_folder_by_build(self):
        root = os.path.join(self.t, "root")
        os.makedirs(root)
        os.rename(self.export, os.path.join(root, "export"))
        err = io.StringIO()
        argv = ["stage", "--out", self.out, "--export-root", root, "--source", self.source,
                "--vendor-pin", self.pin, "--vendor-cache", self.cache, "--names", self.names, *fx.stage_argv(self.opts), "--root", self.t]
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


class StubSpaceApi:
    """The HfApi calls publish_space makes; a Space is a dict of file name to bytes."""

    FRESH = (".gitattributes", "README.md", "index.html", "style.css")

    def __init__(self, exists=False, private=True, files=None, stages=("RUNNING",)):
        self.exists, self.private = exists, private
        self.files = dict(files) if files is not None else {n: b"" for n in self.FRESH}
        self.stages = list(stages)
        self.calls = []
        self.flip_after_upload = False
        self.subdomain = "owner-feeling-lines-field"

    def space_info(self, repo_id, **kw):
        self.calls.append(("space_info", repo_id))
        if not self.exists:
            raise ps.RepositoryNotFoundError(
                "missing", response=httpx.Response(404, request=httpx.Request("GET", "https://hub.invalid/x")))
        return types.SimpleNamespace(private=self.private, subdomain=self.subdomain,
                                     siblings=[types.SimpleNamespace(rfilename=f) for f in sorted(self.files)])

    def create_repo(self, repo_id, **kw):
        self.calls.append(("create_repo", repo_id, kw))
        self.exists, self.files = True, {n: b"" for n in self.FRESH}
        return repo_id

    def upload_folder(self, **kw):
        self.calls.append(("upload_folder", kw))
        for pattern in kw.get("delete_patterns") or []:
            self.files.pop(pattern, None)
        folder = kw["folder_path"]
        for root, _, names in os.walk(folder):
            for n in names:
                with open(os.path.join(root, n), "rb") as f:
                    self.files[os.path.relpath(os.path.join(root, n), folder)] = f.read()
        if self.flip_after_upload:
            self.private = False
        return types.SimpleNamespace(oid="c" * 40)

    def get_space_runtime(self, repo_id):
        self.calls.append(("get_space_runtime", repo_id))
        return types.SimpleNamespace(stage=self.stages.pop(0) if len(self.stages) > 1 else self.stages[0])

    def hf_hub_download(self, repo_id, filename, repo_type=None):
        self.calls.append(("hf_hub_download", filename))
        path = os.path.join(tempfile.mkdtemp(dir=self.dir), os.path.basename(filename))
        with open(path, "wb") as f:
            f.write(self.files[filename])
        return path

    def names(self):
        return [c[0] for c in self.calls]


class PublishCase(StageCase):
    def setUp(self):
        super().setUp()
        self.assertEqual(self.run_stage()[0], 0)
        self.record = os.path.join(self.t, "hub.json")
        self.dir = os.path.join(self.t, "dl")
        os.makedirs(self.dir)

    def api(self, **kw):
        api = StubSpaceApi(**kw)
        api.dir = self.dir
        return api

    def publish(self, api, **kw):
        return ps.publish(self.out, self.record, api=api, sleep=lambda s: None, **kw)

    def stage_manifest(self):
        with open(os.path.join(self.out, "space-build.json")) as f:
            return json.load(f)


class PublishTests(PublishCase):
    def test_refuses_any_repo_id_but_the_constant(self):
        api = self.api(exists=True)
        for repo in ("JustinGoodMachines/feeling-lines", "someone/else"):
            with self.assertRaises(ps.PublishError):
                self.publish(api, repo=repo)
        self.assertEqual(api.calls, [])

    def test_first_publish_creates_a_private_static_space_records_the_fresh_files_and_uploads(self):
        api = self.api()
        entry = self.publish(api)
        create = [c for c in api.calls if c[0] == "create_repo"]
        self.assertEqual(len(create), 1)
        self.assertEqual(create[0][1], ps.REPO)
        self.assertEqual({k: create[0][2][k] for k in ("repo_type", "space_sdk", "private", "exist_ok")},
                         {"repo_type": "space", "space_sdk": "static", "private": True, "exist_ok": False})
        with open(self.record) as f:
            rec = json.load(f)
        self.assertEqual(sorted(rec["created"]["fresh_files"]), sorted(StubSpaceApi.FRESH))
        self.assertEqual(rec["repo"], ps.REPO)
        self.assertEqual(len(rec["uploads"]), 1)
        self.assertEqual((entry["private_before"], entry["private_after"], entry["runtime_stage"]), (True, True, "RUNNING"))
        self.assertIs(entry["hub_download_sha_match"], True)
        self.assertEqual(entry["commit"], "c" * 40)
        self.assertLess(api.names().index("create_repo"), api.names().index("upload_folder"))

    def test_a_fresh_space_holding_more_than_the_static_template_is_not_uploaded_to(self):
        api = self.api()
        original = api.create_repo

        def create_with_extra(repo_id, **kw):
            original(repo_id, **kw)
            api.files["surprise.bin"] = b""
        api.create_repo = create_with_extra
        with self.assertRaises(ps.PublishError):
            self.publish(api)
        self.assertNotIn("upload_folder", api.names())

    def test_a_later_publish_needs_the_manifest_for_this_repo(self):
        manifest = self.stage_manifest()
        api = self.api(exists=True, files={".gitattributes": b"", ps.MANIFEST: json.dumps(manifest).encode()})
        self.publish(api)
        self.assertIn("upload_folder", api.names())
        other = self.api(exists=True, files={".gitattributes": b"",
                                             ps.MANIFEST: json.dumps({**manifest, "repo": "x/y"}).encode()})
        with self.assertRaises(ps.PublishError):
            self.publish(other)
        self.assertNotIn("upload_folder", other.names())

    def test_an_existing_space_without_the_manifest_is_refused_unless_still_fresh_per_the_record(self):
        stranger = self.api(exists=True, files={".gitattributes": b"", "app.py": b"x"})
        with self.assertRaises(ps.PublishError):
            self.publish(stranger)
        self.assertNotIn("upload_folder", stranger.names())
        with open(self.record, "w") as f:
            json.dump({"repo": ps.REPO, "created": {"fresh_files": list(StubSpaceApi.FRESH)}, "uploads": []}, f)
        resumed = self.api(exists=True)
        self.publish(resumed)
        self.assertIn("upload_folder", resumed.names())

    def test_a_space_that_is_not_private_gets_no_write(self):
        api = self.api(exists=True, private=False)
        with self.assertRaises(ps.PublishError):
            self.publish(api)
        self.assertEqual([n for n in api.names() if n in ("upload_folder", "create_repo")], [])

    def test_a_space_that_turns_public_after_the_upload_stops_the_run(self):
        api = self.api()
        api.flip_after_upload = True
        with self.assertRaises(ps.PublishError):
            self.publish(api)
        self.assertNotIn("get_space_runtime", api.names())

    def test_remote_files_missing_from_the_stage_are_deleted_except_gitattributes(self):
        manifest = self.stage_manifest()
        files = {".gitattributes": b"", "old.js": b"x", "data/old.bin": b"x", ps.MANIFEST: json.dumps(manifest).encode()}
        api = self.api(exists=True, files=files)
        self.publish(api)
        upload = [c for c in api.calls if c[0] == "upload_folder"][0][1]
        self.assertEqual(sorted(upload["delete_patterns"]), ["data/old.bin", "old.js"])
        self.assertIn(".gitattributes", api.files)

    def test_runtime_polling_stops_on_running_and_fails_on_an_error_stage(self):
        api = self.api(stages=("BUILDING", "RUNNING"))
        self.assertEqual(self.publish(api)["runtime_stage"], "RUNNING")
        for bad in ("CONFIG_ERROR", "BUILD_ERROR", "RUNTIME_ERROR", "NO_APP_FILE"):
            with self.assertRaises(ps.PublishError) as cm:
                self.publish(self.api(stages=(bad,)))
            self.assertIn(bad, str(cm.exception))

    def test_the_stage_is_checked_against_its_manifest_before_any_call(self):
        with open(os.path.join(self.out, "style.css"), "ab") as f:
            f.write(b" ")
        api = self.api()
        with self.assertRaises(ps.PublishError):
            self.publish(api)
        self.assertEqual(api.calls, [])

    def test_no_visibility_or_settings_call_in_the_source(self):
        with open(os.path.join(SPACE, "publish_space.py"), encoding="utf-8") as f:
            source = f.read()
        for word in ("update_repo_visibility", "update_repo_settings", "private=False", "make_public"):
            self.assertNotIn(word, source)


class ReadbackTests(PublishCase):
    TOKEN = "hf_" + "t" * 30

    INJECTION = b'<script>window.huggingface={variables:{"SPACE_CREATOR_USER_ID":"x"}};</script>'

    def transport(self, index="staged", binary="staged", index_status=200, binary_status=200, inject=False):
        manifest = self.stage_manifest()["files"]
        bodies = {}
        for rel, mode in (("index.html", index), ("data/positions.f32", binary)):
            bodies["/" + rel] = (self.read(rel) if mode == "staged" else b"<html>login</html>")
        if inject:
            bodies["/index.html"] = bodies["/index.html"].replace(b"<!doctype html>", b"<!doctype html>" + self.INJECTION, 1)
        statuses = {"/index.html": index_status, "/data/positions.f32": binary_status}
        seen = []

        def handler(request):
            seen.append(request)
            headers = {"location": "https://cdn.invalid/xet/abc?sig=1"} if statuses[request.url.path] == 302 else {}
            return httpx.Response(statuses[request.url.path], content=bodies[request.url.path], headers=headers)
        return httpx.MockTransport(handler), seen, manifest

    def readback(self, **kw):
        api = self.api()
        self.publish(api)
        transport, seen, _ = self.transport(**kw)
        client = httpx.Client(transport=transport, follow_redirects=False)
        return ps.readback(self.out, self.record, api=api, client=client, token=self.TOKEN), seen

    def test_outcome_table(self):
        self.assertEqual(self.readback()[0]["outcome"], "fetch")

    def test_index_served_but_binary_refused_or_different_is_inline(self):
        self.assertEqual(self.readback(binary_status=403)[0]["outcome"], "inline")

    def test_the_hosts_injected_script_is_ignored_when_comparing_the_index(self):
        result, _ = self.readback(inject=True)
        self.assertEqual(result["outcome"], "fetch")
        self.assertIs(result["index_host_injection"], True)

    def test_a_cross_origin_redirect_for_the_binary_counts_as_not_served_and_names_the_host(self):
        result, seen = self.readback(binary_status=302)
        self.assertEqual(result["outcome"], "inline")
        self.assertEqual(result["binary_redirect_host"], "cdn.invalid")
        self.assertEqual({r.url.host for r in seen}, {"owner-feeling-lines-field.static.hf.space"})

    def test_binary_with_other_bytes_is_inline(self):
        self.assertEqual(self.readback(binary="other")[0]["outcome"], "inline")

    def test_index_refused_or_wrapped_is_inconclusive(self):
        self.assertEqual(self.readback(index_status=401)[0]["outcome"], "inconclusive")

    def test_index_with_other_bytes_is_inconclusive(self):
        self.assertEqual(self.readback(index="other")[0]["outcome"], "inconclusive")

    def test_the_decision_table_directly(self):
        self.assertEqual(ps.decide(200, True, 200, True), "fetch")
        self.assertEqual(ps.decide(200, True, 404, False), "inline")
        self.assertEqual(ps.decide(200, False, 200, True), "inconclusive")
        self.assertEqual(ps.decide(302, False, 302, False), "inconclusive")

    def test_readback_uses_the_api_subdomain_and_lands_in_the_record(self):
        result, seen = self.readback()
        self.assertEqual(result["host"], "https://owner-feeling-lines-field.static.hf.space")
        self.assertEqual({r.url.host for r in seen}, {"owner-feeling-lines-field.static.hf.space"})
        with open(self.record) as f:
            rec = json.load(f)
        self.assertEqual(rec["uploads"][-1]["readback"]["outcome"], "fetch")

    def test_the_token_is_sent_as_a_bearer_header_and_appears_nowhere_else(self):
        _, seen = self.readback()
        self.assertTrue(all(r.headers["authorization"] == f"Bearer {self.TOKEN}" for r in seen))
        with open(self.record) as f:
            self.assertNotIn(self.TOKEN, f.read())

    def test_main_output_never_holds_the_token(self):
        api = self.api()
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ps.main(["publish", "--stage", self.out, "--record", self.record], api=api)
        self.assertEqual(code, 0, err.getvalue())
        self.assertNotIn(self.TOKEN, out.getvalue() + err.getvalue())

    def test_inline_build_reads_data_js_in_place_of_the_binary(self):
        self.assertEqual(self.run_stage("--inline-data")[0], 0)
        api = self.api()
        self.publish(api)
        manifest = self.stage_manifest()["files"]
        bodies = {"/index.html": self.read("index.html"), "/data.js": self.read("data.js")}
        client = httpx.Client(transport=httpx.MockTransport(
            lambda r: httpx.Response(200, content=bodies[r.url.path])), follow_redirects=False)
        self.assertEqual(ps.readback(self.out, self.record, api=api, client=client, token=self.TOKEN)["outcome"], "fetch")
        self.assertIn("data.js", manifest)


class PageFilesTests(unittest.TestCase):
    """The committed page: CSP, no inline script, relative script sources."""

    def setUp(self):
        with open(os.path.join(SPACE, "index.html"), encoding="utf-8") as f:
            self.html = f.read()

    def test_csp_meta_is_self_only(self):
        self.assertIn("Content-Security-Policy", self.html)
        self.assertIn("default-src 'self'", self.html)
        self.assertIn("script-src 'self'", self.html)

    def test_one_hashed_import_map_and_every_other_script_is_an_empty_relative_src(self):
        maps = []
        for m in re.finditer(r"<script\b([^>]*)>(.*?)</script>", self.html, re.S):
            if 'type="importmap"' in m.group(1):
                maps.append(m.group(2))
                continue
            self.assertEqual(m.group(2).strip(), "", "inline script body")
            src = re.search(r'src="([^"]+)"', m.group(1))
            self.assertIsNotNone(src)
            self.assertTrue(src.group(1).startswith("./"), src.group(1))
            self.assertNotIn("://", src.group(1))
        self.assertEqual(len(maps), 1)
        self.assertEqual(json.loads(maps[0]), {"imports": {"three/webgpu": "./vendor/three/three.webgpu.js",
                                                           "three/tsl": "./vendor/three/three.tsl.js"}})
        csp = re.search(r'Content-Security-Policy" content="([^"]+)"', self.html).group(1)
        script_src = [p for p in csp.split(";") if p.strip().startswith("script-src")][0].split()[1:]
        digest = "'sha256-" + base64.b64encode(hashlib.sha256(maps[0].encode()).digest()).decode() + "'"
        self.assertEqual(sorted(script_src), sorted(["'self'", digest]))

    def test_inline_build_loads_data_js_before_app_js(self):
        with tempfile.TemporaryDirectory() as t:
            cache, pin, _ = synthetic_tarball(t)
            export, _ = fixture_export(t)
            names = os.path.join(t, "n.txt")
            with open(names, "w") as f:
                f.write("zzforbiddenzz\n")
            out, src = os.path.join(t, "stage"), os.path.join(t, "numbers-sources")
            with contextlib.redirect_stdout(io.StringIO()):
                code = ps.main(["stage", "--out", out, "--export", export, "--vendor-pin", pin,
                                "--vendor-cache", cache, "--names", names, "--inline-data",
                                *fx.stage_argv(fx.write_third_party(src, fx.write_findings(src, fx.write_runs(src)), pin)),
                                "--root", t])
            self.assertEqual(code, 0)
            with open(os.path.join(out, "index.html"), encoding="utf-8") as f:
                staged = f.read()
            self.assertLess(staged.index('src="./data.js"'), staged.index('src="./app.js"'))


if __name__ == "__main__":
    unittest.main()
