"""cards/publish_adapter.py on a stub HfApi and a fixture checkpoint folder: private repo, exact upload set,
refusals, the PENDING gate, and no visibility call in the source."""
import json
import os
import sys
import tempfile
import types
import unittest

import httpx

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)
from cards import publish_adapter as pa  # noqa: E402

REPO = "someone/adapter-repo"
BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"


class StubApi:
    """The HfApi calls the module makes; a repo is a dict of file name to bytes."""

    def __init__(self, exists=False, private=True, files=(".gitattributes",)):
        self.exists, self.private, self.files = exists, private, {f: b"" for f in files}
        self.calls = []

    def model_info(self, repo_id, **kw):
        self.calls.append(("model_info", repo_id))
        if not self.exists:
            raise pa.RepositoryNotFoundError(
                "missing", response=httpx.Response(404, request=httpx.Request("GET", "https://hub.invalid/x")))
        return types.SimpleNamespace(private=self.private, sha="c" * 40,
                                     siblings=[types.SimpleNamespace(rfilename=f) for f in sorted(self.files)])

    def create_repo(self, repo_id, **kw):
        self.calls.append(("create_repo", repo_id, kw))
        self.exists, self.files = True, {".gitattributes": b""}
        return repo_id

    def create_commit(self, repo_id, operations, **kw):
        self.calls.append(("create_commit", repo_id, [o.path_in_repo for o in operations], kw))
        for o in operations:
            self.files[o.path_in_repo] = b"x"
        return types.SimpleNamespace(oid="d" * 40)

    def upload_file(self, **kw):
        self.calls.append(("upload_file", kw))
        self.files[kw["path_in_repo"]] = b"x"
        return types.SimpleNamespace(oid="e" * 40)

    def names(self):
        return [c[0] for c in self.calls]


def checkpoint(tmp, n=116, max_steps=116, base=BASE, name=None):
    d = os.path.join(tmp, name or f"checkpoint-{n}")
    os.makedirs(d)
    with open(os.path.join(d, "adapter_model.safetensors"), "wb") as f:
        f.write(b"fake tensors")
    with open(os.path.join(d, "adapter_config.json"), "w") as f:
        json.dump({"base_model_name_or_path": base}, f)
    with open(os.path.join(d, "trainer_state.json"), "w") as f:
        json.dump({"max_steps": max_steps, "global_step": n}, f)
    with open(os.path.join(d, "tokenizer.json"), "w") as f:
        f.write("{}")
    return d


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_creates_a_private_repo_once_and_uploads_exactly_three_files(self):
        api, d = StubApi(), checkpoint(self.tmp.name)
        out = pa.publish_adapter(REPO, d, api=api)
        creates = [c for c in api.calls if c[0] == "create_repo"]
        self.assertEqual(len(creates), 1)
        self.assertIs(creates[0][2]["private"], True)
        self.assertIs(creates[0][2]["exist_ok"], False)
        commits = [c for c in api.calls if c[0] == "create_commit"]
        self.assertEqual(len(commits), 1)
        self.assertEqual(sorted(commits[0][2]), ["LICENSE", "adapter_config.json", "adapter_model.safetensors"])
        self.assertIs(out["private"], True)
        self.assertEqual(out["checkpoint"], os.path.abspath(d))
        self.assertEqual(out["commit"], "d" * 40)
        self.assertEqual(sorted(out["files"]), [".gitattributes", "LICENSE", "adapter_config.json",
                                                "adapter_model.safetensors"])

    def test_license_is_the_apache_text(self):
        api, d = StubApi(), checkpoint(self.tmp.name)
        pa.publish_adapter(REPO, d, api=api)
        self.assertTrue(os.path.exists(pa.LICENSE_PATH))
        self.assertIn("Apache License", open(pa.LICENSE_PATH, encoding="utf-8").read(2000))

    def test_refuses_a_checkpoint_that_is_not_the_final_step(self):
        api, d = StubApi(), checkpoint(self.tmp.name, n=112, max_steps=116)
        with self.assertRaises(pa.PublishError):
            pa.publish_adapter(REPO, d, api=api)
        self.assertEqual(api.calls, [])

    def test_refuses_a_folder_name_that_does_not_carry_the_step(self):
        api, d = StubApi(), checkpoint(self.tmp.name, name="best")
        with self.assertRaises(pa.PublishError):
            pa.publish_adapter(REPO, d, api=api)
        self.assertEqual(api.calls, [])

    def test_refuses_another_base_model(self):
        api, d = StubApi(), checkpoint(self.tmp.name, base="other/model")
        with self.assertRaises(pa.PublishError):
            pa.publish_adapter(REPO, d, api=api)
        self.assertEqual(api.calls, [])

    def test_raises_when_the_repo_reports_public(self):
        class PublicAfter(StubApi):
            def model_info(self, repo_id, **kw):
                info = super().model_info(repo_id, **kw)
                info.private = False
                return info
        api, d = PublicAfter(), checkpoint(self.tmp.name)
        with self.assertRaises(pa.PublishError):
            pa.publish_adapter(REPO, d, api=api)

    def test_refuses_an_existing_public_repo_without_writing(self):
        api, d = StubApi(exists=True, private=False), checkpoint(self.tmp.name)
        with self.assertRaises(pa.PublishError):
            pa.publish_adapter(REPO, d, api=api)
        self.assertNotIn("create_commit", api.names())

    def test_refuses_an_existing_repo_that_holds_files(self):
        api, d = StubApi(exists=True, files=(".gitattributes", "adapter_model.safetensors")), checkpoint(self.tmp.name)
        with self.assertRaises(pa.PublishError):
            pa.publish_adapter(REPO, d, api=api)
        self.assertNotIn("create_commit", api.names())

    def test_takes_an_empty_private_repo_from_an_earlier_attempt(self):
        api, d = StubApi(exists=True), checkpoint(self.tmp.name)
        out = pa.publish_adapter(REPO, d, api=api)
        self.assertNotIn("create_repo", api.names())
        self.assertIs(out["private"], True)

    def test_the_record_is_written(self):
        api, d = StubApi(), checkpoint(self.tmp.name)
        rec = os.path.join(self.tmp.name, "hub.json")
        pa.main(["adapter", "--repo", REPO, "--checkpoint", d, "--record", rec], api=api)
        h = json.load(open(rec))
        self.assertEqual({"repo", "commit", "private", "files", "checkpoint"}, set(h))

    def test_source_has_no_visibility_call(self):
        src = open(pa.__file__, encoding="utf-8").read()
        code = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("#"))
        self.assertNotIn("update_repo_visibility", code)
        self.assertNotIn("private=False", code)
        self.assertIn("private=True", code)


class CardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def card(self, text):
        path = os.path.join(self.tmp.name, "README.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def test_uploads_only_the_readme(self):
        api = StubApi(exists=True, files=(".gitattributes", "LICENSE"))
        out = pa.publish_card(REPO, self.card("# Card\n\nAll filled.\n"), api=api)
        up = [c for c in api.calls if c[0] == "upload_file"]
        self.assertEqual(len(up), 1)
        self.assertEqual(up[0][1]["path_in_repo"], "README.md")
        self.assertEqual(out["card_commit"], "e" * 40)

    def test_refuses_pending_unless_the_section_is_allowed(self):
        api = StubApi(exists=True)
        path = self.card("# Card\n\n## Eval\n\nPENDING\n\n## Other\n\nPENDING\n")
        with self.assertRaises(pa.PublishError) as cm:
            pa.publish_card(REPO, path, api=api)
        self.assertIn("Eval", str(cm.exception))
        with self.assertRaises(pa.PublishError):
            pa.publish_card(REPO, path, allow_pending=["Eval"], api=api)
        self.assertNotIn("upload_file", api.names())
        pa.publish_card(REPO, path, allow_pending=["Eval", "Other"], api=api)
        self.assertIn("upload_file", api.names())

    def test_refuses_a_missing_or_public_repo(self):
        path = self.card("# Card\n")
        with self.assertRaises(pa.PublishError):
            pa.publish_card(REPO, path, api=StubApi(exists=False))
        api = StubApi(exists=True, private=False)
        with self.assertRaises(pa.PublishError):
            pa.publish_card(REPO, path, api=api)
        self.assertNotIn("upload_file", api.names())

    def test_card_mode_adds_card_commit_to_the_record(self):
        api = StubApi(exists=True)
        rec = os.path.join(self.tmp.name, "hub.json")
        with open(rec, "w") as f:
            json.dump({"repo": REPO, "commit": "d" * 40, "private": True, "files": [], "checkpoint": "/x"}, f)
        pa.main(["card", "--repo", REPO, "--card", self.card("# Card\n"), "--record", rec], api=api)
        h = json.load(open(rec))
        self.assertEqual(h["commit"], "d" * 40)
        self.assertEqual(h["card_commit"], "e" * 40)


if __name__ == "__main__":
    unittest.main()
