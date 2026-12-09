"""The three.js pin: VENDOR.json's shape, no three.js source tracked in git, and the stager's vendor step on a
small synthetic tarball (no network)."""
import base64
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPACE = os.path.join(ENTRY, "space")
sys.path.insert(0, SPACE)
import publish_space as ps  # noqa: E402

BLOOM = "package/examples/jsm/tsl/display/BloomNode.js"
MEMBERS = ("package/build/three.core.js", "package/build/three.tsl.js", "package/build/three.webgpu.js", BLOOM,
           "package/LICENSE")
RESEARCH_SHA256 = {
    "package/build/three.core.js": "613e370f76638fdef83926642bf256dc9615684922de1ce1f63a8583e5d78578",
    "package/build/three.tsl.js": "d8f3cdb8b85b799a5631bd9a8d77e185d88ce1eb1bb051f48b332728a5423e3f",
    "package/build/three.webgpu.js": "eafead3154ec06093f3108bddceab360f048a6fcebd7c085d5aae0ab5404bd25",
    BLOOM: "e7a39bf41581b5ada6463dfd2e571c6fff27648e459cc0d7fd13d64bbcf0f6ea",
}


def synthetic_tarball(tmp, contents=None):
    """(cache dir, pin path) holding a tiny tarball and the pin that matches it."""
    contents = contents or {m: f"// {m}\n".encode() for m in MEMBERS}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, blob in contents.items():
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))
        extra = tarfile.TarInfo("package/package.json")
        extra.size = 2
        tar.addfile(extra, io.BytesIO(b"{}"))
    data = buf.getvalue()
    cache = os.path.join(tmp, "cache")
    os.makedirs(cache, exist_ok=True)
    with open(os.path.join(cache, "three-0.0.1.tgz"), "wb") as f:
        f.write(data)
    pin = {"package": "three", "version": "0.0.1", "tarball_url": "file:///nonexistent/three-0.0.1.tgz",
           "integrity": "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode(),
           "files": {m: {"bytes": len(contents[m]), "sha256": hashlib.sha256(contents[m]).hexdigest()}
                     for m in MEMBERS}}
    pin_path = os.path.join(tmp, "pin.json")
    with open(pin_path, "w") as f:
        json.dump(pin, f)
    return cache, pin_path, contents


class PinTests(unittest.TestCase):
    def test_committed_pin_shape_and_the_researched_hashes(self):
        with open(os.path.join(SPACE, "VENDOR.json")) as f:
            pin = json.load(f)
        self.assertEqual((pin["package"], pin["version"]), ("three", "0.187.0"))
        self.assertTrue(pin["tarball_url"].startswith("https://registry.npmjs.org/three/"))
        self.assertTrue(pin["integrity"].startswith("sha512-"))
        self.assertEqual(sorted(pin["files"]), sorted(MEMBERS))
        for name, meta in pin["files"].items():
            self.assertGreater(meta["bytes"], 0)
            self.assertEqual(len(meta["sha256"]), 64)
        for name, sha in RESEARCH_SHA256.items():
            self.assertEqual(pin["files"][name]["sha256"], sha)
        self.assertEqual(pin["files"][BLOOM]["bytes"], 17230)

    def test_no_three_source_is_tracked_under_entry_space(self):
        listed = subprocess.run(["git", "ls-files", "--", "entry/space"], cwd=os.path.dirname(ENTRY),
                                capture_output=True, text=True, check=True).stdout.split()
        for rel in listed:
            self.assertNotIn("three.", os.path.basename(rel).replace("VENDOR", ""), rel)
            self.assertNotIn("/vendor/", rel)
            self.assertLess(os.path.getsize(os.path.join(os.path.dirname(ENTRY), rel)), 200_000, rel)


class VendorStepTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_files_come_out_byte_for_byte(self):
        cache, pin_path, contents = synthetic_tarball(self.tmp.name)
        got = ps.vendor_files(ps.read_json(pin_path), cache)
        self.assertEqual(got, {os.path.basename(m): contents[m] for m in MEMBERS})

    def test_a_tarball_with_another_sha512_is_refused(self):
        cache, pin_path, _ = synthetic_tarball(self.tmp.name)
        pin = ps.read_json(pin_path)
        pin["integrity"] = "sha512-" + base64.b64encode(hashlib.sha512(b"other").digest()).decode()
        with self.assertRaises(ps.PublishError):
            ps.vendor_files(pin, cache)

    def test_a_member_with_another_sha256_or_size_names_the_file(self):
        cache, pin_path, _ = synthetic_tarball(self.tmp.name)
        for field, value in (("sha256", "0" * 64), ("bytes", 7)):
            pin = ps.read_json(pin_path)
            pin["files"]["package/build/three.tsl.js"][field] = value
            with self.assertRaises(ps.PublishError) as cm:
                ps.vendor_files(pin, cache)
            self.assertIn("three.tsl.js", str(cm.exception))

    def test_a_bloom_member_with_another_sha256_is_refused_by_name(self):
        cache, pin_path, _ = synthetic_tarball(self.tmp.name)
        pin = ps.read_json(pin_path)
        pin["files"][BLOOM]["sha256"] = "2" * 64
        with self.assertRaises(ps.PublishError) as cm:
            ps.vendor_files(pin, cache)
        self.assertIn("BloomNode.js", str(cm.exception))

    def test_the_bloom_member_is_staged_beside_the_build_files(self):
        cache, pin_path, contents = synthetic_tarball(self.tmp.name)
        got = ps.vendor_files(ps.read_json(pin_path), cache)
        self.assertEqual(got["BloomNode.js"], contents[BLOOM])

    def test_a_refused_vendor_step_leaves_no_stage(self):
        cache, pin_path, _ = synthetic_tarball(self.tmp.name)
        pin = ps.read_json(pin_path)
        pin["files"]["package/LICENSE"]["sha256"] = "1" * 64
        with open(pin_path, "w") as f:
            json.dump(pin, f)
        out = os.path.join(self.tmp.name, "stage")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = ps.main(["stage", "--out", out, "--vendor-pin", pin_path, "--vendor-cache", cache])
        self.assertNotEqual(code, 0)
        self.assertIn("LICENSE", err.getvalue())
        self.assertFalse(os.path.exists(os.path.join(out, "vendor", "three")))


if __name__ == "__main__":
    unittest.main()
