"""The local demo (entry/demo): scenes and notes from the generator, the API with a stand-in model, the page's
files and its colour pairs."""
import json
import os
import re
import sys
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)
sys.path.insert(0, os.path.join(ENTRY, "tests"))
from fixture_bank import make_bank  # noqa: E402
from demo import core, server  # noqa: E402
from feeling_notes.note import prompt_messages  # noqa: E402
from feeling_notes.scenes import noted  # noqa: E402

STATIC = os.path.join(ENTRY, "demo", "static")


class FakeBase:
    def __init__(self):
        self.calls = []

    def line(self, messages, sampling_seed, settings):
        self.calls.append((messages, sampling_seed, settings))
        return {"line": f"line {sampling_seed}", "raw": f'"line {sampling_seed}"'}


class CoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = core.Demo(make_bank("north", "heldout"))
        cls.char = cls.demo.characters()[0]["id"]
        cls.scenes = cls.demo.scenes_for(cls.char, n=3)

    def test_scenes_are_the_characters_own_in_explore(self):
        self.assertEqual(len(self.scenes), 3)
        lo, hi = 500000, 600000
        for s in self.scenes:
            self.assertTrue(lo <= s["seed"] < hi)
            self.assertEqual(self.demo.scene(self.char, s["seed"]).speaker["id"], self.char)

    def test_placeholder_without_model_sources(self):
        self.assertTrue(self.demo.placeholder)

    def test_rules_note_unchanged_when_strength_is_the_scenes(self):
        checked = 0
        for s in self.scenes:
            sc = self.demo.scene(self.char, s["seed"])
            for f, band, _ in noted(sc, self.demo.values):
                req = self.demo.request(self.char, sc.seed, f, band)
                self.assertEqual(req["messages"], prompt_messages(sc, self.demo.bank, self.demo.values))
                checked += 1
        self.assertGreater(checked, 1)

    def test_strength_changes_only_the_feeling_section(self):
        sc = self.demo.scene(self.char, self.scenes[0]["seed"])
        bank = self.demo.bank
        a = self.demo.request(self.char, sc.seed, "sadness", "strong")["messages"][1]["content"]
        b = self.demo.request(self.char, sc.seed, "sadness", "slight")["messages"][1]["content"]
        self.assertIn(f"{bank['band_words']['strong']} {bank['feel_phrases']['sadness']}", a)
        self.assertIn(f"{bank['band_words']['slight']} {bank['feel_phrases']['sadness']}", b)
        feel = bank["headings"]["feel"]
        strip = lambda t: [blk for blk in t.split("\n\n") if not blk.startswith(feel)]  # noqa: E731
        self.assertEqual(strip(a), strip(b))
        c = self.demo.request(self.char, sc.seed, "sadness", "none")["messages"][1]["content"]
        self.assertNotIn(bank["feel_phrases"]["sadness"], c)

    def test_rows_strongest_first_and_capped(self):
        sc = self.demo.scene(self.char, self.scenes[0]["seed"])
        rows = self.demo.rows_with(sc, "pride", "strong")
        order = ("none", "slight", "mild", "moderate", "strong")
        self.assertEqual([order.index(r[1]) for r in rows], sorted((order.index(r[1]) for r in rows), reverse=True))
        self.assertLessEqual(len(rows), self.demo.values["max_in_note"])
        self.assertEqual(rows[0][:2], ("pride", "strong"))

    def test_bad_input_refused(self):
        with self.assertRaises(KeyError):
            self.demo.request(self.char, self.scenes[0]["seed"], "boredom", "mild")
        with self.assertRaises(KeyError):
            self.demo.request(self.char, self.scenes[0]["seed"], "pride", "huge")
        other = [c["id"] for c in self.demo.characters() if c["id"] != self.char][0]
        with self.assertRaises(KeyError):
            self.demo.scene(other, self.scenes[0]["seed"])

    def test_request_seed_stable_and_distinct(self):
        a = core.request_seed("c", 1, "pride", "mild", 0)
        self.assertEqual(a, core.request_seed("c", 1, "pride", "mild", 0))
        self.assertNotEqual(a, core.request_seed("c", 1, "pride", "mild", 1))

    def test_base_pin_is_the_training_configs(self):
        model, rev = core.base_model_pin()
        self.assertEqual((model, rev), ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"))


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = FakeBase()
        demo = core.Demo(make_bank("north", "heldout"))
        app = server.App(demo, lambda: cls.base, "m", "r" * 40)
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(app))
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.char = demo.characters()[0]["id"]

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def get(self, path):
        with urllib.request.urlopen(self.url + path) as r:
            return r.status, r.read()

    def post(self, body):
        req = urllib.request.Request(self.url + "/api/line", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_meta_and_tuned_not_trained(self):
        meta = json.loads(self.get("/api/meta")[1])
        self.assertEqual(meta["tuned"], {"status": "not_trained"})
        self.assertTrue(meta["bank"]["placeholder"])
        self.assertEqual(meta["strengths"], ["none", "slight", "mild", "moderate", "strong"])
        self.assertEqual(meta["generation"]["temperature"], 0.7)

    def test_line_round_trip(self):
        scenes = json.loads(self.get(f"/api/scenes?character={self.char}")[1])
        body = {"character": self.char, "seed": scenes[0]["seed"], "feeling": "stress", "strength": "moderate",
                "draw": 2}
        code, out = self.post(body)
        self.assertEqual(code, 200)
        self.assertEqual(out["tuned"], {"status": "not_trained"})
        seed = core.request_seed(self.char, scenes[0]["seed"], "stress", "moderate", 2)
        self.assertEqual(out["base"]["line"], f"line {seed}")
        self.assertEqual(out["request"]["set"], "moderate")
        self.assertEqual(self.base.calls[-1][0][1]["content"], out["note"])

    def test_bad_request_is_400(self):
        code, out = self.post({"character": "nobody", "seed": 500000, "feeling": "stress", "strength": "mild"})
        self.assertEqual(code, 400)

    def test_static_files_and_no_escape(self):
        self.assertEqual(self.get("/")[0], 200)
        for name in ("app.js", "spring.js", "styles.css"):
            self.assertEqual(self.get("/" + name)[0], 200)
        with self.assertRaises(urllib.error.HTTPError):
            self.get("/../server.py")
        with self.assertRaises(urllib.error.HTTPError):
            self.get("/%2e%2e/server.py")


def luminance(hex_colour):
    rgb = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def ratio(a, b):
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


class PageTest(unittest.TestCase):
    def themes(self):
        css = open(os.path.join(STATIC, "styles.css")).read()
        blocks = re.findall(r":root\s*\{([^}]*)\}", css)
        return [dict(re.findall(r"--([\w-]+):\s*(#[0-9a-fA-F]{6})", b)) for b in blocks]

    def test_contrast_pairs(self):
        """access:contrast.text-aa (text 4.5:1) and access:contrast.nontext-aa (boundaries 3:1), both themes."""
        light, dark = self.themes()
        dark = {**light, **dark}
        for t in (light, dark):
            for fg in ("text", "muted"):
                for bg in ("bg", "surface", "selected"):
                    self.assertGreaterEqual(ratio(t[fg], t[bg]), 4.5, (fg, bg))
            self.assertGreaterEqual(ratio(t["accent"], t["surface"]), 4.5)  # quiet button label
            self.assertGreaterEqual(ratio(t["accent-text"], t["accent"]), 4.5)  # primary button label
            for bg in ("bg", "surface"):
                self.assertGreaterEqual(ratio(t["border"], t[bg]), 3.0, bg)  # option boundaries
                self.assertGreaterEqual(ratio(t["accent"], t[bg]), 3.0, bg)  # focus ring, slider

    def test_no_left_edge_accent_and_no_stock_easing(self):
        css = open(os.path.join(STATIC, "styles.css")).read()
        self.assertNotRegex(css, r"border-left\s*:")
        self.assertNotRegex(css, r"inset\s+\d+px\s+0\s")
        for name in ("styles.css", "app.js", "spring.js"):
            text = open(os.path.join(STATIC, name)).read()
            self.assertNotRegex(text, r"\b(?:ease-in-out|ease-in|ease-out|transition\s*:)")

    def test_files_the_page_loads_exist(self):
        html = open(os.path.join(STATIC, "index.html")).read()
        for ref in re.findall(r'(?:src|href)="([^"]+)"', html):
            self.assertTrue(os.path.isfile(os.path.join(STATIC, ref)), ref)


if __name__ == "__main__":
    unittest.main()
