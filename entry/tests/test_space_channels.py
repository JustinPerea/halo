"""space/palette.json and space/encoding.json: contrast, colour-vision simulation, and the mapping from data to the sparks."""
import itertools
import json
import math
import os
import re
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPACE = os.path.join(ENTRY, "space")
EXPORT_SCHEMA = os.path.expanduser("~/.cache/halo-vis/viz/export/schema.json")
FEELINGS = ["happiness", "sadness", "stress", "irritation", "guilt", "shame", "pride", "none"]
EXPORT_FILES = {"positions.f32", "attr_feeling.u8", "attr_judge.u8", "attr_set.u8", "attr_step.u8",
                "attr_strength.u8", "attr_model.u8", "attr_item.u16"}
OTHER_SOURCES = {"schema.json codes.steps", "numbers.json loss"}
MAPPINGS = ["particle", "frame", "clock", "motion", "velocity", "colour", "turbulence", "spin", "twist", "life", "decay"]
MIN_DELTA_E = 12.0
MIN_CONTRAST = 3.0
RENDERER_WORDS = re.compile(r"webgpu|webgl|three", re.I)
FORBIDDEN_NAMES = os.path.expanduser("~/.cache/halo-vis/forbidden-names.txt")
DECORATION_KEYS = {"count", "jitter", "swirl", "glow", "star"}
SPARKS_PER_PAIR = 8  # the approved count; decoration, not data

# Machado, Oliveira and Fernandes 2009, "A Physiologically-based Model for Simulation of Color Vision Deficiency",
# IEEE TVCG 15(6), severity 1.0. Applied to linear sRGB.
MACHADO = {
    "protanopia": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
    "deuteranopia": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
    "tritanopia": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]],
}


def load(name):
    with open(os.path.join(SPACE, name), encoding="utf-8") as f:
        return json.load(f)


def rgb(hexcode):
    h = hexcode.lstrip("#")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def luminance(color):
    r, g, b = (linear(c) for c in color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    la, lb = sorted((luminance(rgb(a)), luminance(rgb(b))), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def lab(lin):
    x = 0.4124564 * lin[0] + 0.3575761 * lin[1] + 0.1804375 * lin[2]
    y = 0.2126729 * lin[0] + 0.7151522 * lin[1] + 0.0721750 * lin[2]
    z = 0.0193339 * lin[0] + 0.1191920 * lin[1] + 0.9503041 * lin[2]

    def f(t):
        return t ** (1 / 3) if t > (6 / 29) ** 3 else t / (3 * (6 / 29) ** 2) + 4 / 29

    fx, fy, fz = f(x / 0.95047), f(y / 1.0), f(z / 1.08883)
    return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)]


def simulate(hexcode, kind):
    lin = [linear(c) for c in rgb(hexcode)]
    if kind is not None:
        m = MACHADO[kind]
        lin = [min(1.0, max(0.0, sum(m[r][c] * lin[c] for c in range(3)))) for r in range(3)]
    return lab(lin)


def closest(hexes, kind):
    best = None
    for (na, a), (nb, b) in itertools.combinations(hexes.items(), 2):
        d = math.dist(simulate(a, kind), simulate(b, kind))
        if best is None or d < best[0]:
            best = (d, na, nb)
    return best


class PaletteTests(unittest.TestCase):
    def setUp(self):
        self.palette = load("palette.json")
        self.hexes = {f["code"]: f["hex"] for f in self.palette["feelings"]}

    def test_palette_names_exactly_the_feeling_codes_in_order(self):
        self.assertEqual([f["code"] for f in self.palette["feelings"]], FEELINGS)
        if os.path.exists(EXPORT_SCHEMA):
            with open(EXPORT_SCHEMA) as f:
                self.assertEqual(json.load(f)["codes"]["feeling"], FEELINGS)

    def test_every_hue_reaches_3_to_1_against_the_field(self):
        for code, hexcode in self.hexes.items():
            self.assertGreaterEqual(contrast(hexcode, self.palette["field"]), MIN_CONTRAST, code)

    def test_text_colours_read_on_the_field_and_the_panel(self):
        self.assertGreaterEqual(contrast(self.palette["text"], self.palette["field"]), 7)
        self.assertGreaterEqual(contrast(self.palette["text_secondary"], self.palette["panel"]), 4.5)

    def test_the_field_is_not_black(self):
        self.assertNotEqual(self.palette["field"].upper(), "#000000")

    def test_colour_vision_minimum_distance_between_hues(self):
        report = []
        for kind in (None, "protanopia", "deuteranopia", "tritanopia"):
            d, a, b = closest(self.hexes, kind)
            report.append(f"{kind or 'no simulation'}: minimum delta E {d:.1f} ({a} and {b})")
            self.assertGreaterEqual(d, MIN_DELTA_E, report[-1])
        print("\n" + "\n".join(report))


class EncodingTests(unittest.TestCase):
    def setUp(self):
        self.enc = load("encoding.json")
        self.rules = {m["key"]: m["rule"] for m in self.enc["mappings"]}

    def test_the_mappings_are_the_approved_list_in_order_each_with_its_source_and_rule(self):
        self.assertEqual([m["key"] for m in self.enc["mappings"]], MAPPINGS)
        for m in self.enc["mappings"]:
            for key in ("key", "label", "from", "driven_by", "rule"):
                self.assertTrue(m.get(key), (m["key"], key))
            for source in m["from"]:
                self.assertIn(source, EXPORT_FILES | OTHER_SOURCES, m["key"])

    @unittest.skipUnless(os.path.exists(EXPORT_SCHEMA), "no export schema on this machine")
    def test_every_export_source_is_a_file_of_the_export(self):
        with open(EXPORT_SCHEMA) as f:
            files = json.load(f)["files"]
        for m in self.enc["mappings"]:
            for source in m["from"]:
                self.assertTrue(source in files or source in OTHER_SOURCES, source)

    def test_channel_names_are_unique_and_each_says_where_it_comes_from(self):
        names = [c["attribute"] for c in self.enc["channels"]]
        self.assertEqual(len(names), len(set(names)))
        for c in self.enc["channels"]:
            self.assertTrue(c.get("channel") and c.get("from"), c["attribute"])

    def test_rules_are_data(self):
        r = self.rules
        self.assertTrue(0 < r["velocity"]["to"][0] < r["velocity"]["to"][1])
        self.assertTrue(0 < r["turbulence"]["to"][0] < r["turbulence"]["to"][1])
        self.assertEqual(r["spin"]["input"], [-self.enc["scale"]["judge_max"], self.enc["scale"]["judge_max"]])
        self.assertGreater(r["spin"]["turns_per_second_at_4"], 0)
        self.assertTrue(all(s > 0 for s in r["life"]["seconds"]))
        if os.path.exists(EXPORT_SCHEMA):
            with open(EXPORT_SCHEMA) as f:
                self.assertEqual(len(r["life"]["seconds"]), len(json.load(f)["codes"]["strength"]))
        self.assertEqual(r["life"]["seconds"], sorted(r["life"]["seconds"]), "a stronger asked feeling lives longer")
        self.assertTrue(0 < r["decay"]["fade"][0] < r["decay"]["fade"][1])
        self.assertTrue(0 < r["decay"]["tail"][0] < r["decay"]["tail"][1])
        self.assertGreater(r["twist"]["to"], 0)
        self.assertTrue(0 < self.enc["frame"]["restitution"] <= 1)
        self.assertEqual([self.enc["frame"]["width"], self.enc["frame"]["height"]], [16, 9])

    def test_the_spark_count_is_the_approved_one_and_named_as_decoration(self):
        self.assertEqual(self.enc["sparks"]["per_pair"], SPARKS_PER_PAIR)
        self.assertIn("count", {d["key"] for d in self.enc["decoration"]})
        self.assertIn("how many sparks", self.enc["legend"]["decoration"])

    def test_visible_copy_names_no_renderer_or_library(self):
        for key, text in self.enc["legend"].items():
            self.assertIsNone(RENDERER_WORDS.search(text), key)
        for m in self.enc["mappings"]:
            self.assertIsNone(RENDERER_WORDS.search(m["driven_by"] + " " + m["label"]), m["key"])
        for key in ("line_off", "line_on", "turn_on", "turn_off"):
            self.assertTrue(self.enc["low_power"][key])
            self.assertIsNone(RENDERER_WORDS.search(self.enc["low_power"][key]), key)

    def test_decoration_is_named_with_what_it_shows(self):
        by = {d["key"]: d for d in self.enc["decoration"]}
        self.assertEqual(set(by), DECORATION_KEYS)
        self.assertEqual(len(by), len(self.enc["decoration"]))
        for key, entry in by.items():
            for field in ("label", "shows"):
                self.assertTrue(entry.get(field), (key, field))

    def test_decoration_text_has_no_digit_renderer_word_or_stack_term(self):
        texts = [self.enc["legend"]["decoration"]] + [d["shows"] + " " + d["label"] for d in self.enc["decoration"]]
        for text in texts:
            self.assertIsNone(re.search(r"[0-9]", text), text)
            self.assertIsNone(RENDERER_WORDS.search(text), text)
        self.assertIsInstance(self.enc["legend"]["decoration"], str)

    @unittest.skipUnless(os.path.exists(FORBIDDEN_NAMES), "no forbidden-names file on this machine")
    def test_the_encoding_holds_no_forbidden_name(self):
        with open(FORBIDDEN_NAMES, encoding="utf-8") as f:
            names = [line.strip().lower() for line in f if line.strip()]
        with open(os.path.join(SPACE, "encoding.json"), encoding="utf-8") as f:
            text = f.read().lower()
        self.assertEqual([n for n in names if n in text], [])


if __name__ == "__main__":
    unittest.main()
