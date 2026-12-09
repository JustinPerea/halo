"""space/palette.json and space/encoding.json: contrast, colour-vision simulation, and the channel-to-data map."""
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
FIELD_KEYS = {"field.f32", "field_weight.f32", "field.json"}
MIN_DELTA_E = 12.0
MIN_CONTRAST = 3.0
RENDERER_WORDS = re.compile(r"webgpu|webgl|three", re.I)
FORBIDDEN_NAMES = os.path.expanduser("~/.cache/halo-vis/forbidden-names.txt")
DECORATION_KEYS = {"trail", "glow", "wave", "bloom", "opening"}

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

    def test_every_channel_names_a_source_variable_and_legend_text(self):
        allowed = EXPORT_FILES | FIELD_KEYS
        for ch in self.enc["channels"]:
            for key in ("attribute", "channel", "field", "legend_key", "rule"):
                self.assertIn(key, ch, ch)
            self.assertIn(ch["field"], allowed, ch["attribute"])
            self.assertIn(ch["legend_key"], self.enc["legend"], ch["attribute"])

    def test_attribute_names_are_unique(self):
        names = [c["attribute"] for c in self.enc["channels"]]
        self.assertEqual(len(names), len(set(names)))

    @unittest.skipUnless(os.path.exists(EXPORT_SCHEMA), "no export schema on this machine")
    def test_sources_exist_in_the_export_schema_or_are_field_files(self):
        with open(EXPORT_SCHEMA) as f:
            files = json.load(f)["files"]
        for ch in self.enc["channels"]:
            self.assertTrue(ch["field"] in files or ch["field"] in FIELD_KEYS, ch["field"])

    def test_rules_are_data(self):
        by = {c["attribute"]: c["rule"] for c in self.enc["channels"]}
        size = by["size"]
        self.assertGreater(size["px_at_judge_4"], size["px_at_judge_0"])
        self.assertGreaterEqual(size["px_at_judge_0"], 4)
        self.assertGreaterEqual(size["px_when_no_value"], 4)
        self.assertEqual(set(by["shape"]["values"]), set(self.enc["sets"]))
        self.assertEqual(set(by["alpha"]["values"]), set(self.enc["sets"]))
        self.assertTrue(set(by["shape"]["values"].values()) <= set(self.enc["ids"]["shape"]))
        self.assertLess(by["alpha"]["values"]["train"], by["alpha"]["values"]["tuned"])
        self.assertGreaterEqual(by["alpha"]["values"]["train"], 0.25)
        self.assertEqual(by["presence"]["distance_0"], 0)
        self.assertGreater(by["presence"]["distance_1"], 0)

    def test_size_is_monotone_in_the_judge_value(self):
        rule = {c["attribute"]: c["rule"] for c in self.enc["channels"]}["size"]
        sizes = [rule["px_at_judge_0"] + (rule["px_at_judge_4"] - rule["px_at_judge_0"]) * b / 254 for b in range(255)]
        self.assertEqual(sizes, sorted(sizes))
        self.assertGreaterEqual(min(sizes), 4)

    def test_tracer_channels_name_their_rules_and_sources(self):
        by = {c["attribute"]: c for c in self.enc["channels"]}
        self.assertEqual(by["tracerPosition"]["rule"]["kind"], "advect")
        self.assertIn("no other term", by["tracerPosition"]["rule"]["note"])
        self.assertEqual(by["tracerAlpha"]["rule"]["kind"], "field_magnitude")
        self.assertEqual(by["tracerSpawn"]["rule"]["kind"], "copy")
        self.assertEqual(by["tracerSpawn"]["field"], "positions.f32")
        for name in ("tracerPosition", "tracerAlpha", "tracerSpawn"):
            self.assertEqual(by[name]["legend_key"], "drift")

    def test_visible_copy_names_no_renderer_or_library(self):
        for key, text in self.enc["legend"].items():
            self.assertIsNone(RENDERER_WORDS.search(text), key)

    def test_decoration_is_named_with_what_it_shows_and_where_it_comes_from(self):
        by = {d["key"]: d for d in self.enc["decoration"]}
        self.assertEqual(set(by), DECORATION_KEYS)
        self.assertEqual(len(by), len(self.enc["decoration"]))
        for key, entry in by.items():
            for field in ("label", "shows", "from"):
                self.assertTrue(entry.get(field), (key, field))
            if key == "opening":
                self.assertTrue(entry.get("ends_on"))
                self.assertNotIn("reading_level", entry)
                self.assertGreater(entry["light_level"], 0)
                self.assertLess(entry["light_level"], 1)
            else:
                self.assertGreaterEqual(entry["reading_level"], 0)
                self.assertLess(entry["reading_level"], 1)

    def test_decoration_text_has_no_digit_renderer_word_or_stack_term(self):
        texts = [self.enc["legend"]["decoration"]] + [d["shows"] + " " + d["label"] for d in self.enc["decoration"]]
        for text in texts:
            self.assertIsNone(re.search(r"[0-9]", text), text)
            self.assertIsNone(RENDERER_WORDS.search(text), text)
        self.assertIsInstance(self.enc["legend"]["decoration"], str)

    def test_reading_intent_names_its_two_values(self):
        intent = self.enc["reading_intent"]
        self.assertEqual(set(intent), {"dwell_ms", "release_reach"})
        self.assertGreater(intent["dwell_ms"], 0)
        self.assertGreater(intent["release_reach"], 1, "release reach must exceed pick reach, or the dim would pulse")

    def test_decoration_channels_name_their_rules_and_tunable_constants(self):
        by = {c["attribute"]: c for c in self.enc["channels"]}
        self.assertEqual(by["trailVertex"]["rule"]["kind"], "streamline")
        self.assertGreater(by["trailVertex"]["rule"]["trail_seconds"], 0)
        self.assertGreater(by["glowPosition"]["rule"]["glow_radius_fraction"], 0)
        self.assertGreater(by["waveLightPosition"]["rule"]["wave_gain"], 0)
        self.assertEqual(by["glowPosition"]["field"], "positions.f32")
        self.assertEqual(by["glowColour"]["field"], "attr_feeling.u8")
        for name in ("trailVertex", "glowPosition", "glowColour", "waveLightPosition", "waveLightColour"):
            self.assertEqual(by[name]["legend_key"], "decoration")

    @unittest.skipUnless(os.path.exists(FORBIDDEN_NAMES), "no forbidden-names file on this machine")
    def test_the_encoding_holds_no_forbidden_name(self):
        with open(FORBIDDEN_NAMES, encoding="utf-8") as f:
            names = [line.strip().lower() for line in f if line.strip()]
        with open(os.path.join(SPACE, "encoding.json"), encoding="utf-8") as f:
            text = f.read().lower()
        self.assertEqual([n for n in names if n in text], [])


if __name__ == "__main__":
    unittest.main()
