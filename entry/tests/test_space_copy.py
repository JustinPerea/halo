"""The page's design and copy rules as tests: no digit in static copy, no stripe, gradient or letter-spaced caps,
a fixed type scale, no stack words on screen, the backend named only in a hidden element under ?check=1."""
import html.parser
import os
import re
import unittest

SPACE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "space")
SCALE = {12, 14, 16, 20}  # typeface:scale.carbon-formula
STACK_WORDS = re.compile(r"webgpu|webgl|three\.js|playwright|prompt|brief|renderer|shader|\btsl\b|sprite|instanc", re.I)
COPY_MODULES = ("about.js", "legend.js", "reading.js")


def read(name):
    with open(os.path.join(SPACE, name), encoding="utf-8") as f:
        return f.read()


class VisibleText(html.parser.HTMLParser):
    """Text nodes outside script and style, and the aria-label and title values (read aloud)."""

    def __init__(self):
        super().__init__()
        self.skip = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        for key, value in attrs:
            if key in ("aria-label", "title", "alt") and value:
                self.parts.append(value)

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip and data.strip():
            self.parts.append(data.strip())


def visible_html():
    p = VisibleText()
    p.feed(read("index.html"))
    return " ".join(p.parts)


def literals(src):
    """The string literals of a JS source, template placeholders removed, import lines left out."""
    src = "\n".join(ln for ln in src.split("\n") if not ln.lstrip().startswith("import "))
    src = re.sub(r"\$\{[^}]*\}", "", src)
    out = []
    for m in re.finditer(r"'((?:[^'\\\n]|\\.)*)'|\"((?:[^\"\\\n]|\\.)*)\"|`((?:[^`\\]|\\.)*)`", src):
        out.append(next(g for g in m.groups() if g is not None))
    return out


def css_rules(src):
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return [(m.group(1).strip(), m.group(2)) for m in re.finditer(r"([^{}]+)\{([^{}]*)\}", src)]


class CopyTests(unittest.TestCase):
    def test_the_judge_paragraph_is_shown_once_and_each_point_carries_a_short_tag(self):
        about, reading = read("about.js"), read("reading.js")
        self.assertEqual(about.count("n.judge_clause"), 1)
        self.assertIn('id="judge-note"', read("index.html"))
        self.assertNotIn("judge.status", reading)
        self.assertNotIn("judge_clause", reading)
        self.assertIn("data.numbers.judge.tag", reading)
        self.assertNotIn("judge not validated", reading)

    def test_the_static_page_text_holds_no_digit(self):
        text = visible_html()
        self.assertTrue(text)
        self.assertEqual(re.findall(r"\d", text), [], text)

    def test_copy_modules_that_state_data_hold_no_digit_in_their_strings(self):
        for name in ("about.js", "reading.js"):
            for s in literals(read(name)):
                if " " in s.strip():
                    self.assertEqual(re.findall(r"\d", s), [], f"{name}: {s}")

    def test_no_thick_edge_stripe_on_any_block(self):
        for selector, body in css_rules(read("style.css")):
            for m in re.finditer(r"border-(?:left|right|top|bottom)(?:-width)?\s*:\s*(\d+)px", body):
                self.assertLessEqual(int(m.group(1)), 1, f"{selector}: {m.group(0)}")
            self.assertNotRegex(body, r"inset\s+[-\d]|box-shadow\s*:\s*inset", selector)

    def test_no_gradient_background(self):
        self.assertNotRegex(read("style.css"), r"gradient\(")

    def test_no_all_caps_letter_spaced_label_rule(self):
        for selector, body in css_rules(read("style.css")):
            caps = re.search(r"text-transform\s*:\s*uppercase|font-variant(?:-caps)?\s*:\s*(?:all-)?small-caps", body)
            spaced = re.search(r"letter-spacing\s*:\s*(?!0|normal)", body)
            self.assertFalse(caps and spaced, selector)
            self.assertFalse(caps, f"{selector}: capital letters as a label")

    def test_every_font_size_is_a_step_of_the_scale(self):
        src = read("style.css")
        sizes = [int(n) for n in re.findall(r"font-size\s*:\s*(\d+)px", src)]
        sizes += [int(n) for n in re.findall(r"font\s*:\s*(\d+)px", src)]
        self.assertGreater(len(sizes), 5)
        self.assertEqual(sorted(set(sizes) - SCALE), [])
        self.assertNotRegex(src, r"font-size\s*:\s*[\d.]+(?:em|rem|%)")

    def test_no_stack_word_in_what_a_viewer_sees(self):
        self.assertNotRegex(visible_html(), STACK_WORDS)
        for name in COPY_MODULES:
            for s in literals(read(name)):
                self.assertNotRegex(s, STACK_WORDS, f"{name}: {s}")
        for s in literals(read("app.js")):
            if " " in s.strip():
                self.assertNotRegex(s, STACK_WORDS, f"app.js: {s}")

    def test_the_backend_is_a_hidden_element_filled_only_under_check(self):
        self.assertRegex(read("index.html"), r'<p id="backend" hidden>')
        app = read("app.js")
        self.assertRegex(app, r"if \(checking\) backendEl\.textContent = backend;")
        self.assertEqual(len(re.findall(r"backendEl\.textContent", app)), 1)

    def test_the_copy_of_the_encoding_legend_names_no_stack_word(self):
        import json
        with open(os.path.join(SPACE, "encoding.json"), encoding="utf-8") as f:
            for key, text in json.load(f)["legend"].items():
                self.assertNotRegex(text, STACK_WORDS, key)


if __name__ == "__main__":
    unittest.main()
