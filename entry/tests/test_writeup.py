"""space/writeup.py and the numbers it reads, on fixture run files: sections, sources, the judge clause and the markup twins."""
import difflib
import json
import math
import os
import re
import struct
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ENTRY, "space"))
sys.path.insert(0, HERE)
import build_numbers as bn  # noqa: E402
import fixture_numbers as fx  # noqa: E402
import writeup as wu  # noqa: E402
from eval import judge_check, report_scores  # noqa: E402

PASS_CHECK = {"verdict": "PASS", "agreed": 9, "decided": 10, "pass_mark": 0.8, "per_writer": {"teacher": [5, 5]}, "source": "a fixture"}
STEPS = [0, 8, 16]
FIT = [(1, 0, 0), (-1, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)]
CHECKPOINT = [(0, 0, 0), (0, 0, 0), (3, 0, 0), (3, 0, 0), (3, 4, 0), (3, 4, 0)]
CANDIDATES = {"ck8": {"D": 0.55, "F": 0.3}, "ck16": {"D": 0.7, "F": 0.35}}
OVERLAP = {"eval": {"exact": 0, "near": 0, "max_jaccard": 0.41, "near_threshold": 0.5},
           "fresh": {"exact": 0, "near": 0, "max_jaccard": 0.4, "near_threshold": 0.5}}
SCAN = [{"line": "a", "sources": ["dev: x", "text_train"]}, {"line": "b", "sources": ["text_train"]},
        {"line": "c", "sources": ["text_checkpoints", "text_eval"]}]
DESCRIPTION = ("# Submission\n\n- Team lead: @someone\n\n## Acknowledgment\n\n"
               "- Rules read and accepted by: @{handle}, 2026-12-04\n")
MANIFEST = {"description": "A fixture adapter, trained on 3 rows.", "run": {"command": "run-it --out here", "gpus": 1,
            "hardware": "H100", "minutes": 6}, "finetune": {"eval_command": "eval-it --seed 0"},
            "agents": [{"name": "Claude Code", "model": "claude-opus-5-5"}]}


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def make_inputs(tmp, check=None, handle="someone", name="case"):
    """Fixture run files, numbers.json built from them, and every writeup source; returns (paths, numbers, inputs)."""
    check = check or fx.JUDGE_CHECK
    base = os.path.join(tmp, name)
    export = os.path.join(base, "export")
    status = report_scores.judge_clause(fx.JUDGE, check, False)
    schema = {"N": 13, "counts": {"train": 3, "base": 2, "tuned": 2, "checkpoint": 6},
              **{**fx.schema_extras(), "codes": {"steps": STEPS}, "judge": {"status": status}}}
    fx.put(os.path.join(export, "schema.json"), schema)
    with open(os.path.join(export, "ids.json"), "wb") as f:
        f.write(fx.ids_json())
    points = [*FIT, *CHECKPOINT]
    with open(os.path.join(export, "positions.f32"), "wb") as f:
        f.write(struct.pack(f"<{3 * len(points)}f", *[c for p in points for c in p]))
    opts = fx.write_runs(base)
    opts["judge_check"] = fx.put(os.path.join(base, "judge_check_case.json"), check)
    fx.put(opts["choice"], {"chosen": 16, "candidates": CANDIDATES})
    overlap = fx.put(os.path.join(base, "overlap.json"), OVERLAP)
    scan = fx.put(os.path.join(base, "scan-reviewed.json"), SCAN)
    numbers_path = os.path.join(base, "numbers.json")
    nums = bn.build(export, opts["runs"], opts["pin"], opts["hub"], opts["choice"], opts["projection_meta"], numbers_path,
                    opts["judge_check"], base, overlap, scan)
    paths = {**wu.default_paths(), "numbers": numbers_path, "judge_check": opts["judge_check"],
             "manifest": write(os.path.join(base, "manifest.yaml"), json.dumps(MANIFEST)),
             "description": write(os.path.join(base, "SUBMISSION.md"), DESCRIPTION.format(handle=handle))}
    return paths, nums, wu.load_inputs(paths), base


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.paths, self.nums, self.inp, self.base = make_inputs(self.tmp.name)
        self.readme, self.page = wu.render_pair(self.inp)


class TextOf(HTMLParser):
    def __init__(self):
        super().__init__()
        self.words = []

    def handle_data(self, data):
        self.words.extend(data.split())


def html_words(page):
    body = re.sub(r"<head>.*?</head>", "", page, flags=re.S)
    body = body.replace('<p><a href="./index.html">Back to the field</a></p>', "")
    parser = TextOf()
    parser.feed(body)
    return parser.words


def markdown_words(readme):
    body = readme.split("\n---\n", 1)[1]
    words = []
    for line in body.splitlines():
        if line.startswith("```") or re.fullmatch(r"\|( --- \|)+", line):
            continue
        line = re.sub(r"^(#{1,3} |- )", "", line).replace("`", "").replace("|", " ")
        words.extend(line.split())
    return words


class NumbersTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.paths, self.nums, self.inp, self.base = make_inputs(self.tmp.name)

    def test_jump_figures_equal_an_independent_computation(self):
        mean = lambda ps: tuple(sum(p[k] for p in ps) / len(ps) for k in range(3))  # noqa: E731
        dist = lambda a, b: math.dist(a, b)  # noqa: E731
        first = mean(CHECKPOINT[0:2])
        want_move = dist(first, mean(CHECKPOINT[2:4]))
        want_later = dist(first, mean(CHECKPOINT[4:6]))
        centre = mean(FIT)
        want_radius = math.sqrt(sum(dist(p, centre) ** 2 for p in FIT) / len(FIT))
        j = self.nums["jump"]
        self.assertAlmostEqual(j["move"]["value"], want_move, places=3)
        self.assertEqual((j["later_min"]["value"], j["later_max"]["value"]), (want_later, want_later))
        self.assertAlmostEqual(j["radius"]["value"], want_radius, places=3)
        self.assertEqual((j["from_step"]["display"], j["to_step"]["display"], j["move"]["display"], j["radius"]["display"]),
                         ("0", "8", "3.00", "1.20"))

    def test_curve_collision_and_overlap_figures(self):
        rows = self.nums["curve"]["rows"]
        self.assertEqual([r["step"]["display"] for r in rows], ["8", "16"])
        self.assertEqual([(r["dev_order"]["display"], r["ifeval"]["display"]) for r in rows],
                         [("0.5500", "0.3000"), ("0.7000", "0.3500")])
        c = self.nums["collisions"]
        self.assertEqual((c["total"]["value"], c["training"]["value"], c["shared"]["value"]), (3, 2, 1))
        o = self.nums["overlap"]
        self.assertEqual((o["eval_max"]["display"], o["fresh_max"]["display"], o["threshold"]["display"], o["eval_exact"]["display"]),
                         ("0.4100", "0.4000", "0.5000", "0"))

    def test_every_new_figure_re_reads_to_its_value_and_has_a_relative_source(self):
        for block in ("curve", "jump", "overlap", "collisions"):
            figs = []
            self.collect(self.nums[block], figs)
            self.assertTrue(figs, block)
            for f in figs:
                self.assertEqual(set(f), {"value", "display", "source"})
                source = f["source"]
                for name in source.get("files") or [source["file"]]:
                    self.assertFalse(os.path.isabs(name), name)
                absolute = json.loads(json.dumps(source))
                if "files" in absolute:
                    absolute["files"] = [os.path.join(self.base, x) for x in absolute["files"]]
                else:
                    absolute["file"] = os.path.join(self.base, absolute["file"])
                self.assertEqual(bn.resolve(absolute), f["value"], source)

    def collect(self, node, found):
        if isinstance(node, dict):
            if "value" in node:
                found.append(node)
            else:
                for v in node.values():
                    self.collect(v, found)
        elif isinstance(node, list):
            for v in node:
                self.collect(v, found)

    def test_a_choice_without_candidates_and_no_positions_adds_no_block(self):
        base = os.path.join(self.tmp.name, "plain")
        export = os.path.join(base, "export")
        fx.put(os.path.join(export, "schema.json"), {"N": 9, "counts": {"train": 3, "base": 2, "tuned": 2, "checkpoint": 2}, **fx.schema_extras()})
        with open(os.path.join(export, "ids.json"), "wb") as f:
            f.write(fx.ids_json())
        o = fx.write_runs(base)
        nums = bn.build(export, o["runs"], o["pin"], o["hub"], o["choice"], o["projection_meta"], os.path.join(base, "n.json"),
                        o["judge_check"], base)
        self.assertFalse({"curve", "jump", "overlap", "collisions"} & set(nums))

    def test_a_schema_the_positions_do_not_match_is_refused(self):
        with open(os.path.join(self.base, "export", "positions.f32"), "ab") as f:
            f.write(struct.pack("<3f", 0, 0, 0))
        with self.assertRaisesRegex(bn.NumbersError, "points"):
            bn.build(os.path.join(self.base, "export"), os.path.join(self.base, "runs"), os.path.join(self.base, "PIN.json"),
                     os.path.join(self.base, "hub.json"), os.path.join(self.base, "choice.json"),
                     os.path.join(self.base, "meta.json"), os.path.join(self.base, "n2.json"), self.paths["judge_check"], self.base)


class SectionTests(Case):
    def test_sections_in_the_stated_order(self):
        self.assertEqual([t for t, _ in wu.sections(self.inp)],
                         ["Task", "What this entry adds", "Method", "Results, before and after", "Findings", "How to reproduce",
                          "Third-party models, datasets and code", "Platforms used", "How it was made", "Team lead"])

    def test_readme_and_page_carry_the_same_text(self):
        self.assertEqual("".join(markdown_words(self.readme)), "".join(html_words(self.page)))

    def test_readme_keeps_the_hub_front_matter(self):
        self.assertTrue(self.readme.startswith(wu.FRONT_MATTER))
        self.assertIn("sdk: static", self.readme)

    def test_figures_come_from_numbers_json(self):
        n = self.nums
        for text in (self.readme, self.page):
            for want in (n["scores"]["tuned"]["all"]["mean"]["display"], n["scores"]["base"]["eval"]["mean"]["display"],
                         n["curve"]["rows"][0]["dev_order"]["display"], n["jump"]["move"]["display"], n["jump"]["radius"]["display"],
                         n["dataset"]["revision"]["display"], n["models"]["adapter_commit"]["display"]):
                self.assertIn(want, text)

    def test_commands_are_quoted_verbatim(self):
        self.assertIn(MANIFEST["run"]["command"], self.readme)
        self.assertIn(MANIFEST["finetune"]["eval_command"], self.readme)
        self.assertIn(MANIFEST["run"]["command"], self.page)

    def test_a_number_no_source_gives_fails_the_render(self):
        with mock.patch.object(wu, "LOW_POWER_SENTENCE", "It runs at 77777 frames."):
            with self.assertRaisesRegex(wu.WriteupError, "77777"):
                wu.render_pair(self.inp)
        self.assertEqual(wu.stray_numbers("a 1,234 b", self.inp), ["1,234"])

    def test_a_missing_figure_fails_loud_naming_it(self):
        broken = {**self.inp, "numbers": {k: v for k, v in self.nums.items() if k != "jump"}}
        with self.assertRaisesRegex(wu.WriteupError, "jump"):
            wu.render_pair(broken)
        broken = {**self.inp, "numbers": {k: v for k, v in self.nums.items() if k != "curve"}}
        with self.assertRaisesRegex(wu.WriteupError, "curve"):
            wu.render_pair(broken)

    def test_every_third_party_entry_and_the_library_appear_with_revision_and_licence(self):
        tp = self.inp["third_party"]
        lines = self.readme.splitlines()
        for kind in ("models", "datasets"):
            for name, m in tp[kind].items():
                row = [ln for ln in lines if f"`{name}`" in ln]
                self.assertEqual(len(row), 1, name)
                self.assertIn(m["revision"], row[0])
                self.assertIn(m["licence"], row[0])
        lib = tp["libraries"]["three.js"]
        row = [ln for ln in lines if "`three.js`" in ln][0]
        self.assertIn(lib["version"], row)
        self.assertIn(lib["licence"], row)
        self.assertEqual(lib["version"], self.inp["vendor"]["version"])

    def test_the_embedder_and_three_js_are_listed_in_third_party(self):
        tp = self.inp["third_party"]
        self.assertEqual(tp["models"]["BAAI/bge-base-en-v1.5"]["revision"], "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a")
        self.assertEqual(tp["libraries"]["three.js"]["version"], "0.187.0")

    def test_a_library_version_that_differs_from_vendor_json_fails(self):
        vendor = {**self.inp["vendor"], "version": "9.9.9"}
        with self.assertRaisesRegex(wu.WriteupError, "VENDOR.json"):
            wu.render_pair({**self.inp, "vendor": vendor})

    def test_platforms_used_is_the_ledger_section_in_both(self):
        for text in (self.readme, self.page):
            self.assertIn("Platforms used", text)
        body = self.inp["platforms"].split("\n", 1)[1]
        words = [w for w in re.sub(r"[#`]|^- ", "", body, flags=re.M).split()]
        self.assertTrue(set(words) <= set(markdown_words(self.readme)))

    def test_the_decoration_list_is_read_from_encoding_json_and_named_as_decoration(self):
        enc = self.inp["encoding"]
        self.assertIn("decoration", enc["legend"]["decoration"].lower())
        for text in (self.readme, self.page):
            self.assertIn(enc["legend"]["decoration"], text)
            for item in enc["decoration"]:
                self.assertIn(f"{item['label']}: {item['shows']}", re.sub(r"<[^>]+>", "", text))
        changed = {**self.inp["encoding"], "decoration": [{"key": "k", "label": "Sparkle", "shows": "Shows the sparkle."}]}
        readme, _ = wu.render_pair({**self.inp, "encoding": changed})
        self.assertIn("- Sparkle: Shows the sparkle.", readme)
        self.assertNotIn("Trails:", readme)

    def test_the_low_power_sentence_is_empty_and_renders_nothing_until_filled(self):
        self.assertEqual(wu.LOW_POWER_SENTENCE, "")
        with mock.patch.object(wu, "LOW_POWER_SENTENCE", "Without graphics acceleration the page shows the still view."):
            readme, page = wu.render_pair(self.inp)
        self.assertEqual(readme.count("Without graphics acceleration"), 1)
        self.assertIn("Without graphics acceleration", page)
        self.assertNotIn("Without graphics acceleration", self.readme)

    def test_the_credit_names_the_first_entry_and_what_this_one_adds(self):
        titles = dict(wu.sections(self.inp))
        text = " ".join(b[1] for b in titles["What this entry adds"] if b[0] == "p")
        self.assertIn("first entry", text)
        self.assertIn(wu.FIRST_ENTRY, text)
        for word in ("dataset", "generation code", "eval", "credited", "adds"):
            self.assertIn(word, text)
        self.assertIn("Platforms used", text)


class JudgeTests(Case):
    def clause(self):
        return self.nums["judge_clause"]

    def test_every_order_score_or_judge_paragraph_carries_the_clause_or_is_the_limitation(self):
        limit = judge_check.judge_limitation(self.inp["check"])
        seen = 0
        for title, blocks in wu.sections(self.inp):
            if title == "Platforms used":
                continue
            for block in blocks:
                if block[0] == "p" and wu.JUDGE_WORDS.search(block[1]):
                    seen += 1
                    self.assertTrue(self.clause() in block[1] or block[1].startswith(limit), block[1][:80])
        self.assertGreaterEqual(seen, 4)

    def test_the_clause_is_the_run_time_clause(self):
        self.assertEqual(self.clause(), report_scores.judge_clause(fx.JUDGE, fx.JUDGE_CHECK, False))
        self.assertIn(self.clause(), self.readme)
        self.assertIn(self.clause(), self.page.replace("&amp;", "&"))

    def test_the_limitations_sentence_is_generated_from_the_judge_file(self):
        limit = judge_check.judge_limitation(self.inp["check"])
        self.assertIn(limit, self.readme)

    def test_a_judge_status_refresh_changes_only_judge_lines_in_both_files(self):
        paths, nums, inp, _ = make_inputs(self.tmp.name, check=PASS_CHECK, name="passing")
        readme, page = wu.render_pair(inp)
        new_clause, limit = nums["judge_clause"], judge_check.judge_limitation(PASS_CHECK)
        self.assertNotEqual(new_clause, self.clause())
        for before, after in ((self.readme, readme), (self.page, page)):
            changed = [ln[2:] for ln in difflib.ndiff(before.splitlines(), after.splitlines()) if ln.startswith("+ ")]
            self.assertTrue(changed)
            for line in changed:
                self.assertTrue(new_clause in line.replace("&amp;", "&") or limit in line, line[:100])
            removed = [ln[2:] for ln in difflib.ndiff(before.splitlines(), after.splitlines()) if ln.startswith("- ")]
            self.assertEqual(len(removed), len(changed))


class HandleTests(Case):
    def test_the_handle_comes_from_the_acknowledgment_line(self):
        self.assertIn("\nTeam lead: @someone\n", self.readme)
        paths, _, inp, _ = make_inputs(self.tmp.name, handle="Another-Person", name="other")
        readme, page = wu.render_pair(inp)
        self.assertIn("\nTeam lead: @Another-Person\n", readme)
        self.assertIn("<p>Team lead: @Another-Person</p>", page)

    def test_a_description_without_the_line_fails_loud(self):
        write(self.paths["description"], "# Submission\n\n- Team lead: @someone\n")
        with self.assertRaisesRegex(wu.WriteupError, "acknowledgment"):
            wu.load_inputs(self.paths)


class PageTests(Case):
    def test_page_has_the_policy_style_and_link_back_and_no_script(self):
        self.assertNotIn("<script", self.page)
        self.assertIn("script-src 'none'", self.page)
        self.assertIn("connect-src 'self'", self.page)
        self.assertIn('<link rel="stylesheet" href="./style.css">', self.page)
        self.assertIn('<a href="./index.html">Back to the field</a>', self.page)
        self.assertEqual(self.page.count("<h1>"), 1)
        self.assertEqual(self.page.count("<h2 "), 10)

    def test_markup_in_text_is_escaped(self):
        self.assertNotIn("&&", self.page.replace("&amp;&amp;", ""))
        inp = {**self.inp, "settings": {**self.inp["settings"], "runtime": "a <b> c"}}
        _, page = wu.render_pair(inp)
        self.assertIn("a &lt;b&gt; c", page)

    def test_main_writes_both_files(self):
        out = os.path.join(self.tmp.name, "out")
        argv = ["--numbers", self.paths["numbers"], "--out", out, "--judge-check", self.paths["judge_check"],
                "--manifest", self.paths["manifest"], "--description", self.paths["description"]]
        self.assertEqual(wu.main(argv), 0)
        with open(os.path.join(out, "README.md"), encoding="utf-8") as f:
            self.assertEqual(f.read(), self.readme)
        with open(os.path.join(out, "writeup.html"), encoding="utf-8") as f:
            self.assertEqual(f.read(), self.page)

    def test_main_returns_nonzero_for_a_missing_source(self):
        code = wu.main(["--numbers", os.path.join(self.tmp.name, "absent.json"), "--out", os.path.join(self.tmp.name, "o2")])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
