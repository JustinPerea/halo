"""The general check's scorers and subset file.

    python -m unittest tests/test_general_check.py
    GENERAL_CHECK_DATA=<folder with the pinned files> python -m unittest tests/test_general_check.py

The second form also scores gold and empty replies on every item of the four subsets (needs pyarrow).
"""
import json
import os
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(PKG / "general_check"))

import bfcl_checker  # noqa: E402
import ifeval_checks  # noqa: E402
import scorers  # noqa: E402

DATA = os.environ.get("GENERAL_CHECK_DATA")


class ScorerTest(unittest.TestCase):
    names = {"math_factorial": "math.factorial"}

    def test_tool_call_formats(self):
        want = [{"math.factorial": {"number": 5}}]
        for reply in ('<tool_call>\n{"name": "math_factorial", "arguments": {"number": 5}}\n</tool_call>',
                      '[{"name": "math_factorial", "arguments": "{\\"number\\": 5}"}]',
                      '{"function": {"name": "math_factorial", "arguments": {"number": 5}}}',
                      '<|tool_call>call:math_factorial{number:5}<tool_call|>',
                      'math.factorial(number=5)',
                      '<think>maybe math_factorial(number=4)</think><tool_call>{"name": "math_factorial", "arguments": {"number": 5}}</tool_call>'):
            self.assertEqual(scorers.bfcl_parse(reply, self.names), want, reply)
        self.assertEqual(scorers.bfcl_parse("I can't call that.", self.names), [])

    def test_gemma_values(self):
        raw = '<|tool_call>call:f{a:[1,2.5],b:true,c:<|"|>x, y<|"|>,d:{e:null}}<tool_call|>'
        self.assertEqual(scorers.bfcl_parse(raw, {"f": "f"}), [{"f": {"a": [1, 2.5], "b": True, "c": "x, y", "d": {"e": None}}}])

    def test_bfcl_checker_rules(self):
        fn = [{"name": "f", "parameters": {"type": "dict", "required": ["x"],
                                           "properties": {"x": {"type": "float"}, "s": {"type": "string"}}}}]
        gold = [{"f": {"x": [2.0], "s": ["New York", ""]}}]
        ok = lambda call: bfcl_checker.ast_check(fn, call, gold, "simple")["valid"]  # noqa: E731
        self.assertTrue(ok([{"f": {"x": 2}}]), "an int is accepted for a float")
        self.assertTrue(ok([{"f": {"x": 2.0, "s": "new york"}}]), "strings compare without case and spaces")
        self.assertFalse(ok([{"f": {"x": 3.0}}]))
        self.assertFalse(ok([{"f": {"x": 2.0, "z": 1}}]), "unexpected parameter")
        self.assertFalse(ok([{"f": {"s": "New York"}}]), "missing required")
        self.assertFalse(ok([{"f": {"x": 2.0}}, {"f": {"x": 2.0}}]), "two calls for one")

    def test_gsm8k_extract(self):
        self.assertEqual(scorers.gsm8k_extract("3 + 4 = 7\nThe answer is 1,234."), 1234)
        self.assertEqual(scorers.gsm8k_extract("so it costs $18.50 in total"), 18.5)
        self.assertEqual(scorers.gsm8k_score({"gold": "18"}, "The answer is 18.0"), 1)
        self.assertEqual(scorers.gsm8k_score({"gold": "18"}, "The answer is 17"), 0)
        self.assertIsNone(scorers.gsm8k_extract("no number"))

    def test_ifeval_checks(self):
        no_comma = ("Write a line. Do not use any commas.", ["punctuation:no_comma"], [{}])
        self.assertEqual(ifeval_checks.follow_strict(*no_comma, "A line without them."), [True])
        self.assertEqual(ifeval_checks.follow_strict(*no_comma, "A line, with one."), [False])
        self.assertEqual(ifeval_checks.follow_strict(*no_comma, "   "), [False])
        words = ("Write.", ["length_constraints:number_words"], [{"relation": "at least", "num_words": 5}])
        self.assertEqual(ifeval_checks.follow_strict(*words, "one two three four five"), [True])
        self.assertEqual(ifeval_checks.follow_strict(*words, "one two three four"), [False])
        title = ("Give a title.", ["detectable_format:title"], [{}])
        self.assertEqual(ifeval_checks.follow_loose(*title, "*<<Title>>*"), [True])
        self.assertFalse(ifeval_checks.supported(["language:response_language"]))
        self.assertFalse(ifeval_checks.supported(["keywords:letter_frequency"], [{"letter": "!", "let_frequency": 6}]))

    def test_paired_interval(self):
        import run_general

        lo, hi = run_general.paired_interval([1] * 50 + [0] * 50, [0] * 50 + [0] * 50, seed=1)
        self.assertLess(hi, 0)
        lo, hi = run_general.paired_interval([1, 0] * 50, [1, 0] * 50, seed=1)
        self.assertEqual((lo, hi), (0.0, 0.0))

    def test_subsets_file(self):
        sub = json.loads((PKG / "general_check" / "subsets.json").read_text())
        self.assertEqual(len(sub["ifeval"]), 120)
        self.assertEqual(len(sub["gsm8k"]), 128)
        self.assertEqual(len(sub["mmlu_pro"]), 280)
        self.assertEqual(len(sub["bfcl_simple"]) + len(sub["bfcl_multiple"]), 120)
        self.assertNotIn(1129, sub["ifeval"], "a prompt whose checker draws at random")


@unittest.skipUnless(DATA, "set GENERAL_CHECK_DATA to the folder holding the pinned files")
class DataTest(unittest.TestCase):
    def test_gold_and_empty_replies(self):
        import run_general

        items = run_general.load_items(local_dir=DATA)
        rep = run_general.self_test(items)
        for name, r in rep.items():
            self.assertEqual(r["empty"], 0, name)
            if r["gold"] is not None:
                self.assertEqual(r["gold"], 1, name)

    def test_bfcl_gold_in_every_call_format(self):
        """The same gold call written as Gemma 4 and as Python syntax also scores 1."""
        import run_general

        def gemma(v):
            if isinstance(v, str):
                return '<|"|>' + v + '<|"|>'
            if isinstance(v, bool):
                return "true" if v else "false"
            if v is None:
                return "null"
            if isinstance(v, list):
                return "[" + ",".join(gemma(x) for x in v) + "]"
            if isinstance(v, dict):
                return "{" + ",".join(f"{k}:{gemma(x)}" for k, x in v.items()) + "}"
            return repr(v)

        for it in run_general.load_items(["bfcl"], DATA)["bfcl"]:
            call = json.loads(re.search(r"\{.*\}", scorers.gold_reply(it), re.S).group(0))
            g = f"<|tool_call>call:{call['name']}{gemma(call['arguments'])}<tool_call|>"
            py = it["names"][call["name"]] + "(" + ", ".join(f"{k}={v!r}" for k, v in call["arguments"].items()) + ")"
            self.assertEqual(scorers.bfcl_score(it, g), 1, (it["id"], g))
            self.assertEqual(scorers.bfcl_score(it, py), 1, (it["id"], py))
