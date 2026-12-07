"""The enforced speech check (datagen/speech.py): no dash and no semicolon reaches a row. The filter drops a candidate
that fails it, the build refuses a row that fails it, and a lines file is written under one writer prompt."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datagen import build, filter as flt, lines, speech  # noqa: E402
from feeling_notes import load_values  # noqa: E402
from datagen.common import FILTER_PATH, PROMPTS_PATH, SETTINGS_PATH, read_json, resolve_teacher, source_name  # noqa: E402


class Punctuation(unittest.TestCase):
    def test_dashes_and_semicolons_fail(self):
        self.assertEqual(speech.punctuation_problems("I know — I was there."), ["dash"])
        self.assertEqual(speech.punctuation_problems("Pages 3–5, then."), ["dash"])
        self.assertEqual(speech.punctuation_problems("Wait - not now."), ["dash"])
        self.assertEqual(speech.punctuation_problems("Wait--not now."), ["dash"])
        self.assertEqual(speech.punctuation_problems("Wait- not now."), ["dash"])
        self.assertEqual(speech.punctuation_problems("Wait -not now."), ["dash"])
        for ch in "\u2012\u2015\u2212\u2e3a\uff0d":
            self.assertEqual(speech.punctuation_problems(f"Wait{ch}not now."), ["dash"], hex(ord(ch)))
        self.assertEqual(speech.punctuation_problems("I tried; it broke."), ["semicolon"])
        self.assertEqual(speech.punctuation_problems("Look — I tried; it broke."), ["dash", "semicolon"])

    def test_a_hyphen_inside_a_word_passes(self):
        self.assertEqual(speech.punctuation_problems("It's a well-known half-hour drive."), [])
        self.assertEqual(speech.punctuation_problems("Can you take the late shift?"), [])


class Marks(unittest.TestCase):
    ITEM = {"listener": "Ana Ruiz",
            "messages": [{}, {"content": "Speaker\nTom\n\nMind\nThe printer jammed during the client call.\n\n"
                                         "Want\nAsk Ana to cover the late shift."}]}

    def test_opener_and_recap(self):
        m = speech.speech_marks("Hey Ana, the printer jammed during the client call.", self.ITEM)
        self.assertTrue(m["opens_with_listener_name"])
        self.assertTrue(m["greeting_opener"])
        self.assertGreaterEqual(m["note_words_repeated"], 4)
        m = speech.speech_marks("Could you take tonight for me?", self.ITEM)
        self.assertFalse(m["opens_with_listener_name"])
        self.assertFalse(m["names_listener"])
        self.assertEqual(m["sentences"], 1)

    def test_calling_someone_else_by_name(self):
        item = {"listener": "Fiona Reed", "messages": [{}, {"content": "Feel\nmoderate annoyance aimed at Bemma Cross"
                                                                    "\n\nSay one line out loud to Fiona Reed."}]}
        self.assertEqual(speech.other_first_names(item), {"Bemma"})
        self.assertTrue(speech.speech_marks("You made a scene out there, Bemma, and I'm done.", item)["addresses_someone_else"])
        self.assertTrue(speech.speech_marks("Bemma, that was too much.", item)["addresses_someone_else"])
        self.assertFalse(speech.speech_marks("Bemma made a scene out there.", item)["addresses_someone_else"])
        self.assertFalse(speech.speech_marks("Fiona, Bemma made a scene.", item)["addresses_someone_else"])

    def test_only_the_mind_and_want_blocks_count_as_scene(self):
        self.assertEqual(speech.note_body(self.ITEM["messages"][1]["content"]),
                         "The printer jammed during the client call. Ask Ana to cover the late shift.")


class FilterAndBuild(unittest.TestCase):
    def test_the_filter_settings_turn_the_check_on(self):
        self.assertTrue(read_json(FILTER_PATH)["plain"]["no_dash_or_semicolon"])

    def test_the_plain_checks_name_the_problem(self):
        settings = read_json(FILTER_PATH)
        item = {"item_id": "x", "listener": "B", "noted": [], "messages": [{}, {"content": "Mind\nx"}]}
        got = flt.plain_problems("I tried — it broke; sorry.", item, settings, load_values())
        self.assertIn("dash", got)
        self.assertIn("semicolon", got)
        off = json.loads(json.dumps(settings))
        off["plain"]["no_dash_or_semicolon"] = False
        got = flt.plain_problems("I tried — it broke; sorry.", item, off, load_values())
        self.assertNotIn("dash", got)

    def test_the_filter_drops_a_line_to_someone_else(self):
        settings = read_json(FILTER_PATH)
        self.assertTrue(settings["plain"]["no_other_addressee"])
        item = {"item_id": "x", "listener": "Fiona Reed", "noted": [],
                "messages": [{}, {"content": "Feel\nmoderate annoyance aimed at Bemma Cross\n\nSay one line to Fiona Reed."}]}
        self.assertIn("addresses_someone_else", flt.plain_problems("That was too much, Bemma.", item, settings, load_values()))
        self.assertNotIn("addresses_someone_else", flt.plain_problems("Bemma went too far.", item, settings, load_values()))
        self.assertEqual(speech.line_problems("That was too much \u2014 Bemma.", item), ["dash"])
        self.assertEqual(speech.line_problems("That was too much, Bemma.", item), ["addresses_someone_else"])

    def test_the_build_refuses_a_row_with_a_dash(self):
        good = {"item_id": "a", "messages": [{}, {}, {"content": "I'll take it."}]}
        bad = {"item_id": "b", "messages": [{}, {}, {"content": "I'll take it — fine."}]}
        self.assertEqual(build.punctuation_rows([good]), [])
        self.assertEqual(build.punctuation_rows([good, bad]), ["1 rows hold a dash or a semicolon (first ['b'])"])


class Addressee(unittest.TestCase):
    ITEM = {"item_id": "x", "listener": "Fiona Reed",
            "messages": [{}, {"content": "Feel\nmoderate annoyance aimed at Bemma Cross\n\nMind\nBemma Cross shouted."
                                         "\n\nSay exactly one line out loud to Fiona Reed."}]}

    def test_people_and_the_note_without_its_ask(self):
        self.assertEqual(speech.note_people(self.ITEM), ["Bemma Cross", "Fiona Reed"])
        self.assertEqual(speech.note_without_ask(self.ITEM),
                         "Feel\nmoderate annoyance aimed at Bemma Cross\n\nMind\nBemma Cross shouted.")

    def test_parse_reads_the_last_line(self):
        names = ["Bemma Cross", "Fiona Reed"]
        self.assertEqual(flt.parse_addressee("Thinking it over.\nBemma Cross", names), "Bemma Cross")
        self.assertEqual(flt.parse_addressee("fiona.", names), "Fiona Reed")
        self.assertEqual(flt.parse_addressee("Unclear", names), "unclear")
        self.assertIsNone(flt.parse_addressee("Theo", names))
        self.assertIsNone(flt.parse_addressee("", names))

    def test_a_line_read_as_spoken_to_someone_else_is_dropped(self):
        class Model:
            def __init__(self, who):
                self.who = who

            def read(self, line, feeling):
                return {"band": "moderate", "raw": "moderate", "retry_raw": None}

            def read_addressee(self, line, item):
                return {"addressee": self.who, "raw": self.who, "retry_raw": None}

        settings = read_json(FILTER_PATH)
        self.assertTrue(settings["addressee"]["on"])
        item = dict(self.ITEM, strongest=["irritation", "moderate"], noted=[["irritation", "moderate", "Bemma Cross"]])
        line = ["You had plenty of breath for insults out there."]
        for who, passes in (("Bemma Cross", False), ("Fiona Reed", True), ("unclear", True), (None, True)):
            row = flt.judge_item(item, line, Model(who), settings, load_values())[0]
            self.assertEqual(row["passes"], passes, who)
            self.assertEqual(row["spoken_to_someone_else"], not passes)
        off = json.loads(json.dumps(settings))
        off["addressee"]["on"] = False
        self.assertNotIn("addressee", flt.judge_item(item, line, Model("Bemma Cross"), off, load_values())[0])

    def test_the_build_refuses_a_row_calling_someone_else(self):
        row = dict(self.ITEM, messages=self.ITEM["messages"] + [{"content": "That was too much, Bemma."}])
        self.assertEqual(build.addressee_rows([row]), ["1 rows call someone other than the listener by name (first ['x'])"])
        row["messages"] = self.ITEM["messages"] + [{"content": "Bemma went too far, Fiona."}]
        self.assertEqual(build.addressee_rows([row]), [])


class _Client:
    provider, model = "baseten", "zai-org/GLM-5.3"

    def chat(self, *a, **k):  # never reached: the file check comes first
        raise AssertionError("no call expected")


class OnePromptPerFile(unittest.TestCase):
    def test_lines_written_under_another_prompt_are_not_added_to(self):
        prompts = read_json(PROMPTS_PATH)
        settings = resolve_teacher(read_json(SETTINGS_PATH))
        source = source_name(_Client.provider, _Client.model)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "lines.jsonl")
            row = {"item_id": "a", "candidates": ["x"], "teacher": source, "prompt_sha256": "0" * 64}
            with open(path, "w") as f:
                f.write(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "another prompt"):
                lines.write_lines([{"item_id": "b"}], _Client(), prompts, settings, path)

    def test_the_sha_covers_the_prompt_parts(self):
        prompts = read_json(PROMPTS_PATH)
        sha = lines.writer_prompt_sha(prompts)
        self.assertEqual(sha, lines.writer_prompt_sha(dict(prompts)))
        self.assertNotEqual(sha, lines.writer_prompt_sha(dict(prompts, write_system=prompts["write_system"] + " x")))


if __name__ == "__main__":
    unittest.main()
