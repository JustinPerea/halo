"""The writer (settings.json teacher.lines_use) apart from the bank's teacher: one model per lines file, and the run
report names the bank's drafters and the lines' writer separately."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datagen import build, lines  # noqa: E402
from datagen.common import FILTER_PATH, PROMPTS_PATH, SETTINGS_PATH, read_json, resolve_teacher  # noqa: E402
from feeling_notes import load_values  # noqa: E402


class _Client:
    def __init__(self, provider, model):
        self.provider, self.model = provider, model

    def chat(self, *a, **k):  # never reached: the file check comes first
        raise AssertionError("no call expected")


class OneWriterPerFile(unittest.TestCase):
    def test_lines_from_another_model_are_not_added_to(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "lines.jsonl")
            with open(path, "w") as f:
                f.write(json.dumps({"item_id": "a", "candidates": ["x"], "teacher": "Baseten: reflection/Beam-1.0"})
                        + "\n")
            settings = resolve_teacher(read_json(SETTINGS_PATH))
            with self.assertRaisesRegex(ValueError, "Beam-1.0"):
                lines.write_lines([{"item_id": "b"}], _Client("baseten", "zai-org/GLM-5.3"), read_json(PROMPTS_PATH),
                                  settings, path)


class StrengthGuide(unittest.TestCase):
    ITEM = {"item_id": "x", "messages": [{}, {"content": "NOTE"}],
            "noted": [["stress", "strong", "A"], ["guilt", "moderate", "A"], ["shame", "strong", "A"]]}
    GUIDE = {"per_note": True, "intro": "INTRO", "words": {"slight": "S", "moderate": "M", "strong": "G"}}

    def test_without_a_per_note_guide_the_writer_sees_the_note_alone(self):
        self.assertEqual(lines.writer_note(self.ITEM, read_json(PROMPTS_PATH)), "NOTE")
        self.assertEqual(lines.writer_note(self.ITEM, {"strength_guide": dict(self.GUIDE, per_note=False)}), "NOTE")

    def test_a_note_sees_only_its_own_words_in_order(self):
        self.assertEqual(lines.writer_note(self.ITEM, {"strength_guide": self.GUIDE}),
                         "NOTE\n\nINTRO\nstrong: G\nmoderate: M")
        calm = dict(self.ITEM, noted=[])
        self.assertEqual(lines.writer_note(calm, {"strength_guide": self.GUIDE}), "NOTE")

    def test_the_writer_prompt_names_no_feeling(self):
        import re
        fs = read_json(FILTER_PATH)
        low = read_json(PROMPTS_PATH)["write_system"].lower()
        nouns = [n for ns in fs["feeling_nouns"].values() for n in ns]
        self.assertEqual([n for n in nouns if re.search(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", low)], [])


class RunReportNamesBoth(unittest.TestCase):
    def test_drafters_and_writer(self):
        bank = {"provenance": {"template": {"source": "Baseten: reflection/Beam-1.0"},
                               "kinds": {"source": "Baseten: reflection/Beam-1.0"},
                               "template_repairs": [{"source": "Nebius Token Factory: reflection/beam"}]}}
        self.assertEqual(build.bank_drafters([bank]),
                         ["Baseten: reflection/Beam-1.0", "Nebius Token Factory: reflection/beam"])
        settings = resolve_teacher(read_json(SETTINGS_PATH))
        text = build.run_report_text([], settings, read_json(FILTER_PATH), load_values(), 0, False, "t",
                                     drafters=["Baseten: reflection/Beam-1.0"])
        self.assertIn("was drafted by Baseten: reflection/Beam-1.0.", text)
        self.assertIn("Lines: Baseten: zai-org/GLM-5.3 wrote", text)
        self.assertIn("Generated with: Baseten: reflection/Beam-1.0, Baseten: zai-org/GLM-5.3.", text)


if __name__ == "__main__":
    unittest.main()
