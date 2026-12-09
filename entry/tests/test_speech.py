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

    def test_an_ellipsis_fails(self):
        # msg_f88bd8d801bf: 15 rows of data-3 held one, though the writer prompt forbids it.
        for line in ("Well... I tried.", "Well. . . I tried.", "Well\u2026 I tried.", "...and then it broke."):
            self.assertEqual(speech.punctuation_problems(line), ["ellipsis"], line)
        self.assertEqual(speech.punctuation_problems("I tried. It broke."), [])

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

    def test_the_filter_drops_a_proverb_or_framed_saying(self):
        settings = read_json(FILTER_PATH)
        self.assertTrue(settings["plain"]["no_proverb_or_saying"])
        item = {"item_id": "x", "listener": "B", "noted": [], "messages": [{}, {"content": "Mind\nx"}]}
        values = load_values()
        for line in ("Well, a penny saved is a penny earned, and that customer learned it.",
                     "As they say, a name that sticks is a good name."):          # stock, then an invented saying
            self.assertIn("proverb_or_saying", flt.plain_problems(line, item, settings, values))
        self.assertNotIn("proverb_or_saying", flt.plain_problems("We need a stitch or two on that canvas.",
                                                                 item, settings, values))
        off = json.loads(json.dumps(settings))
        off["plain"]["no_proverb_or_saying"] = False
        self.assertNotIn("proverb_or_saying", flt.plain_problems("The early bird catches the worm.", item, off, values))

    def test_framed_sayings_and_their_limit(self):
        f = speech.proverb_flags
        for line in ("Hazel, you know what they say, a mended net holds twice the fish.",
                     "The saying holds: make do with a bad batch.",
                     "My old teacher used to say a finished piece is never finished."):
            self.assertTrue(f(line)["proverb_or_saying"], line)
        self.assertTrue(f("Where there is smoke there is fire, Della.")["stock_proverb"])
        # a bare "they say" passes: it reads the same as passing on news
        self.assertFalse(f("They say the storm is clearing by tonight.")["proverb_or_saying"])

    def test_feeling_word_groups_are_measured_apart(self):
        g = speech.feeling_word_groups
        self.assertEqual(g("I'm sorry, that one was my fault."), {"apology": True, "stated_feeling": False})
        self.assertEqual(g("I still feel bad about the canvas."), {"apology": False, "stated_feeling": True})
        self.assertEqual(g("I feel a little low about it."), {"apology": False, "stated_feeling": True})
        self.assertEqual(g("Glad you came by."), {"apology": False, "stated_feeling": True})
        self.assertEqual(g("The bread sold out by nine."), {"apology": False, "stated_feeling": False})
        # only the speaker's own feeling counts
        for line in ("I'm so glad you're here.", "We were proud of that loaf.", "Honestly, glad it's over.",
                     "I could not be prouder of what we pulled together.", "It makes me sad to see it."):
            self.assertTrue(g(line)["stated_feeling"], line)
        for line in ("You look happy.", "Is she upset about the stall?", "That's something to be proud of."):
            self.assertFalse(g(line)["stated_feeling"], line)

    def test_feeling_groups_are_switched_by_the_filter_settings(self):
        settings = read_json(FILTER_PATH)
        self.assertEqual(settings["plain"]["filter_feeling_groups"], ["stated_feeling"])   # the team lead's answer
        item = {"item_id": "x", "listener": "B", "noted": [], "messages": [{}, {"content": "Mind\nx"}]}
        values, line = load_values(), "I'm sorry, and I still feel bad about it."
        on = json.loads(json.dumps(settings))
        on["plain"]["filter_feeling_groups"] = []
        self.assertFalse({"apology", "stated_feeling"} & set(flt.plain_problems(line, item, on, values)))
        on["plain"]["filter_feeling_groups"] = ["stated_feeling"]
        got = flt.plain_problems(line, item, on, values)
        self.assertIn("stated_feeling", got)
        self.assertNotIn("apology", got)
        on["plain"]["filter_feeling_groups"] = ["apology", "stated_feeling"]
        self.assertTrue({"apology", "stated_feeling"} <= set(flt.plain_problems(line, item, on, values)))
        with self.assertRaises(ValueError):
            speech.feeling_group_problems(line, ["shame"])

    def test_the_build_refuses_a_row_in_a_dropped_feeling_group(self):
        rows = [{"item_id": "a", "messages": [{}, {}, {"content": "Sorry about the canvas."}]},
                {"item_id": "b", "messages": [{}, {}, {"content": "The bread sold out by nine."}]}]
        self.assertEqual(build.feeling_group_rows(rows, []), [])
        self.assertEqual(build.feeling_group_rows(rows, ["stated_feeling"]), [])
        self.assertEqual(build.feeling_group_rows(rows, ["apology"]),
                         ["1 rows use a dropped feeling-word group ['apology'] (first ['a'])"])

    def test_narration_is_retelling_from_the_outside(self):
        item = {"listener": "Fiona Reed"}
        self.assertTrue(speech.narrates("Lucas Vane shouted an insult in the street.", item))
        self.assertTrue(speech.narrates("Fiona, Ida's voice carried all the way down the street.", item))
        self.assertTrue(speech.narrates("She came in without a word, and that was nice to see.", item))
        self.assertFalse(speech.narrates("Lucas Vane shouted an insult, and I want it stopped.", item))  # the speaker
        self.assertFalse(speech.narrates("Fiona stayed late again, thank you.", item))                  # the listener
        self.assertFalse(speech.narrates("Can someone fix the vent before the rain?", item))

    def test_label_lines_fail_a_proverb(self):
        item = {"item_id": "x", "listener": "Fiona Reed", "noted": [], "messages": [{}, {"content": "Say one line."}]}
        self.assertEqual(speech.line_problems("Fiona, the early bird catches the worm.", item), ["proverb_or_saying"])
        self.assertEqual(speech.line_problems("Fiona, the bus left early.", item), [])

    def test_the_build_refuses_a_row_with_a_proverb(self):
        good = {"item_id": "a", "messages": [{}, {}, {"content": "I'll take it."}]}
        bad = {"item_id": "b", "messages": [{}, {}, {"content": "Every cloud has a silver lining, I suppose."}]}
        self.assertEqual(build.proverb_rows([good]), [])
        self.assertEqual(build.proverb_rows([good, bad]), ["1 rows quote a proverb or frame a saying (first ['b'])"])

    def test_the_build_refuses_a_row_with_a_dash(self):
        good = {"item_id": "a", "messages": [{}, {}, {"content": "I'll take it."}]}
        bad = {"item_id": "b", "messages": [{}, {}, {"content": "I'll take it — fine."}]}
        self.assertEqual(build.punctuation_rows([good]), [])
        self.assertEqual(build.punctuation_rows([good, bad]), ["1 rows hold a dash, a semicolon or an ellipsis (first ['b'])"])


class StatedFeeling(unittest.TestCase):
    """msg_f88bd8d801bf: 14 rows of data-3 used a word for a feeling their note states (pressure 8, shame forms 6)."""
    ITEM = {"item_id": "x", "listener": "Ida Moss", "noted": [["stress", "strong", "Ida Moss"], ["shame", "mild", None]],
            "messages": [{}, {"content": "Feel\nstrong pressure aimed at Ida Moss\nmild shame aimed at no one in particular"
                                         "\n\nSay exactly one line out loud to Ida Moss."}]}

    def nouns(self):
        return read_json(FILTER_PATH)["feeling_nouns"]

    def test_each_miss_in_data_3_is_caught(self):
        for line, word in (("There's some pressure on us to keep pace.", "pressure"),
                           ("Now the pressure's on me to sand it out.", "pressure"),
                           ("I feel pressured to match it again.", "pressured"),
                           ("That shames me more than the stain does.", "shames"),
                           ("It shames me that a wrong bottle reached a customer.", "shames"),
                           ("I was shamed in front of everyone.", "shamed"),
                           ("I'm ashamed of the stain.", "ashamed")):
            self.assertEqual(speech.stated_feeling_words(line, self.ITEM, self.nouns()), [word], line)

    def test_inflected_forms_of_the_word_lists_are_caught(self):
        # The rebuild found these in data-3's rows beyond the first count: grieves (6), joys, angrier.
        nouns = self.nouns()
        sad = {"noted": [["sadness", "mild", None]], "messages": [{}, {"content": "Feel\nmild sorrow aimed at no one"}]}
        self.assertEqual(speech.stated_feeling_words("It grieves me to see it.", sad, nouns), ["grieves"])
        happy = {"noted": [["happiness", "mild", None]],
                 "messages": [{}, {"content": "Feel\nmild sense of joy aimed at no one"}]}
        self.assertEqual(speech.stated_feeling_words("One of the small joys of the job.", happy, nouns), ["joys"])
        cross = {"noted": [["irritation", "strong", None]],
                 "messages": [{}, {"content": "Feel\nstrong annoyance aimed at no one"}]}
        self.assertEqual(speech.stated_feeling_words("I've never been angrier at a cart.", cross, nouns), ["angrier"])

    def test_other_words_pass(self):
        for line in ("Press the dough flat.", "It was a sham sale.", "Pass me the pressing iron."):
            self.assertEqual(speech.stated_feeling_words(line, self.ITEM, self.nouns()), [], line)
        # A feeling the note does not state is not checked.
        self.assertEqual(speech.stated_feeling_words("I'm proud of it.", self.ITEM, self.nouns()), [])

    def test_the_phrase_word_comes_from_the_note(self):
        self.assertEqual(speech.note_feel_heads(self.ITEM), ["pressure", "shame"])
        joy = {"noted": [["happiness", "mild", None]],
               "messages": [{}, {"content": "Feel\nmild sense of joy aimed at no one in particular"}]}
        self.assertEqual(speech.note_feel_heads(joy), ["joy"])
        self.assertEqual(speech.note_feel_heads({"noted": [], "messages": [{}, {"content": "Feel\nThe speaker feels "
                                                                                          "nothing in particular."}]}), [])

    def test_the_filter_and_the_build_refuse_it(self):
        settings = read_json(FILTER_PATH)
        self.assertIn("names_a_stated_feeling",
                      flt.plain_problems("The pressure got to me.", self.ITEM, settings, load_values()))
        row = dict(self.ITEM, messages=self.ITEM["messages"] + [{"content": "It shames me."}])
        self.assertEqual(build.stated_feeling_rows([row], settings["feeling_nouns"]),
                         ["1 rows name a feeling their note states (first ['x'])"])
        row["messages"] = self.ITEM["messages"] + [{"content": "I should have checked the bottle."}]
        self.assertEqual(build.stated_feeling_rows([row], settings["feeling_nouns"]), [])


class Recheck(unittest.TestCase):
    """A check added after the filter ran: the build applies the plain checks again to the recorded decisions and
    takes the next passing candidate, with no new read."""

    def test_the_next_candidate_takes_over(self):
        settings = read_json(FILTER_PATH)
        item = dict(StatedFeeling.ITEM, item_id="s1")
        base = {"item_id": "s1", "feeling": "stress", "note_word": "strong", "kind": "single", "filter_word": "strong",
                "passes": True, "plain": []}
        decisions = [dict(base, candidate=0, line="Well... the pressure is on."),
                     dict(base, candidate=1, line="The cart is late again and I cannot keep up."),
                     dict(base, candidate=2, line="x", plain=["too_long"], passes=False, filter_word=None)]
        out, counts = flt.recheck(decisions, [item], settings, load_values())
        self.assertEqual(counts, {"ellipsis": 1, "names_a_stated_feeling": 1})
        self.assertFalse(out[0]["passes"])
        self.assertTrue(out[0]["rechecked"])
        self.assertEqual(out[0]["filter_word"], "strong")
        self.assertEqual(out[2], decisions[2])
        kept = flt.select([item], out, dict(settings, keep_per_item=1))
        self.assertEqual([k[1] for k in kept], ["The cart is late again and I cannot keep up."])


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


class PhraseCap(unittest.TestCase):
    """filter.select with phrase_cap: a phrase the note does not contain may appear in at most max_lines kept lines."""

    def item(self, iid, note="Feel\nstrong guilt aimed at no one in particular\n\nMind\nThe cart was late.", **kw):
        return dict({"item_id": iid, "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": note}]},
                    **kw)

    def dec(self, iid, cand, line, word="strong", passes=True):
        return {"item_id": iid, "candidate": cand, "line": line, "passes": passes, "filter_word": word}

    def settings(self, k):
        return {"keep_per_item": 1, "phrase_cap": {"words": 4, "max_lines": k}}

    def test_off_by_default(self):
        items = [self.item(f"i{i}") for i in range(3)]
        decs = [self.dec(f"i{i}", 0, "I keep thinking about it.") for i in range(3)]
        self.assertEqual(len(flt.select(items, decs, {"keep_per_item": 1})), 3)

    def test_next_candidate_then_left_out(self):
        items = [self.item(f"i{i}") for i in range(4)]
        decs = [self.dec(f"i{i}", 0, f"I keep thinking about it, {w}.") for i, w in enumerate(["one", "two", "three", "four"])]
        decs.append(self.dec("i2", 1, "The cart came late and it is on me."))
        kept = flt.select(items, decs, self.settings(2))
        self.assertEqual([(k[0]["item_id"], k[1]) for k in kept],
                         [("i0", "I keep thinking about it, one."), ("i1", "I keep thinking about it, two."),
                          ("i2", "The cart came late and it is on me.")])

    def test_phrases_from_the_note_are_free(self):
        items = [self.item(f"i{i}") for i in range(3)]
        decs = [self.dec(f"i{i}", 0, "Well, the cart was late.") for i in range(3)]
        self.assertEqual(flt.new_phrases("Well, the cart was late.", items[0], 4), {("well", "the", "cart", "was")})
        self.assertEqual(len(flt.select(items, decs, self.settings(1))), 1)
        decs = [self.dec(f"i{i}", 0, "The cart was late.") for i in range(3)]
        self.assertEqual(len(flt.select(items, decs, self.settings(1))), 3)

    def test_a_pair_counts_both_lines(self):
        lo = self.item("p-lo", pair_id="p", pair_side="low")
        hi = self.item("p-hi", pair_id="p", pair_side="high")
        decs = [self.dec("p-lo", 0, "I keep thinking about it.", "mild"), self.dec("p-hi", 0, "I keep thinking about it all.")]
        self.assertEqual(flt.select([lo, hi], decs, self.settings(1)), [])
        self.assertEqual(len(flt.select([lo, hi], decs, self.settings(2))), 2)
