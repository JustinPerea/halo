import os
import re
from dataclasses import replace
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fixture_bank import ENTRY, make_bank  # noqa: E402

from feeling_notes import load_values, v1_values  # noqa: E402
from feeling_notes.bank import load_bank  # noqa: E402
from feeling_notes.feelings import FEELINGS, Event, Rating  # noqa: E402
from feeling_notes.words import BAND_ORDER  # noqa: E402
from feeling_notes.note import note_text, prompt_messages  # noqa: E402
from feeling_notes.rng import Draws  # noqa: E402
from feeling_notes.scenes import noted, pair_from_seed, scene_from_seed  # noqa: E402
from test_scenes import hand_scene  # noqa: E402

V = v1_values(load_values())  # these tests pin the v1 note (values.json "note" switches on v2)
BANK = make_bank("north", "pilot")
HEADS = list(BANK["headings"].values())
PILOT = os.path.join(os.path.dirname(ENTRY), "pilot", "bank_pilot.json")
BANNED = V["scene_spread"]["banned_words"]


def sections(text, bank=BANK):
    """{heading key: list of lines} read back from a note."""
    by_heading = {v: k for k, v in bank["headings"].items()}
    out, key = {}, None
    for block in text.split("\n\n"):
        lines = block.split("\n")
        key = by_heading[lines[0]]
        out[key] = lines[1:]
    return out


def clean(test, text):
    test.assertIsNone(re.search(r"\d", text), text)
    for w in BANNED:
        test.assertIsNone(re.search(r"(?<![A-Za-z])" + re.escape(w) + r"(?![A-Za-z])", text, re.I), (w, text))


class NoteTests(unittest.TestCase):
    def test_pinned_note(self):
        s = scene_from_seed(9000002, "pilot", BANK, V)
        self.assertEqual(note_text(s, BANK, V), "\n".join([
            "Believes", "north belief fourth about the north place first", "",
            "Wants", "north want fourth from Delia North", "",
            "Cares about", "north care third one", "north care third two", "",
            "Stands", "north stance fourth one", "",
            "Feels", "gentle strain aimed at no one", "gentle remorse at Evander North",
            "gentle sorrow aimed at no one", "faint disgrace at Evander North", "",
            "Talks", "north talk third one", "north talk third two", "",
            "Remembers", "A north thirteenth thing occurred with Evander North.",
            "A north eleventh thing occurred."]))

    def test_lines_follow_the_draw_paths(self):
        s = scene_from_seed(9000100, "pilot", BANK, V)
        d = Draws(9000100)
        got = sections(note_text(s, BANK, V))
        fill = {"listener": s.listener["name"], "place": s.place["text"]}
        self.assertEqual(got["believe"], [d.choice(s.topic["belief"], "note", "believe").format(**fill)])
        self.assertEqual(got["stand"], [d.choice(s.topic["stance"], "note", "stand").format(**fill)])
        self.assertEqual(got["want"], [d.choice(s.topic["want"], "note", "want").format(**fill)])
        self.assertTrue(1 <= len(got["care"]) <= 2 and set(got["care"]) <= set(s.speaker["cares"]))
        self.assertTrue(1 <= len(got["talk"]) <= 2 and set(got["talk"]) <= set(s.speaker["talk"]))

    def test_feel_section_hand_computed(self):
        ev = Event(0.0, "k", Rating(1.0, -1.0, 0.0, 1.0, 0.0, 0.0), "x")
        s = hand_scene([ev])
        self.assertEqual(sections(note_text(s, BANK, V))["feel"],
                         ["gentle vexation at Xavier", "gentle strain at Xavier"])

    def test_every_word_comes_from_the_bank(self):
        # The fixture's band words and feeling nouns differ from the internal ids, so a note that wrote an
        # id instead of the bank's word would show it.
        bad = set(BAND_ORDER) | set(FEELINGS)
        bad -= set(BANK["band_words"].values()) | set(BANK["feel_phrases"].values())
        checked = 0
        for seed in range(9000000, 9000300):
            feel = sections(note_text(scene_from_seed(seed, "pilot", BANK, V), BANK, V))["feel"]
            for line in feel:
                checked += 1
                self.assertFalse(set(line.split()) & bad, line)
        self.assertGreater(checked, 100)

    def test_empty_mind_uses_the_banks_sentence(self):
        s = scene_from_seed(9000001, "pilot", BANK, V)
        self.assertEqual(s.events, ())
        text = note_text(s, BANK, V)
        self.assertTrue(text.endswith("Remembers\n" + BANK["mind_none"]))
        other = dict(BANK, mind_none="A blank slate.")
        self.assertTrue(note_text(s, other, V).endswith("Remembers\nA blank slate."))

    def test_no_feeling_uses_the_none_sentence(self):
        s = scene_from_seed(9000001, "pilot", BANK, V)
        self.assertEqual(sections(note_text(s, BANK, V))["feel"], [BANK["feel_none"]])
        self.assertEqual(sections(note_text(s, BANK, V))["mind"], [BANK["mind_none"]])

    def test_mind_is_five_most_recent_first(self):
        s = scene_from_seed(9000000, "pilot", BANK, V)
        self.assertEqual(len(s.events), 6)
        mind = sections(note_text(s, BANK, V))["mind"]
        distinct = list(dict.fromkeys(reversed(s.memories)))
        self.assertEqual(mind, distinct[:5])
        self.assertEqual(mind[0], s.memories[-1])

    def test_mind_says_a_repeated_sentence_once(self):
        # A hand-built scene whose memories repeat: the note lists each sentence once, newest first, and
        # still fills up to five lines from older memories.
        base = scene_from_seed(9000000, "pilot", BANK, V)
        s = replace(base, memories=("a", "b", "b", "c", "d", "b", "e", "e"))
        self.assertEqual(sections(note_text(s, BANK, V))["mind"], ["e", "b", "d", "c", "a"])
        s = replace(base, memories=("a", "a", "a"))
        self.assertEqual(sections(note_text(s, BANK, V))["mind"], ["a"])

    def test_no_note_repeats_a_mind_line(self):
        for seed in range(9000000, 9000400):
            mind = sections(note_text(scene_from_seed(seed, "pilot", BANK, V), BANK, V))["mind"]
            self.assertEqual(len(mind), len(set(mind)), (seed, mind))

    def test_headings_follow_the_banks_order(self):
        b = make_bank("north", "pilot")
        b["headings"] = {k: b["headings"][k] for k in reversed(list(b["headings"]))}
        s = scene_from_seed(9000002, "pilot", b, V)
        firsts = [block.split("\n")[0] for block in note_text(s, b, V).split("\n\n")]
        self.assertEqual(firsts, list(b["headings"].values()))

    def test_prompt_messages(self):
        s = scene_from_seed(9000002, "pilot", BANK, V)
        m = prompt_messages(s, BANK, V)
        self.assertEqual(m[0], {"role": "system", "content": "Speak as the person in the note."})
        self.assertEqual(m[1], {"role": "user", "content": note_text(s, BANK, V) + "\n\nSay one thing to Delia North."})
        self.assertEqual(len(m), 2)

    def test_no_digit_or_banned_word_over_2000_seeds_fixture(self):
        for seed in range(9000000, 9002000):
            s = scene_from_seed(seed, "pilot", BANK, V)
            clean(self, "\n".join(m["content"] for m in prompt_messages(s, BANK, V)))

    @unittest.skipUnless(os.path.exists(PILOT), "pilot bank not present")
    def test_no_digit_or_banned_word_over_2000_seeds_pilot(self):
        bank = load_bank(PILOT, V)
        for seed in range(9000000, 9002000):
            s = scene_from_seed(seed, "pilot", bank, V)
            clean(self, "\n".join(m["content"] for m in prompt_messages(s, bank, V)))

    def test_pair_sides_share_every_heading_but_feel(self):
        checked = 0
        for seed in range(9000000, 9000150):
            pair = pair_from_seed(seed, "pilot", BANK, V)
            if pair is None:
                continue
            a, b = (sections(note_text(s, BANK, V)) for s in pair)
            for key in BANK["headings"]:
                if key == "feel":
                    self.assertNotEqual(a[key], b[key])
                else:
                    self.assertEqual(a[key], b[key], key)
            checked += 1
        self.assertGreater(checked, 20)

    def test_note_never_states_a_level(self):
        s = scene_from_seed(9000000, "pilot", BANK, V)
        self.assertEqual(len(noted(s, V)), 5)
        clean(self, note_text(s, BANK, V))


if __name__ == "__main__":
    unittest.main()
