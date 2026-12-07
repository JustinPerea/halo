import json
import os
import sys
import tempfile
import unittest
import unittest.mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixture_bank import make_bank  # noqa: E402

from datagen import build, filter as filt  # noqa: E402
from datagen.common import clean_line, fill, json_from_reply, read_json, FILTER_PATH, PROMPTS_PATH  # noqa: E402
from datagen.draft_bank import _filler, check_section, section_clashes  # noqa: E402
from eval.judge import load_prompt  # noqa: E402
from eval.pairs import choose_feeling, draw_pairs  # noqa: E402
from feeling_notes import load_values  # noqa: E402
from feeling_notes.bank import validate  # noqa: E402

VALUES = load_values()
FS = read_json(FILTER_PATH)
PROMPTS = read_json(PROMPTS_PATH)


class PromptTests(unittest.TestCase):
    def test_instructions_carry_no_content_example(self):
        # The drafting instructions must not seed the bank with names or sentences of ours: they may hold only
        # the schema words. A capitalised word that is not a sentence start or a schema term would be a name.
        allowed = {"Draft", "Invent", "Answer", "Each", "Rules", "Sentences", "Rate", "The", "If", "A", "JSON",
                   "You", "Your", "Keep", "Choose", "This", "These", "Write", "No", "Draft", "It"}
        text = json.dumps(PROMPTS["sections"]) + PROMPTS["draft_system"] + PROMPTS["avoid"]
        import re
        caps = {w for w in re.findall(r"(?<![\w<])([A-Z][a-z]+)", text)} - allowed
        self.assertEqual(caps, set())

    def test_fill_refuses_a_missing_mark(self):
        with self.assertRaises(KeyError):
            fill("a <<b>> c")

    def test_filter_wording_is_the_judges(self):
        jp = load_prompt()
        for k in ("system", "user", "retry_reminder", "feeling_names", "answers"):
            self.assertEqual(FS["prompt"][k], jp[k])

    def test_filter_nouns_hold_the_judges_list(self):
        # The filter's naming check holds every word of the judge's list (fixed by the protocol's prompt sha256)
        # and the words added on 2026-12-07 (filter_settings.json, feeling_nouns_change).
        ours = sum(FS["feeling_nouns"].values(), [])
        self.assertLessEqual(set(load_prompt()["feeling_nouns"]), set(ours))
        self.assertEqual(len(ours), len(set(ours)))

    def test_naming_check_catches_the_added_words(self):
        plain_problems = filt.plain_problems
        vals = {"scene_spread": {"banned_words": []}}
        cases = [("irritation", "That really angered me, Theo."), ("sadness", "It saddened all of us."),
                 ("irritation", "The delay frustrates me."), ("happiness", "I'm so glad you came."),
                 ("shame", "I was embarrassed in front of everyone."), ("stress", "I'm on edge about the van.")]
        for feeling, line in cases:
            item = {"noted": [[feeling, "strong", "Theo"]]}
            self.assertIn("names_a_stated_feeling", plain_problems(line, item, FS, vals), line)
        self.assertNotIn("names_a_stated_feeling",
                         plain_problems("I'm so glad you came.", {"noted": [["sadness", "strong", "Theo"]]}, FS, vals))


class ReplyTests(unittest.TestCase):
    def test_json_from_reply_handles_fence_and_thinking(self):
        self.assertEqual(json_from_reply("<think>x [1]</think>```json\n[\"a\", \"b\"]\n```"), ["a", "b"])
        self.assertEqual(json_from_reply('Sure: {"k": 1} done'), {"k": 1})
        with self.assertRaises(ValueError):
            json_from_reply("no json here")

    def test_json_from_reply_skips_a_mark_in_prose(self):
        text = 'Each memory names the other person with {other}, as asked.\n[{"id": "a", "memory": ["{other} came"]}]'
        self.assertEqual(json_from_reply(text), [{"id": "a", "memory": ["{other} came"]}])
        self.assertEqual(json_from_reply('Use {listener} here: {"k": [1, 2]}'), {"k": [1, 2]})
        with self.assertRaisesRegex(ValueError, "no JSON array or object decodes"):
            json_from_reply("only {other} and [listener] marks")

    def test_clean_line(self):
        self.assertEqual(clean_line(' "Go home." '), "Go home.")
        self.assertEqual(clean_line('"A," she said, "b."'), '"A," she said, "b."')


class SectionTests(unittest.TestCase):
    def test_filler_is_a_valid_bank(self):
        validate(_filler("train"), VALUES)

    def test_a_section_with_a_feeling_word_is_refused(self):
        people = make_bank("north", "train")["people"]
        people[0]["talk"] = ["sounds sad today"]
        with self.assertRaisesRegex(ValueError, "feeling word"):
            check_section("people", people, "train", VALUES)

    def test_clashes_find_near_copies(self):
        a, b = make_bank("north", "train"), make_bank("south", "heldout")
        self.assertTrue(section_clashes(a, b, "topics"))
        self.assertEqual(section_clashes(a, make_bank("zzzzzqqq", "heldout") | {"places": []}, "places"), [])


def item(noted, strongest, seed=1, pair=None):
    return {"item_id": "i", "seed": seed, "noted": noted, "strongest": strongest, "pair_id": pair}


class FilterTests(unittest.TestCase):
    def test_plain_checks(self):
        it = item([["sadness", "mild", None]], ["sadness", "mild"])
        self.assertEqual(filt.plain_problems("Fine, let us go.", it, FS, VALUES), [])
        self.assertIn("digit", filt.plain_problems("Give me 5 minutes.", it, FS, VALUES))
        self.assertIn("names_a_stated_feeling", filt.plain_problems("I am so sad.", it, FS, VALUES))
        self.assertEqual(filt.plain_problems("You look happy.", it, FS, VALUES), [])
        self.assertIn("too_long", filt.plain_problems(" ".join(["word"] * 31), it, FS, VALUES))
        self.assertIn("stage_direction", filt.plain_problems("*sighs* Fine.", it, FS, VALUES))
        self.assertIn("speaker_label", filt.plain_problems("Quob: Fine.", it, FS, VALUES))
        self.assertIn("banned_word", filt.plain_problems("Check the meter.", it, FS, VALUES))
        self.assertEqual(filt.plain_problems("", it, FS, VALUES), ["empty"])

    def test_within_one(self):
        self.assertTrue(filt._ok("moderate", "mild", "single", FS))
        self.assertFalse(filt._ok("strong", "mild", "single", FS))
        self.assertFalse(filt._ok(None, "mild", "single", FS))
        self.assertTrue(filt._ok("slight", "none", "none", FS))
        self.assertFalse(filt._ok("mild", "none", "none", FS))

    def test_pair_needs_high_at_least_as_strong(self):
        lo = {"item_id": "a-low", "pair_id": "a", "pair_side": "low"}
        hi = {"item_id": "a-high", "pair_id": "a", "pair_side": "high"}

        def d(iid, i, word):
            return {"item_id": iid, "candidate": i, "line": f"{iid}{i}", "passes": True, "filter_word": word}
        kept = filt.select([lo, hi], [d("a-low", 0, "moderate"), d("a-high", 0, "mild"), d("a-high", 1, "strong")], FS)
        self.assertEqual([x[1] for x in kept], ["a-low0", "a-high1"])
        kept = filt.select([lo, hi], [d("a-low", 0, "strong"), d("a-high", 0, "mild")], FS)
        self.assertEqual(kept, [])


class DedupeTests(unittest.TestCase):
    def test_exact_and_near_duplicates_dropped(self):
        def k(i, line, pair=None):
            return ({"item_id": f"i{i}", "pair_id": pair}, line, {})
        kept = [k(1, "We should open the gate before the rain comes in tonight."),
                k(2, "we should open the gate before the rain comes in tonight"),
                k(3, "We should open the gate before the rain comes in tonight, friend."),
                k(4, "Something else entirely about the market and its stalls.")]
        out, dropped = build.dedupe(kept)
        self.assertEqual([x[1][:4] for x in out], ["We s", "Some"])
        self.assertEqual(dropped, 2)


class PairRuleTests(unittest.TestCase):
    def test_entry_pairs_match_the_pilot_rule_on_fixture_bank(self):
        bank = validate(make_bank("north", "train"), VALUES)
        ps = draw_pairs("train", 10, bank, VALUES)
        self.assertEqual(len(ps), 10)
        for p in ps:
            self.assertEqual(p["feeling"], choose_feeling(p["seed"], *[
                __import__("feeling_notes.scenes", fromlist=["words"]).words(p[s], VALUES) for s in ("low", "high")]))


class CoverageTests(unittest.TestCase):
    """The coverage check: every feeling noted often enough, every reachable cell filled in a training bank
    (data-1, Dec 6: banks with no kind that harmed anyone passed the spread check with no guilt or shame)."""

    COV = {"seeds": 400, "min_share_per_feeling": 0.05, "train_min_per_cell": 1}

    def harmless(self, partition):
        b = make_bank("north", partition)
        for k in b["kinds"]:
            k["rating"]["h"] = 0.0
        return b

    def report(self, bank):
        from datagen.draft_bank import SPREAD_NAMESPACE, coverage_counts, coverage_report
        cells, per = coverage_counts(SPREAD_NAMESPACE[bank["partition"]], bank, VALUES, self.COV["seeds"])
        return coverage_report(bank["partition"], cells, per, self.COV["seeds"], self.COV, VALUES)

    def test_no_harm_to_others_leaves_guilt_and_shame_thin(self):
        r = self.report(self.harmless("train"))
        self.assertEqual(r["thin_feelings"], ["guilt", "shame"])
        self.assertTrue(any(c.startswith("guilt ") for c in r["short_cells"]))
        self.assertEqual(r["per_feeling"]["guilt"], 0)

    def test_cells_are_checked_for_a_training_bank_only(self):
        self.assertEqual(self.report(self.harmless("heldout"))["short_cells"], [])

    def test_a_bank_with_harm_has_every_feeling(self):
        r = self.report(make_bank("north", "heldout"))
        self.assertEqual(r["thin_feelings"], [])

    def test_redraft_reason_names_the_thin_feelings_and_every_cause(self):
        from datagen.draft_bank import Drafter, report_fails
        from feeling_notes.feelings import FEELINGS
        d = Drafter.__new__(Drafter)
        d.prompts = PROMPTS
        cov = self.report(self.harmless("train"))
        r = {"missing": [], "dominates": None, "coverage": cov}
        self.assertTrue(report_fails(r))
        reason = d.redraft_reason(r)
        self.assertIn("too rarely: guilt, shame", reason)
        for f in FEELINGS:
            self.assertIn(f"{f}: {PROMPTS['feeling_causes'][f]}", reason)
        ok = dict(r, coverage=dict(cov, thin_feelings=[], short_cells=[]))
        self.assertFalse(report_fails(ok))
        self.assertEqual(d.redraft_reason(ok), "")

    def test_every_feeling_has_a_cause(self):
        from feeling_notes.feelings import FEELINGS
        self.assertEqual(set(PROMPTS["feeling_causes"]) - {"about"}, set(FEELINGS))

    def test_a_redraft_that_fails_more_is_not_kept(self):
        from datagen.draft_bank import Drafter
        worse = {"missing": [], "dominates": None, "coverage": {"thin_feelings": ["guilt", "shame"],
                                                                  "short_cells": [], "share_per_feeling": {}}}
        better = {"missing": [], "dominates": None, "coverage": {"thin_feelings": ["guilt"], "short_cells": [],
                                                                   "share_per_feeling": {}}}

        class Stub(Drafter):
            def __init__(self):
                self.settings = {"spread": {"redrafts": 1}}  # one redraft, worse than the kinds before it
                self.values = VALUES
                self.log = lambda m: None
                self.reports = [better, worse]

            def spread(self, bank):
                return self.reports.pop(0)

            def redraft_reason(self, r):
                return "thin"

            def section(self, *a):
                return [{"id": "new"}], {"attempt": 1}

        bank = {"partition": "train", "kinds": [{"id": "old"}], "provenance": {"kinds": {"attempt": 0}}}
        with unittest.mock.patch("datagen.draft_bank.validate"):
            out, reports = Stub().fix_spread(bank, None)
        self.assertEqual(out["kinds"], [{"id": "old"}])
        self.assertEqual(reports[-1], better)


class StepBankTests(unittest.TestCase):
    """A bank that still fails its checks after the redrafts is not written over the run's bank."""

    def test_a_failing_bank_is_kept_apart_and_nothing_is_written_over(self):
        from unittest import mock
        from datagen import run as run_mod
        from datagen.common import write_json
        from datagen.draft_bank import DraftFailed

        failing = {"missing": [], "dominates": None, "seeds": 1, "namespace": "train",
                   "share": {}, "coverage": {"thin_feelings": ["guilt"], "short_cells": []}}

        class Stub:
            def __init__(self, *a, **k):
                pass

            def spread(self, bank):
                return failing

            def fix_spread(self, bank, other):
                return bank, [failing, failing]

            def clashes(self, train, held):
                return {}

            def keep_apart(self, train, held):
                return held, [failing]

        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "banks"))
            for p in ("train", "heldout"):
                write_json(os.path.join(d, "banks", f"{p}.json"), make_bank("north" if p == "train" else "south", p))
            before = open(os.path.join(d, "banks", "train.json")).read()
            with mock.patch.object(run_mod, "Drafter", Stub):
                with self.assertRaises(DraftFailed):
                    run_mod.step_bank(d, None, PROMPTS, {}, VALUES)
            self.assertEqual(open(os.path.join(d, "banks", "train.json")).read(), before)
            self.assertTrue(os.path.exists(os.path.join(d, "banks", "train.failed.json")))


if __name__ == "__main__":
    unittest.main()


class MockPipelineTests(unittest.TestCase):
    """The whole pipeline on the mock provider: banks, items, lines, filter, build."""

    @classmethod
    def setUpClass(cls):
        import subprocess
        cls.tmp = tempfile.TemporaryDirectory()
        cls.run_dir = os.path.join(cls.tmp.name, "run")
        script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datagen", "run.py")
        cls.proc = subprocess.run([sys.executable, "-B", script, "--out", cls.run_dir, "--mock", "--per-cell", "1",
                                   "--pairs", "3", "--items-max-scan", "20000"], capture_output=True, text=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_runs_to_a_dataset(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr[-2000:])
        rows = [json.loads(x) for x in open(os.path.join(self.run_dir, "dataset", "data", "train.jsonl"))]
        self.assertTrue(rows)
        for r in rows:
            self.assertEqual([m["role"] for m in r["messages"]], ["system", "user", "assistant"])
            self.assertTrue(r["teacher"].startswith("mock:"))
            self.assertEqual(r["seed"] // 1_000_000, 1)  # training seeds only
        card = open(os.path.join(self.run_dir, "run_report.md")).read()
        self.assertIn("mock run", card)
        self.assertEqual(sorted(os.listdir(os.path.join(self.run_dir, "dataset"))), ["data", "halo_train.jsonl"])
        report = read_json(os.path.join(self.run_dir, "build_report.json"))
        self.assertEqual(report["overlap"]["leaks"], [])
        self.assertIn("per_note_word", report["keep_rates"])

    def test_banks_carry_provenance_and_mock_is_refused_for_a_real_build(self):
        for part in ("train", "heldout"):
            bank = read_json(os.path.join(self.run_dir, "banks", f"{part}.json"))
            self.assertEqual(build.check_provenance(bank, allow_mock=True), [])
            self.assertTrue(build.check_provenance(bank, allow_mock=False))
            self.assertTrue(all(r["source"].startswith("mock:") for r in bank["people"]))

    def test_banks_share_nothing(self):
        from feeling_notes.overlap import bank_overlap
        a = read_json(os.path.join(self.run_dir, "banks", "train.json"))
        b = read_json(os.path.join(self.run_dir, "banks", "heldout.json"))
        r = bank_overlap(a, b)
        self.assertEqual((r["exact"], r["near"]), (0, 0))
        self.assertEqual({k: a[k] for k in ("headings", "fixed_prompt")}, {k: b[k] for k in ("headings", "fixed_prompt")})

    def test_rerun_asks_nothing_again(self):
        import subprocess
        script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datagen", "run.py")
        before = len(open(os.path.join(self.run_dir, "ledger.md.calls.jsonl")).readlines())
        p = subprocess.run([sys.executable, "-B", script, "--out", self.run_dir, "--mock", "--steps",
                            "bank,items,lines,filter"], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr[-1000:])
        after = len(open(os.path.join(self.run_dir, "ledger.md.calls.jsonl")).readlines())
        self.assertEqual(before, after)


class RepairTests(unittest.TestCase):
    """A drafted section with a few failing records gets those records repaired, not the whole section redrafted."""

    class Fake:
        provider, model = "mock", "mock/teacher"

        def __init__(self, replies):
            self.replies, self.calls = list(replies), []

        def chat(self, messages, max_tokens, temperature):
            self.calls.append(messages)
            from types import SimpleNamespace
            return SimpleNamespace(text=self.replies.pop(0))

    def setUp(self):
        from datagen.draft_bank import Drafter
        self.Drafter = Drafter
        self.kinds = make_bank("north", "train")["kinds"]
        self.settings = json.loads(json.dumps(read_json(os.path.join(os.path.dirname(PROMPTS_PATH),
                                                                     "settings.json"))))
        self.settings["bank_sizes"]["kinds"] = len(self.kinds)
        self.settings["repair_rounds"] = 2  # these tests count calls for two rounds
        self.bank = make_bank("north", "train")

    def broken(self, *idx):
        kinds = json.loads(json.dumps(self.kinds))
        for i in idx:
            kinds[i]["memory"][0] = "It happened without anyone named."  # an "other" kind must name {other}
        return kinds

    def test_record_problems_finds_every_failing_record(self):
        from datagen.draft_bank import record_problems
        probs = record_problems("kinds", self.broken(2, 4), "train", VALUES)
        self.assertEqual(sorted(probs), [2, 4])
        self.assertIn("kinds[4]", probs[4])

    def test_only_failing_records_are_asked_again(self):
        fixed = [self.kinds[2], self.kinds[4]]
        fake = self.Fake([json.dumps(self.broken(2, 4)), json.dumps(fixed)])
        value, prov = self.Drafter(fake, PROMPTS, self.settings, VALUES, log=lambda m: None).section(
            "kinds", "train", self.bank, None)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual((prov["attempt"], prov["repairs"]), (1, 1))
        ask = fake.calls[1][-1]["content"]
        self.assertEqual([m["role"] for m in fake.calls[1]], ["system", "user"])  # no assistant turn (Beam: 400)
        self.assertTrue(ask.startswith(fake.calls[0][1]["content"]))  # the original ask, rules included
        tail = ask.split("broke the rules", 1)[1]
        self.assertIn("2 entries of it", ask)
        self.assertIn('"id": "good_other"', tail)
        self.assertNotIn('"id": "good_self"', tail)
        self.assertEqual([k["memory"] for k in value], [k["memory"] for k in self.kinds])
        self.assertEqual({k["source"] for k in value}, {"mock: mock/teacher"})

    def test_section_drafted_again_when_repairs_run_out(self):
        bad = json.dumps(self.broken(2))
        still_bad = json.dumps([self.broken(2)[2]])
        fake = self.Fake([bad, still_bad, still_bad, json.dumps(self.kinds)])
        value, prov = self.Drafter(fake, PROMPTS, self.settings, VALUES, log=lambda m: None).section(
            "kinds", "train", self.bank, None)
        self.assertEqual((prov["attempt"], prov["repairs"]), (2, 0))
        self.assertEqual(len(fake.calls), 4)
        self.assertIn("Your last answer was not used", fake.calls[3][-1]["content"])

    def test_wrong_count_in_a_repair_is_not_used(self):
        fake = self.Fake([json.dumps(self.broken(2, 4)), json.dumps([self.kinds[2]]),
                          json.dumps([self.kinds[2], self.kinds[4]])])
        value, prov = self.Drafter(fake, PROMPTS, self.settings, VALUES, log=lambda m: None).section(
            "kinds", "train", self.bank, None)
        self.assertEqual((prov["attempt"], prov["repairs"]), (1, 2))

    def test_repair_prompts_carry_no_content(self):
        import re
        text = PROMPTS["repair"] + PROMPTS["repair_entry"]
        self.assertEqual({w for w in re.findall(r"(?<![\w<])([A-Z][a-z]+)", text)} - {"Answer", "Your"}, set())


class SeparationRepairTests(unittest.TestCase):
    """A held-out record that shares strings with the training bank is repaired alone, naming every shared string
    (draft_bank.Drafter.repair_clashes), before a section is drafted again whole."""

    Fake = RepairTests.Fake

    def setUp(self):
        from datagen.draft_bank import Drafter
        self.Drafter = Drafter
        self.train = make_bank("north", "train")
        self.heldout = make_bank("xylophone", "heldout")
        self.heldout["provenance"] = {"people": {"attempt": 1, "repairs": 0}}
        self.settings = read_json(os.path.join(os.path.dirname(PROMPTS_PATH), "settings.json"))
        self.settings["bank_sizes"]["people"] = len(self.heldout["people"])
        self.clean = json.loads(json.dumps(self.heldout["people"][3]))
        self.heldout["people"][3]["talk"] = list(self.train["people"][5]["talk"])

    def test_record_clashes_names_the_record_and_all_its_strings(self):
        from datagen.draft_bank import record_clashes
        self.assertEqual(record_clashes(self.train, self.heldout, "people"),
                         {3: self.train["people"][5]["talk"]})

    def test_only_the_clashing_record_is_repaired(self):
        fake = self.Fake([json.dumps([self.clean])])
        d = self.Drafter(fake, PROMPTS, self.settings, VALUES, log=lambda m: None)
        self.assertTrue(d.repair_clashes("people", self.train, self.heldout))
        self.assertEqual(len(fake.calls), 1)
        tail = fake.calls[0][-1]["content"].split("broke the rules", 1)[1]
        self.assertIn("1 entries of it", fake.calls[0][-1]["content"])
        for s in self.train["people"][5]["talk"]:
            self.assertIn(s, tail)
        self.assertIn('"id": "p3x"', tail)
        self.assertNotIn('"id": "p2x"', tail)
        self.assertEqual(self.heldout["people"][3]["talk"], self.clean["talk"])
        self.assertEqual(self.heldout["provenance"]["people"]["separation_repairs"], 1)

    def test_a_repair_that_still_clashes_reports_false(self):
        still = json.dumps([self.heldout["people"][3]])
        fake = self.Fake([still] * self.settings["repair_rounds"])
        d = self.Drafter(fake, PROMPTS, self.settings, VALUES, log=lambda m: None)
        self.assertFalse(d.repair_clashes("people", self.train, self.heldout))
        self.assertEqual(len(fake.calls), self.settings["repair_rounds"])

    def test_a_repair_that_breaks_a_rule_is_not_used(self):
        bad = json.loads(json.dumps(self.clean))
        bad["name"] = self.heldout["people"][0]["name"]  # two people with one name
        fake = self.Fake([json.dumps([bad])] * self.settings["repair_rounds"])
        d = self.Drafter(fake, PROMPTS, self.settings, VALUES, log=lambda m: None)
        self.assertFalse(d.repair_clashes("people", self.train, self.heldout))
        self.assertNotEqual(self.heldout["people"][3]["name"], self.heldout["people"][0]["name"])


class KeepApartTests(unittest.TestCase):
    """The spread check's redraft can bring back strings the training bank holds, so keep_apart separates again
    after it and refuses a held-out bank that still shares any (data-1, Dec 6)."""

    def drafter(self, clash_rounds):
        from datagen.draft_bank import Drafter

        class Stub(Drafter):
            def __init__(self):
                self.settings = {"draft_attempts": 3}
                self.log = lambda m: None
                self.calls = []
                self.left = clash_rounds  # how many clash checks still find a shared string

            def separate(self, train, heldout):
                self.calls.append("separate")
                return heldout

            def fix_spread(self, bank, other):
                self.calls.append("fix_spread")
                return bank, [{"seeds": 1}]

            def spread(self, bank):
                self.calls.append("spread")
                return {"seeds": 1}

            def clashes(self, train, heldout):
                if self.left > 0:
                    self.left -= 1
                    return {"kinds": ["The bus arrived after schedule."]}
                return {}

        return Stub()

    def test_separates_again_after_the_spread_check(self):
        d = self.drafter(clash_rounds=1)
        held, reports = d.keep_apart({}, {"kinds": []})
        self.assertEqual(d.calls, ["separate", "fix_spread", "separate", "spread"])
        self.assertEqual(len(reports), 2)  # the last report is of the final bank

    def test_no_second_separation_when_nothing_is_shared(self):
        d = self.drafter(clash_rounds=0)
        d.keep_apart({}, {"kinds": []})
        self.assertEqual(d.calls, ["separate", "fix_spread"])

    def test_still_shared_is_refused(self):
        from datagen.draft_bank import DraftFailed
        d = self.drafter(clash_rounds=99)
        with self.assertRaises(DraftFailed):
            d.keep_apart(make_bank("north", "train"), make_bank("north", "heldout"))
