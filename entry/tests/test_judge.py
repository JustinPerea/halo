import io
import json
import os
import re
import sys
import types
import unittest
import urllib.error
from unittest import mock

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)

from eval import judge  # noqa: E402

PROMPT = judge.load_prompt()


class ParseTests(unittest.TestCase):
    def check(self, text, expected):
        self.assertEqual(judge.parse(text, PROMPT), expected, text)

    def test_awkward_replies(self):
        self.check("Mild.", "mild")
        self.check("**strong**", "strong")
        self.check("none - the line is calm", "none")
        self.check("moderate to strong", None)
        self.check("I would say slight", "slight")
        self.check("", None)
        self.check("The feeling is not present", None)

    def test_same_band_twice_is_fine(self):
        self.check("mild, mild", "mild")

    def test_a_negated_word_is_not_the_answer(self):
        for text in ("not strong", "It isn't very strong", "It is not very strong",
                     "It doesn't show strong feeling", "It doesn\u2019t show strong feeling",
                     "I don't think it is strong", "It can't be called strong", "It wasn't strong",
                     "Neither none nor strong", "Not strong enough to be moderate", "Nothing strong here",
                     "It cannot be strong", "No strong feeling", "Without any strong feeling"):
            self.check(text, None)

    def test_a_shortened_not_is_read_with_any_apostrophe_mark(self):
        for mark in ("'", "\u2019", "\u2018", "\u02bc", "`", "\u00b4"):
            self.check(f"It isn{mark}t strong", None)
            self.check(f"It doesn{mark}t show strong feeling", None)
            self.check(f"It isn{mark}t strong, it is mild", "mild")

    def test_more_words_that_negate(self):
        for text in ("Nobody would call this strong", "Nowhere near strong", "Barely mild",
                     "Scarcely any strong feeling"):
            self.check(text, None)

    def test_a_negation_ends_at_a_dash_a_bracket_a_slash_or_but(self):
        self.check("No feeling - none", "none")
        self.check("No feeling \u2014 none", "none")
        self.check("No feeling\u2014none", "none")
        self.check("No emotion shown -> none", "none")
        self.check("No feeling (none)", "none")
        self.check("Not at all - none", "none")
        self.check("not strong but mild", "mild")
        self.check("not none but slight", "slight")
        self.check("Mild (not strong)", "mild")
        self.check("not strong / mild", "mild")
        # a hyphen inside a word is not a stop
        self.check("moderate-to-strong", None)
        self.check("not-strong", None)
        self.check("It is not-so-strong", None)

    def test_a_word_before_the_negation_in_the_same_stretch_is_not_the_answer(self):
        self.check("Strong irritation is not shown here. none", "none")
        self.check("Strong guilt isn't present. None", "none")
        self.check("Strong feeling is not shown", None)
        self.check("Mild not strong", None)

    def test_a_negation_ends_at_the_comma(self):
        self.check("Not strong, mild", "mild")
        self.check("Mild, not strong", "mild")
        self.check("No, mild", "mild")
        self.check("It is not none, it is slight", "slight")
        self.check("Strong, no doubt", "strong")
        self.check("None, not even slight", "none")

    def test_an_answer_in_an_earlier_sentence_stands(self):
        self.check("Mild. It is not strong", "mild")
        self.check("No. Strong.", "strong")
        self.check("It isn't mild. Strong", "strong")

    def test_adverb_spellings(self):
        self.check("Slightly.", "slight")

    def test_whole_words_only(self):
        self.check("nonetheless", None)
        self.check("strongest", None)

    def test_only_first_twelve_words_count(self):
        self.check("one two three four five six seven eight nine ten eleven twelve strong", None)
        self.check("one two three four five six seven eight nine ten eleven strong", "strong")
        self.check("mild " + "word " * 11 + "strong", "mild")

    def test_none_input(self):
        self.assertIsNone(judge.parse(None, PROMPT))

    def test_thinking_preamble(self):
        # a closed think block is ignored and the answer after it is read
        self.check("<think>\n\n</think>\n\nmild", "mild")
        self.check("<think>the line is not strong, maybe slight</think>moderate", "moderate")
        # a half-finished thought holds no answer, even if it mentions a band word
        self.check("<think>\nOkay, so the line says none", None)
        self.check("<think>\nOkay, so the line says none\n</think>\nstrong", "strong")
        self.check("<THINK>x</THINK> Slight", "slight")

    def test_negation(self):
        self.check("not strong", None)
        self.check("no strong feeling", None)
        self.check("isn't strong, just mild", "mild")
        self.check("never mild", None)
        self.check("not slight, mild", "mild")

    def test_answer_then_explanation(self):
        self.check("mild\nExplanation: strong sign", "mild")
        self.check("Mild. Strong words follow.", "mild")
        self.check("Answer: moderate", "moderate")
        self.check("none; a strong calm", "none")
        self.check("moderate to strong\nmild", None)
        self.check("The line is calm.\nnone", "none")


class PromptTests(unittest.TestCase):
    def test_every_band_has_spellings_and_every_feeling_a_name(self):
        self.assertEqual(tuple(PROMPT["answers"]), judge.BANDS)
        from feeling_notes.feelings import FEELINGS
        for f in FEELINGS:
            self.assertIn(f, PROMPT["feeling_names"])

    def test_messages_hold_line_and_feeling_only(self):
        msgs = judge.build_messages("Well, that went fine.", "irritation", PROMPT)
        self.assertEqual([m["role"] for m in msgs], ["system", "user"])
        self.assertIn("Well, that went fine.", msgs[1]["content"])
        self.assertIn(PROMPT["feeling_names"]["irritation"], msgs[1]["content"])
        self.assertNotIn("note", msgs[0]["content"].lower().replace("not", ""))

    def test_line_with_braces_is_kept(self):
        msgs = judge.build_messages("a {b} c", "guilt", PROMPT)
        self.assertIn("a {b} c", msgs[1]["content"])


class JudgeLinesTests(unittest.TestCase):
    def test_reads_replies_in_order(self):
        fb = judge.FakeBackend(["mild", "none", "Strong."])
        pairs = [{"line": "a", "feeling": "guilt"}] * 3
        out = judge.judge_lines(pairs, fb, PROMPT)
        self.assertEqual([o["band"] for o in out], ["mild", "none", "strong"])
        self.assertFalse(any(o["retried"] for o in out))
        self.assertEqual(fb.calls[0]["temperature"], 0)
        self.assertEqual(fb.calls[0]["max_new_tokens"], 8)

    def test_one_retry_with_reminder_is_recorded(self):
        fb = judge.FakeBackend(["hmm", "mild", "I am not sure", "strong"])
        pairs = [{"line": "a", "feeling": "guilt"}, {"line": "b", "feeling": "pride"}]
        # first pass: hmm, mild. retry pass for the first only: I am not sure
        out = judge.judge_lines(pairs, fb, PROMPT)
        self.assertEqual(out[1]["band"], "mild")
        self.assertTrue(out[0]["retried"])
        self.assertEqual(out[0]["retry_raw"], "I am not sure")
        self.assertIsNone(out[0]["band"])
        self.assertEqual(len(fb.calls), 3)
        self.assertEqual(fb.calls[2]["messages"][-1]["content"], PROMPT["retry_reminder"])
        first = fb.calls[0]["messages"]
        self.assertEqual(fb.calls[2]["messages"], first + [{"role": "assistant", "content": "hmm"},
                                                          {"role": "user", "content": PROMPT["retry_reminder"]}])
        self.assertEqual({(c["temperature"], c["max_new_tokens"]) for c in fb.calls}, {(0, 8)})

    def test_retry_can_rescue(self):
        fb = judge.FakeBackend(["??", "slight"])
        out = judge.judge_lines([{"line": "a", "feeling": "guilt"}], fb, PROMPT)
        self.assertEqual(out[0]["band"], "slight")
        self.assertTrue(out[0]["retried"])


def http_error(code):
    return urllib.error.HTTPError("http://h", code, "x", {}, io.BytesIO(b""))


class Resp:
    def __init__(self, content="none", usage=None):
        self.body = {"choices": [{"message": {"content": content}}]}
        if usage:
            self.body["usage"] = usage

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps(self.body).encode()


class OpenAIBackendTests(unittest.TestCase):
    def test_refuses_key_names_without_the_exact_prefix(self):
        for name in ("OPENAI_API_KEY", "HOME", "HALO", "HALOKEY", "Halo_K", "halo_k", "H", ""):
            with mock.patch.dict(os.environ, {name: "x"} if name else {}):
                with self.assertRaises(ValueError, msg=name):
                    judge.OpenAICompatibleBackend("http://h", "m", name)

    def test_accepts_halo_prefixed_key_name(self):
        with mock.patch.dict(os.environ, {"HALO_X": "k"}):
            judge.OpenAICompatibleBackend("http://h", "m", "HALO_X")

    def test_refuses_missing_key(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HALO_TEST_KEY", None)
            with self.assertRaises(ValueError):
                judge.OpenAICompatibleBackend("http://h", "m", "HALO_TEST_KEY")

    def make(self, backoff_seconds=0, **kw):
        with mock.patch.dict(os.environ, {"HALO_TEST_KEY": "k"}):
            return judge.OpenAICompatibleBackend("http://h/v1/", "m", "HALO_TEST_KEY",
                                                 backoff_seconds=backoff_seconds, **kw)

    def test_request_shape(self):
        b = self.make()
        conv = [{"role": "user", "content": "hi"}]
        with mock.patch("urllib.request.urlopen", return_value=Resp("mild")) as u:
            self.assertEqual(b.generate([conv], 8, 0), ["mild"])
        req = u.call_args[0][0]
        self.assertEqual(req.full_url, "http://h/v1/chat/completions")
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.get_header("Authorization"), "Bearer k")
        self.assertEqual(req.get_header("Content-type"), "application/json")
        self.assertEqual(json.loads(req.data), {"model": "m", "messages": conv, "max_tokens": 8, "temperature": 0})

    def test_counts_calls_and_tokens(self):
        b = self.make()
        usage = {"prompt_tokens": 10, "completion_tokens": 2}
        with mock.patch("urllib.request.urlopen", side_effect=[Resp("mild", usage)] * 2):
            self.assertEqual(b.generate([[{}], [{}]], 8, 0), ["mild", "mild"])
        self.assertEqual((b.calls, b.prompt_tokens, b.completion_tokens), (2, 20, 4))

    def test_max_calls_stops_before_the_next_request(self):
        b = self.make(max_calls=2)
        with mock.patch("urllib.request.urlopen", side_effect=[Resp("mild")] * 5) as u:
            with self.assertRaises(judge.CallLimitReached) as cm:
                b.generate([[{}]] * 3, 8, 0)
            self.assertEqual(u.call_count, 2)
        self.assertEqual(cm.exception.partial, ["mild", "mild"])
        self.assertEqual(b.calls, 2)

    def test_max_calls_counts_retried_requests(self):
        b = self.make(max_calls=3)
        seq = [http_error(429)] * 4 + [Resp("mild")] * 5
        with mock.patch("urllib.request.urlopen", side_effect=seq) as u:
            with self.assertRaises(judge.CallLimitReached):
                b.generate([[{}]] * 3, 8, 0)
            self.assertEqual(u.call_count, 3)
        self.assertEqual(b.calls, 3)

    def test_retries_on_429_then_succeeds_and_gives_up_on_400(self):
        b = self.make()
        with mock.patch("urllib.request.urlopen", side_effect=[http_error(429), http_error(503), Resp()]) as u:
            self.assertEqual(b._post({})["choices"][0]["message"]["content"], "none")
            self.assertEqual(u.call_count, 3)
        with mock.patch("urllib.request.urlopen", side_effect=[http_error(400)]) as u:
            with self.assertRaises(urllib.error.HTTPError):
                b._post({})
            self.assertEqual(u.call_count, 1)
        with mock.patch("urllib.request.urlopen", side_effect=[http_error(500)] * 9) as u:
            with self.assertRaises(urllib.error.HTTPError):
                b._post({})
            self.assertEqual(u.call_count, 5)

    def test_backoff_doubles(self):
        b = self.make(backoff_seconds=1.0)
        with mock.patch("urllib.request.urlopen", side_effect=[http_error(429)] * 3 + [Resp()]):
            with mock.patch("time.sleep") as sl:
                b._post({})
        self.assertEqual([c[0][0] for c in sl.call_args_list], [1.0, 2.0, 4.0])

    def test_network_errors_are_retried(self):
        for exc in (urllib.error.URLError("reset"), TimeoutError("slow"), ConnectionResetError("reset")):
            b = self.make()
            with mock.patch("urllib.request.urlopen", side_effect=[exc, Resp("mild")]) as u:
                self.assertEqual(b.generate([[{}]], 8, 0), ["mild"])
                self.assertEqual(u.call_count, 2)
        b = self.make()
        with mock.patch("urllib.request.urlopen", side_effect=[urllib.error.URLError("down")] * 9) as u:
            with self.assertRaises(urllib.error.URLError):
                b._post({})
            self.assertEqual(u.call_count, 5)

    def test_empty_choices_raise_a_clear_error(self):
        b = self.make()
        with mock.patch.object(b, "_post", return_value={"choices": []}):
            with self.assertRaises(RuntimeError):
                b.generate([[{}]], 8, 0)


class FakeTensor:
    """A list of rows with the little bit of tensor behaviour the backend uses."""

    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]) if rows else 0)

    def __getitem__(self, key):
        rows_key, cols_key = key
        assert rows_key == slice(None)
        return FakeTensor([r[cols_key] for r in self.rows])


class FakeEncoding(dict):
    def to(self, device):
        self.device = device
        return self


def install_fake_transformers():
    """Fake torch and transformers modules that record what the backend asks of them."""
    log = {"tok_args": [], "model_args": [], "templates": [], "generates": [], "enc_calls": []}

    class Tok:
        pad_token = None
        eos_token = "<eos>"
        pad_token_id = 7
        padding_side = "right"

        @classmethod
        def from_pretrained(cls, *a, **kw):
            log["tok_args"].append((a, kw))
            log["tok"] = cls()
            return log["tok"]

        def apply_chat_template(self, conv, **kw):
            log["templates"].append((conv, kw))
            return "PROMPT:" + conv[-1]["content"]

        def __call__(self, texts, **kw):
            log["enc_calls"].append((texts, kw, self.padding_side))
            rows = [[i] * 3 for i in range(len(texts))]
            return FakeEncoding(input_ids=FakeTensor(rows), attention_mask=FakeTensor(rows))

        def batch_decode(self, new, **kw):
            log["decode_kw"] = kw
            return [" ".join(f"t{x}" for x in r) for r in new.rows]

    class Model:
        device = "fake-device"

        @classmethod
        def from_pretrained(cls, *a, **kw):
            log["model_args"].append((a, kw))
            return cls()

        def eval(self):
            log["eval"] = True

        def to(self, device):
            log["to"] = device
            return self

        def generate(self, **kw):
            log["generates"].append(kw)
            return FakeTensor([list(r) + [900 + r[0], 901] for r in kw["input_ids"].rows])

    torch = types.ModuleType("torch")

    class NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    torch.no_grad = NoGrad
    tf = types.ModuleType("transformers")
    tf.AutoTokenizer = Tok
    tf.AutoModelForCausalLM = Model
    return {"torch": torch, "transformers": tf}, log


class TransformersBackendTests(unittest.TestCase):
    def make(self, **kw):
        mods, log = install_fake_transformers()
        with mock.patch.dict(sys.modules, mods):
            b = judge.TransformersBackend("some/model", **kw)
            return b, log, mods

    def test_loading_passes_revision_and_no_token(self):
        b, log, _ = self.make(revision="abc123", dtype="bfloat16", device_map="cpu")
        (a, kw), = log["tok_args"]
        self.assertEqual((a, kw), (("some/model",), {"revision": "abc123"}))
        (a, kw), = log["model_args"]
        self.assertEqual(a, ("some/model",))
        self.assertEqual(kw, {"revision": "abc123", "dtype": "bfloat16", "device_map": "cpu"})
        self.assertEqual(log["tok"].padding_side, "left")
        self.assertEqual(log["tok"].pad_token, "<eos>")
        self.assertTrue(log["eval"])
        self.assertNotIn("to", log)

    def test_one_device_and_attention_choice_are_passed_on(self):
        b, log, _ = self.make(revision="abc123", dtype="float16", device="mps", attn_implementation="eager")
        (a, kw), = log["model_args"]
        self.assertEqual(kw, {"revision": "abc123", "dtype": "float16", "attn_implementation": "eager"})
        self.assertEqual(log["to"], "mps")
        self.assertTrue(log["eval"])

    def test_no_token_or_login_argument_is_ever_passed(self):
        for kw in ({}, {"device": "cpu"}, {"attn_implementation": "eager"}):
            b, log, _ = self.make(**kw)
            for _, sent in log["tok_args"] + log["model_args"]:
                self.assertFalse({"token", "use_auth_token"} & set(sent))

    def test_generate_returns_only_new_text_and_uses_the_template(self):
        b, log, mods = self.make()
        convs = [[{"role": "user", "content": f"q{i}"}] for i in range(2)]
        with mock.patch.dict(sys.modules, mods):
            out = b.generate(convs, 8, 0)
        self.assertEqual(out[0], "t900 t901")
        self.assertEqual(out[1], "t901 t901")
        for conv, kw in log["templates"]:
            self.assertIs(kw["add_generation_prompt"], True)
            self.assertIs(kw["tokenize"], False)
            self.assertIs(kw["enable_thinking"], False)
        self.assertEqual(log["enc_calls"][0][0], ["PROMPT:q0", "PROMPT:q1"])
        self.assertTrue(log["enc_calls"][0][1]["padding"])
        self.assertIs(log["enc_calls"][0][1]["add_special_tokens"], False)
        self.assertEqual(log["enc_calls"][0][2], "left")
        self.assertTrue(log["decode_kw"]["skip_special_tokens"])

    def test_greedy_at_zero_and_sampling_above(self):
        b, log, mods = self.make()
        conv = [[{"role": "user", "content": "q"}]]
        with mock.patch.dict(sys.modules, mods):
            b.generate(conv, 5, 0)
            b.generate(conv, 6, 0.7)
        g0, g1 = log["generates"]
        self.assertIs(g0["do_sample"], False)
        self.assertNotIn("temperature", g0)
        self.assertEqual(g0["max_new_tokens"], 5)
        self.assertIs(g1["do_sample"], True)
        self.assertEqual(g1["temperature"], 0.7)
        self.assertEqual(g1["max_new_tokens"], 6)
        self.assertEqual(g0["pad_token_id"], 7)

    def test_batch_size_is_respected_and_order_kept(self):
        b, log, mods = self.make(batch_size=2)
        convs = [[{"role": "user", "content": f"q{i}"}] for i in range(5)]
        with mock.patch.dict(sys.modules, mods):
            out = b.generate(convs, 8, 0)
        self.assertEqual(len(log["generates"]), 3)
        self.assertEqual([len(c[0]) for c in log["enc_calls"]], [2, 2, 1])
        self.assertEqual(len(out), 5)
        self.assertEqual([t[0][0]["content"] for t in log["templates"]], [f"q{i}" for i in range(5)])


class SourceRuleTests(unittest.TestCase):
    def test_no_token_or_login_in_judge_source(self):
        src = open(os.path.join(ENTRY, "eval", "judge.py"), encoding="utf-8").read()
        self.assertIsNone(re.search(r"\btoken\s*=", src))
        self.assertNotIn("use_auth_token", src)
        self.assertNotIn("login", src.lower())

    def test_heavy_libraries_not_imported_at_module_level(self):
        for line in open(os.path.join(ENTRY, "eval", "judge.py"), encoding="utf-8"):
            if not line.startswith((" ", "\t")):
                self.assertNotRegex(line, r"^(import|from)\s+(torch|transformers|mlx)")


if __name__ == "__main__":
    unittest.main()
