"""The teacher client with a reasoning model at a low rate limit, all against the local mock server or a fake
clock, no network: capped replies, reasoning tokens in the ledger, the per-model request fields, pacing to the
x-ratelimit-* headers, a 429 with retry-after, the stop on too many capped replies, several items per request
for the lines, and the wall-clock estimate."""
import copy
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixture_bank  # noqa: E402,F401  (puts the entry folder on the path)

from datagen import lines as L  # noqa: E402
from datagen import run  # noqa: E402
from datagen.common import PROMPTS_PATH, SETTINGS_PATH, read_json, read_jsonl  # noqa: E402
from providers import Client, Ledger, load_config  # noqa: E402
from providers.client import TooManyCapped  # noqa: E402
from providers.mock_server import MockServer  # noqa: E402
from providers.pacing import RateLimiter, parse_duration, retry_after_seconds  # noqa: E402

MSG = [{"role": "user", "content": "say something short"}]
PROMPTS, SETTINGS = read_json(PROMPTS_PATH), read_json(SETTINGS_PATH)


def echo(messages, body):
    return "a short reply"


class FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(round(s, 6))
        self.t += s


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = os.path.join(self.tmp.name, "state")
        self.ledger_path = os.path.join(self.tmp.name, "ledger.md")
        self.ledger = Ledger(self.ledger_path, "test")

    def tearDown(self):
        self.tmp.cleanup()

    def client(self, srv, model="mock/teacher", config=None, **kw):
        return Client("mock", model, self.ledger, self.state, base_url=srv.url, config=config,
                      backoff_seconds=0, **kw)

    def rows(self):
        return [json.loads(x) for x in open(self.ledger_path + ".calls.jsonl")]


class ReasoningTests(Base):
    def test_content_null_with_length_is_a_capped_reply(self):
        with MockServer(echo, faults=["length"]) as srv:
            r = self.client(srv).chat(MSG, max_tokens=64, temperature=0)
        self.assertEqual((r.text, r.finish_reason, r.capped, r.status), ("", "length", True, "length, reasoning only"))
        self.assertTrue(r.has_reasoning)
        [row] = self.rows()
        self.assertEqual((row["status"], row["reasoning_tokens"], row["completion_tokens"]),
                         ("length, reasoning only", 64, 64))

    def test_reasoning_is_never_the_answer_and_its_tokens_reach_the_ledger(self):
        with MockServer(echo, faults=["reasoning"]) as srv:
            r = self.client(srv).chat(MSG, max_tokens=64, temperature=0)
        self.assertEqual((r.text, r.status, r.capped, r.reasoning_tokens), ("a short reply", "ok", False, 12))
        [row] = self.rows()
        self.assertEqual(row["reasoning_tokens"], 12)
        self.assertNotIn("mock reasoning", r.text)
        self.ledger.close()
        from providers import ledger as LG
        self.assertEqual(LG.totals(LG.read_calls(self.ledger_path))["mock"]["reasoning_tokens"], 12)

    def test_a_reply_without_reasoning_usage_writes_no_reasoning_field(self):
        with MockServer(echo) as srv:
            self.client(srv).chat(MSG, max_tokens=64, temperature=0)
        self.assertNotIn("reasoning_tokens", self.rows()[0])

    def test_request_fields_go_only_to_the_model_they_are_set_for(self):
        cfg = copy.deepcopy(load_config())
        cfg["providers"]["mock"]["models"]["mock/teacher"]["request_fields"] = {"reasoning_effort": "none"}
        with MockServer(echo) as srv:
            self.client(srv, "mock/teacher", cfg).chat(MSG, max_tokens=8, temperature=0)
            self.client(srv, "mock/filter", cfg).chat(MSG, max_tokens=8, temperature=0)
            self.client(srv, "mock/teacher", cfg).chat(MSG, max_tokens=8, temperature=0,
                                                       extra={"reasoning_effort": "low"})
        a, b, c = srv.requests
        self.assertEqual(a["reasoning_effort"], "none")
        self.assertNotIn("reasoning_effort", b)
        self.assertEqual(c["reasoning_effort"], "low")  # a call's own extra wins

    def test_temperature_none_is_left_out(self):
        with MockServer(echo) as srv:
            self.client(srv).chat(MSG, max_tokens=8, temperature=None)
            self.client(srv).chat(MSG, max_tokens=8, temperature=0.5)
        a, b = srv.requests
        self.assertNotIn("temperature", a)
        self.assertEqual(b["temperature"], 0.5)

    def test_reasoning_reserve_is_added_to_max_tokens(self):
        cfg = copy.deepcopy(load_config())
        cfg["providers"]["mock"]["models"]["mock/teacher"]["reasoning_reserve_tokens"] = 100
        with MockServer(echo) as srv:
            self.client(srv, config=cfg).chat(MSG, max_tokens=8, temperature=None)
            self.client(srv).chat(MSG, max_tokens=8, temperature=None)
        a, b = srv.requests
        self.assertEqual(a["max_tokens"], 108)
        self.assertEqual(b["max_tokens"], 8)

    def test_the_real_config_reserves_room_for_beams_reasoning(self):
        m = load_config()["providers"]["baseten"]["models"]["reflection/Beam-1.0"]
        self.assertGreaterEqual(m["reasoning_reserve_tokens"], 1024)
        self.assertIn("reasoning_reserve_source", m)

    def test_filter_on_nebius_sends_defaults_only(self):
        # Halo Coordinator, 2026-12-05: the filter runs on Nebius with default generation settings.
        import json as _json
        from datagen.common import FILTER_PATH
        fs = _json.load(open(FILTER_PATH))
        self.assertIsNone(fs["temperature"])
        cfg = load_config()
        self.assertNotIn("request_fields", cfg["providers"]["nebius"]["models"]["deepseek-ai/DeepSeek-V4.1-Flash-1017"])
        self.assertGreaterEqual(fs["max_new_tokens"], 512)  # room for the model's default reasoning

    def test_the_real_config_sets_reasoning_only_for_glm_on_baseten(self):
        cfg = load_config()
        glm = "zai-org/GLM-5.3-Flash"
        self.assertEqual(cfg["providers"]["baseten"]["models"][glm]["request_fields"], {"reasoning_effort": "none"})
        self.assertTrue(cfg["providers"]["baseten"]["models"][glm]["request_fields_source"].startswith("https://"))
        self.assertNotIn("request_fields", cfg["providers"]["nebius"]["models"][glm])
        self.assertEqual(cfg["providers"]["baseten"]["tokens_per_minute"], 100_000)


class CappedStopTests(Base):
    def test_a_run_stops_when_too_many_replies_are_capped(self):
        with MockServer(echo, faults=["length"] * 5) as srv:
            c = self.client(srv)
            for _ in range(4):  # 4 of 20 is 20%, not more
                self.assertTrue(c.chat(MSG, max_tokens=8, temperature=0).capped)
            with self.assertRaisesRegex(TooManyCapped, "5 of the last 5 replies hit max_tokens"):
                c.chat(MSG, max_tokens=8, temperature=0)
        self.assertEqual(len(self.rows()), 5)  # the capped reply that stopped the run is still in the ledger

    def test_capped_replies_spread_out_do_not_stop_it(self):
        with MockServer(echo, faults=(["length"] + [None] * 5) * 6) as srv:
            c = self.client(srv)
            for _ in range(36):
                c.chat(MSG, max_tokens=8, temperature=0)

    def test_write_lines_stops_on_too_many_capped(self):
        items = fake_items(3)
        with MockServer(echo, faults=["length"] * 3) as srv:
            c = self.client(srv, capped_window=4, capped_share=0.5)
            with self.assertRaises(TooManyCapped):
                L.write_lines(items, c, PROMPTS, SETTINGS, os.path.join(self.tmp.name, "lines.jsonl"))


class PacingTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.lim = RateLimiter(clock=self.clock, sleep=self.clock.sleep)

    def test_parse_durations(self):
        self.assertEqual([parse_duration(x) for x in ("2", "1.5", "20ms", "1s", "6m0s", "1h2m3s", "soon", None)],
                         [2.0, 1.5, 0.02, 1.0, 360.0, 3723.0, None, None])
        self.assertEqual(retry_after_seconds("Wed, 21 Oct 2015 07:28:10 GMT", now_epoch=1445412480.0), 10.0)

    def test_remaining_zero_waits_for_the_refill(self):
        self.lim.observe({"x-ratelimit-limit-requests": "15", "x-ratelimit-remaining-requests": "0"})
        self.assertAlmostEqual(self.lim.acquire(15, 0, 10), 4.0)  # one request refills in 60/15 s

    def test_remaining_zero_waits_for_a_reset_header_when_there_is_one(self):
        self.lim.observe({"x-ratelimit-limit-requests": "15", "x-ratelimit-remaining-requests": "0",
                          "x-ratelimit-reset-requests": "1.5s"})
        self.assertAlmostEqual(self.lim.acquire(15, 0, 10), 1.5)

    def test_the_lower_of_header_and_configured_limit_wins(self):
        self.lim.observe({"x-ratelimit-limit-requests": "15"})
        self.lim.acquire(120, 0, 10)
        self.assertAlmostEqual(self.lim.acquire(120, 0, 10), 4.0)  # header 15 under the configured 120
        lim = RateLimiter(clock=self.clock, sleep=self.clock.sleep)
        lim.observe({"x-ratelimit-limit-requests": "120"})
        lim.acquire(15, 0, 10)
        self.assertAlmostEqual(lim.acquire(15, 0, 10), 4.0)  # configured 15 under the header's 120
        self.assertEqual(lim.limits(15, 0), (15, None))

    def test_a_request_that_would_overflow_the_token_window_waits(self):
        self.lim.observe({"x-ratelimit-limit-tokens": "1000", "x-ratelimit-remaining-tokens": "300"})
        self.assertAlmostEqual(self.lim.acquire(0, 100_000, 500), 12.0)  # 200 tokens short at 1000 a minute
        self.assertAlmostEqual(self.lim.remaining_tokens, 0.0)
        self.assertAlmostEqual(self.lim.acquire(0, 100_000, 100), 6.0)  # the next one waits for its own share

    def test_a_configured_token_ceiling_holds_without_headers(self):
        self.assertEqual(self.lim.acquire(0, 1000, 800), 0.0)
        self.assertAlmostEqual(self.lim.acquire(0, 1000, 800), 36.0)  # 600 tokens short at 1000 a minute

    def test_a_429_with_retry_after_waits_then_retries(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        led = Ledger(os.path.join(tmp.name, "l.md"), "t")
        with MockServer(echo, faults=["429:7"]) as srv:
            c = Client("mock", "mock/teacher", led, os.path.join(tmp.name, "s"), base_url=srv.url,
                       backoff_seconds=0, limiter=self.lim)
            r = c.chat(MSG, max_tokens=8, temperature=0)
        self.assertEqual(r.text, "a short reply")
        self.assertEqual(self.clock.slept, [7.0])
        self.assertEqual(len(srv.requests), 2)

    def test_a_429_without_retry_after_waits_one_refill(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        led = Ledger(os.path.join(tmp.name, "l.md"), "t")
        hdr = {"x-ratelimit-limit-requests": "15", "x-ratelimit-remaining-requests": "3"}
        with MockServer(echo, faults=["429"], headers=hdr) as srv:
            c = Client("mock", "mock/teacher", led, os.path.join(tmp.name, "s"), base_url=srv.url,
                       backoff_seconds=0, limiter=self.lim)
            r = c.chat(MSG, max_tokens=8, temperature=0)
        self.assertEqual(r.headers["x-ratelimit-limit-requests"], "15")
        self.assertEqual(self.clock.slept, [4.0])

    def test_headers_from_replies_reach_the_shared_limiter(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        led = Ledger(os.path.join(tmp.name, "l.md"), "t")
        hdr = {"x-ratelimit-limit-requests": "15", "x-ratelimit-remaining-requests": "0",
               "x-ratelimit-limit-tokens": "100000", "x-ratelimit-remaining-tokens": "99000"}
        with MockServer(echo, headers=hdr) as srv:
            c = Client("mock", "mock/teacher", led, os.path.join(tmp.name, "s"), base_url=srv.url,
                       backoff_seconds=0, limiter=self.lim)
            c.chat(MSG, max_tokens=8, temperature=0)
            c.chat(MSG, max_tokens=8, temperature=0)
        self.assertEqual((self.lim.limit_requests, self.lim.limit_tokens), (15, 100000))
        self.assertEqual(self.clock.slept, [4.0])  # the first reply said none remain

    def test_one_limiter_per_partner(self):
        with MockServer(echo) as srv:
            led = Ledger(os.path.join(tempfile.mkdtemp(), "l.md"), "t")
            a = Client("mock", "mock/teacher", led, tempfile.mkdtemp(), base_url=srv.url)
            b = Client("mock", "mock/filter", led, tempfile.mkdtemp(), base_url=srv.url)
        self.assertIs(a._pace_shared, b._pace_shared)


def fake_items(n_single: int, n_pairs: int = 0) -> list:
    out = [{"item_id": f"train-{i}", "pair_id": None, "messages": [{"role": "system", "content": "s"},
                                                                    {"role": "user", "content": f"note {i}"}]}
           for i in range(n_single)]
    for p in range(n_pairs):
        for side in ("low", "high"):
            out.append({"item_id": f"train-p{p}-{side}", "pair_id": f"train-p{p}", "pair_side": side,
                        "messages": [{"role": "system", "content": "s"},
                                     {"role": "user", "content": f"pair note {p} {side}"}]})
    return out


def batch_responder(drop=(), short=()):
    """Answers a batch with k lines per item_id, leaving out `drop` and giving `short` items k - 1 lines; a
    single-item request gets a plain JSON array."""
    def respond(messages, body):
        import re
        k = SETTINGS["lines"]["k"]
        ids = re.findall(r"^item_id: (\S+)$", messages[-1]["content"], re.M)
        if not ids:
            return json.dumps([f"single line {j}" for j in range(k)])
        return json.dumps({i: [f"{i} line {j}" for j in range(k - (i in short))] for i in ids if i not in drop})
    return respond


class BatchTests(Base):
    def settings(self, n):
        s = copy.deepcopy(SETTINGS)
        s["lines"]["items_per_request"] = n
        return s

    def test_the_two_sides_of_a_pair_never_share_a_batch(self):
        items = fake_items(7, 9)
        for n in (2, 3, 5, 8):
            groups = L.batches_of(items, n)
            self.assertEqual(sorted(i["item_id"] for g in groups for i in g), sorted(i["item_id"] for i in items))
            for g in groups:
                self.assertLessEqual(len(g), n)
                pids = [i["pair_id"] for i in g if i["pair_id"]]
                self.assertEqual(len(pids), len(set(pids)), g)
        only_pairs = L.batches_of(fake_items(0, 4), 5)
        self.assertEqual([len(g) for g in only_pairs], [4, 4])

    def test_items_per_request_1_is_unchanged(self):
        items = fake_items(3)
        out = os.path.join(self.tmp.name, "lines.jsonl")
        with MockServer(batch_responder()) as srv:
            c = L.write_lines(items, self.client(srv), PROMPTS, self.settings(1), out)
        self.assertEqual((c["requests"], c["asked"], c["unreadable"]), (3, 3, 0))
        for body, it in zip(srv.requests, items):
            self.assertEqual(body["messages"], L.teacher_messages(it, PROMPTS, SETTINGS))
            self.assertEqual(body["max_tokens"], SETTINGS["lines"]["max_tokens"])
        self.assertTrue(all("batch" not in r for r in read_jsonl(out)))

    def test_a_batch_writes_each_items_own_lines(self):
        items = fake_items(4, 1)
        out = os.path.join(self.tmp.name, "lines.jsonl")
        with MockServer(batch_responder()) as srv:
            c = L.write_lines(items, self.client(srv), PROMPTS, self.settings(3), out)
        # [s0 s1 s2], [s3 low], [high]: the high side may not join its low side's batch
        self.assertEqual((c["requests"], c["asked"], c["unreadable"], c["asked_again_alone"]), (3, 6, 0, 0))
        self.assertEqual([b["max_tokens"] for b in srv.requests], [3 * 800, 2 * 800, 800])
        rows = {r["item_id"]: r for r in read_jsonl(out)}
        self.assertEqual(set(rows), {i["item_id"] for i in items})
        for iid, r in rows.items():
            self.assertTrue(all(x.startswith(iid + " line") for x in r["candidates"]), r)
            self.assertIn(iid, r["batch"])
        system = srv.requests[0]["messages"][0]["content"]
        self.assertIn("one entry per item_id", system)

    def test_a_missing_item_is_asked_again_alone(self):
        items = fake_items(4)
        out = os.path.join(self.tmp.name, "lines.jsonl")
        with MockServer(batch_responder(drop={"train-2"})) as srv:
            c = L.write_lines(items, self.client(srv), PROMPTS, self.settings(4), out)
        self.assertEqual((c["requests"], c["asked"], c["unreadable"], c["asked_again_alone"]), (2, 4, 0, 1))
        alone = srv.requests[1]
        self.assertEqual(alone["messages"], L.teacher_messages(items[2], PROMPTS, SETTINGS))
        rows = {r["item_id"]: r for r in read_jsonl(out)}
        self.assertNotIn("batch", rows["train-2"])
        self.assertEqual(rows["train-2"]["candidates"][0], "single line 0")
        self.assertEqual(rows["train-1"]["candidates"][0], "train-1 line 0")

    def test_a_wrong_line_count_counts_only_that_item(self):
        items = fake_items(3)
        out = os.path.join(self.tmp.name, "lines.jsonl")
        with MockServer(batch_responder(short={"train-0"})) as srv:
            c = L.write_lines(items, self.client(srv), PROMPTS, self.settings(3), out)
        self.assertEqual((c["requests"], c["asked_again_alone"]), (2, 1))
        good, bad = L.parse_batch(json.dumps({"a": ["x", "y", "z"], "b": ["x"]}), ["a", "b", "c"], 3)
        self.assertEqual(set(good), {"a"})
        self.assertEqual(bad, {"b": "the entry holds 1 lines, not 3", "c": "the batch reply has no entry for this item"})

    def test_the_batch_prompt_is_structure_only(self):
        wb = PROMPTS["write_batch"]
        self.assertEqual(set(wb), {"about", "format", "item", "separator"})
        for word in ("feel", "happi", "sad", "stress", "angry", "guilt", "shame", "pride", "calm", "character"):
            self.assertNotIn(word, (wb["format"] + wb["item"]).lower())

    def test_the_mock_model_answers_a_batch(self):
        from datagen.mock import MockModel
        from eval.judge import load_prompt
        from feeling_notes import load_values
        m = MockModel(PROMPTS, load_prompt(), load_values())
        msgs = L.batch_messages(fake_items(2), PROMPTS, SETTINGS)
        good, bad = L.parse_batch(m(msgs, {}), ["train-0", "train-1"], SETTINGS["lines"]["k"])
        self.assertEqual((sorted(good), bad), (["train-0", "train-1"], {}))


class EstimateTests(unittest.TestCase):
    def test_batching_cuts_requests_and_the_rate_limit_binds_at_15(self):
        one = run.estimate(15_000, 15, 100_000, 1)
        five = run.estimate(15_000, 15, 100_000, 5)
        self.assertEqual((one["items"], one["lines"]["requests"], five["lines"]["requests"]), (5000, 5000, 1000))
        self.assertAlmostEqual(one["lines"]["minutes"], 5000 / 15)
        self.assertAlmostEqual(five["lines"]["minutes"], 1000 / 15)
        self.assertLess(run.estimate(15_000, 120, 500_000, 1)["lines"]["minutes"], one["lines"]["minutes"])

    def test_the_command_prints_a_table_and_makes_no_call(self):
        import io
        from contextlib import redirect_stdout
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(run.main(["--estimate", "--rpm", "15", "--tpm", "100000", "--items-per-request", "1"]), 0)
        self.assertIn("| 15 | 100,000 | 1 |", out.getvalue())


if __name__ == "__main__":
    unittest.main()
