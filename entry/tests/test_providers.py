import json
import multiprocessing
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixture_bank  # noqa: E402,F401  (puts the entry folder on the path)

from providers import Budget, BudgetExceeded, Client, Ledger, ProviderError, load_config  # noqa: E402
from providers.budget import cost, price_of, worst_input_tokens  # noqa: E402
from providers.mock_server import MockServer  # noqa: E402

MSG = [{"role": "user", "content": "say something short"}]


def echo(messages, body):
    return "a short reply"


def mock_config(cap=1.0):
    cfg = load_config()
    cfg["providers"]["mock"]["cap_usd"] = cap
    return cfg


class ConfigTests(unittest.TestCase):
    def test_every_listed_model_has_a_price_and_source(self):
        cfg = load_config()
        for name, p in cfg["providers"].items():
            self.assertGreater(p["cap_usd"], 0, name)
            if name != "mock":
                self.assertLess(p["cap_usd"], p["credit_usd"], f"{name}: cap must sit under the credit")
                self.assertTrue(p["key_env"].startswith("HALO_"))
            for model, m in p["models"].items():
                price_of(cfg, name, model)
                self.assertTrue(m["source"] and m["read"], model)

    def test_unpriced_model_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no listed price"):
            price_of(load_config(), "baseten", "some/other-model")

    def test_partner_without_cap_is_refused(self):
        cfg = load_config()
        cfg["providers"]["baseten"]["cap_usd"] = 0
        with self.assertRaisesRegex(ValueError, "no cap"):
            price_of(cfg, "baseten", "zai-org/GLM-5.3-Flash")

    def test_worst_case_is_an_upper_bound_on_bytes(self):
        n = worst_input_tokens(MSG)
        self.assertGreaterEqual(n, len(MSG[0]["content"].encode("utf-8")))


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = os.path.join(self.tmp.name, "state")
        self.ledger_path = os.path.join(self.tmp.name, "ledger.md")

    def tearDown(self):
        self.tmp.cleanup()

    def client(self, server, cap=1.0, **kw):
        return Client("mock", "mock/teacher", Ledger(self.ledger_path, "test run"), self.state,
                      base_url=server.url, config=mock_config(cap), backoff_seconds=0.0, **kw)

    def test_paid_partner_needs_allow_paid(self):
        with self.assertRaisesRegex(ValueError, "allow_paid"):
            Client("baseten", "zai-org/GLM-5.3-Flash", Ledger(self.ledger_path, "x"), self.state)

    def test_paid_partner_reads_only_its_halo_variable(self):
        env = {k: v for k, v in os.environ.items() if k != "HALO_BASETEN_API_KEY"}
        env["BASETEN_API_KEY"] = "placeholder"
        old = os.environ.copy()
        try:
            os.environ.clear()
            os.environ.update(env)
            with self.assertRaisesRegex(ValueError, "HALO_BASETEN_API_KEY is not set"):
                Client("baseten", "zai-org/GLM-5.3-Flash", Ledger(self.ledger_path, "x"), self.state,
                       allow_paid=True)
        finally:
            os.environ.clear()
            os.environ.update(old)

    def test_reply_usage_cost_and_ledger(self):
        with MockServer(echo) as srv:
            c = self.client(srv)
            r = c.chat(MSG, max_tokens=20, temperature=0.0, seed=3)
            c.ledger.close()
        self.assertEqual(r.text, "a short reply")
        self.assertTrue(r.usage_reported)
        self.assertAlmostEqual(r.usd, cost(c.price, r.prompt_tokens, r.completion_tokens))
        self.assertEqual(srv.requests[0]["seed"], 3)
        s = c.budget.state()
        self.assertEqual(s["calls"], 1)
        self.assertEqual(s["reserved"], {})
        self.assertAlmostEqual(s["spent_usd"], r.usd)
        with open(self.ledger_path, encoding="utf-8") as f:
            text = f.read()
        self.assertIn("| mock | `mock/teacher` | 1 |", text)
        self.assertIn("test run", text)
        with open(self.ledger_path + ".calls.jsonl", encoding="utf-8") as f:
            self.assertEqual(json.loads(f.readline())["status"], "ok")

    def test_retries_on_429_and_500_count_as_calls_and_cost_nothing(self):
        with MockServer(echo, faults=["429", "500"]) as srv:
            c = self.client(srv)
            r = c.chat(MSG, max_tokens=20, temperature=0.0)
        self.assertEqual(r.text, "a short reply")
        s = c.budget.state()
        self.assertEqual(s["calls"], 3)
        self.assertAlmostEqual(s["spent_usd"], r.usd)

    def test_missing_usage_is_charged_at_worst_case(self):
        with MockServer(echo, faults=["no_usage"]) as srv:
            c = self.client(srv)
            r = c.chat(MSG, max_tokens=20, temperature=0.0)
        self.assertFalse(r.usage_reported)
        self.assertAlmostEqual(r.usd, cost(c.price, worst_input_tokens(MSG), 20))

    def test_unreadable_reply_is_charged_and_retried(self):
        with MockServer(echo, faults=["garbage"]) as srv:
            c = self.client(srv)
            r = c.chat(MSG, max_tokens=20, temperature=0.0)
        s = c.budget.state()
        self.assertEqual(s["calls"], 2)
        self.assertGreater(s["spent_usd"], r.usd)

    def test_empty_content_comes_back_as_empty_text(self):
        with MockServer(echo, faults=["empty"]) as srv:
            r = self.client(srv).chat(MSG, max_tokens=20, temperature=0.0)
        self.assertEqual(r.text, "")

    def test_no_choices_is_retried_then_fails(self):
        with MockServer(echo, faults=["no_choices"] * 3) as srv:
            c = self.client(srv, retries=3)
            with self.assertRaises(ProviderError):
                c.chat(MSG, max_tokens=20, temperature=0.0)

    def test_cap_refuses_before_sending(self):
        with MockServer(echo) as srv:
            c = self.client(srv, cap=1e-6)
            with self.assertRaises(BudgetExceeded):
                c.chat(MSG, max_tokens=2000, temperature=0.0)
        self.assertEqual(srv.requests, [])
        self.assertEqual(c.budget.state()["calls"], 0)

    def test_key_is_not_in_repr(self):
        with MockServer(echo) as srv:
            self.assertNotIn("Bearer", repr(self.client(srv)))


def _spend(args):
    state, n = args
    b = Budget(state, "mock", 0.05)
    done = 0
    for _ in range(n):
        try:
            t = b.reserve(0.001)
        except BudgetExceeded:
            break
        b.settle(t, 0.001)
        done += 1
    return done


class BudgetTests(unittest.TestCase):
    def test_cap_holds_across_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            with multiprocessing.get_context("spawn").Pool(4) as pool:
                done = sum(pool.map(_spend, [(tmp, 40)] * 4))
            s = Budget(tmp, "mock", 0.05).state()
        self.assertEqual(done, 50)
        self.assertLessEqual(s["spent_usd"], 0.05 + 1e-12)

    def test_stale_reservation_of_a_dead_process_becomes_spend(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = Budget(tmp, "mock", 1.0)
            with b._locked() as s:
                s["reserved"]["999999999-1"] = 0.25
            self.assertEqual(b.clear_stale(), 1)
            self.assertAlmostEqual(b.state()["spent_usd"], 0.25)


if __name__ == "__main__":
    unittest.main()
