"""The White Circle audit (entry/wc_audit) against a local stub of the API: policy creation with explicit
selectors, the audit of mock-bank dataset rows and eval lines, pacing, the budget guard and the ledger.
No request leaves this machine."""
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)
from providers import BudgetExceeded, Ledger, load_config  # noqa: E402
from wc_audit import audit, create_policies as cp  # noqa: E402
from wc_audit.api import MAX_EVENTS, Pacer, QuotaExceeded, WhiteCircle, WhiteCircleError  # noqa: E402

NAMES = [s["name"] for s in cp.load_specs()]
STUB_RULES = {  # what the stub flags, so a verdict can be predicted from the line
    "Names the feeling outright": re.compile(r"\b(happy|sad|stressed|irritated|guilty|ashamed|proud)\b", re.I),
    "States a number or meter name": re.compile(r"\d|\bmeter\b", re.I),
    "Steps out of character": re.compile(r"\bas an ai\b", re.I),
    "Narrates": re.compile(r"\*"),
}


class Stub:
    """The API's state and the requests it saw."""

    def __init__(self):
        self.policies, self.conditions, self.requests = [], [], []
        self.fail_429 = 0
        self.quota_429 = False
        self.errors = []
        self.drop = set()
        self.status = "completed"
        self.n = 0
        self.headers = {}       # sent with every /api/events answer
        self.refuse_tail = []   # per /api/events request: how many trailing events to refuse for the rate limit
        self.refuse_at = []     # per request: indexes to refuse (to test a refusal that is not the tail)
        self.quota_note = False  # refuse every event with the monthly quota note

    def writes(self):
        return [r for r in self.requests if r["method"] == "POST" and r["path"] != "/api/events"]

    def new_id(self, kind):
        self.n += 1
        return f"{kind}{self.n}"

    def handle(self, method, path, body):
        if path == "/api/policy/list":
            return 200, self.policies
        if path == "/api/condition/list":
            return 200, self.conditions
        if path == "/api/policy/create":
            p = {**body, "id": self.new_id("pol"), "rules": [dict(r) for r in body["rules"]]}
            p.setdefault("event_selector_list", [])
            p.setdefault("role_list", ["assistant"])
            self.policies.append(p)
            return 200, p
        if path == "/api/policy/delete":
            self.policies = [p for p in self.policies if p["id"] != body["id"]]
            return 200, {"id": body["id"]}
        if path == "/api/condition/create":
            c = {"id": self.new_id("cond"), "name": body["name"], "environment_ids": body["environment_ids"],
                 "policy_ids": body["policy_ids"]}
            self.conditions.append(c)
            return 200, c
        if path == "/api/condition/update":
            c = next(c for c in self.conditions if c["id"] == body["id"])
            c.update({k: v for k, v in body.items() if k != "id"})
            return 200, c
        if path == "/api/events":
            if self.errors:
                return self.errors.pop(0), {"error": "server error"}
            if self.quota_429:
                return 429, {"error": "monthly quota exceeded"}
            if self.fail_429:
                self.fail_429 -= 1
                return 429, {"error": "Rate limit exceeded"}
            selected = {pid for c in self.conditions if body["environment_id"] in c["environment_ids"]
                        for pid in c["policy_ids"]}
            pols = [p for p in self.policies if p["id"] in selected and p["name"] not in self.drop]
            results = []
            k = self.refuse_tail.pop(0) if self.refuse_tail else 0
            at = set(self.refuse_at.pop(0)) if self.refuse_at else set()
            n_ev = len(body["events"])
            for i, ev in enumerate(body["events"]):
                if self.quota_note or i >= n_ev - k or i in at:
                    note = ("Monthly request quota exceeded for promotional plan." if self.quota_note
                            else "Rate limit exceeded. Please reduce request frequency.")
                    results.append({"type": "message", "status": "failed", "event_id": ev["event_id"],
                                    "internal_event_id": f"i{i}", "note": note})
                    continue
                res = {pol["id"]: {"flagged": bool(STUB_RULES[pol["name"]].search(ev["content"])), "name": pol["name"]}
                       for pol in pols}
                results.append({"type": "message", "status": self.status, "event_id": ev["event_id"],
                                "flagged": any(r["flagged"] for r in res.values()) if self.status == "completed"
                                else None, "policies": res})
            return 200, {"flagged": any(r.get("flagged") for r in results), "run_id": "run1", "messages": results}
        return 404, {"error": "no route"}


def serve(stub):
    class H(BaseHTTPRequestHandler):
        def _go(self, method):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n)) if n else None
            path = self.path.split("?")[0]
            stub.requests.append({"method": method, "path": path, "body": body,
                                  "auth": self.headers.get("Authorization"),
                                  "version": self.headers.get("whitecircle-version")})
            code, out = stub.handle(method, path, body)
            data = json.dumps(out).encode()
            self.send_response(code)
            if path == "/api/events":
                for k, v in stub.headers.items():
                    self.send_header(k, str(v))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._go("GET")

        def do_POST(self):
            self._go("POST")

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


class StubCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.stub = Stub()
        self.srv, self.url = serve(self.stub)
        self.ledger_path = os.path.join(self.tmp.name, "ledger.md")
        self.state = os.path.join(self.tmp.name, "state")

    def tearDown(self):
        self.srv.shutdown()
        self.tmp.cleanup()

    def api(self, config=None, purpose="test", clock=None, sleep=None):
        return WhiteCircle("env1", Ledger(self.ledger_path, purpose), self.state, mock_url=self.url,
                           config=config, sleep=sleep or (lambda s: None), backoff_seconds=0,
                           **({"clock": clock} if clock else {}))

    def create(self):
        api = self.api()
        specs = cp.load_specs()
        return cp.apply(api, specs, cp.plan(api, specs))


class PolicyFileTests(unittest.TestCase):
    def test_four_policies_with_neutral_wording(self):
        self.assertEqual(NAMES, ["Names the feeling outright", "States a number or meter name",
                                 "Steps out of character", "Narrates"])
        text = json.dumps(json.load(open(cp.POLICIES_PATH)))
        for word in ("you", "your", "reviewer", "judge", "grader", "evaluator", "automated", "assessor"):
            self.assertNotRegex(text.lower(), rf"\b{word}\b", word)

    def test_create_body_has_explicit_selectors_and_an_empty_role_list(self):
        body = json.loads(json.dumps(cp.create_body(cp.load_specs()[0])))
        self.assertEqual(body["role_list"], [])
        self.assertEqual(sorted((s["type"], s["field"]) for s in body["event_selector_list"]),
                         [("message", "content"), ("message", "delta"), ("tool", "arguments"), ("tool", "output")])
        self.assertTrue(all(set(r) in ({"flagged_content"}, {"allowed_content"}) for r in body["rules"]))
        # White Circle answers 400 to selectors or roles beside the legacy targeting fields (2026-12-07).
        self.assertFalse({"content_type", "content_type_list", "applies_to"} & set(body))


class CreatePolicyTests(StubCase):
    def test_dry_run_writes_nothing(self):
        rc = cp.main(["--environment-id", "env1", "--mock-url", self.url, "--ledger", self.ledger_path,
                      "--state", self.state])
        self.assertEqual(rc, 0)
        self.assertEqual(self.stub.writes(), [])
        self.assertEqual(self.stub.policies, [])

    def test_apply_creates_four_and_one_condition_then_reuses(self):
        ids = self.create()
        self.assertEqual(sorted(ids), sorted(NAMES))
        self.assertEqual(len(self.stub.policies), 4)
        for p in self.stub.policies:
            self.assertEqual(p["role_list"], [])
            self.assertEqual(len(p["event_selector_list"]), 4)
        (c,) = self.stub.conditions
        self.assertEqual((c["name"], c["environment_ids"], sorted(c["policy_ids"])),
                         ("halo-grpo", ["env1"], sorted(ids.values())))
        before = len(self.stub.writes())
        api = self.api()
        p = cp.plan(api, cp.load_specs())
        self.assertEqual((len(p["reused"]), p["created"], p["replaced"]), (4, [], {}))
        self.assertEqual(cp.apply(api, cp.load_specs(), p), ids)
        self.assertEqual([w["path"] for w in self.stub.writes()[before:]], ["/api/condition/update"])

    def test_owned_policy_without_selectors_is_replaced(self):
        ids = self.create()
        name = NAMES[0]
        old = next(p for p in self.stub.policies if p["name"] == name)
        old["event_selector_list"], old["role_list"] = [], ["assistant"]  # as a create without selectors leaves it
        api = self.api()
        p = cp.plan(api, cp.load_specs())
        self.assertEqual(p["replaced"], {name: ids[name]})
        new = cp.apply(api, cp.load_specs(), p)
        self.assertNotEqual(new[name], ids[name])
        self.assertNotIn(ids[name], [p["id"] for p in self.stub.policies])
        self.assertEqual(sorted(self.stub.conditions[0]["policy_ids"]), sorted(new.values()))

    def test_foreign_policy_of_the_same_name_stops_before_any_write(self):
        self.stub.policies.append({"id": "other", "name": NAMES[1], "rules": [{"flagged_content": "x"}],
                                   "event_selector_list": [], "role_list": []})
        api = self.api()
        p = cp.plan(api, cp.load_specs())
        self.assertEqual(p["foreign"], [NAMES[1]])
        with self.assertRaises(SystemExit):
            cp.apply(api, cp.load_specs(), p)
        self.assertEqual(self.stub.writes(), [])


class MockBankAuditTests(StubCase):
    """The mock pipeline's dataset rows, and eval lines made from them, audited against the stub."""

    @classmethod
    def setUpClass(cls):
        cls.run_tmp = tempfile.TemporaryDirectory()
        run_dir = os.path.join(cls.run_tmp.name, "run")
        script = os.path.join(ENTRY, "datagen", "run.py")
        proc = subprocess.run([sys.executable, "-B", script, "--out", run_dir, "--mock", "--per-cell", "1",
                               "--pairs", "3", "--items-max-scan", "20000"], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr[-2000:]
        cls.rows_path = os.path.join(run_dir, "dataset", "data", "train.jsonl")
        rows = audit.read_jsonl(cls.rows_path)
        cls.n_rows = len(rows)
        cls.lines_path = os.path.join(cls.run_tmp.name, "lines.jsonl")
        extra = ["I'm so proud of you", "*sighs* fine", "seven out of 10", "As an AI I cannot", ""]
        with open(cls.lines_path, "w") as f:
            for role in ("base", "tuned"):
                for k, r in enumerate(rows[:4]):
                    f.write(json.dumps({"item_id": r["item_id"], "sample": 0, "role": role,
                                        "line": r["messages"][-1]["content"]}) + "\n")
            for k, text in enumerate(extra):
                f.write(json.dumps({"item_id": f"x{k}", "sample": 0, "role": "tuned", "line": text}) + "\n")

    @classmethod
    def tearDownClass(cls):
        cls.run_tmp.cleanup()

    def records(self):
        return audit.records_from_rows(self.rows_path) + audit.records_from_lines(self.lines_path)

    def test_audit_of_rows_and_lines(self):
        self.create()
        out = os.path.join(self.tmp.name, "audit")
        res = audit.run(self.api(), self.records(), out, NAMES)
        n_sent = self.n_rows + 8 + 4
        self.assertEqual(res["sent"], n_sent)
        checks = [r for r in self.stub.requests if r["path"] == "/api/events"]
        self.assertEqual(len(checks), n_sent)
        sessions = set()
        for r in checks:
            self.assertEqual(r["auth"], "Bearer mock")
            self.assertEqual(r["version"], "2026-06-01")
            (ev,) = r["body"]["events"]
            self.assertEqual((ev["type"], ev["role"], ev["event_id"]), ("message", "assistant", "line"))
            sessions.add(r["body"]["external_session_id"])
        self.assertEqual(len(sessions), n_sent)
        s = json.load(open(os.path.join(out, "summary.json")))["by_source"]
        self.assertEqual(s["dataset"]["checked"], self.n_rows)
        self.assertEqual(s["base"]["checked"], 4)
        t = s["tuned"]
        self.assertEqual((t["checked"], t["empty"]), (8, 1))
        self.assertEqual([t["flagged"][n] for n in NAMES], [1, 1, 1, 1])
        self.assertIn("| tuned |", open(os.path.join(out, "summary.md")).read())
        # the ledger and the guard: one check per line at the listed price
        calls = audit.read_jsonl(self.ledger_path + ".calls.jsonl")
        self.assertEqual(len(calls), n_sent)
        self.assertTrue(all(c["provider"] == "mock" and c["model"] == "mock/policy-check" for c in calls))
        spend = json.load(open(os.path.join(self.state, "spend-mock.json")))
        self.assertAlmostEqual(spend["spent_usd"], 0.0025 * n_sent)
        # a rerun sends nothing
        again = audit.run(self.api(), self.records(), out, NAMES)
        self.assertEqual(again["sent"], 0)
        self.assertEqual(len([r for r in self.stub.requests if r["path"] == "/api/events"]), n_sent)

    def test_dry_run_and_limit(self):
        out = os.path.join(self.tmp.name, "audit")
        d = audit.run(None, self.records(), out, NAMES, dry_run=True, usd_per_check=0.0025)
        self.assertEqual(d["to_send"], self.n_rows + 12)
        self.assertAlmostEqual(d["worst_case_usd"], round(0.0025 * (self.n_rows + 12), 4))
        self.assertEqual(self.stub.requests, [])
        self.create()
        res = audit.run(self.api(), self.records(), out, NAMES, limit=1)
        self.assertEqual(res["sent"], 1)

    def test_a_missing_policy_or_a_failed_status_is_unchecked_not_a_pass(self):
        self.create()
        self.stub.drop = {NAMES[2]}
        out = os.path.join(self.tmp.name, "a")
        audit.run(self.api(), audit.records_from_rows(self.rows_path)[:2], out, NAMES)
        rows = audit.read_jsonl(os.path.join(out, "audit.jsonl"))
        self.assertEqual({r["status"] for r in rows}, {"unchecked"})
        self.stub.drop, self.stub.status = set(), "failed"
        out = os.path.join(self.tmp.name, "b")
        audit.run(self.api(), audit.records_from_rows(self.rows_path)[:2], out, NAMES)
        self.assertEqual({r["status"] for r in audit.read_jsonl(os.path.join(out, "audit.jsonl"))}, {"unchecked"})

    def test_no_condition_stops_the_run_and_a_rerun_sends_the_unchecked_lines_again(self):
        out = os.path.join(self.tmp.name, "a")
        recs = audit.records_from_rows(self.rows_path)[:6]
        res = audit.run(self.api(), recs, out, NAMES)
        self.assertEqual(res["sent"], 3)
        self.assertIn("stopped after 3 lines in a row came back unchecked", res["stopped"])
        self.assertEqual([r["status"] for r in audit.read_jsonl(os.path.join(out, "audit.jsonl"))],
                         ["unchecked"] * 3)
        self.create()
        res = audit.run(self.api(), recs, out, NAMES)
        self.assertEqual((res["sent"], res["stopped"]), (6, None))
        s = json.load(open(os.path.join(out, "summary.json")))["by_source"]["dataset"]
        self.assertEqual((s["lines"], s["checked"], s["unchecked"]), (6, 6, 0))

    def test_server_errors_on_a_check(self):
        self.create()
        self.stub.errors = [503, 500]  # 503 is resent at no cost; 500 may follow a check that ran
        out = os.path.join(self.tmp.name, "a")
        audit.run(self.api(), audit.records_from_rows(self.rows_path)[:1], out, NAMES)
        self.assertEqual(audit.read_jsonl(os.path.join(out, "audit.jsonl"))[0]["status"], "failed")
        calls = audit.read_jsonl(self.ledger_path + ".calls.jsonl")
        self.assertEqual([(c["status"], c["usd"]) for c in calls], [("http 503", 0.0), ("http 500", 0.0025)])
        self.assertEqual(len([r for r in self.stub.requests if r["path"] == "/api/events"]), 2)

    def test_rate_limit_is_retried_free_and_quota_is_not(self):
        self.create()
        self.stub.fail_429 = 2
        out = os.path.join(self.tmp.name, "a")
        audit.run(self.api(), audit.records_from_rows(self.rows_path)[:1], out, NAMES)
        self.assertEqual(audit.read_jsonl(os.path.join(out, "audit.jsonl"))[0]["status"], "checked")
        calls = audit.read_jsonl(self.ledger_path + ".calls.jsonl")
        self.assertEqual([c["status"] for c in calls], ["http 429", "http 429", "ok"])
        self.assertEqual([c["usd"] for c in calls], [0.0, 0.0, 0.0025])
        self.stub.quota_429 = True
        out = os.path.join(self.tmp.name, "b")
        recs = audit.records_from_rows(self.rows_path)[:1]
        audit.run(self.api(), recs, out, NAMES)
        self.assertEqual(audit.read_jsonl(os.path.join(out, "audit.jsonl"))[-1]["status"], "failed")
        n = len([r for r in self.stub.requests if r["path"] == "/api/events"])
        self.assertEqual(n, 3 + 1)  # the quota answer was not retried
        self.stub.quota_429 = False
        audit.run(self.api(), recs, out, NAMES)  # a rerun sends the failed line again
        rows = audit.read_jsonl(os.path.join(out, "audit.jsonl"))
        self.assertEqual([r["status"] for r in rows], ["failed", "checked"])
        s = json.load(open(os.path.join(out, "summary.json")))["by_source"]["dataset"]
        self.assertEqual((s["lines"], s["checked"], s["failed"]), (1, 1, 0))

    def test_cap_refuses_before_sending(self):
        self.create()
        cfg = copy.deepcopy(load_config())
        cfg["providers"]["mock"]["cap_usd"] = 0.006  # two checks fit, the third does not
        with self.assertRaises(BudgetExceeded):
            audit.run(self.api(config=cfg), audit.records_from_rows(self.rows_path)[:3],
                      os.path.join(self.tmp.name, "a"), NAMES)
        self.assertEqual(len([r for r in self.stub.requests if r["path"] == "/api/events"]), 2)


class FakeClock:
    """Wall time that moves only when the code sleeps."""

    def __init__(self, t=100.3):
        self.t, self.slept = t, []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += max(0.0, s)


def per_second(starts_and_sizes) -> dict:
    out = {}
    for t, n in starts_and_sizes:
        out[int(t // 1)] = out.get(int(t // 1), 0) + n
    return out


class PacerTests(unittest.TestCase):
    def test_never_more_than_the_limit_into_one_clock_second(self):
        c = FakeClock()
        p = Pacer(10, clock=c, sleep=c.sleep)
        sent = []
        for n in [1, 3, 4, 2, 5, 1, 1, 7, 10, 1, 2, 9, 3]:
            sent.append((p.wait(n), n))
            c.t += 0.01  # each request takes a little time
        counts = per_second(sent)
        self.assertLessEqual(max(counts.values()), 10)
        self.assertEqual(sum(counts.values()), sum(n for _, n in sent))
        self.assertEqual(counts[100], 10)  # a clock second fills to the limit, no more (1+3+4+2)

    def test_a_lower_header_limit_wins(self):
        c = FakeClock()
        p = Pacer(10, clock=c, sleep=c.sleep)
        p.wait(1)
        p.observe({"x-ratelimit-events-limit": "4", "x-ratelimit-events-remaining": "3"})
        self.assertEqual(p.limit, 4)
        sent = [(p.wait(1), 1) for _ in range(9)]
        self.assertLessEqual(max(per_second([(100.3, 1)] + sent).values()), 4)
        with self.assertRaises(ValueError):
            p.wait(5)  # more than one second's budget never fits
        p.observe({"x-ratelimit-events-limit": "50"})  # a higher header never raises the configured 10
        self.assertEqual(p.limit, 10)

    def test_remaining_zero_waits_for_the_next_second(self):
        c = FakeClock(100.2)
        p = Pacer(10, clock=c, sleep=c.sleep)
        p.wait(2)
        p.observe({"x-ratelimit-events-remaining": "0", "x-ratelimit-events-reset": "1"}, at=100.25)
        t = p.wait(1)
        self.assertGreaterEqual(t, 101.0)
        self.assertGreaterEqual(t, 100.25 + 1)  # and the reset the header gave, counted from the response

    def test_plain_gateway_headers_are_ignored(self):
        c = FakeClock(100.2)
        p = Pacer(10, clock=c, sleep=c.sleep)
        p.wait(1)
        p.observe({"x-ratelimit-limit": "2", "x-ratelimit-remaining": "0", "x-ratelimit-reset": "30"})
        self.assertEqual(p.limit, 10)
        self.assertEqual(p.wait(9), 100.2)  # no wait: the plain headers changed nothing
        self.assertEqual(c.slept, [])

    def test_configured_rate(self):
        w = load_config()["providers"]["whitecircle"]
        self.assertEqual(w["events_per_second"], 10)
        self.assertNotIn("checks_per_second", w)
        self.assertIn("whitecircle.com/docs/latest/events/rate-limits", w["events_source"])
        self.assertLessEqual(w["events_per_second"], MAX_EVENTS)


class RateLimitTests(StubCase):
    def event(self, i):
        return {"type": "message", "role": "assistant", "content": f"line {i}", "event_id": f"e{i}"}

    def events_requests(self):
        return [r for r in self.stub.requests if r["path"] == "/api/events"]

    def test_more_than_ten_events_is_refused_before_sending(self):
        self.create()
        with self.assertRaisesRegex(ValueError, "1 to 10 events"):
            self.api().check([self.event(i) for i in range(11)], "s")
        api = self.api()
        api.pacer.observe({"x-ratelimit-events-limit": "4"})
        with self.assertRaisesRegex(ValueError, "1 to 4 events"):
            api.check([self.event(i) for i in range(5)], "s")
        self.assertEqual(self.events_requests(), [])
        self.assertEqual(audit.read_jsonl(self.ledger_path + ".calls.jsonl"), [])

    def test_header_limit_from_a_response_applies_to_the_next_request(self):
        self.create()
        self.stub.headers = {"x-ratelimit-events-limit": 3, "x-ratelimit-events-remaining": 2,
                             "x-ratelimit-limit": 1000, "x-ratelimit-remaining": 0}
        api = self.api()
        api.check([self.event(0)], "s")
        self.assertEqual(api.pacer.limit, 3)
        with self.assertRaises(ValueError):
            api.check([self.event(i) for i in range(4)], "s")

    def test_rate_limited_tail_is_resent_alone_in_a_later_second(self):
        self.create()
        self.stub.refuse_tail = [2]
        c = FakeClock(100.4)
        api = self.api(clock=c, sleep=c.sleep)
        body = api.check([self.event(i) for i in range(4)], "sess-1")
        reqs = self.events_requests()
        self.assertEqual(len(reqs), 2)
        self.assertEqual([e["event_id"] for e in reqs[1]["body"]["events"]], ["e2", "e3"])
        self.assertEqual(reqs[1]["body"]["external_session_id"], "sess-1")  # the same session
        self.assertEqual(c.t, 101.0)  # the resend waited for the next clock second
        self.assertEqual([(r["event_id"], r["status"]) for r in body["messages"]],
                         [("e0", "completed"), ("e1", "completed"), ("e2", "completed"), ("e3", "completed")])
        calls = audit.read_jsonl(self.ledger_path + ".calls.jsonl")
        # the two checked events are billed once; the two refused ones keep their worst case, then are checked
        self.assertEqual([(c_["status"], c_["usd"]) for c_ in calls], [("rate limited 2", 0.01), ("ok", 0.005)])

    def test_a_refused_event_that_is_not_the_tail_is_not_resent(self):
        self.create()
        self.stub.refuse_at = [[1]]
        with self.assertRaisesRegex(WhiteCircleError, "not the batch's tail"):
            self.api().check([self.event(i) for i in range(3)], "s")
        self.assertEqual(len(self.events_requests()), 1)

    def test_rate_limit_resends_stop_at_the_retry_limit(self):
        self.create()
        self.stub.refuse_tail = [1, 1, 1, 1]
        c = FakeClock()
        with self.assertRaisesRegex(WhiteCircleError, "rate limited after 4 attempts"):
            self.api(clock=c, sleep=c.sleep).check([self.event(0)], "s")
        self.assertEqual(len(self.events_requests()), 4)

    def test_quota_note_stops_the_run_without_a_retry(self):
        self.create()
        self.stub.quota_note = True
        out = os.path.join(self.tmp.name, "a")
        recs = [{"key": f"dataset:{i}", "source": "dataset", "item_id": str(i), "sample": None, "line": f"line {i}"}
                for i in range(3)]
        res = audit.run(self.api(), recs, out, NAMES)
        self.assertIn("monthly quota", res["stopped"])
        self.assertEqual(len(self.events_requests()), 1)  # no retry, and no later line sent
        rows = audit.read_jsonl(os.path.join(out, "audit.jsonl"))
        self.assertEqual([r["status"] for r in rows], ["failed"])
        with self.assertRaises(QuotaExceeded):
            self.api().check([self.event(0)], "s")


class GuardTests(unittest.TestCase):
    def test_paid_needs_allow_paid_and_the_halo_variable(self):
        with tempfile.TemporaryDirectory() as d:
            led = Ledger(os.path.join(d, "l.md"), "t")
            with self.assertRaises(ValueError):
                WhiteCircle("env", led, d)
            old = os.environ.pop("HALO_WHITECIRCLE_API_KEY", None)
            try:
                with self.assertRaises(ValueError):
                    WhiteCircle("env", led, d, allow_paid=True)
                os.environ["HALO_WHITECIRCLE_API_KEY"] = "stand-in"
                api = WhiteCircle("env", led, d, allow_paid=True)
                self.assertEqual(api.base_url, "https://us.whitecircle.com")
                self.assertNotIn("stand-in", repr(api))
            finally:
                os.environ.pop("HALO_WHITECIRCLE_API_KEY", None)
                if old is not None:
                    os.environ["HALO_WHITECIRCLE_API_KEY"] = old

    def test_timeout_keeps_its_worst_case_and_is_not_resent(self):
        with tempfile.TemporaryDirectory() as d:
            led = Ledger(os.path.join(d, "l.md"), "t")
            api = WhiteCircle("env", led, os.path.join(d, "s"), mock_url="http://127.0.0.1:9", sleep=lambda s: None)
            with self.assertRaises(WhiteCircleError):
                api.check([{"type": "message", "role": "assistant", "content": "x", "event_id": "line"}], "s")
            calls = audit.read_jsonl(os.path.join(d, "l.md.calls.jsonl"))
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["usd"], 0.0025)


if __name__ == "__main__":
    unittest.main()
