"""White Circle's REST API behind the budget guard, the ledger and a pacer that counts events per clock second.

    api = WhiteCircle("ENVIRONMENT_ID", ledger=Ledger(path, "White Circle audit: dataset rows"),
                      state_dir=STATE, allow_paid=True)
    body = api.check([{"type": "message", "role": "assistant", "content": line, "event_id": "line"}],
                     session=uuid.uuid4().hex)

Request and response shapes follow the whitecircle SDK 0.1.0 source, the version Halo pins (POST /api/events,
/api/policy/create, /api/policy/list, /api/condition/list, /api/condition/create, /api/condition/update,
/api/policy/delete). Of these only /api/policy/list has been called live, with /api/usage; the rest are read
from the SDK and are unverified until the first allowed call.

Rate limit (https://whitecircle.com/docs/latest/events/rate-limits, read 2026-12-05): a project may send a
number of events per window of one clock-aligned second, with no burst allowance and no carry-over; every event
of a batch counts once, and a rejected event still counts toward its second. The page says promotional and
competition projects start at 5 a second; White Circle raised hackathon projects to 10 (their Discord, relayed
2026-12-05), which is providers.json `events_per_second`. The pacer lets at most that many events into each
clock second, and fewer when a response's `x-ratelimit-events-limit` is lower; after
`x-ratelimit-events-remaining: 0` the next request waits for the next second. Only the x-ratelimit-events-*
headers carry the project's budget: the plain x-ratelimit-* headers come from White Circle's gateway and are
ignored (White Circle on Discord, relayed 2026-12-05).

Over the limit, POST /api/events still answers 200: each event over it comes back with status "failed" and the
note "Rate limit exceeded. Please reduce request frequency.", and the rest are checked as usual. Following the
page, only those events are resent, in a later second, in the same session, and only when they are the tail of
the batch (a resend must not put a line after a line that followed it); the completed events are kept and never
sent again. An event failed with "Monthly request quota exceeded for promotional plan." stops the run
(QuotaExceeded): it does not clear on a retry. A 429 (sent only for skip: true batches, with retry-after) or a 503
is resent at no cost, except a 429 that names the quota.

Costs: every event is priced at usd_per_check from providers.json and held against the partner's cap before it is
sent. An event refused for the rate limit was never checked, but the page does not say whether it is billed (it
says only that a rejected skip: true batch is not charged), so it keeps its worst case, like the other uncertain
outcomes. A check that times out, loses its connection or gets another 5xx keeps its worst case and is not resent:
the server may have run and billed it. Another 4xx costs nothing. Policy and condition calls are not checks and
cost nothing here.

The key is read only from HALO_WHITECIRCLE_API_KEY (start through `with-key halo/whitecircle`), never printed
or logged. A paid call needs allow_paid; the mock partner (a local stub, `mock_url`) needs neither.
Standard library only.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ENTRY not in sys.path:
    sys.path.insert(0, ENTRY)

from providers.budget import Budget  # noqa: E402
from providers.client import load_config  # noqa: E402
from providers.ledger import Ledger  # noqa: E402

API_VERSION = "2026-06-01"
PROVIDER, MODEL = "whitecircle", "policy-check"
MOCK_PROVIDER, MOCK_MODEL = "mock", "mock/policy-check"
# As the SDK: a check is resent only on 429 and 503, which the server answers without running it; any status
# is retried on a call that is not a check (the SDK retries 502 and 504 too for idempotent methods).
CHECK_RETRY_STATUS = {429, 503}
CALL_RETRY_STATUS = {429, 502, 503, 504}
MAX_EVENTS = 10  # events in one request: never more than one second's budget
RATE_NOTE = "Rate limit exceeded"  # the note on an event refused for the per-second limit
QUOTA_NOTE = "Monthly request quota exceeded"  # the note once the promotional monthly quota is used up
LIMIT_HEADER, REMAINING_HEADER, RESET_HEADER = ("x-ratelimit-events-limit", "x-ratelimit-events-remaining",
                                                "x-ratelimit-events-reset")


class WhiteCircleError(RuntimeError):
    """A request that failed for good."""


class QuotaExceeded(WhiteCircleError):
    """The promotional plan's monthly quota is used up; nothing more can be checked this month."""


def check_price(config: dict, provider: str, model: str) -> tuple:
    """(usd_per_check, cap_usd, events_per_second), or ValueError when any is missing."""
    p = config["providers"].get(provider)
    if p is None:
        raise ValueError(f"unknown provider {provider!r}")
    if not isinstance(p.get("cap_usd"), (int, float)) or p["cap_usd"] <= 0:
        raise ValueError(f"provider {provider!r} has no cap; a partner with no cap cannot be called")
    m = p["models"].get(model) or {}
    usd = m.get("usd_per_check")
    if not isinstance(usd, (int, float)) or usd <= 0:
        raise ValueError(f"{provider}/{model} has no usd_per_check; add it with its source first")
    rate = p.get("events_per_second") if provider != MOCK_PROVIDER else config["providers"][PROVIDER]["events_per_second"]
    if not isinstance(rate, (int, float)) or rate <= 0:
        raise ValueError(f"{provider} has no events_per_second")
    return float(usd), float(p["cap_usd"]), float(rate)


class Pacer:
    """At most `limit` events into each clock-aligned second (the second of the clock's whole part).

    wait(n) returns when n events fit into the current second, sleeping to the next boundary when they do not.
    observe(headers, at) takes a response's x-ratelimit-events-* headers: a lower x-ratelimit-events-limit lowers
    the limit, x-ratelimit-events-remaining caps what is left of that second, and 0 there holds the next request
    until the next second (and at least x-ratelimit-events-reset seconds after the response). The plain
    x-ratelimit-* headers are never read. block() makes the next request wait for a later second. Thread-safe;
    the clock (wall time, for clock alignment) and sleep are injectable for tests."""

    def __init__(self, rate: float, clock=time.time, sleep=time.sleep):
        self.configured = int(rate)
        self.header_limit = None
        self.clock, self.sleep = clock, sleep
        self._second = None   # the second the counts below belong to
        self._used = 0        # events sent in it (by us, or reported spent by the headers)
        self._not_before = None
        self._lock = threading.Lock()

    @property
    def limit(self) -> int:
        return min(self.configured, self.header_limit) if self.header_limit else self.configured

    def wait(self, n: int) -> float:
        """Wait until n events fit into one second; returns the time the request may go out."""
        with self._lock:
            if n > self.limit:
                raise ValueError(f"{n} events never fit into one second's budget of {self.limit}")
            now = self.clock()
            if self._not_before is not None and now < self._not_before:
                self.sleep(self._not_before - now)
                now = self._not_before
            sec = int(now // 1)
            if sec != self._second:
                self._second, self._used = sec, 0
            if self._used + n > self.limit:
                nxt = float(sec + 1)
                self.sleep(nxt - now)
                now, self._second, self._used = nxt, sec + 1, 0
            self._used += n
            return now

    def observe(self, headers, at: float | None = None) -> None:
        """Read a response's x-ratelimit-events-* headers (and only those)."""
        if headers is None:
            return
        get = lambda name: _int_header(headers, name)  # noqa: E731
        limit, remaining, reset = get(LIMIT_HEADER), get(REMAINING_HEADER), get(RESET_HEADER)
        with self._lock:
            if limit is not None and limit > 0:
                self.header_limit = limit
            if remaining is not None and self._second is not None:
                self._used = max(self._used, self.limit - remaining)
                if remaining <= 0:
                    at = self.clock() if at is None else at
                    self._not_before = max(float(self._second + 1), at + (reset if reset is not None else 0))

    def block(self) -> None:
        """The next request goes out in a later second than the last one."""
        with self._lock:
            if self._second is not None:
                self._not_before = max(self._not_before or 0.0, float(self._second + 1))


def _int_header(headers, name: str):
    v = headers.get(name) if hasattr(headers, "get") else None
    try:
        return int(float(v)) if v is not None else None
    except (TypeError, ValueError):
        return None


class WhiteCircle:
    def __init__(self, environment_id: str, ledger: Ledger, state_dir: str, *, allow_paid: bool = False,
                 mock_url: str | None = None, config: dict | None = None, retries: int = 4,
                 backoff_seconds: float = 2.0, timeout: float = 60.0, clock=time.time, sleep=time.sleep):
        if not environment_id:
            raise ValueError("an environment id is needed")
        self.config = config or load_config()
        if mock_url:
            self.provider, self.model, self.base_url, self._key = MOCK_PROVIDER, MOCK_MODEL, mock_url, "mock"
        else:
            if not allow_paid:
                raise ValueError("White Circle bills every check; pass allow_paid=True (--allow-paid) to call it")
            p = self.config["providers"][PROVIDER]
            env = p["key_env"]
            if not env or not env.startswith("HALO_"):
                raise ValueError("whitecircle: key_env must begin with HALO_")
            key = os.environ.get(env)
            if not key:
                raise ValueError(f"environment variable {env} is not set; run through with-key halo/whitecircle")
            self.provider, self.model, self.base_url, self._key = PROVIDER, MODEL, p["base_url"], key
        self.base_url = self.base_url.rstrip("/")
        self.usd_per_check, cap, rate = check_price(self.config, self.provider, self.model)
        self.budget = Budget(state_dir, self.provider, cap)
        self.ledger = ledger
        self.environment_id = environment_id
        self.pacer = Pacer(rate, clock, sleep)
        self.retries, self.backoff, self.timeout, self.sleep = retries, backoff_seconds, timeout, sleep

    def __repr__(self):  # never show the key
        return f"WhiteCircle({self.provider!r}, environment set)"

    # ---- transport

    def _send(self, method: str, path: str, body: dict | None = None, params: dict | None = None):
        url = self.base_url + path
        if params:
            q = {k: v for k, v in params.items() if v is not None}
            if q:
                url += "?" + urllib.parse.urlencode(q)
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Authorization": "Bearer " + self._key, "whitecircle-version": API_VERSION,
                   "Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read().decode("utf-8")
            got = {k.lower(): v for k, v in resp.headers.items()}
        return (json.loads(raw) if raw else None), got

    def _call(self, method: str, path: str, body: dict | None = None, params: dict | None = None):
        """A call that is not a check: no budget, retried on an error status."""
        for attempt in range(self.retries):
            try:
                return self._send(method, path, body, params)[0]
            except urllib.error.HTTPError as e:
                text = _error_text(e)
                if e.code in CALL_RETRY_STATUS and "quota" not in text.lower() and attempt < self.retries - 1:
                    self.sleep(self.backoff * 2 ** attempt)
                    continue
                raise WhiteCircleError(f"{method} {path} answered {e.code}: {text[:200]}") from None
        raise WhiteCircleError(f"{method} {path}: retries used up")

    # ---- checks

    def check(self, events: list, session: str) -> dict:
        """POST /api/events: the events checked in order within `session`, at one check per event.

        At most MAX_EVENTS events, and never more than the per-second limit known now; a larger request is
        refused rather than split, so the caller decides how its sessions are cut. Events the server refused for
        the rate limit are resent alone, in a later second and the same session, when they are the batch's
        tail; the returned body holds each event's final result."""
        n = len(events)
        if not 1 <= n <= min(MAX_EVENTS, self.pacer.limit):
            raise ValueError(f"a request carries 1 to {min(MAX_EVENTS, self.pacer.limit)} events "
                             "(one second's budget); split it into sessions or requests first")
        ids = [e.get("event_id") for e in events]
        if n > 1 and (None in ids or len(set(ids)) != n):
            raise ValueError("a request of several events needs a distinct event_id on each")
        final, pending, last = None, list(events), None
        for attempt in range(self.retries):
            body = {"environment_id": self.environment_id, "external_session_id": session, "events": pending}
            worst = self.usd_per_check * len(pending)
            ticket = self.budget.reserve(worst)  # raises BudgetExceeded before anything is sent
            self.pacer.wait(len(pending))
            try:
                out, headers = self._send("POST", "/api/events", body)
            except urllib.error.HTTPError as e:
                text = _error_text(e)
                self.pacer.observe(e.headers and {k.lower(): v for k, v in e.headers.items()})
                # A 5xx other than 503 may come after the check ran (a gateway timing out), so it keeps the
                # worst case and is not resent; 429, 503 and a 4xx mean the check did not run.
                usd = worst if e.code >= 500 and e.code != 503 else 0.0
                self.budget.settle(ticket, usd)
                self.ledger.call(self.provider, self.model, 0, 0, usd, f"http {e.code}")
                last = f"HTTP {e.code}: {text[:200]}"
                if e.code == 429 and "quota" in text.lower():
                    raise QuotaExceeded(f"POST /api/events: {last}") from None
                if e.code in CHECK_RETRY_STATUS and attempt < self.retries - 1:
                    retry_after = _int_header({k.lower(): v for k, v in (e.headers or {}).items()}, "retry-after")
                    self.sleep(max(self.backoff * 2 ** attempt, retry_after or 0))
                    continue
                raise WhiteCircleError(f"POST /api/events: {last}") from None
            except (urllib.error.URLError, OSError, ValueError) as e:
                # The check may have run and been billed, so it keeps its worst case and is not sent again.
                self.budget.settle(ticket, worst)
                self.ledger.call(self.provider, self.model, 0, 0, worst, f"error {type(e).__name__}")
                raise WhiteCircleError(f"POST /api/events: {type(e).__name__}: {e}") from None
            self.pacer.observe(headers)
            # Every event sent keeps its price: the checked ones are billed, and the page does not say that the
            # ones refused for the rate limit are not.
            self.budget.settle(ticket, worst)
            results = _results(out)
            quota = [r for r in results if r.get("status") == "failed" and QUOTA_NOTE in (r.get("note") or "")]
            limited = [r for r in results if r.get("status") == "failed" and RATE_NOTE in (r.get("note") or "")]
            status = "ok" if not (quota or limited) else ("quota" if quota else f"rate limited {len(limited)}")
            self.ledger.call(self.provider, self.model, 0, 0, worst, status)
            final = out if final is None else _merge(final, out)
            if quota:
                raise QuotaExceeded(f"POST /api/events: {quota[0].get('note')}")
            if not limited:
                return final
            pending_ids = [e.get("event_id") for e in pending]
            failed_ids = {r.get("event_id") for r in limited}
            tail = pending_ids[len(pending_ids) - len(failed_ids):]
            if len(failed_ids) != len(limited) or set(tail) != failed_ids:
                # A refused event followed by a checked one: resending it would put it after a line that came
                # after it in the session, so it is not resent; the caller sees it failed.
                raise WhiteCircleError(f"POST /api/events: {len(limited)} event(s) refused for the rate limit "
                                       "are not the batch's tail; not resent, to keep the session's order")
            last = limited[0].get("note")
            pending = [e for e in pending if e.get("event_id") in failed_ids]
            self.pacer.block()  # resend in a later second, as the page says
        raise WhiteCircleError(f"POST /api/events: rate limited after {self.retries} attempts: {last}")

    # ---- policies and conditions (not checks)

    def list_policies(self) -> list:
        return self._call("GET", "/api/policy/list") or []

    def list_conditions(self) -> list:
        return self._call("GET", "/api/condition/list") or []

    def create_policy(self, body: dict) -> dict:
        return self._call("POST", "/api/policy/create", body)

    def delete_policy(self, policy_id: str) -> dict:
        return self._call("POST", "/api/policy/delete", {"id": policy_id})

    def create_condition(self, name: str, policy_ids: list) -> dict:
        return self._call("POST", "/api/condition/create",
                          {"name": name, "environment_ids": [self.environment_id], "policy_ids": policy_ids})

    def update_condition(self, condition_id: str, policy_ids: list, environment_ids: list | None = None) -> dict:
        body = {"id": condition_id, "policy_ids": policy_ids}
        if environment_ids is not None:
            body["environment_ids"] = environment_ids
        return self._call("POST", "/api/condition/update", body)


RESULT_KEYS = ("messages", "artifacts", "tools", "functions", "agents", "reasoning", "resets")


def _results(body) -> list:
    return [r for key in RESULT_KEYS for r in (body or {}).get(key) or []]


def _merge(first: dict, resend: dict) -> dict:
    """first with each result replaced by the resend's result for the same event_id (the later answer wins)."""
    new = {r.get("event_id"): r for r in _results(resend)}
    out = dict(first)
    for key in RESULT_KEYS:
        if isinstance(first.get(key), list):
            out[key] = [new.get(r.get("event_id"), r) for r in first[key]]
    out["flagged"] = any(bool(r.get("flagged")) for r in _results(out))
    return out


def _error_text(e: urllib.error.HTTPError) -> str:
    try:
        return e.read().decode("utf-8", "replace")
    except Exception:
        return ""
