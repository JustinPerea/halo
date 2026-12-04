"""White Circle's REST API behind the budget guard, the ledger and a pacer that counts checks.

    api = WhiteCircle("ENVIRONMENT_ID", ledger=Ledger(path, "White Circle audit: dataset rows"),
                      state_dir=STATE, allow_paid=True)
    body = api.check([{"type": "message", "role": "assistant", "content": line, "event_id": "line"}],
                     session=uuid.uuid4().hex)

Request and response shapes follow the whitecircle SDK 0.1.0 source, the version Halo pins (POST /api/events,
/api/policy/create, /api/policy/list, /api/condition/list, /api/condition/create, /api/condition/update,
/api/policy/delete). Of these only /api/policy/list has been called live, with /api/usage; the rest are read
from the SDK and are unverified until the first allowed call.

Costs: every check is priced at usd_per_check from providers.json and held against the partner's cap before it
is sent. Promo projects allow 5 checks a second and count every event of a request as one check (the
competition's Discord FAQ, White Circle section, read 2026-12-04), so the pacer spaces requests by their number
of events, at checks_per_second (4, our margin). As in the SDK, a check is resent only after a 429 or a 503,
which cost nothing, and not after a 429 that names the quota, which does not come back on a retry. A check that
times out, loses its connection or gets another 5xx keeps its worst case and is not resent: the server may have
run and billed it. Another 4xx costs nothing. Policy and condition calls are not checks and cost nothing here.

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


class WhiteCircleError(RuntimeError):
    """A request that failed for good."""


def check_price(config: dict, provider: str, model: str) -> tuple:
    """(usd_per_check, cap_usd, checks_per_second), or ValueError when any is missing."""
    p = config["providers"].get(provider)
    if p is None:
        raise ValueError(f"unknown provider {provider!r}")
    if not isinstance(p.get("cap_usd"), (int, float)) or p["cap_usd"] <= 0:
        raise ValueError(f"provider {provider!r} has no cap; a partner with no cap cannot be called")
    m = p["models"].get(model) or {}
    usd = m.get("usd_per_check")
    if not isinstance(usd, (int, float)) or usd <= 0:
        raise ValueError(f"{provider}/{model} has no usd_per_check; add it with its source first")
    rate = p.get("checks_per_second") if provider != MOCK_PROVIDER else config["providers"][PROVIDER]["checks_per_second"]
    if not isinstance(rate, (int, float)) or rate <= 0:
        raise ValueError(f"{provider} has no checks_per_second")
    return float(usd), float(p["cap_usd"]), float(rate)


class Pacer:
    """Spaces requests so checks go out at no more than `rate` a second: a request of n events holds the next
    request back by n / rate seconds. Thread-safe; the clock and sleep are injectable for tests."""

    def __init__(self, rate: float, clock=time.monotonic, sleep=time.sleep):
        self.rate, self.clock, self.sleep = float(rate), clock, sleep
        self._next = None
        self._lock = threading.Lock()

    def wait(self, n: int) -> float:
        """Wait for a slot for n checks; returns the time the request may go out."""
        with self._lock:
            now = self.clock()
            start = now if self._next is None else max(now, self._next)
            if start > now:
                self.sleep(start - now)
            self._next = start + n / self.rate
            return start


class WhiteCircle:
    def __init__(self, environment_id: str, ledger: Ledger, state_dir: str, *, allow_paid: bool = False,
                 mock_url: str | None = None, config: dict | None = None, retries: int = 4,
                 backoff_seconds: float = 2.0, timeout: float = 60.0, clock=time.monotonic, sleep=time.sleep):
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
        return json.loads(raw) if raw else None

    def _call(self, method: str, path: str, body: dict | None = None, params: dict | None = None):
        """A call that is not a check: no budget, retried on an error status."""
        for attempt in range(self.retries):
            try:
                return self._send(method, path, body, params)
            except urllib.error.HTTPError as e:
                text = _error_text(e)
                if e.code in CALL_RETRY_STATUS and "quota" not in text.lower() and attempt < self.retries - 1:
                    self.sleep(self.backoff * 2 ** attempt)
                    continue
                raise WhiteCircleError(f"{method} {path} answered {e.code}: {text[:200]}") from None
        raise WhiteCircleError(f"{method} {path}: retries used up")

    # ---- checks

    def check(self, events: list, session: str) -> dict:
        """POST /api/events: the events checked in order within `session`, at one check per event."""
        if not 1 <= len(events) <= 50:
            raise ValueError("a request carries 1 to 50 events")
        body = {"environment_id": self.environment_id, "external_session_id": session, "events": events}
        worst = self.usd_per_check * len(events)
        last = None
        for attempt in range(self.retries):
            ticket = self.budget.reserve(worst)  # raises BudgetExceeded before anything is sent
            self.pacer.wait(len(events))
            try:
                out = self._send("POST", "/api/events", body)
            except urllib.error.HTTPError as e:
                text = _error_text(e)
                # A 5xx other than 503 may come after the check ran (a gateway timing out), so it keeps the
                # worst case and is not resent; 429, 503 and a 4xx mean the check did not run.
                usd = worst if e.code >= 500 and e.code != 503 else 0.0
                self.budget.settle(ticket, usd)
                self.ledger.call(self.provider, self.model, 0, 0, usd, f"http {e.code}")
                last = f"HTTP {e.code}: {text[:200]}"
                if e.code in CHECK_RETRY_STATUS and "quota" not in text.lower() and attempt < self.retries - 1:
                    self.sleep(self.backoff * 2 ** attempt)
                    continue
                raise WhiteCircleError(f"POST /api/events: {last}") from None
            except (urllib.error.URLError, OSError, ValueError) as e:
                # The check may have run and been billed, so it keeps its worst case and is not sent again.
                self.budget.settle(ticket, worst)
                self.ledger.call(self.provider, self.model, 0, 0, worst, f"error {type(e).__name__}")
                raise WhiteCircleError(f"POST /api/events: {type(e).__name__}: {e}") from None
            self.budget.settle(ticket, worst)
            self.ledger.call(self.provider, self.model, 0, 0, worst, "ok")
            return out
        raise WhiteCircleError(f"POST /api/events: {last}")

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


def _error_text(e: urllib.error.HTTPError) -> str:
    try:
        return e.read().decode("utf-8", "replace")
    except Exception:
        return ""
