"""OpenAI-compatible chat clients for the partners the entry uses, behind the budget guard and the ledger.

    client = Client("baseten", "zai-org/GLM-5.3-Flash", ledger=Ledger(path, "teacher: draft the bank"),
                    state_dir=STATE, allow_paid=True)
    reply = client.chat(messages, max_tokens=400, temperature=0.7)

Keys are read only from the environment, from the variable providers.json names for the partner (all begin with
HALO_, so a key exported in the shell for something else is never picked up). Start a run through
`with-key halo/<partner> --as HALO_<PARTNER>_API_KEY=<PARTNER>_API_KEY -- <command>`. A key is never printed,
logged or passed on a command line.

A paid partner is refused unless allow_paid is True, so a test or a mock run cannot reach one by mistake. The
mock partner needs a base_url (a local mock server) and no key.

Reasoning models. A reply's answer is `message.content` only; `reasoning_content` is never read as the answer.
Each request carries the model's `request_fields` from providers.json (for example a reasoning setting), and
only that model's. A reply whose finish_reason is "length" is capped: with no content it is logged in the ledger
as "length, reasoning only" (or "length, empty"), with content as "length, cut off", and Reply.capped is True.
Reasoning tokens go into the ledger row when usage reports them (usage.completion_tokens_details.
reasoning_tokens; Baseten counts them inside completion_tokens and bills them as output). When more than
capped_share of the last capped_window replies on one client were capped, the client raises TooManyCapped, so
a run stops instead of paying for answers that never arrive.

Pacing follows providers/pacing.py: one RateLimiter per partner in the process, with the configured
requests_per_minute and tokens_per_minute as ceilings, lowered to the x-ratelimit-* response headers. A 429
blocks the partner for retry-after (else the reset, else one request's refill time) and is retried within the
retry limit.

Standard library only, so the clients run in any Python 3.10+ without installs.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field

from .budget import Budget, BudgetExceeded, cost, price_of, worst_input_tokens  # noqa: F401
from .ledger import Ledger
from .pacing import RateLimiter, rate_headers

# One rate limiter per partner in this process: a partner's rate limit is per account (Nebius: per project), so
# two clients on one partner (a teacher and a filter) share it rather than each taking the full rate.
_PACE = {}
_PACE_GUARD = threading.Lock()

CAPPED_WINDOW = 20  # replies looked back over
CAPPED_SHARE = 0.2  # a run stops when more than this share of them came back capped (finish_reason "length")


def limiter_for(provider: str, base_url: str, clock=None, sleep=None) -> RateLimiter:
    with _PACE_GUARD:
        key = (provider, base_url)
        if key not in _PACE:
            _PACE[key] = RateLimiter(**{k: v for k, v in (("clock", clock), ("sleep", sleep)) if v})
        return _PACE[key]


CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "providers.json")
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}


def load_config(path: str | None = None) -> dict:
    with open(path or CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


@dataclass
class Reply:
    text: str  # message.content only, "" when null
    prompt_tokens: int
    completion_tokens: int
    usd: float
    usage_reported: bool
    finish_reason: str | None
    body: dict
    status: str = "ok"
    capped: bool = False  # finish_reason "length": the reply hit max_tokens
    reasoning_tokens: int | None = None
    has_reasoning: bool = False  # reasoning_content came back (never used as the answer)
    headers: dict = field(default_factory=dict)  # the x-ratelimit-* and retry-after headers


class ProviderError(RuntimeError):
    """A request that failed for good: a non-retryable status, or retries used up."""


class TooManyCapped(ProviderError):
    """Too many recent replies hit max_tokens: raise max_tokens or turn reasoning down before going on."""


def reply_status(content: str, finish: str | None, has_reasoning: bool) -> str:
    if finish == "length":
        if content.strip():
            return "length, cut off"
        return "length, reasoning only" if has_reasoning else "length, empty"
    return "ok"


def reasoning_tokens_of(usage: dict) -> int | None:
    d = usage.get("completion_tokens_details") or {}
    v = d.get("reasoning_tokens") if isinstance(d, dict) else None
    return int(v) if isinstance(v, (int, float)) else None


class Client:
    def __init__(self, provider: str, model: str, ledger: Ledger, state_dir: str, allow_paid: bool = False,
                 base_url: str | None = None, config: dict | None = None, retries: int = 5,
                 backoff_seconds: float = 2.0, timeout: float = 180.0, extra_body: dict | None = None,
                 requests_per_minute: float | None = None, tokens_per_minute: float | None = None,
                 capped_window: int = CAPPED_WINDOW, capped_share: float = CAPPED_SHARE, limiter=None):
        self.config = config or load_config()
        self.price = price_of(self.config, provider, model)
        p = self.config["providers"][provider]
        if provider == "mock":
            if not base_url:
                raise ValueError("the mock provider needs base_url (a local mock server)")
            self._key = "mock"
        else:
            if not allow_paid:
                raise ValueError(f"{provider} is a paid partner; pass allow_paid=True (--allow-paid) to call it")
            env = p["key_env"]
            if not env or not env.startswith("HALO_"):
                raise ValueError(f"{provider}: key_env must begin with HALO_")
            key = os.environ.get(env)
            if not key:
                raise ValueError(f"environment variable {env} is not set; run through with-key halo/{provider}")
            self._key = key
        self.provider, self.model = provider, model
        self.base_url = (base_url or p["base_url"]).rstrip("/")
        self.budget = Budget(state_dir, provider, p["cap_usd"])
        self.model_cap = (p.get("model_caps_usd") or {}).get(model)  # a share of the partner's cap, or None
        self.ledger = ledger
        self.retries, self.backoff, self.timeout = retries, backoff_seconds, timeout
        self.extra_body = dict(extra_body or {})
        # Fields this model's requests always carry (providers.json models.<model>.request_fields), e.g. a
        # reasoning setting. Only this model's: another model on the partner gets its own or none.
        self.request_fields = dict(p["models"][model].get("request_fields") or {})
        # Tokens added to every request's max_tokens for a model that always reasons (providers.json
        # models.<model>.reasoning_reserve_tokens): reasoning counts against max_tokens, so without room for it the
        # answer is cut off. 0 for a model whose reasoning is off.
        self.reasoning_reserve = int(p["models"][model].get("reasoning_reserve_tokens") or 0)
        self.rpm = p.get("requests_per_minute", 0) if requests_per_minute is None else requests_per_minute
        self.tpm = p.get("tokens_per_minute", 0) if tokens_per_minute is None else tokens_per_minute
        self.min_interval = 60.0 / self.rpm if self.rpm else 0.0
        self._pace_shared = limiter or limiter_for(provider, self.base_url)
        self.capped_share = capped_share
        self._recent = deque(maxlen=capped_window)
        self._recent_lock = threading.Lock()

    def __repr__(self):  # never show the key
        return f"Client({self.provider!r}, {self.model!r})"

    def _pace(self, worst_tokens: int) -> float:
        # shared by every client and thread on this partner in the process
        return self._pace_shared.acquire(self.rpm, self.tpm, worst_tokens)

    def _note_capped(self, capped: bool) -> None:
        with self._recent_lock:
            self._recent.append(capped)
            n, window = sum(self._recent), self._recent.maxlen
            if n > self.capped_share * window:
                raise TooManyCapped(
                    f"{self.provider}/{self.model}: {n} of the last {len(self._recent)} replies hit max_tokens "
                    f"(finish_reason length; more than {self.capped_share:.0%} of {window}). Stopped so no more "
                    "requests are paid for nothing: raise max_tokens, or lower the model's reasoning in "
                    "providers.json request_fields, then run again (finished work is kept).")

    def chat(self, messages: list, max_tokens: int, temperature: float | None, seed: int | None = None,
             extra: dict | None = None) -> Reply:
        """temperature None leaves it out of the request, so the provider's default applies. max_tokens is the room
        for the answer; the model's reasoning_reserve_tokens is added to it."""
        max_tokens = int(max_tokens) + self.reasoning_reserve
        payload = {"model": self.model, "messages": messages, "max_tokens": int(max_tokens),
                   **({} if temperature is None else {"temperature": temperature}),
                   **self.request_fields, **self.extra_body, **(extra or {})}
        if seed is not None:
            payload["seed"] = int(seed)
        data = json.dumps(payload).encode("utf-8")
        worst = cost(self.price, worst_input_tokens(messages), int(max_tokens))
        worst_tokens = worst_input_tokens(messages) + int(max_tokens)
        last_error = None
        for attempt in range(self.retries):
            ticket = self.budget.reserve(worst, self.model, self.model_cap)  # raises BudgetExceeded before anything is sent
            self._pace(worst_tokens)
            req = urllib.request.Request(self.base_url + "/chat/completions", data=data, method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": "Bearer " + self._key})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    headers = rate_headers(resp.headers)
                    body = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                # The server answered with an error; providers do not bill those.
                self.budget.settle(ticket, 0.0)
                self.ledger.call(self.provider, self.model, 0, 0, 0.0, f"http {e.code}")
                last_error = f"HTTP {e.code}"
                if e.code == 429 and attempt < self.retries - 1:
                    # Wait for retry-after or the reset (the limiter holds every client on this partner back).
                    self._pace_shared.after_429(e.headers, self.rpm, self.tpm, self.backoff * 2 ** attempt)
                    continue
                if e.code in RETRY_STATUS and attempt < self.retries - 1:
                    self._pace_shared.observe(e.headers)
                    time.sleep(self.backoff * 2 ** attempt)
                    continue
                raise ProviderError(f"{self.provider}/{self.model}: {last_error}") from None
            except (urllib.error.URLError, OSError, ValueError) as e:
                # No answer, or one we could not read: the request may have been billed, so the worst case stays.
                self.budget.settle(ticket, worst)
                self.ledger.call(self.provider, self.model, 0, 0, worst, f"error {type(e).__name__}")
                last_error = f"{type(e).__name__}: {e}"
                if attempt < self.retries - 1:
                    time.sleep(self.backoff * 2 ** attempt)
                    continue
                raise ProviderError(f"{self.provider}/{self.model}: {last_error}") from None
            self._pace_shared.observe(headers)
            usage = body.get("usage") or {}
            reported = "prompt_tokens" in usage and "completion_tokens" in usage
            pt = int(usage.get("prompt_tokens", 0)) if reported else worst_input_tokens(messages)
            ct = int(usage.get("completion_tokens", 0)) if reported else int(max_tokens)
            usd = cost(self.price, pt, ct)
            self.budget.settle(ticket, usd, pt, ct)
            choices = body.get("choices") or []
            msg = (choices[0].get("message") or {}) if choices else {}
            text = msg.get("content") or ""
            has_reasoning = bool(msg.get("reasoning_content") or msg.get("reasoning"))
            finish = choices[0].get("finish_reason") if choices else None
            rtok = reasoning_tokens_of(usage)
            status = reply_status(text, finish, has_reasoning)
            if not choices:
                status = "no choices"
            elif not reported:
                status = "no usage" if status == "ok" else status + ", no usage"
            self.ledger.call(self.provider, self.model, pt, ct, usd, status, reasoning_tokens=rtok)
            if not choices:
                last_error = "reply held no choices"
                if attempt < self.retries - 1:
                    time.sleep(self.backoff * 2 ** attempt)
                    continue
                raise ProviderError(f"{self.provider}/{self.model}: {last_error}")
            reply = Reply(text=text, prompt_tokens=pt, completion_tokens=ct, usd=usd, usage_reported=reported,
                          finish_reason=finish, body=body, status=status, capped=finish == "length",
                          reasoning_tokens=rtok, has_reasoning=has_reasoning, headers=headers)
            self._note_capped(reply.capped)
            return reply
        raise ProviderError(f"{self.provider}/{self.model}: {last_error}")
