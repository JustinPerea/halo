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

Standard library only, so the clients run in any Python 3.10+ without installs.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .budget import Budget, BudgetExceeded, cost, price_of, worst_input_tokens  # noqa: F401
from .ledger import Ledger

# One pacing clock per partner in this process: a partner's rate limit is per account (Nebius: per project), so two
# clients on one partner (a teacher and a filter) share it rather than each taking the full rate.
_PACE = {}
_PACE_GUARD = threading.Lock()


def _pace_state(provider: str, base_url: str) -> dict:
    with _PACE_GUARD:
        return _PACE.setdefault((provider, base_url), {"lock": threading.Lock(), "last": 0.0})


CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "providers.json")
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}


def load_config(path: str | None = None) -> dict:
    with open(path or CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


@dataclass
class Reply:
    text: str
    prompt_tokens: int
    completion_tokens: int
    usd: float
    usage_reported: bool
    finish_reason: str | None
    body: dict


class ProviderError(RuntimeError):
    """A request that failed for good: a non-retryable status, or retries used up."""


class Client:
    def __init__(self, provider: str, model: str, ledger: Ledger, state_dir: str, allow_paid: bool = False,
                 base_url: str | None = None, config: dict | None = None, retries: int = 5,
                 backoff_seconds: float = 2.0, timeout: float = 180.0, extra_body: dict | None = None,
                 requests_per_minute: float | None = None):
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
        rpm = p.get("requests_per_minute", 0) if requests_per_minute is None else requests_per_minute
        self.min_interval = 60.0 / rpm if rpm else 0.0
        self._pace_shared = _pace_state(provider, self.base_url)

    def __repr__(self):  # never show the key
        return f"Client({self.provider!r}, {self.model!r})"

    def _pace(self) -> None:
        st = self._pace_shared  # shared by every client and thread on this partner in the process
        with st["lock"]:
            wait = st["last"] + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            st["last"] = time.monotonic()

    def chat(self, messages: list, max_tokens: int, temperature: float, seed: int | None = None,
             extra: dict | None = None) -> Reply:
        payload = {"model": self.model, "messages": messages, "max_tokens": int(max_tokens),
                   "temperature": temperature, **self.extra_body, **(extra or {})}
        if seed is not None:
            payload["seed"] = int(seed)
        data = json.dumps(payload).encode("utf-8")
        worst = cost(self.price, worst_input_tokens(messages), int(max_tokens))
        last_error = None
        for attempt in range(self.retries):
            ticket = self.budget.reserve(worst, self.model, self.model_cap)  # raises BudgetExceeded before anything is sent
            self._pace()
            req = urllib.request.Request(self.base_url + "/chat/completions", data=data, method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": "Bearer " + self._key})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                # The server answered with an error; providers do not bill those.
                self.budget.settle(ticket, 0.0)
                self.ledger.call(self.provider, self.model, 0, 0, 0.0, f"http {e.code}")
                last_error = f"HTTP {e.code}"
                if e.code in RETRY_STATUS and attempt < self.retries - 1:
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
            usage = body.get("usage") or {}
            reported = "prompt_tokens" in usage and "completion_tokens" in usage
            pt = int(usage.get("prompt_tokens", 0)) if reported else worst_input_tokens(messages)
            ct = int(usage.get("completion_tokens", 0)) if reported else int(max_tokens)
            usd = cost(self.price, pt, ct)
            self.budget.settle(ticket, usd, pt, ct)
            choices = body.get("choices") or []
            text = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
            finish = choices[0].get("finish_reason") if choices else None
            self.ledger.call(self.provider, self.model, pt, ct, usd,
                             "ok" if (choices and reported) else ("no choices" if not choices else "no usage"))
            if not choices:
                last_error = "reply held no choices"
                if attempt < self.retries - 1:
                    time.sleep(self.backoff * 2 ** attempt)
                    continue
                raise ProviderError(f"{self.provider}/{self.model}: {last_error}")
            return Reply(text=text, prompt_tokens=pt, completion_tokens=ct, usd=usd, usage_reported=reported,
                         finish_reason=finish, body=body)
        raise ProviderError(f"{self.provider}/{self.model}: {last_error}")
