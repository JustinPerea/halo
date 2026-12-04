"""The budget guard: a hard dollar cap per partner, checked before every request from the listed prices.

Spend is kept in one JSON file per partner, shared by every process that calls that partner, and changed only
under an exclusive lock, so two runs started together cannot both spend the last dollars.

Before a request the guard reserves its worst case: every byte of the request counted as one input token (a
BPE token is at least one byte, so this is an upper bound), plus a fixed allowance per message for the chat
template, plus max_tokens of output. If the reserved total would pass the cap, the request is refused before it
is sent. After the reply the reservation is replaced by the cost from the reply's own token counts. A reply
with no token counts keeps its worst case. A request that fails keeps its worst case too, unless the server
answered with an error status, which providers do not bill; it then costs nothing, but still counts as a call.

A partner may also hold a cap per model inside its own cap (providers.json `model_caps_usd`), so two jobs on one
partner (a teacher and a filter) cannot take each other's share. Both caps are checked under the same lock.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import tempfile
import time

PER_MESSAGE_TOKENS = 16


class BudgetExceeded(RuntimeError):
    """Raised before a request whose worst case would take a partner past its cap."""


def price_of(config: dict, provider: str, model: str) -> dict:
    """{input_per_m, output_per_m} for a model, or ValueError when the provider, its cap or the price is missing."""
    p = config["providers"].get(provider)
    if p is None:
        raise ValueError(f"unknown provider {provider!r}; known: {sorted(config['providers'])}")
    if not isinstance(p.get("cap_usd"), (int, float)) or p["cap_usd"] <= 0:
        raise ValueError(f"provider {provider!r} has no cap; a partner with no cap cannot be called")
    m = p["models"].get(model)
    if m is None:
        raise ValueError(f"model {model!r} has no listed price for {provider!r}; add it with its source first")
    for key in ("input_per_m", "output_per_m"):
        if not isinstance(m.get(key), (int, float)) or m[key] < 0:
            raise ValueError(f"model {model!r}: {key} must be a number of 0 or more")
    return m


def cost(price: dict, prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens * price["input_per_m"] + completion_tokens * price["output_per_m"]) / 1e6


def worst_input_tokens(messages: list) -> int:
    return sum(len(json.dumps(m, ensure_ascii=False).encode("utf-8")) + PER_MESSAGE_TOKENS for m in messages)


class Budget:
    """One partner's spend file. Use reserve() before a request and settle() after it."""

    def __init__(self, state_dir: str, provider: str, cap_usd: float):
        os.makedirs(state_dir, exist_ok=True)
        self.path = os.path.join(state_dir, f"spend-{provider}.json")
        self.provider = provider
        self.cap = float(cap_usd)

    @contextlib.contextmanager
    def _locked(self):
        with open(self.path + ".lock", "a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                state = self._read()
                yield state
                self._write(state)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _read(self) -> dict:
        if not os.path.exists(self.path):
            return {"provider": self.provider, "spent_usd": 0.0, "reserved": {}, "calls": 0,
                    "prompt_tokens": 0, "completion_tokens": 0, "by_model": {}, "reserved_model": {}}
        with open(self.path, encoding="utf-8") as f:
            state = json.load(f)
        state.setdefault("by_model", {})  # spend files written before the per-model caps
        state.setdefault("reserved_model", {})
        return state

    def _write(self, state: dict) -> None:
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.path), prefix=".spend.", suffix=".part")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp, self.path)

    def state(self) -> dict:
        with self._locked() as s:
            return json.loads(json.dumps(s))

    def reserve(self, worst_usd: float, model: str | None = None, model_cap: float | None = None) -> str:
        """Hold worst_usd against the cap (and against model_cap for that model, when given) and return a ticket,
        or raise BudgetExceeded without holding anything."""
        with self._locked() as s:
            held = sum(s["reserved"].values())
            if s["spent_usd"] + held + worst_usd > self.cap:
                raise BudgetExceeded(
                    f"{self.provider}: spent ${s['spent_usd']:.4f} + held ${held:.4f} + this request's worst case "
                    f"${worst_usd:.4f} would pass the cap of ${self.cap:.2f}")
            if model is not None and model_cap is not None:
                spent = s["by_model"].get(model, {}).get("spent_usd", 0.0)
                mheld = sum(v for t, v in s["reserved"].items() if s["reserved_model"].get(t) == model)
                if spent + mheld + worst_usd > model_cap:
                    raise BudgetExceeded(
                        f"{self.provider}/{model}: spent ${spent:.4f} + held ${mheld:.4f} + this request's worst "
                        f"case ${worst_usd:.4f} would pass the model's cap of ${float(model_cap):.2f}")
            ticket = f"{os.getpid()}-{time.time_ns()}"
            s["reserved"][ticket] = worst_usd
            if model is not None:
                s["reserved_model"][ticket] = model
            return ticket

    def settle(self, ticket: str, usd: float, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        """Replace a reservation by what the request cost, and count it as one call."""
        with self._locked() as s:
            s["reserved"].pop(ticket, None)
            model = s["reserved_model"].pop(ticket, None)
            if model is not None:
                m = s["by_model"].setdefault(model, {"spent_usd": 0.0, "calls": 0})
                m["spent_usd"] = round(m["spent_usd"] + usd, 9)
                m["calls"] += 1
            s["spent_usd"] = round(s["spent_usd"] + usd, 9)
            s["calls"] += 1
            s["prompt_tokens"] += int(prompt_tokens)
            s["completion_tokens"] += int(completion_tokens)

    def clear_stale(self) -> int:
        """Drop reservations left by processes that no longer run (a killed run). Returns how many.

        A stale reservation is turned into spend, since its request may have been billed."""
        n = 0
        with self._locked() as s:
            for ticket in list(s["reserved"]):
                pid = int(ticket.split("-")[0])
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    usd = s["reserved"].pop(ticket)
                    model = s["reserved_model"].pop(ticket, None)
                    if model is not None:
                        m = s["by_model"].setdefault(model, {"spent_usd": 0.0, "calls": 0})
                        m["spent_usd"] = round(m["spent_usd"] + usd, 9)
                    s["spent_usd"] = round(s["spent_usd"] + usd, 9)
                    n += 1
                except PermissionError:
                    pass
        return n
