"""Pacing to a partner's rate limits: the configured ceiling, lowered to what the response headers say.

One RateLimiter per partner in the process (client.limiter_for), shared by every client and thread that calls
it, because a partner's limits are per account. Before each request, acquire() waits until:
- the minimum gap of the request limit has passed since the last send (60 / requests per minute);
- the request allowance holds at least one request;
- the token allowance holds the request's worst case (every byte of input as a token, plus max_tokens);
- any block set by a 429 (retry-after, or the reset) has run out.

The request and token limits are the lower of the configured ceiling (providers.json requests_per_minute,
tokens_per_minute) and the x-ratelimit-limit-* headers. The allowances are the x-ratelimit-remaining-* headers
of the last response, counted down locally for each request sent since and refilled continuously at the
limit's rate: Baseten's limits "replenish continuously instead of resetting at fixed intervals"
(docs.baseten.co/inference/model-apis/pricing-and-limits, read 2026-12-05), and its responses carry no reset
header. When a partner does send x-ratelimit-reset-requests or -tokens (a duration such as "1s" or "6m0s", or
seconds), an empty allowance waits for that reset instead. Without any header the token allowance starts full
at the configured ceiling and is counted locally.

Standard library only. The clock and sleep are passed in, so tests run without waiting.
"""
from __future__ import annotations

import email.utils
import re
import threading
import time

HEADER_NAMES = ("x-ratelimit-limit-requests", "x-ratelimit-remaining-requests", "x-ratelimit-limit-tokens",
                "x-ratelimit-remaining-tokens", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens",
                "retry-after")

_DUR = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")


def parse_duration(value) -> float | None:
    """Seconds from "1.5", "20ms", "1s", "6m0s" or "1h2m3s"; None when absent or unreadable."""
    if value is None:
        return None
    v = str(value).strip()
    try:
        return max(0.0, float(v))
    except ValueError:
        pass
    parts = _DUR.findall(v)
    if not parts or "".join(a + b for a, b in parts) != v.replace(" ", ""):
        return None
    scale = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    return sum(float(a) * scale[b] for a, b in parts)


def retry_after_seconds(value, now_epoch: float | None = None) -> float | None:
    """A Retry-After header as seconds: a number, a duration, or an HTTP date."""
    s = parse_duration(value)
    if s is not None or value is None:
        return s
    try:
        when = email.utils.parsedate_to_datetime(str(value)).timestamp()
    except (TypeError, ValueError):
        return None
    return max(0.0, when - (time.time() if now_epoch is None else now_epoch))


def rate_headers(headers) -> dict:
    """The rate-limit headers of a response, lower-cased, as strings."""
    if headers is None:
        return {}
    out = {}
    for k, v in headers.items():
        if k.lower() in HEADER_NAMES:
            out[k.lower()] = str(v)
    return out


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class RateLimiter:
    def __init__(self, clock=time.monotonic, sleep=time.sleep):
        self.clock, self.sleep = clock, sleep
        self.lock = threading.Lock()
        self.last_send = None
        self.limit_requests = self.limit_tokens = None  # from headers
        self.remaining_requests = self.remaining_tokens = None
        self.seen_at = None  # clock time of the allowances above
        self.reset_requests_at = self.reset_tokens_at = None
        self.blocked_until = 0.0
        self.waited = 0.0  # total seconds slept, for logs and tests

    @staticmethod
    def _lower(ceiling, header):
        vals = [v for v in (ceiling or None, header or None) if v]
        return min(vals) if vals else None

    def limits(self, rpm_ceiling, tpm_ceiling) -> tuple:
        return self._lower(rpm_ceiling, self.limit_requests), self._lower(tpm_ceiling, self.limit_tokens)

    def _available(self, now, rpm, tpm) -> tuple:
        dt = 0.0 if self.seen_at is None else max(0.0, now - self.seen_at)
        req = tok = None
        if self.remaining_requests is not None and rpm:
            req = min(rpm, self.remaining_requests + dt * rpm / 60.0)
            if self.reset_requests_at is not None and now >= self.reset_requests_at:
                req = float(rpm)  # the partner said the allowance resets in full at this time
        if self.remaining_tokens is not None and tpm:
            tok = min(tpm, self.remaining_tokens + dt * tpm / 60.0)
            if self.reset_tokens_at is not None and now >= self.reset_tokens_at:
                tok = float(tpm)
        return req, tok

    def _wait_needed(self, now, rpm, tpm, worst_tokens) -> float:
        waits = [self.blocked_until - now]
        if rpm and self.last_send is not None:
            waits.append(self.last_send + 60.0 / rpm - now)
        req, tok = self._available(now, rpm, tpm)
        if req is not None and req < 1:
            if self.reset_requests_at is not None and self.reset_requests_at > now:
                waits.append(self.reset_requests_at - now)
            else:
                waits.append((1 - req) * 60.0 / rpm)
        if tok is not None:
            need = min(worst_tokens, tpm)  # a request larger than the whole window waits for a full window
            if tok < need:
                if self.reset_tokens_at is not None and self.reset_tokens_at > now:
                    waits.append(self.reset_tokens_at - now)
                else:
                    waits.append((need - tok) * 60.0 / tpm)
        return max(waits)

    def acquire(self, rpm_ceiling, tpm_ceiling, worst_tokens: int) -> float:
        """Wait until a request of worst_tokens may go, then count it. Returns the seconds waited."""
        waited = 0.0
        with self.lock:
            while True:
                rpm, tpm = self.limits(rpm_ceiling, tpm_ceiling)
                now = self.clock()
                if tpm and self.remaining_tokens is None:  # no header yet: start full at the ceiling
                    self.remaining_tokens, self.seen_at = float(tpm), now
                w = self._wait_needed(now, rpm, tpm, worst_tokens)
                if w <= 1e-9:
                    break
                self.sleep(w)
                waited += w
            req, tok = self._available(now, rpm, tpm)
            if req is not None:
                self.remaining_requests = req - 1
            if tok is not None:
                self.remaining_tokens = tok - worst_tokens
            if req is not None or tok is not None:
                self.seen_at = now
            if self.reset_requests_at is not None and now >= self.reset_requests_at:
                self.reset_requests_at = None  # used: the next reply's headers set the next one
            if self.reset_tokens_at is not None and now >= self.reset_tokens_at:
                self.reset_tokens_at = None
            self.last_send = now
            self.waited += waited
        return waited

    def observe(self, headers) -> None:
        """Take the limits and allowances a response reports."""
        h = rate_headers(headers)
        if not h:
            return
        with self.lock:
            now = self.clock()
            lr, lt = _num(h.get("x-ratelimit-limit-requests")), _num(h.get("x-ratelimit-limit-tokens"))
            rr, rt = _num(h.get("x-ratelimit-remaining-requests")), _num(h.get("x-ratelimit-remaining-tokens"))
            if lr:
                self.limit_requests = lr
            if lt:
                self.limit_tokens = lt
            if rr is not None or rt is not None:
                if rr is not None:
                    self.remaining_requests = rr
                if rt is not None:
                    self.remaining_tokens = rt
                self.seen_at = now
            for key, attr in (("x-ratelimit-reset-requests", "reset_requests_at"),
                              ("x-ratelimit-reset-tokens", "reset_tokens_at")):
                d = parse_duration(h.get(key))
                setattr(self, attr, None if d is None else now + d)

    def block_for(self, seconds: float) -> None:
        with self.lock:
            self.blocked_until = max(self.blocked_until, self.clock() + max(0.0, seconds))

    def after_429(self, headers, rpm_ceiling, tpm_ceiling, fallback: float) -> float:
        """Block the partner for retry-after, else the reset the headers give, else one request's refill time
        at the limit (the allowance refills continuously), else fallback. Returns the seconds blocked."""
        self.observe(headers)
        h = rate_headers(headers)
        wait = retry_after_seconds(h.get("retry-after"))
        if wait is None:
            resets = [d for d in (parse_duration(h.get("x-ratelimit-reset-requests")),
                                  parse_duration(h.get("x-ratelimit-reset-tokens"))) if d is not None]
            if resets:
                wait = max(resets)
        if wait is None:
            rpm, _ = self.limits(rpm_ceiling, tpm_ceiling)
            wait = max(60.0 / rpm, fallback) if rpm else fallback
        self.block_for(wait)
        return wait
