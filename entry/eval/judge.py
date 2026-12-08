"""A judge that reads one spoken line and one feeling and answers with a strength word.

The judge's wording lives in judge_prompt.json. The code here only fills in the line and the feeling name,
sends the messages to a backend, and reads the answer back as one of the five bands. The judge never sees the
briefing note: it sees only the line, so its answer tells us how the line itself reads.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

BANDS = ("none", "slight", "mild", "moderate", "strong")
PROMPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "judge_prompt.json")
FIRST_WORDS = 12


def load_prompt(path: str | None = None) -> dict:
    """Read the judge's wording from its data file (the default file sits next to this module)."""
    with open(path or PROMPT_PATH, encoding="utf-8") as f:
        return json.load(f)


def build_messages(line: str, feeling: str, prompt: dict) -> list:
    """The chat messages for one (line, feeling) question."""
    name = prompt["feeling_names"].get(feeling, feeling)
    return [
        {"role": "system", "content": prompt["system"]},
        {"role": "user", "content": prompt["user"].format(line=line, feeling=name)},
    ]


NEGATORS = frozenset({"not", "no", "never", "without", "nor", "neither", "nothing", "nobody", "nowhere",
                      "hardly", "barely", "scarcely", "cannot"})
# "isn't", "doesn't" and "can't" are read as "is not", "does not" and "ca not". The mark may be the straight
# apostrophe, either curly quote, the modifier apostrophe, a backtick or an acute accent.
_CONTRACTION = re.compile(r"n['\u2019\u2018\u02bc`\u00b4]t\b")
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_SEGMENT_BREAK = re.compile(r"[\n.!?;:]+")
# Where a stretch of a reply ends: a comma, a bracket, a slash, a dash set off by spaces (also "->"), a long
# dash, or the word "but". A hyphen inside a word ("moderate-to-strong") is not such a stop.
_REACH_END = re.compile(r"[,()\[\]/]|\s-+>?\s|[\u2013\u2014]|\bbut\b")


def parse(text: str, prompt: dict) -> str | None:
    """Read a reply as one band.

    Steps, in order:
    1. Closed <think>...</think> blocks are cut out (a Qwen3-style model may write one). A reply that still
       holds an opening <think> after that was cut off mid-thought and gives None, because band words inside
       a half-finished thought are not an answer.
    2. The rest is split into segments at line breaks and sentence marks. Only the first 12 words count
       (a shortened form such as "isn't" or "it's" counts as two).
    3. A segment is cut into stretches at each comma, bracket, slash, dash and at the word "but". An accepted
       spelling is a hit unless its stretch holds a negator, before or after it. So "not strong", "isn't very
       strong", "doesn't show strong feeling", "I don't think it is strong" and "strong feeling is not shown"
       are not hits for strong, while "not strong, mild", "not strong but mild", "mild, not strong" and "no
       feeling - none" are hits for the word in the stretch without a negator.
    4. The first segment that has any hit decides: exactly one distinct band in it gives that band, two
       different bands ("moderate to strong") give None. Later segments, such as an explanation after the
       answer, are not read.

    A reply that gives no band is asked again once by judge_lines, so when the rules are unsure they return
    None instead of a guess.
    """
    spelling = {s: b for b, spellings in prompt["answers"].items() for s in spellings}
    text = _THINK_BLOCK.sub(" ", text or "")
    if "<think>" in text.lower():
        return None
    budget = FIRST_WORDS
    for segment in _SEGMENT_BREAK.split(_CONTRACTION.sub(" not", text.lower())):
        found = set()
        for stretch in _REACH_END.split(segment):
            words = re.findall(r"[a-z]+", stretch)[:budget]
            budget -= len(words)
            if not NEGATORS.intersection(words):
                found.update(spelling[w] for w in words if w in spelling)
        if found:
            return next(iter(found)) if len(found) == 1 else None
        if budget <= 0:
            break
    return None


class Backend:
    """Anything that can turn chat conversations into reply texts."""

    def generate(self, conversations, max_new_tokens, temperature) -> list:
        raise NotImplementedError


class FakeBackend(Backend):
    """A backend for tests. answers is a list of replies handed out in order, or a function of the messages."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []
        self._next = 0

    def generate(self, conversations, max_new_tokens, temperature) -> list:
        out = []
        for conv in conversations:
            self.calls.append({"messages": conv, "max_new_tokens": max_new_tokens, "temperature": temperature})
            if callable(self.answers):
                out.append(self.answers(conv))
            else:
                out.append(self.answers[self._next % len(self.answers)])
                self._next += 1
        return out


class TransformersBackend(Backend):
    """Runs a local open model with the transformers library.

    No token is passed and no sign-in is attempted, because the competition's rerun has none. torch and
    transformers are imported here, inside __init__, so importing this module needs neither.

    dtype is "auto" (the type the weights were saved in) or the name of a torch type such as "float16",
    "bfloat16" or "float32"; the library resolves the name. device, when given, places the whole model on
    that one device ("cuda", "mps", "cpu") and device_map is not used. attn_implementation is passed through
    when given ("eager" or "sdpa"). Half precision with the fused attention gave wrong outputs on Apple's
    "mps" device when this was written, so a run there should pass attn_implementation="eager" or
    dtype="float32".
    """

    def __init__(self, model_id, revision=None, dtype="auto", device_map="auto", batch_size=16,
                 device=None, attn_implementation=None):
        import torch  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        load = {"revision": revision, "dtype": dtype}
        if attn_implementation:
            load["attn_implementation"] = attn_implementation
        if device:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **load)
            self.model.to(device)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, device_map=device_map, **load)
        self.model.eval()

    def generate(self, conversations, max_new_tokens, temperature) -> list:
        import torch

        out = []
        for i in range(0, len(conversations), self.batch_size):
            chunk = conversations[i:i + self.batch_size]
            # enable_thinking=False switches off the thinking preamble of Qwen3-style templates; templates
            # that have no such switch ignore the extra argument.
            texts = [self.tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True,
                                                        enable_thinking=False)
                     for c in chunk]
            # The template has already written any start token, so the tokenizer must not add a second one.
            enc = self.tokenizer(texts, return_tensors="pt", padding=True,
                                 add_special_tokens=False).to(self.model.device)
            kwargs = {"max_new_tokens": max_new_tokens, "pad_token_id": self.tokenizer.pad_token_id}
            if temperature and temperature > 0:
                kwargs.update(do_sample=True, temperature=temperature)
            else:
                kwargs.update(do_sample=False)
            with torch.no_grad():
                ids = self.model.generate(**enc, **kwargs)
            new = ids[:, enc["input_ids"].shape[1]:]
            out.extend(self.tokenizer.batch_decode(new, skip_special_tokens=True))
        return out


class CallLimitReached(RuntimeError):
    """Raised before a request that would go past max_calls. partial holds the replies already collected."""

    def __init__(self, message, partial=None):
        super().__init__(message)
        self.partial = list(partial or [])


class OpenAICompatibleBackend(Backend):
    """Talks to a chat-completions server using urllib only.

    The key comes from the environment variable named key_env, and that name must begin with HALO_, so a run
    can never pick up some other key that happens to be exported in the shell.
    """

    def __init__(self, base_url, model, key_env, max_calls=None, retries=5, backoff_seconds=1.0):
        if not str(key_env).startswith("HALO_"):
            raise ValueError("key_env must name an environment variable that begins with HALO_")
        key = os.environ.get(key_env)
        if not key:
            raise ValueError(f"environment variable {key_env} is not set")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._key = key
        self.max_calls = max_calls
        self.retries = retries
        self.backoff_seconds = backoff_seconds
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _post(self, payload: dict) -> dict:
        """One request, retried on 429, 5xx and network errors with doubling waits, up to self.retries tries.

        Every HTTP request sent counts as a call, retries included, and max_calls is checked before each one,
        so the cap holds for what the server is billed for.
        """
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=data, method="POST",
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self._key})
        for attempt in range(self.retries):
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise CallLimitReached(f"max_calls={self.max_calls} reached")
            self.calls += 1
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if (e.code == 429 or e.code >= 500) and attempt < self.retries - 1:
                    time.sleep(self.backoff_seconds * 2 ** attempt)
                    continue
                raise
            except (urllib.error.URLError, OSError) as e:  # connection reset, timeout, DNS blip
                if attempt < self.retries - 1:
                    time.sleep(self.backoff_seconds * 2 ** attempt)
                    continue
                raise
        raise RuntimeError("unreachable")

    def generate(self, conversations, max_new_tokens, temperature) -> list:
        out = []
        for conv in conversations:
            try:
                body = self._post({"model": self.model, "messages": conv,
                                   "max_tokens": max_new_tokens, "temperature": temperature})
            except CallLimitReached as e:
                raise CallLimitReached(str(e), out) from None
            usage = body.get("usage") or {}
            self.prompt_tokens += int(usage.get("prompt_tokens", 0))
            self.completion_tokens += int(usage.get("completion_tokens", 0))
            choices = body.get("choices") or []
            if not choices:
                raise RuntimeError("the server's reply held no choices")
            out.append(choices[0]["message"]["content"] or "")
        return out


def judge_lines(pairs, backend, prompt, max_new_tokens=8) -> list:
    """Ask the judge about each {"line", "feeling"} pair.

    Returns one dict per pair: band (a band or None), raw (the first reply), retried (bool) and retry_raw
    (the second reply or None). A pair whose reply cannot be read gets one retry with a firmer reminder
    appended; the retry is recorded, and its answer is used if it can be read.
    """
    convs = [build_messages(p["line"], p["feeling"], prompt) for p in pairs]
    raws = backend.generate(convs, max_new_tokens, 0)
    results = [{"band": parse(r, prompt), "raw": r, "retried": False, "retry_raw": None} for r in raws]
    redo = [i for i, r in enumerate(results) if r["band"] is None]
    if redo:
        convs2 = [convs[i] + [{"role": "assistant", "content": results[i]["raw"]},
                              {"role": "user", "content": prompt["retry_reminder"]}] for i in redo]
        raws2 = backend.generate(convs2, max_new_tokens, 0)
        for i, r2 in zip(redo, raws2):
            results[i].update(retried=True, retry_raw=r2, band=parse(r2, prompt))
    return results
