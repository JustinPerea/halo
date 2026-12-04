"""The general check's model on a vLLM server: the base model and the LoRA adapter served together.

The eval image has vLLM but no peft, so the transformers path (run_general.Model) cannot load an adapter
there. This class gives run_general the same three calls (side, generate, choose) over a vLLM server:

- Prompts are rendered by the same chat template code as the transformers path (run_general.Model.render)
  and sent to /v1/completions as token ids, so both paths feed the model the same tokens.
- The base side asks for the base model's served name and the adapter side for the adapter's (vLLM serves a
  LoRA under its own name beside the base, `--enable-lora --lora-modules NAME=PATH`).
- generate is greedy (temperature 0) with the same max_new_tokens. `raw` keeps special tokens except the
  pad and end tokens, as the transformers path does; `text` drops every special token.
- choose asks for one greedy token restricted to the option letters' token ids (allowed_token_ids), which is
  the letter with the highest next-token logit, the transformers path's rule.

The server is the one at --server-url (or $VLLM_SERVER_URL, through run_eval), or one started here and stopped
when the check ends, by eval/vllm_io.py, as the eval's own servers are.
"""
from __future__ import annotations

import contextlib
import os
import sys

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ENTRY not in sys.path:
    sys.path.insert(0, ENTRY)

from eval import vllm_io  # noqa: E402


class VLLMModel:
    def __init__(self, model_id, adapter, url=None, revision=None, lora_name="tuned", workers=32, tokenizer=None):
        from model_io import load_tokenizer

        self.tok = tokenizer or load_tokenizer(adapter, model_id, revision)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.url = None
        if url:
            self.connect(url)
        self.base_name, self.adapter = model_id, adapter
        self.adapter_name = lora_name if adapter else None
        self.served = self.base_name
        self.workers = workers
        self._strip = [t for t in {self.tok.pad_token, self.tok.eos_token} if t]
        self._special = sorted({t for t in self.tok.all_special_tokens if t}, key=len, reverse=True)

    def connect(self, url):
        self.url = url.rstrip("/")
        if not self.url.endswith("/v1"):
            self.url += "/v1"

    # the transformers path's prompt rendering, shared so both paths send the same text
    def render(self, item):
        from run_general import Model

        return Model.render(self, item)

    def prompt_ids(self, item):
        return self.tok(self.render(item), add_special_tokens=False)["input_ids"]

    def side(self, name):
        """Context for one side: requests go to the base model's name, or to the adapter's."""
        @contextlib.contextmanager
        def ctx():
            before = self.served
            self.served = self.adapter_name if (name == "adapter" and self.adapter_name) else self.base_name
            try:
                yield
            finally:
                self.served = before
        return ctx()

    def _complete(self, payload):
        body = vllm_io._request(self.url + "/completions", payload)
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError("the server's reply held no choices")
        return choices[0], body.get("usage") or {}

    def generate(self, items, max_new_tokens, batch_size=None):
        served = self.served

        def one(it):
            ch, usage = self._complete({"model": served, "prompt": self.prompt_ids(it), "max_tokens": max_new_tokens,
                                        "temperature": 0, "seed": 0, "skip_special_tokens": False})
            raw = ch.get("text") or ""
            for t in self._strip:
                raw = raw.replace(t, "")
            text = raw
            for t in self._special:
                text = text.replace(t, "")
            return it["id"], {"text": text, "raw": raw, "new_tokens": int(usage.get("completion_tokens") or 0)}

        out = dict(vllm_io.run_many(one, items, self.workers))
        print(f"  {len(out)}/{len(items)}", file=sys.stderr, flush=True)
        return out

    def letter_ids(self, letter):
        from run_general import Model

        return Model.letter_ids(self, letter)

    def choose(self, items, batch_size=None):
        served = self.served

        def one(it):
            by_id = {i: L for L in it["letters"] for i in self.letter_ids(L)}
            ch, _ = self._complete({"model": served, "prompt": self.prompt_ids(it), "max_tokens": 1,
                                    "temperature": 0, "seed": 0, "allowed_token_ids": sorted(by_id),
                                    "logprobs": 1, "return_tokens_as_token_ids": True})
            tokens = (ch.get("logprobs") or {}).get("tokens") or []
            if not tokens:
                raise RuntimeError("the server's reply held no token for the option letter")
            tid = vllm_io.token_id({"token": tokens[0]})
            if tid not in by_id:
                raise RuntimeError(f"{it['id']}: the server chose token {tid}, outside the allowed option letters")
            return it["id"], {"letter": by_id[tid]}

        return dict(vllm_io.run_many(one, items, self.workers))


def needed_model_len(model, items, max_new_tokens, floor=4096, step=1024):
    """The server's --max-model-len: the longest prompt plus its set's new tokens, rounded up to `step`."""
    need = max(len(model.prompt_ids(it)) + max_new_tokens.get(name, 1)
               for name, its in items.items() for it in its)
    return max(floor, -(-need // step) * step)
