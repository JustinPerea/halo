"""The judge's strength of a line, and the order of a pair's two lines.

The strength is the expected word on a 0 to 4 scale, weighted by how likely each of the five words is as the
judge's first word (order_protocol.json, judge.reading). Each band has a few first tokens: the first token of
each accepted spelling, as written and capitalised. A token that starts two bands is dropped; a band left with
no token makes the reading unavailable for that judge.

Two readers give the same numbers from different engines:
- read_transformers: one forward pass of a local model, the log-softmax of the last position (as
  pilot/band_scores.py does it);
- from_top_logprobs: the first generated token's top log-probabilities from a vLLM server. Only the top k come
  back, so a band token outside them is missing and counts as zero; the missing ids are recorded with the row.

judge_order and points apply the protocol's order rule: the high line is stronger when E_high - E_low >= 0.10,
the low line when it is <= -0.10, and otherwise the judge calls a tie; a pair scores 1, 0.5 or 0.
"""
from __future__ import annotations

import math

from .judge import BANDS, build_messages

TIE_WIDTH = 0.10
# Strengths are stored to four decimals. Comparing in whole ten-thousandths keeps a difference of exactly the
# tie width from falling under it through float arithmetic (as pilot/score_order.py does).
SCALE = 10000
POINTS = {"high": 1.0, "tie": 0.5, "low": 0.0}


def band_token_ids(tokenizer, prompt: dict) -> dict:
    """{band: sorted first-token ids}. Forms tried per accepted spelling: as written and capitalised."""
    raw = {}
    for band in BANDS:
        ids = set()
        for word in prompt["answers"][band]:
            for form in (word, word.capitalize()):
                tokens = tokenizer.encode(form, add_special_tokens=False)
                if tokens:
                    ids.add(tokens[0])
        raw[band] = ids
    counts = {}
    for ids in raw.values():
        for i in ids:
            counts[i] = counts.get(i, 0) + 1
    out = {band: sorted(i for i in ids if counts[i] == 1) for band, ids in raw.items()}
    empty = [band for band, ids in out.items() if not ids]
    if empty:
        raise ValueError(f"no first token belongs only to: {', '.join(empty)}")
    return out


def reading(per_band: list) -> dict:
    """probs (the five shares, summing to 1), mass (their total before scaling) and expected (0 to 4)."""
    mass = sum(per_band)
    probs = [p / mass for p in per_band] if mass > 0 else [0.0] * len(BANDS)
    return {"probs": {band: round(p, 5) for band, p in zip(BANDS, probs)}, "mass": round(mass, 5),
            "expected": round(sum(i * p for i, p in enumerate(probs)), 4)}


def from_top_logprobs(top: dict, ids: dict) -> dict:
    """A reading from {token id: logprob} of the first generated token. Adds missing: the band token ids that
    were not among the top ones (each counts as zero)."""
    per_band, missing = [], []
    for band in BANDS:
        total = 0.0
        for i in ids[band]:
            if i in top:
                total += math.exp(top[i])
            else:
                missing.append(i)
        per_band.append(total)
    out = reading(per_band)
    out["missing"] = missing
    return out


def read_transformers(backend, pairs: list, prompt: dict, batch_size: int = 1) -> list:
    """One reading per {"line", "feeling"} pair, from a judge.TransformersBackend's tokenizer and model."""
    import torch

    tokenizer, model = backend.tokenizer, backend.model
    ids = band_token_ids(tokenizer, prompt)
    out = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start:start + batch_size]
        texts = [tokenizer.apply_chat_template(build_messages(p["line"], p["feeling"], prompt), tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
                 for p in chunk]
        enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        log_probs = torch.log_softmax(logits, dim=-1).cpu()
        for row in log_probs:
            out.append(reading([float(torch.logsumexp(row[ids[band]], dim=0).exp()) for band in BANDS]))
    return out


def judge_order(e_low: float, e_high: float, tie_width: float = TIE_WIDTH) -> str:
    """"high", "low" or "tie"."""
    diff = round(e_high * SCALE) - round(e_low * SCALE)
    width = round(tie_width * SCALE)
    if diff >= width:
        return "high"
    if diff <= -width:
        return "low"
    return "tie"
