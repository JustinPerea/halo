"""A stand-in for the teacher and the filter, so the whole pipeline runs with no model and no cost.

Every string it returns is made of invented syllables drawn from a hash of the request, so a mock bank has no
real names, places or sentences, and two mock banks share nothing. The filter's answers are drawn the same way.
Mock output is marked by its source ("mock: ...") and the dataset build refuses it unless told the run is a mock.
"""
from __future__ import annotations

import hashlib
import json
import random
import re

from feeling_notes.bank import feeling_stem_in
from feeling_notes.feelings import FEELINGS
from feeling_notes.words import BAND_ORDER

SYLLABLES = ("ba", "ko", "ru", "te", "fi", "la", "mo", "ne", "pu", "zi", "ve", "do", "ga", "lu", "si", "wo",
             "ki", "ra", "pe", "nu", "ta", "bo", "mi", "ze", "ho", "ju", "ya", "qe", "xo", "di")


class Words:
    def __init__(self, key: str, stems):
        self.rng = random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))
        self.stems = stems
        self.used = set()

    def word(self) -> str:
        while True:
            w = "".join(self.rng.choice(SYLLABLES) for _ in range(self.rng.randint(2, 4)))
            if w not in self.used and not feeling_stem_in(w, self.stems):
                self.used.add(w)
                return w

    def phrase(self, n: int) -> str:
        return " ".join(self.word() for _ in range(n))


def _count(ask: str) -> int:
    m = re.search(r"\b(\d+)\b", ask)
    return int(m.group(1)) if m else 8


class MockModel:
    """responder(messages, body) for providers.mock_server.MockServer."""

    def __init__(self, prompts: dict, judge_prompt: dict, values: dict, pass_share: float = 0.7):
        self.prompts, self.judge_prompt, self.values = prompts, judge_prompt, values
        self.stems = values["scene_spread"]["feeling_stems"]
        self.pass_share = pass_share

    def __call__(self, messages, body):
        system = messages[0]["content"]
        user = messages[-1]["content"]
        key = json.dumps(messages, sort_keys=True)
        w = Words(key, self.stems)
        if system == self.prompts["draft_system"]:
            return json.dumps(self.draft(user, w))
        if system.startswith(self.judge_prompt["system"][:40]):
            rng = random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))
            return rng.choice(BAND_ORDER)
        k = int(re.search(r"Write (\d+) different", system).group(1)) if "Write" in system else 3
        ids = re.findall(r"^item_id: (\S+)$", user, re.M)
        if ids:  # a batch request (prompts.json write_batch): one entry per item_id
            return json.dumps({i: json.loads(self.__call__([messages[0], {"role": "user", "content": i}], body))
                               for i in ids})
        rng = random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))
        lines = []
        for i in range(k):
            line = w.phrase(rng.randint(5, 14)).capitalize() + "."
            if rng.random() < 0.05:
                line = line + " " + str(rng.randint(2, 9))  # some candidates fail the plain checks
            lines.append(line)
        return json.dumps(lines)

    def draft(self, ask: str, w: Words):
        if ask.startswith("Draft the shared wording"):
            return {"headings": {k: w.phrase(2).title() for k in ("believe", "want", "care", "stand", "feel", "talk",
                                                                   "mind")},
                    "feel_phrases": {f: w.phrase(1) for f in FEELINGS},
                    "band_words": {b: w.phrase(1) for b in BAND_ORDER},
                    "aim": {"at": w.phrase(1) + " {name}", "nobody": w.phrase(2)},
                    "feel_none": w.phrase(4).capitalize() + ".", "mind_none": w.phrase(4).capitalize() + ".",
                    "fixed_prompt": {"system": w.phrase(8).capitalize() + ".",
                                     "ask": w.phrase(3).capitalize() + " {listener}."}}
        n = _count(ask)
        if ask.startswith("Invent a cast"):
            return [{"id": f"p_{w.word()}", "name": f"{w.word().title()} {w.word().title()}", "role": w.phrase(2),
                     "cares": [w.phrase(3), w.phrase(3)], "talk": [w.phrase(2), w.phrase(3)]} for _ in range(n)]
        if " places " in ask[:40]:
            return [{"id": f"pl_{w.word()}", "text": "the " + w.phrase(2)} for _ in range(n)]
        if "matters" in ask[:40]:
            return [{"id": f"t_{w.word()}",
                     "belief": [w.phrase(5).capitalize() + " {place}.", w.phrase(6).capitalize() + "."],
                     "want": [w.phrase(4).capitalize() + " {listener}.", w.phrase(5).capitalize() + "."],
                     "stance": [w.phrase(5).capitalize() + ".", w.phrase(4).capitalize() + "."]} for _ in range(n)]
        if "kinds of event" in ask[:40]:
            rows = []
            for i in range(n):
                about = ("self", "other", "nobody")[i % 3]
                rng = w.rng
                # Every other kind the person causes is a good one, so pride (good and their doing) is always
                # possible; a coin for those alone left some mock banks with no strong pride, by the request's hash.
                good = (i // 3) % 2 == 0 if about == "self" else rng.random() < 0.35
                # Ratings a competent teacher would give: an event the person caused is mostly their doing, and a
                # bad one they caused usually harms someone, so every feeling can come out at every strength and
                # the mock passes the coverage check (draft_bank.py) like a real bank must.
                rating = {"I": round(rng.uniform(0.5, 1.0), 2),
                          "g": round(rng.uniform(0.3, 1.0) if good else rng.uniform(-1.0, -0.3), 2),
                          "blame_self": round(rng.uniform(0.6, 1) if about == "self" else rng.uniform(0, 0.3), 2),
                          "blame_other": round(rng.uniform(0.4, 1) if about == "other" else 0.0, 2),
                          "h": round(rng.uniform(0.5, 1) if about == "self" and not good else
                                     rng.uniform(0, 0.5) if about == "other" and not good else 0.0, 2),
                          "u": round(rng.uniform(0, 1), 2)}
                tail = " {other}." if about == "other" else "."
                rows.append({"id": f"k_{w.word()}", "about": about, "rating": rating,
                             "memory": [w.phrase(4).capitalize() + tail for _ in range(4)]})
            return rows
        raise ValueError("mock: unknown drafting request")
