"""What the demo shows, built from the generator: characters and scenes from a bank, the briefing note with one
feeling's strength set by the viewer, and the request the model is sent.

Scenes come from the explore namespace, which no training, eval or fresh item uses. The strength the viewer sets
replaces that feeling's band in the note's feeling section; every other line of the note is the rules' and the
bank's, as in training. Nothing here writes character text: names, roles, places, topics and every sentence of
the note come from the bank.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ENTRY not in sys.path:
    sys.path.insert(0, ENTRY)

from eval.run_eval import clean_reply  # noqa: E402
from feeling_notes import load_values  # noqa: E402
from feeling_notes.bank import validate  # noqa: E402
from feeling_notes.feelings import FEELINGS  # noqa: E402
from feeling_notes.note import prompt_messages  # noqa: E402
from feeling_notes.scenes import levels, namespace_range, noted, scene_from_seed, words  # noqa: E402
from feeling_notes.words import BAND_ORDER  # noqa: E402

NAMESPACE = "explore"
SCENES_PER_CHARACTER = 6
SETTINGS_PATH = os.path.join(ENTRY, "eval", "eval_settings.json")


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Demo:
    def __init__(self, bank: dict, values: dict | None = None):
        self.values = values or load_values()
        self.bank = validate(bank, self.values)
        sources = {(p or {}).get("source", "") for p in (self.bank.get("provenance") or {}).values()}
        sources |= {r.get("source", "") for sec in ("people", "places", "topics", "kinds") for r in self.bank[sec]}
        self.placeholder = any(s.startswith("mock:") or not s for s in sources)
        self.sources = sorted(s for s in sources if s)
        self._scenes = None

    # ---- listings

    def characters(self) -> list:
        return [{"id": p["id"], "name": p["name"], "role": p.get("role", "")} for p in self.bank["people"]]

    def scenes_for(self, character: str, n: int = SCENES_PER_CHARACTER, max_scan: int = 20000) -> list:
        """The first n explore seeds whose speaker is the character, in seed order."""
        if character not in {p["id"] for p in self.bank["people"]}:
            raise KeyError(f"no character {character!r} in the bank")
        start, end = namespace_range(NAMESPACE, self.values)
        out = []
        for seed in range(start, min(end, start + max_scan)):
            sc = scene_from_seed(seed, NAMESPACE, self.bank, self.values)
            if sc.speaker["id"] == character:
                out.append({"seed": seed, "listener": sc.listener["name"], "place": sc.place["text"],
                            "topic": sc.topic["id"]})
                if len(out) == n:
                    break
        return out

    # ---- one request

    def scene(self, character: str, seed: int):
        sc = scene_from_seed(seed, NAMESPACE, self.bank, self.values)
        if sc.speaker["id"] != character:
            raise KeyError(f"seed {seed} is not a scene of {character!r}")
        return sc

    def rows_with(self, sc, feeling: str, band: str) -> list:
        """The rules' noted list with one feeling's band set: dropped at none, else placed by strength (stable for
        the rest, so equal bands keep the rules' order), at most max_in_note rows. The feeling keeps the target the scene gives it."""
        if feeling not in FEELINGS:
            raise KeyError(f"no feeling {feeling!r}")
        if band not in BAND_ORDER:
            raise KeyError(f"no strength {band!r}")
        rows = list(noted(sc, self.values))
        at = next((i for i, r in enumerate(rows) if r[0] == feeling), None)
        new = (feeling, band, levels(sc, self.values)[feeling].target)
        if at is not None:  # keep its place, so rows of equal band keep the rules' order
            rows[at] = new
        else:
            rows.append(new)
        rows = [r for r in rows if r[1] != "none"]
        rows.sort(key=lambda r: -BAND_ORDER.index(r[1]))  # stable
        return rows[: self.values["max_in_note"]]

    def request(self, character: str, seed: int, feeling: str, band: str) -> dict:
        sc = self.scene(character, seed)
        rows = self.rows_with(sc, feeling, band)
        return {"messages": prompt_messages(sc, self.bank, self.values, rows),
                "from_scene": words(sc, self.values)[feeling], "set": band,
                "speaker": sc.speaker["name"], "listener": sc.listener["name"], "place": sc.place["text"]}


def request_seed(character: str, seed: int, feeling: str, band: str, draw: int) -> int:
    """The sampling seed of one request: the same choices and draw give the same line."""
    key = json.dumps([character, seed, feeling, band, draw])
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")


def generation_settings() -> dict:
    """The eval's sampling settings (eval_settings.json), so the demo reads lines the way the eval does."""
    g = read_json(SETTINGS_PATH)["generation"]
    return {"temperature": g["temperature"], "top_p": g["top_p"], "top_k": g["top_k"], "max_tokens": g["max_tokens"]}


class LocalBase:
    """The base model on this machine through the entry's transformers backend. On MPS, half precision needs
    eager attention (the default attention gives wrong outputs there), so eager is passed."""

    def __init__(self, model: str, revision: str, device: str = "mps", dtype: str = "float16"):
        from eval.judge import TransformersBackend
        self.model, self.revision = model, revision
        self.backend = TransformersBackend(model, revision=revision, dtype=dtype, device=device,
                                           attn_implementation="eager", batch_size=1)

    def line(self, messages: list, sampling_seed: int, settings: dict) -> dict:
        import torch
        torch.manual_seed(sampling_seed)
        raw = self.backend.generate([messages], settings["max_tokens"], settings["temperature"])[0]
        return {"line": clean_reply(raw), "raw": raw}


def base_model_pin() -> tuple:
    """(model id, revision) of the base model, from the training config."""
    import yaml
    with open(os.path.join(ENTRY, "train", "sft_feeling_lines_lora.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg["model_name_or_path"], cfg["model_revision"]
