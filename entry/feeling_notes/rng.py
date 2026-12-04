"""Seeded draws that do not depend on call order.

Every draw takes its own generator from a hash of (seed, path), so adding a draw in one place never shifts
the draws anywhere else, and the same seed gives the same result in any process whatever PYTHONHASHSEED is.
"""
from __future__ import annotations

import hashlib
import random


class Draws:
    def __init__(self, seed: int):
        self.seed = int(seed)

    def rng(self, *path) -> random.Random:
        key = "/".join([str(self.seed), *map(str, path)]).encode("utf-8")
        return random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))

    def choice(self, seq, *path):
        return self.rng(*path).choice(list(seq))

    def sample(self, seq, k, *path):
        return self.rng(*path).sample(list(seq), k)

    def uniform(self, lo, hi, *path):
        return self.rng(*path).uniform(lo, hi)

    def randint(self, lo, hi, *path):
        return self.rng(*path).randint(lo, hi)

    def shuffled(self, seq, *path):
        out = list(seq)
        self.rng(*path).shuffle(out)
        return out
