"""Reactivity pairs: the unit the eval scores, and the rule that picks each pair's feeling.

A seed gives one scene twice, identical except the speaker's reactivity, set to the low end of its spread in one
copy and to the high end in the other (feeling_notes.scenes.pair_from_seed). Each pair is asked about one
feeling: the one whose word rises most from the low copy to the high copy; ties go to the feeling with the
higher word in the high copy, then to a feeling drawn with Draws(seed) on the path ("order", "feeling"). A seed
with no pair, or whose pair has no feeling with a different word, is skipped.

These are the rules of the pair round (pilot/make_pair_items.py), moved here so the published eval can use them;
a test checks the two give the same pairs.
"""
from __future__ import annotations

from feeling_notes.feelings import FEELINGS
from feeling_notes.rng import Draws
from feeling_notes.scenes import namespace_range, pair_from_seed, words
from feeling_notes.words import band_index


def choose_feeling(seed: int, low_words: dict, high_words: dict) -> str | None:
    """The feeling a pair is asked about, or None when no feeling's word differs."""
    rise = {f: band_index(high_words[f]) - band_index(low_words[f]) for f in FEELINGS}
    fell = [f for f in FEELINGS if rise[f] < 0]
    if fell:
        raise ValueError(f"seed {seed}: {', '.join(fell)} has a lower word in the high copy")
    if max(rise.values()) == 0:
        return None
    rank = {f: (rise[f], band_index(high_words[f])) for f in FEELINGS}
    top = max(rank.values())
    tied = [f for f in FEELINGS if rank[f] == top]  # in the order of FEELINGS
    return tied[0] if len(tied) == 1 else Draws(seed).choice(tied, "order", "feeling")


def draw_pairs(namespace: str, n: int, bank: dict, values: dict, start: int | None = None,
               skip=frozenset()) -> list:
    """The first n pairs from `start` (default: the namespace's first seed) upward, skipping seeds in `skip`.

    Returns a list of dicts: seed, feeling, low and high scenes, and the low and high words of the feeling.
    Raises ValueError when the namespace runs out first.
    """
    lo, hi = namespace_range(namespace, values)
    seed = lo if start is None else start
    out = []
    while len(out) < n:
        if seed >= hi:
            raise ValueError(f"found {len(out)} of {n} pairs before the end of namespace {namespace!r}")
        if seed not in skip:
            pair = pair_from_seed(seed, namespace, bank, values)
            if pair is not None:
                low, high = pair
                lw, hw = words(low, values), words(high, values)
                feeling = choose_feeling(seed, lw, hw)
                if feeling is not None:
                    out.append({"seed": seed, "feeling": feeling, "low": low, "high": high,
                                "low_word": lw[feeling], "high_word": hw[feeling]})
        seed += 1
    return out
