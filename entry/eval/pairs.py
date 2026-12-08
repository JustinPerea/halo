"""Reactivity pairs: the unit the eval scores, and the rule that picks each pair's feeling.

A seed gives one scene twice, identical except the speaker's reactivity, set to the low end of its spread in one
copy and to the high end in the other (feeling_notes.scenes.pair_from_seed). Each pair is asked about one
feeling: the one whose word rises most from the low copy to the high copy; ties go to the feeling with the
higher word in the high copy, then to a feeling drawn with Draws(seed) on the path ("order", "feeling"). A seed
with no pair, or whose pair has no feeling with a different word, is skipped.

These are the rules of the pair round (pilot/make_pair_items.py), moved here so the published eval can use them;
a test checks the two give the same pairs.

Two options, both off by default (the frozen unit and the eval as drawn so far use neither):

- quotas: {high word: count}. The draw is per note word, as the training items are drawn per cell: walking the
  seeds upward, a pair is taken only while the quota of its feeling's word in the high copy is short. A pair
  whose word has no quota, or whose quota is full, is skipped. word_quotas() splits a count evenly over words.
- shown_only: a pair is taken only when both copies' notes show its feeling. A v2 note shows at most two
  feelings, so the feeling whose word rises most can be left out of both notes; the writer then has nothing to
  show it from.
- feeling_cap (with quotas): no feeling takes more than this share of a word's quota (rounded down), so one
  feeling cannot fill a word on its own. On data-3's held-out bank about 70% of strong pairs are about pride.
"""
from __future__ import annotations

from feeling_notes.feelings import FEELINGS
from feeling_notes.rng import Draws
from feeling_notes.scenes import namespace_range, noted, pair_from_seed, words
from feeling_notes.words import band_index

# The words a pair's feeling can have in the high copy, strongest first. A pair's feeling rises by at least one
# word, so it is never "none" in the high copy. "slight" is left out for data-3: with v2 notes on its held-out bank
# no pair had it in 1.19 million seeds of the pilot (from 9010399), eval and fresh ranges (counted 7 December), so
# a quota for it would not fill. Other banks can differ: label set 2b, v1 notes on data-2's held-out bank, had 21
# of 100 pairs at slight. word_quotas() takes the words as an argument.
PAIR_WORDS = ("strong", "moderate", "mild")


def word_quotas(n: int, words=PAIR_WORDS) -> dict:
    """n split evenly over the words; the remainder goes one each to the words listed first (the strongest)."""
    if n < 0:
        raise ValueError(f"a pair count must be 0 or more, got {n}")
    base, extra = divmod(n, len(words))
    return {w: base + (i < extra) for i, w in enumerate(words)}


def shown_in_both(feeling: str, low, high, values: dict) -> bool:
    """Whether both copies' notes show the feeling."""
    return all(feeling in [r[0] for r in noted(s, values)] for s in (low, high))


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


def feeling_caps(quotas: dict, share: float) -> dict:
    """{word: the most pairs one feeling may take in that word}: share of its quota, rounded down, at least 1."""
    if not 0 < share <= 1:
        raise ValueError(f"a feeling cap is a share above 0 and at most 1, got {share}")
    return {w: max(1, int(q * share)) for w, q in quotas.items()}


def takes(feeling: str, word: str, taken: dict, quotas: dict | None, caps: dict | None) -> bool:
    """Whether a pair asked about `feeling` at `word` in the high copy still fits the quotas and caps."""
    if quotas is None:
        return True
    if taken.get(word, 0) >= quotas.get(word, 0):
        return False
    return caps is None or taken.get((feeling, word), 0) < caps[word]


def draw_pairs(namespace: str, n: int, bank: dict, values: dict, start: int | None = None,
               skip=frozenset(), quotas: dict | None = None, shown_only: bool = False,
               feeling_cap: float | None = None) -> list:
    """The first n pairs from `start` (default: the namespace's first seed) upward, skipping seeds in `skip`.

    With quotas ({high word: count}, summing to n) a pair is taken only while its word's quota is short; with
    feeling_cap only while its feeling's share of that word is under the cap; with shown_only only when both notes
    show its feeling (see the module's docstring).
    Returns a list of dicts: seed, feeling, low and high scenes, and the low and high words of the feeling.
    Raises ValueError when the namespace runs out first.
    """
    if quotas is not None and sum(quotas.values()) != n:
        raise ValueError(f"the quotas sum to {sum(quotas.values())}, not {n}")
    if feeling_cap is not None and quotas is None:
        raise ValueError("a feeling cap needs quotas")
    caps = None if feeling_cap is None else feeling_caps(quotas, feeling_cap)
    lo, hi = namespace_range(namespace, values)
    seed = lo if start is None else start
    out, taken = [], {}
    while len(out) < n:
        if seed >= hi:
            short = ""
            if quotas is not None:
                left = ", ".join(f"{w} {quotas[w] - taken.get(w, 0)}" for w in quotas if taken.get(w, 0) < quotas[w])
                short = f" (short: {left}" + ("" if caps is None else f"; caps per feeling {caps}") + ")"
            raise ValueError(f"found {len(out)} of {n} pairs before the end of namespace {namespace!r}{short}")
        if seed not in skip:
            pair = pair_from_seed(seed, namespace, bank, values)
            if pair is not None:
                low, high = pair
                lw, hw = words(low, values), words(high, values)
                feeling = choose_feeling(seed, lw, hw)
                if (feeling is not None
                        and takes(feeling, hw[feeling], taken, quotas, caps)
                        and (not shown_only or shown_in_both(feeling, low, high, values))):
                    for k in (hw[feeling], (feeling, hw[feeling])):
                        taken[k] = taken.get(k, 0) + 1
                    out.append({"seed": seed, "feeling": feeling, "low": low, "high": high,
                                "low_word": lw[feeling], "high_word": hw[feeling]})
        seed += 1
    return out
