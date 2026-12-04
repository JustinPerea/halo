"""Agreement statistics between the strengths the rules gave (truth) and a judge's reading (guess).

Standard library only. A guess of None means the judge gave no readable answer. None counts as wrong for
exact and within_one and is reported as its own rate. Statistics that need a number on both sides (signed
error, kappa, Spearman) use only the pairs where the guess is not None.
"""
from __future__ import annotations

import math
import os
import sys

_ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ENTRY not in sys.path:
    sys.path.insert(0, _ENTRY)

from feeling_notes.rng import Draws  # noqa: E402

BANDS = ("none", "slight", "mild", "moderate", "strong")
_IDX = {b: i for i, b in enumerate(BANDS)}
K = len(BANDS)


def _check(truth, guess):
    if len(truth) != len(guess):
        raise ValueError("truth and guess must have the same length")


def _pairs(truth, guess):
    _check(truth, guess)
    return [(_IDX[t], _IDX[g]) for t, g in zip(truth, guess) if g is not None]


def confusion(truth, guess):
    """5 by 5 plus a sixth column for None. Rows are truth, columns are guess, in band order."""
    _check(truth, guess)
    m = [[0] * (K + 1) for _ in range(K)]
    for t, g in zip(truth, guess):
        m[_IDX[t]][K if g is None else _IDX[g]] += 1
    return m


def none_rate(truth, guess):
    _check(truth, guess)
    return sum(g is None for g in guess) / len(guess) if guess else 0.0


def exact(truth, guess):
    _check(truth, guess)
    return sum(t == g for t, g in zip(truth, guess)) / len(truth) if truth else 0.0


def within_one(truth, guess):
    _check(truth, guess)
    if not truth:
        return 0.0
    return sum(g is not None and abs(_IDX[t] - _IDX[g]) <= 1 for t, g in zip(truth, guess)) / len(truth)


def off_by_three_or_more(truth, guess):
    """A count, not a share. A None guess is not counted here."""
    return sum(abs(t - g) >= 3 for t, g in _pairs(truth, guess))


def mean_signed_error(truth, guess):
    """Average of (guess - truth) in band steps; positive means the judge reads stronger than truth."""
    p = _pairs(truth, guess)
    return sum(g - t for t, g in p) / len(p) if p else None


def quadratic_weighted_kappa(truth, guess):
    """1 - (weighted observed disagreement / weighted disagreement expected by chance).

    Weight for a miss of d steps is d squared. All five bands are always the categories, so a column that
    is never used still counts. Returns None when chance disagreement is 0 (both sides constant).
    """
    p = _pairs(truth, guess)
    n = len(p)
    if n == 0:
        return None
    obs = [[0] * K for _ in range(K)]
    for t, g in p:
        obs[t][g] += 1
    rows = [sum(obs[i]) for i in range(K)]
    cols = [sum(obs[i][j] for i in range(K)) for j in range(K)]
    num = den = 0.0
    for i in range(K):
        for j in range(K):
            w = (i - j) ** 2
            num += w * obs[i][j]
            den += w * rows[i] * cols[j] / n
    if den == 0:
        return None
    return 1.0 - num / den


def _ranks(xs):
    """Ranks starting at 1, tied values share the average of the ranks they cover."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(truth, guess):
    """Pearson correlation of average ranks. None when either side is constant or fewer than 2 pairs."""
    p = _pairs(truth, guess)
    if len(p) < 2:
        return None
    rx, ry = _ranks([t for t, _ in p]), _ranks([g for _, g in p])
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(sxx * syy)


def per_band_recall(truth, guess):
    """For each band, the share of items with that truth that got that exact guess (None if no such items)."""
    _check(truth, guess)
    out = {}
    for b in BANDS:
        rows = [g for t, g in zip(truth, guess) if t == b]
        out[b] = sum(g == b for g in rows) / len(rows) if rows else None
    return out


def constant_floors(truth):
    """What a judge scores by always giving the same band: {band: {"exact", "within_one"}}."""
    n = len(truth)
    out = {}
    for c in BANDS:
        ex = sum(t == c for t in truth)
        w1 = sum(abs(_IDX[t] - _IDX[c]) <= 1 for t in truth)
        out[c] = {"exact": ex / n if n else 0.0, "within_one": w1 / n if n else 0.0}
    return out


def compressed_floor(truth):
    """Best scores for a judge that never says none or strong (none reads as slight, strong as moderate)."""
    squeeze = {"none": "slight", "strong": "moderate"}
    mapped = [squeeze.get(t, t) for t in truth]
    return {"exact": exact(truth, mapped), "within_one": within_one(truth, mapped)}


def bootstrap_interval(truth, guess, statistic, n=2000, seed=0, level=0.95):
    """Percentile interval (lo, hi) of statistic(truth, guess) over n resamples of the items with replacement.

    Resample i uses its own generator from Draws(seed).rng("bootstrap", i), so results are the same on
    every run. Resamples where the statistic is None are left out; (None, None) if all are.
    """
    _check(truth, guess)
    m = len(truth)
    if m == 0:
        return (None, None)
    draws = Draws(seed)
    vals = []
    for i in range(n):
        r = draws.rng("bootstrap", i)
        idx = [r.randrange(m) for _ in range(m)]
        v = statistic([truth[j] for j in idx], [guess[j] for j in idx])
        if v is not None:
            vals.append(v)
    if not vals:
        return (None, None)
    vals.sort()
    a = (1 - level) / 2
    lo = vals[min(len(vals) - 1, max(0, int(math.floor(a * len(vals)))))]
    hi = vals[min(len(vals) - 1, max(0, int(math.ceil((1 - a) * len(vals))) - 1))]
    return (lo, hi)


def summary(truth, guess, bootstrap_n=0, seed=0):
    """Every statistic as one dict. bootstrap_n > 0 adds 95% intervals for exact, within_one and kappa."""
    s = {
        "n": len(truth),
        "none_rate": none_rate(truth, guess),
        "confusion": confusion(truth, guess),
        "exact": exact(truth, guess),
        "within_one": within_one(truth, guess),
        "off_by_three_or_more": off_by_three_or_more(truth, guess),
        "mean_signed_error": mean_signed_error(truth, guess),
        "quadratic_weighted_kappa": quadratic_weighted_kappa(truth, guess),
        "spearman": spearman(truth, guess),
        "per_band_recall": per_band_recall(truth, guess),
        "constant_floors": constant_floors(truth),
        "compressed_floor": compressed_floor(truth),
    }
    if bootstrap_n:
        s["intervals"] = {
            name: bootstrap_interval(truth, guess, fn, bootstrap_n, seed)
            for name, fn in (("exact", exact), ("within_one", within_one),
                             ("quadratic_weighted_kappa", quadratic_weighted_kappa))}
    return s


def _f(x, digits=3):
    return "n/a" if x is None else f"{x:.{digits}f}"


def format_summary(s):
    """The summary as a plain Markdown block with the confusion table."""
    lines = [f"Pairs: {s['n']}   unreadable answers: {_f(s['none_rate'])}", "",
             f"- exact: {_f(s['exact'])}", f"- within one band: {_f(s['within_one'])}",
             f"- off by three or more: {s['off_by_three_or_more']}",
             f"- mean signed error: {_f(s['mean_signed_error'])}",
             f"- quadratic weighted kappa: {_f(s['quadratic_weighted_kappa'])}",
             f"- Spearman: {_f(s['spearman'])}"]
    for name, (lo, hi) in s.get("intervals", {}).items():
        lines.append(f"- 95% interval for {name}: {_f(lo)} to {_f(hi)}")
    cf = s["compressed_floor"]
    lines += [f"- ceiling for a judge that never says none or strong: exact {_f(cf['exact'])}, "
              f"within one {_f(cf['within_one'])}", "", "Constant answers (exact / within one):", ""]
    lines += [f"- always {b}: {_f(v['exact'])} / {_f(v['within_one'])}" for b, v in s["constant_floors"].items()]
    lines += ["", "Recall per band: " + ", ".join(f"{b} {_f(v)}" for b, v in s["per_band_recall"].items()), "",
              "Confusion (rows truth, columns judge):", "",
              "| truth \\ judge | " + " | ".join(BANDS) + " | unreadable |",
              "|---|" + "---|" * (K + 1)]
    for b, row in zip(BANDS, s["confusion"]):
        lines.append(f"| {b} | " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines) + "\n"
