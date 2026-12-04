"""The seed picker: scans seeds in order and keeps the ones that fill a quota of (feeling, band) cells.

A scene fills the cell of its strongest noted feeling and that feeling's band, or the (None, "none") cell when
nothing is noted. A seed fills at most one cell. The scan goes upward in seed order and takes a seed whenever
its cell is still short, so the result depends only on the arguments.
"""
from __future__ import annotations

from .feelings import FEELINGS
from .scenes import namespace_range, noted, scene_from_seed
from .words import BAND_ORDER

DEFAULT_MAX_SCAN = 1_000_000
NONE_CELL = (None, "none")
CELL_BANDS = BAND_ORDER[1:]  # slight to strong


def all_cells() -> list:
    """Every cell, in a fixed order: each feeling with each band from slight to strong, then the none cell."""
    return [(f, b) for f in FEELINGS for b in CELL_BANDS] + [NONE_CELL]


def top_strength(feeling: str, values: dict) -> float:
    """The largest strength the rules allow for a feeling.

    Strength is the distance of a level above the person's home. A level stops at 1, and the lowest home a
    person can have is the feeling's home plus the lowest jitter, clipped.
    """
    hm = values["person_spread"]["home"]
    lowest_home = min(max(values["feelings"][feeling]["home"] + hm["jitter_lo"], hm["clip_lo"]), hm["clip_hi"])
    return 1.0 - lowest_home


def reachable(cell: tuple, values: dict) -> bool:
    """Whether the rules can produce a scene for this cell.

    A band is in reach when its lower edge is below the feeling's top strength. A band whose lower edge only
    equals the top strength would need the lowest possible home and a level of exactly 1 at the same time, so it
    counts as out of reach. With the shipped values this leaves out happiness at moderate and strong: its home
    is high, so there is little room above it.
    """
    if cell == NONE_CELL:
        return True
    feeling, band = cell
    return values["bands"][band] < top_strength(feeling, values)


def reachable_cells(values: dict) -> list:
    """all_cells() without the cells the rules cannot produce, in the same order."""
    return [c for c in all_cells() if reachable(c, values)]


def cell_of(scene, values: dict) -> tuple:
    """The cell a scene fills: its strongest noted feeling and band, or the none cell."""
    rows = noted(scene, values)
    return (rows[0][0], rows[0][1]) if rows else NONE_CELL


def _check_quotas(quotas: dict) -> None:
    valid = set(all_cells())
    for cell, count in quotas.items():
        if cell not in valid:
            raise ValueError(f"unknown quota cell {cell!r}")
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"quota for {cell!r} must be a whole number of 0 or more, got {count!r}")


def pick(namespace: str, quotas: dict, bank: dict, values: dict, start: int | None = None,
         max_scan: int = DEFAULT_MAX_SCAN):
    """Scan seeds upward and return (chosen, scanned).

    quotas maps a cell (feeling, band) to a count. chosen is a list of (seed, cell) in seed order. scanned is how
    many seeds were looked at, the last taken one included. Raises ValueError at once when a quota asks for a
    cell the rules cannot produce (see reachable), and when a cell cannot be filled within max_scan seeds or
    before the namespace ends, naming the cell and how many were found.
    """
    _check_quotas(quotas)
    for cell, count in quotas.items():
        if count > 0 and not reachable(cell, values):
            raise ValueError(f"cell {cell!r} is out of reach: the top strength for {cell[0]} is "
                             f"{top_strength(cell[0], values):.2f} and {cell[1]} starts at {values['bands'][cell[1]]:.2f}")
    lo, hi = namespace_range(namespace, values)
    first = lo if start is None else start
    if not (lo <= first < hi):
        raise ValueError(f"start {first} is outside namespace {namespace!r} [{lo}, {hi})")
    last = min(hi, first + max_scan)
    need = {c: n for c, n in quotas.items() if n > 0}
    found = {c: 0 for c in need}
    chosen = []
    remaining = sum(need.values())
    seed = first
    while remaining > 0 and seed < last:
        cell = cell_of(scene_from_seed(seed, namespace, bank, values), values)
        seed += 1
        if cell in need and found[cell] < need[cell]:
            found[cell] += 1
            remaining -= 1
            chosen.append((seed - 1, cell))
    scanned = seed - first
    if remaining > 0:
        cell = next(c for c in need if found[c] < need[c])
        raise ValueError(f"cannot fill cell {cell!r}: found {found[cell]} of {need[cell]} in {scanned} seeds")
    return chosen, scanned


def quota_report(namespace: str, bank: dict, values: dict, n: int, start: int | None = None) -> dict:
    """How often each cell comes up in the first n seeds from the start of the namespace (or `start`).

    Returns {cell: count} for every cell, zeros included, so rare cells show before a quota is set.
    """
    lo, hi = namespace_range(namespace, values)
    first = lo if start is None else start
    if not (lo <= first and first + n <= hi):
        raise ValueError(f"seeds {first}..{first + n} are not inside namespace {namespace!r} [{lo}, {hi})")
    counts = {c: 0 for c in all_cells()}
    for seed in range(first, first + n):
        counts[cell_of(scene_from_seed(seed, namespace, bank, values), values)] += 1
    return counts
