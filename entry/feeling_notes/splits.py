"""The entry's seed ranges, and the check that keeps them apart.

values.json holds one half-open range of seeds per namespace and the bank partition it needs. Four of them are
the entry's: train and dev read the training bank, eval and fresh read the held-out bank. The other two are
reserved and never used for the entry: explore (used to check the unit) and pilot (the judge checks and the
pair round, from 9000000 upward, with room for a top-up).
"""
from __future__ import annotations

ENTRY_NAMESPACES = ("train", "dev", "eval", "fresh")
RESERVED_NAMESPACES = ("explore", "pilot")
PARTITION_OF = {"train": "train", "dev": "train", "eval": "heldout", "fresh": "heldout"}
# Seeds from this one upward belong to the pilot, whatever its range in values.json says today.
PILOT_FLOOR = 9_000_000


def ranges(values: dict) -> dict:
    """{namespace: (start, end, partition)} for every namespace in values.json."""
    return {k: (v["start"], v["end"], v["partition"]) for k, v in values["splits"].items() if k != "about"}


def check_splits(values: dict) -> list:
    """Problems with the seed ranges, as sentences. An empty list means the ranges are sound.

    Checked: the four entry namespaces and the two reserved ones exist; every range is non-empty; no two
    ranges overlap; each entry namespace reads the bank partition PARTITION_OF names; no entry range reaches
    the pilot's floor.
    """
    r = ranges(values)
    problems = []
    for ns in ENTRY_NAMESPACES + RESERVED_NAMESPACES:
        if ns not in r:
            problems.append(f"namespace {ns!r} is missing")
    for ns, (start, end, _) in r.items():
        if not (isinstance(start, int) and isinstance(end, int) and start < end):
            problems.append(f"namespace {ns!r} has an empty or malformed range [{start}, {end})")
    names = sorted(r)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            (s1, e1, _), (s2, e2, _) = r[a], r[b]
            if s1 < e2 and s2 < e1:
                problems.append(f"namespaces {a!r} and {b!r} overlap")
    for ns, part in PARTITION_OF.items():
        if ns in r and r[ns][2] != part:
            problems.append(f"namespace {ns!r} must read the {part!r} bank, reads {r[ns][2]!r}")
        if ns in r and r[ns][1] > PILOT_FLOOR:
            problems.append(f"namespace {ns!r} reaches into the pilot's seeds (from {PILOT_FLOOR})")
    return problems
