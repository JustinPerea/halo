"""Print how strength words spread under the rules, as Markdown tables, with no model involved.

Tables A and B show single and repeated largest kicks under the default values. Tables C and D run a seeded
mixture of generated people and events. Tables C and D explore what the rules can produce under one stated
mixture, and are not the distribution of any dataset.

Mixture: one person drawn from person_spread; 0 to 6 events with hours_before_scene uniform over 0 to 24;
each rating drawn uniformly over the rating form; kind drawn from eight placeholder kinds. Table D draws the
same count and events for each seed as Table C and differs only in the time of the most recent event, which is
moved to within 0.5 hours of the scene. A seed with 0 events gets one event in Table D (counted and reported),
so every seed has a most recent event.

Same arguments give byte-identical output. Use --json PATH to also write the numbers as JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ENTRY not in sys.path:
    sys.path.insert(0, ENTRY)

from feeling_notes import VALUES_PATH, load_values  # noqa: E402
from feeling_notes.feelings import (FEELINGS, Event, Rating, fade, kick,  # noqa: E402
                                    levels_at_scene, person_from_seed)
from feeling_notes.rng import Draws  # noqa: E402
from feeling_notes.words import BAND_ORDER, in_note, strength, word  # noqa: E402

KINDS = tuple(f"kind_{i}" for i in range(1, 9))
HOMES = (0.0, 0.2, 0.55)
A_HOURS = (0, 0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 24)
B_COUNTS = (1, 2, 3, 4, 5, 6)
B_SPACINGS = (0, 0.5, 1, 2, 4, 24)
RECENT_WITHIN = 0.5


def _cell(s: float, values: dict) -> str:
    return f"{s:.3f} {word(s, values)}"


def table_a(values: dict) -> dict:
    """One largest kick on a feeling; strength and word at later times, per home value."""
    half_life = values["feelings"]["happiness"]["half_life_hours"]
    rows = {}
    for home in HOMES:
        level = kick(home, values["k_max"])
        rows[str(home)] = [strength(fade(level, home, half_life, h), home) for h in A_HOURS]
    return {"hours": list(A_HOURS), "rows": rows}


def table_b(values: dict) -> dict:
    """n identical largest kicks spaced apart; strength right after the last one."""
    half_life = values["feelings"]["happiness"]["half_life_hours"]
    out = {}
    for home in (0.0, 0.2):
        grid = {}
        for n in B_COUNTS:
            cells = []
            for gap in B_SPACINGS:
                level = home
                for i in range(n):
                    if i:
                        level = fade(level, home, half_life, gap)
                    level = kick(level, values["k_max"])
                cells.append(strength(level, home))
            grid[str(n)] = cells
        out[str(home)] = grid
    return {"spacings": list(B_SPACINGS), "by_home": out}


def mixture_note(seed: int, values: dict, recent: bool):
    """Person, states and note for one seed of the mixture."""
    d = Draws(seed)
    person = person_from_seed(d, "person_1", values, KINDS)
    n = d.randint(0, 6, "mix", "n")
    if recent and n == 0:
        n = 1
    hours = [d.uniform(0.0, 24.0, "mix", "event", i, "hours") for i in range(n)]
    if recent and hours:
        hours[hours.index(min(hours))] = d.uniform(0.0, RECENT_WITHIN, "mix", "recent")
    events = []
    for i, h in enumerate(hours):
        rating = Rating(
            importance=d.uniform(0.0, 1.0, "mix", "event", i, "I"),
            goal_bearing=d.uniform(-1.0, 1.0, "mix", "event", i, "g"),
            blame_self=d.uniform(0.0, 1.0, "mix", "event", i, "blame_self"),
            blame_other=d.uniform(0.0, 1.0, "mix", "event", i, "blame_other"),
            harm_to_other=d.uniform(0.0, 1.0, "mix", "event", i, "h"),
            uncertainty=d.uniform(0.0, 1.0, "mix", "event", i, "u"),
        )
        events.append(Event(h, d.choice(KINDS, "mix", "event", i, "kind"), rating, f"target_{i + 1}"))
    states = levels_at_scene(person, events, values)
    return person, states, in_note(states, person, values)


def mixture_table(seeds: int, seed_base: int, values: dict, recent: bool) -> dict:
    per_feeling = {f: {w: 0 for w in BAND_ORDER} for f in FEELINGS}
    strongest = {w: 0 for w in BAND_ORDER}
    empty = 0
    added = 0
    for seed in range(seed_base, seed_base + seeds):
        person, states, note = mixture_note(seed, values, recent)
        if recent and Draws(seed).randint(0, 6, "mix", "n") == 0:
            added += 1
        strengths = {f: strength(states[f].level, person.home[f]) for f in FEELINGS}
        for f in FEELINGS:
            per_feeling[f][word(strengths[f], values)] += 1
        strongest[word(max(strengths.values()), values)] += 1
        if not note:
            empty += 1
    return {
        "per_feeling": {f: {w: c / seeds for w, c in b.items()} for f, b in per_feeling.items()},
        "strongest_band": {w: c / seeds for w, c in strongest.items()},
        "empty_note_share": empty / seeds,
        "single_event_added_seeds": added,
    }


def _pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def _md(header, rows) -> list:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines


def render(result: dict, values: dict) -> str:
    out = ["# Band spread", "",
           f"- seed base: {result['seed_base']}",
           f"- seeds: {result['seeds']}",
           f"- values.json SHA-256: {result['values_sha256']}", ""]
    a = result["table_a"]
    out += ["## Table A: one largest kick (K = k_max), strength and word after a delay", ""]
    out += _md(["home \\ hours"] + [str(h) for h in a["hours"]],
               [[home] + [_cell(s, values) for s in vals] for home, vals in a["rows"].items()])
    b = result["table_b"]
    for home, grid in b["by_home"].items():
        out += ["", f"## Table B: n identical largest kicks, home {home}, strength and word right after the last", ""]
        out += _md(["n \\ spacing hours"] + [str(g) for g in b["spacings"]],
                   [[n] + [_cell(s, values) for s in vals] for n, vals in grid.items()])
    for key, title in (("table_c", "Table C: seeded mixture"),
                       ("table_d", f"Table D: seeded mixture, most recent event within {RECENT_WITHIN} h")):
        t = result[key]
        out += ["", f"## {title}", "", "Share of seeds in each band, per feeling.", ""]
        out += _md(["feeling"] + list(BAND_ORDER),
                   [[f] + [_pct(t["per_feeling"][f][w]) for w in BAND_ORDER] for f in FEELINGS])
        out += ["", "Band of the strongest feeling.", ""]
        out += _md(list(BAND_ORDER), [[_pct(t["strongest_band"][w]) for w in BAND_ORDER]])
        out += ["", f"Share of seeds whose note would be empty: {_pct(t['empty_note_share'])}"]
        if "single_event_added_seeds" in t:
            out += ["", f"Seeds with 0 drawn events that got one event: {t['single_event_added_seeds']}"]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=20000)
    ap.add_argument("--seed-base", type=int, default=500000)
    ap.add_argument("--json", metavar="PATH")
    args = ap.parse_args(argv)
    values = load_values()
    with open(VALUES_PATH, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    result = {
        "seed_base": args.seed_base, "seeds": args.seeds, "values_sha256": sha,
        "table_a": table_a(values), "table_b": table_b(values),
        "table_c": mixture_table(args.seeds, args.seed_base, values, recent=False),
        "table_d": mixture_table(args.seeds, args.seed_base, values, recent=True),
    }
    sys.stdout.write(render(result, values))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
