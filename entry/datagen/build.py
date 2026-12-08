"""The last steps: dedupe the kept lines, check overlap with eval and fresh items, write the dataset rows and the run's report.

Dedupe: a line equal to an earlier kept line after lowercasing and keeping letters only is dropped, and so is a
line whose word 3-grams are near an earlier one (Jaccard at or above DEDUPE_NEAR). For a pair, both sides go
together.

Overlap: every training scene is compared with the first seeds of the eval and fresh namespaces (and with any
eval items file given) on the parts that vary (feeling_notes.overlap), and every training prompt is compared
with those items' prompts as exact text. Anything shared other than a strength pattern stops the build.

Provenance: every bank section and every row must name a model; a bank or row from the mock provider, or with
no source, is refused unless allow_mock is set, and then the card says the run is a mock.
"""
from __future__ import annotations

import os
from collections import Counter, defaultdict

from .common import source_name, write_json, write_jsonl
from feeling_notes.overlap import jaccard, normal, scene_overlap, word_grams
from feeling_notes.scenes import scene_from_seed

DEDUPE_NEAR = 0.8
DEDUPE_N = 3


def check_provenance(bank: dict, allow_mock: bool) -> list:
    """Problems with where a bank's text came from, as sentences."""
    out = []
    prov = bank.get("provenance") or {}
    for sec in ("template", "people", "places", "topics", "kinds"):
        src = (prov.get(sec) or {}).get("source")
        if not src:
            out.append(f"{bank['partition']} bank: section {sec} names no model")
        elif src.startswith("mock:") and not allow_mock:
            out.append(f"{bank['partition']} bank: section {sec} comes from the mock provider")
    for sec in ("people", "places", "topics", "kinds"):
        for r in bank.get(sec, []):
            if not r.get("source"):
                out.append(f"{bank['partition']} bank: {sec} entry {r.get('id')} names no model")
                break
    return out


def dedupe(kept: list) -> tuple:
    """(kept without duplicates, number dropped). Pairs are kept or dropped as a whole."""
    groups, order = defaultdict(list), []
    for it, line, d in kept:
        key = it.get("pair_id") or it["item_id"]
        if key not in groups:
            order.append(key)
        groups[key].append((it, line, d))
    seen_exact, index, grams_list = set(), defaultdict(set), []
    out, dropped = [], 0
    for key in order:
        group = groups[key]
        lines = [normal(line) for _, line, _ in group]
        gs = [word_grams(line, DEDUPE_N) for _, line, _ in group]
        dup = any(n in seen_exact for n in lines)
        if not dup:
            for g in gs:
                cands = set()
                for x in g:
                    cands |= index.get(x, set())
                if any(jaccard(g, grams_list[j]) >= DEDUPE_NEAR for j in cands):
                    dup = True
                    break
        if dup:
            dropped += len(group)
            continue
        for n, g in zip(lines, gs):
            seen_exact.add(n)
            j = len(grams_list)
            grams_list.append(g)
            for x in g:
                index[x].add(j)
        out += group
    return out, dropped


def overlap_check(kept: list, train_bank: dict, heldout_bank: dict, values: dict, n_seeds: int,
                  eval_items: list | None = None) -> dict:
    """Overlap of the kept training scenes with eval and fresh scenes; `leaks` lists anything that stops a build."""
    seeds = sorted({it["seed"] for it, _, _ in kept})
    train_scenes = [scene_from_seed(s, "train", train_bank, values) for s in seeds]
    report, leaks = {}, []
    held = {}
    for ns in ("eval", "fresh"):
        from feeling_notes.scenes import namespace_range
        lo, hi = namespace_range(ns, values)
        held[ns] = [scene_from_seed(s, ns, heldout_bank, values) for s in range(lo, min(hi, lo + n_seeds))]
    if eval_items:
        extra = sorted({it["seed"] for it in eval_items if it.get("namespace") in ("eval", "fresh")})
        have = {s.seed for s in held["eval"] + held["fresh"]}
        for s in extra:
            if s not in have:
                ns = "eval" if s < values["splits"]["fresh"]["start"] else "fresh"
                held[ns].append(scene_from_seed(s, ns, heldout_bank, values))
    for ns, scenes in held.items():
        r = scene_overlap(train_scenes, train_bank, scenes, heldout_bank, values)
        report[ns] = r
        shared = {p: c for p, c in r["sharing_part"].items() if p != "strengths" and c}
        if shared or r["note_content_near"] or r["sharing_all_but_strengths"]:
            leaks.append(f"train~{ns}: {shared}, near notes {r['note_content_near']}")
    prompts = {it["messages"][1]["content"] for it, _, _ in kept}
    held_prompts = {it["messages"][1]["content"] for it in (eval_items or [])}
    same = len(prompts & held_prompts)
    if same:
        leaks.append(f"{same} training prompts equal an eval item's prompt")
    report["exact_prompts_shared"] = same
    report["training_scenes"] = len(train_scenes)
    report["leaks"] = leaks
    return report


# Why a kept line passed the filter, as a code. Rows carry the filter's verdict and this code only, never the
# filter model's words: its output is not published (Nebius Token Factory's terms on published output; Halo
# Coordinator's decision of 2026-12-05, PLAN.md piece 9).
FILTER_REASONS = {
    "single": "within_band_of_note",       # read within settings' `within` bands of the note's word
    "none": "calm_enough_for_empty_note",  # a note with no feeling: read at or below none_item_keep_up_to
    "pair": "within_band_and_ordered",     # both sides within band, the high side read at least as strong
}


def avoid_problems(rows: list, banks: list, values: dict) -> list:
    """Problems that stop a build: a dataset row or a bank string that uses a word of the run's avoid file
    (feeling_notes/avoid.py). Empty when the run has no avoid file (a mock run)."""
    from feeling_notes.avoid import hit
    from feeling_notes.bank import all_strings
    pats = values.get("avoid_patterns")
    if not pats:
        return []
    out = []
    bad_rows = [i for i, r in enumerate(rows) if any(hit(m["content"], pats) for m in r["messages"])]
    if bad_rows:
        out.append(f"{len(bad_rows)} rows use a word of the avoid file (first row {bad_rows[0]})")
    for b in banks:
        bad = [s for s in all_strings(b) if hit(s, pats)]
        if bad:
            out.append(f"the {b['partition']} bank has {len(bad)} strings using a word of the avoid file")
    return out


def rows_of(kept: list, teacher: str, filter_source: str) -> list:
    rows = []
    for it, line, d in kept:
        rows.append({
            "messages": it["messages"] + [{"role": "assistant", "content": line}],
            "item_id": it["item_id"], "seed": it["seed"], "speaker": it["speaker"], "listener": it["listener"],
            "noted": it["noted"], "chosen_for": it["chosen_for"], "pair_id": it.get("pair_id"),
            "pair_side": it.get("pair_side"), "pair_feeling": it.get("pair_feeling"),
            "filter_feeling": d["feeling"], "filter_verdict": "keep", "filter_reason": FILTER_REASONS[d["kind"]],
            "teacher": teacher, "filter": filter_source,
        })
    return rows


RUN_REPORT = """# {title}

{mock}Record of one data run. Not published: the Hub dataset card comes from cards/fill_cards.py.

Each row is one spoken line for a game character. The prompt is a briefing note that states the character's
feelings with strength words; the line is meant to show each feeling at the strength the note gives it,
without naming it.

## How it was made

- The bank (cast, places, topics, event kinds with their ratings, the note's headings and wording, the fixed
  prompt) was drafted by {drafters}. Strength words come from rules applied to seeded events, not from a model.
- Lines: {teacher} wrote {k} candidates per note.
- Filter: plain checks (one line, at most {max_words} words, no digits, no stage directions, no feeling noun for
  a feeling the note states), then {filter} read each candidate's strength; a candidate within {within} word of
  the note's word was kept. Pairs (the same scene with low and high reactivity) were kept only when the high
  line read at least as strong as the low one.
- Seeds: training scenes come from seeds {train_lo} to {train_hi} with the training bank. The eval reads a
  separate held-out bank, with no shared names, places, topics or event sentences.
- Generated with: {generated_with}.

## Contents

- Rows: {rows} ({singles} single scenes, {pair_rows} rows from {pairs} pairs).
- Rows per strength word of the note: {per_word}.
- Dropped as duplicates: {dupes}.

## Fields

`messages` (system, user, assistant), `item_id`, `seed`, `speaker`, `listener`, `noted` (feeling, word,
target), `chosen_for`, `pair_id`, `pair_side`, `pair_feeling`, `filter_feeling` (the feeling the filter was asked
about), `filter_verdict`, `filter_reason` (a code; the filter model's own words are not published), `teacher`,
`filter`.
"""


def punctuation_rows(rows: list) -> list:
    """Problems for rows whose spoken line fails the enforced speech check (datagen/speech.py): no dash, no
    semicolon and no ellipsis reaches a row, whatever the filter settings say."""
    from .speech import punctuation_problems
    bad = [r["item_id"] for r in rows if punctuation_problems(r["messages"][-1]["content"])]
    return [f"{len(bad)} rows hold a dash, a semicolon or an ellipsis (first {bad[:3]})"] if bad else []


def proverb_rows(rows: list) -> list:
    """Problems for rows whose spoken line quotes a stock proverb or frames a saying (datagen/speech.py
    proverb_problems), whatever the filter settings say."""
    from .speech import proverb_problems
    bad = [r["item_id"] for r in rows if proverb_problems(r["messages"][-1]["content"])]
    return [f"{len(bad)} rows quote a proverb or frame a saying (first {bad[:3]})"] if bad else []


def feeling_group_rows(rows: list, groups) -> list:
    """Problems for rows whose spoken line uses a feeling-word group the filter settings drop
    (plain.filter_feeling_groups; datagen/speech.py feeling_group_problems)."""
    from .speech import feeling_group_problems
    bad = [r["item_id"] for r in rows if feeling_group_problems(r["messages"][-1]["content"], groups or [])]
    return [f"{len(bad)} rows use a dropped feeling-word group {sorted(groups)} (first {bad[:3]})"] if bad else []


def stated_feeling_rows(rows: list, nouns: dict) -> list:
    """Problems for rows whose spoken line names a feeling its note states, in any form (datagen/speech.py
    stated_feeling_words), whatever the filter settings say."""
    from .speech import stated_feeling_words
    bad = [r["item_id"] for r in rows if stated_feeling_words(r["messages"][-1]["content"], r, nouns)]
    return [f"{len(bad)} rows name a feeling their note states (first {bad[:3]})"] if bad else []


def addressee_rows(rows: list) -> list:
    """Problems for rows whose line calls someone in the note other than the row's listener by name
    (datagen/speech.py addresses_other), whatever the filter settings say."""
    from .speech import addresses_other
    bad = [r["item_id"] for r in rows if addresses_other(r["messages"][-1]["content"], r)]
    return [f"{len(bad)} rows call someone other than the listener by name (first {bad[:3]})"] if bad else []


def bank_drafters(banks: list) -> list:
    """Every "<service>: <model>" that drafted or repaired a section of the given banks, from their provenance."""
    out = set()
    for b in banks:
        prov = b.get("provenance") or {}
        for sec, p in prov.items():
            if isinstance(p, dict) and p.get("source"):
                out.add(p["source"])
        for rep in prov.get("template_repairs", []):
            if rep.get("source"):
                out.add(rep["source"])
    return sorted(out)


def run_report_text(rows: list, settings: dict, filt: dict, values: dict, dupes: int, mock: bool, title: str,
                    drafters: list | None = None) -> str:
    t = settings["teacher"]
    writer = source_name(t.get("lines_provider", t["provider"]), t.get("lines_model", t["model"]))
    gen = sorted({r["teacher"] for r in rows}) or [writer]
    drafters = drafters or [source_name(t["provider"], t["model"])]
    per_word = Counter()
    for r in rows:
        if r["pair_id"]:
            continue
        per_word[r["chosen_for"][1]] += 1
    singles = sum(1 for r in rows if not r["pair_id"])
    return RUN_REPORT.format(
        title=title, mock="**This is a mock run: every string comes from a local stand-in, not a model.**\n\n"
        if mock else "", teacher=gen[0], drafters=", ".join(drafters), k=settings["lines"]["k"], max_words=filt["plain"]["max_words"],
        filter=sorted({r["filter"] for r in rows})[0] if rows else "the filter model", within=filt["within"],
        train_lo=values["splits"]["train"]["start"], train_hi=values["splits"]["train"]["end"] - 1,
        generated_with=", ".join(sorted(set(drafters) | set(gen))), rows=len(rows), singles=singles, pair_rows=len(rows) - singles,
        pairs=(len(rows) - singles) // 2,
        per_word=", ".join(f"{w} {per_word[w]}" for w in ("none", "slight", "mild", "moderate", "strong")),
        dupes=dupes)


def write_dataset(run: str, rows: list, run_report: str, report: dict) -> None:
    """RUN/dataset/ holds only the files that are published (the rows); the run's own records, run_report.md and
    build_report.json, stay in RUN/ beside it. The dataset card is written by cards/fill_cards.py."""
    out_dir = os.path.join(run, "dataset")
    write_jsonl(os.path.join(out_dir, "data", "train.jsonl"), rows)
    write_jsonl(os.path.join(out_dir, "halo_train.jsonl"), [{"messages": r["messages"]} for r in rows])
    with open(os.path.join(run, "run_report.md"), "w", encoding="utf-8") as f:
        f.write(run_report)
    write_json(os.path.join(run, "build_report.json"), report)
