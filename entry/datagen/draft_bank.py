"""Draft a bank with the teacher model, one section at a time, and check it before it is used.

Sections, in order: the shared template (drafted once, for the training bank, and copied into the held-out
bank), then people, places, topics and event kinds. Each section's reply is read as JSON and checked on its own
(feeling_notes.bank.validate, with neutral filler in the other sections), and a section that fails is asked
again with the reason, up to draft_attempts times. Every record carries "source" ("<service>: <model>"), and
bank["provenance"] records which model drafted each section, the attempt, and when.

The held-out bank is drafted second and is shown the training bank's names and phrases to avoid. After both
are drafted, any exact or near-duplicate content string between them (feeling_notes.overlap.bank_overlap) sends
the held-out section that holds it back to the teacher.

Then the spread check: the rules run over the first seeds of a namespace that reads the bank, and the strongest
word of each scene is counted. A word that never comes up, or one that dominates, sends the event kinds back to
the teacher with the counts (settings.json, "spread"). No rating is edited by hand.

With it, the coverage check (settings.json, "coverage"): over the first seeds of the same namespace, every feeling
must be noted in a minimum share of scenes, and in a training bank every (feeling, band) cell the rules can reach
must come out as a scene's strongest feeling a minimum number of times, so the items step can fill it. A bank that
fails sends the event kinds back with the counts and how each feeling arises from a kind's ratings (prompts.json
"feeling_causes"). data-1's first banks passed the spread check with no guilt or shame at all (Dec 6): every kind
rated harm to others low, and the spread check only counts the strongest word over all feelings.
"""
from __future__ import annotations

import copy
import json
import time

from .common import fill, json_from_reply, source_name
from feeling_notes import load_values, v1_values
from feeling_notes.bank import ABOUT, HEADINGS, RATING_KEYS, _content_texts, validate
from feeling_notes.feelings import FEELINGS
from feeling_notes.overlap import NEAR, bank_overlap, char_grams, jaccard
from feeling_notes.pick import NONE_CELL, all_cells, quota_report, reachable_cells
from feeling_notes.scenes import namespace_range, noted, scene_from_seed
from feeling_notes.words import BAND_ORDER

SECTIONS = ("people", "places", "topics", "kinds")
TEMPLATE_KEYS = ("headings", "feel_phrases", "band_words", "aim", "feel_none", "mind_none", "fixed_prompt")
SPREAD_NAMESPACE = {"train": "train", "heldout": "eval"}
_WORDS = ("alpha", "bravo", "delta", "echo", "golf", "hotel", "india", "juliet", "kilo", "lima", "oscar",
          "papa", "quebec", "romeo", "sierra", "tango", "whiskey", "yankee", "zulu")


class DraftFailed(RuntimeError):
    pass


def coverage_counts(namespace: str, bank: dict, values: dict, n: int) -> tuple:
    """({cell: scenes whose strongest noted feeling and band is the cell}, {feeling: scenes where the rules put it
    at slight or above}) over the first n seeds of the namespace. The shares count what the rules produce, as the
    v1 note listed it (up to max_in_note feelings), not what a v2 note shows: the check asks whether the bank's
    events can raise each feeling. The strongest feeling, and so the cell, is the same either way."""
    lo, hi = namespace_range(namespace, values)
    if lo + n > hi:
        raise ValueError(f"{n} seeds do not fit in namespace {namespace!r}")
    cells = {c: 0 for c in all_cells()}
    per_feeling = {f: 0 for f in FEELINGS}
    rules = v1_values(values)
    for seed in range(lo, lo + n):
        rows = noted(scene_from_seed(seed, namespace, bank, rules), rules)
        cells[(rows[0][0], rows[0][1]) if rows else NONE_CELL] += 1
        for f in {r[0] for r in rows}:
            per_feeling[f] += 1
    return cells, per_feeling


def coverage_report(partition: str, cells: dict, per_feeling: dict, n: int, cov: dict, values: dict) -> dict:
    """The coverage check's verdict from the counts. Short cells are checked for a training bank only: the
    held-out bank is read by pairs, which need a feeling present, not a quota per cell."""
    short = []
    if partition == "train":
        short = [c for c in reachable_cells(values) if c != NONE_CELL and cells[c] < cov["train_min_per_cell"]]
    thin = [f for f in FEELINGS if per_feeling[f] < cov["min_share_per_feeling"] * n]
    return {"seeds": n, "per_feeling": per_feeling,
            "share_per_feeling": {f: round(per_feeling[f] / n, 4) for f in FEELINGS},
            "cells": {f"{c[0]} {c[1]}": k for c, k in cells.items() if c != NONE_CELL},
            "short_cells": [f"{c[0]} {c[1]}" for c in short], "thin_feelings": thin}


def _shortfall(report: dict) -> int:
    """How much a report fails by: thin feelings and missing words weigh more than short cells."""
    cov = report.get("coverage") or {}
    return (100 * (len(cov.get("thin_feelings") or []) + len(report.get("missing") or []))
            + 10 * bool(report.get("dominates")) + len(cov.get("short_cells") or []))


def report_fails(report: dict) -> bool:
    """Whether a spread report (with its coverage) still asks for a redraft."""
    cov = report.get("coverage") or {}
    return bool(report.get("missing") or report.get("dominates") or cov.get("short_cells")
                or cov.get("thin_feelings"))


def _filler(partition: str) -> dict:
    """A neutral bank used only to check one drafted section on its own; never written anywhere."""
    w = _WORDS
    people = [{"id": f"f{w[i]}", "name": f"Filler {w[i].title()}", "role": "filler", "cares": ["filler"],
               "talk": ["filler"]} for i in range(8)]
    places = [{"id": f"f{w[i]}", "text": f"filler {w[i]}"} for i in range(6)]
    topics = [{"id": f"f{w[i]}", "belief": ["filler"], "want": ["filler"], "stance": ["filler"]} for i in range(8)]
    kinds = [{"id": f"f{w[i]}", "about": "nobody",
              "rating": {"I": 0.5, "g": 0.0, "blame_self": 0.0, "blame_other": 0.0, "h": 0.0, "u": 0.0},
              "memory": [f"filler {w[i]}"]} for i in range(16)]
    return {"about": "filler", "partition": partition, "people": people, "places": places, "topics": topics,
            "kinds": kinds, "headings": {k: k for k in HEADINGS}, "feel_phrases": {f: "filler" for f in FEELINGS},
            "band_words": {b: f"grade {w[i]}" for i, b in enumerate(BAND_ORDER)},  # no word of feel_phrases
            "aim": {"at": "filler {name}", "nobody": "filler"}, "feel_none": "filler", "mind_none": "filler",
            "fixed_prompt": {"system": "filler", "ask": "filler {listener}"}}


def _shape(section: str, value, count: int | None):
    """Keep only the keys the schema names, in a fixed order, and check the basic shape. Raises ValueError."""
    if section == "template":
        if not isinstance(value, dict):
            raise ValueError("the answer must be a JSON object")
        missing = [k for k in TEMPLATE_KEYS if k not in value]
        if missing:
            raise ValueError(f"keys missing: {missing}")
        return {k: value[k] for k in TEMPLATE_KEYS}
    if not isinstance(value, list):
        raise ValueError("the answer must be a JSON array")
    if count is not None and len(value) < count:
        raise ValueError(f"asked for {count} entries, got {len(value)}")
    keys = {"people": ("id", "name", "role", "cares", "talk"), "places": ("id", "text"),
            "topics": ("id", "belief", "want", "stance"), "kinds": ("id", "about", "rating", "memory")}[section]
    out = []
    for i, row in enumerate(value):
        if not isinstance(row, dict):
            raise ValueError(f"entry {i} is not an object")
        miss = [k for k in keys if k not in row]
        if miss:
            raise ValueError(f"entry {i} lacks {miss}")
        rec = {k: row[k] for k in keys}
        if section == "kinds":
            if rec["about"] not in ABOUT:
                raise ValueError(f"entry {i}: about must be one of {list(ABOUT)}")
            if not isinstance(rec["rating"], dict) or sorted(rec["rating"]) != sorted(RATING_KEYS):
                raise ValueError(f"entry {i}: rating must have exactly the keys {list(RATING_KEYS)}")
        out.append(rec)
    return out


def check_section(section: str, value, partition: str, values: dict) -> None:
    """Validate one section inside an otherwise neutral bank. Raises ValueError naming the problem."""
    bank = _filler(partition)
    if section == "template":
        bank.update(value)
    else:
        bank[section] = value
    validate(bank, values)


def record_problems(section: str, value: list, partition: str, values: dict) -> dict:
    """{index: reason} for each record of a list section that fails the bank's checks on its own: the record is put
    in place of one record of the neutral filler section, so every problem in the answer is found, not only the
    first. Checks across records (two people with one name) are left to check_section on the whole section."""
    base = _filler(partition)[section]
    out = {}
    for i, rec in enumerate(value):
        trial = copy.deepcopy(base)
        trial[0] = rec
        try:
            check_section(section, trial, partition, values)
        except ValueError as e:
            out[i] = str(e).replace(f"{section}[0]", f"{section}[{i}]")
    return out


def section_strings(bank: dict, section: str) -> list:
    """The content strings one section of a bank puts into notes."""
    out = []
    for r in bank.get(section, []):
        if section == "people":
            out += [r["name"], r["role"], *r["cares"], *r["talk"]]
        elif section == "places":
            out.append(r["text"])
        elif section == "topics":
            out += [*r["belief"], *r["want"], *r["stance"]]
        elif section == "kinds":
            out += r["memory"]
    return out


def section_clashes(train: dict, heldout: dict, section: str, near: float = NEAR) -> list:
    """Held-out strings of one section that equal, or are near (character 5-gram Jaccard), a training string."""
    theirs = set(_content_texts(train))
    grams = [char_grams(t) for t in theirs]
    out = []
    for s in section_strings(heldout, section):
        g = char_grams(s)
        if s in theirs or any(jaccard(g, h) >= near for h in grams):
            out.append(s)
    return out


MAX_NAMED = 40  # clashing strings named in one request to draft a section again


def record_clashes(train: dict, heldout: dict, section: str, near: float = NEAR) -> dict:
    """{record index: [its strings that equal or are near a training string]} for one held-out section."""
    out = {}
    for i, rec in enumerate(heldout.get(section, [])):
        hits = section_clashes(train, {section: [rec]}, section, near)
        if hits:
            out[i] = hits
    return out


def _context(bank: dict) -> str:
    people = "; ".join(f"{p['name']} ({p['role']})" for p in bank.get("people", []))
    return people or "not drafted yet"


def _summary(r: dict) -> str:
    cov = r.get("coverage") or {}
    bits = []
    if r.get("missing"):
        bits.append(f"words never out: {', '.join(r['missing'])}")
    if r.get("dominates"):
        bits.append(f"{r['dominates']} dominates")
    if cov.get("thin_feelings"):
        bits.append(f"thin feelings: {', '.join(cov['thin_feelings'])}")
    if cov.get("short_cells"):
        bits.append(f"{len(cov['short_cells'])} short cells")
    return "; ".join(bits) or "passes"


def _avoid_list(other: dict | None) -> list:
    if not other:
        return []
    return sorted(set(_content_texts(other)) | {p["id"] for k in SECTIONS for p in other[k]})


class Drafter:
    def __init__(self, client, prompts: dict, settings: dict, values: dict | None = None, log=print):
        self.client, self.prompts, self.settings = client, prompts, settings
        self.values = values or load_values()
        self.log = log
        self.source = source_name(client.provider, client.model)

    def ask(self, section: str, partition: str, bank: dict, other: dict | None, feedback: str = ""):
        spec = self.prompts["sections"][section]
        reply = self.client.chat(self.ask_messages(section, bank, other, feedback), max_tokens=spec["max_tokens"],
                                 temperature=self.settings["teacher"]["draft_temperature"])
        return reply

    def ask_messages(self, section: str, bank: dict, other: dict | None, feedback: str = "") -> list:
        spec = self.prompts["sections"][section]
        avoid = ""
        if other is not None and section != "template":
            avoid = fill(self.prompts["avoid"], list="; ".join(_avoid_list(other)))
        sv = self.values["scene_spread"]
        text = fill(spec["ask"], count=self.settings["bank_sizes"].get(section, ""),
                    banned=", ".join(sv["banned_words"]), stems=", ".join(sv["feeling_stems"]),
                    context=_context(bank), avoid=avoid, feedback=feedback)
        return [{"role": "system", "content": self.prompts["draft_system"]}, {"role": "user", "content": text}]

    def repair(self, section: str, partition: str, bank: dict, other: dict | None, value: list,
               problems: dict) -> list:
        """Ask the teacher to rewrite only the records that failed, each with its reason, and put its answers in
        their places. The request is one user message: the original ask, then the teacher's own earlier answer and
        the failing records, so the rules and the context are the same. The earlier answer is quoted rather than
        sent as an assistant turn, because some models refuse an assistant turn without its reasoning (Beam on
        Baseten answers HTTP 400; docs.baseten.co/inference/model-apis/reasoning, read 2026-12-05). The passing
        records are kept as the teacher wrote them."""
        spec = self.prompts["sections"][section]
        system, ask = self.ask_messages(section, bank, other, "")
        idx = sorted(problems)
        entries = "\n".join(fill(self.prompts["repair_entry"], reason=problems[i],
                                  entry=json.dumps({k: v for k, v in value[i].items() if k != "source"},
                                                   ensure_ascii=False)) for i in idx)
        answer = json.dumps([{k: v for k, v in r.items() if k != "source"} for r in value], ensure_ascii=False)
        messages = [system, {"role": "user", "content": ask["content"] + "\n\n" + fill(
            self.prompts["repair"], answer=answer, n=len(idx), entries=entries)}]
        reply = self.client.chat(messages, max_tokens=spec["max_tokens"],
                                 temperature=self.settings["teacher"]["draft_temperature"])
        fixed = _shape(section, json_from_reply(reply.text), None)
        if len(fixed) != len(idx):
            raise ValueError(f"asked for {len(idx)} corrected entries, got {len(fixed)}")
        out = list(value)
        for i, rec in zip(idx, fixed):
            rec["source"] = self.source
            out[i] = rec
        return out

    def repair_template_part(self, bank: dict, key: str, reason: str) -> dict:
        """Ask the teacher to rewrite one part of the shared template (feel_phrases, say) that breaks a rule, keeping
        the rest of the template. The request is the template's own ask, then the part as it stands and the reason
        (prompts.json repair_template_part), so the rules are the same as when it was drafted. Returns the bank
        with the new part and a provenance note; up to draft_attempts tries, each told why the last one failed."""
        system, ask = self.ask_messages("template", bank, None, "")
        spec = self.prompts["sections"]["template"]
        why = reason
        for attempt in range(1, self.settings["draft_attempts"] + 1):
            text = ask["content"] + "\n\n" + fill(self.prompts["repair_template_part"], key=key, reason=why,
                                                   answer=json.dumps(bank[key], ensure_ascii=False))
            reply = self.client.chat([system, {"role": "user", "content": text}], max_tokens=spec["max_tokens"],
                                     temperature=self.settings["teacher"]["draft_temperature"])
            try:
                value = json_from_reply(reply.text)
                if isinstance(value, dict) and set(value) == {key}:
                    value = value[key]  # the part wrapped in its own key
                candidate = {k: bank[k] for k in TEMPLATE_KEYS}
                candidate[key] = value
                check_section("template", candidate, bank["partition"], self.values)
            except ValueError as e:
                self.log(f"  {bank['partition']} template {key}: repair {attempt} not used: {e}")
                why = str(e)
                continue
            out = copy.deepcopy(bank)
            out[key] = value
            out.setdefault("provenance", {}).setdefault("template_repairs", []).append(
                {"part": key, "reason": reason, "source": self.source, "attempt": attempt,
                 "repaired": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            return out
        raise DraftFailed(f"{bank['partition']} template {key}: no usable repair in "
                          f"{self.settings['draft_attempts']} attempts")

    def section(self, section: str, partition: str, bank: dict, other: dict | None, reason: str = ""):
        """Draft one section until it passes its checks. Returns (value, provenance).

        A list section whose answer has failing records is not drafted again whole: the records that fail on
        their own get up to settings' repair_rounds rounds of repair (every failing record and its reason in one
        request), and only a section that still fails, or fails a check across records, is drafted again."""
        attempts = self.settings["draft_attempts"]
        rounds = self.settings.get("repair_rounds", 0)
        feedback = fill(self.prompts["feedback"], reason=reason) if reason else ""
        for attempt in range(1, attempts + 1):
            reply = self.ask(section, partition, bank, other, feedback)
            repairs = 0
            try:
                value = _shape(section, json_from_reply(reply.text), self.settings["bank_sizes"].get(section))
                if section != "template":
                    for rec in value:
                        rec["source"] = self.source
                    problems = record_problems(section, value, partition, self.values)
                    while problems and repairs < rounds:
                        repairs += 1
                        self.log(f"  {partition} {section}: attempt {attempt}, repair {repairs} of "
                                 f"{len(problems)} entries: " + "; ".join(problems[i] for i in sorted(problems)))
                        try:
                            value = self.repair(section, partition, bank, other, value, problems)
                        except ValueError as e:
                            self.log(f"  {partition} {section}: repair {repairs} not used: {e}")
                            continue
                        problems = record_problems(section, value, partition, self.values)
                    if problems:
                        raise ValueError("; ".join(problems[i] for i in sorted(problems)))
                check_section(section, value, partition, self.values)
            except ValueError as e:
                self.log(f"  {partition} {section}: attempt {attempt} not used: {e}")
                feedback = fill(self.prompts["feedback"], reason=str(e))
                continue
            prov = {"source": self.source, "attempt": attempt, "repairs": repairs,
                    "drafted": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            return value, prov
        raise DraftFailed(f"{partition} {section}: no usable answer in {attempts} attempts")

    def bank(self, partition: str, template: dict | None, other: dict | None = None) -> dict:
        bank = {"about": f"Bank drafted by {self.source}; every content string comes from that model.",
                "partition": partition, "provenance": {}}
        if template is None:
            value, prov = self.section("template", partition, bank, None)
            bank.update(value)
            bank["provenance"]["template"] = prov
        else:
            bank.update({k: copy.deepcopy(template[k]) for k in TEMPLATE_KEYS})
            bank["provenance"]["template"] = copy.deepcopy(template["provenance"]["template"])
        for section in SECTIONS:
            bank[section], bank["provenance"][section] = self.section(section, partition, bank, other)
        validate(bank, self.values)
        return bank

    def separate(self, train: dict, heldout: dict) -> dict:
        """Make the held-out bank share no string, equal or near (feeling_notes.overlap), with the training bank.

        Each round, a section's records that hold such strings are repaired first: every clashing record in one
        request, each with all of its clashing strings named (Drafter.repair), up to settings' repair_rounds. Only
        a section that still clashes, or whose repair breaks a rule, is drafted again whole, with every clashing
        string named. Up to draft_attempts rounds; raises DraftFailed if any remain. Before Dec 6 a clashing
        section was always drafted again whole, naming ten strings: a new cast brought new clashes (data-1's first
        held-out bank still shared 28 exact and 16 near strings after three rounds, most of them short words for
        how people talk, such as "warm" and "blunt")."""
        for _ in range(self.settings.get("separate_rounds", self.settings["draft_attempts"])):
            clashes = {sec: section_clashes(train, heldout, sec) for sec in SECTIONS}
            if not any(clashes.values()):
                return heldout
            for sec, hits in clashes.items():
                if not hits or self.repair_clashes(sec, train, heldout):
                    continue
                left = section_clashes(train, heldout, sec)
                reason = f"these strings repeat or closely copy the first group: {left[:MAX_NAMED]}"
                heldout[sec], heldout["provenance"][sec] = self.section(sec, "heldout", heldout, train, reason)
            validate(heldout, self.values)
        if any(section_clashes(train, heldout, sec) for sec in SECTIONS):
            r = bank_overlap(train, heldout)
            raise DraftFailed(f"the held-out bank still shares {r['exact']} exact and {r['near']} near strings: "
                              f"{r['exact_examples']} {r['near_examples']}")
        return heldout

    def repair_clashes(self, section: str, train: dict, heldout: dict) -> bool:
        """Repair the held-out records of one section that share strings with the training bank. True when none
        is left. A repair that breaks a record's or the section's rules is not used."""
        for _ in range(self.settings.get("repair_rounds", 0)):
            hits = record_clashes(train, heldout, section)
            if not hits:
                return True
            problems = {i: "these strings repeat or closely copy the first group, which this group must not share; "
                           "write something different, not a rewording: " + "; ".join(strings)
                        for i, strings in hits.items()}
            self.log(f"  heldout {section}: separation repair of {len(problems)} entries")
            try:
                value = self.repair(section, "heldout", heldout, train, heldout[section], problems)
                bad = record_problems(section, value, "heldout", self.values)
                if bad:
                    raise ValueError("; ".join(bad[i] for i in sorted(bad)))
                check_section(section, value, "heldout", self.values)
            except ValueError as e:
                self.log(f"  heldout {section}: separation repair not used: {e}")
                continue
            heldout[section] = value
            prov = heldout["provenance"].setdefault(section, {})
            prov["separation_repairs"] = prov.get("separation_repairs", 0) + 1
        return not record_clashes(train, heldout, section)

    def clashes(self, train: dict, heldout: dict) -> dict:
        """{section: held-out strings equal or near a training string}, for the sections that have any."""
        return {sec: hits for sec in SECTIONS if (hits := section_clashes(train, heldout, sec))}

    def keep_apart(self, train: dict, heldout: dict) -> tuple:
        """The held-out bank separated from the training bank and spread-checked, with nothing shared at the end.

        The spread check redrafts the event kinds, and a redraft can bring back strings the training bank holds
        (data-1, Dec 6: the held-out bank was written sharing 57 event lines after two spread redrafts that came
        after separation). So separation runs again after the spread check, and the spread is read again on the
        final bank, until no string is shared, up to draft_attempts rounds. Returns (bank, spread reports, oldest
        first); raises DraftFailed if strings are still shared."""
        heldout = self.separate(train, heldout)
        heldout, reports = self.fix_spread(heldout, train)
        for _ in range(self.settings["draft_attempts"]):
            if not self.clashes(train, heldout):
                return heldout, reports
            self.log("  heldout: the spread check's redraft shares strings with the training bank; separating again")
            heldout = self.separate(train, heldout)
            reports.append(self.spread(heldout))
            if report_fails(reports[-1]):
                heldout, more = self.fix_spread(heldout, train)
                reports.extend(more[1:])
        if self.clashes(train, heldout):
            r = bank_overlap(train, heldout)
            raise DraftFailed(f"the held-out bank still shares {r['exact']} exact and {r['near']} near strings")
        return heldout, reports

    def spread(self, bank: dict) -> dict:
        """Share of scenes whose strongest word is each band, over the first seeds of the bank's namespace."""
        ns = SPREAD_NAMESPACE[bank["partition"]]
        counts = quota_report(ns, bank, self.values, self.settings["spread"]["seeds"])
        per_word = {b: 0 for b in BAND_ORDER}
        for (feeling, band), n in counts.items():
            per_word[band] += n
        total = sum(per_word.values())
        stated = total - per_word["none"]
        missing = [b for b in BAND_ORDER[1:] if per_word[b] == 0]
        top = max(BAND_ORDER[1:], key=lambda b: per_word[b])
        dominates = top if stated and per_word[top] / stated > self.settings["spread"]["dominates_above"] else None
        return {"namespace": ns, "seeds": total, "per_word": per_word,
                "share": {b: round(per_word[b] / total, 4) for b in BAND_ORDER},
                "share_of_stated": {b: round(per_word[b] / stated, 4) if stated else 0.0 for b in BAND_ORDER[1:]},
                "missing": missing, "dominates": dominates, "coverage": self.coverage(bank)}

    def coverage(self, bank: dict) -> dict:
        cov = self.settings["coverage"]
        ns = SPREAD_NAMESPACE[bank["partition"]]
        cells, per_feeling = coverage_counts(ns, bank, self.values, cov["seeds"])
        return coverage_report(bank["partition"], cells, per_feeling, cov["seeds"], cov, self.values)

    def redraft_reason(self, r: dict) -> str:
        """The reason sent with a redraft of the event kinds, or "" when the report asks for none."""
        parts = []
        if r.get("missing") or r.get("dominates"):
            problem = (f"These words never came out: {', '.join(r['missing'])}. " if r["missing"] else "") + \
                (f"The word {r['dominates']} came out for most scenes that state a feeling." if r["dominates"]
                 else "")
            shares = ", ".join(f"{b} {r['share'][b]:.1%}" for b in BAND_ORDER)
            parts.append(fill(self.prompts["spread_feedback"], shares=shares, problem=problem))
        cov = r.get("coverage") or {}
        if cov.get("short_cells") or cov.get("thin_feelings"):
            shares = ", ".join(f"{f} {cov['share_per_feeling'][f]:.1%}" for f in FEELINGS)
            short = (f"These feeling and strength pairs were never or almost never the strongest feeling of a "
                     f"scene: {', '.join(cov['short_cells'])}." if cov.get("short_cells") else "")
            causes = " ".join(f"{f}: {self.prompts['feeling_causes'][f]}" for f in FEELINGS)
            parts.append(fill(self.prompts["coverage_feedback"], shares=shares,
                              thin=", ".join(cov["thin_feelings"]) or "none", short=short, causes=causes))
        return " ".join(parts)

    def fix_spread(self, bank: dict, other: dict | None) -> tuple:
        """Run the spread and coverage checks and redraft the event kinds while either fails. Each redraft is
        sent the latest report; at the end the kinds that failed least are kept (a redraft can fail more than the
        kinds before it). Returns (bank, list of spread reports, oldest first; the last is of the kinds kept)."""
        reports = [self.spread(bank)]
        best = (_shortfall(reports[0]), bank["kinds"], bank["provenance"]["kinds"], reports[0])
        for _ in range(self.settings["spread"]["redrafts"]):
            reason = self.redraft_reason(reports[-1])
            if not reason:
                break
            self.log(f"  {bank['partition']}: redrafting the event kinds: {_summary(reports[-1])}")
            try:
                kinds, prov = self.section("kinds", bank["partition"], bank, other, reason)
            except DraftFailed as e:
                # The kinds so far stay; the bank step's final check decides, and keeps the bank as evidence.
                self.log(f"  {bank['partition']}: redraft not used: {e}")
                break
            bank["kinds"], bank["provenance"]["kinds"] = kinds, prov
            validate(bank, self.values)
            reports.append(self.spread(bank))
            if _shortfall(reports[-1]) < best[0]:
                best = (_shortfall(reports[-1]), kinds, prov, reports[-1])
        if bank["kinds"] is not best[1]:
            self.log(f"  {bank['partition']}: keeping the kinds that failed least ({_summary(best[3])})")
            bank["kinds"], bank["provenance"]["kinds"] = best[1], best[2]
            validate(bank, self.values)
            reports.append(best[3])
        return bank, reports
