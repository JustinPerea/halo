"""The plain checks over a run's lines, with no judge (report only; nothing is dropped).

    python eval/line_checks.py RUN_DIR [RUN_DIR ...] [--sample-from RUN_DIR --n 10 --seed S] [--json OUT]

RUN_DIR holds run_eval.py's items.jsonl and lines.jsonl. Per run: lines, empty lines, and the share of lines with
a dash, a semicolon, an ellipsis (datagen/speech.py punctuation_problems), a line calling someone other than the
listener by name (addresses_other), a word for a feeling the note states in any form (stated_feeling_words, with
the filter's word lists), a line opening with the listener's full name (eval/line_names.py), and two or more
sentences; the median word count; a line cut at the token limit (finish_reason length); and a line that quotes
a proverb from eval/proverbs.json, frames a saying, or opens with either (proverb_flags). --sample-from prints
n random lines of that run with the note word, feeling and listener.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datagen.common import FILTER_PATH, read_json, read_jsonl  # noqa: E402
from datagen.speech import addresses_other, punctuation_problems, speech_marks, stated_feeling_words  # noqa: E402
from eval.line_names import opens_with_full_name  # noqa: E402

CHECKS = ("dash", "semicolon", "ellipsis", "addresses_someone_else", "names_a_stated_feeling",
          "opens_with_full_name", "two_or_more_sentences", "cut_at_token_limit", "stock_proverb",
          "proverb_or_saying", "opens_with_proverb_or_saying")
PROVERBS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proverbs.json")
# Words that may come before a proverb in a line that still opens with it ("Well, Lucas, as they say, ...").
_LEAD = re.compile(r"\b(?:well|oh|so|now|and|hey|hi|hello|morning|evening|look|listen|you know)\b", re.I)


def _proverb_patterns(path: str = PROVERBS_PATH) -> tuple:
    d = read_json(path)
    alt = "|".join(re.escape(p) for p in sorted(d["proverbs"], key=len, reverse=True))
    return (re.compile(rf"(?<![a-z])(?:{alt})(?![a-z])"),
            re.compile("|".join(f"(?:{f})" for f in d["saying_frames"]), re.I))


_PATTERNS: list = []


def proverb_flags(line: str) -> dict:
    """stock_proverb: the line quotes a proverb on the list (eval/proverbs.json). proverb_or_saying: that, or the
    line frames a saying ("as they say", "the old saying goes"), invented ones included.
    opens_with_proverb_or_saying: the first of these starts the line, after at most greeting words and names."""
    if not _PATTERNS:
        _PATTERNS.extend(_proverb_patterns())
    stock, frame = _PATTERNS
    low = re.sub(r"\s+", " ", line.lower().replace("\u2019", "'"))
    spans = [m.start() for m in (stock.search(low), frame.search(low)) if m]
    opens = False
    if spans:
        lead = _LEAD.sub("", line[:min(spans)].replace("\u2019", "'"))
        lead = re.sub(r"\b[A-Z][a-z]+\b", "", lead)        # names before the saying
        opens = not re.sub(r"[\W_]+", "", lead)
    return {"stock_proverb": bool(stock.search(low)), "proverb_or_saying": bool(spans),
            "opens_with_proverb_or_saying": opens}


def line_flags(row: dict, item: dict, nouns: dict) -> dict:
    line = row.get("line") or ""
    punct = punctuation_problems(line)
    return {"dash": "dash" in punct, "semicolon": "semicolon" in punct, "ellipsis": "ellipsis" in punct,
            "addresses_someone_else": addresses_other(line, item),
            "names_a_stated_feeling": bool(stated_feeling_words(line, item, nouns)),
            "opens_with_full_name": bool(item.get("listener")) and opens_with_full_name(line, item["listener"]),
            "two_or_more_sentences": speech_marks(line, item)["sentences"] >= 2,
            "cut_at_token_limit": row.get("finish_reason") == "length", **proverb_flags(line)}


def rates(run_dir: str, nouns: dict) -> dict:
    items = {it["item_id"]: it for it in read_jsonl(os.path.join(run_dir, "items.jsonl"))}
    rows = read_jsonl(os.path.join(run_dir, "lines.jsonl"))
    full = [r for r in rows if (r.get("line") or "").strip()]
    flags = [line_flags(r, items[r["item_id"]], nouns) for r in full]
    out = {"lines": len(rows), "empty": len(rows) - len(full)}
    for c in CHECKS:
        n = sum(1 for f in flags if f[c])
        out[c] = {"n": n, "share": round(n / len(full), 4) if full else None}
    out["median_words"] = statistics.median(len(r["line"].split()) for r in full) if full else None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--sample-from")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    nouns = read_json(FILTER_PATH)["feeling_nouns"]
    table = {os.path.basename(os.path.normpath(d)): rates(d, nouns) for d in a.runs}
    if a.json:
        with open(a.json, "w") as f:
            json.dump(table, f, indent=2)
    cols = list(table)
    print("| check | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    print("| lines (empty) | " + " | ".join(f"{t['lines']} ({t['empty']})" for t in table.values()) + " |")
    for c in CHECKS:
        print(f"| {c} | " + " | ".join(f"{t[c]['n']} ({100 * t[c]['share']:.1f}%)" for t in table.values()) + " |")
    print("| median words | " + " | ".join(str(t["median_words"]) for t in table.values()) + " |")
    if a.sample_from:
        items = {it["item_id"]: it for it in read_jsonl(os.path.join(a.sample_from, "items.jsonl"))}
        rows = [r for r in read_jsonl(os.path.join(a.sample_from, "lines.jsonl")) if (r.get("line") or "").strip()]
        print(f"\n{a.n} random lines of {os.path.basename(os.path.normpath(a.sample_from))} "
              f"(random.Random({a.seed}).sample): note word, feeling, listener, line [checks it fails]\n")
        for r in random.Random(a.seed).sample(rows, min(a.n, len(rows))):
            it = items[r["item_id"]]
            failed = [c for c, v in line_flags(r, it, nouns).items() if v]
            print(f"- {it.get('pair_word')} {it.get('pair_feeling')}, to {it.get('listener')}: {r['line']}"
                  + (f" [{', '.join(failed)}]" if failed else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
