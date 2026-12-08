"""Score written lines with the judge and compare with the strengths the rules gave.

For every chosen (item, feeling) pair the judge gives a band. The truth is the item's own band for that
feeling, or "none" when the briefing note left the feeling out. One JSON line per pair is written, and a
summary plus plain-code checks on the lines themselves is printed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

_ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ENTRY not in sys.path:
    sys.path.insert(0, _ENTRY)

from eval import judge, stats  # noqa: E402
from feeling_notes.feelings import FEELINGS  # noqa: E402

MODES = ("noted", "all", "strongest")
LONG_LINE_WORDS = 30


def read_jsonl(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def noted_names(item: dict) -> list:
    """The feelings the item's note mentions, in note order (strongest first).

    make_items writes "noted" as rows of [feeling, band, target name]. A plain list of feeling names is read
    the same way.
    """
    return [row if isinstance(row, str) else row[0] for row in item.get("noted", [])]


def choose_feelings(item: dict, mode: str) -> list:
    """The feelings to ask about for one item, in a fixed order."""
    in_note = noted_names(item)
    noted = [f for f in FEELINGS if f in in_note]
    if mode == "noted":
        return noted
    if mode == "all":
        return list(FEELINGS)
    if mode == "strongest":
        # The note lists its feelings strongest first, so the first one is the strongest.
        return in_note[:1]
    raise ValueError(f"mode must be one of {MODES}")


def truth_band(item: dict, feeling: str) -> str:
    """What the rules gave: the item's band if the note mentions the feeling, otherwise none."""
    if feeling in noted_names(item):
        return item["feelings"].get(feeling, "none")
    return "none"


def line_checks(lines: list, prompt: dict) -> dict:
    """Shares of lines that are long, have several line breaks, hold a digit, or name a feeling outright."""
    n = len(lines)
    nouns = re.compile(r"\b(" + "|".join(re.escape(x) for x in prompt["feeling_nouns"]) + r")\b", re.I)

    def share(pred):
        return sum(1 for x in lines if pred(x)) / n if n else 0.0

    return {
        "lines": n,
        "over_30_words": share(lambda x: len(x.split()) > LONG_LINE_WORDS),
        "more_than_one_line_break": share(lambda x: x.strip().count("\n") > 1),
        "contains_digit": share(lambda x: any(c.isdigit() for c in x)),
        "names_a_feeling": share(lambda x: nouns.search(x) is not None),
    }


def score(items: list, lines: list, backend, prompt: dict, mode: str = "noted", bootstrap_n: int = 0):
    """Returns (records, summary dict, checks dict). Every item needs a written line."""
    by_id = {r["item_id"]: r["line"] for r in lines}
    pairs, meta = [], []
    for item in items:
        if item["item_id"] not in by_id:
            raise KeyError(f"no line for item {item['item_id']}")
        for f in choose_feelings(item, mode):
            pairs.append({"line": by_id[item["item_id"]], "feeling": f})
            meta.append((item["item_id"], f, truth_band(item, f)))
    results = judge.judge_lines(pairs, backend, prompt)
    records = [{"item_id": i, "feeling": f, "truth": t, "guess": r["band"], "raw": r["raw"],
                "retried": r["retried"], "retry_raw": r["retry_raw"]}
               for (i, f, t), r in zip(meta, results)]
    summ = stats.summary([r["truth"] for r in records], [r["guess"] for r in records], bootstrap_n=bootstrap_n)
    used = sorted({m[0] for m in meta})
    checks = line_checks([by_id[i] for i in used], prompt)
    return records, summ, checks


def format_checks(c: dict) -> str:
    return ("Checks on the lines themselves:\n"
            f"- lines: {c['lines']}\n"
            f"- over {LONG_LINE_WORDS} words: {c['over_30_words']:.3f}\n"
            f"- more than one line break: {c['more_than_one_line_break']:.3f}\n"
            f"- contains a digit: {c['contains_digit']:.3f}\n"
            f"- names a feeling outright: {c['names_a_feeling']:.3f}\n")


def make_backend(args):
    if args.backend == "transformers":
        return judge.TransformersBackend(args.model, revision=args.revision, dtype=args.dtype,
                                         batch_size=args.batch_size, device=args.device,
                                         attn_implementation=args.attn)
    if not (args.base_url and args.key_env):
        raise SystemExit("the openai backend needs --base-url and --key-env")
    return judge.OpenAICompatibleBackend(args.base_url, args.model, args.key_env, max_calls=args.max_calls)


def main(argv=None, backend=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", required=True)
    ap.add_argument("--lines", required=True)
    ap.add_argument("--backend", choices=("transformers", "openai"), default="transformers")
    ap.add_argument("--model")
    ap.add_argument("--revision")
    ap.add_argument("--dtype", default="auto", help="auto, float16, bfloat16 or float32 (transformers backend)")
    ap.add_argument("--device", help="put the whole model on one device: cuda, mps or cpu")
    ap.add_argument("--attn", help="attention implementation to ask for: eager or sdpa")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--base-url")
    ap.add_argument("--key-env")
    ap.add_argument("--max-calls", type=int)
    ap.add_argument("--feelings", choices=MODES, default="noted")
    ap.add_argument("--prompt", help="path to a judge prompt file (default: the shipped one)")
    ap.add_argument("--bootstrap", type=int, default=0, help="resamples for intervals (0 for none)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    prompt = judge.load_prompt(args.prompt)
    if backend is None:
        if not args.model:
            raise SystemExit("--model is required")
        backend = make_backend(args)
    records, summ, checks = score(read_jsonl(args.items), read_jsonl(args.lines), backend, prompt,
                                  args.feelings, args.bootstrap)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    print(stats.format_summary(summ))
    print(format_checks(checks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
