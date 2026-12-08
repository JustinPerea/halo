"""Check a training dataset against the SFT config before any GPU run (local, no network, no spend).

  python check_dataset.py DATASET.jsonl [--config sft_feeling_lines_lora_ministral3.yaml] [--tokenizer PATH_OR_ID]

The checks follow what Halo 1.3.0's SFT does with a chat row (halo/data/pipeline/text_rows.py, rejected_rows.py,
configs/sft.py):

- every row has the config's conversation_field holding system, user and assistant messages in that order, each
  with non-empty text;
- the row is rendered with the base model's own chat template (the tokenizer at the config's model_revision), and
  a rendered row longer than max_length is refused, as Halo turns it into a rejection row;
- assistant_message_template occurs once in the rendered row, and the tokens after it (what
  train_on_completions_only trains on) are not empty. A template that never matches would leave nothing to train;
- the optimizer steps in one epoch, from the token count: packs of max_length (at least total tokens / max_length,
  as packing cannot do better), divided by per_device_train_batch_size x gradient_accumulation_steps on one GPU.
  The config's warmup_steps is compared with it, and warmup_at_5_percent gives 5% of all steps (at least 1), the
  warmup the Halo coordinator set on 7 December.

Prints a report and writes it as JSON with --out. Exit 0 when no row is refused and the warmup is shorter than an
epoch, 1 otherwise. The tokenizer is read with local_files_only unless --allow-download.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "sft_feeling_lines_lora_ministral3.yaml")
ROLES = ["system", "user", "assistant"]


def row_problem(row: dict, field: str) -> str | None:
    msgs = row.get(field)
    if not isinstance(msgs, list):
        return f"no {field!r} list"
    roles = [m.get("role") for m in msgs if isinstance(m, dict)]
    if roles != ROLES:
        return f"roles {roles}, not {ROLES}"
    if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in msgs):
        return "an empty message"
    return None


def check(rows: list, cfg: dict, tokenizer) -> dict:
    field = cfg["conversation_field"]
    template = cfg["assistant_message_template"]
    max_len = int(cfg["max_length"])
    problems, lengths, completions = Counter(), [], []
    examples = {}
    for i, row in enumerate(rows):
        why = row_problem(row, field)
        if why is None:
            text = tokenizer.apply_chat_template(row[field], tokenize=False)
            n = len(tokenizer(text, add_special_tokens=False)["input_ids"])
            if text.count(template) != 1:
                why = f"assistant_message_template occurs {text.count(template)} times"
            elif n > max_len:
                why = f"over max_length ({n} > {max_len})"
            else:
                after = text.split(template, 1)[1]
                done = len(tokenizer(after, add_special_tokens=False)["input_ids"])
                if done == 0:
                    why = "nothing after assistant_message_template"
                else:
                    lengths.append(n)
                    completions.append(done)
        if why:
            problems[why] += 1
            examples.setdefault(why, i)
    total = sum(lengths)
    per_step = int(cfg["per_device_train_batch_size"]) * int(cfg["gradient_accumulation_steps"])
    packs = math.ceil(total / max_len) if total else 0
    steps = math.ceil(packs / per_step) if packs else 0
    epochs = float(cfg.get("num_train_epochs", 1.0))
    warmup = int(cfg.get("warmup_steps", 0))
    srt = sorted(lengths)
    return {
        "rows": len(rows), "kept": len(lengths), "refused": dict(problems), "first_refused_row": examples,
        "tokens": total, "row_tokens": {"min": srt[0], "median": srt[len(srt) // 2], "max": srt[-1]} if srt else {},
        "completion_tokens": {"total": sum(completions), "median": sorted(completions)[len(completions) // 2]}
        if completions else {},
        "packs_at_least": packs, "rows_per_step": per_step, "steps_per_epoch_at_least": steps,
        "epochs": epochs, "total_steps_at_least": math.ceil(steps * epochs), "warmup_steps": warmup,
        "warmup_shorter_than_an_epoch": warmup < steps,
        "warmup_at_5_percent": max(1, round(0.05 * math.ceil(steps * epochs))) if steps else 0,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--tokenizer", help="a local folder or a Hub id (default: the config's model at its revision)")
    ap.add_argument("--allow-download", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    from transformers import AutoTokenizer
    name = args.tokenizer or cfg["model_name_or_path"]
    rev = None if args.tokenizer else cfg.get("model_revision")
    tok = AutoTokenizer.from_pretrained(name, revision=rev, local_files_only=not args.allow_download)
    with open(args.dataset, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rep = check(rows, cfg, tok)
    rep["dataset"] = os.path.abspath(args.dataset)
    rep["tokenizer"] = f"{name}@{rev}" if rev else name
    print(json.dumps(rep, indent=1))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
    return 0 if not rep["refused"] and rep["warmup_shorter_than_an_epoch"] else 1


if __name__ == "__main__":
    sys.exit(main())
