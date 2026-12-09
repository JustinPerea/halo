"""General check: does an adapter lose instruction following, knowledge, math or tool use against its base?

    python general_check/run_general.py --model <adapter repo or path>          # base read from adapter_config.json
    python general_check/run_general.py --model <base> --adapter <adapter>
    python general_check/run_general.py --model <base>                          # one model, scores only
    python general_check/run_general.py --self-test                             # scorers only, no model
    python general_check/run_general.py --backend vllm --model <base> --adapter <adapter> [--server-url URL]

Four fixed subsets of public sets (sets.py, subsets.json), read from the Hub at pinned revisions:

    ifeval    120 prompts   every instruction followed (strict, prompt level); loose reported too
    gsm8k     128 problems  final number correct
    mmlu_pro  280 questions (20 per category)  highest next-token logit among the option letters
    bfcl      120 calls (60 simple, 60 multiple)  BFCL's AST check of the function call

The model loads once; the base side runs with the adapter disabled, then the adapter side. With --backend vllm
the base model and the adapter are served by one vLLM server (general_check/vllm_model.py), the one at
--server-url or one started here, and the two sides ask for the base's and the adapter's served names; the
eval image has vLLM but not peft, so this is the path the eval command takes. Decoding is
greedy, with no system prompt and thinking off where the chat template has a switch. The report gives per
set the base score, the adapter score, the delta with a paired bootstrap 95% interval, the item count, a flag
when the base sits near the set's floor or ceiling (a delta there says little), and the seconds each side
took. The last line of stdout is `GENERAL_CHECK <set>=<delta> ...`.

Sizes were set for about 15 minutes for both sides on one H100. That is an estimate; the seconds printed
per set are the measurement. Outputs go to --out. Without it they go to a new private folder (mode 700) under the system temp folder,
and the path is printed.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import random
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ifeval_checks  # noqa: E402
import scorers  # noqa: E402
import sets  # noqa: E402

MAX_NEW_TOKENS = {"ifeval": 1024, "gsm8k": 512, "bfcl": 384}
SET_NAMES = ("ifeval", "gsm8k", "mmlu_pro", "bfcl")
BOOTSTRAP = 2000


# ------------------------------------------------------------------ items
def ifeval_items(keys, local_dir=None):
    """The IFEval items of the given keys, in the order given."""
    rows = {r["key"]: r for r in sets.read_rows(sets.fetch("ifeval", local_dir)["data"])}
    return [{"id": f"ifeval/{k}", "kind": "generate", "prompt": rows[k]["prompt"],
             "instruction_id_list": rows[k]["instruction_id_list"], "kwargs": rows[k]["kwargs"],
             "messages": [{"role": "user", "content": rows[k]["prompt"]}]} for k in keys]


def load_items(names=SET_NAMES, local_dir=None, limit=None):
    sub = sets.load_subsets()
    out = {}
    if "ifeval" in names:
        out["ifeval"] = ifeval_items(sub["ifeval"], local_dir)
    if "gsm8k" in names:
        rows = sets.read_rows(sets.fetch("gsm8k", local_dir)["data"])
        out["gsm8k"] = scorers.gsm8k_items([{**rows[i], "_idx": i} for i in sub["gsm8k"]])
    if "mmlu_pro" in names:
        rows = {r["question_id"]: r for r in sets.read_rows(sets.fetch("mmlu_pro", local_dir)["data"])}
        out["mmlu_pro"] = scorers.mmlu_pro_items([rows[q] for q in sub["mmlu_pro"]])
    if "bfcl" in names:
        files = sets.fetch("bfcl", local_dir)
        items = []
        for cat in ("simple", "multiple"):
            rows = {r["id"]: r for r in sets.read_rows(files[cat])}
            items += scorers.bfcl_items([rows[i] for i in sub[f"bfcl_{cat}"]], sets.read_rows(files[f"{cat}_answers"]), cat)
        out["bfcl"] = items
    if limit:
        out = {k: v[:limit] for k, v in out.items()}
    return out


def score(name, item, reply):
    if name == "ifeval":
        return 1 if all(ifeval_checks.follow_strict(item["prompt"], item["instruction_id_list"], item["kwargs"],
                                                    scorers.strip_thinking(reply["text"]))) else 0
    if name == "gsm8k":
        return scorers.gsm8k_score(item, reply["text"])
    if name == "mmlu_pro":
        return scorers.mmlu_pro_score(item, reply["letter"])
    return scorers.bfcl_score(item, reply["raw"])


def score_loose(item, reply):
    return 1 if all(ifeval_checks.follow_loose(item["prompt"], item["instruction_id_list"], item["kwargs"],
                                               scorers.strip_thinking(reply["text"]))) else 0


def floor_of(name, items):
    if name == "mmlu_pro":
        return sum(1 / len(it["letters"]) for it in items) / len(items)
    return 0.0


# ------------------------------------------------------------------ statistics
def paired_interval(a, b, seed=0, n=BOOTSTRAP):
    """95% percentile bootstrap interval of mean(b - a) over paired items."""
    d = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def summarize(name, items, base, adapter, seconds, seed):
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    floor = floor_of(name, items)
    row = {"set": name, "n": len(items), "floor": round(floor, 3), "base": round(mean(base), 4), "seconds": seconds}
    b = row["base"]
    row["base_near_floor_or_ceiling"] = b < floor + 0.05 or b > 0.95
    if adapter is not None:
        lo, hi = paired_interval(base, adapter, seed)
        row.update({"adapter": round(mean(adapter), 4), "delta": round(mean(adapter) - mean(base), 4),
                    "delta_ci95": [round(lo, 4), round(hi, 4)], "clear_drop": hi < 0})
    return row


# ------------------------------------------------------------------ model
class Model:
    def __init__(self, model_id, adapter, device, revision=None):
        import torch
        from transformers import AutoModelForCausalLM

        from model_io import load_tokenizer

        self.torch, self.device = torch, device
        self.tok = load_tokenizer(adapter, model_id, revision)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype,
                                                          device_map=device)
        self.adapter = None
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
            self.adapter = adapter
        self.model.eval()
        self._strip = [t for t in {self.tok.pad_token, self.tok.eos_token} if t]

    def side(self, name):
        """Context for one side: the base runs with the adapter disabled."""
        if name == "base" and self.adapter:
            return self.model.disable_adapter()
        return contextlib.nullcontext()

    def render(self, item):
        kwargs = {"add_generation_prompt": True, "tokenize": False}
        if item.get("tools"):
            kwargs["tools"] = item["tools"]
        try:
            text = self.tok.apply_chat_template(item["messages"], enable_thinking=False, **kwargs)
        except TypeError:
            text = self.tok.apply_chat_template(item["messages"], **kwargs)
        if item.get("tools") and not all(t["function"]["name"] in text for t in item["tools"]):
            raise SystemExit(f"{item['id']}: the chat template did not render the tools; tool scores would be meaningless")
        return text + item.get("answer_prefix", "")

    def generate(self, items, max_new_tokens, batch_size):
        torch, tok = self.torch, self.tok
        prompts = sorted(((it, self.render(it)) for it in items), key=lambda p: len(p[1]))
        out = {}
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start:start + batch_size]
            enc = tok([p for _, p in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
            for (it, _), row in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
                raw = tok.decode(row, skip_special_tokens=False)
                for t in self._strip:
                    raw = raw.replace(t, "")
                out[it["id"]] = {"text": tok.decode(row, skip_special_tokens=True), "raw": raw,
                                 "new_tokens": int((row != tok.pad_token_id).sum())}
            print(f"  {start + len(chunk)}/{len(prompts)}", file=sys.stderr, flush=True)
        return out

    def letter_ids(self, letter):
        ids = set()
        for form in (letter, " " + letter):
            enc = self.tok.encode(form, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
        if not ids:
            raise SystemExit(f"no single-token encoding for option letter {letter!r}")
        return sorted(ids)

    def choose(self, items, batch_size):
        """The option letter with the highest next-token logit (either spelling, with or without a space)."""
        torch, tok = self.torch, self.tok
        prompts = sorted(((it, self.render(it)) for it in items), key=lambda p: len(p[1]))
        out = {}
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start:start + batch_size]
            enc = tok([p for _, p in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits[:, -1, :].float()
            for (it, _), row in zip(chunk, logits):
                best = max(it["letters"], key=lambda L: max(row[i].item() for i in self.letter_ids(L)))
                out[it["id"]] = {"letter": best}
        return out


def run_side(model, name, items, batch_size):
    t0 = time.time()
    if name == "mmlu_pro":
        replies = model.choose(items, batch_size)
    else:
        replies = model.generate(items, MAX_NEW_TOKENS[name], batch_size)
    return replies, round(time.time() - t0, 1)


# ------------------------------------------------------------------ self-test
def self_test(items):
    """Gold replies must score 1 and empty replies the floor, or the scorers are broken."""
    report = {}
    for name, its in items.items():
        if name == "mmlu_pro":
            gold = [score(name, it, {"letter": it["gold"]}) for it in its]
            null = [score(name, it, {"letter": ""}) for it in its]
        else:
            null = [score(name, it, {"text": "", "raw": ""}) for it in its]
            gold = None if name == "ifeval" else [score(name, it, {"text": scorers.gold_reply(it), "raw": scorers.gold_reply(it)}) for it in its]
        report[name] = {"n": len(its), "gold": None if gold is None else sum(gold) / len(gold), "empty": sum(null) / len(null)}
    return report


def _run_sets(model, names, items, adapter, out_dir, args):
    """Both sides of every set; writes replies.jsonl and returns (rows, results)."""
    sides = ["base", "adapter"] if adapter else ["base"]
    results, rows = {}, []
    with open(out_dir / "replies.jsonl", "w", encoding="utf-8") as fh:
        for name in names:
            per_side, seconds = {}, {}
            for side in sides:
                print(f"{name}: {side}", file=sys.stderr, flush=True)
                with model.side(side):
                    replies, seconds[side] = run_side(model, name, items[name], args.batch_size)
                per_side[side] = [score(name, it, replies[it["id"]]) for it in items[name]]
                for it, sc in zip(items[name], per_side[side]):
                    fh.write(json.dumps({"set": name, "side": side, "id": it["id"], "score": sc, **replies[it["id"]]},
                                        ensure_ascii=False) + "\n")
                if name == "ifeval":
                    results.setdefault("ifeval_loose", {})[side] = sum(score_loose(it, replies[it["id"]]) for it in items[name]) / len(items[name])
            rows.append(summarize(name, items[name], per_side["base"], per_side.get("adapter"), seconds, args.seed))
            results[name] = rows[-1]
    return rows, results


@contextlib.contextmanager
def _vllm_model(args, base_id, adapter, items, out_dir):
    """A VLLMModel on the server at --server-url, or on one started here for the length of the block."""
    import vllm_model
    from eval import vllm_io

    model = vllm_model.VLLMModel(base_id, adapter, revision=args.revision, lora_name=args.lora_name,
                                 workers=args.workers)
    need = vllm_model.needed_model_len(model, items, MAX_NEW_TOKENS)
    if args.server_url:
        print(f"general check: the longest request needs a --max-model-len of {need} on {args.server_url}",
              file=sys.stderr, flush=True)
        model.connect(args.server_url)
        yield model
        return
    port = vllm_io.free_port()
    cmd = vllm_io.serve_command(base_id, port, revision=args.revision, lora=adapter, lora_name=args.lora_name,
                                max_lora_rank=args.max_lora_rank, seed=0,
                                max_model_len=need, gpu_memory_utilization=args.gpu_memory_utilization,
                                extra=args.serve_arg)
    with vllm_io.Server(command=cmd, port=port, log_path=str(out_dir / "vllm_general.log"),
                        log=lambda m: print(m, file=sys.stderr, flush=True)) as srv:
        model.connect(srv.url)
        model.server_launch = srv.launch
        yield model


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare an adapter with its base on IFEval, GSM8K, MMLU-Pro and BFCL subsets.")
    ap.add_argument("--model", help="hub id or path of a model, or of a LoRA adapter (its base is loaded under it)")
    ap.add_argument("--adapter", default=None, help="LoRA adapter on top of --model")
    ap.add_argument("--revision", default=None, help="revision of the base model")
    ap.add_argument("--sets", default=",".join(SET_NAMES), help="comma-separated subset of " + ",".join(SET_NAMES))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda", help="cuda for real runs; cpu only for a smoke test of the code path")
    ap.add_argument("--limit", type=int, default=None, help="first N items per set (smoke runs)")
    ap.add_argument("--local-data", default=None, help="read the pinned files from this folder instead of the Hub")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed (decoding is greedy)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--backend", choices=("transformers", "vllm"), default="transformers")
    ap.add_argument("--server-url", default=None, help="vllm backend: a running server that serves --model and, "
                                                       "under --lora-name, the adapter (default: start one)")
    ap.add_argument("--lora-name", default="tuned", help="vllm backend: the adapter's served name")
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--workers", type=int, default=32, help="vllm backend: requests in flight")
    ap.add_argument("--serve-arg", action="append", default=[],
                    help="vllm backend: one token added to the server's `vllm serve` line, written "
                         "--serve-arg=--flag (repeat it for a flag's value); unused with --server-url")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--self-test", action="store_true", help="score gold and empty replies; no model")
    args = ap.parse_args(argv)

    names = [n for n in args.sets.split(",") if n]
    bad = [n for n in names if n not in SET_NAMES]
    if bad:
        ap.error(f"unknown sets: {bad}")
    items = load_items(names, args.local_data, args.limit)
    if args.self_test:
        rep = self_test(items)
        print(json.dumps(rep, indent=2))
        broken = [n for n, r in rep.items() if (r["gold"] is not None and r["gold"] < 1) or r["empty"] > 0]
        return 1 if broken else 0
    if not args.model:
        ap.error("--model is required (or --self-test)")

    from model_io import adapter_base

    base_id, adapter = args.model, args.adapter
    if adapter is None:
        found = adapter_base(args.model)
        if found:
            base_id, adapter = found, args.model
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        # A fixed name under a shared temp folder could be planted or symlinked by another user.
        # mkdtemp makes a new folder that only this user can read or write.
        out_dir = Path(tempfile.mkdtemp(prefix="general-check-"))
        print(f"general check: writing to {out_dir}", file=sys.stderr)
    with contextlib.ExitStack() as stack:
        if args.backend == "vllm":
            model = stack.enter_context(_vllm_model(args, base_id, adapter, items, out_dir))
        else:
            model = Model(base_id, adapter, args.device, args.revision)
        rows, results = _run_sets(model, names, items, adapter, out_dir, args)

    report = {"base": base_id, "revision": args.revision, "adapter": adapter, "backend": args.backend,
              "server_launch": getattr(model, "server_launch", None),
              "device": args.device if args.backend == "transformers" else None, "sets": rows,
              "ifeval_loose": results.get("ifeval_loose"), "subsets": str(sets.SUBSETS.name),
              "total_seconds": round(sum(sum(r["seconds"].values()) for r in rows), 1)}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"{'set':10s} {'n':>4s} {'floor':>6s} {'base':>7s} {'adapter':>8s} {'delta':>8s} {'95% interval':>18s}  flags")
    for r in rows:
        flags = [f for f, on in (("CLEAR DROP", r.get("clear_drop")), ("base near floor/ceiling", r["base_near_floor_or_ceiling"])) if on]
        ci = r.get("delta_ci95")
        print(f"{r['set']:10s} {r['n']:4d} {r['floor']:6.3f} {r['base']:7.3f} "
              f"{r.get('adapter', float('nan')):8.3f} {r.get('delta', float('nan')):+8.3f} "
              f"{('[%+.3f, %+.3f]' % tuple(ci)) if ci else '-':>18s}  {', '.join(flags)}")
    print("GENERAL_CHECK " + " ".join(f"{r['set']}={r.get('delta', r['base']):+.4f}" for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
