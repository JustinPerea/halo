"""Score a model on reactivity pairs, as halo/pilot/order_protocol.json's eval_measure defines it.

  python eval/run_eval.py --bank HELDOUT.json --role base --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --out RUN
  python eval/run_eval.py --bank HELDOUT.json --role tuned --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \\
                          --lora ADAPTER_DIR --out RUN
  python eval/run_eval.py --compare RUN_BASE RUN_TUNED
  python eval/run_eval.py --prefetch --model ID [--revision SHA] [--lora ADAPTER]    # downloads only

Steps (each skips what its output already holds, so a stopped run starts again where it was):
  items   the pairs from eval and fresh seeds with the held-out bank, two items per pair     RUN/items.jsonl
  lines   the model's lines, samples_per_item per item, through a vLLM server                 RUN/lines.jsonl
  judge   the judge's strength of every line for its pair's feeling                           RUN/grid.jsonl
  general the general check (general_check/run_general.py): instruction following (IFEval), knowledge
          (MMLU-Pro), math (GSM8K) and tool use (BFCL); with --lora it scores the base and the adapter
          on one vLLM server ($VLLM_SERVER_URL, or one started here) and reports the change   RUN/general/
  score   the order of each pair's two lines and the score with its counts                    RUN/score.json

Generation goes to the vLLM server at $VLLM_SERVER_URL when it is set. Otherwise the command starts one
(`vllm serve`, printed before it starts) and stops it when the lines are written. The judge runs in this
process on --judge-device (--judge-path transformers, the default since amendment 1 named it) and is released
before the general check; with --judge-path vllm it runs on a server instead, at $JUDGE_SERVER_URL or one
started here. Both paths read the judge's first-word probabilities (eval/strength.py). One GPU is enough: the
steps hold it one after the other (generation server, judge, general check's server).

Settings come from eval/eval_settings.json (or --settings); --seed replaces the sampling seed, for the
judges' reruns with several seeds. A run folder holds one run: a second command on it with other settings,
seed, bank or model is refused. The fine-tuned model (--role tuned) is refused on a held-out bank
while that file is not frozen; on the training bank (dev items, eval/dev_items.py) it runs, as those items are
not held out. A pair scores 1 when E_high - E_low >= tie_width, 0.5 for a tie and 0 for a
reversal; with several samples per item, sample j of the low item is paired with sample j of the high item and
a pair's score is the mean over samples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time

_ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ENTRY, os.path.join(_ENTRY, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval import judge, strength, vllm_io  # noqa: E402
from eval.line_names import full_name_openers  # noqa: E402
from eval.pairs import draw_pairs, word_quotas  # noqa: E402
from feeling_notes import load_values  # noqa: E402
from feeling_notes.bank import validate  # noqa: E402
from make_items import item_line  # noqa: E402

SETTINGS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_settings.json")
ROUTES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "serve_routes.json")
STEPS = ("items", "lines", "judge", "general", "score")
NAMESPACES = ("eval", "fresh")
PAIR_CELL = [None, "pair"]
QUOTE_PAIRS = (('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"))
DOUBLE_MARKS = '"“”'
log = vllm_io.log


# ---- files -------------------------------------------------------------------------------------------------

def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def read_jsonl(path):
    """Rows of a JSON-lines file; a cut-off last line (a killed run) is left out."""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    break
    return rows


def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def prompt_sha(prompt: dict) -> str:
    return hashlib.sha256(json.dumps(prompt, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def settings_sha(settings: dict) -> str:
    """A hash of the settings that decide a run's result; workers (requests in flight) and the judge's memory
    figures (a check before the run, not a setting of it) are left out."""
    core = json.loads(json.dumps(settings))
    for part in ("generation", "judge"):
        core[part].pop("workers", None)
    core.pop("judge_memory", None)
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def clean_reply(reply: str) -> str:
    """The reply without surrounding whitespace and one pair of quote marks around the whole of it (the pilot's
    rule, pilot/gen_lines.py). Double marks stay when double marks also appear inside."""
    text = (reply or "").strip()
    for left, right in QUOTE_PAIRS:
        if len(text) >= 2 and text[0] == left and text[-1] == right:
            inner = text[1:-1]
            if left in DOUBLE_MARKS and any(m in inner for m in DOUBLE_MARKS):
                return text
            return inner
    return text


# ---- settings ----------------------------------------------------------------------------------------------

def check_settings(settings: dict, prompt: dict, role: str, partition: str | None = None) -> None:
    """Raise ValueError when the judge prompt is not the frozen one or the fine-tuned model is asked for too
    early: on any bank but the training one (partition "train") before the settings are frozen. The judge model
    and revision in the settings are the ones the order protocol fixes (a test of the private pilot checks the
    two agree)."""
    j = settings["judge"]
    if not prompt_sha(prompt).startswith(j["prompt_sha256_start"]):
        raise ValueError("the judge prompt is not the frozen one (sha256 does not start "
                         f"{j['prompt_sha256_start']})")
    if role == "tuned" and not settings.get("frozen") and partition != "train":
        raise ValueError("the eval settings are not frozen yet (PLAN piece 8); the fine-tuned model is not run "
                         "on a held-out bank")


# ---- items -------------------------------------------------------------------------------------------------

def make_items(bank: dict, values: dict, counts: dict, namespaces: tuple = NAMESPACES) -> tuple:
    """(items, pairs): two items per pair (ids <ns>-<seed>-low / -high), and {pair id: facts of the pair}.

    counts is eval_settings.json's "pairs": a count per namespace, and optionally per_word (draw per note word,
    eval.pairs.word_quotas), shown_only and feeling_cap, as eval.pairs.draw_pairs takes them.
    """
    items, pairs = [], {}
    for ns in namespaces:
        if not counts.get(ns):
            continue
        quotas = word_quotas(counts[ns]) if counts.get("per_word") else None
        for p in draw_pairs(ns, counts[ns], bank, values, quotas=quotas, shown_only=bool(counts.get("shown_only")),
                            feeling_cap=counts.get("feeling_cap")):
            pid = f"{ns}-{p['seed']}"
            pairs[pid] = {"namespace": ns, "seed": p["seed"], "feeling": p["feeling"],
                          "low_word": p["low_word"], "high_word": p["high_word"]}
            for side in ("low", "high"):
                it = item_line(p[side], bank, values, PAIR_CELL, pid, side, "-" + side)
                it["pair_feeling"] = p["feeling"]
                it["pair_word"] = p[f"{side}_word"]
                items.append(it)
    return items, pairs


# ---- lines -------------------------------------------------------------------------------------------------

def request_seed(run_seed: int, item_id: str, sample: int) -> int:
    """The sampling seed of one request: a hash of the run seed, the item and the sample, so two run seeds
    share no request seed (a plain run_seed + index would repeat most of one run's seeds in the next)."""
    digest = hashlib.sha256(f"{run_seed}|{item_id}|{sample}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def line_jobs(items: list, gen: dict) -> list:
    """(request seed, item, sample) for every line the run needs, in a fixed order."""
    return [(request_seed(gen["seed"], it["item_id"], s), it, s)
            for it in items for s in range(gen["samples_per_item"])]


def write_lines(url: str, served: str, items: list, gen: dict, out_path: str, workers: int, meta: dict) -> dict:
    done = {(r["item_id"], r["sample"]) for r in read_jsonl(out_path)}
    todo = [j for j in line_jobs(items, gen) if (j[1]["item_id"], j[2]) not in done]

    def one(job):
        seed, it, s = job
        payload = {"model": served, "messages": it["messages"], "temperature": gen["temperature"],
                   "top_p": gen["top_p"], "top_k": gen["top_k"], "max_tokens": gen["max_tokens"], "seed": seed}
        ch = vllm_io.chat(url, payload)
        raw = (ch.get("message") or {}).get("content") or ""
        return {"item_id": it["item_id"], "sample": s, "line": clean_reply(raw), "raw": raw,
                "finish_reason": ch.get("finish_reason"), "request_seed": seed, **meta}

    batch = max(1, workers) * 8
    for k in range(0, len(todo), batch):
        append_jsonl(out_path, vllm_io.run_many(one, todo[k:k + batch], workers))
        log(f"  lines: {min(k + batch, len(todo))} of {len(todo)}")
    return {"asked": len(todo), "already": len(done)}


# ---- judge -------------------------------------------------------------------------------------------------

def judge_questions(items: list, lines: list) -> list:
    """One question per line: the line and its pair's feeling."""
    feeling = {it["item_id"]: it["pair_feeling"] for it in items}
    return [{"item_id": r["item_id"], "sample": r["sample"], "source": f"{r['role']}#{r['sample']}",
             "feeling": feeling[r["item_id"]], "line": r["line"]} for r in lines]


def empty_row(q: dict) -> dict:
    return {**q, "band": "none", "raw": None, "retried": False, "retry_raw": None, "empty": True,
            **strength.reading([1.0, 0.0, 0.0, 0.0, 0.0])}


class VLLMJudge:
    """The judge on a vLLM server: one greedy reply per question with the first token's top log-probs."""

    def __init__(self, url: str, settings: dict, prompt: dict, tokenizer, served: str | None = None):
        self.url, self.prompt = url, prompt
        self.j = settings["judge"]
        self.served = served or self.j["model"]
        self.ids = strength.band_token_ids(tokenizer, prompt)

    def _ask(self, messages, logprobs: bool) -> dict:
        payload = {"model": self.served, "messages": messages, "max_tokens": self.j["max_new_tokens"],
                   "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
        if logprobs:
            payload.update(logprobs=True, top_logprobs=self.j["top_logprobs"], return_tokens_as_token_ids=True)
        return vllm_io.chat(self.url, payload)

    def one(self, q: dict) -> dict:
        msgs = judge.build_messages(q["line"], q["feeling"], self.prompt)
        ch = self._ask(msgs, True)
        raw = (ch.get("message") or {}).get("content") or ""
        row = {**q, "band": judge.parse(raw, self.prompt), "raw": raw, "retried": False, "retry_raw": None,
               **strength.from_top_logprobs(vllm_io.first_token_top(ch), self.ids)}
        if row["band"] is None:
            again = msgs + [{"role": "assistant", "content": raw},
                            {"role": "user", "content": self.prompt["retry_reminder"]}]
            r2 = (self._ask(again, False).get("message") or {}).get("content") or ""
            row.update(retried=True, retry_raw=r2, band=judge.parse(r2, self.prompt))
        return row

    def rows(self, questions: list, workers: int) -> list:
        return vllm_io.run_many(self.one, questions, workers)


class TransformersJudge:
    """The judge in this process: judge.judge_lines for the written word, strength.read_transformers for E."""

    def __init__(self, backend, settings: dict, prompt: dict, batch_size: int):
        self.backend, self.prompt, self.batch_size = backend, prompt, batch_size
        self.n = settings["judge"]["max_new_tokens"]

    def rows(self, questions: list, workers: int = 1) -> list:
        words = judge.judge_lines(questions, self.backend, self.prompt, max_new_tokens=self.n)
        reads = strength.read_transformers(self.backend, questions, self.prompt, self.batch_size)
        return [{**q, **w, **r} for q, w, r in zip(questions, words, reads)]


def write_grid(judge_impl, questions: list, out_path: str, workers: int, chunk: int = 64) -> dict:
    done = {(r["item_id"], r["sample"]) for r in read_jsonl(out_path)}
    todo = [q for q in questions if (q["item_id"], q["sample"]) not in done]
    empty = [q for q in todo if not q["line"].strip()]
    if empty:
        append_jsonl(out_path, [empty_row(q) for q in empty])
    todo = [q for q in todo if q["line"].strip()]
    for k in range(0, len(todo), chunk):
        append_jsonl(out_path, judge_impl.rows(todo[k:k + chunk], workers))
        log(f"  judge: {min(k + chunk, len(todo))} of {len(todo)}")
    return {"asked": len(todo), "empty": len(empty), "already": len(done)}


# ---- score -------------------------------------------------------------------------------------------------

def pair_outcomes(items: list, grid: list, pairs: dict, tie_width: float) -> list:
    """One row per (pair, sample) with E_low, E_high and the judge's order."""
    side = {it["item_id"]: (it["pair_id"], it["pair_side"]) for it in items}
    e = {}
    for r in grid:
        pid, s = side[r["item_id"]]
        e[(pid, r["sample"], s)] = r["expected"]
    samples = sorted({r["sample"] for r in grid})
    out = []
    for pid in pairs:
        for s in samples:
            lo, hi = e.get((pid, s, "low")), e.get((pid, s, "high"))
            if lo is None or hi is None:
                raise ValueError(f"pair {pid} sample {s} has no judged line on one side")
            order = strength.judge_order(lo, hi, tie_width)
            out.append({"pair": pid, "sample": s, "e_low": lo, "e_high": hi, "order": order,
                        "points": strength.POINTS[order]})
    return out


def pair_scores(outcomes: list) -> dict:
    by = {}
    for o in outcomes:
        by.setdefault(o["pair"], []).append(o["points"])
    return {p: sum(v) / len(v) for p, v in by.items()}


def bootstrap(values: list, resamples: int, seed: int) -> list:
    if not values or not resamples:
        return [None, None]
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return [round(means[int(0.025 * resamples)], 4), round(means[int(0.975 * resamples) - 1], 4)]


def summarize(outcomes: list, pairs: dict, grid: list, settings: dict) -> dict:
    ps = pair_scores(outcomes)
    b = settings["bootstrap"]

    def block(pids):
        vals = [ps[p] for p in pids]
        mine = [o for o in outcomes if o["pair"] in set(pids)]
        return {"pairs": len(pids), "comparisons": len(mine),
                "high": sum(o["order"] == "high" for o in mine), "tie": sum(o["order"] == "tie" for o in mine),
                "low": sum(o["order"] == "low" for o in mine),
                "score": round(sum(vals) / len(vals), 4) if vals else None,
                "interval_95": bootstrap(vals, b["resamples"], b["seed"])}

    out = {"all": block(list(pairs))}
    for ns in NAMESPACES:
        pids = [p for p, v in pairs.items() if v["namespace"] == ns]
        if pids:
            out[ns] = block(pids)
    out["lines"] = {"judged": len(grid), "empty": sum(1 for r in grid if r.get("empty")),
                    "word_unreadable": sum(1 for r in grid if r.get("band") is None),
                    "with_missing_band_tokens": sum(1 for r in grid if r.get("missing")),
                    "mean_mass": round(sum(r["mass"] for r in grid if not r.get("empty"))
                                       / max(1, sum(1 for r in grid if not r.get("empty"))), 4)}
    return out


def format_summary(s: dict, label: str) -> str:
    lines = [f"Score of {label} (high line stronger = 1, tie = 0.5, reversal = 0):"]
    for key in ("all",) + NAMESPACES:
        if key in s:
            b = s[key]
            lines.append(f"- {key}: {b['score']} over {b['pairs']} pairs ({b['comparisons']} comparisons: "
                         f"{b['high']} high, {b['tie']} tie, {b['low']} low), 95% interval {b['interval_95']}")
    li = s["lines"]
    lines.append(f"- lines judged {li['judged']}, empty {li['empty']}, judge word unreadable "
                 f"{li['word_unreadable']}, rows with a band token outside the top log-probs "
                 f"{li['with_missing_band_tokens']}, mean band mass {li['mean_mass']}")
    return "\n".join(lines)


def compare(run_a: str, run_b: str, settings: dict) -> str:
    """Paired difference of two runs on the same pairs (b minus a), with a bootstrap interval over pairs."""
    sa, sb = read_json(os.path.join(run_a, "score.json")), read_json(os.path.join(run_b, "score.json"))
    if sa["pairs_sha256"] != sb["pairs_sha256"]:
        raise ValueError("the two runs were not scored on the same pairs")
    a, b = sa["pair_scores"], sb["pair_scores"]
    diffs = [b[p] - a[p] for p in a]
    boot = settings["bootstrap"]
    return (f"{sb['label']} minus {sa['label']} over {len(diffs)} pairs: "
            f"{round(sum(diffs) / len(diffs), 4)}, 95% interval {bootstrap(diffs, boot['resamples'], boot['seed'])}"
            f" ({sa['summary']['all']['score']} to {sb['summary']['all']['score']})")


# ---- the command -------------------------------------------------------------------------------------------

def resolve_route(name: str | None, path: str = ROUTES_PATH) -> list:
    """The vLLM tokens of a serving route in serve_routes.json; no name means no tokens."""
    if not name:
        return []
    routes = read_json(path)["routes"]
    if name not in routes:
        raise SystemExit(f"unknown route {name!r} in {os.path.basename(path)}; known: {', '.join(routes)}")
    return list(routes[name])


def run_general_check(args, out_dir: str) -> dict:
    """The general check on the model under test (and, with --lora, on its base too); returns its report."""
    sys.path.insert(0, os.path.join(_ENTRY, "general_check"))
    import run_general
    argv = ["--model", args.model, "--out", out_dir, "--backend", args.general_backend]
    if args.general_backend == "vllm":
        # The same server handling as the lines: $VLLM_SERVER_URL (serving --model and, under --lora-name, the
        # adapter), or a server started for the check and stopped after it.
        argv += ["--lora-name", args.lora_name, "--max-lora-rank", str(args.max_lora_rank),
                 "--gpu-memory-utilization", str(args.gpu_memory_utilization),
                 "--workers", str(args.workers or 32)]
        argv += [f"--serve-arg={t}" for t in args.serve_arg]
        if os.environ.get("VLLM_SERVER_URL"):
            argv += ["--server-url", os.environ["VLLM_SERVER_URL"]]
    else:
        argv += ["--device", args.general_device, "--batch-size", str(args.general_batch_size)]
    if args.revision:
        argv += ["--revision", args.revision]
    if args.lora:
        argv += ["--adapter", args.lora]
    rc = run_general.main(argv)
    if rc:
        raise RuntimeError(f"the general check exited with code {rc}")
    return read_json(os.path.join(out_dir, "report.json"))


def prefetch(args, settings) -> list:
    """Download what a run reads (the model, an adapter given as a Hub id, the judge and the general check's
    pinned sets) into the Hugging Face cache, and nothing else. Returns what was fetched."""
    from huggingface_hub import snapshot_download
    j = settings["judge"]
    got = []
    for repo, rev in ((args.model, args.revision), (j["model"], j["revision"])):
        snapshot_download(repo, revision=rev)
        got.append(f"{repo}@{rev or 'main'}")
    if args.lora and not os.path.exists(args.lora):
        snapshot_download(args.lora)
        got.append(args.lora)
    sys.path.insert(0, os.path.join(_ENTRY, "general_check"))
    import sets
    for name in ("ifeval", "gsm8k", "mmlu_pro", "bfcl"):
        sets.fetch(name)
        got.append(f"general check set {name}")
    return got


def gen_server(args, settings):
    url = os.environ.get("VLLM_SERVER_URL")
    if url:
        return vllm_io.Server(url=url, log=log)
    port = vllm_io.free_port()
    cmd = vllm_io.serve_command(args.model, port, revision=args.revision, lora=args.lora,
                                lora_name=args.lora_name, max_lora_rank=args.max_lora_rank,
                                seed=settings["generation"]["seed"],
                                gpu_memory_utilization=args.gpu_memory_utilization, extra=args.serve_arg)
    return vllm_io.Server(command=cmd, port=port, log_path=os.path.join(args.out, "vllm_lines.log"), log=log)


def judge_server(args, settings):
    url = os.environ.get("JUDGE_SERVER_URL")
    if url:
        return vllm_io.Server(url=url, log=log)
    j = settings["judge"]
    port = vllm_io.free_port()
    cmd = vllm_io.serve_command(j["model"], port, revision=j["revision"], max_logprobs=j["top_logprobs"],
                                gpu_memory_utilization=args.gpu_memory_utilization,
                                extra=["--dtype", j["dtype"]])
    return vllm_io.Server(command=cmd, port=port, log_path=os.path.join(args.out, "vllm_judge.log"), log=log)


def transformers_judge_step(args, settings, prompt, questions, grid_path, backend=None):
    """The judge in this process. A model loaded here is released before returning, with the GPU's cache,
    so the general check's vLLM server that starts next finds the memory free. Returns (counts, peak GiB of
    GPU memory the judge held, or None off CUDA)."""
    import gc
    j = settings["judge"]
    own = backend is None
    torch = None
    if own:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            else:
                torch = None
        except ImportError:
            torch = None
        backend = judge.TransformersBackend(
            j["model"], revision=j["revision"], dtype=j["dtype"], device=args.judge_device,
            attn_implementation=j["attn"], batch_size=j["batch_size"])
    c = write_grid(TransformersJudge(backend, settings, prompt, j["batch_size"]), questions, grid_path, 1)
    peak = None
    if own:
        del backend
        gc.collect()
        if torch is not None:
            peak = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            torch.cuda.empty_cache()
    return c, peak


def gpu_memory_gib(device: str = "cuda"):
    """(free, total) GiB on the GPU this process would use, or None when it cannot be read (no torch, no CUDA)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        free, total = torch.cuda.mem_get_info(torch.device(device))
        return round(free / 2 ** 30, 2), round(total / 2 ** 30, 2)
    except Exception:
        return None


def judge_memory_check(settings: dict, args, steps: list):
    """With a server at $VLLM_SERVER_URL, the transformers judge loads beside it. Returns a refusal message when the
    GPU's free memory is under the judge's need, measured before any generation; None otherwise. Without
    VLLM_SERVER_URL the command sizes and stops its own servers, so there is nothing to check."""
    if not os.environ.get("VLLM_SERVER_URL") or args.judge_path != "transformers" or "judge" not in steps:
        return None
    if not args.judge_device.startswith("cuda"):
        return None
    jm = settings["judge_memory"]
    need = round(jm["peak_gib"] + jm["margin_gib"], 2)
    mem = gpu_memory_gib(args.judge_device)
    if mem is None:
        log("warning: VLLM_SERVER_URL is set and the GPU's free memory could not be read; the judge needs "
            f"{need} GiB beside that server")
        return None
    free, total = mem
    log(f"gpu memory: {free} GiB free of {total} GiB with the server at VLLM_SERVER_URL running; the judge needs "
        f"{need} GiB")
    if free < need:
        return (f"only {free} GiB of GPU memory is free with the server at VLLM_SERVER_URL running, and the "
                f"transformers judge needs {need} GiB ({jm['peak_gib']} GiB measured peak on run eval-order-1 plus a "
                f"{jm['margin_gib']} GiB margin, eval_settings.json judge_memory). Run the eval with VLLM_SERVER_URL "
                "unset: it then starts its own vLLM server and stops it before the judge loads.")
    return None


def load_tokenizer(settings):
    from transformers import AutoTokenizer
    j = settings["judge"]
    return AutoTokenizer.from_pretrained(j["model"], revision=j["revision"])


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", default=SETTINGS_PATH)
    ap.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"))
    ap.add_argument("--prefetch", action="store_true", help="download the model, the judge and the general "
                                                             "check's sets, then stop")
    ap.add_argument("--bank", help="the held-out bank")
    ap.add_argument("--role", choices=("base", "tuned"))
    ap.add_argument("--model", help="the model under test (for --role tuned, the base model under --lora)")
    ap.add_argument("--revision")
    ap.add_argument("--lora", help="a LoRA adapter folder, served beside the base model")
    ap.add_argument("--lora-name", default="tuned")
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--serve-arg", action="append", default=[],
                    help="one token added to the generation server's `vllm serve` line, written "
                         "--serve-arg=--flag (repeat it for a flag's value); the judge server never gets them")
    ap.add_argument("--route", help="a serving route of eval/serve_routes.json: its tokens go to the generation "
                                    "server and the general check's server, before any --serve-arg")
    ap.add_argument("--served-name", help="the model name the generation server knows (default: --model, or "
                                          "--lora-name with --lora)")
    ap.add_argument("--out")
    ap.add_argument("--steps", default=",".join(STEPS))
    # Amendment 1 to pilot/order_protocol.json (pilot/order_protocol_amendments.json) uses the judge path whose
    # grid of the pair round's 160 lines differs least from the Mac grid. On an H100 (4 December,
    # run2/compare_cuda.json) transformers differed on 0 of 80 order calls and vLLM on 1 (a move from a tie), so
    # transformers is the default. --judge-path vllm stays for comparison only.
    ap.add_argument("--judge-path", choices=("vllm", "transformers"), default="transformers")
    ap.add_argument("--judge-device", default="cuda")
    ap.add_argument("--judge-batch-size", type=int, help="transformers judge path (default: the settings')")
    ap.add_argument("--workers", type=int, help="requests in flight at once (default: the settings')")
    ap.add_argument("--general-backend", choices=("vllm", "transformers"), default="vllm",
                    help="the general check on a vLLM server (the eval image has no peft) or in this process")
    ap.add_argument("--general-device", default="cuda", help="transformers general check only")
    ap.add_argument("--general-batch-size", type=int, default=32)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--seed", type=int, help="the run's sampling seed (default: the settings' generation seed); "
                                             "the judges rerun with three")
    return ap


def main(argv=None, tokenizer=None, transformers_backend=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    args.serve_arg = resolve_route(args.route) + args.serve_arg
    settings = read_json(args.settings)
    if args.seed is not None:
        settings["generation"]["seed"] = args.seed
    if args.workers is not None:
        settings["generation"]["workers"] = settings["judge"]["workers"] = args.workers
    if args.judge_batch_size is not None:
        settings["judge"]["batch_size"] = args.judge_batch_size
    if args.compare:
        print(compare(args.compare[0], args.compare[1], settings))
        return 0
    if args.prefetch:
        if not args.model:
            ap.error("--prefetch needs --model")
        for name in prefetch(args, settings):
            log(f"fetched {name}")
        return 0
    if not (args.bank and args.role and args.model and args.out):
        ap.error("--bank, --role, --model and --out are needed")
    if args.role == "tuned" and not args.lora and args.served_name is None:
        log("note: --role tuned without --lora scores --model as given")
    prompt = judge.load_prompt()
    try:
        check_settings(settings, prompt, args.role, read_json(args.bank).get("partition"))
    except ValueError as e:
        log(f"run_eval: refused: {e}")
        return 2
    steps = [s for s in args.steps.split(",") if s]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        ap.error(f"unknown steps {bad}")
    refusal = judge_memory_check(settings, args, steps)
    if refusal:
        log("run_eval: refused: " + refusal)
        return 2
    if "general" in steps:
        try:
            import pyarrow.parquet  # noqa: F401
        except ImportError:
            log("run_eval: refused: the general check reads parquet files and pyarrow is not installed; "
                "run `python -m pip install -r eval/requirements.txt` first (eval/USAGE.md)")
            return 2
    os.makedirs(args.out, exist_ok=True)
    run = {"role": args.role, "model": args.model, "revision": args.revision, "lora": args.lora,
           "route": args.route, "serve_args": args.serve_arg,
           "bank_sha256": hashlib.sha256(open(args.bank, "rb").read()).hexdigest(),
           "settings_sha256": settings_sha(settings)}
    run_path = os.path.join(args.out, "run.json")
    if os.path.exists(run_path) and read_json(run_path) != run:
        log(f"run_eval: refused: {args.out} holds a run with other settings, seed, bank or model ({run_path})")
        return 2
    write_json(run_path, run)
    values = load_values()
    bank = validate(read_json(args.bank), values)
    items_path, pairs_path = os.path.join(args.out, "items.jsonl"), os.path.join(args.out, "pairs.json")
    lines_path, grid_path = os.path.join(args.out, "lines.jsonl"), os.path.join(args.out, "grid.jsonl")
    timing_path = os.path.join(args.out, "timing.json")
    timing = read_json(timing_path) if os.path.exists(timing_path) else {}
    label = f"{args.role} {args.model}" + (f" + {args.lora}" if args.lora else "")

    if "items" in steps and not os.path.exists(items_path):
        t0 = time.time()
        items, pairs = make_items(bank, values, settings["pairs"])
        append_jsonl(items_path, items)
        write_json(pairs_path, pairs)
        timing["items"] = round(time.time() - t0, 1)
        log(f"items: {len(items)} from {len(pairs)} pairs")
    items, pairs = read_jsonl(items_path), read_json(pairs_path)

    if "lines" in steps:
        t0 = time.time()
        with gen_server(args, settings) as srv:
            served = args.served_name or (args.lora_name if args.lora else args.model)
            meta = {"role": args.role, "model": args.model, "revision": args.revision, "lora": args.lora,
                    "served": served}
            c = write_lines(srv.url, served, items, settings["generation"], lines_path,
                            settings["generation"]["workers"], meta)
            timing["server_start_lines"] = srv.started_seconds
            timing["launch_lines"] = srv.launch  # None when the server at VLLM_SERVER_URL was used
        timing["lines"] = round(time.time() - t0, 1)
        log(f"lines: asked {c['asked']}, already there {c['already']} ({timing['lines']} s)")

    if "judge" in steps:
        t0 = time.time()
        questions = judge_questions(items, read_jsonl(lines_path))
        if args.judge_path == "vllm":
            with judge_server(args, settings) as srv:
                impl = VLLMJudge(srv.url, settings, prompt, tokenizer or load_tokenizer(settings))
                c = write_grid(impl, questions, grid_path, settings["judge"]["workers"])
                timing["server_start_judge"] = srv.started_seconds
        else:
            mem = gpu_memory_gib(args.judge_device) if args.judge_device.startswith("cuda") else None
            if mem is not None:  # with the eval's own server stopped, or beside the one at VLLM_SERVER_URL
                timing["judge_free_gib"], timing["gpu_total_gib"] = mem
                log(f"gpu memory as the judge loads: {mem[0]} GiB free of {mem[1]} GiB")
            c, peak = transformers_judge_step(args, settings, prompt, questions, grid_path, transformers_backend)
            if peak is not None:
                timing["judge_peak_gib"] = peak
                log(f"judge peak GPU memory: {peak} GiB")
        timing["judge"] = round(time.time() - t0, 1)
        timing["judge_path"] = args.judge_path
        log(f"judge: asked {c['asked']}, empty {c['empty']}, already there {c['already']} ({timing['judge']} s)")

    general_dir = os.path.join(args.out, "general")
    if "general" in steps and not os.path.exists(os.path.join(general_dir, "report.json")):
        t0 = time.time()
        report = run_general_check(args, general_dir)
        timing["general"] = round(time.time() - t0, 1)
        timing["launch_general"] = report.get("server_launch")
        log(f"general: {timing['general']} s")

    write_json(timing_path, timing)
    vllm_time = sum(timing.get(k) or 0 for k in ("lines", "judge", "general"))
    if vllm_time > settings["limits_seconds"]["vllm_eval"]:
        log(f"warning: lines, judge and general check took {vllm_time} s, over the eval's limit of "
            f"{settings['limits_seconds']['vllm_eval']} s")

    if "score" in steps:
        grid = read_jsonl(grid_path)
        outcomes = pair_outcomes(items, grid, pairs, settings["order"]["tie_width"])
        summary = summarize(outcomes, pairs, grid, settings)
        summary["full_name_openers"] = full_name_openers(items, read_jsonl(lines_path))
        pairs_sha = hashlib.sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest()
        write_json(os.path.join(args.out, "score.json"),
                   {"label": label, "role": args.role, "model": args.model, "revision": args.revision,
                    "lora": args.lora, "judge_path": timing.get("judge_path"), "settings": settings,
                    "pairs_sha256": pairs_sha, "summary": summary, "pair_scores": pair_scores(outcomes),
                    "outcomes": outcomes, "timing": timing,
                    "general": read_json(os.path.join(general_dir, "report.json"))
                    if os.path.exists(os.path.join(general_dir, "report.json")) else None})
        print(format_summary(summary, label))
        fn = summary["full_name_openers"]
        print(f"lines opening with the listener's full name: {fn['opens_with_full_name']} of {fn['lines']} "
              f"({fn['share']:.1%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
