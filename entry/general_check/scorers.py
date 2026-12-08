"""Prompts and scorers for the general check. Standard library only.

Each set turns its rows into items {id, kind, messages, ...} and scores a reply per item as 0 or 1:

    ifeval    generate; every instruction in the prompt followed (strict), ifeval_checks.py
    gsm8k     generate; the final number equals the reference answer
    mmlu_pro  no generation: the option letter with the highest next-token logit after "Answer: "
    bfcl      generate with the functions passed as tools; BFCL's AST check of the call (bfcl_checker.py)
"""
from __future__ import annotations

import ast
import json
import re

THINK_RE = re.compile(r"<think>.*?</think>", re.S)
LETTERS = "ABCDEFGHIJ"


def strip_thinking(text: str) -> str:
    """Drop a reasoning block if the model wrote one; the answer is what follows it."""
    text = THINK_RE.sub("", text)
    if "</think>" in text:  # an opening tag the template put in the prompt
        text = text.split("</think>", 1)[1]
    return text.strip()


# ------------------------------------------------------------------ GSM8K
GSM8K_INSTRUCTION = ("Solve the problem step by step. End with a final line of the form "
                     "\"The answer is N\", where N is a number.")
NUM_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")
ANSWER_RE = re.compile(r"answer is[:\s]*\**\s*\$?\s*(-?[\d,]*\.?\d+)", re.I)


def gsm8k_items(rows):
    return [{"id": f"gsm8k/{r['_idx']}", "kind": "generate",
             "messages": [{"role": "user", "content": f"{r['question']}\n\n{GSM8K_INSTRUCTION}"}],
             "gold": r["answer"].split("####")[-1].strip()} for r in rows]


def _num(s):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        x = float(s)
    except ValueError:
        return None
    return int(x) if x == int(x) else x


def gsm8k_extract(reply: str):
    text = strip_thinking(reply)
    m = ANSWER_RE.findall(text)
    if m:
        return _num(m[-1])
    nums = NUM_RE.findall(text)
    return _num(nums[-1]) if nums else None


def gsm8k_score(item, reply):
    got = gsm8k_extract(reply)
    return 1 if got is not None and got == _num(item["gold"]) else 0


# ------------------------------------------------------------------ MMLU-Pro
def mmlu_pro_items(rows):
    items = []
    for r in rows:
        opts = [o for o in r["options"]]
        lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
        content = (f"The following is a multiple choice question about {r['category']}. "
                   f"Reply with the letter of the correct option only.\n\nQuestion: {r['question']}\n\nOptions:\n{lines}")
        items.append({"id": f"mmlu_pro/{r['question_id']}", "kind": "choice", "letters": LETTERS[:len(opts)],
                      "messages": [{"role": "user", "content": content}], "answer_prefix": "Answer: ",
                      "gold": LETTERS[int(r["answer_index"])], "category": r["category"]})
    return items


def mmlu_pro_score(item, letter):
    return 1 if letter == item["gold"] else 0


# ------------------------------------------------------------------ BFCL (simple and multiple)
TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


def json_schema(p):
    """BFCL's parameter description as JSON Schema, the form chat templates expect for tools."""
    if isinstance(p, dict):
        out = {}
        for k, v in p.items():
            if k == "type" and isinstance(v, str):
                out[k] = TYPE_MAP.get(v, v)
            elif k in ("properties",) and isinstance(v, dict):
                out[k] = {name: json_schema(sub) for name, sub in v.items()}
            elif k == "items":
                out[k] = json_schema(v)
            else:
                out[k] = v
        return out
    return p


def tool_name(name: str) -> str:
    """Dots aren't allowed in function names by most tool formats (BFCL makes the same change)."""
    return name.replace(".", "_")


def bfcl_items(rows, answers, category):
    by_id = {a["id"]: a["ground_truth"] for a in answers}
    items = []
    for r in rows:
        tools = [{"type": "function", "function": {"name": tool_name(f["name"]), "description": f.get("description", ""),
                                                   "parameters": json_schema(f["parameters"])}} for f in r["function"]]
        items.append({"id": f"bfcl/{r['id']}", "kind": "generate", "category": category,
                      "messages": r["question"][0], "tools": tools, "functions": r["function"],
                      "names": {tool_name(f["name"]): f["name"] for f in r["function"]},
                      "gold": by_id[r["id"]]})
    return items


TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def _json_values(text):
    """Every JSON object or array that parses at a "{" or "[" in the text, left to right, not nested."""
    dec, pos, out = json.JSONDecoder(), 0, []
    while True:
        starts = [k for k in (text.find("{", pos), text.find("[", pos)) if k >= 0]
        if not starts:
            return out
        start = min(starts)
        try:
            obj, pos = dec.raw_decode(text, start)
            out.append(obj)
        except ValueError:
            pos = start + 1


def _as_call(obj, names):
    """{original_name: args} from {"name", "arguments"|"parameters"} (also nested under "function"), else None."""
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("function"), dict):
        obj = obj["function"]
    name = obj.get("name")
    args = obj.get("arguments", obj.get("parameters"))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if not isinstance(name, str) or not isinstance(args, dict):
        return None
    return {names.get(name, name): args}


def _calls_in(values, names):
    calls = []
    for v in values:
        for o in (v if isinstance(v, list) else [v]):
            c = _as_call(o, names)
            if c:
                calls.append(c)
    return calls


def _python_calls(text, names):
    calls = []
    for short, full in names.items():
        for cand in (full, short):
            for m in re.finditer(re.escape(cand) + r"\s*\(", text):
                depth, k = 0, m.end() - 1
                for k in range(m.end() - 1, len(text)):
                    depth += {"(": 1, ")": -1}.get(text[k], 0)
                    if depth == 0:
                        break
                src = "f" + text[m.end() - 1:k + 1]
                try:
                    node = ast.parse(src, mode="eval").body
                    if not isinstance(node, ast.Call) or node.args:
                        continue
                    calls.append((m.start(), {full: {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}}))
                except (SyntaxError, ValueError):
                    continue
    seen, out = set(), []
    for pos, call in sorted(calls, key=lambda c: c[0]):
        if pos not in seen:
            seen.add(pos)
            out.append(call)
    return out


GEMMA_QUOTE = '<|"|>'
GEMMA_CALL_RE = re.compile(r"<\|tool_call>\s*call:([\w.\-]+)\s*(?=\{)")


def _gemma_value(s, i):
    """One value of Gemma 4's tool-call syntax at s[i]: {key:value,...} with bare keys, [..], strings quoted
    as <|"|>...<|"|>, and bare numbers, true, false and null. Returns (value, next index)."""
    while i < len(s) and s[i] in " \n\t":
        i += 1
    if s.startswith(GEMMA_QUOTE, i):
        j = s.index(GEMMA_QUOTE, i + len(GEMMA_QUOTE))
        return s[i + len(GEMMA_QUOTE):j], j + len(GEMMA_QUOTE)
    if s[i] == "{":
        obj, i = {}, i + 1
        while True:
            while s[i] in " \n\t,":
                i += 1
            if s[i] == "}":
                return obj, i + 1
            k = s.index(":", i)
            key = s[i:k].strip()
            obj[key], i = _gemma_value(s, k + 1)
    if s[i] == "[":
        arr, i = [], i + 1
        while True:
            while s[i] in " \n\t,":
                i += 1
            if s[i] == "]":
                return arr, i + 1
            v, i = _gemma_value(s, i)
            arr.append(v)
    j = i
    while j < len(s) and s[j] not in ",}]":
        j += 1
    tok = s[i:j].strip()
    if tok in ("true", "false", "null"):
        return {"true": True, "false": False, "null": None}[tok], j
    try:
        return (int(tok) if re.fullmatch(r"-?\d+", tok) else float(tok)), j
    except ValueError:
        return tok, j


def _gemma_calls(raw, names):
    calls = []
    for m in GEMMA_CALL_RE.finditer(raw):
        try:
            args, _ = _gemma_value(raw, m.end())
        except (ValueError, IndexError):
            continue
        if isinstance(args, dict):
            calls.append({names.get(m.group(1), m.group(1)): args})
    return calls


def bfcl_parse(reply: str, names: dict):
    """The calls in a reply as [{original_name: {param: value}}], from the first format that yields any:
    Gemma 4's <|tool_call>call:name{...} syntax, <tool_call> JSON blocks (Qwen and others), bare JSON with
    name and arguments, then Python call syntax. `reply` is decoded with special tokens kept, since Gemma's
    string quotes are special tokens."""
    text = strip_thinking(reply)
    gemma = _gemma_calls(text, names)
    if gemma:
        return gemma
    tagged = _calls_in([v for block in TOOL_CALL_TAG_RE.findall(text) for v in _json_values(block)], names)
    if tagged:
        return tagged
    bare = _calls_in(_json_values(text), names)
    if bare:
        return bare
    return _python_calls(text, names)


def bfcl_score(item, reply):
    from bfcl_checker import ast_check  # noqa: E402  (imported lazily; run_general puts this folder on sys.path)

    calls = bfcl_parse(reply, item["names"])
    if not calls:
        return 0
    return 1 if ast_check(item["functions"], calls, item["gold"], item["category"])["valid"] else 0


def _first_answer(v):
    """A BFCL possible answer as a value: inside a dict (or a list of dicts), each key again lists its
    acceptable values, so take the first one there too."""
    if isinstance(v, dict):
        return {k: _first_answer(next(x for x in vals if x != "")) for k, vals in v.items() if any(x != "" for x in vals)}
    if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
        return [_first_answer(x) for x in v]
    return v


def gold_reply(item) -> str:
    """A reply that should score 1, for the scorer self-test."""
    if item["id"].startswith("gsm8k/"):
        return f"Working it through.\nThe answer is {item['gold']}"
    if item["id"].startswith("bfcl/"):
        call = item["gold"][0]
        name, params = next(iter(call.items()))
        args = {}
        for k, vals in params.items():
            v = next((x for x in vals if x != ""), None)
            if v is not None:
                args[k] = _first_answer(v)
        return "<tool_call>\n" + json.dumps({"name": tool_name(name), "arguments": args}) + "\n</tool_call>"
    raise KeyError(item["id"])
