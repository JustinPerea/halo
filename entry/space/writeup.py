"""The Space's writeup: one template, rendered to the README body and to writeup.html.

  writeup.py --numbers FILE --out DIR [--manifest FILE --description FILE ...]

Every figure is read from numbers.json, the manifest, platforms_used.md, third_party.json, VENDOR.json,
encoding.json and judge_check.json; the team lead's handle comes from the acknowledgment line of the description.
A number the template types itself, or a missing source, fails the render.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = os.path.dirname(HERE)
REPO = os.path.dirname(ENTRY)
for _path in (ENTRY, HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from eval import judge_check  # noqa: E402
from local_paths import find_local_path  # noqa: E402

TITLE = "Feeling lines field"
FRONT_MATTER = """---
title: Feeling lines field
colorFrom: gray
colorTo: gray
sdk: static
app_file: index.html
license: apache-2.0
short_description: Base and tuned model lines as sparks in a frame
header: mini
---
"""
FIRST_ENTRY = "ft-hf, Qwen3-4B"
CSP = "default-src 'self'; script-src 'none'; style-src 'self'; img-src 'self' data:; connect-src 'self'"
ACKNOWLEDGMENT = re.compile(r"Rules read and accepted by: @([A-Za-z0-9][A-Za-z0-9-]*)")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
CODE_SPAN = re.compile(r"`([^`]+)`")
JUDGE_WORDS = re.compile(r"order score|judge", re.I)


class WriteupError(ValueError):
    pass


def default_paths() -> dict:
    return {
        "encoding": os.path.join(HERE, "encoding.json"),
        "judge_check": judge_check.JUDGE_CHECK_PATH,
        "manifest": os.path.join(REPO, "competition", "submission.yaml"),
        "description": os.path.join(REPO, "competition", "SUBMISSION.md"),
        "platforms": os.path.join(ENTRY, "submission", "platforms_used.md"),
        "third_party": os.path.join(ENTRY, "cards", "third_party.json"),
        "vendor": os.path.join(HERE, "VENDOR.json"),
        "settings": os.path.join(ENTRY, "submission", "settings.json"),
    }


def read_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def read_json_file(path: str):
    return json.loads(read_text(path))


def read_handle(description: str) -> str:
    """The team lead's GitHub handle from the description's acknowledgment line; raises when there is none."""
    found = ACKNOWLEDGMENT.search(description)
    if not found:
        raise WriteupError("the description has no acknowledgment line naming the team lead")
    return found.group(1)


def load_inputs(paths: dict, numbers: dict | None = None) -> dict:
    """Every source of the writeup, parsed. `numbers`, when given, is the parsed numbers.json; otherwise
    paths["numbers"] names it (it has no default)."""
    with open(paths["manifest"], encoding="utf-8") as f:
        manifest = yaml.safe_load(f)
    return {
        "numbers": numbers if numbers is not None else read_json_file(paths["numbers"]),
        "encoding": read_json_file(paths["encoding"]),
        "check": judge_check.read_judge_check(paths["judge_check"]),
        "manifest": manifest,
        "handle": read_handle(read_text(paths["description"])),
        "platforms": read_text(paths["platforms"]),
        "third_party": read_json_file(paths["third_party"]),
        "vendor": read_json_file(paths["vendor"]),
        "settings": read_json_file(paths["settings"]),
    }


def show(numbers: dict, *path) -> str:
    """The display string of the figure at path in numbers.json; raises naming the path when it is missing."""
    node = numbers
    for key in path:
        try:
            node = node[key]
        except (KeyError, IndexError, TypeError):
            raise WriteupError(f"numbers.json lacks {'.'.join(map(str, path))}") from None
    if not isinstance(node, dict) or "display" not in node:
        raise WriteupError(f"numbers.json at {'.'.join(map(str, path))} is not a figure")
    return node["display"]


def listed(items: list) -> str:
    """Items as running text: "a", "a and b", "a, b and c"."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def code(text: str) -> str:
    return f"`{text}`"


def ifeval_row(numbers: dict) -> dict:
    for row in numbers["general"]:
        if row["set"]["value"] == "ifeval":
            return row
    raise WriteupError("numbers.json has no IFEval row in general")


def task_section(inp: dict) -> tuple:
    n = inp["numbers"]
    return "Task", [
        ("p", inp["manifest"]["description"]),
        ("p", "Given a note that names a listener, an event and how strongly each feeling is felt, the model speaks "
              "one line. The line should sound stronger as the feeling does, without naming it."),
        ("p", f"The page of this Space shows the lines as sparks in a frame. The {show(n, 'counts', 'base')} base model "
              f"lines and {show(n, 'counts', 'tuned')} tuned model lines pair up by item and sample, and each pair throws "
              f"sparks from its base line toward its tuned line. The {show(n, 'counts', 'checkpoint')} checkpoint lines "
              f"set the pace of that move. The {show(n, 'counts', 'train')} training rows are part of the map's fit and "
              "are not drawn."),
    ]


def credit_section(inp: dict) -> tuple:
    n = inp["numbers"]
    return "What this entry adds", [
        ("p", f"The dataset, its generation code and the eval are the work of our first entry ({FIRST_ENTRY}), and "
              f"are credited to it. This entry adds another base model, {code(show(n, 'models', 'base'))}, with its own "
              "training and measurements, and the spark page, which shows how the lines moved."),
        ("p", "What ran on which platform is in this entry's own Platforms used section below."),
    ]


def low_power_sentence(encoding: dict) -> str:
    """The plain view the page falls back to, with the thresholds encoding.json's low_power gives the page."""
    low = encoding["low_power"]
    return ("The page has a plain view with one spark per pair and no tails or glow; every pair can still be read. It "
            "opens on that view where the browser draws in software or the reader asks for reduced motion, and switches "
            f"to it when the page draws fewer than {low['fps_floor']} frames a second, by the median gap between frames, "
            f"for {low['windows']} windows of {low['window_seconds']} seconds in a row. With reduced motion the view holds "
            "still at the end of the run. A button in the plain view turns every spark, the tails and the glow back on.")


def method_section(inp: dict) -> tuple:
    n, clause = inp["numbers"], inp["numbers"]["judge_clause"]
    checks = listed([show(row, "set") for row in n["general"]])
    decoration = inp["encoding"]["decoration"]
    blocks = [
        ("p", f"Training: Halo's unchanged SFT script trained a LoRA adapter on {show(n, 'dataset', 'rows')} rows of "
              f"{code(show(n, 'dataset', 'repo'))} (revision {show(n, 'dataset', 'revision')}, file "
              f"{code(show(n, 'dataset', 'path'))}, checksum {show(n, 'dataset', 'sha256')}). The base model is "
              f"{code(show(n, 'models', 'base'))} at revision {show(n, 'models', 'base_revision')}. The adapter is "
              f"{code(show(n, 'models', 'adapter'))} at commit {show(n, 'models', 'adapter_commit')}, checkpoint "
              f"{show(n, 'models', 'adapter_checkpoint')}."),
        ("p", f"Eval: the base and the tuned model each wrote lines for {show(n, 'items', 'eval')} eval items and "
              f"{show(n, 'items', 'fresh')} fresh items, over the eval seeds. A judge reads two lines and says which "
              "sounds stronger. The order score is how often the line written for the stronger feeling is read as the "
              f"stronger, a tie counting half. {clause}"),
        ("p", f"General check: subsets of {checks} run on the base and the tuned model, to see what the training "
              "costs elsewhere."),
        ("p", f"The map: each line is embedded with {code(show(n, 'positions', 'embedder'))} at revision "
              f"{show(n, 'positions', 'embedder_revision')} and projected to three dimensions with UMAP. Projection "
              f"{show(n, 'positions', 'version')} uses {show(n, 'positions', 'neighbours')} neighbours, minimum distance "
              f"{show(n, 'positions', 'min_dist')}, the {show(n, 'positions', 'metric')} metric and random state "
              f"{show(n, 'positions', 'random_state')}. The projection was fitted once on the "
              f"{show(n, 'positions', 'fit')} training, base and tuned lines, and the {show(n, 'positions', 'transform')} "
              f"checkpoint lines were placed with the same fit. The page places each line at the x and y of its saved "
              f"coordinates (checksum {show(n, 'positions', 'coords_sha256')}); the z axis is not drawn."),
        ("h3", "The page"),
        ("p", "Each pair of a base model line and a tuned model line for the same item and sample throws sparks inside "
              "the frame. Hovering or tapping a spark, or moving between pairs with the arrow keys, shows the pair's two "
              "lines. What drives each property:"),
        ("ul", [f"{m['label']}: {m['driven_by']}" for m in inp["encoding"]["mappings"]]),
        ("h3", "Decoration"),
        ("p", inp["encoding"]["legend"]["decoration"]),
        ("ul", [f"{item['label']}: {item['shows']}" for item in decoration]),
    ]
    blocks.append(("p", low_power_sentence(inp["encoding"])))
    return "Method", blocks


def score_rows(n: dict) -> list:
    names = (("eval", "Eval items"), ("fresh", "Fresh items"), ("all", "Both"))
    return [[label, show(n, "scores", "base", ns, "mean"), show(n, "scores", "tuned", ns, "mean")] for ns, label in names]


def seed_rows(n: dict) -> list:
    rows = []
    for i, entry in enumerate(n["scores"]["base"]["eval"]["seeds"]):
        for ns, label in (("eval", "eval"), ("fresh", "fresh")):
            base, tuned = n["scores"]["base"][ns]["seeds"][i], n["scores"]["tuned"][ns]["seeds"][i]
            rows.append([entry["seed"]["display"], label, f"{base['score']['display']} {base['interval']['display']}",
                         f"{tuned['score']['display']} {tuned['interval']['display']}"])
    return rows


def general_rows(n: dict) -> list:
    return [[show(row, "set"), show(row, "n"), show(row, "base"), show(row, "adapter"), show(row, "delta"),
             show(row, "drop")] for row in n["general"]]


def results_section(inp: dict) -> tuple:
    n, clause = inp["numbers"], inp["numbers"]["judge_clause"]
    limits = f"{judge_check.judge_limitation(inp['check'])} {inp['settings']['limitations']}"
    return "Results before and after tuning", [
        ("p", f"Order score before and after tuning, the mean over the eval seeds, then each seed with its 95% interval. "
              f"{clause}"),
        ("table", ["", "Base", "Tuned"], score_rows(n)),
        ("table", ["Seed", "Items", "Base", "Tuned"], seed_rows(n)),
        ("p", "Other abilities after tuning, from the general check: the mean over the runs, the change, and whether "
              "any run flagged a clear drop."),
        ("table", ["Check", "Items", "Base", "Tuned", "Change", "Clear drop"], general_rows(n)),
        ("p", limits),
    ]


def findings_section(inp: dict) -> tuple:
    n, clause = inp["numbers"], inp["numbers"]["judge_clause"]
    row = ifeval_row(n)
    curve = n.get("curve")
    if not curve:
        raise WriteupError("numbers.json lacks curve")
    curve_rows = [[show(r, "step"), show(r, "dev_order"), show(r, "ifeval")] for r in curve["rows"]]
    return "Findings", [
        ("h3", "IFEval cost"),
        ("p", f"IFEval, the check of following written instructions, scored {show(row, 'base')} before tuning and "
              f"{show(row, 'adapter')} after, a change of {show(row, 'delta')}. "
              + ("At least one run flagged it as a clear drop. " if row["drop"]["value"] else "No run flagged a clear drop. ")
              + "The tuned model answers in the short plain prose it was trained on and drops the formatting and "
              "length constraints IFEval sets."),
        ("h3", "Checkpoint curve"),
        ("p", "Dev order score and held-apart IFEval share at each saved checkpoint. The dev items come from the "
              "training bank, not the eval bank. The held-apart IFEval prompts are separate from the ones the general "
              "check reports, so choosing a checkpoint read no reported item. The kept checkpoint, "
              f"{show(n, 'models', 'adapter_checkpoint')}, was chosen by a rule fixed before any of these scores was "
              f"read. {clause}"),
        ("table", ["Step", "Dev order score", "Held-apart IFEval"], curve_rows),
        ("h3", "Memorised lines"),
        ("p", f"{show(n, 'collisions', 'total')} lines that a model wrote on held-apart items equal a line already in "
              f"the data after normalising. {show(n, 'collisions', 'training')} reproduce a training row and "
              f"{show(n, 'collisions', 'shared')} are short lines two models both wrote. Each was read next to its source; "
              "none carries a held-apart item or its score."),
        ("p", f"No eval or fresh item is a copy of a training row: exact copies number {show(n, 'overlap', 'eval_exact')} and {show(n, 'overlap', 'fresh_exact')}, and the nearest "
              f"pair shares {show(n, 'overlap', 'eval_max')} of its words on the eval items and "
              f"{show(n, 'overlap', 'fresh_max')} on the fresh items, against a near-copy threshold of "
              f"{show(n, 'overlap', 'threshold')}."),
        ("h3", "The jump at the first checkpoint"),
        ("p", f"The mean position of the checkpoint lines moves {show(n, 'jump', 'move')} from step "
              f"{show(n, 'jump', 'from_step')} to step {show(n, 'jump', 'to_step')}, more than the "
              f"{show(n, 'jump', 'radius')} RMS radius of the fitted cloud. For every later step it stays between "
              f"{show(n, 'jump', 'later_min')} and {show(n, 'jump', 'later_max')} from its first position, so on the "
              f"page each pair's sparks are pulled almost all the way to the tuned line by step {show(n, 'jump', 'to_step')}, "
              "and the pull changes little after."),
    ]


def reproduce_section(inp: dict) -> tuple:
    manifest = inp["manifest"]
    run, tune = manifest["run"], manifest["finetune"]
    return "How to reproduce", [
        ("p", f"Both commands run from a clean checkout of the submission branch on {run['gpus']} {run['hardware']} GPU "
              "and need no access token."),
        ("p", f"Training, {code('run.command')} (about {run['minutes']} minutes):"),
        ("code", run["command"]),
        ("p", f"Evaluation, {code('finetune.eval_command')}:"),
        ("code", tune["eval_command"]),
        ("p", inp["settings"]["runtime"] + "."),
    ]


def third_party_rows(tp: dict, vendor: dict) -> list:
    rows = []
    for kind in ("models", "datasets"):
        for name, m in tp[kind].items():
            role = m["role"] + (f" (served by {m['served_by']})" if m.get("served_by") else "")
            rows.append([kind[:-1], code(name), m["revision"], m["licence"], role])
    for name, lib in tp["libraries"].items():
        if lib["version"] != vendor["version"]:
            raise WriteupError(f"third_party.json says {name} {lib['version']}, VENDOR.json pins {vendor['version']}")
        rows.append(["library", code(name), lib["version"], lib["licence"], lib["role"]])
    return rows


def third_party_section(inp: dict) -> tuple:
    return "Third-party models, datasets and code", [
        ("table", ["Kind", "Name", "Revision", "Licence", "Role"], third_party_rows(inp["third_party"], inp["vendor"])),
        ("p", "Licences are the licence field of each Hub card at the listed revision, read on the date recorded in "
              f"{code('entry/cards/third_party.json')}. three.js is the unmodified npm release, with the checksum of "
              f"each vendored file in {code('entry/space/VENDOR.json')}."),
    ]


def markdown_blocks(text: str) -> list:
    """Blocks of a small Markdown file: ## and ### headings, paragraphs and - lists."""
    blocks, para, items = [], [], []

    def flush():
        nonlocal para, items
        if para:
            blocks.append(("p", " ".join(para)))
        if items:
            blocks.append(("ul", items))
        para, items = [], []

    for line in text.splitlines():
        if line.startswith("### "):
            flush()
            blocks.append(("h3", line[4:].strip()))
        elif line.startswith("- "):
            if para:
                flush()
            items.append(line[2:].strip())
        elif line.strip():
            if items:
                flush()
            para.append(line.strip())
        else:
            flush()
    flush()
    return blocks


def platforms_section(inp: dict) -> tuple:
    body = inp["platforms"].lstrip().split("\n", 1)
    if body[0].strip() != "## Platforms used" or len(body) < 2:
        raise WriteupError("platforms_used.md must start with the heading '## Platforms used'")
    return "Platforms used", markdown_blocks(body[1])


def made_section(inp: dict) -> tuple:
    models = {}
    for agent in inp["manifest"]["agents"]:
        models.setdefault(agent["name"], []).append(agent["model"])
    agents = "; ".join(f"{name} running {listed(names)}" for name, names in models.items())
    return "How it was made", [
        ("p", f"The work was planned and run by coding agents: {agents}. Each decision was dated and logged as it was "
              f"made; {code('competition/decision-log.md')} is a copy of that log with private details removed."),
        ("p", "A person made these calls: the track and the base model, the rule for choosing the checkpoint, "
              "which model reads the pairs, and what gets published."),
    ]


def lead_section(inp: dict) -> tuple:
    return "Team lead", [("p", f"Team lead: @{inp['handle']}")]


def sections(inp: dict) -> list:
    """The writeup as (title, blocks) pairs in order; a block is ("p", text), ("h3", text), ("ul", items), ("code", text)
    or ("table", header, rows)."""
    build = (task_section, credit_section, method_section, results_section, findings_section, reproduce_section,
             third_party_section, platforms_section, made_section, lead_section)
    return [make(inp) for make in build]


def table_markdown(header: list, rows: list) -> str:
    def line(cells):
        return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"
    return "\n".join([line(header), line(["---"] * len(header)), *[line(r) for r in rows]])


def block_markdown(block: tuple) -> str:
    kind = block[0]
    if kind == "p":
        return block[1]
    if kind == "h3":
        return f"### {block[1]}"
    if kind == "ul":
        return "\n".join(f"- {item}" for item in block[1])
    if kind == "code":
        return f"```bash\n{block[1]}\n```"
    return table_markdown(block[1], block[2])


def render_markdown(inp: dict) -> str:
    """The README: the Hub front matter, then the title and every section."""
    parts = [FRONT_MATTER.rstrip("\n"), f"# {TITLE}"]
    for title, blocks in sections(inp):
        parts.append(f"## {title}")
        parts.extend(block_markdown(b) for b in blocks)
    return "\n\n".join(parts) + "\n"


def inline_html(text: str) -> str:
    return CODE_SPAN.sub(lambda m: f"<code>{m.group(1)}</code>", html.escape(text, quote=False))


def table_html(header: list, rows: list) -> str:
    head = "".join(f"<th>{inline_html(str(c))}</th>" for c in header)
    body = "\n".join("<tr>" + "".join(f"<td>{inline_html(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table>\n<tr>{head}</tr>\n{body}\n</table>'


def block_html(block: tuple) -> str:
    kind = block[0]
    if kind == "p":
        return f"<p>{inline_html(block[1])}</p>"
    if kind == "h3":
        return f"<h3>{inline_html(block[1])}</h3>"
    if kind == "ul":
        return "<ul>\n" + "\n".join(f"<li>{inline_html(i)}</li>" for i in block[1]) + "\n</ul>"
    if kind == "code":
        return f"<pre><code>{html.escape(block[1], quote=False)}</code></pre>"
    return table_html(block[1], block[2])


def slug(title: str) -> str:
    return re.sub(r"[^a-z]+", "-", title.lower()).strip("-")


def render_html(inp: dict) -> str:
    """writeup.html: the same sections, the spark page's stylesheet and policy minus scripts, a link back to the page."""
    out = ["<!doctype html>", '<html lang="en">', "<head>", '<meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           f'<meta http-equiv="Content-Security-Policy" content="{CSP}">', f"<title>{TITLE}: writeup</title>",
           '<link rel="icon" href="data:,">', '<link rel="stylesheet" href="./style.css">', "</head>", "<body>",
           '<main class="writeup">', '<p><a href="./index.html">Back to the sparks</a></p>', f"<h1>{TITLE}</h1>"]
    for title, blocks in sections(inp):
        out.append(f'<h2 id="{slug(title)}">{html.escape(title)}</h2>')
        out.extend(block_html(b) for b in blocks)
    out.extend(["</main>", "</body>", "</html>", ""])
    return "\n".join(out)


def allowed_text(inp: dict) -> str:
    """Every source a number of the rendered text may come from, as one string."""
    manifest = inp["manifest"]
    parts = [json.dumps(inp["numbers"]), json.dumps(inp["third_party"]), inp["platforms"], inp["settings"]["runtime"],
             json.dumps(manifest["run"]), json.dumps(manifest["finetune"]), json.dumps(manifest["agents"]),
             json.dumps(inp["vendor"]["version"]), json.dumps(inp["encoding"]["decoration"]),
             json.dumps(inp["encoding"]["legend"]), json.dumps(inp["encoding"]["low_power"]),
             json.dumps(inp["encoding"]["mappings"]), FIRST_ENTRY]
    return "\n".join(parts)


def stray_numbers(text: str, inp: dict) -> list:
    """Number tokens of text that no source gives."""
    allowed = set(NUMBER.findall(allowed_text(inp)))
    return sorted({t for t in NUMBER.findall(text) if t not in allowed})


def check_rendered(text: str, inp: dict) -> None:
    visible = re.sub(r"<[^>]+>", " ", text.split("\n---\n", 1)[-1])
    stray = stray_numbers(visible, inp)
    if stray:
        raise WriteupError(f"the writeup holds numbers no source gives: {stray}")
    if find_local_path(text):
        raise WriteupError("the writeup would carry a local path")


def render_pair(inp: dict) -> tuple:
    """(README.md text, writeup.html text), each checked for stray numbers and local paths."""
    readme, page = render_markdown(inp), render_html(inp)
    for text in (readme, page):
        check_rendered(text, inp)
    return readme, page


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--numbers", required=True)
    ap.add_argument("--out", required=True, help="a folder to write README.md and writeup.html into")
    defaults = default_paths()
    for name in defaults:
        ap.add_argument(f"--{name.replace('_', '-')}", default=defaults[name])
    args = ap.parse_args(argv)
    paths = {name: getattr(args, name) for name in ("numbers", *defaults)}
    try:
        readme, page = render_pair(load_inputs(paths))
    except (WriteupError, judge_check.JudgeCheckError, OSError, KeyError, ValueError, yaml.YAMLError) as e:
        print(f"writeup: {e}", file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=True)
    for name, text in (("README.md", readme), ("writeup.html", page)):
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            f.write(text)
    print(f"WRITEUP_OK {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
