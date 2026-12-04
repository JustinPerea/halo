"""Reading and editing competition/submission.yaml without losing its comments.

The manifest is strict: a key the template does not have (outside `extra`), a quoted number or a YAML error
makes the whole file unreadable (the template's header; AGENTS.md, "The manifest"). So:

- `load` parses with a loader that refuses a duplicate key, which a plain YAML load would silently resolve.
- `set_values` edits the template line by line: each value is replaced on its own line and the comment after it
  is kept. Values are written as JSON, which is YAML: strings double-quoted, numbers bare, lists and maps in
  flow style on one line, so a number can never come out quoted.
"""
from __future__ import annotations

import json
import re

import yaml

KEY_LINE = re.compile(r"^(?P<indent>[ ]*)(?P<key>[A-Za-z_][A-Za-z0-9_]*):(?P<rest>.*)$")


class ManifestError(ValueError):
    pass


class _StrictLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise ManifestError(f"line {key_node.start_mark.line + 1}: key {key!r} appears twice")
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def load(text: str) -> dict:
    """The manifest as a dict; ManifestError on a YAML error, a duplicate key or a top level that is not a map."""
    try:
        data = yaml.load(text, Loader=_StrictLoader)  # noqa: S506 (a SafeLoader subclass)
    except yaml.YAMLError as e:
        raise ManifestError(f"YAML error: {e}") from None
    if not isinstance(data, dict):
        raise ManifestError("the manifest's top level is not a map")
    return data


def _split_value(rest: str) -> tuple:
    """(value text, trailing text from the comment on) of what follows `key:` on a line."""
    i, n, quote = 0, len(rest), None
    while i < n:
        c = rest[i]
        if quote:
            if c == "\\" and quote == '"':
                i += 2
                continue
            if c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c == "#" and (i == 0 or rest[i - 1] in " \t"):
            return rest[:i], rest[i:]
        i += 1
    return rest, ""


def key_lines(text: str) -> dict:
    """{dotted key path: line index} for every key line of the file, from its indentation."""
    out, stack = {}, []
    for i, line in enumerate(text.split("\n")):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = KEY_LINE.match(line)
        if not m:
            continue
        indent = len(m["indent"])
        while stack and stack[-1][0] >= indent:
            stack.pop()
        stack.append((indent, m["key"]))
        out[".".join(k for _, k in stack)] = i
    return out


def dump_value(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def set_values(text: str, values: dict) -> str:
    """The manifest text with each dotted key's value replaced on its own line, its comment kept. A key the
    text does not have is refused: the template's keys are the only ones allowed."""
    lines = text.split("\n")
    where = key_lines(text)
    for path, value in values.items():
        if path not in where:
            raise ManifestError(f"the manifest has no key {path!r}")
        i = where[path]
        m = KEY_LINE.match(lines[i])
        old, comment = _split_value(m["rest"])
        if not old.strip() and comment == "" and any(p.startswith(path + ".") for p in where):
            raise ManifestError(f"{path!r} is a section; set its keys one by one")
        new = " " + dump_value(value)
        if comment:  # keep the comment's column when the value fits, else two spaces before it
            new += " " * max(2, len(old) - len(new))
        lines[i] = f"{m['indent']}{m['key']}:{new}{comment}"
    out = "\n".join(lines)
    load(out)  # the edit must leave a readable manifest
    return out


def get(data: dict, path: str):
    cur = data
    for part in path.split("."):
        cur = cur[part]
    return cur
