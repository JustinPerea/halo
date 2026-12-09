"""Publish the final adapter and the model card to the entry's private Hub model repo.

  publish_adapter.py adapter [--repo ID] --checkpoint DIR [--record PATH]
  publish_adapter.py card [--repo ID] --card FILE [--allow-pending SECTION ...] [--record PATH]

The repo is created private and stays private: every step reads it back and stops unless it is private.
The token comes from the environment (the key wrapper); nothing here prints or changes visibility.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import yaml
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import RepositoryNotFoundError

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = os.path.dirname(HERE)
LICENSE_PATH = os.path.join(os.path.dirname(ENTRY), "APACHE-2.0.txt")
CONFIG_PATH = os.path.join(ENTRY, "train", "sft_feeling_lines_lora_ministral3.yaml")
SETTINGS_PATH = os.path.join(HERE, "card_settings.json")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
EMPTY_REPO = {".gitattributes"}


class PublishError(Exception):
    pass


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def base_model() -> str:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)["model_name_or_path"]


def check_checkpoint(checkpoint: str) -> str:
    """The absolute folder, after checking it is the trainer's final step of the base model's adapter."""
    folder = os.path.abspath(checkpoint)
    state = read_json(os.path.join(folder, "trainer_state.json"))
    steps = state["max_steps"]
    if os.path.basename(folder) != f"checkpoint-{steps}" or state["global_step"] != steps:
        raise PublishError(f"{folder} is not the final checkpoint: the trainer ran {steps} steps "
                           f"(this folder is at step {state['global_step']})")
    cfg = read_json(os.path.join(folder, "adapter_config.json"))
    if cfg.get("base_model_name_or_path") != base_model():
        raise PublishError(f"{folder}/adapter_config.json names {cfg.get('base_model_name_or_path')}, "
                           f"not {base_model()}")
    return folder


def read_back(api, repo: str):
    info = api.model_info(repo)
    if info.private is not True:
        raise PublishError(f"{repo} is not private; nothing more is written to it")
    return info


def file_names(info) -> list:
    return sorted(s.rfilename for s in info.siblings)


def claim_repo(api, repo: str) -> None:
    """Create the repo private, or take one an earlier attempt left private and empty."""
    try:
        info = api.model_info(repo)
    except RepositoryNotFoundError:
        api.create_repo(repo, repo_type="model", private=True, exist_ok=False)
        return
    if info.private is not True:
        raise PublishError(f"{repo} exists and is not private")
    extra = set(file_names(info)) - EMPTY_REPO
    if extra:
        raise PublishError(f"{repo} exists and already holds {sorted(extra)}")


def write_record(path: str | None, update: dict, replace: bool) -> None:
    if not path:
        return
    rec = {} if replace or not os.path.exists(path) else read_json(path)
    rec.update(update)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
        f.write("\n")


def publish_adapter(repo: str, checkpoint: str, api: HfApi | None = None) -> dict:
    """Create the private repo and commit the adapter files and the Apache 2.0 LICENSE in one commit."""
    api = api or HfApi()
    folder = check_checkpoint(checkpoint)
    claim_repo(api, repo)
    ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=os.path.join(folder, n)) for n in ADAPTER_FILES]
    ops.append(CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj=LICENSE_PATH))
    commit = api.create_commit(repo, ops, repo_type="model",
                               commit_message=f"Add the final adapter ({os.path.basename(folder)}) and the licence")
    info = read_back(api, repo)
    files = file_names(info)
    wanted = {".gitattributes", "LICENSE", *ADAPTER_FILES}
    if not wanted <= set(files) or set(files) - wanted - {"README.md"}:
        raise PublishError(f"{repo} holds {files}, expected {sorted(wanted)}")
    return {"repo": repo, "commit": commit.oid, "private": info.private, "files": files, "checkpoint": folder}


def pending_sections(text: str) -> list:
    """The '## ' headings (or 'top') whose section holds the word PENDING."""
    found, heading = [], "top"
    for line in text.splitlines():
        m = re.match(r"#{1,6}\s+(.*\S)", line)
        if m:
            heading = m.group(1)
        if "PENDING" in line and heading not in found:
            found.append(heading)
    return found


def publish_card(repo: str, card: str, allow_pending=(), api: HfApi | None = None) -> dict:
    """Upload the card as README.md to an existing private repo; PENDING sections must be allowed by name."""
    api = api or HfApi()
    with open(card, encoding="utf-8") as f:
        text = f.read()
    open_sections = [s for s in pending_sections(text) if s not in set(allow_pending)]
    if open_sections:
        raise PublishError(f"the card still has PENDING in: {', '.join(open_sections)}")
    try:
        read_back(api, repo)
    except RepositoryNotFoundError as e:
        raise PublishError(f"{repo} does not exist; publish the adapter first") from e
    done = api.upload_file(path_or_fileobj=text.encode("utf-8"), path_in_repo="README.md", repo_id=repo,
                           repo_type="model", commit_message="Add the model card")
    info = read_back(api, repo)
    return {"repo": repo, "card_commit": done.oid, "private": info.private, "files": file_names(info)}


def main(argv=None, api: HfApi | None = None) -> int:
    default_repo = read_json(SETTINGS_PATH)["model_repo"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("adapter")
    a.add_argument("--repo", default=default_repo)
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--record")
    c = sub.add_parser("card")
    c.add_argument("--repo", default=default_repo)
    c.add_argument("--card", required=True)
    c.add_argument("--allow-pending", nargs="*", default=[])
    c.add_argument("--record")
    args = ap.parse_args(argv)
    try:
        if args.mode == "adapter":
            out = publish_adapter(args.repo, args.checkpoint, api)
            write_record(args.record, out, replace=True)
        else:
            out = publish_card(args.repo, args.card, args.allow_pending, api)
            write_record(args.record, out, replace=False)
    except PublishError as e:
        print(f"publish_adapter: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
