"""The four public sets of the general check: where each comes from, pinned, and which rows are used.

The rows themselves are not in the repository. Each set's file is fetched from the Hugging Face Hub at a
pinned revision, its sha256 is checked, and the rows named in subsets.json are read. subsets.json is
written once by build_subsets.py.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUBSETS = HERE / "subsets.json"

SOURCES = {
    "ifeval": {
        "repo": "google/IFEval", "revision": "966cd89545d6b6acfd7638bc708b98261ca58e84", "license": "apache-2.0",
        "files": {"data": "ifeval_input_data.jsonl"},
        "sha256": {"data": "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"},
    },
    "gsm8k": {
        "repo": "openai/gsm8k", "revision": "740312add88f781978c0658806c59bc2815b9866", "license": "mit",
        "files": {"data": "main/test-00000-of-00001.parquet"},
        "sha256": {"data": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"},
    },
    "mmlu_pro": {
        "repo": "TIGER-Lab/MMLU-Pro", "revision": "b189ec765aa7ed75c8acfea42df31fdae71f97be", "license": "mit",
        "files": {"data": "data/test-00000-of-00001.parquet"},
        "sha256": {"data": "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"},
    },
    "bfcl": {
        "repo": "gorilla-llm/Berkeley-Function-Calling-Leaderboard", "revision": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "license": "apache-2.0",
        "files": {"simple": "BFCL_v3_simple.json", "multiple": "BFCL_v3_multiple.json",
                  "simple_answers": "possible_answer/BFCL_v3_simple.json",
                  "multiple_answers": "possible_answer/BFCL_v3_multiple.json"},
        "sha256": {"simple": "fbc37b2ad252bf9af985582e0e07b456173fe627d957491472ea9cef5fb83158",
                   "multiple": "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
                   "simple_answers": "2911a2bc00df82c4f999ffa64fedb0164cb88e96212ffa5972087eb91fd496ee",
                   "multiple_answers": "244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047"},
    },
}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, local_dir: str | None = None) -> dict:
    """Paths of one set's files: from `local_dir/<repo file path>` when given, else downloaded from the Hub
    at the pinned revision (public, no token). Each file's sha256 must match the manifest."""
    src = SOURCES[name]
    out = {}
    for key, fname in src["files"].items():
        if local_dir:
            path = str(Path(local_dir) / fname)
        else:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(repo_id=src["repo"], filename=fname, repo_type="dataset", revision=src["revision"])
        want = src["sha256"][key]
        got = sha256(path)
        if got != want:
            raise SystemExit(f"{name}/{fname}: sha256 {got} does not match the pinned {want}")
        out[key] = path
    return out


def read_rows(path: str) -> list:
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq  # pyarrow comes with the `datasets` package

        return pq.read_table(path).to_pylist()
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_subsets() -> dict:
    return json.loads(SUBSETS.read_text(encoding="utf-8"))
