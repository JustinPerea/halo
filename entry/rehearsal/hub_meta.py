"""Write the Hub's file metadata for one repository at one revision, for launch.py's substitution checks.

    with-key halo/hf -- python entry/rehearsal/hub_meta.py --repo ORG/NAME --revision SHA --out FILE

Per file: its git blob id, its size and, for an LFS file, the sha256 the Hub records.
"""
from __future__ import annotations

import argparse
import json
import os

from huggingface_hub import HfApi


def file_metadata(repo: str, revision: str) -> dict:
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    files = {s.rfilename: {"blob_id": s.blob_id, "size": s.size, "lfs_sha256": s.lfs.sha256 if s.lfs else None}
             for s in info.siblings}
    return {"repo": repo, "revision": info.sha, "files": files}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    meta = file_metadata(args.repo, args.revision)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"{args.repo}@{meta['revision'][:8]}: {len(meta['files'])} files, {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
