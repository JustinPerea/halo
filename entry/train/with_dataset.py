"""Write a copy of a Halo config with its dataset set to one path or Hub id (the command line cannot set it).

  python with_dataset.py CONFIG.yaml DATASET OUT.yaml

DATASET is a local file or folder (written as an absolute path, since a bare org/name is read as a Hub id) or
a Hub id with an optional @split. The copy's sha256 is printed so a run's log names the exact config.
"""
from __future__ import annotations

import hashlib
import os
import sys

import yaml


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    src, dataset, out = argv
    with open(src, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if os.path.exists(dataset):
        dataset = os.path.abspath(dataset)
    cfg["dataset"] = [dataset]
    text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"config {out} sha256 {hashlib.sha256(text.encode()).hexdigest()} dataset {dataset}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
