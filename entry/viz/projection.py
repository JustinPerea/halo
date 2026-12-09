"""The one 3D projection of the painting: fit once on the training rows and the seed-0 base and tuned lines, then
applied with transform to the checkpoint lines.

  python viz/projection.py --points points.jsonl --vectors vectors.f32 --out projection-v1

A version folder is written once; an existing --out is refused, and a new fit is a new version. coords.f32 (N x 3
little-endian float32, manifest order) is the source of truth; model.pkl is read back on this machine only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time

DIM = 768
FIT_SETS = ("train", "base", "tuned")
TRANSFORM_SETS = ("checkpoint",)
PARAMS = {"n_components": 3, "n_neighbors": 30, "min_dist": 0.1, "metric": "cosine", "random_state": 42,
          "n_jobs": 1}


def split_rows(sets: list) -> tuple:
    """(fit rows, transform rows) of a manifest's per-point set names; a set in neither list raises."""
    fit, transform = [], []
    for i, s in enumerate(sets):
        if s in FIT_SETS:
            fit.append(i)
        elif s in TRANSFORM_SETS:
            transform.append(i)
        else:
            raise ValueError(f"point {i}: unknown set {s!r}")
    return fit, transform


def claim_version_folder(out: str) -> None:
    """Create the version folder; raises when it exists, so a version is never fit twice."""
    try:
        os.makedirs(out, exist_ok=False)
    except FileExistsError:
        raise FileExistsError(f"{out} exists: a projection version is fit once; a refit is a new version") from None


def fit_projection(vectors, fit_rows: list, params: dict):
    """(model, coordinates of the fit rows) from umap.UMAP(**params) fit on vectors[fit_rows]."""
    import umap  # noqa: PLC0415 - optional heavy dependency, absent from the host test venv
    model = umap.UMAP(**params)
    return model, model.fit_transform(vectors[fit_rows])


def apply_projection(model, vectors, rows: list):
    """Coordinates of vectors[rows] from the fitted model's transform."""
    return model.transform(vectors[rows])


def assemble(n: int, fit_rows: list, fit_xyz, transform_rows: list, transform_xyz):
    """The N x 3 float32 array in manifest order."""
    import numpy as np  # noqa: PLC0415
    out = np.full((n, 3), np.nan, dtype="<f4")
    out[fit_rows] = fit_xyz
    out[transform_rows] = transform_xyz
    if not np.isfinite(out).all():
        raise ValueError("a point has no finite coordinate")
    return out


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(argv=None) -> None:
    import numpy as np  # noqa: PLC0415
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", required=True)
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    claim_version_folder(args.out)
    with open(args.points, encoding="utf-8") as f:
        sets = [json.loads(line)["set"] for line in f if line.strip()]
    vectors = np.fromfile(args.vectors, dtype="<f4").reshape(-1, DIM)
    if len(vectors) != len(sets):
        raise ValueError(f"{len(vectors)} vectors for {len(sets)} points")
    meta_in = json.load(open(os.path.join(os.path.dirname(os.path.abspath(args.vectors)), "vectors.json"),
                             encoding="utf-8"))
    fit_rows, transform_rows = split_rows(sets)
    fit_matrix = np.ascontiguousarray(vectors[fit_rows])
    started = time.time()
    model, fit_xyz = fit_projection(vectors, fit_rows, PARAMS)
    fit_s = time.time() - started
    started = time.time()
    transform_xyz = apply_projection(model, vectors, transform_rows)
    transform_s = time.time() - started
    coords = assemble(len(sets), fit_rows, fit_xyz, transform_rows, transform_xyz)
    coords_bytes = coords.astype("<f4").tobytes()
    model_bytes = pickle.dumps(model)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
    for name, data in (("coords.f32", coords_bytes), ("model.pkl", model_bytes), ("pip-freeze.txt", freeze.encode())):
        with open(os.path.join(args.out, name), "wb") as f:
            f.write(data)
    with open(os.path.join(args.out, "params.json"), "w", encoding="utf-8") as f:
        json.dump(PARAMS, f, indent=1, sort_keys=True)
        f.write("\n")
    meta = {"version": os.path.basename(os.path.abspath(args.out)).split("-")[-1],
            "counts": {"fit": len(fit_rows), "transform": len(transform_rows)}, "umap": PARAMS,
            "sha256": {"fit_matrix": _sha(fit_matrix.tobytes()), "model": _sha(model_bytes),
                       "coords": _sha(coords_bytes)},
            "texts_sha256": meta_in["texts_sha256"], "seconds": {"fit": round(fit_s, 1),
                                                                "transform": round(transform_s, 1)}}
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
