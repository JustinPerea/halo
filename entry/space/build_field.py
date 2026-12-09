"""Build the flow field the Space draws its tracers from, out of the base-to-tuned displacement vectors.

Standard library only. For each of the 3,600 base lines the vector to the tuned line of the same item and sample
slot is splatted along its segment onto a 32^3 grid and Gaussian-smoothed; the field is the smoothed vector sum over
the smoothed weight, so it is the local average displacement and holds nothing else.
Outputs: field.f32 (layout [z][y][x][component]), field_weight.f32 ([z][y][x], normalised to its maximum), field.json.
"""
from __future__ import annotations

import array
import hashlib
import json
import math
import os
import sys

GRID = (32, 32, 32)
SIGMA_CELLS = 2.0
SAMPLES_PER_SEGMENT = 8
KERNEL_TRUNCATE = 4.0
PAD_FRACTION = 0.05
WEIGHT_THRESHOLD = 1e-3  # a cell holds a vector only where its smoothed weight is above this fraction of the maximum
SPEED = 0.25  # base-to-tuned journeys per second: velocity is the field times this
LIFETIME_SECONDS = 8.0
PROBES = 5

SET_BASE, SET_TUNED = 1, 2


class FieldError(Exception):
    pass


def kernel(sigma: float) -> list:
    """1D Gaussian weights over radius int(4 sigma + 0.5), summing to 1 (scipy.ndimage.gaussian_filter's kernel)."""
    radius = int(KERNEL_TRUNCATE * sigma + 0.5)
    w = [math.exp(-0.5 * (x / sigma) ** 2) for x in range(-radius, radius + 1)]
    total = sum(w)
    return [v / total for v in w]


def smooth(values, shape, sigma: float) -> list:
    """Separable Gaussian of a flat [z][y][x] list, zeros beyond the grid (scipy mode='constant', cval=0)."""
    nz, ny, nx = shape
    w = kernel(sigma)
    r = len(w) // 2
    strides = ((ny * nx, nz), (nx, ny), (1, nx))  # z, y, x: (stride, length)
    cur = [float(v) for v in values]
    for stride, length in strides:
        out = [0.0] * len(cur)
        for base in range(len(cur)):
            coord = (base // stride) % length
            acc = 0.0
            lo = max(-r, -coord)
            hi = min(r, length - 1 - coord)
            for k in range(lo, hi + 1):
                acc += w[k + r] * cur[base + k * stride]
            out[base] = acc
        cur = out
    return cur


def read_f32(blob: bytes) -> array.array:
    a = array.array("f")
    a.frombytes(blob)
    if sys.byteorder == "big":
        a.byteswap()
    return a


def pack_f32(values) -> bytes:
    a = array.array("f", values)
    if sys.byteorder == "big":
        a.byteswap()
    return a.tobytes()


def bounds(positions) -> tuple:
    n = len(positions) // 3
    lo = [min(positions[3 * i + a] for i in range(n)) for a in range(3)]
    hi = [max(positions[3 * i + a] for i in range(n)) for a in range(3)]
    pad = PAD_FRACTION * max(h - l for l, h in zip(lo, hi))
    origin = [l - pad for l in lo]
    extent = [h + pad - o for h, o in zip(hi, origin)]
    return origin, extent


def cell_of(p, origin, extent):
    """Continuous grid coordinates of p: node i sits at origin + i * extent / (n - 1)."""
    return [(p[a] - origin[a]) / extent[a] * (GRID[2 - a] - 1) for a in range(3)]


def index(ix, iy, iz) -> int:
    return (iz * GRID[1] + iy) * GRID[2] + ix


def splat(w_grid, v_grid, g, d) -> None:
    nx, ny, nz = GRID[2], GRID[1], GRID[0]
    x0, y0, z0 = (min(int(math.floor(c)), n - 2) for c, n in zip(g, (nx, ny, nz)))
    fx, fy, fz = g[0] - x0, g[1] - y0, g[2] - z0
    for dz in (0, 1):
        wz = fz if dz else 1 - fz
        for dy in (0, 1):
            wy = fy if dy else 1 - fy
            for dx in (0, 1):
                wt = wz * wy * (fx if dx else 1 - fx)
                at = index(x0 + dx, y0 + dy, z0 + dz)
                w_grid[at] += wt
                for a in range(3):
                    v_grid[a][at] += wt * d[a]


def build_grids(base, tuned, origin, extent):
    cells = GRID[0] * GRID[1] * GRID[2]
    w_grid = [0.0] * cells
    v_grid = [[0.0] * cells for _ in range(3)]
    for i in range(len(base) // 3):
        b = base[3 * i:3 * i + 3]
        d = [tuned[3 * i + a] - b[a] for a in range(3)]
        for k in range(SAMPLES_PER_SEGMENT):
            t = k / (SAMPLES_PER_SEGMENT - 1)
            p = [b[a] + t * d[a] for a in range(3)]
            splat(w_grid, v_grid, cell_of(p, origin, extent), d)
    return w_grid, v_grid


def field_from(w_grid, v_grid):
    """(field flat [z][y][x][component], weight normalised to its maximum) after smoothing."""
    ws = smooth(w_grid, GRID, SIGMA_CELLS)
    vs = [smooth(v, GRID, SIGMA_CELLS) for v in v_grid]
    top = max(ws)
    field, weight = [], []
    for at in range(len(ws)):
        weight.append(ws[at] / top if top > 0 else 0.0)
        live = top > 0 and ws[at] > WEIGHT_THRESHOLD * top
        for a in range(3):
            field.append(vs[a][at] / ws[at] if live else 0.0)
    return field, weight


def sample(field, meta: dict, p):
    """Trilinear sample of a flat field list at world position p, zeros outside the grid."""
    g = cell_of(p, meta["origin"], meta["extent"])
    nz, ny, nx = meta["grid"]
    if any(c < 0 or c > n - 1 for c, n in zip(g, (nx, ny, nz))):
        return [0.0, 0.0, 0.0]
    x0, y0, z0 = (min(int(math.floor(c)), n - 2) for c, n in zip(g, (nx, ny, nz)))
    fx, fy, fz = g[0] - x0, g[1] - y0, g[2] - z0
    out = [0.0, 0.0, 0.0]
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                wt = (fz if dz else 1 - fz) * (fy if dy else 1 - fy) * (fx if dx else 1 - fx)
                at = index(x0 + dx, y0 + dy, z0 + dz) * 3
                for a in range(3):
                    out[a] += wt * field[at + a]
    return out


def sha256_hex(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def read_inputs(export_dir: str) -> tuple:
    with open(os.path.join(export_dir, "schema.json"), "rb") as f:
        schema = json.loads(f.read())
    with open(os.path.join(export_dir, "positions.f32"), "rb") as f:
        pos_blob = f.read()
    if sha256_hex(pos_blob) != schema["files"]["positions.f32"]["sha256"]:
        raise FieldError("positions.f32 does not match the sha256 in schema.json")
    return schema, pos_blob


def build_from(schema: dict, pos_blob: bytes, sets: bytes) -> dict:
    """The three field files as {name: bytes}, from an export's schema, positions bytes and attr_set bytes."""
    counts = schema["counts"]
    if counts["base"] != counts["tuned"]:
        raise FieldError(f"base has {counts['base']} lines and tuned {counts['tuned']}: no index pairing")
    if sha256_hex(pos_blob) != schema["files"]["positions.f32"]["sha256"]:
        raise FieldError("positions.f32 does not match the sha256 in schema.json")
    positions = read_f32(pos_blob)
    if len(positions) != 3 * schema["N"] or len(sets) != schema["N"]:
        raise FieldError("positions and attr_set do not match N in schema.json")
    start = counts["train"]
    n = counts["base"]
    if any(sets[start + i] != SET_BASE or sets[start + n + i] != SET_TUNED for i in range(n)):
        raise FieldError("attr_set does not hold the base lines then the tuned lines at the schema offsets")
    base = positions[3 * start:3 * (start + n)]
    tuned = positions[3 * (start + n):3 * (start + 2 * n)]
    origin, extent = bounds(positions)
    w_grid, v_grid = build_grids(base, tuned, origin, extent)
    field, weight = field_from(w_grid, v_grid)
    field_blob = pack_f32(field)
    stored = read_f32(field_blob)
    meta = {"grid": list(GRID), "origin": origin, "extent": extent}
    mags = [math.dist([tuned[3 * i + a] for a in range(3)], [base[3 * i + a] for a in range(3)]) for i in range(n)]
    probes = []
    for i in (n * k // PROBES for k in range(PROBES)):
        p = [(base[3 * i + a] + tuned[3 * i + a]) / 2 for a in range(3)]
        probes.append({"pos": p, "expected": sample(stored, meta, p)})
    meta.update({
        "sigma_cells": SIGMA_CELLS, "samples_per_segment": SAMPLES_PER_SEGMENT, "n_vectors": n,
        "positions_sha256": schema["files"]["positions.f32"]["sha256"],
        "mean_magnitude": sum(mags) / n, "weight_threshold": WEIGHT_THRESHOLD,
        "speed": SPEED, "lifetime_seconds": LIFETIME_SECONDS, "probes": probes,
    })
    return {"field.f32": field_blob, "field_weight.f32": pack_f32(weight),
            "field.json": (json.dumps(meta, indent=1) + "\n").encode()}


def build(export_dir: str, out_dir: str | None = None) -> dict:
    """Read an export folder, return the field files, and write them into out_dir when one is given."""
    schema, pos_blob = read_inputs(export_dir)
    with open(os.path.join(export_dir, "attr_set.u8"), "rb") as f:
        files = build_from(schema, pos_blob, f.read())
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        for name, blob in files.items():
            with open(os.path.join(out_dir, name), "wb") as f:
                f.write(blob)
    return files


if __name__ == "__main__":
    out = build(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print({k: len(v) for k, v in out.items()})
