"""space/build_field.py: the flow field built from base-to-tuned displacement vectors, on synthetic exports."""
import hashlib
import json
import os
import random
import sys
import tempfile
import unittest

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENTRY, "space"))
import build_field as bf  # noqa: E402


def synthetic(vectors, train=2, seed=3):
    """(schema, positions bytes, attr_set bytes): train rows, then each vector's base and tuned lines."""
    rng = random.Random(seed)
    n = len(vectors)
    pos = [rng.uniform(1, 9) for _ in range(3 * train)]
    bases = [[rng.uniform(2, 8) for _ in range(3)] for _ in range(n)]
    pos += [c for b in bases for c in b]
    pos += [b[a] + v[a] for b, v in zip(bases, vectors) for a in range(3)]
    blob = bf.pack_f32(pos)
    sets = bytes([0] * train + [1] * n + [2] * n)
    schema = {"N": train + 2 * n, "counts": {"train": train, "base": n, "tuned": n},
              "files": {"positions.f32": {"sha256": hashlib.sha256(blob).hexdigest()}}}
    return schema, blob, sets


def decode(files):
    meta = json.loads(files["field.json"])
    return bf.read_f32(files["field.f32"]), bf.read_f32(files["field_weight.f32"]), meta


class FieldTests(unittest.TestCase):
    def test_a_constant_displacement_gives_that_displacement_wherever_there_is_weight(self):
        d = [0.5, -0.25, 0.125]
        field, weight, meta = decode(bf.build_from(*synthetic([d] * 60)))
        live = [i for i, w in enumerate(weight) if w > meta["weight_threshold"]]
        self.assertGreater(len(live), 100)
        for i in live:
            for a in range(3):
                self.assertAlmostEqual(field[3 * i + a], d[a], delta=1e-6)

    def test_zero_vectors_give_a_field_of_zeros(self):
        field, _, _ = decode(bf.build_from(*synthetic([[0.0, 0.0, 0.0]] * 40)))
        self.assertEqual(max(abs(v) for v in field), 0.0)

    def test_a_lone_splat_smooths_to_the_separable_kernel_product(self):
        grid = [0.0] * (32 ** 3)
        grid[bf.index(16, 15, 17)] = 1.0
        out = bf.smooth(grid, bf.GRID, bf.SIGMA_CELLS)
        k = bf.kernel(bf.SIGMA_CELLS)
        r = len(k) // 2
        for dz, dy, dx in ((0, 0, 0), (1, -2, 3), (-4, 0, 5), (r, 0, 0), (0, -r, 1)):
            want = k[dz + r] * k[dy + r] * k[dx + r]
            self.assertAlmostEqual(out[bf.index(16 + dx, 15 + dy, 17 + dz)], want, delta=1e-6)
        self.assertEqual(out[bf.index(16 + r + 1, 15, 17)], 0.0)
        self.assertAlmostEqual(sum(out), 1.0, delta=1e-9)

    def test_one_vector_splats_weight_only_along_its_segment(self):
        origin, extent = [0.0, 0.0, 0.0], [31.0, 31.0, 31.0]
        base, d = [4.0, 5.0, 6.0], [10.0, 0.0, 3.0]
        tuned = [b + x for b, x in zip(base, d)]
        w_grid, v_grid = bf.build_grids(base, tuned, origin, extent)
        cells = [i for i, w in enumerate(w_grid) if w > 0]
        self.assertGreater(len(cells), 8)
        for at in cells:
            z, rest = divmod(at, 32 * 32)
            y, x = divmod(rest, 32)
            self.assertTrue(4 - 1 <= x <= 14 + 1 and 5 - 1 <= y <= 5 + 1 and 6 - 1 <= z <= 9 + 1, (x, y, z))
        self.assertAlmostEqual(sum(w_grid), bf.SAMPLES_PER_SEGMENT, delta=1e-9)
        self.assertAlmostEqual(sum(v_grid[0]), bf.SAMPLES_PER_SEGMENT * d[0], delta=1e-9)

    def test_the_probes_reproduce_through_the_modules_own_sampler(self):
        rng = random.Random(9)
        vectors = [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(80)]
        field, _, meta = decode(bf.build_from(*synthetic(vectors)))
        self.assertEqual(len(meta["probes"]), 5)
        for probe in meta["probes"]:
            got = bf.sample(field, meta, probe["pos"])
            for a in range(3):
                self.assertAlmostEqual(got[a], probe["expected"][a], delta=1e-9)

    def test_field_json_records_its_parameters(self):
        schema, blob, sets = synthetic([[1.0, 0.0, 0.0]] * 30)
        _, _, meta = decode(bf.build_from(schema, blob, sets))
        self.assertEqual(meta["grid"], [32, 32, 32])
        self.assertEqual(meta["sigma_cells"], 2)
        self.assertEqual(meta["samples_per_segment"], 8)
        self.assertEqual(meta["n_vectors"], 30)
        self.assertEqual(meta["positions_sha256"], schema["files"]["positions.f32"]["sha256"])
        self.assertAlmostEqual(meta["mean_magnitude"], 1.0, delta=1e-6)
        for key in ("origin", "extent", "weight_threshold", "speed", "lifetime_seconds"):
            self.assertIn(key, meta)
        positions = bf.read_f32(blob)
        for a in range(3):
            self.assertLess(meta["origin"][a], min(positions[a::3]))
            self.assertGreater(meta["origin"][a] + meta["extent"][a], max(positions[a::3]))

    def test_the_file_sizes_follow_the_grid(self):
        files = bf.build_from(*synthetic([[0.2, 0.1, 0.0]] * 20))
        self.assertEqual(len(files["field.f32"]), 32 ** 3 * 3 * 4)
        self.assertEqual(len(files["field_weight.f32"]), 32 ** 3 * 4)

    def test_the_weight_is_normalised_to_its_maximum(self):
        _, weight, _ = decode(bf.build_from(*synthetic([[0.3, 0.0, 0.1]] * 25)))
        self.assertAlmostEqual(max(weight), 1.0, delta=1e-6)

    def test_unequal_base_and_tuned_counts_are_refused(self):
        schema, blob, sets = synthetic([[0.1, 0.0, 0.0]] * 10)
        schema["counts"]["tuned"] = 9
        with self.assertRaisesRegex(bf.FieldError, "no index pairing"):
            bf.build_from(schema, blob, sets)

    def test_positions_that_differ_from_the_schema_sha_are_refused(self):
        schema, blob, sets = synthetic([[0.1, 0.0, 0.0]] * 10)
        schema["files"]["positions.f32"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(bf.FieldError, "sha256"):
            bf.build_from(schema, blob, sets)

    def test_a_set_column_out_of_order_is_refused(self):
        schema, blob, sets = synthetic([[0.1, 0.0, 0.0]] * 10)
        swapped = bytes(sets[:2]) + bytes([2]) + sets[3:]
        with self.assertRaisesRegex(bf.FieldError, "attr_set"):
            bf.build_from(schema, blob, swapped)

    def test_build_writes_the_three_files_from_an_export_folder(self):
        schema, blob, sets = synthetic([[0.4, 0.2, 0.0]] * 20)
        with tempfile.TemporaryDirectory() as t:
            export, out = os.path.join(t, "export"), os.path.join(t, "out")
            os.makedirs(export)
            with open(os.path.join(export, "schema.json"), "w") as f:
                json.dump(schema, f)
            with open(os.path.join(export, "positions.f32"), "wb") as f:
                f.write(blob)
            with open(os.path.join(export, "attr_set.u8"), "wb") as f:
                f.write(sets)
            files = bf.build(export, out)
            self.assertEqual(sorted(os.listdir(out)), ["field.f32", "field.json", "field_weight.f32"])
            with open(os.path.join(out, "field.f32"), "rb") as f:
                self.assertEqual(f.read(), files["field.f32"])
            with open(os.path.join(export, "positions.f32"), "ab") as f:
                f.write(b"x")
            with self.assertRaisesRegex(bf.FieldError, "sha256"):
                bf.build(export)


if __name__ == "__main__":
    unittest.main()
