"""viz/projection.py: fit rows, version refusal and determinism. The UMAP tests run in venv-viz only."""
import importlib.util
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from viz import projection  # noqa: E402

HAS_UMAP = importlib.util.find_spec("umap") is not None
SMALL = {"n_components": 3, "n_neighbors": 8, "min_dist": 0.1, "metric": "cosine", "random_state": 42, "n_jobs": 1}


class Rows(unittest.TestCase):
    def test_fit_rows_are_train_base_tuned_and_checkpoints_transform(self):
        sets = ["train", "base", "tuned", "checkpoint", "train", "checkpoint"]
        self.assertEqual(projection.split_rows(sets), ([0, 1, 2, 4], [3, 5]))

    def test_unknown_set_raises(self):
        with self.assertRaises(ValueError):
            projection.split_rows(["train", "dev"])

    def test_existing_version_folder_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "projection-v1")
            projection.claim_version_folder(out)
            with self.assertRaises(FileExistsError):
                projection.claim_version_folder(out)


@unittest.skipUnless(HAS_UMAP, "umap not installed (run in venv-viz)")
class Fit(unittest.TestCase):
    def setUp(self):
        import numpy as np
        rng = np.random.default_rng(0)
        centers = rng.normal(size=(4, 16))
        x = np.concatenate([c + 0.1 * rng.normal(size=(40, 16)) for c in centers]).astype("<f4")
        self.x = x / np.linalg.norm(x, axis=1, keepdims=True)

    def test_same_params_same_coordinates(self):
        import numpy as np
        rows = list(range(0, 160, 2))
        _, a = projection.fit_projection(self.x, rows, SMALL)
        _, b = projection.fit_projection(self.x, rows, SMALL)
        self.assertTrue(np.array_equal(a, b))

    def test_assembled_coordinates_are_finite_and_in_manifest_order(self):
        import numpy as np
        fit_rows, tr_rows = list(range(0, 160, 2)), list(range(1, 160, 2))[:20]
        model, fit_xyz = projection.fit_projection(self.x, fit_rows, SMALL)
        tr_xyz = projection.apply_projection(model, self.x, tr_rows)
        sub = sorted(fit_rows + tr_rows)
        pos = {r: i for i, r in enumerate(sub)}
        got = projection.assemble(len(sub), [pos[r] for r in fit_rows], fit_xyz, [pos[r] for r in tr_rows], tr_xyz)
        self.assertEqual(got.shape, (len(sub), 3))
        self.assertTrue(np.isfinite(got).all())
        self.assertTrue(np.array_equal(got[pos[fit_rows[3]]], fit_xyz[3].astype("<f4")))


if __name__ == "__main__":
    unittest.main()
