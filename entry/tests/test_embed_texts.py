"""viz/embed_texts.py: the pooling gate and the length ordering (the model itself runs on the GPU only)."""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from viz import embed_texts  # noqa: E402

MODULES = [{"type": "sentence_transformers.models.Transformer"}, {"type": "sentence_transformers.models.Pooling"},
           {"type": "sentence_transformers.models.Normalize"}]
CLS = {"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False}


class Gate(unittest.TestCase):
    def test_cls_with_normalize_passes(self):
        self.assertEqual(embed_texts.require_cls_normalized(MODULES, CLS), "cls")

    def test_mean_pooling_refused(self):
        with self.assertRaises(ValueError):
            embed_texts.require_cls_normalized(MODULES, {"pooling_mode_cls_token": False,
                                                         "pooling_mode_mean_tokens": True})

    def test_no_normalize_refused(self):
        with self.assertRaises(ValueError):
            embed_texts.require_cls_normalized(MODULES[:2], CLS)

    def test_pinned_revision(self):
        self.assertEqual(embed_texts.REVISION, "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a")

    def test_length_order_is_stable_and_complete(self):
        texts = ["ccc", "a", "bb", "dd", ""]
        order = embed_texts.length_order(texts)
        self.assertEqual(order, [4, 1, 2, 3, 0])


if __name__ == "__main__":
    unittest.main()
