"""The curve (eval/curve.py), the eval subset (viz/evalsub.py) and run_general.ifeval_items: pure parts."""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ENTRY = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ENTRY)
sys.path.insert(0, os.path.join(ENTRY, "general_check"))

from eval import curve, run_eval, vllm_io  # noqa: E402
from viz import evalsub  # noqa: E402

import run_general  # noqa: E402
import sets  # noqa: E402

FEELINGS = ("sadness", "pride", "stress", "irritation", "guilt", "happiness", "shame")
WORDS = ("mild", "moderate", "strong")


def fake_pairs(per_ns=300):
    pairs, items = {}, []
    for ns in run_eval.NAMESPACES:
        for i in range(per_ns):
            pid, high = f"{ns}-{1000 + i}", WORDS[i % 3]
            pairs[pid] = {"namespace": ns, "seed": 1000 + i, "feeling": FEELINGS[(i * 5 + i // 7) % 7],
                          "low_word": "slight", "high_word": high}
            for side in ("low", "high"):
                items.append({"item_id": f"{pid}-{side}", "pair_id": pid, "pair_side": side,
                              "pair_feeling": pairs[pid]["feeling"]})
    return pairs, items


class EvalSubTest(unittest.TestCase):
    def test_selection(self):
        pairs, items = fake_pairs()
        spec = evalsub.build_evalsub(pairs, items)
        self.assertEqual(len(spec["pairs"]), 150)
        self.assertEqual(sum(p.startswith("eval-") for p in spec["pairs"]), 75)
        self.assertEqual(sum(p.startswith("fresh-") for p in spec["pairs"]), 75)
        self.assertEqual(len(spec["items"]), 300)
        for pid in spec["pairs"]:
            self.assertIn(f"{pid}-low", spec["items"])
            self.assertIn(f"{pid}-high", spec["items"])

    def test_deterministic_and_seeded(self):
        pairs, items = fake_pairs()
        self.assertEqual(evalsub.build_evalsub(pairs, items), evalsub.build_evalsub(pairs, items))
        self.assertNotEqual(evalsub.build_evalsub(pairs, items)["pairs"],
                            evalsub.build_evalsub(pairs, items, seed=1)["pairs"])

    def test_strata_are_represented_in_proportion(self):
        pairs, items = fake_pairs()
        chosen = evalsub.build_evalsub(pairs, items)["pairs"]
        for ns in run_eval.NAMESPACES:
            for key in {(v["feeling"], v["high_word"]) for v in pairs.values()}:
                size = sum(1 for v in pairs.values() if v["namespace"] == ns and (v["feeling"], v["high_word"]) == key)
                got = sum(1 for p in chosen
                          if p.startswith(ns) and (pairs[p]["feeling"], pairs[p]["high_word"]) == key)
                self.assertLessEqual(abs(got - size * 75 / 300), 1, (ns, key))

    def test_filter_keeps_source_order(self):
        pairs, items = fake_pairs()
        spec = evalsub.build_evalsub(pairs, items)
        sub_items, sub_pairs = evalsub.filter_subset(spec, items, pairs)
        self.assertEqual(sorted(it["item_id"] for it in sub_items), spec["items"])
        self.assertEqual(sorted(sub_pairs), spec["pairs"])
        order = [it["item_id"] for it in items]
        self.assertEqual([it["item_id"] for it in sub_items], [i for i in order if i in set(spec["items"])])

    def test_committed_file_is_the_selection_shape(self):
        with open(os.path.join(ENTRY, "viz", "evalsub.json")) as f:
            spec = json.load(f)
        self.assertEqual((len(spec["pairs"]), len(spec["items"])), (150, 300))
        self.assertEqual(spec["seed"], evalsub.SEED)


class IfevalItemsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        keys = sets.load_subsets()["ifeval"] + curve.ifeval_keys(run_eval.read_json(curve.RULE_PATH))
        self.path = os.path.join(self.tmp.name, "ifeval.jsonl")
        with open(self.path, "w") as f:
            for k in keys:
                row = {"key": k, "prompt": f"p{k}", "instruction_id_list": ["x:y"], "kwargs": [{}]}
                f.write(json.dumps(row) + "\n")
        patcher = mock.patch.object(sets, "fetch", return_value={"data": self.path})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_one_item_per_key_in_key_order(self):
        items = run_general.ifeval_items([30, 13, 16])
        self.assertEqual([it["id"] for it in items], ["ifeval/30", "ifeval/13", "ifeval/16"])
        self.assertEqual(items[0]["messages"], [{"role": "user", "content": "p30"}])

    def test_load_items_is_unchanged_for_the_subset_keys(self):
        keys = sets.load_subsets()["ifeval"]
        self.assertEqual(run_general.load_items(["ifeval"])["ifeval"], run_general.ifeval_items(keys))

    def test_rule_ids_are_disjoint_from_the_reported_subset(self):
        rule = run_eval.read_json(curve.RULE_PATH)
        self.assertEqual(len(curve.ifeval_keys(rule)), 120)
        self.assertFalse(set(curve.ifeval_keys(rule)) & set(sets.load_subsets()["ifeval"]))
        self.assertEqual(curve.ifeval_keys(rule, 10), curve.ifeval_keys(rule)[:10])

    def test_record_scores_and_refuses_other_ids(self):
        items = run_general.ifeval_items([13, 16])
        with mock.patch.object(run_general, "score", side_effect=lambda name, it, r: int(r["text"] == "ok")):
            replies = [{"id": "ifeval/13", "text": "ok"}, {"id": "ifeval/16", "text": "no"}]
            rec = curve.ifeval_record("ck8", items, replies)
            self.assertEqual((rec["n"], rec["passed"], rec["pass_rate"]), (2, 1, 0.5))
            self.assertEqual(rec["results"], {"ifeval/13": 1, "ifeval/16": 0})
            with self.assertRaises(ValueError):
                curve.ifeval_record("ck8", items, [{"id": "ifeval/13", "text": "ok"},
                                                   {"id": "ifeval/99", "text": "ok"}])


class ServerFlagsTest(unittest.TestCase):
    def test_adapter_flags(self):
        labels = [{"label": "base", "adapter_path": ""}, {"label": "ck8", "adapter_path": "/v/a8"},
                  {"label": "ck116", "adapter_path": "/v/a116"}]
        self.assertEqual(curve.adapter_flags(labels), ["--enable-lora", "--lora-modules", "ck8=/v/a8", "ck116=/v/a116",
                                                       "--max-lora-rank", "64"])
        self.assertNotIn("--max-loras", curve.adapter_flags(labels))
        self.assertEqual(curve.adapter_flags(labels[:1]), [])

    def test_flags_follow_the_route_tokens(self):
        route = ["--config-format", "hf", "--load-format", "hf", "--tokenizer-mode", "hf"]
        labels = [{"label": "ck8", "adapter_path": "/v/a8"}]
        cmd = vllm_io.serve_command("m", 1, extra=route + curve.adapter_flags(labels))
        self.assertEqual(cmd[-len(route) - 5:-5], route)
        self.assertEqual(cmd[-5], "--enable-lora")


class SettingsTest(unittest.TestCase):
    def test_one_sample_copy_differs_only_in_samples(self):
        settings = run_eval.read_json(run_eval.SETTINGS_PATH)
        one = curve.one_sample_settings(settings)
        self.assertEqual(one["generation"]["samples_per_item"], 1)
        self.assertEqual(settings["generation"]["samples_per_item"], 3)
        a, b = json.loads(json.dumps(settings)), json.loads(json.dumps(one))
        a["generation"].pop("samples_per_item"), b["generation"].pop("samples_per_item")
        self.assertEqual(a, b)
        self.assertNotEqual(run_eval.settings_sha(settings), run_eval.settings_sha(one))


class ResumeTest(unittest.TestCase):
    def test_complete_lines_are_not_asked_again(self):
        items = [{"item_id": "a", "messages": []}, {"item_id": "b", "messages": []}]
        gen = {"samples_per_item": 2, "seed": 0, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 60}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lines.jsonl")
            self.assertFalse(curve.lines_complete(path, items, gen))
            run_eval.append_jsonl(path, [{"item_id": i, "sample": s} for i in "ab" for s in (0,)])
            self.assertFalse(curve.lines_complete(path, items, gen))
            run_eval.append_jsonl(path, [{"item_id": i, "sample": 1} for i in "ab"])
            self.assertTrue(curve.lines_complete(path, items, gen))
            with mock.patch.object(vllm_io, "chat", side_effect=AssertionError("asked again")):
                c = run_eval.write_lines("http://x/v1", "m", items, gen, path, 4, {})
            self.assertEqual(c, {"asked": 0, "already": 4})


class ScoreRecordTest(unittest.TestCase):
    def test_shape_matches_run_evals_and_hashes_the_filtered_pairs(self):
        settings = run_eval.read_json(run_eval.SETTINGS_PATH)
        pairs = {"eval-1": {"namespace": "eval", "seed": 1, "feeling": "pride", "low_word": "slight",
                            "high_word": "strong"}}
        items = [{"item_id": "eval-1-low", "pair_id": "eval-1", "pair_side": "low"},
                 {"item_id": "eval-1-high", "pair_id": "eval-1", "pair_side": "high"}]
        grid = [{"item_id": "eval-1-low", "sample": 0, "expected": 1.0, "mass": 1.0},
                {"item_id": "eval-1-high", "sample": 0, "expected": 3.0, "mass": 1.0}]
        who = {"model": "m", "revision": "r", "adapter_path": "/v/a8"}
        rec = curve.score_record("ck8", who, items, pairs, grid, settings)
        self.assertIn("score", rec["summary"]["all"])
        self.assertEqual(rec["summary"]["all"]["pairs"], 1)
        self.assertEqual(rec["lora"], "/v/a8")
        for key in ("label", "settings", "pairs_sha256", "pair_scores", "outcomes"):
            self.assertIn(key, rec)
        self.assertEqual(rec["pairs_sha256"], hashlib.sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest())

    def test_one_sided_pair_is_refused(self):
        settings = run_eval.read_json(run_eval.SETTINGS_PATH)
        pairs = {"eval-1": {"namespace": "eval", "seed": 1, "feeling": "pride", "low_word": "a", "high_word": "b"}}
        items = [{"item_id": "eval-1-low", "pair_id": "eval-1", "pair_side": "low"},
                 {"item_id": "eval-1-high", "pair_id": "eval-1", "pair_side": "high"}]
        grid = [{"item_id": "eval-1-low", "sample": 0, "expected": 1.0, "mass": 1.0}]
        with self.assertRaises(ValueError):
            who = {"model": "m", "revision": "r", "adapter_path": ""}
            curve.score_record("ck8", who, items, pairs, grid, settings)


if __name__ == "__main__":
    unittest.main()
