"""A rescore: the saved items, lines and pairs of a scored run judged again under other settings, with no
generation, through the eval command's own judge and score steps (modal_app.rescore_remote runs exactly this)."""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixture_bank import make_bank  # noqa: E402
from test_eval_cmd import FakeTokenizer, FakeVLLM, PROMPT, VALUES, settings  # noqa: E402

from eval import run_eval, strength, vllm_io  # noqa: E402
from feeling_notes.bank import validate  # noqa: E402

COPIED = ("items.jsonl", "lines.jsonl", "pairs.json")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


class RescoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.bank_path = os.path.join(cls.tmp.name, "heldout.json")
        with open(cls.bank_path, "w") as f:
            json.dump(make_bank("south", "heldout"), f)
        cls.old_settings = settings()
        cls.new_settings = settings()
        cls.new_settings["judge"]["revision"] = "f" * 40
        cls.old_path, cls.new_path = (os.path.join(cls.tmp.name, n) for n in ("old.json", "new.json"))
        run_eval.write_json(cls.old_path, cls.old_settings)
        run_eval.write_json(cls.new_path, cls.new_settings)
        items, pairs = run_eval.make_items(validate(make_bank("south", "heldout"), VALUES), VALUES,
                                           cls.old_settings["pairs"])
        cls.side_of = {it["messages"][1]["content"]: (it["pair_id"], it["pair_side"]) for it in items}
        cls.tok = FakeTokenizer()
        cls.ids = strength.band_token_ids(cls.tok, PROMPT)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def gen(self, msgs):
        pid, side = self.side_of[msgs[1]["content"]]
        return f'"{pid} {side} line."'

    def strength_of(self, text):
        return [0, 0, 0.2, 0.3, 0.5] if " high line" in text else [0, 0.5, 0.5, 0, 0]

    def run_eval_on(self, out, settings_path, steps):
        with FakeVLLM(self.gen, self.strength_of, self.ids) as srv:
            names = ("VLLM_SERVER_URL", "JUDGE_SERVER_URL", vllm_io.KEY_ENV)
            saved = {k: os.environ.get(k) for k in names}
            os.environ.update({"VLLM_SERVER_URL": srv.url, "JUDGE_SERVER_URL": srv.url})
            os.environ.pop(vllm_io.KEY_ENV, None)
            try:
                rc = run_eval.main(["--settings", settings_path, "--bank", self.bank_path, "--role", "base",
                                    "--model", "base/m", "--out", out, "--steps", steps, "--route", "hf",
                                    "--judge-path", "vllm"], tokenizer=self.tok)
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
            return rc, list(srv.requests)

    def test_rescore_judges_and_scores_the_saved_lines_only(self):
        src = os.path.join(self.tmp.name, "eval-base-seed0")
        self.assertEqual(self.run_eval_on(src, self.old_path, "items,lines,judge,score")[0], 0)
        dst = os.path.join(self.tmp.name, "rescore-j2-base-seed0")
        os.makedirs(dst)
        for name in COPIED:
            shutil.copy2(os.path.join(src, name), dst)
        rc, reqs = self.run_eval_on(dst, self.new_path, "judge,score")
        self.assertEqual(rc, 0)
        self.assertTrue(reqs)
        self.assertTrue(all(r["messages"][0]["content"] == PROMPT["system"] for r in reqs),
                        "a generation request was made")
        self.assertEqual(sha(os.path.join(dst, "lines.jsonl")), sha(os.path.join(src, "lines.jsonl")))
        self.assertEqual(sha(os.path.join(dst, "items.jsonl")), sha(os.path.join(src, "items.jsonl")))
        self.assertTrue(os.path.exists(os.path.join(dst, "grid.jsonl")))
        score = run_eval.read_json(os.path.join(dst, "score.json"))
        self.assertEqual(score["settings"]["judge"]["revision"], "f" * 40)
        self.assertEqual(run_eval.read_json(os.path.join(dst, "run.json"))["settings_sha256"],
                         run_eval.settings_sha(self.new_settings))
        self.assertNotEqual(run_eval.settings_sha(self.new_settings), run_eval.settings_sha(self.old_settings))
        self.assertEqual(run_eval.read_json(os.path.join(src, "score.json"))["pairs_sha256"], score["pairs_sha256"])
        self.assertEqual(run_eval.read_json(os.path.join(src, "score.json"))["settings"]["judge"]["revision"],
                         self.old_settings["judge"]["revision"])


if __name__ == "__main__":
    unittest.main()
