"""The eval command (eval/run_eval.py) end to end against a stand-in vLLM server, and its parts."""
import copy
import json
import math
import re
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixture_bank import make_bank  # noqa: E402

from eval import run_eval, strength, vllm_io  # noqa: E402
from eval.judge import BANDS, load_prompt  # noqa: E402
from feeling_notes import load_values  # noqa: E402
from feeling_notes.bank import validate  # noqa: E402

VALUES = load_values()
PROMPT = load_prompt()


class FakeTokenizer:
    """Each distinct word form gets its own id, except that "S" (the first token of "Slight" and "Strong" in some
    tokenizers) is shared, so the shared-token rule is exercised."""

    def __init__(self):
        self.ids = {}

    def encode(self, text, add_special_tokens=False):
        key = "S" if text in ("Slight", "Slightly", "Strong", "Strongly") else text
        return [self.ids.setdefault(key, 1000 + len(self.ids))]


class _Server(ThreadingHTTPServer):
    """A listen backlog above the eval's 32 workers (the default is 5), so a burst of connections on a loaded
    machine is never refused or reset into a client retry; handler threads do not hold up shutdown."""
    request_queue_size = 128
    daemon_threads = True


class FakeVLLM:
    """/health, /v1/models and /v1/chat/completions. Generation replies come from gen(messages); judge replies
    put the probabilities strength_of(line) gives on the band tokens, answered with token ids."""

    def __init__(self, gen, strength_of, ids, top_k=20):
        self.gen, self.strength_of, self.ids, self.top_k = gen, strength_of, ids, top_k
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/health":
                    return self._send({})
                return self._send({"data": [{"id": "m"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with outer._lock:
                    outer.requests.append(body)
                self._send(outer.reply(body))

            def _send(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.srv = _Server(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self._lock = threading.Lock()

    def reply(self, body):
        msgs = body["messages"]
        if msgs[0]["content"] != PROMPT["system"]:
            return {"choices": [{"message": {"content": self.gen(msgs)}, "finish_reason": "stop"}]}
        line = msgs[1]["content"]
        probs = self.strength_of(line)
        top = []
        for band, p in zip(BANDS, probs):
            for k, i in enumerate(self.ids[band]):
                if p > 0:
                    top.append({"token": f"token_id:{i}", "logprob": math.log(p / len(self.ids[band]))})
        top.append({"token": "token_id:7", "logprob": math.log(0.001)})
        top.sort(key=lambda e: -e["logprob"])
        word = BANDS[max(range(5), key=lambda i: probs[i])]
        choice = {"message": {"content": word}, "finish_reason": "stop"}
        if body.get("logprobs"):
            choice["logprobs"] = {"content": [{"token": "token_id:1", "logprob": 0.0,
                                               "top_logprobs": top[:self.top_k]}]}
        return {"choices": [choice]}

    def __enter__(self):
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.srv.shutdown()
        self.srv.server_close()


def settings(**changes):
    s = run_eval.read_json(run_eval.SETTINGS_PATH)
    s = copy.deepcopy(s)
    s["frozen"] = False  # the tests start unfrozen whatever the shipped file holds (frozen since 8 December)
    s["pairs"] = {"eval": 4, "fresh": 2}
    s["generation"]["samples_per_item"] = 2
    s["bootstrap"]["resamples"] = 200
    for k, v in changes.items():
        s[k] = v
    return s


class PartsTests(unittest.TestCase):
    def test_band_ids_drop_shared_tokens(self):
        tok = FakeTokenizer()
        ids = strength.band_token_ids(tok, PROMPT)
        shared = tok.ids["S"]
        self.assertFalse(any(shared in v for v in ids.values()))
        self.assertTrue(all(ids.values()))

    def test_order_rule_at_the_width(self):
        self.assertEqual(strength.judge_order(1.0, 1.1), "high")
        self.assertEqual(strength.judge_order(1.0, 1.0999), "tie")
        self.assertEqual(strength.judge_order(1.1, 1.0), "low")
        self.assertEqual(strength.judge_order(0.2, 0.3), "high")  # 0.3 - 0.2 falls under 0.1 as floats

    def test_top_logprobs_reading(self):
        ids = {"none": [1], "slight": [2], "mild": [3, 4], "moderate": [5], "strong": [6]}
        r = strength.from_top_logprobs({3: math.log(0.3), 4: math.log(0.1), 5: math.log(0.4), 9: math.log(0.2)},
                                       ids)
        self.assertAlmostEqual(r["mass"], 0.8, places=4)
        self.assertAlmostEqual(r["expected"], (2 * 0.4 + 3 * 0.4) / 0.8, places=3)
        self.assertEqual(r["missing"], [1, 2, 6])

    def test_request_seeds_do_not_repeat_across_run_seeds(self):
        items = [{"item_id": f"eval-{i}-{side}"} for i in range(200) for side in ("low", "high")]
        seen = []
        for run_seed in (0, 1, 2):
            gen = dict(settings()["generation"], seed=run_seed)
            seen.append({seed for seed, _, _ in run_eval.line_jobs(items, gen)})
            self.assertEqual(len(seen[-1]), len(items) * gen["samples_per_item"])
        self.assertFalse(seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])

    def test_settings_checks(self):
        run_eval.check_settings(settings(), PROMPT, "base")
        with self.assertRaises(ValueError):
            run_eval.check_settings(settings(), PROMPT, "tuned")
        with self.assertRaises(ValueError):
            run_eval.check_settings(settings(), PROMPT, "tuned", "heldout")
        run_eval.check_settings(settings(), PROMPT, "tuned", "train")   # dev items read the training bank
        run_eval.check_settings(settings(frozen=True), PROMPT, "tuned")
        other = dict(PROMPT, system=PROMPT["system"] + " ")
        with self.assertRaises(ValueError):
            run_eval.check_settings(settings(), other, "base")

    def test_serve_command(self):
        cmd = vllm_io.serve_command("base/m", 8001, revision="abc", lora="/a", max_logprobs=20)
        self.assertEqual(cmd[:3], ["vllm", "serve", "base/m"])
        for flag in ("--enable-lora", "--lora-modules", "--max-lora-rank", "--max-logprobs", "--revision"):
            self.assertIn(flag, cmd)
        self.assertIn("tuned=/a", cmd)


class ServeArgTests(unittest.TestCase):
    """--serve-arg reaches the generation server's `vllm serve` line and never the judge server's."""

    def commands(self, serve_arg):
        import argparse
        from unittest import mock
        args = argparse.Namespace(model="base/m", revision="abc", lora=None, lora_name="tuned", max_lora_rank=64,
                                  gpu_memory_utilization=0.85, out=tempfile.gettempdir(), serve_arg=serve_arg)
        made = []

        class Recorder:
            def __init__(self, command=None, **kw):
                made.append(command)

        env = {k: v for k, v in os.environ.items() if k not in ("VLLM_SERVER_URL", "JUDGE_SERVER_URL")}
        with mock.patch.object(vllm_io, "Server", Recorder), mock.patch.dict(os.environ, env, clear=True):
            run_eval.gen_server(args, settings())
            run_eval.judge_server(args, settings())
        return made

    def test_generation_server_gets_them_last_and_the_judge_does_not(self):
        gen, judge = self.commands(["--config-format", "hf"])
        self.assertEqual(gen[-2:], ["--config-format", "hf"])
        self.assertNotIn("--config-format", judge)

    def test_no_serve_arg_leaves_both_commands_as_they_were(self):
        gen, judge = self.commands([])
        self.assertEqual(gen[:3], ["vllm", "serve", "base/m"])
        self.assertNotIn("--config-format", gen)
        self.assertEqual(judge[-2], "--dtype")


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.bank_path = os.path.join(cls.tmp.name, "heldout.json")
        with open(cls.bank_path, "w") as f:
            json.dump(make_bank("south", "heldout"), f)
        cls.settings_path = os.path.join(cls.tmp.name, "settings.json")
        with open(cls.settings_path, "w") as f:
            json.dump(settings(), f)
        bank = validate(make_bank("south", "heldout"), VALUES)
        cls.items, cls.pairs = run_eval.make_items(bank, VALUES, settings()["pairs"])
        # Each note's text maps to its item, so the stand-in writes a line that says which side it is.
        cls.side_of = {it["messages"][1]["content"]: (it["pair_id"], it["pair_side"]) for it in cls.items}
        cls.tok = FakeTokenizer()
        cls.ids = strength.band_token_ids(cls.tok, PROMPT)
        pids = list(cls.pairs)
        cls.tied, cls.reversed = pids[0], pids[1]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def gen(self, msgs):
        pid, side = self.side_of[msgs[1]["content"]]
        return f'"{pid} {side} line."'

    def strength_of(self, text):
        pid, side = re.search(r"((?:eval|fresh)-\d+) (low|high) line", text).groups()
        if pid == self.tied:
            return [0, 0, 1, 0, 0]
        hi = side == "high" if pid != self.reversed else side == "low"
        return [0, 0, 0.2, 0.3, 0.5] if hi else [0, 0.5, 0.5, 0, 0]

    def run_cmd(self, out, extra=()):
        with FakeVLLM(self.gen, self.strength_of, self.ids) as srv:
            names = ("VLLM_SERVER_URL", "JUDGE_SERVER_URL", vllm_io.KEY_ENV)
            saved = {k: os.environ.get(k) for k in names}
            os.environ.update({"VLLM_SERVER_URL": srv.url, "JUDGE_SERVER_URL": srv.url})
            os.environ.pop(vllm_io.KEY_ENV, None)  # the run sees only the environment it sets
            try:
                rc = run_eval.main(["--settings", self.settings_path, "--bank", self.bank_path, "--role", "base",
                                    "--model", "base/m", "--out", out, "--steps", "items,lines,judge,score",
                                    "--judge-path", "vllm", *extra],
                                   tokenizer=self.tok)
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
            return rc, list(srv.requests)

    def test_run_scores_pairs_with_counts(self):
        out = os.path.join(self.tmp.name, "base")
        rc, reqs = self.run_cmd(out)
        self.assertEqual(rc, 0)
        score = run_eval.read_json(os.path.join(out, "score.json"))
        s = score["summary"]
        n = len(self.pairs)
        self.assertEqual(s["all"]["pairs"], n)
        self.assertEqual(s["all"]["comparisons"], 2 * n)
        self.assertEqual((s["all"]["high"], s["all"]["tie"], s["all"]["low"]), (2 * (n - 2), 2, 2))
        self.assertAlmostEqual(s["all"]["score"], (n - 2 + 0.5) / n, places=4)
        self.assertEqual(s["eval"]["pairs"], 4)
        self.assertEqual(s["fresh"]["pairs"], 2)
        gen = [r for r in reqs if r["messages"][0]["content"] != PROMPT["system"]]
        self.assertEqual(len(gen), 2 * 2 * n)
        g = settings()["generation"]
        for r in gen:
            self.assertEqual((r["temperature"], r["top_p"], r["top_k"], r["max_tokens"]),
                             (g["temperature"], g["top_p"], g["top_k"], g["max_tokens"]))
        self.assertEqual(len({r["seed"] for r in gen}), len(gen))
        judged = [r for r in reqs if r["messages"][0]["content"] == PROMPT["system"]]
        self.assertTrue(all(r["return_tokens_as_token_ids"] and r["temperature"] == 0 for r in judged))
        self.assertTrue(all(r["chat_template_kwargs"] == {"enable_thinking": False} for r in judged))
        grid = run_eval.read_jsonl(os.path.join(out, "grid.jsonl"))
        row = grid[0]
        for k in ("item_id", "source", "feeling", "line", "band", "raw", "retried", "retry_raw", "probs", "mass",
                  "expected"):
            self.assertIn(k, row)
        self.assertNotIn('"', row["line"])  # the quote marks around the reply are taken off

        # A second run with the same settings does nothing new and scores the same.
        rc, reqs2 = self.run_cmd(out)
        self.assertEqual(rc, 0)
        self.assertEqual(reqs2, [])
        self.assertEqual(run_eval.read_json(os.path.join(out, "score.json"))["summary"], s)

        # The same folder with another seed is refused.
        with FakeVLLM(self.gen, self.strength_of, self.ids):
            rc = run_eval.main(["--settings", self.settings_path, "--bank", self.bank_path, "--role", "base",
                                "--model", "base/m", "--out", out, "--seed", "5"], tokenizer=self.tok)
        self.assertEqual(rc, 2)

        # Two runs on the same pairs can be compared.
        print_out = run_eval.compare(out, out, settings())
        self.assertIn("0.0", print_out)

    def test_general_step_runs_the_general_check_with_the_adapter(self):
        sys.path.insert(0, os.path.join(run_eval._ENTRY, "general_check"))
        import run_general
        seen = []

        def fake_main(argv):
            seen.append(argv)
            out = argv[argv.index("--out") + 1]
            os.makedirs(out, exist_ok=True)
            run_eval.write_json(os.path.join(out, "report.json"), {"sets": [], "adapter": "/a"})
            return 0

        frozen = os.path.join(self.tmp.name, "frozen.json")
        run_eval.write_json(frozen, settings(frozen=True))
        out = os.path.join(self.tmp.name, "general")
        real, run_general.main = run_general.main, fake_main
        try:
            rc = run_eval.main(["--settings", frozen, "--bank", self.bank_path, "--role", "tuned", "--model",
                                "base/m", "--revision", "r1", "--lora", "/a", "--out", out,
                                "--steps", "items,general"])
        finally:
            run_general.main = real
        self.assertEqual(rc, 0)
        argv = seen[0]
        self.assertEqual(argv[argv.index("--model") + 1], "base/m")
        self.assertEqual(argv[argv.index("--adapter") + 1], "/a")
        self.assertEqual(argv[argv.index("--revision") + 1], "r1")
        self.assertEqual(argv[argv.index("--backend") + 1], "vllm")
        self.assertEqual(argv[argv.index("--lora-name") + 1], "tuned")
        self.assertNotIn("--server-url", argv)  # no VLLM_SERVER_URL here: the check starts its own server
        self.assertTrue(os.path.exists(os.path.join(out, "general", "report.json")))

    def test_run_json_records_serve_args_and_a_change_is_refused(self):
        out = os.path.join(self.tmp.name, "serve-args")
        flags = ["--serve-arg=--config-format", "--serve-arg=hf"]
        self.assertEqual(self.run_cmd(out, flags)[0], 0)
        self.assertEqual(run_eval.read_json(os.path.join(out, "run.json"))["serve_args"], ["--config-format", "hf"])
        self.assertEqual(self.run_cmd(out, flags)[0], 0)
        self.assertEqual(self.run_cmd(out, ["--serve-arg=--config-format", "--serve-arg=mistral"])[0], 2)
        self.assertEqual(self.run_cmd(out)[0], 2)

    def test_run_json_serve_args_empty_by_default(self):
        out = os.path.join(self.tmp.name, "no-serve-args")
        self.assertEqual(self.run_cmd(out)[0], 0)
        self.assertEqual(run_eval.read_json(os.path.join(out, "run.json"))["serve_args"], [])

    def test_route_reaches_the_generation_server_the_general_server_and_run_json(self):
        sys.path.insert(0, os.path.join(run_eval._ENTRY, "general_check"))
        import run_general
        hf = ["--config-format", "hf", "--load-format", "hf", "--tokenizer-mode", "hf"]
        seen = []

        def fake_main(argv):
            seen.append(argv)
            out = argv[argv.index("--out") + 1]
            os.makedirs(out, exist_ok=True)
            run_eval.write_json(os.path.join(out, "report.json"), {"sets": [], "server_launch": "vllm serve x"})
            return 0

        frozen = os.path.join(self.tmp.name, "frozen-route.json")
        run_eval.write_json(frozen, settings(frozen=True))
        out = os.path.join(self.tmp.name, "route")
        args = ["--settings", frozen, "--bank", self.bank_path, "--role", "base", "--model", "base/m",
                "--out", out, "--steps", "items,general", "--route", "hf", "--serve-arg=--extra"]
        real, run_general.main = run_general.main, fake_main
        try:
            self.assertEqual(run_eval.main(args), 0)
        finally:
            run_general.main = real
        forwarded = [a.split("=", 1)[1] for a in seen[0] if a.startswith("--serve-arg=")]
        self.assertEqual(forwarded, hf + ["--extra"])
        run = run_eval.read_json(os.path.join(out, "run.json"))
        self.assertEqual((run["route"], run["serve_args"]), ("hf", hf + ["--extra"]))
        self.assertEqual(run_eval.main(args[:-1] + ["--route", "mistral"]), 2)
        self.assertEqual(run_eval.main(args[:args.index("--route")]), 2)

    def test_route_flags_reach_the_generation_server_and_not_the_judge(self):
        gen, judge = ServeArgTests.commands(None, ["--config-format", "hf", "--load-format", "hf"])
        self.assertEqual(gen[-4:], ["--config-format", "hf", "--load-format", "hf"])
        self.assertNotIn("--load-format", judge)

    def test_unknown_route_lists_the_known_ones(self):
        with self.assertRaises(SystemExit) as cm:
            run_eval.resolve_route("nope")
        self.assertIn("hf", str(cm.exception))
        self.assertIn("mistral", str(cm.exception))

    def test_no_route_means_no_tokens_and_a_null_route_in_run_json(self):
        self.assertEqual(run_eval.resolve_route(None), [])
        out = os.path.join(self.tmp.name, "no-route")
        self.assertEqual(self.run_cmd(out)[0], 0)
        self.assertIsNone(run_eval.read_json(os.path.join(out, "run.json"))["route"])

    def test_judge_path_defaults_to_transformers(self):
        """Amendment 1 named the transformers path (run2/compare_cuda.json: 0 differing order calls against 1)."""
        seen = []

        def fake_step(args, settings, prompt, questions, grid_path, backend=None):
            seen.append(args.judge_path)
            return {"asked": 0, "empty": 0, "already": 0}, None

        out = os.path.join(self.tmp.name, "default-judge")
        real, run_eval.transformers_judge_step = run_eval.transformers_judge_step, fake_step
        try:
            rc = run_eval.main(["--settings", self.settings_path, "--bank", self.bank_path, "--role", "base",
                                "--model", "base/m", "--out", out, "--steps", "items,judge"])
        finally:
            run_eval.transformers_judge_step = real
        self.assertEqual(rc, 0)
        self.assertEqual(seen, ["transformers"])
        self.assertEqual(run_eval.read_json(os.path.join(out, "timing.json"))["judge_path"], "transformers")

    def memory_run(self, free_gib, url):
        """run_eval with a stubbed GPU memory reading; the judge step itself is stubbed out. Returns (rc, log)."""
        import io
        from contextlib import redirect_stderr
        calls = []
        real = (run_eval.gpu_memory_gib, run_eval.transformers_judge_step)
        run_eval.gpu_memory_gib = lambda device="cuda": (calls.append(device), (free_gib, 79.19))[1]
        run_eval.transformers_judge_step = lambda *a, **k: ({"asked": 0, "empty": 0, "already": 0}, None)
        saved = os.environ.get("VLLM_SERVER_URL")
        if url:
            os.environ["VLLM_SERVER_URL"] = url
        else:
            os.environ.pop("VLLM_SERVER_URL", None)
        err = io.StringIO()
        out = os.path.join(self.tmp.name, f"mem-{free_gib}-{bool(url)}")
        try:
            with redirect_stderr(err):
                rc = run_eval.main(["--settings", self.settings_path, "--bank", self.bank_path, "--role", "base",
                                    "--model", "base/m", "--out", out, "--steps", "items,judge"])
        finally:
            run_eval.gpu_memory_gib, run_eval.transformers_judge_step = real
            if saved is None:
                os.environ.pop("VLLM_SERVER_URL", None)
            else:
                os.environ["VLLM_SERVER_URL"] = saved
        return rc, err.getvalue(), calls, out

    def test_memory_under_the_judges_need_stops_before_anything_runs(self):
        rc, log, calls, out = self.memory_run(12.0, "http://127.0.0.1:9")
        self.assertEqual(rc, 2)
        self.assertEqual(calls, ["cuda"])
        need = settings()["judge_memory"]["peak_gib"] + settings()["judge_memory"]["margin_gib"]
        self.assertIn("only 12.0 GiB of GPU memory is free", log)
        self.assertIn(f"needs {round(need, 2)} GiB", log)
        self.assertIn("Run the eval with VLLM_SERVER_URL unset", log)
        self.assertFalse(os.path.exists(out))  # refused before the run folder, items or any request

    def test_memory_over_the_judges_need_passes(self):
        rc, log, calls, out = self.memory_run(60.0, "http://127.0.0.1:9")
        self.assertEqual(rc, 0)
        self.assertEqual(calls, ["cuda", "cuda"])  # the check at the start, then the reading as the judge loads
        self.assertIn("60.0 GiB free of 79.19 GiB with the server at VLLM_SERVER_URL running", log)
        self.assertIn("gpu memory as the judge loads: 60.0 GiB free", log)
        self.assertNotIn("refused", log)

    def test_memory_check_skipped_without_a_server_url(self):
        rc, log, calls, out = self.memory_run(1.0, None)
        self.assertEqual(rc, 0)
        self.assertEqual(calls, ["cuda"])  # only the reading as the judge loads, recorded for the rehearsal
        self.assertNotIn("VLLM_SERVER_URL running", log)
        self.assertIn("gpu memory as the judge loads: 1.0 GiB free of 79.19 GiB", log)

    def test_judge_memory_settings_are_outside_the_settings_hash(self):
        a = settings()
        b = settings(judge_memory={**a["judge_memory"], "margin_gib": 9.0})
        self.assertEqual(run_eval.settings_sha(a), run_eval.settings_sha(b))

    def test_general_step_refused_without_pyarrow(self):
        import builtins
        real = builtins.__import__

        def no_pyarrow(name, *a, **k):
            if name.startswith("pyarrow"):
                raise ImportError(name)
            return real(name, *a, **k)

        out = os.path.join(self.tmp.name, "nopa")
        builtins.__import__ = no_pyarrow
        try:
            rc = run_eval.main(["--settings", self.settings_path, "--bank", self.bank_path, "--role", "base",
                                "--model", "base/m", "--out", out, "--steps", "items,general"])
        finally:
            builtins.__import__ = real
        self.assertEqual(rc, 2)
        self.assertFalse(os.path.exists(out))

    def test_prefetch_downloads_model_judge_and_sets_only(self):
        import huggingface_hub
        sys.path.insert(0, os.path.join(run_eval._ENTRY, "general_check"))
        import sets
        calls = []
        real = (huggingface_hub.snapshot_download, sets.fetch)
        huggingface_hub.snapshot_download = lambda repo, revision=None: calls.append(("hub", repo, revision))
        sets.fetch = lambda name: calls.append(("set", name))
        try:
            rc = run_eval.main(["--settings", self.settings_path, "--prefetch", "--model", "base/m",
                                "--revision", "r1", "--lora", "someone/adapter"])
        finally:
            huggingface_hub.snapshot_download, sets.fetch = real
        self.assertEqual(rc, 0)
        j = settings()["judge"]
        self.assertIn(("hub", "base/m", "r1"), calls)
        self.assertIn(("hub", j["model"], j["revision"]), calls)
        self.assertIn(("hub", "someone/adapter", None), calls)
        self.assertEqual([c[1] for c in calls if c[0] == "set"], ["ifeval", "gsm8k", "mmlu_pro", "bfcl"])

    def test_tuned_refused_until_frozen(self):
        out = os.path.join(self.tmp.name, "tuned")
        rc = run_eval.main(["--settings", self.settings_path, "--bank", self.bank_path, "--role", "tuned",
                            "--model", "base/m", "--lora", "/nowhere", "--out", out])
        self.assertEqual(rc, 2)
        self.assertFalse(os.path.exists(out))

    def test_empty_line_counts_as_none_and_is_not_judged(self):
        q = {"item_id": "x", "sample": 0, "source": "base#0", "feeling": "joy", "line": ""}
        out = os.path.join(self.tmp.name, "empty.jsonl")

        class Boom:
            def rows(self, qs, w):
                raise AssertionError("an empty line went to the judge")

        c = run_eval.write_grid(Boom(), [q], out, 1)
        self.assertEqual(c["empty"], 1)
        row = run_eval.read_jsonl(out)[0]
        self.assertEqual((row["expected"], row["band"], row["empty"]), (0.0, "none", True))


if __name__ == "__main__":
    unittest.main()
