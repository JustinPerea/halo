"""The general check's vLLM path (general_check/vllm_model.py) against a stub OpenAI-compatible server.

No GPU and no model: a character-level stand-in tokenizer renders the prompts, and the stub answers
/v1/completions the way vLLM does. The scores' agreement with the transformers path is measured on a GPU run
(implementation-notes.md); these tests check the requests and the handling of the replies.
"""
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENTRY, "general_check"))
sys.path.insert(0, ENTRY)

import run_general  # noqa: E402
import vllm_model  # noqa: E402
from eval import vllm_io  # noqa: E402


class CharTokenizer:
    """One id per character; the two end markers are special tokens."""
    pad_token, eos_token = "<|endoftext|>", "<|im_end|>"
    all_special_tokens = ["<|endoftext|>", "<|im_end|>", "<|im_start|>"]

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, enable_thinking=None,
                            tools=None):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if tools:
            text = "TOOLS " + " ".join(t["function"]["name"] for t in tools) + "\n" + text
        return text + "<|im_start|>assistant\n"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class _Server(ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True


class Stub:
    """Answers /v1/completions: generation returns a fixed text with special tokens around it; a request with
    allowed_token_ids returns the largest allowed id (option letter "D" of A-D)."""

    def __init__(self):
        self.requests, self._lock = [], threading.Lock()
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with outer._lock:
                    outer.requests.append((self.path, body))
                if body.get("allowed_token_ids"):
                    tid = max(body["allowed_token_ids"])
                    reply = {"choices": [{"text": chr(tid), "logprobs": {"tokens": [f"token_id:{tid}"]}}],
                             "usage": {"completion_tokens": 1}}
                else:
                    reply = {"choices": [{"text": f"<tool_call>{body['model']} 42<|im_end|><|endoftext|>"}],
                             "usage": {"completion_tokens": 7}}
                data = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = _Server(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def items():
    gen = [{"id": f"gsm8k/{i}", "messages": [{"role": "user", "content": f"q{i}"}]} for i in range(3)]
    mc = [{"id": f"mmlu/{i}", "messages": [{"role": "user", "content": f"m{i}"}], "letters": list("ABCD"),
           "answer_prefix": "Answer: "} for i in range(2)]
    return {"gsm8k": gen, "mmlu_pro": mc}


class VLLMModelTests(unittest.TestCase):
    def model(self, url, adapter="/a"):
        return vllm_model.VLLMModel("base/m", adapter, url, lora_name="tuned", workers=4, tokenizer=CharTokenizer())

    def test_generate_sends_token_ids_greedy_to_each_side(self):
        with Stub() as srv:
            m = self.model(srv.url)
            it = items()["gsm8k"]
            with m.side("base"):
                base = m.generate(it, 512)
            with m.side("adapter"):
                tuned = m.generate(it, 512)
        reqs = [b for p, b in srv.requests]
        self.assertTrue(all(p == "/v1/completions" for p, _ in srv.requests))
        self.assertEqual(sorted({b["model"] for b in reqs}), ["base/m", "tuned"])
        r = reqs[0]
        self.assertEqual((r["temperature"], r["max_tokens"], r["skip_special_tokens"]), (0, 512, False))
        self.assertEqual(r["prompt"][:12], [ord(c) for c in "<|im_start|>"])
        self.assertTrue("".join(map(chr, r["prompt"])).endswith("<|im_start|>assistant\n"))
        one = base["gsm8k/0"]
        # raw drops only the pad and end tokens (as the transformers path does); text drops every special token
        self.assertEqual(one["raw"], "<tool_call>base/m 42")
        self.assertEqual(one["text"], "<tool_call>base/m 42")
        self.assertEqual(one["new_tokens"], 7)
        self.assertEqual(tuned["gsm8k/0"]["raw"], "<tool_call>tuned 42")

    def test_prompts_match_the_transformers_render(self):
        m = self.model("http://x")
        it = items()["mmlu_pro"][0]
        self.assertEqual(m.render(it), CharTokenizer().apply_chat_template(it["messages"]) + "Answer: ")

    def test_choose_restricts_the_next_token_to_the_option_letters(self):
        with Stub() as srv:
            m = self.model(srv.url)
            with m.side("adapter"):
                got = m.choose(items()["mmlu_pro"])
        self.assertEqual(got, {"mmlu/0": {"letter": "D"}, "mmlu/1": {"letter": "D"}})
        body = srv.requests[0][1]
        self.assertEqual(body["allowed_token_ids"], [ord(c) for c in "ABCD"])
        self.assertEqual((body["max_tokens"], body["temperature"], body["model"]), (1, 0, "tuned"))

    def test_without_an_adapter_both_sides_ask_the_base(self):
        m = self.model("http://x", adapter=None)
        with m.side("adapter"):
            self.assertEqual(m.served, "base/m")

    def test_server_length_covers_the_longest_prompt(self):
        m = self.model("http://x")
        its = {"gsm8k": [{"id": "g", "messages": [{"role": "user", "content": "x" * 5000}]}]}
        self.assertEqual(vllm_model.needed_model_len(m, its, {"gsm8k": 512}), 6144)
        self.assertEqual(vllm_model.needed_model_len(m, items(), {"gsm8k": 512}), 4096)


class MainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.real = (run_general.load_items, run_general.score)
        run_general.load_items = lambda names, local_dir=None, limit=None: {k: v for k, v in items().items()
                                                                           if k in names}
        run_general.score = lambda name, item, reply: 1 if reply.get("letter") == "D" or "42" in reply.get("text", "") else 0

    def tearDown(self):
        run_general.load_items, run_general.score = self.real
        self.tmp.cleanup()

    def test_vllm_backend_on_a_given_server(self):
        import model_io
        real_tok = model_io.load_tokenizer
        model_io.load_tokenizer = lambda adapter, model_id, revision=None: CharTokenizer()
        out = os.path.join(self.tmp.name, "g")
        try:
            with Stub() as srv:
                rc = run_general.main(["--backend", "vllm", "--server-url", srv.url, "--model", "base/m",
                                       "--adapter", "/a", "--sets", "gsm8k,mmlu_pro", "--out", out])
        finally:
            model_io.load_tokenizer = real_tok
        self.assertEqual(rc, 0)
        rep = json.load(open(os.path.join(out, "report.json")))
        self.assertEqual((rep["backend"], rep["device"]), ("vllm", None))
        self.assertEqual([(r["set"], r["base"], r["adapter"]) for r in rep["sets"]],
                         [("gsm8k", 1.0, 1.0), ("mmlu_pro", 1.0, 1.0)])
        self.assertEqual({b["model"] for _, b in srv.requests}, {"base/m", "tuned"})

    def test_vllm_backend_starts_and_stops_its_own_server(self):
        import model_io
        started = []

        class FakeServer:
            def __init__(self, command, port, log_path, log):
                started.append(command)
                self.url = f"http://127.0.0.1:{port}/v1"
                self.launch = " ".join(command)

            def __enter__(self):
                self.stub = Stub().__enter__()
                self.url = self.stub.url + "/v1"
                return self

            def __exit__(self, *exc):
                self.stub.__exit__()
                started.append("stopped")

        real = (model_io.load_tokenizer, vllm_io.Server)
        model_io.load_tokenizer = lambda adapter, model_id, revision=None: CharTokenizer()
        vllm_io.Server = FakeServer
        try:
            rc = run_general.main(["--backend", "vllm", "--model", "base/m", "--adapter", "/a", "--revision", "r1",
                                   "--sets", "gsm8k", "--out", os.path.join(self.tmp.name, "g")])
        finally:
            model_io.load_tokenizer, vllm_io.Server = real
        self.assertEqual(rc, 0)
        cmd = started[0]
        self.assertEqual(cmd[:3], ["vllm", "serve", "base/m"])
        self.assertIn("--enable-lora", cmd)
        self.assertEqual(cmd[cmd.index("--lora-modules") + 1], "tuned=/a")
        self.assertEqual(cmd[cmd.index("--revision") + 1], "r1")
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "4096")
        self.assertEqual(started[-1], "stopped")
        rep = json.load(open(os.path.join(self.tmp.name, "g", "report.json")))
        self.assertEqual(rep["server_launch"], " ".join(cmd))

    def test_serve_args_reach_its_own_server_only(self):
        import model_io
        started = []

        class FakeServer:
            def __init__(self, command, port, log_path, log):
                started.append(command)
                self.launch = " ".join(command)

            def __enter__(self):
                self.stub = Stub().__enter__()
                self.url = self.stub.url + "/v1"
                return self

            def __exit__(self, *exc):
                self.stub.__exit__()

        real = (model_io.load_tokenizer, vllm_io.Server)
        model_io.load_tokenizer = lambda adapter, model_id, revision=None: CharTokenizer()
        vllm_io.Server = FakeServer
        out = os.path.join(self.tmp.name, "g")
        try:
            rc = run_general.main(["--backend", "vllm", "--model", "base/m", "--adapter", "/a", "--sets", "gsm8k",
                                   "--out", out, "--serve-arg=--config-format", "--serve-arg=hf"])
        finally:
            model_io.load_tokenizer, vllm_io.Server = real
        self.assertEqual(rc, 0)
        self.assertEqual(started[0][-2:], ["--config-format", "hf"])
        rep = json.load(open(os.path.join(out, "report.json")))
        self.assertIn("--config-format hf", rep["server_launch"])

    def test_serve_args_are_ignored_on_a_given_server(self):
        import model_io
        real_tok = model_io.load_tokenizer
        model_io.load_tokenizer = lambda adapter, model_id, revision=None: CharTokenizer()
        try:
            with Stub() as srv:
                rc = run_general.main(["--backend", "vllm", "--server-url", srv.url, "--model", "base/m",
                                       "--adapter", "/a", "--sets", "gsm8k", "--out", os.path.join(self.tmp.name, "g"),
                                       "--serve-arg=--config-format", "--serve-arg=hf"])
        finally:
            model_io.load_tokenizer = real_tok
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
