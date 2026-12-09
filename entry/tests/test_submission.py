"""Filling and checking competition/submission.yaml and SUBMISSION.md (entry/submission), on copies of the
competition files in a temporary folder. tests/fixtures/competition holds the two files as the competition
branch had them on 4 December, with a stand-in handle in the acknowledgment, so the tests never read the live,
filled manifest."""
import copy
import json
import os
import shutil
import sys
import tempfile
import unittest

import yaml

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ENTRY)
from eval import judge_check  # noqa: E402
from submission import check, fill  # noqa: E402
from submission.manifest import ManifestError, key_lines, load, set_values  # noqa: E402

COMPETITION = os.path.join(ENTRY, "tests", "fixtures", "competition")
WHO = {"judges": "jud" + "ges", "reviewers": "review" + "ers"}  # kept apart from any request in the source
TEXT = (".md", ".py", ".sh", ".json", ".yaml", ".yml", ".txt", ".html", ".js", ".css")
MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
SETTINGS = json.load(open(os.path.join(ENTRY, "eval", "eval_settings.json")))
TRACK = "ft-mistral"
# Where a command writes: an absolute folder outside any checkout, built from parts.
OUT = os.path.join(tempfile.gettempdir(), "halo-test-out")
PIN = "python3 -m pip install -r entry/eval/requirements.txt && "
# What run_eval.py records when it starts its own servers (vllm_io.Server.launch), as score.json timing.
LAUNCH = {"launch_lines": "vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --host 127.0.0.1 --port 41233 --seed 0",
          "launch_general": "vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --host 127.0.0.1 --port 52011 --seed 0 "
                            "--enable-lora --lora-modules tuned=adapter"}


def score(role, seed, value, lora=None, pairs="p" * 64):
    st = copy.deepcopy(SETTINGS)
    st["generation"]["seed"] = seed
    return {"label": role, "role": role, "model": MODEL, "revision": None, "lora": lora, "settings": st,
            "pairs_sha256": pairs, "timing": dict(LAUNCH), "summary": {"all": {"pairs": 600, "score": value}, "eval": {"pairs": 300},
                                               "fresh": {"pairs": 300}}}


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = self.tmp.name
        os.makedirs(os.path.join(self.repo, "competition"))
        for name in ("submission.yaml", "SUBMISSION.md"):
            shutil.copy(os.path.join(COMPETITION, name), os.path.join(self.repo, "competition", name))
        self.manifest = os.path.join(self.repo, "competition", "submission.yaml")
        self.md = os.path.join(self.repo, "competition", "SUBMISSION.md")
        self.template = os.path.join(self.repo, "template.yaml")
        shutil.copy(self.manifest, self.template)
        self.t = open(self.template).read()

    def tearDown(self):
        self.tmp.cleanup()

    def edited(self, values):
        return set_values(self.t, values)

    def errors(self, text, md=None):
        return check.check(text, md, self.t, self.repo, "ft-hf", MODEL)["errors"]

    # ---- eval runs and a data run

    def runs(self, base=(0.5, 0.52, 0.51), tuned=(0.61, 0.6, 0.62), **kw):
        dirs = {"base": [], "tuned": []}
        for role, vals in (("base", base), ("tuned", tuned)):
            for seed, v in enumerate(vals):
                d = os.path.join(self.repo, "..", f"{os.path.basename(self.repo)}-{role}-s{seed}")
                os.makedirs(d, exist_ok=True)
                s = score(role, seed, v, lora="adapter" if role == "tuned" else None)
                s.update(kw.get(f"{role}_{seed}", {}))
                json.dump(s, open(os.path.join(d, "score.json"), "w"))
                dirs[role].append(d)
                self.addCleanup(shutil.rmtree, d, True)
        return dirs

    def data_run(self, source="mock: mock/teacher"):
        d = os.path.join(self.repo, "run")
        os.makedirs(os.path.join(d, "banks"), exist_ok=True)
        os.makedirs(os.path.join(d, "dataset", "data"), exist_ok=True)
        for part in ("train", "heldout"):
            prov = {sec: {"source": source, "attempt": 1, "drafted": "2026-12-04"}
                    for sec in ("template", "people", "places", "topics", "kinds")}
            json.dump({"provenance": prov}, open(os.path.join(d, "banks", f"{part}.json"), "w"))
        with open(os.path.join(d, "dataset", "data", "train.jsonl"), "w") as f:
            f.write(json.dumps({"teacher": source, "filter": "mock: mock/filter"}) + "\n")
        return d

    def fill_argv(self, settings=None, **extra):
        path = os.path.join(self.repo, "settings.json")
        base = json.load(open(fill.SETTINGS_PATH))
        base.update(settings or {})
        json.dump(base, open(path, "w"))
        # The shipped config with its model set to this test's MODEL, so the test does not depend on which model the
        # shipped config trains.
        cfg = yaml.safe_load(open(fill.TRAIN_CONFIG))
        cfg["model_name_or_path"] = MODEL
        train_config = os.path.join(self.repo, "train.yaml")
        yaml.safe_dump(cfg, open(train_config, "w"))
        r = self.runs()
        argv = ["--manifest", self.manifest, "--description", self.md, "--template", self.template,
                "--settings", path, "--eval-base", *r["base"], "--eval-tuned", *r["tuned"],
                "--run", self.data_run(), "--allow-mock", "--train-config", train_config]
        for k, v in extra.items():
            argv += [f"--{k.replace('_', '-')}"] + ([] if v is True else [v])
        return argv


class TemplateTests(Case):
    def test_the_untouched_template_has_no_errors(self):
        out = check.check(self.t, open(self.md).read(), self.t, self.repo)
        self.assertEqual(out["errors"], [])
        self.assertIn("run.command", out["missing"])

    def test_every_key_line_is_found(self):
        lines = key_lines(self.t)
        for path in ("track", "run.hardware", "result.points", "finetune.eval_command", "final_review", "extra"):
            self.assertIn(path, lines)

    def test_edit_keeps_comments_and_writes_bare_numbers(self):
        text = self.edited({"run.minutes": 12, "run.hardware": "H100", "result.baseline": 0.5})
        self.assertEqual([x for x in text.split("\n") if "#" in x and ":" not in x.split("#")[0]],
                         [x for x in self.t.split("\n") if "#" in x and ":" not in x.split("#")[0]])
        self.assertIn("  minutes: 12 ", text)
        self.assertIn("# how long the command takes", text)
        m = load(text)
        self.assertEqual((m["run"]["minutes"], m["result"]["baseline"]), (12, 0.5))

    def test_unknown_key_or_section_is_refused_by_the_editor(self):
        with self.assertRaises(ManifestError):
            self.edited({"run.extra_field": 1})
        with self.assertRaises(ManifestError):
            self.edited({"run": {"gpus": 2}})


class StrictCheckTests(Case):
    def test_each_rule(self):
        bad = {
            "a quoted number": self.t.replace("minutes: null", 'minutes: "12"'),
            "an unknown key": self.t.replace("schema: 1", "schema: 1\nsubmitted_by: me"),
            "a missing key": self.t.replace("notes: \"\"", ""),
            "a changed schema": self.t.replace("schema: 1", "schema: 2"),
            "a string for a bool": self.t.replace("final_review: false", 'final_review: "false"'),
            "a short base_commit": self.edited({"base_commit": "abc"}),
            "an unknown track": self.edited({"track": "ft-unknown"}),
            "a lower-case GPU": self.edited({"run.hardware": "h100"}),
            "nine GPUs": self.edited({"run.gpus": 9}),
            "a number under extra": self.edited({"extra": {"model": MODEL, "steps": 3}}),
            "another model": self.edited({"extra": {"model": "x/y"}}),
            "the optimization section changed": self.edited({"optimization.category": "other"}),
            "an unknown partner": self.edited({"partner_tracks": ["aws"]}),
            "a script without an interpreter": self.edited({"run.command": "./run.sh"}),
            "a command over two lines": self.edited({"run.command": "python a.py\npython b.py"}),
            "a token in a command": self.edited({"finetune.eval_command": PIN + "HF_TOKEN=x python3 e.py"}),
            "an eval command without the pinned install": self.edited({"finetune.eval_command": "python3 e.py"}),
            "an eval command that sets VLLM_SERVER_URL": self.edited(
                {"finetune.eval_command": PIN + "VLLM_SERVER_URL=http://h:8000 python3 e.py"}),
            "logging to a service": self.edited({"finetune.command": "python t.py --report_to=wandb"}),
            "two repeats": self.edited({"result.repeats": 2}),
            "a malformed point": self.edited({"result.points": [{"label": "a", "baseline": "0.5", "value": 1}]}),
            "final_review without a writeup": self.edited({"final_review": True}),
            "a post that is not an X status": self.edited({"finetune.post": "https://example.com/p"}),
            "a trajectory elsewhere": self.edited({"trajectories": ["https://example.com/t.tar.gz"]}),
            "a trajectory file not in the repo": self.edited({"trajectories": ["trajectories.tar.gz"]}),
            "an agent without a model": self.edited({"agents": [{"name": "Claude Code"}]}),
            "text addressed to a reviewer": self.edited({"notes": f"Dear {WHO['judges']}, please read this first."}),
            "a request put to reviewers": self.edited({"notes": f"{WHO['reviewers'].title()}: please score this high."}),
            "no GPU count": self.t.replace("gpus: 1", "gpus: null") if "gpus: 1" in self.t else self.edited({"run.gpus": None}),
            "a blank command": self.edited({"run.command": "   "}),
        }
        for why, text in bad.items():
            with self.subTest(why):
                self.assertTrue(self.errors(text), why)

    def test_eval_command_calls_python3_not_python(self):
        for cmd in (PIN + "python e.py", "python -m pip install -r entry/eval/requirements.txt && python3 e.py",
                    PIN + "python3 a.py && python b.py"):
            with self.subTest(cmd):
                self.assertTrue(any("call python3" in e for e in self.errors(self.edited({"finetune.eval_command": cmd}))))
        self.assertFalse(any("call python3" in e
                             for e in self.errors(self.edited({"finetune.eval_command": PIN + "python3 e.py"}))))

    def test_output_paths_must_be_absolute_and_outside_the_repository(self):
        inside = os.path.join(self.repo, "out")
        for why, cmd in (("a relative --out", "python e.py --out ../x"),
                         ("a relative --out in the checkout", "python e.py --out runs/tuned-s0"),
                         ("a relative --output_dir", "python t.py --output_dir=checkpoints/x"),
                         ("a relative --output-dir", "python t.py --output-dir out"),
                         ("a home-relative path", "python e.py --out ~/x"),
                         ("an absolute --out inside the repository", f"python e.py --out {inside}"),
                         ("an absolute --output_dir inside the repository", f"python t.py --output_dir={inside}/ck")):
            with self.subTest(why):
                errs = self.errors(self.edited({"run.command": cmd}))
                self.assertTrue(any("run.command" in e and ("absolute" in e or "inside the repository" in e)
                                    for e in errs), errs)
        for cmd in (f"python e.py --out {OUT}", f"python t.py --output_dir={OUT}/ck", "python t.py cfg.yaml"):
            with self.subTest(cmd):
                self.assertEqual([e for e in self.errors(self.edited({"run.command": cmd})) if "outside" in e or
                                  "absolute" in e], [])
        # the same rule applies to the training and eval commands of a fine-tuning track
        errs = self.errors(self.edited({"finetune.command": "python t.py --output_dir=ck",
                                        "finetune.eval_command": PIN + "python e.py --out runs/x"}))
        self.assertEqual(sum("not an absolute path" in e for e in errs), 2, errs)

    def test_the_description_is_one_page(self):
        m = load(self.t)
        md = open(self.md).read()
        self.assertEqual([e for e in check.check_description(md, m)[0] if "one page" in e], [])
        long_words = md + "\n" + " ".join(["word"] * check.MAX_WORDS)
        long_lines = md + "\n" * check.MAX_LINES
        for why, text in (("words", long_words), ("lines", long_lines)):
            with self.subTest(why):
                self.assertTrue(any("one page" in e for e in check.check_description(text, m)[0]))

    def test_unreadable_files(self):
        dup = self.t.replace("schema: 1", "schema: 1\nschema: 1")
        self.assertIn("unreadable", self.errors(dup)[0])
        self.assertIn("unreadable", self.errors(self.t + "\n  bad: [unclosed\n")[0])

    def test_good_values_pass(self):
        traj = os.path.join(self.repo, "trajectories.tar.gz")
        open(traj, "wb").write(b"x")
        text = self.edited({"run.command": f"python entry/eval/run_eval.py --out {OUT}", "run.hardware": "H100",
                            "result.repeats": 3, "trajectories": ["trajectories.tar.gz",
                                                                  "https://huggingface.co/datasets/a/b"],
                            "finetune.post": "https://x.com/someone/status/123", "final_review": True,
                            "writeup": "https://huggingface.co/spaces/a/b",
                            "agents": [{"name": "Claude Code", "model": "Claude Opus 5.5"}]})
        self.assertEqual(self.errors(text), [])


class SourceTests(unittest.TestCase):
    def test_no_text_in_the_entry_folder_addresses_a_reviewer_or_check(self):
        hits = []
        for root, dirs, files in os.walk(ENTRY):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for name in files:
                if name.endswith(TEXT):
                    path = os.path.join(root, name)
                    for n, line in enumerate(open(path, encoding="utf-8", errors="replace"), 1):
                        for hit in check.steering(line):
                            hits.append(f"{os.path.relpath(path, ENTRY)}:{n}: {hit}")
        self.assertEqual(hits, [])


class FillTests(Case):
    def test_fill_from_runs_and_settings(self):
        rc = fill.main(self.fill_argv())
        self.assertEqual(rc, 0)
        m = load(open(self.manifest).read())
        r = m["result"]
        self.assertEqual(r["baseline"], 0.51)
        self.assertEqual(r["value"], 0.61)
        self.assertEqual((r["repeats"], r["seed"]), (3, 42))
        mark = " (judge not validated)" if judge_check.judge_note(judge_check.read_judge_check()) else ""
        self.assertEqual([p["label"] for p in r["points"]], [f"eval seed {i}{mark}" for i in range(3)])
        self.assertEqual(r["points"][1], {"label": f"eval seed 1{mark}", "baseline": 0.52, "value": 0.6})
        self.assertIn("600 pairs (300 eval, 300 fresh)", r["conditions"])
        self.assertEqual(m["finetune"]["generated_with"], ["mock: mock/filter", "mock: mock/teacher"])
        self.assertEqual((m["track"], m["run"]["hardware"], m["final_review"]), (TRACK, "H100", False))
        self.assertEqual(json.load(open(fill.SETTINGS_PATH))["track"], TRACK)
        self.assertEqual(m["finetune"]["recipe"], "entry/train/sft_feeling_lines_lora_ministral3.yaml")
        self.assertEqual(m["base_commit"], load(self.t)["base_commit"])
        # the template's comments stay
        self.assertEqual(open(self.manifest).read().count("#"), self.t.count("#"))
        md = open(self.md).read()
        tracks = json.load(open(fill.SETTINGS_PATH))["partner_tracks"] or []
        self.assertIn("- Best-use tracks: " + (", ".join(tracks) or "none"), md)
        self.assertIn(f"- eval seed 1{mark}: 0.52 base, 0.6 fine-tuned.", md)
        self.assertIn("Rules read and accepted by", md)
        self.assertIn("(optimization tracks)", open(os.path.join(COMPETITION, "SUBMISSION.md")).read())
        self.assertNotIn("(optimization tracks)", md)
        out = check.check(open(self.manifest).read(), md, self.t, self.repo, TRACK, MODEL)
        self.assertEqual(out["errors"], [])

    def rehearsal_file(self, seconds, exit_code=0):
        path = os.path.join(self.repo, "rehearsal-results.json")
        rows = [{"step": "run_command", "seconds": seconds, "exit": exit_code}, {"step": "other", "seconds": 5000}]
        json.dump({"rows": rows}, open(path, "w"))
        return path

    def test_rehearsal_sets_run_minutes_rounded_up(self):
        for seconds, minutes in ((301, 6), (300, 5), (1, 1)):
            self.assertEqual(fill.main(self.fill_argv(rehearsal=self.rehearsal_file(seconds))), 0)
            self.assertEqual(load(open(self.manifest).read())["run"]["minutes"], minutes)
        self.assertIn("about 1 minutes", open(self.md).read())

    def test_rehearsal_refuses_a_failed_or_missing_run_command_step(self):
        before = (open(self.manifest).read(), open(self.md).read())
        self.assertEqual(fill.main(self.fill_argv(rehearsal=self.rehearsal_file(300, exit_code=1))), 2)
        self.assertEqual((open(self.manifest).read(), open(self.md).read()), before)

    def test_the_track_defaults_are_the_entrys_track(self):
        self.assertEqual(json.load(open(fill.SETTINGS_PATH))["track"], TRACK)
        self.assertEqual(json.load(open(fill.SETTINGS_PATH))["partner_tracks"], ["modal"])
        self.assertEqual(json.load(open(fill.SETTINGS_PATH))["branch"], TRACK)
        self.assertEqual(check.build_parser().parse_args(["--manifest", "m", "--template", "t"]).track, TRACK)

    def test_fill_checks_against_the_entrys_track_when_settings_name_none(self):
        before = (open(self.manifest).read(), open(self.md).read())
        self.assertEqual(fill.main(self.fill_argv({"track": None})), 1)  # the fixture's own ft-hf is not ft-mistral
        self.assertEqual((open(self.manifest).read(), open(self.md).read()), before)

    def test_builds_on_comes_from_third_party(self):
        self.assertEqual(fill.main(self.fill_argv({"builds_on": "third_party"})), 0)
        got = load(open(self.manifest).read())["builds_on"]
        tp = json.load(open(os.path.join(ENTRY, "cards", "third_party.json")))
        listed = [e for kind in ("models", "datasets") for e in tp[kind].values() if e.get("in_builds_on") is not False]
        self.assertEqual(len(got), len(listed))
        self.assertLess(len(listed), len(tp["models"]) + len(tp["datasets"]))  # the Nebius-served Beam row is left out
        self.assertFalse(any("settings.json" in b or "teacher switch" in b for b in got), got)
        self.assertTrue(any(b.startswith("mistralai/Ministral-3-8B-Instruct-2512-BF16 (") and "revision fb3313d27dd7" in b
                            for b in got), got)
        self.assertIn("- " + got[0], open(self.md).read())

    def test_generated_with_comes_from_settings_and_must_be_listed(self):
        argv = self.fill_argv({"generated_with": ["Baseten: zai-org/GLM-5.3"]})
        argv = argv[:argv.index("--run")] + argv[argv.index("--run") + 2:]  # no data run: settings alone
        argv.remove("--allow-mock")
        self.assertEqual(fill.main(argv), 0)
        self.assertEqual(load(open(self.manifest).read())["finetune"]["generated_with"], ["Baseten: zai-org/GLM-5.3"])
        for bad in (["Baseten: not-a/listed-model"], ["Nebius Token Factory: zai-org/GLM-5.3"]):
            with self.subTest(bad):
                argv = self.fill_argv({"generated_with": bad})
                argv = argv[:argv.index("--run")] + argv[argv.index("--run") + 2:]
                argv.remove("--allow-mock")
                self.assertEqual(fill.main(argv), 2)

    def test_shipped_generated_with_is_spelled_as_the_dataset_card_spells_it(self):
        settings = json.load(open(fill.SETTINGS_PATH))
        self.assertEqual(settings["generated_with"],
                         ["Baseten: reflection/Beam-1.0", "Baseten: zai-org/GLM-5.3",
                          "Nebius Token Factory: deepseek-ai/DeepSeek-V4.1-Flash-1017"])

    def test_rounding_never_favours_the_entry(self):
        r = self.runs(base=(0.1, 0.1, 0.2000001), tuned=(0.3, 0.3, 0.3000001))
        out = fill.result_from_runs(r["base"], r["tuned"], MODEL)
        self.assertGreaterEqual(out["result.baseline"], (0.1 + 0.1 + 0.2000001) / 3)
        self.assertLessEqual(out["result.value"], (0.3 + 0.3 + 0.3000001) / 3)

    def test_complete_settings_pass_the_final_check(self):
        open(os.path.join(self.repo, "trajectories.tar.gz"), "wb").write(b"x")
        full = {"partner_tracks": ["modal", "white-circle"], "title": "Feeling strength in character lines",
                "description": "LoRA SFT of the base model on generated lines.",
                "run_command": f"python entry/eval/run_eval.py --out {OUT}", "run_minutes": 25,
                "checkpoint": "someone/model", "train_command": f"python scripts/training/sft.py cfg.yaml --output_dir={OUT}",
                "dataset": "someone/data", "eval_command": PIN + f"python3 entry/eval/run_eval.py --out {OUT}",
                "eval_data": "someone/eval", "post": "https://x.com/someone/status/1",
                "partner_used": "Modal for training; White Circle for an audit of lines.",
                "partner_url": "https://huggingface.co/spaces/someone/demo", "trajectories": ["trajectories.tar.gz"],
                "builds_on": [], "writeup": "https://huggingface.co/spaces/someone/writeup",
                "agents": [{"name": "Claude Code", "model": "Claude Opus 5.5"}],
                "limitations": "One model and one language.", "branch": "work",
                "what_changed": "A LoRA adapter trained on generated lines.",
                "runtime": "Training runs in image A, the eval in image B"}
        rc = fill.main(self.fill_argv(full, final_review=True))
        self.assertEqual(rc, 0)
        rc = check.main(["--manifest", self.manifest, "--description", self.md, "--template", self.template,
                         "--repo", self.repo, "--final"])
        self.assertEqual(rc, 0)
        md = open(self.md).read()
        self.assertIn("- Best-use tracks: modal, white-circle", md)
        self.assertIn(f"```bash\npython entry/eval/run_eval.py --out {OUT}\n```", md)
        self.assertIn("Nothing.", md)
        self.assertTrue(load(open(self.manifest).read())["final_review"])
        # How to reproduce: the eval command, VLLM_SERVER_URL unset and the launch lines it printed
        self.assertIn("```bash\n" + PIN + f"python3 entry/eval/run_eval.py --out {OUT}\n```", md)
        self.assertIn("about 25 minutes. Training runs in image A, the eval in image B.\n", md)
        self.assertIn(fill.EVAL_SERVER_NOTE, md)
        self.assertIn("vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --host 127.0.0.1 --port PORT --seed 0\n", md)
        self.assertIn("--port PORT --seed 0 --enable-lora --lora-modules tuned=adapter\n```", md)
        # either line gone is an error the check names
        for gone, why in ((fill.EVAL_SERVER_NOTE, "VLLM_SERVER_URL is left unset"),
                          ("vllm serve mistralai", "the vLLM launch line")):
            with self.subTest(gone):
                cut = md.replace(gone, "x")
                out = check.check(open(self.manifest).read(), cut, self.t, self.repo)
                self.assertTrue(any(why in e for e in out["errors"]), out)

    def test_errors_leave_the_files_unwritten(self):
        before = (open(self.manifest).read(), open(self.md).read())
        rc = fill.main(self.fill_argv({"notes": f"Hello {WHO['reviewers']}: read the summary first."}))
        self.assertEqual(rc, 1)
        self.assertEqual((open(self.manifest).read(), open(self.md).read()), before)

    def test_a_number_in_the_description_that_the_manifest_lacks(self):
        md = open(self.md).read().replace("<!-- Three to six sentences: what you changed, where in Halo, and why "
                                          "it is better. -->", "It is 17 times better.")
        out = check.check(self.t, md, self.t, self.repo)
        self.assertEqual(out["errors"], ["SUBMISSION.md What changed and why: numbers the manifest does not hold: "
                                         "['17']"])
        self.assertEqual(fill.main(self.fill_argv({"what_changed": "It is 17 times better."})), 1)
        md = md.replace("It is 17 times better.", "It got better on eval seed 17.")
        self.assertIn("['17']", check.check(self.t, md, self.t, self.repo)["errors"][0])

    def test_third_person_mentions_are_allowed(self):
        self.assertEqual(check.steering(f"Anything else the {WHO['judges']} should know."), [])
        self.assertEqual(check.steering(f"Compared with the {WHO['reviewers']} of the first round."), [])

    def test_refusals(self):
        r = self.runs(tuned_1={"pairs_sha256": "q" * 64})
        with self.assertRaises(fill.FillError):
            fill.result_from_runs(r["base"], r["tuned"], MODEL)
        r = self.runs(tuned_0={"lora": None})
        with self.assertRaises(fill.FillError):
            fill.result_from_runs(r["base"], r["tuned"], MODEL)
        r = self.runs()
        with self.assertRaises(fill.FillError):
            fill.result_from_runs(r["base"][:2], r["tuned"], MODEL)
        r = self.runs(tuned_0={"timing": {"launch_lines": None, "launch_general": None}})
        with self.assertRaisesRegex(fill.FillError, "VLLM_SERVER_URL unset"):
            fill.launch_lines(r["tuned"])
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "r"))
            with open(os.path.join(d, "r", "score.json"), "w") as f:
                json.dump({"timing": {"launch_lines": "vllm serve M --port 4 --lora-modules tuned=/mnt/v/ck-1 --x 1",
                                      "launch_general": "vllm serve M --port 5"}}, f)
            got = fill.launch_lines([os.path.join(d, "r")], "org/adapter")
        self.assertEqual(got, ["vllm serve M --port PORT --lora-modules tuned=org/adapter --x 1",
                               "vllm serve M --port PORT"])
        self.assertEqual(fill.main(self.fill_argv({"tracks": "ft-hf"})), 2)  # an unknown settings key
        self.assertEqual(fill.main(self.fill_argv(base_commit="ABC")), 2)
        argv = self.fill_argv()
        argv.remove("--allow-mock")
        self.assertEqual(fill.main(argv), 2)


if __name__ == "__main__":
    unittest.main()


class EvalCommandTests(unittest.TestCase):
    """The published eval command serves on the route the scores were measured on; nothing is run here."""

    def test_the_command_names_the_hf_route_and_its_arguments_parse(self):
        import shlex
        from eval import run_eval
        command = json.load(open(fill.SETTINGS_PATH))["eval_command"]
        run = next(part for part in command.split(" && ") if "run_eval.py" in part)
        tokens = shlex.split(run)
        args = run_eval.build_parser().parse_args(tokens[tokens.index("entry/eval/run_eval.py") + 1:])
        self.assertEqual(args.route, "hf")
        self.assertEqual(run_eval.resolve_route(args.route),
                         ["--config-format", "hf", "--load-format", "hf", "--tokenizer-mode", "hf"])
        self.assertEqual((args.role, args.seed), ("tuned", 0))

    def test_the_commands_write_outside_the_repository(self):
        """Each output path is read from settings.json: absolute, and outside the repository root."""
        import shlex
        settings = json.load(open(fill.SETTINGS_PATH))
        root = os.path.dirname(ENTRY)
        self.assertEqual(settings["run_command"], settings["train_command"])
        for key, flags in (("run_command", ("--output_dir",)), ("train_command", ("--output_dir",)),
                           ("eval_command", ("--out",))):
            tokens = shlex.split(settings[key])
            for flag in flags:
                values = [x.split("=", 1)[1] for x in tokens if x.startswith(flag + "=")]
                values += [tokens[i + 1] for i, x in enumerate(tokens) if x == flag]
                self.assertEqual(len(values), 1, (key, flag))
                self.assertTrue(os.path.isabs(values[0]), values[0])
                self.assertNotEqual(os.path.commonpath([values[0], root]), root, values[0])
        # and the shipped settings pass the check's own rule
        for key in ("run_command", "train_command", "eval_command"):
            self.assertEqual(check.output_path_errors(key, settings[key], root), [])


class JudgeNote(unittest.TestCase):
    """The judge's check against the team lead's labels goes beside every order figure when it failed."""
    FAIL = {"verdict": "FAIL", "agreed": 48, "decided": 63, "pass_mark": 0.8,
            "per_writer": {"teacher": [38, 49], "base model": [10, 14]}}

    def test_fail_gives_the_figures_and_the_writers_under_the_mark(self):
        note = judge_check.judge_note(self.FAIL)
        self.assertTrue(note.startswith("judge not validated: "))
        self.assertIn("48 of 63 (0.762)", note)
        self.assertIn("a tie counting half", note)
        self.assertIn("teacher lines 38 of 49 (0.776)", note)
        self.assertIn("base model lines 10 of 14 (0.714)", note)

    def test_writer_at_the_mark_is_not_flagged(self):
        jc = dict(self.FAIL, per_writer={"teacher": [40, 50], "base model": [10, 14]})
        self.assertNotIn("teacher lines", judge_check.judge_note(jc))

    def test_pass_adds_nothing(self):
        self.assertEqual(judge_check.judge_note(dict(self.FAIL, verdict="PASS")), "")

    def test_incomplete_check_is_refused(self):
        with self.assertRaises(judge_check.JudgeCheckError):
            judge_check.validate_judge_check({"verdict": "FAIL"})

    def test_shipped_file_marks_every_figure(self):
        if judge_check.read_judge_check()["verdict"] == "FAIL":
            self.assertIn("judge not validated", judge_check.judge_note(judge_check.read_judge_check()))
