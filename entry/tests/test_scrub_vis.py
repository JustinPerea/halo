"""tools/scrub_vis.py on synthetic stand-ins, with the pinned tools it imports; no real name or path appears here."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ENTRY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENTRY, "tools"))
import scrub_vis as sv  # noqa: E402

TOOLS = sv.DEFAULT_TOOLS
HAVE_TOOLS = all(os.path.isfile(os.path.join(TOOLS, n)) for n in (*sv.PINNED, "scrub-pin.json", "seeds.json", "check_entry_public.txt"))
OWNER = "Zed Zeroson"
KEPT = ("Zed Zeroson", "Zed", "Zeroson", "ZedZeroson")
FORBIDDEN, PRIVATE, LOCAL = "zzforbidzz", "qqprivateqq", "localdetailxx"
EMAIL = "someone" + "@" + "mail" + ".example"
HOME_PATH = "/" + "Users" + "/" + "nobody" + "/work"
KEY = "hf_" + "a" * 24
CHECKER_STRING = "town" + "-that-" + "remembers"
SOURCE_LINES = 5
ACCOUNT = "-".join(("abcdefab", "cdef", "abcd", "efab", "cdefabcdefab"))
ORG = ACCOUNT.replace("a", "f")
DIGEST = "ab" * 32
BRIDGE = "cse_" + "Q" * 24
BETA = "zzbeta-" + "2025-04-20"


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def fake_runner(argv):
    if argv[0] == "gitleaks":
        write(argv[argv.index("--report-path") + 1], "[]")
        return 0, "", ""
    return sv.run_process(argv)


def no_findings(folder, image):
    return []


def transcript(text_per_record):
    records = [{"type": "user", "uuid": "u1", "message": {"role": "user", "content": text_per_record}},
               {"type": "assistant", "uuid": "a1", "message": {"role": "assistant", "content": [{"type": "text", "text": text_per_record}]}}]
    return "\n".join(json.dumps(r) for r in records) + "\n\n" + json.dumps(records[0]) + "\n" + json.dumps(records[1]) + "\n"


STAND_INS = (f"a {FORBIDDEN} and {PRIVATE} and {LOCAL}; mail {EMAIL}; at {HOME_PATH}; key {KEY}; "
             f"in {CHECKER_STRING}; owner forms {' | '.join(KEPT)} | zedzeroson | ZED ZEROSON")


@unittest.skipUnless(HAVE_TOOLS, "the pinned tools are not in the cache")
class ScrubCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t = self.tmp.name
        self.src = os.path.join(self.t, "session")
        write(os.path.join(self.src, "main.jsonl"), transcript(STAND_INS))
        write(os.path.join(self.src, "sub", "agent.jsonl"), transcript("plain words " * 40))
        self.lists = {"--names": write(os.path.join(self.t, "names.txt"), FORBIDDEN + "\n"),
                      "--private-names": write(os.path.join(self.t, "private.txt"), PRIVATE + "\n\n"),
                      "--local-patterns": write(os.path.join(self.t, "local.txt"), LOCAL + "\n")}

    def argv(self, owner, out=None, **extra):
        a = ["--src", self.src, "--out", out or os.path.join(self.t, "out"), "--owner", owner, "--owner-name", OWNER,
             "--tools", TOOLS]
        for k, v in {**self.lists, **extra}.items():
            a += [k, str(v)]
        return a

    def run_main(self, owner="keep", **extra):
        out = os.path.join(self.t, "out")
        code = sv.main(self.argv(owner, out, **extra), fake_runner, no_findings)
        return code, out

    def output_text(self, out):
        folder = os.path.join(out, "trajectories")
        parts = []
        for root, _, files in os.walk(folder):
            for fn in files:
                with open(os.path.join(root, fn), encoding="utf-8") as f:
                    parts.append(f.read())
        return "\n".join(parts)


class RuleTests(ScrubCase):
    def test_every_stand_in_is_replaced_by_a_marker(self):
        code, out = self.run_main()
        text = self.output_text(out)
        for gone in (FORBIDDEN, PRIVATE, LOCAL, EMAIL, HOME_PATH, KEY, CHECKER_STRING, "zedzeroson"):
            self.assertNotIn(gone, text)
        for marker in ("[removed: name]", "[removed: local detail]", "[removed: email]", "[removed: private-string]",
                       "[removed: owner name]"):
            self.assertIn(marker, text)
        self.assertEqual(code, 0)

    def test_owner_name_is_kept_in_its_exact_forms_and_other_casings_go(self):
        _, out = self.run_main("keep")
        text = self.output_text(out)
        for form in KEPT:
            self.assertIn(form, text)
        self.assertNotIn("ZED ZEROSON", text)
        self.assertNotIn("zedzeroson", text)

    def test_replace_mode_removes_every_form(self):
        code, out = self.run_main("replace")
        text = self.output_text(out)
        for form in (*KEPT, "ZED ZEROSON"):
            self.assertNotIn(form, text)
        with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual(report["scans"]["owner_kept"], 0)
        self.assertEqual(code, 0)

    def test_output_lines_are_json_and_line_counts_equal_the_source(self):
        _, out = self.run_main()
        folder = os.path.join(out, "trajectories")
        for root, _, files in os.walk(folder):
            for fn in files:
                with open(os.path.join(root, fn), encoding="utf-8") as f:
                    lines = f.read().split("\n")
                self.assertEqual(len(lines) - 1, SOURCE_LINES)
                for line in lines:
                    if line:
                        json.loads(line)
        with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
            self.assertTrue(json.load(f)["lines_equal"])

    def test_report_holds_counts_and_no_matched_text(self):
        _, out = self.run_main()
        with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
            raw = f.read()
        for secret in (FORBIDDEN, PRIVATE, LOCAL, EMAIL, KEY, "Zeroson", HOME_PATH):
            self.assertNotIn(secret, raw)
        report = json.loads(raw)
        bad = {k: v for k, v in report["scans"].items() if k != "owner_kept" and v}
        self.assertEqual(bad, {})
        self.assertGreater(report["scans"]["owner_kept"], 0)
        self.assertGreater(report["removals"]["name"], 0)

    def test_a_planted_leftover_makes_a_scan_count_nonzero(self):
        _, out = self.run_main()
        planted = os.path.join(out, "trajectories", "main.jsonl")
        with open(planted, "a", encoding="utf-8") as f:
            f.write(json.dumps({"x": FORBIDDEN}) + "\n")
        pinned, check = sv.load_pinned(TOOLS)
        rules = sv.Rules(check, [FORBIDDEN], [PRIVATE], [LOCAL], os.path.join(TOOLS, "seeds.json"),
                         os.path.join(TOOLS, "check_entry_public.txt"), OWNER, "keep")
        scans = sv.scan_output(pinned, check, rules, TOOLS, Path(out, "trajectories"), OWNER, fake_runner,
                               no_findings, "image", os.path.join(self.t, "gl.json"))
        self.assertEqual(scans["forbidden_names"], 1)


class RecordTests(ScrubCase):
    def metadata_source(self):
        records = [{"type": "user", "uuid": "u1", "sessionId": "s1", "message": {"role": "user", "content": f"seat {ACCOUNT}"}},
                   {"type": "bridge-session", "sessionId": "s1", "ownerAccountUuid": ACCOUNT, "ownerOrganizationUuid": ORG,
                    "bridgeSessionId": BRIDGE},
                   {"type": "api-request", "sessionId": "s1", "agentId": "g1", "account": DIGEST, "params": {"betas": [BETA]}},
                   {"type": "never-seen", "sessionId": "s1", "payload": "unlisted words"}]
        write(os.path.join(self.src, "main.jsonl"), "\n".join(json.dumps(r) for r in records) + "\n")
        return len(records)

    def test_a_record_type_the_pinned_scrub_does_not_handle_keeps_only_its_structural_keys(self):
        count = self.metadata_source()
        code, out = self.run_main()
        with open(os.path.join(out, "trajectories", "session", "main.jsonl"), encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        self.assertEqual(len(rows), count)
        text = json.dumps(rows)
        for gone in (ACCOUNT, ORG, DIGEST, BRIDGE, BETA, "unlisted words"):
            self.assertNotIn(gone, text)
        self.assertEqual([r["type"] for r in rows], ["user", "bridge-session", "api-request", "never-seen"])
        self.assertEqual(rows[2]["agentId"], "g1")
        self.assertEqual(rows[1]["sessionId"], "s1")
        with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual(report["scans"]["account_ids"], 0)
        self.assertEqual(report["removals"]["metadata:bridge-session"], 1)
        self.assertEqual(code, 0)

    def test_an_account_id_in_conversation_text_is_removed(self):
        self.metadata_source()
        _, out = self.run_main()
        text = self.output_text(out)
        self.assertIn("seat [removed: account id]", text)

    def test_a_planted_account_id_makes_its_scan_count_nonzero(self):
        _, out = self.run_main()
        with open(os.path.join(out, "trajectories", "main.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"x": ACCOUNT}) + "\n")
        pinned, check = sv.load_pinned(TOOLS)
        rules = sv.Rules(check, [FORBIDDEN], [PRIVATE], [LOCAL], os.path.join(TOOLS, "seeds.json"),
                         os.path.join(TOOLS, "check_entry_public.txt"), OWNER, "keep", frozenset({ACCOUNT}))
        scans = sv.scan_output(pinned, check, rules, TOOLS, Path(out, "trajectories"), OWNER, fake_runner,
                               no_findings, "image", os.path.join(self.t, "gl.json"))
        self.assertEqual(scans["account_ids"], 1)

    def test_a_long_base64_run_is_removed_before_the_name_rules_run(self):
        payload = "A" * 3000 + FORBIDDEN + "B" * 3000
        short = "QUJD" * 25
        records = [{"type": "user", "uuid": "u1", "message": {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": payload}},
            {"type": "text", "text": short}]}}]
        write(os.path.join(self.src, "main.jsonl"), json.dumps(records[0]) + "\n")
        code, out = self.run_main()
        with open(os.path.join(out, "trajectories", "session", "main.jsonl"), encoding="utf-8") as f:
            row = json.loads(f.readline())
        image, text = row["message"]["content"]
        self.assertEqual(image["source"]["data"], "[removed: opaque data]")
        self.assertEqual(image["source"]["media_type"], "image/png")
        self.assertEqual(text["text"], short)
        with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual(report["removals"]["opaque data"], 1)
        self.assertEqual(code, 0)


class EncodedViewTests(ScrubCase):
    """The pinned checker reads each line as written, escapes included; the copies must read 0 in that view."""

    def scan(self, records):
        write(os.path.join(self.src, "main.jsonl"), "\n".join(json.dumps(r) for r in records) + "\n")
        code, out = self.run_main()
        with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
            report = json.load(f)
        with open(os.path.join(out, "trajectories", "session", "main.jsonl"), encoding="utf-8") as f:
            return code, report, [json.loads(line) for line in f]

    def test_an_email_shape_made_by_an_escape_is_removed(self):
        decorators = "def f():\n" + "@" + "app" + ".route\n\t" + "@" + "unit" + ".skip"
        code, report, _ = self.scan([{"type": "user", "uuid": "u1", "message": {"role": "user", "content": decorators}}])
        self.assertEqual((report["scans"]["checker_pass_b"], report["scans"]["checker_pass_a_other"]), (0, 0))
        self.assertEqual(code, 0)

    def test_a_drive_path_made_by_an_escape_is_removed(self):
        quoted = 'see "C:' + '/Users" there'
        code, report, _ = self.scan([{"type": "user", "uuid": "u1", "message": {"role": "user", "content": quoted}}])
        self.assertEqual(report["scans"]["checker_pass_b"], 0)
        self.assertEqual(code, 0)

    def test_an_all_digit_colour_goes_on_a_line_with_a_board_word_and_stays_on_one_without(self):
        colour = "#" + "123456"
        code, report, rows = self.scan([
            {"type": "user", "uuid": "u1", "message": {"role": "user", "content": f"fill {colour}"}},
            {"type": "attachment", "uuid": "u2", "attachment": {"type": "file", "content": f"fill {colour}"}}])
        self.assertNotIn(colour, json.dumps(rows[0]))
        self.assertIn(colour, json.dumps(rows[1]))
        self.assertEqual(report["scans"]["checker_pass_b"], 0)
        self.assertEqual(code, 0)


class GitleaksTests(ScrubCase):
    def hit_runner(self, argv):
        if argv[0] == "gitleaks":
            hit = {"RuleID": "generic-api-key", "File": os.path.join(self.t, "out", "trajectories", "main.jsonl"), "StartLine": 2}
            write(argv[argv.index("--report-path") + 1], json.dumps([hit]))
            return 0, "", ""
        return sv.run_process(argv)

    def test_a_gitleaks_hit_counts_until_a_person_records_it_as_read(self):
        out = os.path.join(self.t, "out")
        self.assertEqual(sv.main(self.argv("keep", out), self.hit_runner, no_findings), 1)
        with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["scans"]["gitleaks_unreviewed"], 1)
        out2 = os.path.join(self.t, "out2")
        code = sv.main(self.argv("keep", out2, **{"--gitleaks-reviewed": "generic-api-key:main.jsonl:2"}), self.hit_runner, no_findings)
        self.assertEqual(code, 0)
        with open(os.path.join(out2, "report.json"), encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual(report["scans"]["gitleaks_unreviewed"], 0)
        self.assertEqual(report["gitleaks_reviewed"], ["generic-api-key:main.jsonl:2"])


class SplitTests(ScrubCase):
    def test_a_file_over_the_limit_splits_at_line_boundaries(self):
        code, out = self.run_main(**{"--max-bytes": 900})
        folder = os.path.join(out, "trajectories")
        total, parts = 0, 0
        for root, _, files in os.walk(folder):
            for fn in files:
                path = os.path.join(root, fn)
                self.assertLessEqual(os.path.getsize(path), 900)
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        total += 1
                        if line.strip():
                            json.loads(line)
                parts += ".part" in fn
        self.assertGreater(parts, 2)
        self.assertEqual(total, 2 * SOURCE_LINES)
        with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
            self.assertTrue(json.load(f)["lines_equal"])
        self.assertEqual(code, 0)


class PinTests(ScrubCase):
    def test_a_changed_pinned_file_stops_the_run_before_any_transcript_is_read(self):
        tools = os.path.join(self.t, "tools")
        os.makedirs(tools)
        for name in (*sv.PINNED, "scrub-pin.json", "seeds.json", "check_entry_public.txt"):
            shutil.copy(os.path.join(TOOLS, name), tools)
        with open(os.path.join(tools, "check_entry.py"), "a", encoding="utf-8") as f:
            f.write("\n# changed\n")
        out = os.path.join(self.t, "pinned-out")
        code = sv.main(self.argv("keep", out, **{"--tools": tools}), fake_runner, no_findings)
        self.assertEqual(code, 2)
        self.assertFalse(os.path.exists(out))

    def test_a_missing_private_list_stops_the_run(self):
        code, _ = self.run_main(**{"--private-names": os.path.join(self.t, "absent.txt")})
        self.assertEqual(code, 2)

    def test_a_list_with_no_entry_is_refused(self):
        write(self.lists["--names"], "\n\n")
        code, _ = self.run_main()
        self.assertEqual(code, 2)

    def test_an_owner_choice_is_required(self):
        with self.assertRaises(SystemExit):
            sv.main(["--src", self.src, "--out", os.path.join(self.t, "o")])


class SourceTests(unittest.TestCase):
    def test_neither_the_module_nor_the_test_holds_a_string_the_pinned_checker_flags(self):
        if not HAVE_TOOLS:
            self.skipTest("the pinned tools are not in the cache")
        owner = subprocess.run(["git", "-C", ENTRY, "config", "user.name"], capture_output=True, text=True, check=False).stdout.strip()
        self.assertTrue(owner)
        with tempfile.TemporaryDirectory() as tmp:
            for rel in ("tools/scrub_vis.py", "tests/test_scrub_vis.py"):
                shutil.copy(os.path.join(ENTRY, rel), tmp)
            lines, _, findings, _ = sv.run_checker(sv.run_process, TOOLS, tmp, owner)
            self.assertEqual((findings, lines), (0, []))


if __name__ == "__main__":
    unittest.main()
