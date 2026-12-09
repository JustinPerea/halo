"""A failing judge check with fixed values, so a test never reads the shipped eval/judge_check.json for them."""
import json
import os

FAIL_CHECK = {"verdict": "FAIL", "agreed": 48, "decided": 63, "pass_mark": 0.8,
              "per_writer": {"teacher": [38, 49], "base model": [10, 14]}, "source": "a fixture"}


def passing(**over):
    return dict(FAIL_CHECK, verdict="PASS", agreed=55, decided=63, **over)


def write_check(folder: str, check: dict, name: str = "judge_check.json") -> str:
    path = os.path.join(folder, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(check, f)
    return path
