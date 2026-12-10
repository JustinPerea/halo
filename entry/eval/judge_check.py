"""The judge's validation status: the committed judge_check.json, its loader and the sentences built from it.

Every surface that names the judge's status reads it here. Imports nothing from this repository, so any
module may import it at the top.
"""
from __future__ import annotations

import json
import os

JUDGE_CHECK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "judge_check.json")
NOT_VALIDATED = "judge not validated"
VALIDATED = "judge validated"
KEYS = ("verdict", "agreed", "decided", "pass_mark", "per_writer", "source")


class JudgeCheckError(ValueError):
    pass


def validate_judge_check(check: dict) -> dict:
    """Returns check when it holds every key of KEYS and a verdict of PASS or FAIL; raises naming the keys it lacks."""
    if not isinstance(check, dict):
        raise JudgeCheckError("judge_check.json is not an object")
    missing = [k for k in KEYS if k not in check]
    if missing:
        raise JudgeCheckError(f"judge_check.json lacks {missing}")
    if check["verdict"] not in ("PASS", "FAIL"):
        raise JudgeCheckError("judge_check.json verdict must be PASS or FAIL")
    return check


def read_judge_check(path: str = JUDGE_CHECK_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return validate_judge_check(json.load(f))


def _share(agreed: float, decided: float) -> str:
    return f"{agreed:g} of {decided:g} ({agreed / decided:.3f})"


def _under_mark(check: dict) -> list:
    return [w for w, (a, n) in check["per_writer"].items() if a / n < check["pass_mark"]]


def judge_note(check: dict) -> str:
    """One clause for every order figure naming the judge's check against the team lead's labels; empty when the
    judge passed."""
    if check["verdict"] == "PASS":
        return ""
    out = (f"{NOT_VALIDATED}: against the team lead's labels the judge scored {_share(check['agreed'], check['decided'])} "
           f"on decided pairs, a tie counting half, under the pass mark of {check['pass_mark']:g}")
    flagged = [f"{w} lines {_share(*check['per_writer'][w])}" for w in _under_mark(check)]
    if flagged:
        out += f"; under {check['pass_mark']:g} by writer: {', '.join(flagged)}"
    return out


def judge_tag(check: dict) -> str:
    """The short status a figure or a legend row is tagged with."""
    return VALIDATED if check["verdict"] == "PASS" else NOT_VALIDATED


def judge_status(check: dict) -> str:
    """The clause written beside an order figure: judge_note when the judge failed, else the validated clause."""
    return judge_note(check) or (f"{VALIDATED}: against the team lead's labels it agreed on {check['agreed']:g} of "
                                 f"{check['decided']:g} decided pairs, pass mark {check['pass_mark']:g}")


def judge_limitation(check: dict) -> str:
    """The judge's sentence of the limitations text."""
    if check["verdict"] == "PASS":
        return (f"The eval's judge passed its check against the team lead's labels, agreeing on {check['agreed']:g} of "
                f"{check['decided']:g} decided pairs against a pass mark of {check['pass_mark']:g}.")
    out = (f"The eval's judge is not validated: against the team lead's labels it scored "
           f"{_share(check['agreed'], check['decided'])}, under the pass mark of {check['pass_mark']:g}")
    under = _under_mark(check)
    if under:
        out += ", and under it for " + ("both writers" if len(under) == len(check["per_writer"]) == 2
                                        else "every writer" if len(under) == len(check["per_writer"])
                                        else f"writer {', '.join(under)}")
    return out + "."


def judge_aside(check: dict) -> str:
    """The aside after "the eval's judge" in running text: ', which is not validated' for a failed judge."""
    return "" if check["verdict"] == "PASS" else ", which is not validated"
