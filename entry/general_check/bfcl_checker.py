# Copyright 2023 The Gorilla Authors (ShishirPatil/gorilla), Apache License 2.0.
# Ported from berkeley-function-call-leaderboard/bfcl_eval/eval_checker/ast_eval/ast_checker.py at commit
# 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8: the Python-language path of the "simple" and "multiple"
# categories, with the checks unchanged. Changes: the Java and JavaScript branches and the model-config
# lookup are removed (function names are mapped back to their dotted form before checking, so
# convert_func_name is the identity), and the result dicts keep only `valid` and `error`.
"""BFCL's AST checker for one function call, Python language."""
from __future__ import annotations

import re

PYTHON_TYPE_MAPPING = {
    "string": str,
    "integer": int,
    "float": float,
    "boolean": bool,
    "array": list,
    "tuple": list,
    "dict": dict,
    "any": str,
}
PYTHON_NESTED_TYPE_CHECK_LIST = ["array", "tuple"]


def find_description(func_descriptions, name):
    if isinstance(func_descriptions, list):
        for func_description in func_descriptions:
            if func_description["name"] == name:
                return func_description
        return None
    return func_descriptions


def get_possible_answer_type(possible_answer: list):
    for answer in possible_answer:
        if answer != "":  # optional parameter
            return type(answer)
    return None


def type_checker(param, value, possible_answer, expected_type_description, expected_type_converted, nested_type_converted):
    result = {"valid": True, "error": [], "is_variable": False}
    is_variable = False
    possible_answer_type = get_possible_answer_type(possible_answer)
    if possible_answer_type is not None and possible_answer_type != expected_type_converted:
        is_variable = True

    if type(value) == expected_type_converted:
        if nested_type_converted is None:
            result["is_variable"] = is_variable
            return result
        for possible_answer_item in possible_answer:
            flag = True
            if type(possible_answer_item) == list:
                for value_item in value:
                    checker_result = type_checker(param, value_item, possible_answer_item, str(nested_type_converted),
                                                  nested_type_converted, None)
                    if not checker_result["valid"]:
                        flag = False
                        break
            if flag:
                return {"valid": True, "error": [], "is_variable": is_variable}
        result["valid"] = False
        result["error"] = [f"Nested type checking failed for parameter {param!r}."]

    possible_answer_type = get_possible_answer_type(possible_answer)
    if possible_answer_type is not None and type(value) == possible_answer_type:
        result["is_variable"] = True
        return result

    result["valid"] = False
    result["error"].append(f"Incorrect type for parameter {param!r}: expected {expected_type_description}, got {type(value).__name__}.")
    return result


def standardize_string(input_string: str):
    """Drop spaces and ,./-_*^, lowercase, and turn single quotes into double quotes."""
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", input_string).lower().replace("'", '"')


def string_checker(param, model_output, possible_answer):
    standardized = [standardize_string(a) for a in possible_answer if type(a) == str]
    if standardize_string(model_output) not in standardized:
        return {"valid": False, "error": [f"Invalid value for parameter {param!r}: {model_output!r}."]}
    return {"valid": True, "error": []}


def list_checker(param, model_output, possible_answer):
    out = [standardize_string(v) if type(v) == str else v for v in model_output]
    answers = [[standardize_string(v) if type(v) == str else v for v in ans] for ans in possible_answer]
    if out not in answers:
        return {"valid": False, "error": [f"Invalid value for parameter {param!r}: {model_output!r}."]}
    return {"valid": True, "error": []}


def dict_checker(param, model_output, possible_answers):
    result = {"valid": False, "error": []}
    for possible_answer in possible_answers:
        if possible_answer == "":
            continue
        result = {"valid": False, "error": []}
        flag = True
        for key, value in model_output.items():
            if key not in possible_answer:
                result["error"].append(f"Unexpected dict key parameter: {key!r}.")
                flag = False
                break
            std_value = standardize_string(value) if type(value) == str else value
            std_answers = [standardize_string(a) if type(a) == str else a for a in possible_answer[key]]
            if std_value not in std_answers:
                result["error"].append(f"Invalid value for parameter {key!r}: {value!r}.")
                flag = False
                break
        for key, value in possible_answer.items():
            if key not in model_output and "" not in value:
                result["error"].append(f"Missing dict key parameter: {key!r}.")
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return result


def list_dict_checker(param, model_output, possible_answers):
    result = {"valid": False, "error": []}
    for answer in possible_answers:
        flag = True
        if len(model_output) != len(answer):
            result = {"valid": False, "error": ["Wrong number of dictionaries in the list."]}
            continue
        for i in range(len(model_output)):
            result = dict_checker(param, model_output[i], [answer[i]])
            if not result["valid"]:
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return result


def simple_function_checker(func_description: dict, model_output: dict, possible_answer: dict):
    possible_answer = list(possible_answer.values())[0]
    func_name = func_description["name"]
    param_details = func_description["parameters"]["properties"]
    required_params = func_description["parameters"]["required"]
    result = {"valid": True, "error": []}

    if func_name not in model_output:
        return {"valid": False, "error": [f"Function name {func_name!r} not found in model output."]}
    model_params = model_output[func_name]

    for param in required_params:
        if param not in model_params:
            return {"valid": False, "error": [f"Missing required parameter: {param!r}."]}

    for param, value in model_params.items():
        if param not in param_details or param not in possible_answer:
            return {"valid": False, "error": [f"Unexpected parameter: {param!r}."]}
        expected_type_description = param_details[param]["type"]
        nested_type_converted = None
        expected_type_converted = PYTHON_TYPE_MAPPING[expected_type_description]
        if expected_type_description in PYTHON_NESTED_TYPE_CHECK_LIST:
            nested_type_converted = PYTHON_TYPE_MAPPING[param_details[param]["items"]["type"]]

        if expected_type_description == "tuple" and type(value) == tuple:
            value = list(value)
        if expected_type_description == "float" and type(value) == int:
            value = float(value)

        type_check_result = type_checker(param, value, possible_answer[param], expected_type_description,
                                         expected_type_converted, nested_type_converted)
        if not type_check_result["valid"]:
            return {"valid": False, "error": type_check_result["error"]}
        if not type_check_result["is_variable"]:
            if expected_type_converted == dict:
                result = dict_checker(param, value, possible_answer[param])
                if not result["valid"]:
                    return result
                continue
            if expected_type_converted == list and nested_type_converted == dict:
                result = list_dict_checker(param, value, possible_answer[param])
                if not result["valid"]:
                    return result
                continue
            if expected_type_converted == str:
                result = string_checker(param, value, possible_answer[param])
                if not result["valid"]:
                    return result
                continue
            if expected_type_converted == list:
                result = list_checker(param, value, possible_answer[param])
                if not result["valid"]:
                    return result
                continue
        if value not in possible_answer[param]:
            return {"valid": False, "error": [f"Invalid value for parameter {param!r}: {value!r}."]}

    for param in possible_answer:
        if param not in model_params and "" not in possible_answer[param]:
            return {"valid": False, "error": [f"Optional parameter {param!r} not provided and not marked as optional."]}
    return result


def ast_check(func_descriptions: list, model_output: list, possible_answers: list, category: str):
    """model_output: [{function_name: {param: value}}], names in their original (dotted) form."""
    if len(model_output) != len(possible_answers):
        return {"valid": False, "error": ["Wrong number of functions."]}
    if category == "multiple":
        name = list(possible_answers[0].keys())[0]
        description = find_description(func_descriptions, name)
        return simple_function_checker(description, model_output[0], possible_answers[0])
    return simple_function_checker(func_descriptions[0], model_output[0], possible_answers[0])
