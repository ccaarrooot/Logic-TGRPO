from __future__ import annotations

import json

from ...api import chat


def get_response(prompt, model="gpt-5-mini", step_name=""):
    return chat(model, "You are an expert in operations research.", prompt)


def _extract_json(text, opening, expected):
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != opening:
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, expected):
            return value
    raise ValueError(f"No JSON {expected.__name__} found in the model response.")


def extract_json_from_end(text):
    return _extract_json(text, "{", dict)


def extract_list_from_end(text):
    return _extract_json(text, "[", list)


def shape_string_to_list(shape_string):
    if isinstance(shape_string, list):
        return shape_string
    # convert a string like "[N, M, K, 19]" to a list like ['N', 'M', 'K', 19]
    shape_string = shape_string.strip()
    shape_string = shape_string[1:-1]
    shape_list = shape_string.split(",")
    shape_list = [x.strip() for x in shape_list]
    shape_list = [int(x) if x.isdigit() else x for x in shape_list]
    if len(shape_list) == 1 and shape_list[0] == "":
        shape_list = []
    return shape_list


def extract_equal_sign_closed(text):
    ind_1 = text.find("=====")
    ind_2 = text.find("=====", ind_1 + 1)
    obj = text[ind_1 + 6 : ind_2].strip()
    return obj


class Logger:
    def __init__(self, file):
        self.file = file

    def log(self, text):
        with open(self.file, "a", encoding="utf-8") as f:
            f.write(text + "\n")

    def reset(self):
        with open(self.file, "w", encoding="utf-8") as f:
            f.write("")
