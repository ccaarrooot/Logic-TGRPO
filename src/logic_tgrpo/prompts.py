"""Prompts and the common generation output format."""

import re

SFT_INSTRUCTION = (
    "Below is an operations research question. Build a structured CG model in JSON "
    "with variables, objective, and constraints, each containing mathematical formulations "
    "only, together with the complete Python solution using gurobipy that appropriately "
    "addresses the question."
)
SYSTEM = (
    "You are an expert in operations research. Be concise in your reasoning and focus on key steps only. "
    "When reasoning, always close your thinking block with </think> before answering."
)
FORMAT_FIELDS = (
    "mathematical model",
    "decision variables",
    "objective function",
    "constraints",
    "python code solution using",
    "gurobipy",
)
THINK_CLOSE = "</think>"
CODE_FENCE = re.compile(r"```(?:python|py)[ \t]*\r?\n(.*?)```", re.IGNORECASE | re.DOTALL)


def sft_prompt(question):
    return f"### Instruction:\n{SFT_INSTRUCTION}\n\n### Input:\n{question}\n\n### Response:"


def rollout_prompt(tokenizer, question, *, prototype="", thinking=True):
    user = (
        "Below is an operations research question. Build a mathematical model and corresponding "
        "Python code using gurobipy that appropriately addresses the question.\n\n"
        f"Question: {question}\n\n"
    )
    if thinking:
        user += (
            "Use fewer than 5,000 tokens for reasoning. Begin with [PROTOTYPE: family], then "
            "define [VARIABLES] before [OBJECTIVE] and [CONSTRAINTS].\n"
        )
        if prototype:
            user += f"The source prototype for this training problem is {prototype}.\n"
    user += (
        "Response: Fill in the following format\n"
        "Mathematical Model: [YOUR ANSWER HERE]\n"
        "Decision Variables: [YOUR ANSWER HERE]\n"
        "Objective Function: [YOUR ANSWER HERE]\n"
        "Constraints: [YOUR ANSWER HERE]\n"
        "Python Code Solution Using gurobipy: [FENCED PYTHON CODE]\n"
        "Use a self-contained script. After confirming the solver found an optimal solution, "
        "print the numeric objective on a separate line as OBJECTIVE_VALUE: <number>."
    )
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
    if thinking and not prompt.rstrip().endswith("<think>"):
        prompt += "<think>\n"
    return prompt


def split_completion(text):
    thinking, delimiter, answer = text.partition(THINK_CLOSE)
    if delimiter:
        return thinking.removeprefix("<think>").strip(), answer.strip()
    return "", text.strip()


def extract_code(text):
    blocks = CODE_FENCE.findall(text)
    return blocks[-1].strip() if blocks else ""


def format_score(text):
    lowered = text.lower()
    return sum(field in lowered for field in FORMAT_FIELDS) / len(FORMAT_FIELDS)
