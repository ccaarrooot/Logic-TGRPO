"""Offline logic targets and the label-free Logic-TGRPO reward."""

import math
import re
from collections import Counter
from dataclasses import dataclass

from .data import number, target_answer
from .prompts import extract_code, format_score, split_completion

CATEGORY_PATTERNS = {
    "prototype": r"\[prototype(?:\s*:[^\]\n]*)?\]|\b(?:problem type|prototype)\b",
    "variables": r"\[(?:decision )?variables?\]|\b(?:decision|define|introduce) variables?\b",
    "objective": r"\[objectives?\]|\bobjective(?: function)?\b",
    "constraints": r"\[constraints?\]|\bconstraints?\b",
}
PROTOTYPE_LABEL = re.compile(r"\[prototype\s*:\s*([^\]\n]+)\]", re.IGNORECASE)
PASS_THRESHOLD = 1.6
FAIL_THRESHOLD = 0.7
FAIL_PENALTY = -0.5


def canonical_category(text):
    alphanumeric = re.sub(r"[^a-z0-9]", "", text.casefold())
    # Appendix A uses both nouns for the same family.
    return "packaging" if alphanumeric in {"packing", "packagingpacking"} else alphanumeric


def trajectory_penalty(trace):
    """Appendix B: penalize starting with an expression and omitting categories."""
    first_positions = {
        category: match.start()
        for category, pattern in CATEGORY_PATTERNS.items()
        if (match := re.search(pattern, trace, re.IGNORECASE))
    }
    start = min(first_positions, key=first_positions.get) if first_positions else None
    return -0.1 * (start in {"objective", "constraints"}) - 0.05 * (4 - len(first_positions))


def reward_prompt(question, trace):
    # Same input at training and scoring time, retaining the actual declared prototype label.
    return f"Problem:\n{question}\n\nTrace:\n{trace}"


def equal_objectives(left, right, *, rel_tol=1e-5, abs_tol=1e-4):
    left, right = number(left), number(right)
    return (
        left is not None
        and right is not None
        and math.isclose(left, right, rel_tol=rel_tol, abs_tol=abs_tol)
    )


def logic_target(correct, semantic_score, runtime, trace):
    if not correct:
        return trajectory_penalty(trace)
    semantic_score = number(semantic_score)
    if semantic_score is None:
        raise ValueError("Semantic judge did not return a finite score.")
    return 1 + min(0.5, max(0.0, semantic_score)) + 2 * math.exp(-0.5 * runtime)


def label_trajectory(row, solver, semantic_judge=None):
    trace, final = split_completion(row["completion"])
    execution = solver(extract_code(final))
    correct = execution.executability and equal_objectives(execution.value, target_answer(row))
    semantic = (
        semantic_judge(row["question"], final, trace, row.get("prototype", ""))
        if (correct and semantic_judge)
        else 0.0
    )
    return {
        "prompt": reward_prompt(row["question"], trace),
        "reward": logic_target(correct, semantic, execution.seconds, trace),
        "question": row["question"],
        "prototype": row.get("prototype", ""),
        "exec_correct": bool(correct),
        "exec_seconds": execution.seconds,
    }


def voting_answer(values, *, abs_tol=1e-4):
    """Return a unique leading numerical cluster supported by at least two rollouts."""
    bins = []
    counts = Counter()
    for candidate in values:
        value = number(candidate)
        if value is None:
            continue
        center = next(
            (center for center in bins if equal_objectives(value, center, abs_tol=abs_tol)), None
        )
        if center is None:
            center = value
            bins.append(center)
        counts[center] += 1
    leaders = counts.most_common(2)
    if not leaders or leaders[0][1] < 2:
        return None
    if len(leaders) == 2 and leaders[0][1] == leaders[1][1]:
        return None
    return leaders[0][0]


def composite_reward(fmt, code_runs, vote, logic=0.0, prototype=0.0):
    if fmt + int(code_runs) > PASS_THRESHOLD:
        return vote + logic + prototype
    if fmt < FAIL_THRESHOLD:
        return FAIL_PENALTY
    return 0.0


@dataclass
class GroupReward:
    solver: object
    logic_scorer: object = None
    prototype_judge: object = None
    match_reward: float = 1.5
    mismatch_reward: float = 0.8

    def __call__(self, question, completions):
        parts = [split_completion(text) for text in completions]
        results = [self.solver(extract_code(final)) for _, final in parts]
        answers = [number(item.value) if item.executability else None for item in results]
        majority = voting_answer(answers)
        formats = [format_score(final) for _, final in parts]
        selected = [
            i
            for i, (fmt, result) in enumerate(zip(formats, results))
            if fmt + int(result.executability) > PASS_THRESHOLD
        ]
        scores = {}
        if selected and self.logic_scorer:
            raw = self.logic_scorer([reward_prompt(question, parts[i][0]) for i in selected])
            scores = dict(zip(selected, raw, strict=True))
        eligible = set(selected)
        rewards = []
        for i, ((_, final), result) in enumerate(zip(parts, results)):
            # A mismatch requires both an answer and a group decision. Keep the
            # execution gate and the two independent learned/judged terms intact.
            vote = 0.0
            if majority is not None and answers[i] is not None:
                vote = (
                    self.match_reward if equal_objectives(answers[i], majority) else self.mismatch_reward
                )
            proto = (
                self.prototype_judge(question, final) if i in eligible and self.prototype_judge else 0.0
            )
            logic = number(scores.get(i, 0.0))
            if logic is None:
                raise ValueError("The learned logic reward is not finite.")
            # Bound regression extrapolation to the theoretical range of the offline targets.
            logic = min(3.5, max(-0.25, logic))
            rewards.append(composite_reward(formats[i], result.executability, vote, logic, proto))
        return rewards
