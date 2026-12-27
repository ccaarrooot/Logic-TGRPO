"""Load user-supplied prototypes and judge structural adherence."""

import json
from functools import lru_cache
from pathlib import Path

from ..api import ask_json
from ..data import first_text, number
from ..rewards import PROTOTYPE_LABEL, canonical_category


def load_prototypes(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict):
        entries = raw.items()
    elif isinstance(raw, list):
        entries = [(None, item) for item in raw]
    else:
        raise ValueError("Prototype library must be a JSON array or a category-to-prototype object.")
    prototypes = {}
    for key, item in entries:
        if not isinstance(item, dict):
            raise ValueError("Each prototype must be a JSON object.")
        label = first_text(item, "category", "name") or key
        if not label or not canonical_category(label):
            raise ValueError("Each prototype needs a category name.")
        payload = item.get("solution", item)
        graph = payload.get("CG") or payload.get("model")
        description = first_text(item, "description", "desc", "question")
        if (
            not description
            or not isinstance(graph, dict)
            or not {"variables", "objective", "constraints"}.issubset(graph)
        ):
            raise ValueError(
                f"{label}: supply description and solution.CG with variables, objective, constraints."
            )
        if not (
            isinstance(graph["variables"], dict)
            and isinstance(graph["objective"], dict)
            and isinstance(graph["constraints"], list)
            and all(isinstance(record, dict) for record in graph["constraints"])
        ):
            raise ValueError(
                f"{label}: expected objects for variables and objective, and constraint objects in a list."
            )
        normalized = canonical_category(label)
        if normalized in prototypes:
            raise ValueError(f"Duplicate prototype category: {label}")
        prototypes[normalized] = {
            "category": label,
            "description": description,
            "CG": graph,
            "code": first_text(payload, "code"),
        }
    if not prototypes:
        raise ValueError("The prototype library is empty.")
    return prototypes


class PrototypeJudge:
    def __init__(self, prototypes, model):
        self.prototypes = prototypes
        self.model = model
        self._cached_match = lru_cache(maxsize=1024)(self._match)
        self.catalog = [
            {
                "category": proto["category"],
                "description": proto["description"],
                "objective": proto["CG"]["objective"].get("formulation", ""),
                "constraints": [
                    c.get("formulation") or c.get("description", "") for c in proto["CG"]["constraints"]
                ],
            }
            for proto in prototypes.values()
        ]

    def _match(self, question):
        result = ask_json(
            self.model,
            'Classify by the core mathematical structure, not keywords. Return JSON {"category": '
            '"<catalog category>"}; use null if no family matches.',
            f"Prototype catalog: {json.dumps(self.catalog, ensure_ascii=False)}\nProblem: {question}",
        )
        label = result.get("category")
        return self.prototypes.get(canonical_category(label)) if isinstance(label, str) else None

    def match(self, question):
        return self._cached_match(question)

    def __call__(self, question, formulation):
        prototype = self.match(question)
        if prototype is None:
            return 0.0
        result = ask_json(
            self.model,
            'Return JSON {"score": <number from 0 to 1>}. Judge whether the model captures the '
            "matched family's variables, objective, and bottleneck constraints.",
            f"Prototype: {json.dumps(prototype, ensure_ascii=False)}\n"
            f"Problem: {question}\nGenerated formulation: {formulation.split('```', 1)[0]}",
        )
        score = number(result.get("score"))
        if score is None:
            raise ValueError("The prototype judge did not return a numerical score.")
        return min(1.0, max(0.0, score))


def semantic_judge(model):
    def judge(question, final, trace, prototype):
        declared = PROTOTYPE_LABEL.search(trace)
        result = ask_json(
            model,
            'Return JSON {"score": <number from 0 to 0.5>}. Evaluate whether the model matches '
            "the problem statement, including its decision variables, objective and bottleneck "
            "constraints. If a reference prototype is provided, include whether the reasoning "
            "identified that family correctly.",
            f"Problem: {question}\nReference prototype: {prototype or '(unavailable)'}\n"
            f"Declared prototype: {declared.group(1) if declared else '(missing)'}\n"
            f"Formulation: {final.split('```', 1)[0]}",
        )
        return result.get("score")

    return judge
