"""Load the bundled OR prototypes or a custom library and judge structural adherence."""

import json
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from ..api import ask_json
from ..data import first_text, number
from ..rewards import PROTOTYPE_LABEL, canonical_category

# Appendix A describes families without any instance text, coefficients or solutions.
# Both RL calls (classification and scoring) see these same structural criteria.
FAMILY_CRITERIA = {
    "resourceallocation": "Allocate a shared budget to maximize return with lower bounds and share limits.",
    "productionplanning": "Choose production quantities to maximize profit under resource and demand limits.",
    "scheduling": "Choose time-indexed starts to minimize cost while meeting coverage and continuity rules.",
    "blending": "Combine ingredients for profit subject to material balance, quality bounds and availability.",
    "workforcemanagement": "Minimize staff with cyclic start days, work and rest periods, and demand coverage.",
    "selection": "Select a subset with binary choices, cardinality, budget, eligibility and exclusion rules.",
    "sizing": "Size production activities for throughput under coupled processing or machine capacities.",
    "routing": "Choose feasible transport arcs or paths to meet supplies and demands at minimum cost.",
    "inventorymanagement": "Minimize production and holding costs with stock balance, capacities and boundary stocks.",
    "packaging": "Maximize packed value under capacity, item exclusivity and integrality constraints.",
    "pricing": "Optimize revenue or profit by linking allowed prices and demand through the pricing rules.",
    "balancing": "Allocate workload across units and link common throughput to each unit's capacity.",
    "portfoliooptimization": "Allocate all capital for return or utility with diversification and share bounds.",
    "networkflow": "Route flow at minimum cost with node conservation and arc capacity constraints.",
    "covering": "Open a minimum-cost set of facilities covering every required demand point.",
    "layout": "Allocate limited space to maximize revenue under space, budget, labor or adjacency requirements.",
    "warehouseselection": "Minimize opening and service costs with linked assignment, capacity and demand rules.",
}


def load_prototypes(path=None):
    """Read the 17 reference models by default. Keep stored answers out of prompts."""
    source = files("logic_tgrpo").joinpath("prototypes.json") if path is None else Path(path)
    raw = json.loads(source.read_text(encoding="utf-8-sig"))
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
        # Pass only the modeling fields to synthesis and the structural judge.
        # The original library also records provenance and solution.ans.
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
    def __init__(self, prototypes, model, *, for_reward=False):
        self.model = model
        self._cached_match = lru_cache(maxsize=1024)(self._match)
        catalog = {}
        for key, proto in prototypes.items():
            if for_reward and key in FAMILY_CRITERIA:
                catalog[key] = {"category": proto["category"], "structure": FAMILY_CRITERIA[key]}
                continue
            catalog[key] = {
                "category": proto["category"],
                "description": proto["description"],
                "objective": proto["CG"]["objective"].get("formulation", ""),
                "constraints": [
                    c.get("formulation") or c.get("description", "") for c in proto["CG"]["constraints"]
                ],
            }
        self.catalog = list(catalog.values())
        # Synthesis needs the original CG and code. RL only needs the family rubric.
        self.prototypes = catalog if for_reward else prototypes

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
