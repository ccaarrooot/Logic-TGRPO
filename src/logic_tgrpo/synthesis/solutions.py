"""Build and validate executable solutions from prototype-conditioned CG nodes."""

import json
import keyword
from pathlib import Path

from ..data import first_text, question, read_records, write_records
from ..prompts import sft_prompt
from ..rewards import canonical_category
from .cg.constraint import get_constraints
from .cg.constraint_model import get_constraint_formulations
from .cg.objective import get_objective
from .cg.objective_model import get_objective_formulation
from .cg.parameters import get_params
from .cg.target_code import get_codes
from .prototypes import PrototypeJudge, load_prototypes


def identifier(value):
    if not value.isidentifier() or keyword.iskeyword(value):
        raise ValueError(f"Invalid CG identifier: {value!r}")
    return value


def assemble_code(parameters, variables, constraints, objective):
    """Write a standalone solver script; parameter values come from this instance."""
    values = {identifier(name): spec.get("value") for name, spec in parameters.items()}
    if any(value is None for value in values.values()):
        raise ValueError("The problem has a parameter without an instantiated value.")
    lines = [
        "import json",
        "import numpy as np",
        "import gurobipy as gp",
        "from gurobipy import Model, GRB, quicksum",
        'model = Model("OptimizationProblem")',
        f"data = json.loads({json.dumps(values, allow_nan=False)!r})",
    ]
    lines.extend(f"{name} = data[{name!r}]" for name in values)
    for symbol, variable in variables.items():
        name = identifier(symbol)
        domain = str(variable["type"]).upper()
        if domain not in {"BINARY", "INTEGER", "CONTINUOUS", "SEMICONT", "SEMIINT"}:
            raise ValueError(f"Unsupported Gurobi variable type: {domain}")
        dimensions = [
            str(dimension)
            if isinstance(dimension, int) and dimension > 0
            else identifier(str(dimension))
            for dimension in variable.get("shape", [])
        ]
        if dimensions:
            lines.append(
                f"{name} = model.addVars({', '.join(dimensions)}, vtype=GRB.{domain}, name={name!r})"
            )
        else:
            lines.append(f"{name} = model.addVar(vtype=GRB.{domain}, name={name!r})")
    lines.extend(c["code"] for c in constraints)
    lines.extend(
        [
            objective["code"],
            "model.optimize()",
            "if model.Status == GRB.OPTIMAL:",
            '    print("OBJECTIVE_VALUE:", model.ObjVal)',
        ]
    )
    return "\n\n".join(lines) + "\n"


def build_solution(text, prototype, model):
    parameters = get_params(text, model=model)
    metadata = {
        name: {k: v for k, v in spec.items() if k != "value"} for name, spec in parameters.items()
    }
    # Extract the requirements first. Ground the formal nodes in the prototype before assembly.
    objective = get_objective(text, metadata, model=model, prototype_model=prototype)
    constraints = get_constraints(text, metadata, model=model, prototype_model=prototype)
    constraints, variables = get_constraint_formulations(
        text,
        metadata,
        constraints,
        model=model,
        prototype_model=prototype,
    )
    if not variables:
        raise ValueError("No decision variables were extracted.")
    objective = get_objective_formulation(
        text,
        metadata,
        variables,
        objective,
        model=model,
        prototype_model=prototype,
    )
    if objective.get("formulation") in {"", "ERROR"}:
        raise ValueError("No objective formulation was extracted.")
    constraints, objective = get_codes(
        text,
        metadata,
        variables,
        constraints,
        objective,
        model=model,
        prototype_model=prototype,
    )
    code = assemble_code(parameters, variables, constraints, objective)
    structured = {
        "variables": variables,
        "constraints": [{k: v for k, v in item.items() if k != "code"} for item in constraints],
        "objective": {k: v for k, v in objective.items() if k != "code"},
    }
    target = {
        "variables": {
            name: {k: spec.get(k, "") for k in ("shape", "type", "definition")}
            for name, spec in variables.items()
        },
        "objective": {k: objective[k] for k in ("direction", "formulation")},
        "constraints": [item["formulation"] for item in constraints],
    }
    completion = (
        f"\n## CG Model:\n```json\n{json.dumps(target, ensure_ascii=False)}\n```\n\n"
        f"## Solution Code:\n```python\n{code.strip()}\n```"
    )
    return structured, code, completion


def solve(args, solver):
    if not args.no_solution_anchor and not args.prototypes:
        raise ValueError("Pass --prototypes or opt into --no-solution-anchor.")
    if args.attempts < 1:
        raise ValueError("--attempts must be positive.")
    judge = (
        PrototypeJudge(load_prototypes(args.prototypes), args.model)
        if not args.no_solution_anchor
        else None
    )
    rows = read_records(args.input)
    validated, failed = [], []
    for index, row in enumerate(rows, start=1):
        text = question(row)
        label = first_text(row, "prototype", "category")
        proto = (judge.prototypes.get(canonical_category(label)) or judge.match(text)) if judge else None
        if judge and not proto:
            failed.append({"row": index, "reason": "No prototype matched"})
            continue
        last_error = "No valid solver result."
        for _ in range(args.attempts):
            try:
                cg, code, completion = build_solution(text, proto, args.model)
                result = solver(code)
                last_error = result.error or last_error
            except (ValueError, KeyError, TypeError, SyntaxError) as exc:
                last_error = str(exc)
                continue
            if result.executability and result.value is not None:
                validated.append(
                    {
                        "question": text,
                        "prototype": proto["category"] if proto else label,
                        "model": cg,
                        "code": code,
                        "answer": result.value,
                        "prompt": sft_prompt(text),
                        "completion": completion,
                    }
                )
                break
        else:
            failed.append({"row": index, "reason": last_error})
    if failed:
        report = Path(args.output).with_suffix(".failures.jsonl")
        write_records(report, failed)
        print(f"Details for {len(failed)} rejected candidates: {report}")
    if not validated:
        raise ValueError(
            "No solution produced a valid objective. Check the failure report and solver setup."
        )
    write_records(args.output, validated)
    print(f"Wrote {len(validated)} executable problem–formulation pairs.")
