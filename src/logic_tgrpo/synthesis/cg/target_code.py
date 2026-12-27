from __future__ import annotations

import json

from ...prompts import extract_code
from .utils import get_response

directions = """

And here's how the solver is imported and set up:

...
from gurobipy import Model, GRB

model = Model("OptimizationProblem")
...

Use model.addConstr() to add the constraint to the model.
"""


prompt_constraints_code = """
You are an expert in optimization modeling. Here is the natural language description of an optimization problem:

{description}

Your task is to write {solver} code for the following constraint in python:

{constraint}

Here's a list of parameters that are related to the constraint:

{params}

Here's a list of variables related to the constraint:

{vars}


{directions}

The code should be written in the following format:

CODE
=====
code for defining the constraint (ONLY the constraint definition code, without the imports, the variable definitions, and the solver setup)
=====

Here's an example for modeling $\\\\forall i, SalesVolumes[i] \\leq MaxProductionVolumes[i]$ where shape of both SalesVolumes and MaxProductionVolumes is [N]:

CODE
=====
for i in range(N):
    model.addConstr(SalesVolumes[i] <= MaxProductionVolumes[i])
=====

- Do not generate anything after the last =====.
- Note that vector and matrix parameters are defined as lists in python, so you should use Param[i][j] instead of Param[i, j] in the code (but for variables, you should use Var[i, j] instead of Var[i][j]).
- Gurobi does not support a <= x <= b syntax for constraints, so you should use two separate constraints for this case.

First reason about how the code should be written, and then generate the output.
Take a deep breath and think step by step.
"""


prompt_objective_code = """
You are an expert in optimization modeling. Here is the natural language description of an optimization problem:

{description}

Your task is to write {solver} code for the objective in python:

{objective}

Here's a list of parameters that are related to the objective:

{params}

Here's a list of variables related to the constraint:

{vars}

{directions}


CODE
=====
code for defining the objective (ONLY the objective definition code, without the imports, the variable definitions, and the solver setup)
=====

Here's an example for modeling $\\\\max \\\\sum_{{i=1}}^{{N}} price_i x_i$ where shape of both price and x is [N]:

CODE
=====
model.setObjective(quicksum(price[i] * x[i] for i in range(N)), GRB.MAXIMIZE)
=====

- Do not generate anything after the last =====.
- Note that vector and matrix parameters are defined as lists in python, so you should use Param[i][j] instead of Param[i, j] in the code (but for variables, you should use Var[i, j] instead of Var[i][j]).

First reason about how the code should be written, and then generate the output.

"""


qs = []

PROTOTYPE_PROMPT_CODE = """
-----
**PROTOTYPE REFERENCE:**

The following is a similar problem and sample code snippets:

Problem Description (excerpt):
{prototype_description}

Sample Prototype Code (excerpt):
{prototype_code_sample}

**YOUR TASK:**
Reference the prototype's coding style when generating code for the new problem:
- How constraints are implemented using the solver API (e.g., model.addConstr patterns)
- Variable indexing conventions (e.g., x[i, j] for gurobi variables)
- How quicksum is used for summations

**NOTE:** This is for reference only. Generate code that accurately implements the NEW problem's formulation.
-----
"""


def extract_code_from_end(text):
    code = extract_code(text)
    if not code and text.count("=====") >= 2:
        code = text.split("=====", 2)[1].strip()
    if not code.strip():
        raise ValueError("The model returned no Python snippet.")
    return code.strip()


def get_codes(
    desc,
    params,
    vars,
    constraints,
    objective,
    model,
    check=False,
    prototype_model: dict | None = None,
    logger=None,
):

    if prototype_model:
        proto_code = prototype_model.get("code", "")

        if proto_code:
            code_lines = proto_code.split("\n")

            sample_lines = [
                line
                for line in code_lines
                if "addConstr" in line or "setObjective" in line or "quicksum" in line
            ][:5]
            proto_code_sample = "\n".join(sample_lines) if sample_lines else proto_code[:300]
        else:
            proto_code_sample = "# No prototype code available"

        prototype_prompt = PROTOTYPE_PROMPT_CODE.format(
            prototype_description=prototype_model.get("description", "")[:300] + "...",
            prototype_code_sample=proto_code_sample,
        )
        prototype_prompt = prototype_prompt.replace("{", "{{").replace("}", "}}")
    else:
        prototype_prompt = ""

    coded_constraints = []
    for idx, c in enumerate(constraints.copy()):
        k = 1
        while k > 0:
            try:
                if prototype_model:
                    full_constraint_prompt = prompt_constraints_code + "\n" + prototype_prompt
                else:
                    full_constraint_prompt = prompt_constraints_code

                prompt = full_constraint_prompt.format(
                    solver="gurobipy",
                    description=desc,
                    params=json.dumps(params, indent=4),
                    vars=json.dumps(vars, indent=4),
                    constraint=json.dumps(c, indent=4),
                    directions=directions,
                )
                res = get_response(prompt, model=model, step_name=f"code_constraint_{idx}")

                code = extract_code_from_end(res)

                c["code"] = code
                coded_constraints.append(c)
                break

            except Exception as e:
                k -= 1
                if k == 0:
                    raise (e)

    coded_objective = {
        "description": objective.get("description", "")
        if isinstance(objective, dict)
        else str(objective),
        "formulation": objective.get("formulation", "") if isinstance(objective, dict) else "",
        "direction": objective.get("direction", "maximize")
        if isinstance(objective, dict)
        else "maximize",
    }

    k = 1
    while k > 0:
        try:
            if prototype_model:
                full_objective_prompt = prompt_objective_code + "\n" + prototype_prompt
            else:
                full_objective_prompt = prompt_objective_code

            prompt = full_objective_prompt.format(
                solver="gurobipy",
                description=desc,
                params=json.dumps(params, indent=4),
                vars=json.dumps(vars, indent=4),
                objective=json.dumps(coded_objective, indent=4),
                directions=directions,
            )
            res = get_response(prompt, model=model, step_name="code_objective")

            code = extract_code_from_end(res)

            coded_objective["code"] = code
            break
        except Exception as e:
            k -= 1
            if k == 0:
                raise (e)

    return coded_constraints, coded_objective
