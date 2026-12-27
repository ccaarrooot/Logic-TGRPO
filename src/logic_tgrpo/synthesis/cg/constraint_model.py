from __future__ import annotations

import json

from .utils import (
    extract_json_from_end,
    get_response,
    shape_string_to_list,
)

PROTOTYPE_PROMPT_CONSTRAINT_FORMULATION = """
-----
**PROTOTYPE REFERENCE:**

The following is a similar problem and its constraint formulations:

Problem Description (excerpt):
{prototype_description}

Sample Prototype Constraint Formulations:
{prototype_formulations_sample}

**YOUR TASK WITH PROTOTYPE:**
1. For each NEW constraint you formulate, indicate which prototype constraint formulation it matches (if any) and explain WHY.
2. If a NEW constraint formulation does NOT match any prototype, explain why it's unique to the new problem.
3. Reference the prototype's LaTeX style and variable naming conventions when formulating.

**IMPORTANT NOTE:** These matching explanations are for YOUR REASONING PROCESS ONLY and should NOT appear in the final JSON output.
-----
"""

PROTOTYPE_PROMPT_VARIABLE_DEFINITION = """
-----
**PROTOTYPE REFERENCE:**

The following is a similar problem and its defined variables:

Problem Description (excerpt):
{prototype_description}

Sample Prototype Variables:
{prototype_variables_sample}

**YOUR TASK WITH PROTOTYPE:**
1. For each NEW variable you define, indicate which prototype variable it matches (if any) and explain WHY.
2. If a NEW variable does NOT match any prototype variable, explain why it's unique.
3. For prototype variables NOT matched by any new variable, explain why they don't apply.
-----
"""

REVISE_INSTRUCTION_FORMULATION = """
**REVISION MODE INSTRUCTIONS:**
You are revising the formulation.
- **CRITICAL:** If the prototype contains a variable name (e.g., "ProductionQty") that fits this context, **YOU MUST REUSE THAT EXACT VARIABLE NAME**.
- **CRITICAL:** If the prototype formulation is correct, **REUSE IT EXACTLY**.
- Do NOT change variable names (e.g., from "x" to "y") unless the previous name was confusing or wrong.
- Consistency in naming is the highest priority now.
"""

PROTOTYPE_PROMPT_CHECK = """
-----
**PROTOTYPE REFERENCE FOR CHECKING:**
...
-----
"""


prompt_constraints_model = """
You are an expert in optimization modeling. Here is the natural language description of an optimization problem:

-----
{description}
-----

And here's a list of parameters that we have extracted from the description:

{params}

Your task is to formulate the following constraint in mathematical notation using LaTeX:

Constraint: {constraint}

Additionally, you need to define any new decision variables that appear in this constraint. Output format should be a JSON object with the following structure:

{{
    "formulation": "FORMULATION",
    "variables": {{
        "SYMBOL": {{
            "shape": "SHAPE",
            "definition": "DEFINITION",
            "type": "TYPE",
            "role_in_objective": "ROLE_DESCRIPTION",
            "related_constraints": "LIST_OF_CONSTRAINT_IDS_OR_DESCRIPTIONS"
        }}
    }},
    "role_in_objective": "ROLE_DESCRIPTION"
}}

... [Rest of prompt remains same] ...
"""

prompt_constraints_model_q = """..."""


def extract_score_formulation(text, constraint): ...


qs_formulation = [...]


def get_constraint_formulations(
    desc,
    params,
    constraints,
    check=False,
    logger=None,
    model="gpt-4o",
    prototype_model: dict | None = None,
    revise_round: int = 0,
):

    if prototype_model:
        proto_cg = prototype_model.get("CG", {})

        proto_constraints = proto_cg.get("constraints", [])[:5]

        formulations_sample = ""
        for i, pc in enumerate(proto_constraints):
            constraint_name = pc.get("name", f"Constraint_{i}")
            formulation = pc.get("formulation", "N/A")
            formulations_sample += f"{i + 1}. {constraint_name}: {formulation}\n"

        prototype_constraint_prompt = PROTOTYPE_PROMPT_CONSTRAINT_FORMULATION.format(
            prototype_description=prototype_model.get("description", "")[:300] + "...",
            prototype_formulations_sample=formulations_sample,
        )

        prototype_constraint_prompt = prototype_constraint_prompt.replace("{", "{{").replace("}", "}}")

        proto_variables = proto_cg.get("variables", {})
        variables_sample = ""
        for i, (var_name, var_info) in enumerate(list(proto_variables.items())[:5]):
            variables_sample += f"{i + 1}. {var_name}\n"

        prototype_variable_prompt = PROTOTYPE_PROMPT_VARIABLE_DEFINITION.format(
            prototype_description=prototype_model.get("description", "")[:300] + "...",
            prototype_variables_sample=variables_sample,
        )

        if revise_round >= 2:
            prototype_variable_prompt += "\n" + REVISE_INSTRUCTION_FORMULATION

        prototype_variable_prompt = prototype_variable_prompt.replace("{", "{{").replace("}", "}}")

    else:
        prototype_constraint_prompt = ""
        prototype_variable_prompt = ""

    all_variables = {}

    for i, constraint in enumerate(constraints):
        constraint_desc = constraint.get("description", "")

        constraint_name = constraint.get("name", "")

        if prototype_model:
            full_prompt = (
                prompt_constraints_model
                + "\n"
                + prototype_constraint_prompt
                + "\n"
                + prototype_variable_prompt
            )
        else:
            full_prompt = prompt_constraints_model

        if constraint_name:
            full_prompt += f"\nNote: You are formulating '{constraint_name}'. If this name exists in the prototype, try to match its structure."

        k = 5
        while k > 0:
            try:
                res = get_response(
                    full_prompt.format(
                        description=desc,
                        params=json.dumps(params, indent=4),
                        constraint=constraint_desc,
                    ),
                    model=model,
                    step_name=f"constraint_formulation_{i}",
                )

                result = extract_json_from_end(res)

                formulation = result.get("formulation", "")
                variables = result.get("variables", {})
                role_in_objective = result.get("role_in_objective", "")

                constraint["formulation"] = formulation
                constraint["role_in_objective"] = role_in_objective

                for var_name, var_info in variables.items():
                    if var_name not in all_variables:
                        all_variables[var_name] = {
                            "shape": shape_string_to_list(var_info.get("shape", "[]")),
                            "definition": var_info.get("definition", ""),
                            "type": var_info.get("type", "Continuous"),
                            "role_in_objective": var_info.get("role_in_objective", ""),
                            "related_constraints": var_info.get("related_constraints", ""),
                        }

                break
            except Exception as e:
                k -= 1
                if k == 0:
                    constraint["formulation"] = "ERROR"
                    constraint["role_in_objective"] = "Unknown"
                    raise (e)

        if check and constraint.get("formulation") != "ERROR":
            pass

    return constraints, all_variables
