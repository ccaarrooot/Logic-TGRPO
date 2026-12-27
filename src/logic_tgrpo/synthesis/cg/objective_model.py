from __future__ import annotations

import json

from .utils import extract_json_from_end, get_response

PROTOTYPE_PROMPT_OBJECTIVE_FORMULATION = """
-----
**PROTOTYPE REFERENCE:**

The following is a similar problem and its objective formulation:

Problem Description (excerpt):
{prototype_description}

Prototype Objective Formulation:
{prototype_objective_formulation}

**YOUR TASK:**
Reference the prototype's LaTeX style and variable naming conventions
when formulating the new objective. The prototype can help you understand:
- How to express the objective mathematically
- Common variable usage patterns in the objective function
- The relationship between objective and decision variables

**NOTE:** This is for reference only. Formulate the objective that
accurately reflects the NEW problem.
-----
"""

PROTOTYPE_PROMPT_OBJECTIVE_CHECK = """
-----
**PROTOTYPE REFERENCE FOR CHECKING:**

The prototype problem's objective formulation was:
{prototype_objective_formulation}

When checking the new formulation, consider:
- Does it follow similar mathematical patterns from the prototype?
- If it differs, is the difference justified by the new problem's requirements?
-----
"""

REVISE_INSTRUCTION_OBJECTIVE = """
**REVISION MODE INSTRUCTIONS:**
You are revising the objective formulation.
- **CRITICAL:** If the prototype's objective formulation is correct and
  applies to this problem, **YOU MUST REUSE IT EXACTLY** (same LaTeX,
  same direction, same variable names).
- **CRITICAL:** Do NOT rename variables that appear in the objective
  (e.g., if prototype uses "TotalCost", keep "TotalCost", not "Z" or "cost").
- Only change the formulation if the prototype's objective is factually
  wrong or does not match this problem's description.
- Consistency in objective variable naming is the highest priority now.
"""


prompt_objective_model = """
You are an expert in optimization modeling. Here is the natural language description of an optimization problem:

-----
{description}
-----

And here's a list of parameters that we have extracted from the description:

{params}

Here's a list of variables that we have defined:

{variables}

Your task is to formulate the following objective in mathematical notation using LaTeX:

Objective: {objective}

Output format should be a JSON object with the following structure:

{{
    "formulation": "FORMULATION",
    "direction": "DIRECTION"
}}

Where:
- FORMULATION: The LaTeX formulation of the objective (e.g., $\\sum_{{i=1}}^{{n}} c_i x_i$)
- DIRECTION: Either "maximize" or "minimize"

Example:
{{
    "formulation": "$\\sum_{{i=1}}^{{N}} p_i x_i$",
    "direction": "maximize"
}}

- Use only parameters and variables already defined in the context.
- Do not introduce new variables in the objective formulation.
- Do not generate anything after the JSON object.
- Ensure the formulation is mathematically precise and uses standard LaTeX notation.


"""

prompt_objective_model_q = """
You are an expert in optimization modeling. Here is the natural language description of an optimization problem:

-----
{description}
-----

And here's a list of parameters that we have extracted from the description:

{params}

Here's a list of variables that we have defined:

{variables}

Consider this objective formulation:

Objective: {objective}
Formulation: {formulation}
Direction: {direction}

{question}


"""


def extract_score_objective_formulation(text, objective):
    import re

    match = re.search(r"\d out of 5", text.lower())
    if match:
        score = int(match.group()[0])
        if score > 2:
            return True, objective
        else:
            return False, None
            inp = input(f"LLM's reasoning: {text}\nDo you want to keep this formulation? (y/n): ")
            if inp.lower().startswith("y"):
                return True, objective
            else:
                new_formulation = input("Enter the corrected formulation (LaTeX): ")
                objective["formulation"] = new_formulation
                return True, objective
    else:
        return False, None


qs_objective_formulation = [
    (
        """
- Does this formulation accurately represent the natural language objective?
- Are all variables in the formulation already defined?
- Is the direction (maximize/minimize) correct?
- At the end of your response, print "x OUT OF 5" where x is the confidence level. Do not generate anything after that.
        """,
        extract_score_objective_formulation,
    ),
]


def get_objective_formulation(
    desc,
    params,
    variables,
    objective,
    model="gpt-4o",
    check=False,
    logger=None,
    prototype_model: dict | None = None,
    revise_round: int = 0,
):

    if prototype_model:
        proto_cg = prototype_model.get("CG", {})
        proto_objective = proto_cg.get("objective", {})
        proto_obj_formulation = proto_objective.get("formulation", "N/A")

        prototype_prompt = PROTOTYPE_PROMPT_OBJECTIVE_FORMULATION.format(
            prototype_description=prototype_model.get("description", "")[:300] + "...",
            prototype_objective_formulation=proto_obj_formulation,
        )

        if revise_round >= 2:
            prototype_prompt += "\n" + REVISE_INSTRUCTION_OBJECTIVE

        prototype_prompt = prototype_prompt.replace("{", "{{").replace("}", "}}")

        prototype_check_prompt = PROTOTYPE_PROMPT_OBJECTIVE_CHECK.format(
            prototype_objective_formulation=proto_obj_formulation
        )

        prototype_check_prompt = prototype_check_prompt.replace("{", "{{").replace("}", "}}")
    else:
        prototype_prompt = ""
        prototype_check_prompt = ""

    if prototype_model:
        full_prompt = prompt_objective_model + "\n" + prototype_prompt
    else:
        full_prompt = prompt_objective_model

    k = 5
    while k > 0:
        try:
            res = get_response(
                full_prompt.format(
                    description=desc,
                    params=json.dumps(params, indent=4),
                    variables=json.dumps(variables, indent=4),
                    objective=objective,
                ),
                model=model,
                step_name="objective_formulation",
            )

            result = extract_json_from_end(res)

            formulation = result.get("formulation", "")
            direction = result.get("direction", "maximize")

            objective_dict = {
                "description": objective,
                "formulation": formulation,
                "direction": direction,
            }

            if logger:
                logger.log(f"Objective: {objective}")
                logger.log(f"Formulation: {formulation}")
                logger.log(f"Direction: {direction}")

            break

        except Exception as e:
            k -= 1
            if logger:
                logger.log(f"Error parsing objective formulation: {e}")
            if k == 0:
                if logger:
                    logger.log("Failed to formulate objective after 5 attempts")
                objective_dict = {
                    "description": objective,
                    "formulation": "ERROR",
                    "direction": "maximize",
                }

    if check and objective_dict.get("formulation") != "ERROR":
        for q in qs_objective_formulation:
            k = 5
            while k > 0:
                if prototype_model:
                    full_q_prompt = prompt_objective_model_q + "\n" + prototype_check_prompt
                else:
                    full_q_prompt = prompt_objective_model_q

                p = full_q_prompt.format(
                    description=desc,
                    params=json.dumps(params, indent=4),
                    variables=json.dumps(variables, indent=4),
                    objective=objective,
                    formulation=objective_dict["formulation"],
                    direction=objective_dict["direction"],
                    question=q[0],
                )
                x = get_response(p, model=model, step_name="objective_formulation_check")

                if logger:
                    logger.log("----")
                    logger.log(x)
                    logger.log("----")

                valid, updated_objective = q[1](x, objective_dict)
                if valid:
                    objective_dict = updated_objective
                    break
                else:
                    k -= 1

    return objective_dict
