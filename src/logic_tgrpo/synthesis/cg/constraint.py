from __future__ import annotations

import json
import re

from .utils import (
    extract_list_from_end,
    get_response,
)

PROTOTYPE_PROMPT_CONSTRAINTS = """
-----
**PROTOTYPE REFERENCE:**

The following is a similar problem and its extracted constraints:

Problem Description (excerpt):
{prototype_description}

Prototype Constraints:
{prototype_constraints_list}

**YOUR TASK WITH PROTOTYPE:**
1. For each NEW constraint you extract, indicate which prototype constraint it matches (if any) and explain WHY.
2. If a NEW constraint does NOT match any prototype constraint, explain why it's unique to the new problem.
3. For each prototype constraint NOT matched by any new constraint, explain why they don't apply to the new problem.

**IMPORTANT NOTE:** These matching explanations are for YOUR REASONING PROCESS ONLY and should NOT appear in the final output list. The final output must ONLY contain the list of constraints for the NEW problem in the specified format.
-----
"""

REVISE_INSTRUCTION_CONSTRAINTS = """
**REVISION MODE INSTRUCTIONS:**
You are currently revising a constraint set based on a prototype (previous iteration).
- **CRITICAL:** If a constraint in the prototype is correct and applies to this problem, **YOU MUST REUSE ITS EXACT DESCRIPTION**.
- Only change the phrasing if the prototype's constraint is factually incorrect or missing.
- Do NOT rewrite constraints just for stylistic changes.
- If the prototype has a constraint named "Constraint_X", the system will attempt to map your output to it. Keep the semantic meaning stable.
"""

PROTOTYPE_PROMPT_CONSTRAINTS_CHECK = """
-----
**PROTOTYPE REFERENCE FOR CHECKING:**

The prototype problem had the following constraints:
{prototype_constraints_list}

When evaluating the new constraint, consider:
- Does it align with similar constraints in the prototype?
- If it differs, is the difference justified by the new problem's context?
- Use the prototype as a reference for constraint patterns and completeness.
-----
"""


prompt_constraints = """
You are an expert in optimization modeling. Here is the natural language description of an optimization problem:

-----
{description}
-----

And here's a list of parameters that we have extracted from the description:

{params}

Your task is to identify and extract constraints from the description. The constraints are the conditions that must be satisfied by the variables. Please generate the output in the following python list format:

[
    Constraint 1,
    Constraint 2,
    ...
]

for example:

[
    "Sum of weights of all items taken should not exceed the maximum weight capacity of the knapsack",
    "The number of items taken should not exceed the maximum number of items allowed"
]

- Put all the constraints in a single python list.
- Do not generate anything after the python list.
- Include implicit non-negativity constraints if necessary.

"""


prompt_constraints_q = """
You are an expert in optimization modeling. Here is the natural language description of an optimization problem:

-----
{description}
-----

Here is a list of parameters that someone has extracted from the description:

{params}


Consider this potential constraint: {targetConstraint}

{question}


"""

prompt_constraints_redundant = """
You are an expert in optimization modeling. Here is the natural language description of an optimization problem:

-----
{description}
-----

Here is a list of parameters that someone has extracted from the description:

{params}


and here is a list of constraints that someone has extracted from the description:

{constraints}

- Is there any redundancy in the list? Can any of the constraints be removed? Can any pair of constraints be combined into a single one? If so, please provide your reasoning for each one. At the end of your response, generate the updated list of constraints (the same list if no changes are needed). Use this python list format:

[
    "Constraint 1",
    "Constraint 2",
    ...
]

- Do not generate anything after the list.


"""


def extract_score_constraint(desc, text, params, vars, constraints, c, logger):
    match = re.search(r"\d out of 5", text.lower())
    if match:
        score = int(match.group()[0])
        if score > 3:
            return True, constraints
        else:
            return True, constraints
    else:
        return False, None


qs = [
    (
        """
- Is it actually a constraint? How confident are you that this is this a constraint and that we should explicitly model it in the (MI)LP formulation (from 1 to 5)?
- At the end of your response, print "x OUT OF 5" where x is the confidence level. Low confidence means you think this should be removed from the constraint list. Do not generate anything after that.
    """,
        extract_score_constraint,
    ),
]


def get_constraints(
    desc,
    params,
    model,
    check=False,
    constraints=None,
    logger=None,
    prototype_model: dict | None = None,
    revise_round: int = 0,
):

    if prototype_model:
        try:
            proto_cg = prototype_model.get("CG", {})
            proto_constraints = proto_cg.get("constraints", [])

            proto_constraints_list = []
            for idx, pc in enumerate(proto_constraints):
                constraint_name = pc.get("name", f"Constraint_{idx}")

                constraint_desc = pc.get("description", pc.get("formulation", "N/A"))
                proto_constraints_list.append(f"{idx + 1}. {constraint_name}: {constraint_desc}")

            prototype_prompt = PROTOTYPE_PROMPT_CONSTRAINTS.format(
                prototype_description=prototype_model.get("description", "")[:300] + "...",
                prototype_constraints_list="\n".join(proto_constraints_list),
            )

            if revise_round >= 2:
                prototype_prompt += "\n" + REVISE_INSTRUCTION_CONSTRAINTS

            prototype_prompt = prototype_prompt.replace("{", "{{").replace("}", "}}")

        except (KeyError, TypeError) as e:
            raise RuntimeError(f"[get_constraints] Prototype prompt construction failed: {e}") from e
    else:
        prototype_prompt = ""

    if not constraints:
        try:
            if prototype_model:
                full_prompt = prompt_constraints + "\n" + prototype_prompt
            else:
                full_prompt = prompt_constraints

            formatted_prompt = full_prompt.format(
                description=desc,
                params=json.dumps(params, indent=4),
            )
        except KeyError as e:
            raise RuntimeError(
                f"[get_constraints] Prompt formatting failed — likely unescaped '{{}}' "
                f"in prototype_prompt content. Missing key: {e}"
            ) from e
        except Exception as e:
            raise RuntimeError(f"[get_constraints] Prompt formatting failed: {e}") from e

        try:
            res = get_response(formatted_prompt, model=model, step_name="constraints")
        except ValueError:
            # The chat client raises ValueError when the model returns no text.
            raise
        except Exception as e:
            raise RuntimeError(f"[get_constraints] LLM API call failed (model={model}): {e}") from e

        # Invalid model output is retryable by the solution builder.
        if not isinstance(res, str) or not res.strip():
            raise ValueError("The model returned no constraints.")
        constraints = extract_list_from_end(res)

    if check:
        if prototype_model and revise_round < 2:  # Check 阶段在 revise 时可以简化
            pass

    constraints_final = []
    for i, c in enumerate(constraints):
        constraints_final.append(
            {
                "name": f"Constraint_{i}",
                "description": c,
                "formulation": None,
                "code": None,
                "role_in_objective": None,
            }
        )

    return constraints_final
