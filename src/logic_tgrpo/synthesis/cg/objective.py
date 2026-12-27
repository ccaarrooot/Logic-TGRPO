from __future__ import annotations

import json
import re

from .utils import (
    get_response,
)

PROTOTYPE_PROMPT_OBJECTIVE = """
-----
**PROTOTYPE REFERENCE:**

The following is a similar problem and its objective:

Problem Description (excerpt):
{prototype_description}

Prototype Objective:
{prototype_objective}

**YOUR TASK:**
Reference the prototype objective when extracting the new problem's objective. The prototype can help you identify:
- The optimization direction (maximize/minimize)
- The type of quantity being optimized (profit, cost, time, etc.)
- Common phrasing patterns

**NOTE:** This is for reference only. Extract the objective that accurately reflects the NEW problem.
-----
"""

PROTOTYPE_PROMPT_OBJECTIVE_CHECK = """
-----
**PROTOTYPE REFERENCE FOR CHECKING:**

The prototype problem's objective was:
{prototype_objective}

When evaluating the new objective, consider:
- Does it align with similar optimization goals from the prototype?
- If it differs, is the difference justified by the new problem's context?
-----
"""


prompt_objective = """
You are an expert in optimization modeling. Here is the natural language description of an optimization problem:

-----
{description}
-----

And here's a list of parameters that we have extracted from the description:

{params}

Your task is to identify and extract the objective of the optimization problem. The objective is what the problem aims to maximize or minimize. Please generate the output as a single sentence describing the objective.

For example:
"Maximize the total profit"
"Minimize the total cost"
"Maximize the total number of items selected"

- Generate only the objective sentence.
- Do not generate anything after the objective sentence.


"""

prompt_objective_q = """
You are an expert in optimization modeling. Here is the natural language description of an optimization problem:

-----
{description}
-----

Here is a list of parameters that someone has extracted from the description:

{params}

Consider this potential objective: {targetObjective}

{question}


"""


def extract_score_objective(desc, text, params, objective, logger):
    match = re.search(r"\d out of 5", text.lower())
    if match:
        score = int(match.group()[0])
        if score > 3:
            if logger:
                logger.log("---")
                logger.log(f"The confidence score is {score}, which is high enough.")
                logger.log("---")
            return True, objective
        else:
            ask_LLM = True
            if logger:
                logger.log("---")
                logger.log(f"The confidence score is {score}, which is not high enough.")
                if ask_LLM:
                    logger.log("Asking the LLM for feedback.")
                else:
                    logger.log("Asking the user for feedback.")
                logger.log("---")

            if ask_LLM:
                new_objective = objective  # 保持原样或让更强模型重新生成
                return True, new_objective
            else:
                inp = input(
                    f"LLMs reasoning: {text}\n Do you want to keep objective '{objective}'? (y/n): "
                )
                if inp.lower().startswith("y"):
                    return True, objective
                else:
                    new_objective = input("Enter the corrected objective: ")
                    return True, new_objective
    else:
        return False, None


qs = [
    (
        """
- Is this the correct objective for the problem?
- Does it clearly state whether we are maximizing or minimizing?
- How confident are you that this is the correct objective (from 1 to 5)?
- At the end of your response, print "x OUT OF 5" where x is the confidence level. Do not generate anything after that.
        """,
        extract_score_objective,
    ),
]


def get_objective(
    desc,
    params,
    check=False,
    logger=None,
    model="gpt-4o",
    prototype_model: dict | None = None,
):

    if prototype_model:
        proto_cg = prototype_model.get("CG", {})
        proto_objective = proto_cg.get("objective", {})

        proto_obj_desc = proto_objective.get("description", proto_objective.get("formulation", "N/A"))

        prototype_prompt = PROTOTYPE_PROMPT_OBJECTIVE.format(
            prototype_description=prototype_model.get("description", "")[:300] + "...",
            prototype_objective=proto_obj_desc,
        )

        prototype_prompt = prototype_prompt.replace("{", "{{").replace("}", "}}")

    else:
        prototype_prompt = ""

    if prototype_model:
        full_prompt = prompt_objective + "\n" + prototype_prompt
    else:
        full_prompt = prompt_objective

    res = get_response(
        full_prompt.format(
            description=desc,
            params=json.dumps(params, indent=4),
        ),
        model=model,
        step_name="code_objective",
    )

    objective = res.strip().split("\n")[-1].strip()

    objective = objective.strip('"').strip("'")

    if check:
        if prototype_model:
            proto_cg = prototype_model.get("CG", {})
            proto_objective = proto_cg.get("objective", {})
            proto_obj_desc = proto_objective.get(
                "description", proto_objective.get("formulation", "N/A")
            )

            prototype_check_prompt = PROTOTYPE_PROMPT_OBJECTIVE_CHECK.format(
                prototype_objective=proto_obj_desc
            )
        else:
            prototype_check_prompt = ""

        if logger:
            logger.log("+++++++++++++++++++")
            logger.log("++ Objective Qs ++")
            logger.log("+++++++++++++++++++")

        for q in qs:
            k = 5
            while k > 0:
                if prototype_model:
                    full_q_prompt = prompt_objective_q + "\n" + prototype_check_prompt
                else:
                    full_q_prompt = prompt_objective_q

                p = full_q_prompt.format(
                    description=desc,
                    params=json.dumps(params, indent=4),
                    targetObjective=objective,
                    question=q[0],
                )

                x = get_response(p, model=model, step_name="code_objective_check")

                if logger:
                    logger.log("+--+")
                    logger.log(p)
                    logger.log("----")
                    logger.log(x)
                    logger.log("+--+")

                valid, updated_objective = q[1](desc, x, params, objective, logger)
                if valid:
                    objective = updated_objective
                    break
                else:
                    k -= 1

    return objective
