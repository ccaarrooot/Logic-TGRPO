from __future__ import annotations

import json

from .utils import extract_json_from_end, get_response

prompt_parameters = """
You are an expert in optimization modeling. Here is the natural language description of an optimization problem:

-----
{description}
-----

Your task is to extract all the parameters from the problem description.

Output format should be a JSON object where each key is a parameter symbol, and each value contains:

{{
    "SYMBOL": {{
        "value": VALUE,
        "shape": SHAPE,
        "type": TYPE,
        "definition": "DEFINITION"
    }},
    ...
}}

Where:
- SYMBOL: A concise parameter name using CamelCase (e.g., N, NumJobs, ProcessingTime, DueDate)
- VALUE: The actual numeric value extracted from the problem description.
    - Scalar: a single number (e.g., 3)
    - 1D array: a list (e.g., [10, 20, 30])
    - 2D matrix: a list of lists (e.g., [[1, 2], [3, 4]])
    - If the value is NOT explicitly stated in the description (abstract/symbolic parameter), set to null
- SHAPE: A list describing the dimensions, using previously defined SYMBOL names as dimension sizes.
    - Scalar: []
    - 1D array of length N: ["N"]
    - 2D matrix N x M: ["N", "M"]
- TYPE: One of "integer", "float", "binary"
- DEFINITION: A brief, precise description of what this parameter represents

Rules:
- Extract ALL parameters explicitly mentioned in the description.
- Do NOT invent parameters that are not mentioned.
- Do NOT include decision variables as parameters.
- If a parameter value appears in the description (even embedded in text), extract it.
- For index sets (e.g., "3 jobs"), extract the count as an integer scalar parameter.
- Do not generate anything after the JSON object.


"""


prompt_parameters_q = """
You are an expert in optimization modeling. Here is the natural language description of an optimization problem:

-----
{description}
-----

Consider this parameter extraction:

{parameters}

{question}


"""


def extract_score_parameters(text, parameters):
    import re

    match = re.search(r"\d out of 5", text.lower())
    if match:
        score = int(match.group()[0])
        if score > 2:
            return True, parameters
        else:
            return False, None
    else:
        return False, None


qs_parameters = [
    (
        """
- Are all parameters explicitly mentioned in the description extracted?
- Are the shapes correct for each parameter?
- Are the values correctly extracted (or null if not given)?
- Are any decision variables mistakenly included as parameters?
- At the end of your response, print "x OUT OF 5" where x is the confidence level. Do not generate anything after that.
        """,
        extract_score_parameters,
    ),
]


def get_params(
    desc,
    model="gpt-4o",
    check=False,
    logger=None,
):

    k = 5
    while k > 0:
        try:
            res = get_response(
                prompt_parameters.format(description=desc),
                model=model,
                step_name="parameters",
            )

            result = extract_json_from_end(res)

            if logger:
                logger.log(f"Parameters extracted: {list(result.keys())}")

            break

        except Exception as e:
            k -= 1
            if logger:
                logger.log(f"Error parsing parameters: {e}")
            if k == 0:
                if logger:
                    logger.log("Failed to extract parameters after 5 attempts")
                result = {}

    if check and result:
        for q in qs_parameters:
            k = 5
            while k > 0:
                try:
                    p = prompt_parameters_q.format(
                        description=desc,
                        parameters=json.dumps(result, indent=4),
                        question=q[0],
                    )
                    x = get_response(p, model=model, step_name="parameters_check")
                    if logger:
                        logger.log("----")
                        logger.log(x)
                        logger.log("----")
                    valid, updated = q[1](x, result)
                    if valid:
                        result = updated
                        break
                    else:
                        k -= 1
                except Exception:
                    k -= 1

    return result
