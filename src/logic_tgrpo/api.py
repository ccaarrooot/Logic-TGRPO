"""The optional judge and synthesis client. Credentials come from the environment."""

import json
import os
from functools import lru_cache


@lru_cache(maxsize=1)
def get_client():
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY before running a synthesis or judging command.")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install the api extra: python -m pip install -e '.[api]'") from exc
    return OpenAI(timeout=120, max_retries=2)


def chat(model, system, user):
    result = get_client().chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    content = result.choices[0].message.content
    if not content:
        raise ValueError("The model returned no text.")
    return content.strip()


def ask_json(model, system, user):
    text = chat(model, system, user).strip()
    if text.startswith("```") and text.endswith("```"):
        _, _, text = text.partition("\n")
        text = text[:-3].strip()
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object from the model.")
    return obj
