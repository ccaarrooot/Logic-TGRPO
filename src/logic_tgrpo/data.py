"""Local file formats and conversions shared by the workflow."""

import json
import math
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

from .prompts import sft_prompt


def read_records(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        rows = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError as exc:
                    raise ValueError(f"Invalid JSON on line {line_no} of {path}") from exc
    elif path.suffix.lower() == ".json":
        rows = json.loads(text)
    else:
        raise ValueError(f"Use a .json array or .jsonl file: {path}")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected a list of JSON objects in {path}")
    if not rows:
        raise ValueError(f"The input contains no records: {path}")
    return rows


def write_records(path, rows):
    path = Path(path)
    if path.suffix.lower() not in {".json", ".jsonl"}:
        raise ValueError(f"Output must end in .json or .jsonl: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as handle:
            tmp = Path(handle.name)
            if path.suffix.lower() == ".jsonl":
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            else:
                json.dump(list(rows), handle, ensure_ascii=False, allow_nan=False, indent=2)
                handle.write("\n")
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def first_text(row, *names):
    for name in names:
        value = row.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def question(row):
    text = first_text(
        row, "question", "Question", "description", "problem", "text", "en_question", "input"
    )
    if not text:
        raise ValueError("Record is missing a nonempty problem statement (field: question).")
    return text


def number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        score = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return score if math.isfinite(score) else None


def target_answer(row):
    for key in ("answer", "Answer", "ans", "objective_value", "label"):
        answer = number(row.get(key))
        if answer is not None:
            return answer
    raise ValueError("Record is missing a finite numerical objective (field: answer).")


def combine_sft(files, output, seed=42):
    rows = []
    for path in files:
        for idx, item in enumerate(read_records(path), start=1):
            destination = first_text(item, "completion", "response", "output")
            if not destination:
                graph = item.get("model") or item.get("CG")
                model = graph if isinstance(graph, str) else json.dumps(graph, ensure_ascii=False)
                code = first_text(item, "code", "python_code")
                if not graph or not code:
                    raise ValueError(f"{path}, row {idx}: supply completion, or both model and code.")
                destination = f"## CG Model\n{model}\n\n## Solution Code\n```python\n{code}\n```"
            prompt = first_text(item, "prompt") or sft_prompt(question(item))
            rows.append({"prompt": prompt, "completion": destination})
    if not rows:
        raise ValueError("Supply at least one input via --or-instruct or --synthetic.")
    random.Random(seed).shuffle(rows)
    write_records(output, rows)
    return len(rows)


def load_unlabeled(path):
    """Keep training independent of gold labels and reference code."""
    rows = read_records(path)
    if any(set(item) != {"question"} for item in rows):
        raise ValueError(
            "RL accepts the question field only. Use sample-adaptation to remove other fields."
        )
    return [{"question": question(item)} for item in rows]


def sample_adaptation(benchmarks, output, total=100, seed=42):
    """Use largest remainders for proportional integer quotas."""
    if not benchmarks:
        raise ValueError("Provide at least one benchmark as NAME=PATH.")
    pools = {
        name: [question(row) for row in read_records(path)] for name, path in sorted(benchmarks.items())
    }
    population = sum(map(len, pools.values()))
    if not 1 <= total <= population:
        raise ValueError(
            f"Count must be between 1 and the number of supplied statements ({population})."
        )
    quotients = {name: divmod(total * len(pool), population) for name, pool in pools.items()}
    quotas = {name: quotient for name, (quotient, _) in quotients.items()}
    order = sorted(pools, key=lambda name: (-quotients[name][1], name))
    for name in order[: total - sum(quotas.values())]:
        quotas[name] += 1
    rng = random.Random(seed)
    selected = [
        {"question": statement}
        for name, pool in pools.items()
        for statement in rng.sample(pool, quotas[name])
    ]
    rng.shuffle(selected)
    write_records(output, selected)
    return quotas
