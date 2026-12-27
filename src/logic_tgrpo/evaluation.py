"""Score pass@1 predictions against local references, then compute macro accuracy."""

from statistics import fmean

from .data import question, read_records, target_answer, write_records
from .prompts import extract_code, split_completion
from .rewards import equal_objectives


def evaluate(args, solver):
    reference = read_records(args.reference)
    predictions = read_records(args.predictions)
    if len(reference) != len(predictions):
        raise ValueError("Prediction and reference inputs must contain the same number of rows.")
    pairs = list(zip(reference, predictions))
    if any(question(gold) != question(pred) for gold, pred in pairs):
        raise ValueError("Prediction questions do not match the reference order.")
    answers = [target_answer(gold) for gold, _ in pairs]
    outcomes = []
    for index, ((_, pred), answer) in enumerate(zip(pairs, answers), start=1):
        _, final = split_completion(pred["completion"])
        result = solver(extract_code(final))
        correct = result.executability and equal_objectives(
            result.value,
            answer,
            abs_tol=args.abs_tol,
            rel_tol=args.rel_tol,
        )
        outcomes.append({"row": index, "correct": correct, "executed": result.executability})
    if args.output:
        write_records(args.output, outcomes)
    print(
        f"{sum(row['correct'] for row in outcomes)}/{len(outcomes)} correct | "
        f"pass@1: {100 * fmean(row['correct'] for row in outcomes):.2f}%"
    )


def summarize(results):
    accuracy = {}
    for name, path in results.items():
        rows = read_records(path)
        if any(not isinstance(row.get("correct"), bool) for row in rows):
            raise ValueError("Only inputs written by score are supported.")
        accuracy[name] = fmean(row["correct"] for row in rows)
        print(f"{name}: {100 * accuracy[name]:.2f}% ({len(rows)} cases)")
    print(f"Macro pass@1: {100 * fmean(accuracy.values()):.2f}%")
