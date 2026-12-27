"""Seeded evolutionary problem synthesis with optional prototype anchoring."""

import json
import random

from ..api import ask_json
from ..data import first_text, question, read_records, write_records
from ..rewards import canonical_category
from .prototypes import PrototypeJudge, load_prototypes

OPERATORS = {
    "ADD": "Add realistic secondary requirements, variables, or coupled limits.",
    "DELETE": "Remove a dispensable requirement or simplify part of the formulation.",
    "MUTATE": "Revise a secondary constraint, coefficient, or application context coherently.",
    "CROSSOVER": "Adapt a compatible secondary feature from the donor to the parent.",
    "NEW": "Write a different narrative and instance in the same structural problem family.",
}
SYSTEM = (
    "You design self-contained operations research problems. They must be solvable with a linear "
    "or mixed integer model and include any numerical data needed to solve them. Preserve the "
    "given prototype's structural bottleneck, when provided. Return only a JSON object with "
    "one key named question containing the new natural-language problem statement."
)


def evolve(args):
    seeds = read_records(args.seeds)
    bank = [(question(row), first_text(row, "prototype", "category")) for row in seeds]
    if args.count < 1:
        raise ValueError("--count must be positive.")
    if not args.no_problem_anchor and not args.prototypes:
        raise ValueError("Pass --prototypes or opt into --no-problem-anchor.")
    if args.operators == ["CROSSOVER"] and len({item[0] for item in bank}) < 2:
        raise ValueError("CROSSOVER requires two distinct seed statements.")
    rng = random.Random(args.seed)
    judge = (
        PrototypeJudge(load_prototypes(args.prototypes), args.model)
        if not args.no_problem_anchor
        else None
    )
    accepted, seen = [], {" ".join(text.casefold().split()) for text, _ in bank}
    for _ in range(args.count * 8):
        if len(accepted) == args.count:
            break
        parent, label = rng.choice(bank)
        anchor = None
        if judge:
            anchor = judge.prototypes.get(canonical_category(label)) if label else judge.match(parent)
            if anchor is None:
                continue
        op = rng.choice(args.operators)
        donor = ""
        if op == "CROSSOVER":
            donors = [text for text, _ in bank if text != parent]
            if not donors:
                continue
            donor = f"\nDonor problem: {rng.choice(donors)}"
        anchor_text = f"\nAnchor: {json.dumps(anchor, ensure_ascii=False)}" if anchor else ""
        try:
            result = ask_json(
                args.model,
                SYSTEM,
                f"Operator: {op}. {OPERATORS[op]}\nParent: {parent}{donor}{anchor_text}",
            )
            proposal = question(result)
        except ValueError:
            continue
        normalized = " ".join(proposal.casefold().split())
        if normalized in seen:
            continue
        if judge and judge.match(proposal) != anchor:
            continue
        family = anchor["category"] if anchor else ""
        accepted.append({"question": proposal, "prototype": family, "operator": op})
        bank.append((proposal, family))
        seen.add(normalized)
    if not accepted:
        raise ValueError(
            "No candidates passed synthesis checks. Review the seeds and prototype library."
        )
    write_records(args.output, accepted)
    print(f"Wrote {len(accepted)} of {args.count} requested synthetic problem statements.")
