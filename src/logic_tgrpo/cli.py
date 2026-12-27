"""Command line entry points. Heavy dependencies load only for the stages that need them."""

import argparse


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def file_pairs(items):
    pairs = {}
    for item in items:
        name, separator, path = item.partition("=")
        if not separator or not name or not path or name in pairs:
            raise ValueError("Use a unique NAME=PATH for each file.")
        pairs[name] = path
    return pairs


def solver_flags(parser, timeout=30):
    parser.add_argument("--solver-image", default="logic-tgrpo-solver")
    parser.add_argument(
        "--timeout", type=positive, default=timeout, help="Execution timeout in seconds."
    )
    parser.add_argument(
        "--trusted-local-solver",
        action="store_true",
        help="Run inspected code using the local Python and Gurobi installation.",
    )


def solver(args):
    from .solver import Solver

    return Solver(image=args.solver_image, local=args.trusted_local_solver, timeout=args.timeout)


def device_flag(parser, default="auto"):
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default=default)


def prototype_flag(parser):
    parser.add_argument(
        "--prototypes", metavar="PATH", help="Replace the 17 bundled prototypes with a JSON library."
    )


def budgets(parser):
    parser.add_argument("--max-prompt-length", type=positive, default=4096)
    parser.add_argument("--thinking-tokens", type=positive, default=5500)
    parser.add_argument("--answer-tokens", type=positive, default=1500)


def train_flags(parser, *, epochs, batch_size, grad_accum, rate, rank, lrm=False):
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B" if lrm else "Qwen/Qwen3-8B")
    parser.add_argument("--epochs", type=float, default=epochs)
    parser.add_argument(
        "--max-steps", type=positive, default=-1, help="Stop after this many optimizer steps."
    )
    parser.add_argument("--save-steps", type=positive, default=50)
    parser.add_argument("--rank", type=positive, default=rank)
    if batch_size is not None:
        parser.add_argument("--batch-size", type=positive, default=batch_size)
    parser.add_argument("--grad-accum", type=positive, default=grad_accum)
    parser.add_argument("--learning-rate", type=float, default=rate)
    parser.add_argument("--resume", help="Path to a local Trainer checkpoint.")
    parser.add_argument("--seed", type=int, default=42)
    device_flag(parser, "cuda")


def generation_flags(parser, *, for_reward):
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--sft-adapter")
    parser.add_argument("--batch-size", type=positive, default=1)
    parser.add_argument("--seed", type=int, default=42)
    if for_reward:
        parser.add_argument("--generations", type=positive, default=4)
        parser.add_argument("--temperature", type=float, default=0.9)
        parser.add_argument("--top-p", type=float, default=1.0)
    else:
        parser.add_argument("--rl-adapter")
        parser.add_argument("--mode", choices=["sft", "thinking"], default="thinking")
    budgets(parser)
    device_flag(parser, "cuda")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="logic-tgrpo", description="Prototype-anchored optimization modeling"
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    evolve = commands.add_parser("evolve", help="Synthesize optimization problem statements.")
    evolve.add_argument("--seeds", required=True)
    prototype_flag(evolve)
    evolve.add_argument("--no-problem-anchor", action="store_true")
    evolve.add_argument("--output", required=True)
    evolve.add_argument("--count", type=positive, default=100)
    evolve.add_argument("--seed", type=int, default=42)
    evolve.add_argument("--model", default="gpt-5-mini")
    operations = ["ADD", "DELETE", "MUTATE", "CROSSOVER", "NEW"]
    evolve.add_argument("--operators", choices=operations, nargs="+", default=operations)

    solve = commands.add_parser(
        "synthesize-solutions", help="Build and execute Connection Graph solutions."
    )
    solve.add_argument("--input", required=True)
    prototype_flag(solve)
    solve.add_argument("--no-solution-anchor", action="store_true")
    solve.add_argument("--output", required=True)
    solve.add_argument("--model", default="gpt-5-mini")
    solve.add_argument("--attempts", type=positive, default=3)
    solver_flags(solve)

    prepare = commands.add_parser("prepare-sft", help="Create prompt and completion pairs for SFT.")
    prepare.add_argument("--or-instruct", action="append", default=[])
    prepare.add_argument("--synthetic", action="append", default=[])
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--seed", type=int, default=42)

    sft = commands.add_parser("train-sft", help="Supervised fine-tuning with LoRA.")
    train_flags(sft, epochs=80, batch_size=1, grad_accum=16, rate=2e-5, rank=8)
    sft.add_argument("--max-length", type=positive, default=3600)

    rollouts = commands.add_parser(
        "generate-trajectories", help="Sample several trajectories per synthetic problem."
    )
    generation_flags(rollouts, for_reward=True)
    label = commands.add_parser(
        "label-trajectories", help="Build execution, semantic and runtime targets for the LRM."
    )
    label.add_argument("--input", required=True)
    label.add_argument("--output", required=True)
    label.add_argument("--judge-model", default="gpt-5-mini")
    label.add_argument(
        "--no-semantic-judge", action="store_true", help="Set the semantic reward to zero."
    )
    solver_flags(label)
    lrm = commands.add_parser("train-lrm", help="Fit a LoRA logical reward regressor with MSE.")
    train_flags(lrm, epochs=6, batch_size=4, grad_accum=4, rate=2e-5, rank=16, lrm=True)
    lrm.add_argument("--max-length", type=positive, default=4096)
    lrm.add_argument("--eval-input")

    sample = commands.add_parser(
        "sample-adaptation", help="Sample proportional quotas and retain only questions."
    )
    sample.add_argument("--benchmark", action="append", required=True, metavar="NAME=PATH")
    sample.add_argument("--output", required=True)
    sample.add_argument("--count", type=positive, default=100)
    sample.add_argument("--seed", type=int, default=42)

    rl = commands.add_parser("train-rl", help="Run Logic-TGRPO on unlabeled questions.")
    train_flags(rl, epochs=10, batch_size=None, grad_accum=4, rate=1e-4, rank=8)
    rl.add_argument(
        "--sft-adapter", help="Required when --model is the original base instead of a merged SFT model."
    )
    rl.add_argument("--lrm-base", default="Qwen/Qwen3-1.7B")
    rl.add_argument("--lrm-adapter")
    rl.add_argument("--lrm-device", choices=["cpu", "cuda"], default="cpu")
    rl.add_argument("--lrm-max-length", type=positive, default=4096)
    prototype_flag(rl)
    rl.add_argument("--no-logic", action="store_true")
    rl.add_argument("--no-prototype", action="store_true")
    rl.add_argument("--judge-model", default="gpt-5-mini")
    rl.add_argument("--generations", type=positive, default=4)
    rl.add_argument("--rollout-batch-size", type=positive, default=1)
    rl.add_argument("--temperature", type=float, default=0.9)
    rl.add_argument("--top-p", type=float, default=1.0)
    rl.add_argument("--beta", type=float, default=0.005)
    budgets(rl)
    solver_flags(rl)

    predict = commands.add_parser("predict", help="Generate one greedy completion per question.")
    generation_flags(predict, for_reward=False)
    score = commands.add_parser(
        "score", help="Score predictions against a separate local reference file."
    )
    score.add_argument("--predictions", required=True)
    score.add_argument("--reference", required=True)
    score.add_argument("--output")
    score.add_argument("--abs-tol", type=float, default=1e-4)
    score.add_argument("--rel-tol", type=float, default=1e-5)
    solver_flags(score, timeout=600)
    summary = commands.add_parser(
        "summarize", help="Compute the unweighted mean of benchmark accuracies."
    )
    summary.add_argument("--result", action="append", required=True, metavar="NAME=PATH")
    merge = commands.add_parser("merge-policy", help="Export the base plus one or two local adapters.")
    merge.add_argument("--model", default="Qwen/Qwen3-8B")
    merge.add_argument("--sft-adapter")
    merge.add_argument("--rl-adapter")
    merge.add_argument("--output-dir", required=True)
    device_flag(merge, "cuda")
    return parser


def dispatch(args):
    command = args.command
    if command == "evolve":
        from .api import get_client
        from .synthesis.evolution import evolve

        get_client()
        evolve(args)
    elif command == "synthesize-solutions":
        from .api import get_client
        from .synthesis.solutions import solve

        get_client()
        solve(args, solver(args))
    elif command == "prepare-sft":
        from .data import combine_sft

        count = combine_sft(args.or_instruct + args.synthetic, args.output, args.seed)
        print(f"Wrote {count} SFT records to {args.output}.")
    elif command in {"train-sft", "train-lrm"}:
        from .training import train_lrm, train_sft

        (train_sft if command == "train-sft" else train_lrm)(args)
    elif command in {"generate-trajectories", "predict"}:
        from .inference import generate

        generate(args, for_reward=command == "generate-trajectories")
    elif command == "label-trajectories":
        from .api import get_client
        from .data import question, read_records, target_answer, write_records
        from .rewards import label_trajectory
        from .synthesis.prototypes import semantic_judge

        rows = read_records(args.input)
        for row in rows:
            row["question"] = question(row)
            target_answer(row)
            if not isinstance(row.get("completion"), str):
                raise ValueError("Trajectory records must have a completion.")
        execute = solver(args)
        judge = None
        if not args.no_semantic_judge:
            get_client()
            judge = semantic_judge(args.judge_model)
        write_records(args.output, (label_trajectory(row, execute, judge) for row in rows))
        print(f"Wrote {len(rows)} trajectory targets to {args.output}.")
    elif command == "sample-adaptation":
        from .data import sample_adaptation

        quotas = sample_adaptation(file_pairs(args.benchmark), args.output, args.count, args.seed)
        print("Sampled: " + ", ".join(f"{name}={count}" for name, count in quotas.items()))
    elif command == "train-rl":
        from .api import get_client
        from .grpo import train_rl

        if not args.no_prototype:
            get_client()
        if args.model == "Qwen/Qwen3-8B" and not args.sft_adapter:
            raise ValueError("Pass --sft-adapter when starting from Qwen/Qwen3-8B.")
        train_rl(args, solver(args))
    elif command == "score":
        from .evaluation import evaluate

        evaluate(args, solver(args))
    elif command == "summarize":
        from .evaluation import summarize

        summarize(file_pairs(args.result))
    elif command == "merge-policy":
        from .inference import merge

        merge(args)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        dispatch(args)
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        parser.exit(1, f"logic-tgrpo: {exc}\n")
