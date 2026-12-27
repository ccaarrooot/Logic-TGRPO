"""Generate reward-model rollouts and single-pass benchmark predictions."""

from transformers import set_seed

from .data import first_text, question, read_records, target_answer, write_records
from .modeling import decode_completion, device_for, generate_ids, load_policy
from .prompts import rollout_prompt, sft_prompt


def generate(args, *, for_reward=False):
    if for_reward and (args.temperature <= 0 or not 0 < args.top_p <= 1):
        raise ValueError("Trajectory sampling needs positive temperature and 0 < top-p <= 1.")
    set_seed(args.seed)
    device = device_for(args.device)
    rows = read_records(args.input)
    model, tokenizer = load_policy(
        args.model,
        device,
        sft_adapter=args.sft_adapter,
        rl_adapter=getattr(args, "rl_adapter", None),
    )
    thinking = for_reward or args.mode == "thinking"

    def run(prompts):
        _, ids = generate_ids(
            model,
            tokenizer,
            prompts,
            thinking=thinking,
            max_prompt_length=args.max_prompt_length,
            thinking_tokens=args.thinking_tokens,
            answer_tokens=args.answer_tokens,
            temperature=args.temperature if for_reward else 0.0,
            top_p=args.top_p if for_reward else 1.0,
        )
        return [decode_completion(tokenizer, response) for response in ids]

    def outputs():
        if for_reward:
            for row in rows:
                text = question(row)
                prototype = first_text(row, "prototype", "category")
                gold = target_answer(row)
                prompt = rollout_prompt(tokenizer, text, prototype=prototype)
                for start in range(0, args.generations, args.batch_size):
                    count = min(args.batch_size, args.generations - start)
                    for completion in run([prompt] * count):
                        yield {
                            "question": text,
                            "answer": gold,
                            "prototype": prototype,
                            "completion": completion,
                        }
        else:
            for start in range(0, len(rows), args.batch_size):
                texts = [question(row) for row in rows[start : start + args.batch_size]]
                prompts = [
                    rollout_prompt(tokenizer, text) if thinking else sft_prompt(text) for text in texts
                ]
                for text, completion in zip(texts, run(prompts), strict=True):
                    yield {"question": text, "completion": completion}

    write_records(args.output, outputs())
    print(f"Wrote generations to {args.output}.")


def merge(args):
    model, tokenizer = load_policy(
        args.model,
        device_for(args.device),
        sft_adapter=args.sft_adapter,
        rl_adapter=args.rl_adapter,
    )
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
