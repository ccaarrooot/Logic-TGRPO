"""LoRA fine-tuning for the policy and the logical reward regressor."""

import math

from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    DataCollatorForSeq2Seq,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .data import first_text, number, read_records
from .modeling import (
    LORA_TARGETS,
    device_for,
    load_policy,
    model_dtype,
    regression_model,
)


def arguments(args, device, *, has_eval=False):
    import torch

    return TrainingArguments(
        output_dir=args.output_dir,
        use_cpu=device.type == "cpu",
        bf16=model_dtype(device) == torch.bfloat16,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=device.type == "cuda",
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        seed=args.seed,
        optim="adamw_torch",
        logging_steps=5,
        save_strategy="steps",
        save_steps=args.save_steps,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=args.save_steps if has_eval else None,
        save_total_limit=2,
        report_to="none",
    )


def encode_sft(rows, tokenizer, max_length):
    examples = []
    skipped = 0
    for row in rows:
        prompt = first_text(row, "prompt")
        completion = first_text(row, "completion")
        if not prompt or not completion:
            raise ValueError("SFT rows must contain prompt and completion. Run prepare-sft first.")
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        # Use the original response whitespace at the assistant boundary.
        target = tokenizer.encode(row["completion"], add_special_tokens=False)
        if not target or target[-1] != tokenizer.eos_token_id:
            target.append(tokenizer.eos_token_id)
        if len(prefix) + len(target) > max_length:
            skipped += 1
            continue
        examples.append(
            {
                "input_ids": prefix + target,
                "labels": [-100] * len(prefix) + target,
                "attention_mask": [1] * (len(prefix) + len(target)),
            }
        )
    if not examples:
        raise ValueError("No SFT examples fit the sequence limit.")
    if skipped:
        print(f"Skipped {skipped} over-limit records to avoid training on partial code.")
    return Dataset.from_list(examples)


def train_sft(args):
    set_seed(args.seed)
    device = device_for(args.device)
    model, tokenizer = load_policy(args.model, device)
    rows = encode_sft(read_records(args.input), tokenizer, args.max_length)
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.rank,
            lora_alpha=2 * args.rank,
            lora_dropout=0.05,
            target_modules=LORA_TARGETS,
        ),
    )
    if device.type == "cuda":
        model.config.use_cache = False
    trainer = Trainer(
        model=model,
        args=arguments(args, device),
        train_dataset=rows,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True),
    )
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


def encode_lrm(path, tokenizer, max_length):
    examples = []
    for row in read_records(path):
        prompt, reward = row.get("prompt"), number(row.get("reward"))
        if not isinstance(prompt, str) or not prompt.strip() or reward is None:
            raise ValueError("LRM rows must contain a prompt and a finite numerical reward.")
        examples.append(
            {
                **tokenizer(prompt, truncation=True, max_length=max_length, return_token_type_ids=False),
                "labels": reward,
            }
        )
    return Dataset.from_list(examples)


def train_lrm(args):
    set_seed(args.seed)
    device = device_for(args.device)
    model, tokenizer = regression_model(args.model, device)
    train_data = encode_lrm(args.input, tokenizer, args.max_length)
    eval_data = encode_lrm(args.eval_input, tokenizer, args.max_length) if args.eval_input else None
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=args.rank,
            lora_alpha=2 * args.rank,
            lora_dropout=0.05,
            target_modules=LORA_TARGETS,
            modules_to_save=["score"],
        ),
    )
    if device.type == "cuda":
        model.config.use_cache = False

    def metrics(prediction):
        predicted, labels = prediction
        diff = predicted.reshape(-1) - labels.reshape(-1)
        return {"mse": float((diff * diff).mean()), "rmse": math.sqrt(float((diff * diff).mean()))}

    trainer = Trainer(
        model=model,
        args=arguments(args, device, has_eval=eval_data is not None),
        train_dataset=train_data,
        eval_dataset=eval_data,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=metrics if eval_data is not None else None,
    )
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
