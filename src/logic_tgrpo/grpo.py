"""Train the SFT policy with raw Logic-TGRPO rewards and unlabeled questions."""

import os

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import set_seed
from trl import GRPOConfig, GRPOTrainer

from .data import load_unlabeled
from .modeling import (
    LORA_TARGETS,
    LogicScorer,
    decode_completion,
    device_for,
    generate_ids,
    load_policy,
    model_dtype,
)
from .prompts import rollout_prompt
from .rewards import GroupReward
from .synthesis.prototypes import PrototypeJudge, load_prototypes


class LogicTGRPOTrainer(GRPOTrainer):
    """Use TRL for the clipped objective and optimization; preserve the raw reward as A."""

    def __init__(self, *args, budgets, **kwargs):
        self.budgets = budgets
        self._raw_rewards = None
        super().__init__(*args, **kwargs)
        if self.accelerator.num_processes != 1 or len(self.reward_funcs) != 1:
            raise ValueError("Logic-TGRPO expects one process and one composite reward function.")

    def _generate_single_turn(self, prompts, images):
        if images is not None:
            raise ValueError("Logic-TGRPO expects text-only optimization problems.")
        model = self.accelerator.unwrap_model(self.model_wrapped)
        ids, completions = [], []
        batch_size = self.budgets["batch_size"]
        options = {k: v for k, v in self.budgets.items() if k != "batch_size"}
        for start in range(0, len(prompts), batch_size):
            prompt_ids, response_ids = generate_ids(
                model,
                self.processing_class,
                prompts[start : start + batch_size],
                thinking=True,
                **options,
            )
            ids.extend(prompt_ids)
            completions.extend(response_ids)
        return ids, completions, None, {}

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        reward_matrix = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        self._raw_rewards = reward_matrix[:, 0]
        return reward_matrix

    def _generate_and_score_completions(self, inputs):
        self._raw_rewards = None
        batch = super()._generate_and_score_completions(inputs)
        if self._raw_rewards is None or self._raw_rewards.shape != batch["advantages"].shape:
            raise RuntimeError("TRL reward batch did not align with the sampled completions.")
        batch["advantages"] = self._raw_rewards
        self._raw_rewards = None
        return batch


def train_rl(args, solver):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Launch this release with one process to keep rollout groups together.")
    if not args.no_logic and not args.lrm_adapter:
        raise ValueError("Provide --lrm-adapter or select the --no-logic ablation.")
    if not args.no_prototype and not args.prototypes:
        raise ValueError("Provide --prototypes or select the --no-prototype ablation.")
    if args.generations < 2 or args.temperature <= 0 or not 0 < args.top_p <= 1:
        raise ValueError(
            "RL requires at least two generations, positive temperature, and 0 < top-p <= 1."
        )
    samples = load_unlabeled(args.input)
    set_seed(args.seed)
    device = device_for(args.device)
    model, tokenizer = load_policy(args.model, device, sft_adapter=args.sft_adapter)
    dataset = Dataset.from_list(
        [
            {"question": row["question"], "prompt": rollout_prompt(tokenizer, row["question"])}
            for row in samples
        ]
    )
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
    scorer = (
        None
        if args.no_logic
        else LogicScorer(
            args.lrm_base,
            args.lrm_adapter,
            args.lrm_device,
            args.lrm_max_length,
        )
    )
    judge = (
        None if args.no_prototype else PrototypeJudge(load_prototypes(args.prototypes), args.judge_model)
    )
    group_reward = GroupReward(solver, scorer, judge)

    def reward_fn(prompts, completions, completion_ids, question, **kwargs):
        if len(question) % args.generations:
            raise ValueError("Incomplete reward group.")
        rewards = []
        for offset in range(0, len(question), args.generations):
            end = offset + args.generations
            if len(set(question[offset:end])) != 1:
                raise ValueError("An RL reward group contains multiple problems.")
            texts = [decode_completion(tokenizer, ids) for ids in completion_ids[offset:end]]
            rewards.extend(group_reward(question[offset], texts))
        return rewards

    config = GRPOConfig(
        output_dir=args.output_dir,
        use_cpu=device.type == "cpu",
        bf16=model_dtype(device) == torch.bfloat16,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=device.type == "cuda",
        gradient_checkpointing_kwargs={"use_reentrant": False},
        generation_batch_size=args.generations,
        num_generations=args.generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.thinking_tokens + args.answer_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        adam_beta2=0.95,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        beta=args.beta,
        epsilon=0.2,
        scale_rewards="none",
        loss_type="grpo",
        disable_dropout=True,
        use_vllm=False,
        logging_steps=1,
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
    )
    trainer = LogicTGRPOTrainer(
        model=model,
        processing_class=tokenizer,
        args=config,
        train_dataset=dataset,
        reward_funcs=reward_fn,
        budgets={
            "batch_size": args.rollout_batch_size,
            "max_prompt_length": args.max_prompt_length,
            "thinking_tokens": args.thinking_tokens,
            "answer_tokens": args.answer_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
        },
    )
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
