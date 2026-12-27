"""Model loading and Qwen3 thinking budgets for the training and inference commands."""

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    GenerationConfig,
)

from .prompts import THINK_CLOSE

POLICY = "Qwen/Qwen3-8B"
REWARD_MODEL = "Qwen/Qwen3-1.7B"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def device_for(choice):
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use a CUDA-enabled PyTorch environment or --device cpu.")
    return torch.device(choice)


def model_dtype(device):
    return torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32


def load_tokenizer(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must define eos_token.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_policy(base_path, device, *, sft_adapter=None, rl_adapter=None):
    tokenizer = load_tokenizer(base_path)
    model = AutoModelForCausalLM.from_pretrained(base_path, dtype=model_dtype(device))
    model = model.to(device)
    for adapter in (sft_adapter, rl_adapter):
        if adapter:
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload(safe_merge=True)
            # PEFT leaves the former adapter's metadata on the newly merged base.
            if hasattr(model, "peft_config"):
                delattr(model, "peft_config")
    return model, tokenizer


def regression_model(base_path, device, adapter=None):
    tokenizer = load_tokenizer(base_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_path,
        num_labels=1,
        problem_type="regression",
        dtype=model_dtype(device),
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model = model.to(device)
    return (PeftModel.from_pretrained(model, adapter) if adapter else model), tokenizer


class LogicScorer:
    def __init__(self, base, adapter, device, max_length=4096):
        self.device = device_for(device)
        self.model, self.tokenizer = regression_model(base, self.device, adapter)
        self.model.eval()
        self.max_length = max_length

    @torch.inference_mode()
    def __call__(self, prompts):
        batch = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(self.device)
        return self.model(**batch).logits.flatten().float().cpu().tolist()


class ThinkingBudget:
    """A logits processor that can force the closing tag and cap the answer per sequence."""

    def __init__(self, prompt_length, closing_id, eos_id, thinking_tokens, answer_tokens):
        self.prompt_length = prompt_length
        self.closing_id = closing_id
        self.eos_id = eos_id
        self.thinking_tokens = thinking_tokens
        self.answer_tokens = answer_tokens

    def __call__(self, input_ids, scores):
        generated = input_ids[:, self.prompt_length :]
        count = generated.size(1)
        if count:
            closes = generated == self.closing_id
            has_closed = closes.any(dim=1)
            first_close = closes.long().argmax(dim=1)
        else:
            has_closed = torch.zeros(generated.size(0), dtype=torch.bool, device=generated.device)
            first_close = torch.zeros_like(has_closed, dtype=torch.long)
        force_close = ~has_closed & (count >= self.thinking_tokens - 1)
        force_end = has_closed & ((count - first_close - 1) >= self.answer_tokens)
        scores[:, self.eos_id] = scores[:, self.eos_id].masked_fill(~has_closed, -torch.inf)
        scores.masked_fill_((force_close | force_end)[:, None], -torch.inf)
        scores[:, self.closing_id] = scores[:, self.closing_id].masked_fill(force_close, 0.0)
        scores[:, self.eos_id] = scores[:, self.eos_id].masked_fill(force_end, 0.0)
        return scores


def closing_id(tokenizer):
    ids = tokenizer.encode(THINK_CLOSE, add_special_tokens=False)
    if len(ids) != 1 or ids[0] in {
        tokenizer.unk_token_id,
        tokenizer.eos_token_id,
        tokenizer.pad_token_id,
    }:
        raise ValueError(
            "Reasoning commands require a Qwen3-compatible tokenizer with a single </think> token."
        )
    return ids[0]


@torch.inference_mode()
def generate_ids(
    model,
    tokenizer,
    prompts,
    *,
    thinking,
    max_prompt_length,
    thinking_tokens,
    answer_tokens,
    temperature,
    top_p,
):
    from transformers import LogitsProcessorList

    inputs = tokenizer(
        prompts,
        padding=True,
        padding_side="left",
        return_tensors="pt",
        add_special_tokens=False,
        return_token_type_ids=False,
    ).to(model.device)
    width = inputs["input_ids"].size(1)
    if width > max_prompt_length:
        raise ValueError(
            f"A prompt is {width} tokens; increase --max-prompt-length ({max_prompt_length})."
        )
    eos = tokenizer.eos_token_id
    processors = LogitsProcessorList()
    if thinking:
        processors.append(
            ThinkingBudget(width, closing_id(tokenizer), eos, thinking_tokens, answer_tokens)
        )
    config = GenerationConfig(
        max_new_tokens=thinking_tokens + answer_tokens if thinking else answer_tokens,
        do_sample=temperature > 0,
        eos_token_id=eos,
        bos_token_id=model.config.bos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
        **({"temperature": temperature, "top_p": top_p, "top_k": 0} if temperature > 0 else {}),
    )
    was_training = model.training
    model.eval()
    try:
        generated = model.generate(**inputs, generation_config=config, logits_processor=processors)
    finally:
        model.train(was_training)
    prompt_ids = [
        ids[mask.bool()].tolist() for ids, mask in zip(inputs["input_ids"], inputs["attention_mask"])
    ]
    completion_ids = []
    for ids in generated[:, width:].tolist():
        if eos in ids:
            ids = ids[: ids.index(eos) + 1]
        completion_ids.append(ids)
    return prompt_ids, completion_ids


def decode_completion(tokenizer, ids):
    stop = tokenizer.eos_token_id
    if stop in ids:
        ids = ids[: ids.index(stop)]
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
