from __future__ import annotations

import argparse
import random
from pathlib import Path

from datasets import load_dataset
import torch
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    print("train_openbookqa_lora: start", flush=True)
    parser = argparse.ArgumentParser(description="LoRA-tune a checkpoint on OpenBookQA train.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--simple-targets", action="store_true")
    args = parser.parse_args()
    print("train_openbookqa_lora: parsed args", flush=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("train_openbookqa_lora: loading tokenizer", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("train_openbookqa_lora: loading model", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map={"": "cuda:0"},
        trust_remote_code=True,
    )
    model.config.use_cache = False
    print("train_openbookqa_lora: model loaded", flush=True)
    if not args.simple_targets:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=_target_modules(args.simple_targets),
    )
    model = get_peft_model(model, lora)
    print("train_openbookqa_lora: lora attached", flush=True)
    model.print_trainable_parameters()
    model.train()

    print("train_openbookqa_lora: loading dataset", flush=True)
    dataset = list(load_dataset("allenai/openbookqa", "main", split="train"))
    random.shuffle(dataset)
    optimizer = AdamW(model.parameters(), lr=args.lr)

    step = 0
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(total=args.max_steps, desc="OpenBookQA LoRA")
    while step < args.max_steps:
        for row in dataset:
            batch = _encode_example(tokenizer, row, args.max_length)
            batch = {key: value.to(model.device) for key, value in batch.items()}
            loss = model(**batch).loss / args.grad_accum
            loss.backward()

            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            step += 1
            progress.update(1)
            if step >= args.max_steps:
                break

    progress.close()
    model.eval()
    merged = model.merge_and_unload()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    print(f"Saved tuned model to: {output}")


def _encode_example(tokenizer: AutoTokenizer, row: dict[str, object], max_length: int) -> dict[str, torch.Tensor]:
    question = str(row["question_stem"]).strip()
    choices = row["choices"]
    labels = list(choices["label"])
    texts = list(choices["text"])
    answer = str(row["answerKey"]).strip()
    answer_text = str(texts[labels.index(answer)]).strip()

    prompt = _chat_prompt(tokenizer, question)
    full_text = f"{prompt}{answer_text}"
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    encoded = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    labels_tensor = encoded["input_ids"].clone()
    labels_tensor[:, : min(len(prompt_ids), labels_tensor.shape[1])] = -100
    encoded["labels"] = labels_tensor
    return encoded


def _chat_prompt(tokenizer: AutoTokenizer, question: str) -> str:
    messages = [{"role": "user", "content": question}]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return question


def _target_modules(simple: bool) -> list[str]:
    if simple:
        return ["q_proj", "v_proj"]
    return [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]


if __name__ == "__main__":
    main()
