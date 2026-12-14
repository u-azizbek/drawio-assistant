"""LoRA fine-tuning: teach a small chat model to answer requests with Mermaid flowcharts.

    python scripts/finetune_llm.py                          # settings from configs/model_config.yaml
    python scripts/finetune_llm.py --epochs 1 --max-steps 5 # quick smoke run

Training data: the cleaned dataset split plus synthetic generation and edit examples
(scripts/make_synthetic_data.py). Only the answer tokens contribute to the loss (the prompt is
masked out). Prompts are exactly the ones the assistant uses at inference time, without
few-shot examples.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drawio_assistant.llm_utils import build_edit_messages, build_messages  # noqa: E402
from drawio_assistant.mermaid import parse_mermaid  # noqa: E402


def prompt_for(row: dict) -> list[dict]:
    """Generation rows have an instruction; edit rows also carry the diagram being edited."""
    if row.get("diagram"):
        return build_edit_messages(parse_mermaid(row["diagram"]), row["instruction"], few_shot=False)
    return build_messages(row["instruction"], few_shot=False)


def encode(tokenizer, messages: list[dict], answer: str, max_length: int) -> dict:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": answer}], tokenize=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    ids = tokenizer(full, add_special_tokens=False)["input_ids"][:max_length]
    labels = [-100] * min(len(prompt_ids), len(ids)) + ids[len(prompt_ids):]
    return {"input_ids": ids, "labels": labels[:len(ids)]}


def batches(examples: list[dict], size: int, pad_id: int, rng: random.Random):
    order = list(range(len(examples)))
    rng.shuffle(order)
    for i in range(0, len(order), size):
        chunk = [examples[j] for j in order[i:i + size]]
        width = max(len(e["input_ids"]) for e in chunk)
        ids = torch.full((len(chunk), width), pad_id)
        labels = torch.full((len(chunk), width), -100)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for k, e in enumerate(chunk):
            n = len(e["input_ids"])
            ids[k, :n], labels[k, :n], mask[k, :n] = torch.tensor(e["input_ids"]), torch.tensor(e["labels"]), 1
        yield ids, labels, mask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/model_config.yaml"))
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-steps", type=int, help="stop after this many optimiser steps")
    ap.add_argument("--base-model")
    ap.add_argument("--output-dir")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    train_cfg, lora_cfg = cfg["training"], cfg["lora"]
    base_model = args.base_model or cfg["base_model"]
    out_dir = Path(args.output_dir or ROOT / cfg["output_dir"])
    epochs = args.epochs or train_cfg["epochs"]
    torch.manual_seed(train_cfg["seed"])
    rng = random.Random(train_cfg["seed"])

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    files = cfg.get("train_files") or [cfg["train_file"]]
    rows = [json.loads(l) for f in files for l in (ROOT / f).read_text().splitlines() if l.strip()]
    examples = [encode(tokenizer, prompt_for(r), r["mermaid"], train_cfg["max_length"]) for r in rows]
    print(f"{len(examples)} training examples from {', '.join(files)}, base model {base_model}")

    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(r=lora_cfg["r"], lora_alpha=lora_cfg["alpha"],
                                             lora_dropout=lora_cfg["dropout"],
                                             target_modules=lora_cfg["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=train_cfg["learning_rate"])
    steps_per_epoch = math.ceil(len(examples) / train_cfg["batch_size"])
    total = min(epochs * steps_per_epoch, args.max_steps or 10**9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: max(0.0, 1 - s / total))

    model.train()
    step, t0 = 0, time.perf_counter()
    for epoch in range(epochs):
        losses = []
        for ids, labels, mask in batches(examples, train_cfg["batch_size"], pad_id, rng):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(loss.item())
            step += 1
            if step >= total:
                break
        print(f"epoch {epoch + 1}: mean loss {sum(losses) / len(losses):.4f} "
              f"({step} steps, {time.perf_counter() - t0:.0f} s)")
        if step >= total:
            break

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"saved LoRA adapter to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
