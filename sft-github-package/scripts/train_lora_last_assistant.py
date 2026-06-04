#!/usr/bin/env python3
# coding: utf-8

import argparse
import json
import os
from typing import Any, Dict, List, Optional

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from inspect_dataset import ChatDataset, DataCollatorForCausal


class ConsoleLossCallback(TrainerCallback):
    def __init__(self, log_file: str = "") -> None:
        self.log_file = log_file
        self.file_handle = None
        if log_file:
            log_dir = os.path.dirname(log_file)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            self.file_handle = open(log_file, "a", encoding="utf-8")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        step = state.global_step
        loss = logs.get("loss", logs.get("train_loss"))
        lr = logs.get("learning_rate")
        message = f"step={step}"
        if loss is not None:
            message += f" | loss={loss:.6f}"
        if lr is not None:
            message += f" | lr={lr:.6e}"
        print(message, flush=True)
        if self.file_handle:
            self.file_handle.write(message + "\n")
            self.file_handle.flush()

    def on_train_end(self, args, state, control, **kwargs):
        if self.file_handle:
            self.file_handle.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA SFT for Qwen-style chat models.")
    parser.add_argument("--train_file", required=True, help="JSON or JSONL training file.")
    parser.add_argument("--model_name_or_path", required=True, help="Base model path or model id.")
    parser.add_argument("--output_dir", required=True, help="Directory for the LoRA adapter.")
    parser.add_argument("--tools_file", default="", help="Optional tool schema JSON list.")
    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--local_files_only", action="store_true")

    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--lr_scheduler_type", default="cosine")

    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--dataloader_num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_file", default="")

    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--target_modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument(
        "--train_all_assistant_turns",
        action="store_true",
        help="By default only the last assistant message contributes to loss. Enable this to train on every assistant turn.",
    )
    return parser.parse_args()


def load_tools(path: str) -> Optional[List[Dict[str, Any]]]:
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as f:
        tools = json.load(f)
    if not isinstance(tools, list):
        raise ValueError("tools_file must contain a JSON array.")
    return tools


def build_lora_model(base_model, args: argparse.Namespace):
    target_modules = [name.strip() for name in args.target_modules.split(",") if name.strip()]
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()
    return model


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False

    if args.bf16:
        model = model.to(dtype=torch.bfloat16)
    elif args.fp16:
        model = model.to(dtype=torch.float16)

    model = build_lora_model(model, args)

    train_dataset = ChatDataset(
        args.train_file,
        tokenizer,
        args.max_seq_length,
        only_last_assistant=not args.train_all_assistant_turns,
        default_tools=load_tools(args.tools_file),
    )
    data_collator = DataCollatorForCausal(tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        logging_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        lr_scheduler_type=args.lr_scheduler_type,
        optim="adamw_torch",
        bf16=args.bf16,
        fp16=args.fp16 and not args.bf16,
        dataloader_num_workers=args.dataloader_num_workers,
        report_to=[],
        remove_unused_columns=False,
        seed=args.seed,
        save_safetensors=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=[ConsoleLossCallback(args.log_file)],
    )

    trainer.train()
    trainer.save_state()
    trainer.save_model(args.output_dir)
    print("Training complete. Adapter saved to:", args.output_dir)


if __name__ == "__main__":
    main()
