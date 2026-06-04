#!/usr/bin/env python3
# coding: utf-8

import argparse
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into a base model.")
    parser.add_argument("--base_model", required=True, help="Base model path or model id.")
    parser.add_argument("--adapter_path", required=True, help="LoRA adapter directory.")
    parser.add_argument("--output_dir", required=True, help="Merged model output directory.")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--device_map_auto", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    torch_dtype = None
    if args.bf16:
        torch_dtype = torch.bfloat16
    elif args.fp16:
        torch_dtype = torch.float16

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
        device_map="auto" if args.device_map_auto else None,
        torch_dtype=torch_dtype,
    )

    lora_model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=False)
    merged_model = lora_model.merge_and_unload()

    merged_model.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)
    print("Merged model saved to:", args.output_dir)


if __name__ == "__main__":
    main()
