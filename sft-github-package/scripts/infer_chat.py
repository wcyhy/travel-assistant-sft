#!/usr/bin/env python3
# coding: utf-8

import argparse
import inspect
import json
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def supports_tools_kw(tokenizer) -> bool:
    try:
        sig = inspect.signature(tokenizer.apply_chat_template)
        return any(param.name == "tools" for param in sig.parameters.values())
    except Exception:
        return False


def load_tools(path: str) -> Optional[list]:
    if not path:
        return None
    with open(path, "r", encoding="utf-8") as f:
        tools = json.load(f)
    if not isinstance(tools, list):
        raise ValueError("tools_file must contain a JSON array.")
    return tools


def extract_assistant(decoded: str) -> str:
    start_tag = "<|im_start|>assistant"
    end_tag = "<|im_end|>"
    if start_tag in decoded:
        content = decoded[decoded.rfind(start_tag) + len(start_tag):]
        if content.startswith("\n"):
            content = content[1:]
        if end_tag in content:
            content = content.split(end_tag, 1)[0]
        return content.strip()
    return decoded.strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run chat inference with a merged SFT model.")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--message", required=True)
    parser.add_argument("--system_prompt", default="You are a helpful travel assistant.")
    parser.add_argument("--tools_file", default="")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--device_map_auto", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--show_template", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch_dtype = None
    if args.bf16:
        torch_dtype = torch.bfloat16
    elif args.fp16:
        torch_dtype = torch.float16

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    messages = [
        {"role": "system", "content": args.system_prompt},
        {"role": "user", "content": args.message},
    ]
    tools = load_tools(args.tools_file)

    template_kwargs = {"add_generation_prompt": True}
    if tools and supports_tools_kw(tokenizer):
        template_kwargs["tools"] = tools

    if args.show_template:
        print(tokenizer.apply_chat_template(messages, tokenize=False, **template_kwargs))
        return

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
        torch_dtype=torch_dtype,
        device_map="auto" if args.device_map_auto else None,
    )
    if hasattr(model, "config"):
        model.config.use_cache = True

    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_tensors="pt",
        **template_kwargs,
    ).to(model.device)

    eos_ids = []
    if tokenizer.eos_token_id is not None:
        eos_ids.append(tokenizer.eos_token_id)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id not in (-1, tokenizer.eos_token_id):
        eos_ids.append(im_end_id)

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=eos_ids or tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=args.do_sample,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        )

    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=False)
    print(extract_assistant(decoded))


if __name__ == "__main__":
    main()
