#!/usr/bin/env python3
# coding: utf-8

import argparse
import inspect
import json
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoTokenizer


def supports_tools_kw(tokenizer: AutoTokenizer) -> bool:
    try:
        sig = inspect.signature(tokenizer.apply_chat_template)
        return any(param.name == "tools" for param in sig.parameters.values())
    except Exception:
        return False


def load_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    if content.lstrip().startswith("["):
        data = json.loads(content)
        if not isinstance(data, list):
            raise ValueError("JSON array expected.")
        return data

    rows = []
    for line in content.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


class ChatDataset:
    def __init__(
        self,
        path: str,
        tokenizer: AutoTokenizer,
        max_seq_length: int,
        only_last_assistant: bool = False,
        default_tools: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.only_last_assistant = only_last_assistant
        self.use_tools_kw = supports_tools_kw(tokenizer)
        self.examples = []

        for raw in load_json_or_jsonl(path):
            messages = raw.get("messages") or raw.get("conversation")
            if isinstance(messages, list):
                item = {"messages": messages}
                if isinstance(raw.get("tools"), list):
                    item["tools"] = raw["tools"]
                elif default_tools:
                    item["tools"] = default_tools
                self.examples.append(item)

        if not self.examples:
            raise ValueError("No valid samples found. Each sample needs messages or conversation.")

    def __len__(self) -> int:
        return len(self.examples)

    def apply_template(self, messages, tools=None, tokenize=True, return_tensors=None):
        kwargs = {"tokenize": tokenize, "add_generation_prompt": False}
        if return_tensors is not None:
            kwargs["return_tensors"] = return_tensors
        if tools and self.use_tools_kw:
            kwargs["tools"] = tools
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        example = self.examples[idx]
        messages = example["messages"]
        tools = example.get("tools")
        full_ids = self.apply_template(messages, tools=tools, tokenize=True)
        total_len = len(full_ids)

        assistant_spans = []
        prev_len = 0
        for i, message in enumerate(messages):
            prefix_ids = self.apply_template(messages[: i + 1], tools=tools, tokenize=True)
            cur_len = len(prefix_ids)
            if message.get("role") == "assistant" and cur_len > prev_len:
                assistant_spans.append((prev_len, cur_len))
            prev_len = cur_len

        assistant_mask = torch.zeros(total_len, dtype=torch.bool)
        if self.only_last_assistant:
            if assistant_spans:
                start, end = assistant_spans[-1]
                assistant_mask[start:end] = True
        else:
            for start, end in assistant_spans:
                assistant_mask[start:end] = True

        if total_len > self.max_seq_length:
            overflow = total_len - self.max_seq_length
            full_ids = full_ids[overflow:]
            assistant_mask = assistant_mask[overflow:]

        input_ids = torch.tensor(full_ids, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        labels = input_ids.clone()
        labels[~assistant_mask] = -100
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


class DataCollatorForCausal:
    def __init__(self, tokenizer: AutoTokenizer) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        input_ids = [f["input_ids"] for f in features]
        attention_mask = [f["attention_mask"] for f in features]
        labels = [f["labels"] for f in features]

        return {
            "input_ids": torch.nn.utils.rnn.pad_sequence(
                input_ids,
                batch_first=True,
                padding_value=self.tokenizer.pad_token_id,
            ),
            "attention_mask": torch.nn.utils.rnn.pad_sequence(
                attention_mask,
                batch_first=True,
                padding_value=0,
            ),
            "labels": torch.nn.utils.rnn.pad_sequence(
                labels,
                batch_first=True,
                padding_value=-100,
            ),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect assistant-only SFT loss mask.")
    parser.add_argument("--data_file", required=True)
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--tools_file", default="")
    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--only_last_assistant", action="store_true")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--show_full_decoded", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    default_tools = None
    if args.tools_file:
        with open(args.tools_file, "r", encoding="utf-8") as f:
            default_tools = json.load(f)

    dataset = ChatDataset(
        args.data_file,
        tokenizer,
        args.max_seq_length,
        only_last_assistant=args.only_last_assistant,
        default_tools=default_tools,
    )

    print(f"samples: {len(dataset)}")
    for idx in range(min(args.num_samples, len(dataset))):
        item = dataset[idx]
        labels = item["labels"]
        loss_tokens = int((labels != -100).sum().item())
        total_tokens = int(item["input_ids"].numel())
        print(f"sample={idx} total_tokens={total_tokens} loss_tokens={loss_tokens}")
        if args.show_full_decoded:
            print(tokenizer.decode(item["input_ids"], skip_special_tokens=False))


if __name__ == "__main__":
    main()
