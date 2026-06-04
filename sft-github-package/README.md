# Travel Assistant SFT

This repository contains the SFT part of a travel assistant project. The goal is to fine-tune a Qwen-style causal language model so it learns assistant response format, tool-call behavior, and final-answer style for an agent workflow.

The package intentionally excludes private data, local machine paths, API keys, model weights, checkpoints, and publisher metadata. Put your own base model and dataset under local paths when running the scripts.

## What This SFT Does

- Trains with Qwen chat template data.
- Supports samples with `messages` or `conversation`.
- Supports optional function tool schemas.
- Masks loss to assistant messages only.
- Supports a stricter `--only_last_assistant` mode for multi-turn function-calling data.
- Uses LoRA for lightweight fine-tuning.
- Provides scripts for dataset inspection, training, LoRA merge, and inference.

## Repository Layout

```text
.
|-- configs/
|   `-- tools_travel.json
|-- data/
|   `-- sample_train.json
|-- docs/
|   `-- evaluation.md
|-- scripts/
|   |-- inspect_dataset.py
|   |-- infer_chat.py
|   |-- merge_lora.py
|   |-- run_train_last_assistant.sh
|   `-- train_lora_last_assistant.py
|-- .gitignore
|-- requirements.txt
`-- README.md
```

## Data Format

Each sample is a JSON object containing either `messages` or `conversation`.

```json
{
  "messages": [
    {"role": "system", "content": "You are a travel assistant."},
    {"role": "user", "content": "How do I get from West Lake to Lingyin Temple?"},
    {
      "role": "assistant",
      "tool_calls": [
        {
          "id": "call_route_001",
          "type": "function",
          "function": {
            "name": "query_route",
            "arguments": "{\"start_location\":\"West Lake\",\"end_location\":\"Lingyin Temple\",\"city_code\":\"330100\"}"
          }
        }
      ]
    },
    {"role": "tool", "tool_call_id": "call_route_001", "content": "{\"summary\":\"Bus route found.\"}"},
    {"role": "assistant", "content": "You can take the bus route returned by the map service."}
  ]
}
```

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Inspect the assistant-only loss mask:

```bash
python scripts/inspect_dataset.py \
  --data_file data/sample_train.json \
  --model_name_or_path /path/to/qwen-model \
  --max_seq_length 4096 \
  --only_last_assistant \
  --show_full_decoded
```

Train LoRA:

```bash
bash scripts/run_train_last_assistant.sh
```

Or run training directly:

```bash
python scripts/train_lora_last_assistant.py \
  --train_file data/sample_train.json \
  --model_name_or_path /path/to/qwen-model \
  --output_dir outputs/qwen_lora_last_assistant \
  --tools_file configs/tools_travel.json \
  --max_seq_length 4096 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 2e-5 \
  --num_train_epochs 1 \
  --bf16 \
  --gradient_checkpointing
```

Merge LoRA into the base model:

```bash
python scripts/merge_lora.py \
  --base_model /path/to/qwen-model \
  --adapter_path outputs/qwen_lora_last_assistant \
  --output_dir outputs/qwen_lora_merged \
  --bf16
```

Run inference:

```bash
python scripts/infer_chat.py \
  --model_path outputs/qwen_lora_merged \
  --tools_file configs/tools_travel.json \
  --message "Recommend a hotel in Shanghai near the Bund."
```

## Interview Summary

The SFT part is mainly for agent behavior alignment, not for storing travel knowledge. Knowledge and real-time facts should still come from RAG and external tools. The fine-tuned model learns when to call tools, how to format function calls, and how to summarize tool results into a user-facing answer.
