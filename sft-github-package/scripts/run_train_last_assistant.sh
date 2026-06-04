#!/usr/bin/env bash
set -euo pipefail

TRAIN_FILE="${TRAIN_FILE:-data/sample_train.json}"
MODEL_PATH="${MODEL_PATH:-/path/to/qwen-model}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/qwen_lora_last_assistant}"
TOOLS_FILE="${TOOLS_FILE:-configs/tools_travel.json}"

mkdir -p "${OUTPUT_DIR}"

python scripts/train_lora_last_assistant.py \
  --train_file "${TRAIN_FILE}" \
  --model_name_or_path "${MODEL_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --tools_file "${TOOLS_FILE}" \
  --max_seq_length 4096 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 2e-5 \
  --num_train_epochs 1 \
  --warmup_ratio 0.03 \
  --logging_steps 10 \
  --save_steps 1000 \
  --save_total_limit 3 \
  --lr_scheduler_type cosine \
  --bf16 \
  --gradient_checkpointing
