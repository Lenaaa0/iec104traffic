#!/usr/bin/env bash
# Train the new unified instruction adapter (normal/flood/tamper) from base.
# This writes only to output/tamper_v1; no existing adapter is overwritten.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=.
export PYTHONUSERBASE=/root/autodl-tmp/users/zln/.local
export PATH=/root/miniconda3/bin:$PATH
export HF_HUB_OFFLINE=1
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

OUT=iec104_native/output/tamper_v1/instruction_unified_v4
mkdir -p "$OUT"
python iec104_native/scripts/train_native.py --do_train \
  --model_name_or_path models/chatglm2/chatglm2-6b \
  --train_file datasets/tamper_iec104_v1/instruction/train.jsonl \
  --validation_file datasets/tamper_iec104_v1/instruction/validation.jsonl \
  --output_dir "$OUT" \
  --prompt_column instruction --response_column output \
  --pre_seq_len 128 --fp16 \
  --per_device_train_batch_size 8 --num_train_epochs 2 \
  --save_strategy no --logging_steps 50 \
  --learning_rate 0.008 --warmup_ratio 0.05 \
  --max_source_length 288 --max_target_length 72 \
  --seed 20261217 --disable_tqdm true --report_to none
