#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
PYTHON=${PYTHON:-/root/miniconda3/bin/python}
D=iec104_native/output/sandi_flow_v1
exec "$PYTHON" iec104_native/scripts/train_native.py --do_train --model_name_or_path models/chatglm2/chatglm2-6b --train_file "$D/data/train.jsonl" --validation_file "$D/data/validation.jsonl" --output_dir "$D/unified_prefix" --prompt_column instruction --response_column output --pre_seq_len 128 --fp16 --per_device_train_batch_size 4 --max_steps 240 --save_steps 120 --logging_steps 20 --learning_rate 0.01 --warmup_ratio 0.05 --max_source_length 384 --max_target_length 192 --seed 927
