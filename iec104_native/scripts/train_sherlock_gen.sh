#!/bin/bash
# Sherlock真实IEC104双PEFT训练：header学五元组+APCI，payload学ASDU
# 按新口径：header输出dict文本（含apci hex），payload输出ASDU hex
# 必须串行：训练占~19GB，两个不能并行
set -e
cd /root/autodl-tmp/users/zln/workspace/trafficLLM

DATA=iec104_native/data_sherlock_gen
H_OUT=iec104_native/peft/sherlock_header
P_OUT=iec104_native/peft/sherlock_payload

echo "=== [1/2] 训练 header PEFT（五元组+APCI） ==="
python3 iec104_native/scripts/train_native.py \
    --do_train \
    --train_file $DATA/header_train.jsonl \
    --validation_file $DATA/header_validation.jsonl \
    --prompt_column instruction --response_column output \
    --model_name_or_path models/chatglm2/chatglm2-6b \
    --output_dir $H_OUT --overwrite_output_dir \
    --max_source_length 64 --max_target_length 128 --val_max_target_length 128 \
    --per_device_train_batch_size 2 --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --num_train_epochs 2 --logging_steps 50 --save_steps 1000 \
    --learning_rate 2e-2 --pre_seq_len 128 --fp16

echo "=== [2/2] 训练 payload PEFT（ASDU） ==="
python3 iec104_native/scripts/train_native.py \
    --do_train \
    --train_file $DATA/payload_train.jsonl \
    --validation_file $DATA/payload_validation.jsonl \
    --prompt_column instruction --response_column output \
    --model_name_or_path models/chatglm2/chatglm2-6b \
    --output_dir $P_OUT --overwrite_output_dir \
    --max_source_length 64 --max_target_length 512 --val_max_target_length 512 \
    --per_device_train_batch_size 2 --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --num_train_epochs 2 --logging_steps 50 --save_steps 1000 \
    --learning_rate 2e-2 --pre_seq_len 128 --fp16

echo "DONE: $H_OUT + $P_OUT"
