#!/bin/bash
# Sherlock 真实 IEC-104 双 PEFT 训练
#
# 架构决策：不训练 Session PEFT。
# 会话级能力由确定性 Session Planner 提供；本脚本只训练：
#   - Header PEFT：五元组 + APCI 候选
#   - Payload PEFT：TypeID 条件 + ASDU
#
# 数据默认使用正式 v3 连接实例级切分，旧 v2 目录保持不变。
# 必须串行：每个 6B p-tuning 训练约占 20GB 显存。
set -e
cd /root/autodl-tmp/users/zln/workspace/trafficLLM

DATA=${DATA:-iec104_native/data_sherlock_gen_v3}
RUN=${RUN:-v3}
H_OUT=${H_OUT:-iec104_native/peft/sherlock_header_${RUN}}
P_OUT=${P_OUT:-iec104_native/peft/sherlock_payload_${RUN}}

EPOCHS=${EPOCHS:-2}
LR=${LR:-1e-2}
BATCH=${BATCH:-4}
GRAD_ACC=${GRAD_ACC:-2}
SAVE_STEPS=${SAVE_STEPS:-2000}
SEED=${SEED:-42}

COMMON="--do_train \
  --model_name_or_path models/chatglm2/chatglm2-6b \
  --prompt_column instruction --response_column output \
  --per_device_train_batch_size ${BATCH} --per_device_eval_batch_size 4 \
  --gradient_accumulation_steps ${GRAD_ACC} \
  --num_train_epochs ${EPOCHS} --logging_steps 50 --save_steps ${SAVE_STEPS} \
  --learning_rate ${LR} --warmup_ratio 0.05 \
  --pre_seq_len 128 --fp16 --seed ${SEED} --overwrite_output_dir \
  --do_eval --eval_strategy steps --eval_steps ${SAVE_STEPS} \
  --save_total_limit 2 --load_best_model_at_end"

echo "=== [1/2] 训练 header PEFT（条件化五元组 + APCI 候选） ==="
python3 iec104_native/scripts/train_native.py \
  ${COMMON} \
  --train_file $DATA/header_train.jsonl \
  --validation_file $DATA/header_validation.jsonl \
  --output_dir $H_OUT \
  --max_source_length 128 --max_target_length 128 --val_max_target_length 128

echo "=== [2/2] 训练 payload PEFT（TypeID 条件 + ASDU 联合目标） ==="
python3 iec104_native/scripts/train_native.py \
  ${COMMON} \
  --train_file $DATA/payload_train.jsonl \
  --validation_file $DATA/payload_validation.jsonl \
  --output_dir $P_OUT \
  --max_source_length 128 --max_target_length 512 --val_max_target_length 512

echo "DONE: $H_OUT + $P_OUT"
echo "Session PEFT is intentionally disabled; use iec104_native/session_planner.py."
